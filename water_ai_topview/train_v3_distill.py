# -*- coding: utf-8 -*-
"""蒸馏 + 完整 MobileNetV3Small（保留 SE + Hardswish + regression head）。

Teacher: MobileNetV2（best_teacher_v2.pth）
Student: 完整 MobileNetV3Small，仅首层 conv 1ch 适配
Loss = alpha * soft_ordinal_CE + (1-alpha) * T^2 * teacher_KL + reg_weight * MSE_reg
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models

# ---------------------------
IMG_SIZE = 224
NUM_CLASSES = 5
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
EPOCHS = int(os.getenv("EPOCHS", "70"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "3e-4"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "1e-4"))
GRAD_CLIP_NORM = float(os.getenv("GRAD_CLIP_NORM", "1.0"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "2.0"))
ALPHA = float(os.getenv("ALPHA", "0.5"))
REG_LOSS_WEIGHT = float(os.getenv("REG_LOSS_WEIGHT", "0.15"))
SEED = int(os.getenv("SEED", "42"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

REVIEWED_ROOT = Path(os.getenv("REVIEWED_ROOT", "processed_dataset_v3_selected_train"))
REVIEWED_VAL_ROOT = Path(os.getenv("REVIEWED_VAL_ROOT", "processed_dataset_v3_selected_test"))
TEACHER_CKPT = Path(os.getenv("TEACHER_CKPT", "best_teacher_v2.pth"))
STUDENT_CKPT = Path(os.getenv("STUDENT_CKPT", "workspace/best_v3_distill.pth"))
STUDENT_ONNX = Path(os.getenv("STUDENT_ONNX", "workspace/v3_distill_float32.onnx"))
TRAIN_LOG_TXT = Path(os.getenv("TRAIN_LOG_TXT", "workspace/train_log_v3_distill.txt"))

CLASS_NAMES = ["no_cup", "low_water", "half", "full", "abnormal"]

SOFT_TARGETS = torch.tensor([
    [1.00, 0.00, 0.00, 0.00, 0.00],
    [0.00, 0.85, 0.15, 0.00, 0.00],
    [0.00, 0.20, 0.60, 0.20, 0.00],
    [0.00, 0.00, 0.20, 0.80, 0.00],
    [0.00, 0.00, 0.00, 0.00, 1.00],
], dtype=torch.float32)

REG_TARGETS = torch.tensor([0.0, 0.25, 0.5, 1.0, 0.0], dtype=torch.float32)

torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------------------------
class ReviewedNpyDataset(Dataset):
    def __init__(self, root: Path):
        self.samples: list[tuple[Path, int]] = []
        for label_idx in range(NUM_CLASSES):
            class_dir = root / str(label_idx)
            if not class_dir.exists():
                class_dir = root / CLASS_NAMES[label_idx]
            if not class_dir.exists():
                continue
            for file in sorted(class_dir.iterdir()):
                if file.suffix.lower() == ".npy":
                    self.samples.append((file, label_idx))
        if not self.samples:
            raise FileNotFoundError(f"No .npy files under {root}")
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 2: arr = arr[None, :, :]
        elif arr.ndim == 3 and arr.shape[-1] == 1: arr = np.transpose(arr, (2, 0, 1))
        arr = np.clip(arr, 0.0, 1.0)
        return torch.from_numpy(arr), torch.tensor(label, dtype=torch.long)

# ---------------------------
# Teacher wrapper
class WaterCNNTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.mobilenet_v2(weights=None)
        old_conv = backbone.features[0][0]
        new_conv = nn.Conv2d(1, old_conv.out_channels, kernel_size=old_conv.kernel_size,
                             stride=old_conv.stride, padding=old_conv.padding, bias=False)
        with torch.no_grad(): new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        backbone.features[0][0] = new_conv
        self.feat = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.shared = nn.Sequential(nn.Flatten(), nn.Linear(1280, 128), nn.ReLU(inplace=True), nn.Dropout(p=0.2))
        self.cls_head = nn.Linear(128, NUM_CLASSES)
    def forward(self, x):
        x = self.feat(x); x = self.pool(x); x = self.shared(x)
        return self.cls_head(x)

class TeacherWrapper(nn.Module):
    def __init__(self, ckpt_path: Path):
        super().__init__()
        obj = torch.load(ckpt_path, map_location="cpu")
        self.model = WaterCNNTeacher()
        for key in ("state_dict", "model", "teacher", "net"):
            if isinstance(obj, dict) and key in obj and isinstance(obj[key], dict):
                obj = obj[key]; break
        self.model.load_state_dict(obj, strict=False)
        self.model.eval()
        for p in self.model.parameters(): p.requires_grad = False
    def forward(self, x): return self.model(x)

# ---------------------------
# Full V3 Student with regression head
class FullV3Student(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        base = models.mobilenet_v3_small(weights=None)
        first_conv = base.features[0][0]
        new_conv = nn.Conv2d(1, first_conv.out_channels,
                             kernel_size=first_conv.kernel_size,
                             stride=first_conv.stride, padding=first_conv.padding, bias=False)
        with torch.no_grad(): new_conv.weight.copy_(first_conv.weight.mean(dim=1, keepdim=True))
        base.features[0][0] = new_conv
        last_ch = base.classifier[0].in_features
        self.feat = base.features
        self.pool = base.avgpool
        self.shared = nn.Sequential(nn.Flatten(), nn.Linear(last_ch, 128), nn.Hardswish(inplace=True), nn.Dropout(p=0.2))
        self.cls_head = nn.Linear(128, num_classes)
        self.reg_head = nn.Linear(128, 1)
    def forward(self, x):
        x = self.feat(x); x = self.pool(x); x = self.shared(x)
        return self.cls_head(x), torch.sigmoid(self.reg_head(x)).squeeze(1)

# ---------------------------
def soft_cross_entropy(logits, labels):
    soft_target = SOFT_TARGETS[labels].to(logits.device)
    return -(soft_target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()

def train_one_epoch(model, teacher, loader, optimizer):
    model.train()
    teacher.eval()
    total_loss, total_cls, total_kl, total_reg, correct, total = 0.0, 0.0, 0.0, 0.0, 0, 0
    kl_loss_fn = nn.KLDivLoss(reduction="batchmean")
    for x, y in loader:
        x, y = x.to(DEVICE).float(), y.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        s_logits, s_reg = model(x)
        with torch.no_grad(): t_logits = teacher(x)
        loss_cls = soft_cross_entropy(s_logits, y)
        loss_kl = kl_loss_fn(F.log_softmax(s_logits / TEMPERATURE, dim=1), F.softmax(t_logits / TEMPERATURE, dim=1))
        loss_reg = F.mse_loss(s_reg, REG_TARGETS[y].to(DEVICE))
        loss = ALPHA * loss_cls + (1 - ALPHA) * (TEMPERATURE ** 2) * loss_kl + REG_LOSS_WEIGHT * loss_reg
        loss.backward()
        if GRAD_CLIP_NORM > 0: torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()
        total_loss += loss.item() * x.size(0); total_cls += loss_cls.item() * x.size(0)
        total_kl += loss_kl.item() * x.size(0); total_reg += loss_reg.item() * x.size(0)
        correct += (s_logits.argmax(1) == y).sum().item(); total += x.size(0)
    n = max(total, 1)
    return total_loss / n, total_cls / n, total_kl / n, total_reg / n, correct / n

def evaluate(model, loader):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    ce = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE).float(), y.to(DEVICE)
            logits, _ = model(x)
            loss = ce(logits, y)
            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(1); correct += (pred == y).sum().item(); total += x.size(0)
            for yt, pt in zip(y.cpu().numpy(), pred.cpu().numpy()):
                conf_mat[int(yt), int(pt)] += 1
    return total_loss / max(total, 1), correct / max(total, 1), conf_mat

def summarize_confusion_matrix(conf_mat):
    lines = ["conf_mat rows=true cols=pred"]
    for r in range(NUM_CLASSES):
        lines.append(f"  {r}: {conf_mat[r].tolist()}")
    return "\n".join(lines)

def evaluate_teacher(teacher, loader):
    teacher.eval()
    ce = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0
    conf_mat = np.zeros((5, 5), dtype=np.int64)
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE).float(), y.to(DEVICE)
            logits = teacher(x); loss = ce(logits, y)
            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(1); correct += (pred == y).sum().item(); total += x.size(0)
            for yt, pt in zip(y.cpu().numpy(), pred.cpu().numpy()):
                conf_mat[int(yt), int(pt)] += 1
    return total_loss / max(total, 1), correct / max(total, 1), conf_mat

def export_onnx(model, path):
    model.eval(); path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 1, IMG_SIZE, IMG_SIZE)
    torch.onnx.export(model.cpu(), dummy, str(path), export_params=True, opset_version=13,
                      do_constant_folding=True, input_names=["input"], output_names=["logits", "reg"])
    print(f"ONNX: {path.resolve()}")

# ---------------------------
def main():
    train_ds = ReviewedNpyDataset(REVIEWED_ROOT)
    val_ds = ReviewedNpyDataset(REVIEWED_VAL_ROOT)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    teacher = TeacherWrapper(TEACHER_CKPT).to(DEVICE)
    teacher.eval()
    t_loss, t_acc, t_cm = evaluate_teacher(teacher, val_loader)
    print(f"Teacher val_acc={t_acc:.4f}")

    student = FullV3Student().to(DEVICE)
    n_params = sum(p.numel() for p in student.parameters())
    print(f"Student params: {n_params:,}")

    optimizer = torch.optim.Adam(student.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best_val_acc, best_epoch = 0.0, 0
    best_conf_mat = np.zeros((5, 5), dtype=np.int64)
    patience, bad_epochs = 10, 0
    log_lines = []
    TRAIN_LOG_TXT.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        t_loss, t_cls, t_kl, t_reg, t_acc = train_one_epoch(student, teacher, train_loader, optimizer)
        v_loss, v_acc, cm = evaluate(student, val_loader)
        per_cls = []
        for i in range(5):
            r = cm[i].sum(); per_cls.append(f"{i}:{cm[i,i]/r:.3f}" if r > 0 else f"{i}:nan")
        log = (f"Epoch {epoch:03d}/{EPOCHS} | train_loss={t_loss:.4f} "
               f"cls={t_cls:.4f} kl={t_kl:.4f} reg={t_reg:.4f} train_acc={t_acc:.4f} | "
               f"val_loss={v_loss:.4f} val_acc={v_acc:.4f} | per_cls=[{' '.join(per_cls)}]")
        print(log); print(summarize_confusion_matrix(cm))
        log_lines.append(log); log_lines.append(summarize_confusion_matrix(cm))
        if v_acc > best_val_acc:
            best_val_acc = v_acc; best_epoch = epoch; best_conf_mat = cm.copy(); bad_epochs = 0
            STUDENT_CKPT.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": student.state_dict(), "val_acc": v_acc, "epoch": epoch}, STUDENT_CKPT)
        else:
            bad_epochs += 1
            if bad_epochs >= patience: print("Early stopping."); log_lines.append("Early stopping."); break

    ckpt = torch.load(STUDENT_CKPT, map_location="cpu")
    student.load_state_dict(ckpt["state_dict"])
    export_onnx(student, STUDENT_ONNX)
    per_cls_best = []
    for i in range(5):
        r = best_conf_mat[i].sum(); per_cls_best.append(f"{i}:{best_conf_mat[i,i]/r:.3f}" if r > 0 else f"{i}:nan")
    summary = (f"Best epoch: {best_epoch}\nBest val acc: {best_val_acc:.4f}\n"
               f"Best per-class: [{' '.join(per_cls_best)}]\n{summarize_confusion_matrix(best_conf_mat)}\n")
    print("\n" + summary); log_lines.append(""); log_lines.append(summary)
    TRAIN_LOG_TXT.write_text("\n".join(log_lines), encoding="utf-8")

if __name__ == "__main__":
    main()
