# -*- coding: utf-8 -*-
"""完整 MobileNetV3Small 训练（保留 SE + Hardswish，仅首层适配灰度）。

之前的快速测试中 V3 塌缩了，但那是 hard CE + 3 epoch。
现在用跟 teacher 一样的训练方式：soft ordinal labels + regression head。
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
from torchvision.models.mobilenetv3 import InvertedResidual

# ---------------------------
IMG_SIZE = 224
NUM_CLASSES = 5
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
EPOCHS = int(os.getenv("EPOCHS", "70"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "3e-4"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "1e-4"))
GRAD_CLIP_NORM = float(os.getenv("GRAD_CLIP_NORM", "1.0"))
WIDTH_MULT = float(os.getenv("WIDTH_MULT", "1.0"))
REG_LOSS_WEIGHT = float(os.getenv("REG_LOSS_WEIGHT", "0.20"))
SEED = int(os.getenv("SEED", "42"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

REVIEWED_ROOT = Path(os.getenv("REVIEWED_ROOT", "processed_dataset_v3_selected_train"))
REVIEWED_VAL_ROOT = Path(os.getenv("REVIEWED_VAL_ROOT", "processed_dataset_v3_selected_test"))
STUDENT_CKPT = Path(os.getenv("STUDENT_CKPT", "workspace/best_v3_full.pth"))
STUDENT_ONNX = Path(os.getenv("STUDENT_ONNX", "workspace/v3_full_float32.onnx"))
TRAIN_LOG_TXT = Path(os.getenv("TRAIN_LOG_TXT", "workspace/train_log_v3_full.txt"))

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


def compute_class_weights(dataset: Dataset) -> torch.Tensor:
    counts = torch.zeros(NUM_CLASSES, dtype=torch.float32)
    for _, label in dataset:
        counts[label] += 1
    weights = counts.sum() / (NUM_CLASSES * counts)
    weights[counts == 0] = 1.0
    return weights


# ---------------------------
class FullV3Student(nn.Module):
    """MobileNetV3Small：保留 SE + Hardswish，仅首层 conv 适配灰度。

    no-SE 实验证明 SE 导致 class 3 过拟合（3/6 vs 0/6），但去 SE 损害 class 1/2。
    折中：保留 SE，靠更高的 weight_decay 抑制 SE 过拟合。
    """

    def __init__(self, num_classes: int = NUM_CLASSES, width_mult: float = 1.0):
        super().__init__()
        base = models.mobilenet_v3_small(weights=None, width_mult=width_mult)

        # 首层 3ch → 1ch 灰度适配
        first_conv = base.features[0][0]
        new_conv = nn.Conv2d(1, first_conv.out_channels,
                             kernel_size=first_conv.kernel_size,
                             stride=first_conv.stride,
                             padding=first_conv.padding,
                             bias=False)
        with torch.no_grad():
            new_conv.weight.copy_(first_conv.weight.mean(dim=1, keepdim=True))
        base.features[0][0] = new_conv

        # 保留所有 SE 模块

        last_ch = base.classifier[0].in_features
        self.feat = base.features
        self.pool = base.avgpool
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(last_ch, 128),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.2),
        )
        self.cls_head = nn.Linear(128, num_classes)
        self.reg_head = nn.Linear(128, 1)

    def forward(self, x):
        x = self.feat(x)
        x = self.pool(x)
        x = self.shared(x)
        cls_logits = self.cls_head(x)
        reg = torch.sigmoid(self.reg_head(x)).squeeze(1)
        return cls_logits, reg


# ---------------------------
def soft_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    soft_target = SOFT_TARGETS[labels].to(logits.device)
    log_prob = F.log_softmax(logits, dim=1)
    return -(soft_target * log_prob).sum(dim=1).mean()


def train_one_epoch(model, loader, optimizer):
    model.train()
    total_loss, total_cls, total_reg, correct, total = 0.0, 0.0, 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE).float(), y.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        cls_logits, reg = model(x)

        # Soft CE with class weights (inverse frequency)
        loss_cls = soft_cross_entropy(cls_logits, y)

        # MSE regression — class 3 gets 2x weight
        reg_target = REG_TARGETS[y].to(DEVICE)
        reg_err = (reg - reg_target) ** 2
        cls3_mask = (y == 3).float().to(DEVICE)
        reg_weight = 1.0 + cls3_mask  # class 3 gets 2x weight
        loss_reg = (reg_weight * reg_err).mean()

        loss = loss_cls + REG_LOSS_WEIGHT * loss_reg
        loss.backward()
        if GRAD_CLIP_NORM > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        total_cls += loss_cls.item() * x.size(0)
        total_reg += loss_reg.item() * x.size(0)
        correct += (cls_logits.argmax(1) == y).sum().item()
        total += x.size(0)
    n = max(total, 1)
    return total_loss / n, total_cls / n, total_reg / n, correct / n


def evaluate(model, loader):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    ce_loss_fn = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE).float(), y.to(DEVICE)
            cls_logits, _ = model(x)
            loss = ce_loss_fn(cls_logits, y)
            total_loss += loss.item() * x.size(0)
            pred = cls_logits.argmax(1)
            correct += (pred == y).sum().item()
            total += x.size(0)
            for yt, pt in zip(y.cpu().numpy(), pred.cpu().numpy()):
                conf_mat[int(yt), int(pt)] += 1
    n = max(total, 1)
    return total_loss / n, correct / n, conf_mat


def summarize_confusion_matrix(conf_mat: np.ndarray) -> str:
    lines = ["conf_mat rows=true cols=pred"]
    for r in range(NUM_CLASSES):
        lines.append(f"  {r}: {conf_mat[r].tolist()}")
    return "\n".join(lines)


def main():
    train_ds = ReviewedNpyDataset(REVIEWED_ROOT)
    val_ds = ReviewedNpyDataset(REVIEWED_VAL_ROOT)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    class_weights = compute_class_weights(train_ds)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")
    print(f"Class weights: {[f'{w:.3f}' for w in class_weights.tolist()]}")

    model = FullV3Student(num_classes=NUM_CLASSES, width_mult=WIDTH_MULT).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    n_se = sum(1 for m in model.modules() if 'SqueezeExcitation' in type(m).__name__)
    print(f"Params: {n_params:,}  SE blocks: {n_se}  width_mult={WIDTH_MULT}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_val_acc = 0.0
    best_epoch = 0
    best_conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    patience = 10
    bad_epochs = 0
    log_lines = []
    TRAIN_LOG_TXT.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_cls, train_reg, train_acc = train_one_epoch(model, train_loader, optimizer)
        val_loss, val_acc, conf_mat = evaluate(model, val_loader)

        per_cls = []
        for i in range(NUM_CLASSES):
            row = conf_mat[i].sum()
            per_cls.append(f"{i}:{conf_mat[i,i]/row:.3f}" if row > 0 else f"{i}:nan")

        log = (f"Epoch {epoch:03d}/{EPOCHS} | "
               f"train_loss={train_loss:.4f} cls={train_cls:.4f} reg={train_reg:.4f} "
               f"train_acc={train_acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
               f"per_cls=[{' '.join(per_cls)}]")
        print(log)
        print(summarize_confusion_matrix(conf_mat))
        log_lines.append(log)
        log_lines.append(summarize_confusion_matrix(conf_mat))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_conf_mat = conf_mat.copy()
            bad_epochs = 0
            STUDENT_CKPT.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "val_acc": val_acc, "epoch": epoch}, STUDENT_CKPT)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print("Early stopping.")
                log_lines.append("Early stopping.")
                break

    per_cls_best = []
    for i in range(NUM_CLASSES):
        row = best_conf_mat[i].sum()
        per_cls_best.append(f"{i}:{best_conf_mat[i,i]/row:.3f}" if row > 0 else f"{i}:nan")

    summary = (f"Best epoch: {best_epoch}\n"
               f"Best val acc: {best_val_acc:.4f}\n"
               f"Best per-class: [{' '.join(per_cls_best)}]\n"
               f"{summarize_confusion_matrix(best_conf_mat)}\n")
    print("\n" + summary)
    log_lines.append("")
    log_lines.append(summary)
    TRAIN_LOG_TXT.write_text("\n".join(log_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
