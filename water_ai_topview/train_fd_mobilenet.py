# -*- coding: utf-8 -*-
"""策略 C：FD-MobileNet（Fast Downsampling MobileNet）+ V2 蒸馏。

设计依据：Qin et al., "Improved MobileNet with a Fast Downsampling Strategy",
arXiv:1802.03750。专为极低算力预算（10-140 MFLOPs）设计，核心思想是
在前 12 层内完成 32× 下采样，让大部分计算发生在很小的特征图上。

MCU 友好点（相比 V3-Small）：
  - 层数少（~12 层 vs V3-Small 的 ~15 个 InvertedResidual）
  - 无 SE 模块 → 无额外 GAP + 2x Conv1x1 + Mul
  - 无残差分支 → 无中间特征图缓存
  - 全 ReLU6 → INT8 下 Conv 可融合，零 Q/DQ 开销
  - 仅 1 个 PW(1024) 大头，其余 DW/PW 在小特征图上

Loss = alpha * soft_ordinal_CE + (1-alpha) * T^2 * KL(teacher||student)
       + reg_weight * MSE(reg)

Teacher: MobileNetV2（best_teacher_v2.pth，~98%）
Student: FD-MobileNet（自实现），width_mult 可调，默认 0.25（~12M MACC）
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
# Basic configuration
# ---------------------------
IMG_SIZE = 224
NUM_CLASSES = 5
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
EPOCHS = int(os.getenv("EPOCHS", "80"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "5e-4"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "1e-4"))
GRAD_CLIP_NORM = float(os.getenv("GRAD_CLIP_NORM", "1.0"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "2.0"))
ALPHA = float(os.getenv("ALPHA", "0.7"))
WIDTH_MULT = float(os.getenv("WIDTH_MULT", "0.25"))   # FD-MobileNet 典型低宽度
REG_LOSS_WEIGHT = float(os.getenv("REG_LOSS_WEIGHT", "0.15"))
SEED = int(os.getenv("SEED", "42"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data directories
REVIEWED_ROOT = Path(os.getenv("REVIEWED_ROOT", "processed_dataset_v3_selected_train"))
REVIEWED_VAL_ROOT = Path(os.getenv("REVIEWED_VAL_ROOT", "processed_dataset_v3_selected_test"))

# Teacher / exports
TEACHER_CKPT = Path(os.getenv("TEACHER_CKPT", "best_teacher_v2.pth"))
TEACHER_STATE_KEY = os.getenv("TEACHER_STATE_KEY", "state_dict")
STUDENT_CKPT = Path(os.getenv("STUDENT_CKPT", "workspace/best_fd_mobilenet.pth"))
STUDENT_ONNX = Path(os.getenv("STUDENT_ONNX", "workspace/fd_mobilenet_float32.onnx"))
TRAIN_LOG_TXT = Path(os.getenv("TRAIN_LOG_TXT", "workspace/train_log_fd_mobilenet.txt"))

CLASS_NAMES = ["no_cup", "low_water", "half", "full", "abnormal"]

SOFT_CLASS_PROBS = torch.tensor(
    [
        [1.00, 0.00, 0.00, 0.00, 0.00],
        [0.00, 0.85, 0.15, 0.00, 0.00],
        [0.00, 0.20, 0.60, 0.20, 0.00],
        [0.00, 0.00, 0.20, 0.80, 0.00],
        [0.00, 0.00, 0.00, 0.00, 1.00],
    ],
    dtype=torch.float32,
)
REG_TARGETS = torch.tensor([0.0, 0.25, 0.5, 1.0, 0.0], dtype=torch.float32)

torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ---------------------------
# Online augmentation
# ---------------------------
AUG_GAMMA = float(os.getenv("AUG_GAMMA", "0.3"))


def _apply_online_augment(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply random gamma correction to simulate natural lighting variation."""
    mask = (arr > 0.0).astype(np.float32)
    if AUG_GAMMA > 0 and mask.sum() > 0:
        gamma = rng.uniform(max(0.4, 1.0 - AUG_GAMMA), min(2.5, 1.0 + AUG_GAMMA))
        arr = np.power(np.clip(arr, 0.0, 1.0), gamma)
    arr = np.clip(arr, 0.0, 1.0)
    arr = arr * mask
    return arr


# ---------------------------
# Dataset helpers
# ---------------------------
class ReviewedNpyDataset(Dataset):
    def __init__(self, root: Path, augment: bool = False):
        self.samples: list[tuple[Path, int]] = []
        self.augment = augment
        self._rng = np.random.default_rng(SEED)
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
            raise FileNotFoundError(f"No .npy files found under {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        elif arr.ndim == 3 and arr.shape[-1] == 1:
            arr = np.transpose(arr, (2, 0, 1))
        elif arr.ndim != 3:
            raise ValueError(f"Unexpected npy shape for {path}: {arr.shape}")
        if self.augment:
            arr = _apply_online_augment(arr, self._rng)
        arr = np.clip(arr, 0.0, 1.0)
        tensor = torch.from_numpy(arr)
        return tensor, torch.tensor(label, dtype=torch.long)


def compute_class_weights(dataset: Dataset) -> torch.Tensor:
    counts = torch.zeros(NUM_CLASSES, dtype=torch.float32)
    for _, label in dataset:
        counts[label] += 1
    weights = counts.sum() / (NUM_CLASSES * counts)
    weights[counts == 0] = 1.0
    return weights


# ---------------------------
# Teacher (same V2 recovery)
# ---------------------------
class WaterCNNTeacher(nn.Module):
    def __init__(self, freeze_backbone: bool = True):
        super().__init__()
        backbone = models.mobilenet_v2(weights=None)
        old_conv = backbone.features[0][0]
        new_conv = nn.Conv2d(
            1, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        backbone.features[0][0] = new_conv

        self.feat = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
        )
        self.cls_head = nn.Linear(128, NUM_CLASSES)
        if freeze_backbone:
            for p in self.feat.parameters():
                p.requires_grad = False

    def forward(self, x):
        x = self.feat(x)
        x = self.pool(x)
        x = self.shared(x)
        return self.cls_head(x)


class TeacherWrapper(nn.Module):
    def __init__(self, ckpt_path: Path):
        super().__init__()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}")
        obj = torch.load(ckpt_path, map_location="cpu")
        if isinstance(obj, nn.Module):
            self.model = obj
        elif isinstance(obj, dict) and any(isinstance(v, torch.Tensor) for v in obj.values()):
            self.model = WaterCNNTeacher()
            if isinstance(obj, dict):
                for key in (TEACHER_STATE_KEY, "state_dict", "model", "teacher", "net"):
                    if key in obj and isinstance(obj[key], dict):
                        obj = obj[key]
                        break
            self.model.load_state_dict(obj, strict=False)
        else:
            raise TypeError(f"Unsupported teacher checkpoint format: {type(obj)!r}")
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


# ---------------------------
# FD-MobileNet student
# ---------------------------
class DepthSeparableConv(nn.Module):
    """DW 3x3 + PW 1x1，中间 ReLU6，无 SE、无残差。"""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride,
                            padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        x = F.relu6(self.bn1(self.dw(x)), inplace=True)
        x = self.bn2(self.pw(x))
        return x


class FDMobileNet(nn.Module):
    """Fast-Downsampling MobileNet (arXiv:1802.03750)，MCU 友好变体。

    结构（输入 1×224×224，width_mult 缩放通道数）：
      [0] Conv(s2, 32)           → 112x112   快速降维
      [1] DW+PW(s2, 32->64)      → 56x56
      [2] DW+PW(s2, 64->128)     → 28x28
      [3] DW+PW(s2, 128->256)    → 14x14     ★ 32x 下采样完成（仅 4 层）
      [4..8] DW+PW(256->256) ×5  → 14x14     在小图上做主体计算
      [9]  DW+PW(256->512)       → 14x14
      [10] PW(512->1024)         → 14x14     最终特征
      GAP → shared(1024->128) → cls_head(5) + reg_head(1)

    全程 ReLU6（INT8 融合友好），无 SE，无残差。
    """

    def __init__(self, num_classes: int = NUM_CLASSES, width_mult: float = 0.25):
        super().__init__()
        # 基础通道（width_mult=1.0 时），按论文配置
        base = [32, 64, 128, 256, 512, 1024]
        ch = [max(8, int(c * width_mult)) for c in base]

        # 快速下采样阶段：Conv + 3 个 DS(s2) → 14x14
        layers: list[nn.Module] = [
            nn.Conv2d(1, ch[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch[0]),
            nn.ReLU6(inplace=True),
            DepthSeparableConv(ch[0], ch[1], stride=2),     # -> 56
            DepthSeparableConv(ch[1], ch[2], stride=2),     # -> 28
            DepthSeparableConv(ch[2], ch[3], stride=2),     # -> 14 ★
        ]
        # 主体阶段：5 个 DS(256->256) 在 14x14 上计算（主要 MACC 在此）
        for _ in range(5):
            layers.append(DepthSeparableConv(ch[3], ch[3], stride=1))
        # 收尾：DS(256->512) + PW(512->1024)
        layers.append(DepthSeparableConv(ch[3], ch[4], stride=1))
        layers.append(nn.Conv2d(ch[4], ch[5], kernel_size=1, stride=1, padding=0, bias=False))
        layers.append(nn.BatchNorm2d(ch[5]))
        layers.append(nn.ReLU6(inplace=True))

        self.feat = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(ch[5], 128),
            nn.ReLU6(inplace=True),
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
# Distillation wrapper
# ---------------------------
class Distiller(nn.Module):
    def __init__(self, student: nn.Module, teacher: nn.Module,
                 temperature: float = 2.0, alpha: float = 0.7):
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.temperature = temperature
        self.alpha = alpha
        self.kl_loss_fn = nn.KLDivLoss(reduction="batchmean")

    def forward(self, x):
        cls_logits, _ = self.student(x)
        return cls_logits

    def distill_loss(self, x_student, x_teacher, y_true):
        with torch.no_grad():
            teacher_logits = self.teacher(x_teacher)

        student_logits, student_reg = self.student(x_student)

        soft_targets = SOFT_CLASS_PROBS[y_true].to(student_logits.device)
        log_prob = F.log_softmax(student_logits, dim=1)
        soft_ce_loss = -(soft_targets * log_prob).sum(dim=1).mean()

        kl_loss = self.kl_loss_fn(
            F.log_softmax(student_logits / self.temperature, dim=1),
            F.softmax(teacher_logits / self.temperature, dim=1),
        )

        reg_loss = F.mse_loss(student_reg, REG_TARGETS[y_true].to(student_logits.device))

        loss = (self.alpha * soft_ce_loss
                + (1.0 - self.alpha) * (self.temperature ** 2) * kl_loss
                + REG_LOSS_WEIGHT * reg_loss)
        return loss, soft_ce_loss.detach(), kl_loss.detach(), student_logits


# ---------------------------
# Data loaders / preprocessing
# ---------------------------
def build_datasets():
    train_ds = ReviewedNpyDataset(REVIEWED_ROOT, augment=True)
    val_ds = ReviewedNpyDataset(REVIEWED_VAL_ROOT, augment=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=torch.cuda.is_available())
    return train_loader, val_loader, train_ds, val_ds


def summarize_confusion_matrix(conf_mat: np.ndarray) -> str:
    lines = ["conf_mat rows=true cols=pred"]
    for r in range(NUM_CLASSES):
        lines.append(f"  {r}: {conf_mat[r].tolist()}")
    return "\n".join(lines)


def summarize_best_result(best_epoch, best_val_acc, best_conf_mat):
    per_class_acc = []
    for cls_id in range(NUM_CLASSES):
        total_cls = best_conf_mat[cls_id].sum()
        hit_cls = best_conf_mat[cls_id, cls_id]
        per_class_acc.append(f"{cls_id}:{(hit_cls / total_cls):.3f}" if total_cls > 0 else f"{cls_id}:nan")
    return (
        f"Best epoch: {best_epoch}\n"
        f"Best val acc: {best_val_acc:.4f}\n"
        f"Best per-class acc: [{' '.join(per_class_acc)}]\n"
        f"{summarize_confusion_matrix(best_conf_mat)}\n"
    )


def make_teacher_input(x: torch.Tensor) -> torch.Tensor:
    return x


def make_student_input(x: torch.Tensor) -> torch.Tensor:
    return x


# ---------------------------
# Training / evaluation
# ---------------------------
def evaluate(distiller: Distiller, loader: DataLoader):
    distiller.eval()
    correct, total, total_loss = 0, 0, 0.0
    conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    ce_loss_fn = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True).float()
            y = y.to(DEVICE, non_blocking=True)
            logits, _ = distiller.student(make_student_input(x))
            loss = ce_loss_fn(logits, y)
            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += x.size(0)
            for yt, pt in zip(y.cpu().numpy(), pred.cpu().numpy()):
                conf_mat[int(yt), int(pt)] += 1
    return total_loss / max(total, 1), correct / max(total, 1), conf_mat


def evaluate_teacher(teacher: nn.Module, loader: DataLoader):
    teacher.eval()
    ce_loss_fn = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0
    conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True).float()
            y = y.to(DEVICE, non_blocking=True)
            logits = teacher(make_teacher_input(x))
            loss = ce_loss_fn(logits, y)
            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += x.size(0)
            for yt, pt in zip(y.cpu().numpy(), pred.cpu().numpy()):
                conf_mat[int(yt), int(pt)] += 1
    return total_loss / max(total, 1), correct / max(total, 1), conf_mat


def train_one_epoch(distiller: Distiller, loader: DataLoader, optimizer):
    distiller.train()
    distiller.teacher.eval()
    total_loss, total_ce, total_kl, correct, total = 0.0, 0.0, 0.0, 0, 0
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True).float()
        y = y.to(DEVICE, non_blocking=True)
        x_student = make_student_input(x)
        x_teacher = make_teacher_input(x)
        optimizer.zero_grad(set_to_none=True)
        loss, ce_loss, kl_loss, student_logits = distiller.distill_loss(x_student, x_teacher, y)
        loss.backward()
        if GRAD_CLIP_NORM > 0:
            torch.nn.utils.clip_grad_norm_(distiller.student.parameters(), max_norm=GRAD_CLIP_NORM)
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        total_ce += ce_loss.item() * x.size(0)
        total_kl += kl_loss.item() * x.size(0)
        pred = student_logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    n = max(total, 1)
    return total_loss / n, total_ce / n, total_kl / n, correct / n


# ---------------------------
# ONNX export
# ---------------------------
def export_student_onnx(student: nn.Module, onnx_path: Path):
    student.eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 1, IMG_SIZE, IMG_SIZE, device=DEVICE)
    torch.onnx.export(
        student.cpu(), dummy.cpu(), str(onnx_path),
        export_params=True, opset_version=13, do_constant_folding=True,
        input_names=["input"], output_names=["logits", "reg"], dynamic_axes=None,
    )
    print(f"ONNX export finished: {onnx_path.resolve()}")


# ---------------------------
# Main
# ---------------------------
def main():
    train_loader, val_loader, train_ds, val_ds = build_datasets()

    teacher = TeacherWrapper(TEACHER_CKPT).to(DEVICE)
    teacher.eval()
    teacher_val_loss, teacher_val_acc, teacher_conf_mat = evaluate_teacher(teacher, val_loader)
    print(f"Teacher val_loss={teacher_val_loss:.4f} teacher_val_acc={teacher_val_acc:.4f}")
    print(summarize_confusion_matrix(teacher_conf_mat))
    if teacher_val_acc < 0.2:
        raise RuntimeError("Teacher validation accuracy is too low.")

    student = FDMobileNet(num_classes=NUM_CLASSES, width_mult=WIDTH_MULT).to(DEVICE)
    n_params = sum(p.numel() for p in student.parameters())
    n_se = sum(1 for m in student.modules() if "SqueezeExcitation" in type(m).__name__)
    n_dw = sum(1 for m in student.modules() if isinstance(m, nn.Conv2d) and m.groups == m.in_channels and m.in_channels > 0)
    print(f"Student params: {n_params:,} (width_mult={WIDTH_MULT}) "
          f"SE={n_se} DW-convs={n_dw}")

    class_weights = compute_class_weights(train_ds)
    print(f"Class weights: {[f'{w:.3f}' for w in class_weights.tolist()]}")

    distiller = Distiller(student=student, teacher=teacher,
                          temperature=TEMPERATURE, alpha=ALPHA).to(DEVICE)
    optimizer = torch.optim.Adam(distiller.student.parameters(),
                                 lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_val_acc, best_epoch = 0.0, 0
    best_conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    patience, bad_epochs = 8, 0
    log_lines = []
    REVIEWED_ROOT.mkdir(parents=True, exist_ok=True)
    REVIEWED_VAL_ROOT.mkdir(parents=True, exist_ok=True)
    TRAIN_LOG_TXT.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_ce, train_kl, train_acc = train_one_epoch(distiller, train_loader, optimizer)
        val_loss, val_acc, conf_mat = evaluate(distiller, val_loader)
        per_class_acc = []
        for cls_id in range(NUM_CLASSES):
            total_cls = conf_mat[cls_id].sum()
            hit_cls = conf_mat[cls_id, cls_id]
            per_class_acc.append(f"{cls_id}:{(hit_cls / total_cls):.3f}" if total_cls > 0 else f"{cls_id}:nan")
        epoch_log = (
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} ce={train_ce:.4f} kl={train_kl:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"per_cls=[{' '.join(per_class_acc)}]"
        )
        print(epoch_log)
        print(summarize_confusion_matrix(conf_mat))
        log_lines.append(epoch_log)
        log_lines.append(summarize_confusion_matrix(conf_mat))
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            best_conf_mat = conf_mat.copy()
            bad_epochs = 0
            STUDENT_CKPT.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"student_state_dict": distiller.student.state_dict(),
                        "val_acc": val_acc, "epoch": epoch}, STUDENT_CKPT)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print("Early stopping triggered.")
                log_lines.append("Early stopping triggered.")
                break

    checkpoint = torch.load(STUDENT_CKPT, map_location="cpu")
    distiller.student.load_state_dict(checkpoint["student_state_dict"])
    export_student_onnx(distiller.student, STUDENT_ONNX)

    summary = summarize_best_result(best_epoch, best_val_acc, best_conf_mat)
    print("\n" + summary)
    log_lines.append("")
    log_lines.append(summary)
    with open(TRAIN_LOG_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    print(f"Training summary saved to: {TRAIN_LOG_TXT.resolve()}")


if __name__ == "__main__":
    main()
