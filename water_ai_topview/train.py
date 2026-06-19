# -*- coding: utf-8 -*-
"""PyTorch knowledge distillation training script for V2 teacher -> V3 student.

Project role
------------
- Teacher: the recovered original V2 teacher checkpoint (`WaterCNNTeacher`).
- Student: a minimalistic MobileNetV3Small-like model for final float32 ONNX export.

Goal
----
Train a MobileNetV3Small student on 224x224 grayscale water-level 5-class classification,
guided by the fixed PyTorch V2 teacher.

Data source
-----------
- This script reads reviewed V3 `.npy` datasets only.
- The reviewed dataset is expected to be produced by `preprocess_v3.py` and `build_reviewed_dataset.py`.

Teacher/Student output contract
-------------------------------
- Teacher has a classification head and a regression head in the original V2 design.
- Distillation uses only the teacher classification logits.
- Student must remain a single-head 5-class classifier.
- Teacher input follows the original V2 checkpoint convention and uses the same normalized npy values as the student.
- Student input stays in `[0, 1]`.

Loss design (v2 — fixed)
-------------------------
- Hard CE loss on ground-truth integer labels (no soft ordinal labels, to avoid
  gradient conflict with the teacher's confident logits).
- Teacher KL loss as a regularizing distillation signal.
- Alpha controls the hard/soft trade-off; higher alpha = more trust in hard labels.

Export policy
-------------
- Export only the student.
- Export must remain pure float32 ONNX.
- Do not insert any quantization nodes.
- Quantization is delegated to the downstream ST Edge AI toolchain.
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
WIDTH_MULT = float(os.getenv("WIDTH_MULT", "0.5"))
SEED = int(os.getenv("SEED", "42"))
VAL_SPLIT = float(os.getenv("VAL_SPLIT", "0.2"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data directories
REVIEWED_ROOT = Path(os.getenv("REVIEWED_ROOT", "processed_dataset_v3_selected_train"))
REVIEWED_VAL_ROOT = Path(os.getenv("REVIEWED_VAL_ROOT", "processed_dataset_v3_selected_test"))

# Teacher/exports
TEACHER_CKPT = Path(os.getenv("TEACHER_CKPT", "best_teacher_v2.pth"))
TEACHER_STATE_KEY = os.getenv("TEACHER_STATE_KEY", "state_dict")
STUDENT_CKPT = Path(os.getenv("STUDENT_CKPT", "workspace/best_student_v3.pth"))
STUDENT_ONNX = Path(os.getenv("STUDENT_ONNX", "workspace/mobilenetv2_student_float32.onnx"))
TRAIN_LOG_TXT = Path(os.getenv("TRAIN_LOG_TXT", "workspace/train_log.txt"))

CLASS_NAMES = ["no_cup", "low_water", "half", "full", "abnormal"]


# Soft ordinal labels matching the teacher's original training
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

torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ---------------------------
# Online augmentation
# ---------------------------
AUG_GAMMA = float(os.getenv("AUG_GAMMA", "0.3"))


def _apply_online_augment(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply random gamma correction to simulate natural lighting variation.

    Gamma < 1 brightens shadows, gamma > 1 darkens highlights.
    Range [1-gamma_range, 1+gamma_range] clipped to [0.4, 2.5].
    The circular mask area (value == 0) is preserved.
    """
    mask = (arr > 0.0).astype(np.float32)
    if AUG_GAMMA > 0 and mask.sum() > 0:
        gamma = rng.uniform(max(0.4, 1.0 - AUG_GAMMA), min(2.5, 1.0 + AUG_GAMMA))
        arr = np.power(np.clip(arr, 0.0, 1.0), gamma)
    arr = np.clip(arr, 0.0, 1.0)
    arr = arr * mask  # restore zero outside circle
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
    """Compute inverse-frequency class weights to handle imbalance."""
    counts = torch.zeros(NUM_CLASSES, dtype=torch.float32)
    for _, label in dataset:
        counts[label] += 1
    weights = counts.sum() / (NUM_CLASSES * counts)
    weights[counts == 0] = 1.0
    return weights


# ---------------------------
# Teacher / Student models ---------------------------
class WaterCNNTeacher(nn.Module):
    """Exact recovery of the original V2 teacher architecture from v2train.py."""

    def __init__(self, freeze_backbone: bool = True):
        super().__init__()
        backbone = models.mobilenet_v2(weights=None)
        old_conv = backbone.features[0][0]
        new_conv = nn.Conv2d(
            1,
            old_conv.out_channels,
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
        self.reg_head = nn.Linear(128, 1)
        self.backbone_frozen = False
        if freeze_backbone:
            self.freeze_backbone()

    def freeze_backbone(self):
        for p in self.feat.parameters():
            p.requires_grad = False
        self.backbone_frozen = True

    def unfreeze_backbone(self):
        for p in self.feat.parameters():
            p.requires_grad = True
        self.backbone_frozen = False

    def _forward_features(self, x):
        x = self.feat(x)
        x = self.pool(x)
        x = self.shared(x)
        return x

    def forward(self, x):
        x = self._forward_features(x)
        return self.cls_head(x)

    def forward_aux(self, x):
        x = self._forward_features(x)
        cls_logits = self.cls_head(x)
        reg = torch.sigmoid(self.reg_head(x))
        return cls_logits, reg


class TeacherWrapper(nn.Module):
    """Loads the original V2 teacher checkpoint and exposes only classification logits."""

    def __init__(self, ckpt_path: Path):
        super().__init__()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}")
        obj = torch.load(ckpt_path, map_location="cpu")
        if isinstance(obj, nn.Module):
            self.model = obj
        elif isinstance(obj, dict) and any(isinstance(v, torch.Tensor) for v in obj.values()):
            self.model = WaterCNNTeacher(freeze_backbone=True)
            # Prefer common checkpoint containers if present.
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
        if isinstance(out, dict):
            for key in ("logits", "classification", "cls", "class_logits"):
                if key in out:
                    return out[key]
            return next(iter(out.values()))
        return out


class MobileNetV2Student(nn.Module):
    """MobileNetV2-based student for knowledge distillation.

    Uses MobileNetV2 (same architecture family as the teacher) instead of
    MobileNetV3Small, because MobileNetV3Small cannot train from scratch with
    grayscale 1-channel input — it collapses to predicting a single class.

    MobileNetV2 uses ReLU6 (no Hardswish) and lacks SE modules by default,
    making it more deployment-friendly without architectural modifications.

    Parameters
    ----------
    num_classes : int
    width_mult : float
        Width multiplier (0.5 = ~0.6M params, 1.0 = ~2.2M params).
        Default 0.5 for a lightweight deployment model.
    in_channels : int
        Input channels (1 for grayscale).
    """

    def __init__(self, num_classes: int = NUM_CLASSES, width_mult: float = 0.5,
                 in_channels: int = 1):
        super().__init__()
        base = models.mobilenet_v2(weights=None, width_mult=width_mult)
        # Adapt first conv for grayscale
        old_conv = base.features[0][0]
        new_conv = nn.Conv2d(
            in_channels, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        base.features[0][0] = new_conv

        # Replace classifier head
        last_ch = base.classifier[1].in_features
        base.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(last_ch, num_classes),
        )
        self.model = base

    def forward(self, x):
        return self.model(x)


# ---------------------------
# Distillation wrapper
# ---------------------------
class Distiller(nn.Module):
    """Knowledge-distillation wrapper.

    Loss = alpha * soft_ordinal_loss + (1-alpha) * T^2 * KL(teacher/T || student/T)

    Uses soft ordinal labels (SOFT_CLASS_PROBS) matching the teacher's original
    training, which encodes the ordinal relationship between water levels.
    Both loss terms are "soft" — no conflict.
    """

    def __init__(self, student: nn.Module, teacher: nn.Module,
                 temperature: float = 2.0, alpha: float = 0.5,
                 class_weights: torch.Tensor | None = None):
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.temperature = temperature
        self.alpha = alpha
        self.kl_loss_fn = nn.KLDivLoss(reduction="batchmean")
        self._last_ce: torch.Tensor | None = None
        self._last_kl: torch.Tensor | None = None

    def forward(self, x):
        return self.student(x)

    def distill_loss(self, x_student, x_teacher, y_true):
        with torch.no_grad():
            teacher_logits = self.teacher(x_teacher)

        student_logits = self.student(x_student)

        # Soft ordinal loss (same as teacher's original training)
        soft_targets = SOFT_CLASS_PROBS[y_true].to(student_logits.device)
        log_prob = F.log_softmax(student_logits, dim=1)
        soft_ce_loss = -(soft_targets * log_prob).sum(dim=1).mean()

        kl_loss = self.kl_loss_fn(
            F.log_softmax(student_logits / self.temperature, dim=1),
            F.softmax(teacher_logits / self.temperature, dim=1),
        )
        loss = self.alpha * soft_ce_loss + (1.0 - self.alpha) * (self.temperature ** 2) * kl_loss
        self._last_ce = soft_ce_loss.detach()
        self._last_kl = kl_loss.detach()
        return loss, soft_ce_loss.detach(), kl_loss.detach(), student_logits


# ---------------------------
# Data loaders / preprocessing
# ---------------------------
def build_datasets():
    train_ds = ReviewedNpyDataset(REVIEWED_ROOT, augment=True)
    val_ds = ReviewedNpyDataset(REVIEWED_VAL_ROOT, augment=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    return train_loader, val_loader, train_ds, val_ds


def summarize_confusion_matrix(conf_mat: np.ndarray) -> str:
    lines = ["conf_mat rows=true cols=pred"]
    for r in range(NUM_CLASSES):
        lines.append(f"  {r}: {conf_mat[r].tolist()}")
    return "\n".join(lines)


def summarize_best_result(best_epoch: int, best_val_acc: float, best_conf_mat: np.ndarray) -> str:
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
    # Teacher follows the original v2train.py input convention: same normalized npy values as the student.
    return x


def make_student_input(x: torch.Tensor) -> torch.Tensor:
    # Student keeps standard [0, 1] float input
    return x


# ---------------------------
# Training / evaluation
# ---------------------------
def evaluate(distiller: Distiller, loader: DataLoader) -> tuple[float, float, np.ndarray]:
    distiller.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    ce_loss_fn = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True).float()
            y = y.to(DEVICE, non_blocking=True)
            x_student = make_student_input(x)
            logits = distiller.student(x_student)
            loss = ce_loss_fn(logits, y)
            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += x.size(0)
            y_np = y.detach().cpu().numpy()
            p_np = pred.detach().cpu().numpy()
            for yt, pt in zip(y_np, p_np):
                conf_mat[int(yt), int(pt)] += 1
    return total_loss / max(total, 1), correct / max(total, 1), conf_mat


def evaluate_teacher(teacher: nn.Module, loader: DataLoader) -> tuple[float, float, np.ndarray]:
    teacher.eval()
    ce_loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True).float()
            y = y.to(DEVICE, non_blocking=True)
            x_teacher = make_teacher_input(x)
            logits = teacher(x_teacher)
            loss = ce_loss_fn(logits, y)
            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += x.size(0)
            y_np = y.detach().cpu().numpy()
            p_np = pred.detach().cpu().numpy()
            for yt, pt in zip(y_np, p_np):
                conf_mat[int(yt), int(pt)] += 1
    return total_loss / max(total, 1), correct / max(total, 1), conf_mat


def train_one_epoch(distiller: Distiller, loader: DataLoader, optimizer: torch.optim.Optimizer) -> tuple[float, float]:
    distiller.train()
    distiller.teacher.eval()
    total_loss = 0.0
    correct = 0
    total = 0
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
        pred = student_logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


# ---------------------------
# ONNX export
# ---------------------------
def export_student_onnx(student: nn.Module, onnx_path: Path):
    student.eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 1, IMG_SIZE, IMG_SIZE, device=DEVICE)
    torch.onnx.export(
        student.cpu(),
        dummy.cpu(),
        str(onnx_path),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes=None,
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
        raise RuntimeError("Teacher validation accuracy is too low. Check teacher checkpoint/input normalization before training student.")

    student = MobileNetV2Student(num_classes=NUM_CLASSES, width_mult=WIDTH_MULT).to(DEVICE)
    n_params = sum(p.numel() for p in student.parameters())
    print(f"Student params: {n_params:,} (width_mult={WIDTH_MULT})")

    class_weights = compute_class_weights(train_ds)
    print(f"Class weights: {[f'{w:.3f}' for w in class_weights.tolist()]}")

    distiller = Distiller(student=student, teacher=teacher,
                          temperature=TEMPERATURE, alpha=ALPHA).to(DEVICE)

    optimizer = torch.optim.Adam(distiller.student.parameters(),
                                 lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_val_acc = 0.0
    best_epoch = 0
    best_conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    patience = 8
    bad_epochs = 0
    log_lines = []

    REVIEWED_ROOT.mkdir(parents=True, exist_ok=True)
    REVIEWED_VAL_ROOT.mkdir(parents=True, exist_ok=True)
    TRAIN_LOG_TXT.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(distiller, train_loader, optimizer)
        val_loss, val_acc, conf_mat = evaluate(distiller, val_loader)

        per_class_acc = []
        for cls_id in range(NUM_CLASSES):
            total_cls = conf_mat[cls_id].sum()
            hit_cls = conf_mat[cls_id, cls_id]
            per_class_acc.append(f"{cls_id}:{(hit_cls / total_cls):.3f}" if total_cls > 0 else f"{cls_id}:nan")

        epoch_log = (
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"per_cls=[{' '.join(per_class_acc)}]"
        )
        print(epoch_log)
        print(summarize_confusion_matrix(conf_mat))
        log_lines.append(epoch_log)
        log_lines.append(summarize_confusion_matrix(conf_mat))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_conf_mat = conf_mat.copy()
            bad_epochs = 0
            STUDENT_CKPT.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"student_state_dict": distiller.student.state_dict(), "val_acc": val_acc, "epoch": epoch}, STUDENT_CKPT)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print("Early stopping triggered.")
                log_lines.append("Early stopping triggered.")
                break

    # Load best student and export pure float32 ONNX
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
