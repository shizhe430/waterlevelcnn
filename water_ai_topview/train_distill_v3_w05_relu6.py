# -*- coding: utf-8 -*-
"""策略 D：V3-Small w=0.5 + ReLU6 + V2 蒸馏。

动机
----
之前把 V3-Small 的 width_mult 从 1.0 降到 0.5 时，对新照片泛化能力急剧下降。
根因：当时用的是 train_v3_full.py（无教师蒸馏、从零训练），不是蒸馏管线。
本脚本用真正 V2 教师 → V3-Small 学生蒸馏，同时做 MCU 友好改造：
  1) width_mult=0.5 —— 容量减半，~13M MACC
  2) Hardswish → ReLU6 —— INT8 下 Conv 可融合，零 Q/DQ 开销
  3) 保留 SE（训练时）；导出时由 export_student.py --se disable 禁用
  4) regression head —— 与教师对齐，提供连续水位信号

Loss = alpha * soft_ordinal_CE + (1-alpha) * T^2 * KL(teacher||student)
       + reg_weight * MSE(reg, REG_TARGETS)

Teacher: MobileNetV2（best_teacher_v2.pth，~98%）
Student: MobileNetV3Small，width_mult=0.5，Hardswish→ReLU6，首层 1ch
"""

from __future__ import annotations

import os
from dataclasses import dataclass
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
ALPHA = float(os.getenv("ALPHA", "0.7"))              # 蒸馏中 hard/soft 权衡
WIDTH_MULT = float(os.getenv("WIDTH_MULT", "0.5"))    # 关键：默认 0.5
REG_LOSS_WEIGHT = float(os.getenv("REG_LOSS_WEIGHT", "0.15"))
SEED = int(os.getenv("SEED", "42"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ORDINAL_SMOOTHING = float(os.getenv("ORDINAL_SMOOTHING", "0.05"))
KD_DISABLE_LAST_N = int(os.getenv("KD_DISABLE_LAST_N", "8"))
EARLY_STOP_PATIENCE = int(os.getenv("EARLY_STOP_PATIENCE", "8"))
EARLY_STOP_MIN_EPOCH = int(
    os.getenv("EARLY_STOP_MIN_EPOCH", str(max(1, EPOCHS - KD_DISABLE_LAST_N + 1)))
)

# Data directories
REVIEWED_ROOT = Path(os.getenv("REVIEWED_ROOT", "processed_dataset_v3_selected_train"))
REVIEWED_VAL_ROOT = Path(os.getenv("REVIEWED_VAL_ROOT", "processed_dataset_v3_selected_test"))

# Teacher / exports
TEACHER_CKPT = Path(os.getenv("TEACHER_CKPT", "best_teacher_v2.pth"))
TEACHER_STATE_KEY = os.getenv("TEACHER_STATE_KEY", "state_dict")
STUDENT_CKPT = Path(os.getenv("STUDENT_CKPT", "workspace/best_v3_w05_relu6_distill.pth"))
STUDENT_ONNX = Path(os.getenv("STUDENT_ONNX", "workspace/v3_w05_relu6_distill_float32.onnx"))
TRAIN_LOG_TXT = Path(os.getenv("TRAIN_LOG_TXT", "workspace/train_log_v3_w05_relu6_distill.txt"))

CLASS_NAMES = ["no_cup", "low_water", "half", "full", "abnormal"]
STOP_CLASSES = {2, 3, 4}

DEPLOY_LOW_HALF_SPLIT = float(os.getenv("DEPLOY_LOW_HALF_SPLIT", "0.395"))
DEPLOY_HALF_FULL_SPLIT = float(os.getenv("DEPLOY_HALF_FULL_SPLIT", "0.665"))
DEPLOY_RAW_HALF_KEEP_REG = float(os.getenv("DEPLOY_RAW_HALF_KEEP_REG", "0.395"))
DEPLOY_RAW_FULL_KEEP_REG = float(os.getenv("DEPLOY_RAW_FULL_KEEP_REG", "0.665"))
DEPLOY_FULL_LOGIT_BIAS = float(os.getenv("DEPLOY_FULL_LOGIT_BIAS", "0.0"))


def build_soft_class_probs() -> torch.Tensor:
    smooth = min(max(ORDINAL_SMOOTHING, 0.0), 0.20)
    probs = torch.eye(NUM_CLASSES, dtype=torch.float32)
    if smooth > 0:
        probs[1] = torch.tensor([0.0, 1.0 - smooth, smooth, 0.0, 0.0], dtype=torch.float32)
        probs[2] = torch.tensor([0.0, smooth, 1.0 - 2.0 * smooth, smooth, 0.0], dtype=torch.float32)
        probs[3] = torch.tensor([0.0, 0.0, smooth, 1.0 - smooth, 0.0], dtype=torch.float32)
    return probs


SOFT_CLASS_PROBS = build_soft_class_probs()

# Regression targets (continuous water level per class)
REG_TARGETS = torch.tensor([0.0, 0.25, 0.5, 1.0, 0.0], dtype=torch.float32)

torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ---------------------------
# Online augmentation
# ---------------------------
AUG_GAMMA = float(os.getenv("AUG_GAMMA", "0.3"))
AUG_BRIGHTNESS = float(os.getenv("AUG_BRIGHTNESS", "0.15"))   # 亮度 ±15%
AUG_CONTRAST = float(os.getenv("AUG_CONTRAST", "0.15"))       # 对比度 ±15%
AUG_ROTATE = float(os.getenv("AUG_ROTATE", "3.0"))            # 旋转 ±3°
AUG_SHIFT = float(os.getenv("AUG_SHIFT", "3.0"))              # 平移 ±3px


# 固定圆形遮罩（半径=100，圆心=112,112）
_CIRCLE_MASK: np.ndarray | None = None


AUG_BLUR_P = float(os.getenv("AUG_BLUR_P", "0.20"))
AUG_NOISE_P = float(os.getenv("AUG_NOISE_P", "0.20"))
AUG_OCCLUDE_P = float(os.getenv("AUG_OCCLUDE_P", "0.15"))
AUG_OCCLUDE_ON_NORMAL = os.getenv("AUG_OCCLUDE_ON_NORMAL", "0") == "1"
AUG_REFLECTION_P = float(os.getenv("AUG_REFLECTION_P", "0.20"))

def _get_circle_mask() -> np.ndarray:
    global _CIRCLE_MASK
    if _CIRCLE_MASK is None:
        yy, xx = np.ogrid[:224, :224]
        _CIRCLE_MASK = ((xx - 112)**2 + (yy - 112)**2 <= 100**2).astype(np.float32)
    return _CIRCLE_MASK


def _apply_online_augment(arr: np.ndarray, rng: np.random.Generator, label: int) -> np.ndarray:
    """多种轻量增强，模拟真实世界光照/角度/位置变化。
    
    所有变换均在圆形遮罩内进行，变换后重新应用遮罩。
    """
    import cv2
    # 兼容 3D (C,H,W) 和 2D (H,W) 输入
    was_3d = arr.ndim == 3
    if was_3d:
        arr = arr[0]  # (1, H, W) → (H, W)
    mask = (arr > 0.0).astype(np.float32)
    if mask.sum() == 0:
        return np.clip(arr, 0.0, 1.0)

    # 1) 伽马校正（原有的，模拟非线性光照变化）
    if AUG_GAMMA > 0:
        gamma = rng.uniform(max(0.35, 1.0 - AUG_GAMMA), min(2.8, 1.0 + AUG_GAMMA))
        arr = np.power(np.clip(arr, 0.0, 1.0), gamma)

    # 2) 亮度缩放（模拟整体光照强弱）
    if AUG_BRIGHTNESS > 0:
        scale = rng.uniform(1.0 - AUG_BRIGHTNESS, 1.0 + AUG_BRIGHTNESS)
        arr = arr * scale
        arr = np.clip(arr, 0.0, 1.0)

    # 3) 对比度调整（模拟光照均匀度变化）
    if AUG_CONTRAST > 0 and rng.random() < 0.5:
        nz = arr[mask > 0]
        if len(nz) > 0:
            mean_val = nz.mean()
            cf = rng.uniform(1.0 - AUG_CONTRAST, 1.0 + AUG_CONTRAST)
            arr = (arr - mean_val) * cf + mean_val
            arr = np.clip(arr, 0.0, 1.0)

    # 4) 小角度旋转（模拟摄像头/杯子位置偏移）
    if AUG_ROTATE > 0 and rng.random() < 0.4:
        angle = rng.uniform(-AUG_ROTATE, AUG_ROTATE)
        h, w = arr.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        arr = cv2.warpAffine(arr, M, (w, h),
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 5) 微小平移（模拟杯子在画面中位置偏移）
    if AUG_SHIFT > 0 and rng.random() < 0.4:
        dx = rng.uniform(-AUG_SHIFT, AUG_SHIFT)
        dy = rng.uniform(-AUG_SHIFT, AUG_SHIFT)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        arr = cv2.warpAffine(arr, M, (224, 224),
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 始终重新应用圆形遮罩
    if AUG_BLUR_P > 0 and rng.random() < AUG_BLUR_P:
        ksize = 3 if rng.random() < 0.75 else 5
        sigma = rng.uniform(0.2, 1.0)
        arr = cv2.GaussianBlur(arr, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)

    if AUG_NOISE_P > 0 and rng.random() < AUG_NOISE_P:
        sigma = rng.uniform(0.005, 0.020)
        noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise * mask, 0.0, 1.0)

    allow_occlusion = label == 4 or AUG_OCCLUDE_ON_NORMAL
    if allow_occlusion and AUG_OCCLUDE_P > 0 and rng.random() < AUG_OCCLUDE_P:
        h, w = arr.shape
        occ_w = int(rng.integers(max(10, w // 12), max(18, w // 5)))
        occ_h = int(rng.integers(max(10, h // 12), max(18, h // 5)))
        edge = rng.choice(["left", "right", "top"])
        if edge == "left":
            x0 = int(rng.integers(0, max(1, w // 10)))
            y0 = int(rng.integers(0, max(1, h - occ_h)))
        elif edge == "right":
            x0 = int(rng.integers(max(1, w - occ_w - w // 10), max(1, w - occ_w + 1)))
            y0 = int(rng.integers(0, max(1, h - occ_h)))
        else:
            x0 = int(rng.integers(0, max(1, w - occ_w)))
            y0 = int(rng.integers(0, max(1, h // 8)))
        x1 = min(w, x0 + occ_w)
        y1 = min(h, y0 + occ_h)
        strength = rng.uniform(0.30, 0.60) if label == 4 else rng.uniform(0.10, 0.20)
        arr[y0:y1, x0:x1] *= (1.0 - strength)

    if AUG_REFLECTION_P > 0 and rng.random() < AUG_REFLECTION_P:
        h, w = arr.shape
        overlay = np.zeros_like(arr, dtype=np.float32)
        x0 = int(rng.integers(-w // 6, w // 2))
        y0 = int(rng.integers(0, h // 2))
        x1 = int(rng.integers(w // 2, w + w // 6))
        y1 = int(rng.integers(h // 2, h))
        thickness = int(rng.integers(max(6, w // 24), max(12, w // 12)))
        highlight = float(rng.uniform(0.12, 0.28))
        cv2.line(overlay, (x0, y0), (x1, y1), color=highlight, thickness=thickness)
        overlay = cv2.GaussianBlur(overlay, (0, 0), sigmaX=4.0, sigmaY=4.0)
        arr = np.clip(arr + overlay * mask, 0.0, 1.0)

    circle = _get_circle_mask()
    arr = np.clip(arr, 0.0, 1.0) * circle
    if was_3d:
        arr = arr[None, :, :]  # (H,W) → (1,H,W)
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
            arr = _apply_online_augment(arr, self._rng, label)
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
# Teacher / Student models
# ---------------------------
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

        if freeze_backbone:
            for p in self.feat.parameters():
                p.requires_grad = False

    def forward(self, x):
        x = self.feat(x)
        x = self.pool(x)
        x = self.shared(x)
        return self.cls_head(x)


class TeacherWrapper(nn.Module):
    """Loads the original V2 teacher checkpoint and exposes classification logits."""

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
# Student: V3-Small + ReLU6 + width_mult
# ---------------------------
def _replace_hardswish_with_relu6(model: nn.Module) -> nn.Module:
    """递归替换 backbone 内所有 Hardswish 为 ReLU6（MCU INT8 量化友好）。"""
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Hardswish):
            setattr(model, name, nn.ReLU6(inplace=True))
        else:
            _replace_hardswish_with_relu6(child)
    return model


def _remove_se(model: nn.Module) -> int:
    """递归把所有 SqueezeExcitation 替换为 Identity，返回禁用数量。"""
    count = 0
    for name, child in list(model.named_children()):
        if type(child).__name__ == "SqueezeExcitation":
            setattr(model, name, nn.Identity())
            count += 1
        else:
            count += _remove_se(child)
    return count


class V3SmallReLU6Student(nn.Module):
    """MobileNetV3Small + Hardswish→ReLU6 + 无SE + 首层 1ch + 双头。

    MCU 友好：
    - ReLU6 在 INT8 域内直接完成，Conv 可吸收融合 → 零 Q/DQ 开销
    - SE 模块在构建时即替换为 Identity（训练时就没有，导出自然干净）
    """

    def __init__(self, num_classes: int = NUM_CLASSES, width_mult: float = 0.5):
        super().__init__()
        base = models.mobilenet_v3_small(weights=None, width_mult=width_mult)

        # 首层 3ch → 1ch 灰度适配
        first_conv = base.features[0][0]
        new_conv = nn.Conv2d(
            1, first_conv.out_channels,
            kernel_size=first_conv.kernel_size,
            stride=first_conv.stride,
            padding=first_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            new_conv.weight.copy_(first_conv.weight.mean(dim=1, keepdim=True))
        base.features[0][0] = new_conv

        # Hardswish → ReLU6
        base.features = _replace_hardswish_with_relu6(base.features)
        # SE → Identity（构建时即移除，训练全程无 SE）
        self._n_se_disabled = _remove_se(base.features)

        last_ch = base.classifier[0].in_features
        self.feat = base.features
        self.pool = base.avgpool
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(last_ch, 128),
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
    """Knowledge-distillation wrapper.

    Loss = alpha * soft_ordinal_CE
         + (1-alpha) * T^2 * KL(teacher/T || student/T)
         + reg_weight * MSE(reg)
    """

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

    def distill_loss(self, x_student, x_teacher, y_true, kd_weight_scale: float = 1.0):
        student_logits, student_reg = self.student(x_student)

        soft_targets = SOFT_CLASS_PROBS[y_true].to(student_logits.device)
        log_prob = F.log_softmax(student_logits, dim=1)
        soft_ce_loss = -(soft_targets * log_prob).sum(dim=1).mean()

        if kd_weight_scale > 0:
            with torch.no_grad():
                teacher_logits = self.teacher(x_teacher)
            kl_loss = self.kl_loss_fn(
                F.log_softmax(student_logits / self.temperature, dim=1),
                F.softmax(teacher_logits / self.temperature, dim=1),
            )
        else:
            kl_loss = student_logits.new_zeros(())

        reg_loss = F.mse_loss(student_reg, REG_TARGETS[y_true].to(student_logits.device))
        ce_weight = self.alpha if kd_weight_scale > 0 else 1.0
        kd_weight = (1.0 - self.alpha) * kd_weight_scale
        loss = (
            ce_weight * soft_ce_loss
            + kd_weight * (self.temperature ** 2) * kl_loss
            + REG_LOSS_WEIGHT * reg_loss
        )
        return loss, soft_ce_loss.detach(), kl_loss.detach(), reg_loss.detach(), student_logits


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


def summarize_per_class(conf_mat: np.ndarray) -> str:
    per_class_acc = []
    for cls_id in range(NUM_CLASSES):
        total_cls = conf_mat[cls_id].sum()
        hit_cls = conf_mat[cls_id, cls_id]
        per_class_acc.append(f"{cls_id}:{(hit_cls / total_cls):.3f}" if total_cls > 0 else f"{cls_id}:nan")
    return " ".join(per_class_acc)


def _safe_recall(conf_mat: np.ndarray, cls_id: int) -> float:
    total_cls = conf_mat[cls_id].sum()
    if total_cls <= 0:
        return 0.0
    return float(conf_mat[cls_id, cls_id]) / float(total_cls)


def board_style_class(logits: np.ndarray, reg: float) -> tuple[int, int]:
    logits = logits.astype(np.float32).copy()
    logits[3] += DEPLOY_FULL_LOGIT_BIAS
    raw = int(np.argmax(logits))
    final = raw
    if raw in (1, 2, 3):
        if raw == 3 and reg >= DEPLOY_RAW_FULL_KEEP_REG:
            final = 3
        elif reg >= DEPLOY_HALF_FULL_SPLIT:
            final = 3
        elif raw == 2 and reg >= DEPLOY_RAW_HALF_KEEP_REG:
            final = 2
        elif reg >= DEPLOY_LOW_HALF_SPLIT:
            final = 2
        else:
            final = 1
    return raw, final


@dataclass
class EvalResult:
    loss: float
    raw_acc: float
    raw_conf_mat: np.ndarray
    deploy_acc: float
    deploy_conf_mat: np.ndarray
    false_continue: int
    false_stop: int
    half_recall: float
    full_recall: float
    abnormal_recall: float


def better_eval(current: EvalResult, best: EvalResult | None) -> bool:
    if best is None:
        return True
    current_key = (
        -current.false_continue,
        current.abnormal_recall,
        current.full_recall,
        current.half_recall,
        current.deploy_acc,
        -current.false_stop,
        -current.loss,
        current.raw_acc,
    )
    best_key = (
        -best.false_continue,
        best.abnormal_recall,
        best.full_recall,
        best.half_recall,
        best.deploy_acc,
        -best.false_stop,
        -best.loss,
        best.raw_acc,
    )
    return current_key > best_key


def summarize_best_result(best_epoch: int, best_result: EvalResult) -> str:
    return (
        f"Best epoch: {best_epoch}\n"
        f"Best val loss: {best_result.loss:.4f}\n"
        f"Best raw acc: {best_result.raw_acc:.4f}\n"
        f"Best deploy acc: {best_result.deploy_acc:.4f}\n"
        f"Best deploy stop_err: false_continue={best_result.false_continue} false_stop={best_result.false_stop}\n"
        f"Best deploy recalls: half={best_result.half_recall:.3f} full={best_result.full_recall:.3f} abnormal={best_result.abnormal_recall:.3f}\n"
        f"Best raw per-class acc: [{summarize_per_class(best_result.raw_conf_mat)}]\n"
        f"Best deploy per-class acc: [{summarize_per_class(best_result.deploy_conf_mat)}]\n"
        f"Best deploy conf_mat:\n{summarize_confusion_matrix(best_result.deploy_conf_mat)}\n"
    )


def make_teacher_input(x: torch.Tensor) -> torch.Tensor:
    # Teacher and student share the same normalized npy convention.
    return x


def make_student_input(x: torch.Tensor) -> torch.Tensor:
    return x


# ---------------------------
# Training / evaluation
# ---------------------------
def evaluate(distiller: Distiller, loader: DataLoader) -> EvalResult:
    distiller.eval()
    raw_correct = 0
    deploy_correct = 0
    total = 0
    total_loss = 0.0
    raw_conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    deploy_conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    ce_loss_fn = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True).float()
            y = y.to(DEVICE, non_blocking=True)
            x_student = make_student_input(x)
            logits, reg = distiller.student(x_student)
            loss = ce_loss_fn(logits, y)
            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            raw_correct += (pred == y).sum().item()
            total += x.size(0)
            y_np = y.detach().cpu().numpy()
            p_np = pred.detach().cpu().numpy()
            logits_np = logits.detach().cpu().numpy()
            reg_np = reg.detach().cpu().view(-1).numpy()
            for idx, (yt, pt) in enumerate(zip(y_np, p_np)):
                raw_conf_mat[int(yt), int(pt)] += 1
                _, deploy_pred = board_style_class(logits_np[idx], float(np.clip(reg_np[idx], 0.0, 1.0)))
                deploy_conf_mat[int(yt), int(deploy_pred)] += 1
                deploy_correct += int(int(deploy_pred) == int(yt))

    false_continue = int(deploy_conf_mat[2, 0] + deploy_conf_mat[2, 1]
                         + deploy_conf_mat[3, 0] + deploy_conf_mat[3, 1]
                         + deploy_conf_mat[4, 0] + deploy_conf_mat[4, 1])
    false_stop = int(deploy_conf_mat[0, 2:].sum() + deploy_conf_mat[1, 2:].sum())
    return EvalResult(
        loss=total_loss / max(total, 1),
        raw_acc=raw_correct / max(total, 1),
        raw_conf_mat=raw_conf_mat,
        deploy_acc=deploy_correct / max(total, 1),
        deploy_conf_mat=deploy_conf_mat,
        false_continue=false_continue,
        false_stop=false_stop,
        half_recall=_safe_recall(deploy_conf_mat, 2),
        full_recall=_safe_recall(deploy_conf_mat, 3),
        abnormal_recall=_safe_recall(deploy_conf_mat, 4),
    )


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


def train_one_epoch(distiller: Distiller, loader: DataLoader,
                    optimizer: torch.optim.Optimizer,
                    kd_weight_scale: float) -> tuple[float, float, float, float, float]:
    distiller.train()
    distiller.teacher.eval()
    total_loss = 0.0
    total_ce = 0.0
    total_kl = 0.0
    total_reg = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True).float()
        y = y.to(DEVICE, non_blocking=True)
        x_student = make_student_input(x)
        x_teacher = make_teacher_input(x)

        optimizer.zero_grad(set_to_none=True)
        loss, ce_loss, kl_loss, reg_loss, student_logits = distiller.distill_loss(
            x_student, x_teacher, y, kd_weight_scale=kd_weight_scale
        )
        loss.backward()
        if GRAD_CLIP_NORM > 0:
            torch.nn.utils.clip_grad_norm_(distiller.student.parameters(), max_norm=GRAD_CLIP_NORM)
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        total_ce += ce_loss.item() * x.size(0)
        total_kl += kl_loss.item() * x.size(0)
        total_reg += reg_loss.item() * x.size(0)
        pred = student_logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)

    n = max(total, 1)
    return total_loss / n, total_ce / n, total_kl / n, total_reg / n, correct / n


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
        output_names=["logits", "reg"],
        dynamic_axes=None,
    )
    print(f"ONNX export finished: {onnx_path.resolve()}")


# ---------------------------
# 预训练权重截断加载
# ---------------------------
def truncate_state_dict(ckpt_sd: dict, student_sd: dict) -> dict:
    """将大模型（w=1.0）的 state_dict 截断适配到小模型（w<1.0）。

    规则：
    - 对每个维度取 min(ckpt_size, student_size)，即自动截断。
    - 首层 feat.0.0.weight 特殊处理：3ch → 1ch（平均）。
    - 共享层/分类头不加载（随机初始化）。
    """
    result = {}
    for key, student_tensor in student_sd.items():
        if key not in ckpt_sd:
            continue  # 不在 checkpoint 中的 key → 保持随机初始化

        ckpt_tensor = ckpt_sd[key]

        # 首层第一卷积：3ch → 1ch 平均
        if key == "feat.0.0.weight" and ckpt_tensor.shape[1] == 3 and student_tensor.shape[1] == 1:
            ckpt_tensor = ckpt_tensor.mean(dim=1, keepdim=True)

        # 截断每个维度（自动处理 conv/BN/linear）
        if ckpt_tensor.shape != student_tensor.shape:
            slices = tuple(
                slice(0, min(c, s))
                for c, s in zip(ckpt_tensor.shape, student_tensor.shape)
            )
            ckpt_tensor = ckpt_tensor[slices].contiguous()

        result[key] = ckpt_tensor.clone()
    return result


def load_pretrained_weights(student: nn.Module, ckpt_path: Path):
    """从 99.38% V3-Small w=1.0 checkpoint 截断加载预训练权重。"""
    print(f"[pretrained] Loading from {ckpt_path}")
    obj = torch.load(ckpt_path, map_location="cpu")
    if isinstance(obj, dict):
        ckpt_sd = obj
        for key in ("student_state_dict", "state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                ckpt_sd = obj[key]
                break
    else:
        ckpt_sd = obj.state_dict() if hasattr(obj, "state_dict") else {}

    student_sd = student.state_dict()
    truncated_sd = truncate_state_dict(ckpt_sd, student_sd)

    n_loaded = len(truncated_sd)
    n_skipped = len(student_sd) - n_loaded
    print(f"[pretrained] Loaded {n_loaded}/{len(student_sd)} keys "
          f"(skipped {n_skipped} — shared/cls/reg heads)")
    student.load_state_dict(truncated_sd, strict=False)


def load_imagenet_weights(student):
    """从 torchvision 官方 ImageNet 预训练权重初始化学生。"""
    from torchvision import models as tv_models
    print("[pretrained] Loading from ImageNet (IMAGENET1K_V1)")
    full = tv_models.mobilenet_v3_small(
        weights=tv_models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    ckpt_sd = {}
    for k, v in full.state_dict().items():
        nk = k.replace("features.", "feat.", 1) if k.startswith("features.") else k
        if nk.startswith("classifier."):
            continue
        ckpt_sd[nk] = v
    sd = student.state_dict()
    tsd = truncate_state_dict(ckpt_sd, sd)
    n = len(tsd)
    print(f"[pretrained] Loaded {n}/{len(sd)} keys (skipped {len(sd)-n})")
    student.load_state_dict(tsd, strict=False)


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
        raise RuntimeError(
            "Teacher validation accuracy is too low. Check teacher checkpoint/input normalization."
        )

    student = V3SmallReLU6Student(num_classes=NUM_CLASSES, width_mult=WIDTH_MULT).to(DEVICE)
    n_params = sum(p.numel() for p in student.parameters())
    n_relu6 = sum(1 for m in student.modules() if isinstance(m, nn.ReLU6))
    n_hw = sum(1 for m in student.modules() if isinstance(m, nn.Hardswish))
    n_se = sum(1 for m in student.modules() if "SqueezeExcitation" in type(m).__name__)
    n_se_disabled = getattr(student, "_n_se_disabled", 0)
    print(f"Student params: {n_params:,} (width_mult={WIDTH_MULT}) "
          f"ReLU6={n_relu6} Hardswish={n_hw} SE={n_se} SE_disabled={n_se_disabled}")

    # 预训练权重加载（默认 IMAGENET，可选指定 checkpoint 文件）
    pretrain_src = os.getenv("PRETRAINED_CKPT", "IMAGENET")
    pretrain_src = os.getenv("PRETRAINED_CKPT", "IMAGENET")
    if pretrain_src.upper() == "IMAGENET" or pretrain_src == "1":
        load_imagenet_weights(student)
    elif Path(pretrain_src).exists():
        load_pretrained_weights(student, Path(pretrain_src))

    train_counts = np.bincount([label for _, label in train_ds.samples], minlength=NUM_CLASSES)
    val_counts = np.bincount([label for _, label in val_ds.samples], minlength=NUM_CLASSES)
    print(f"Train counts: {train_counts.tolist()}")
    print(f"Val counts:   {val_counts.tolist()}")
    print(
        "Deploy metric config: "
        f"low_half={DEPLOY_LOW_HALF_SPLIT:.3f} "
        f"half_full={DEPLOY_HALF_FULL_SPLIT:.3f} "
        f"raw_half_keep={DEPLOY_RAW_HALF_KEEP_REG:.3f} "
        f"raw_full_keep={DEPLOY_RAW_FULL_KEEP_REG:.3f} "
        f"full_bias={DEPLOY_FULL_LOGIT_BIAS:.3f}"
    )
    print(
        "Loss config: "
        f"alpha={ALPHA:.3f} "
        f"ordinal_smoothing={ORDINAL_SMOOTHING:.3f} "
        f"kd_disable_last_n={KD_DISABLE_LAST_N} "
        f"reg_weight={REG_LOSS_WEIGHT:.3f}"
    )
    print(
        "Aug config: "
        f"blur_p={AUG_BLUR_P:.2f} noise_p={AUG_NOISE_P:.2f} "
        f"occlude_p={AUG_OCCLUDE_P:.2f} occlude_on_normal={int(AUG_OCCLUDE_ON_NORMAL)} "
        f"reflection_p={AUG_REFLECTION_P:.2f}"
    )

    distiller = Distiller(student=student, teacher=teacher,
                          temperature=TEMPERATURE, alpha=ALPHA).to(DEVICE)

    optimizer = torch.optim.Adam(distiller.student.parameters(),
                                 lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_result: EvalResult | None = None
    best_epoch = 0
    bad_epochs = 0
    log_lines = []

    REVIEWED_ROOT.mkdir(parents=True, exist_ok=True)
    REVIEWED_VAL_ROOT.mkdir(parents=True, exist_ok=True)
    TRAIN_LOG_TXT.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        kd_weight_scale = 0.0 if (KD_DISABLE_LAST_N > 0 and epoch > EPOCHS - KD_DISABLE_LAST_N) else 1.0
        train_loss, train_ce, train_kl, train_reg, train_acc = train_one_epoch(
            distiller, train_loader, optimizer, kd_weight_scale=kd_weight_scale
        )
        eval_result = evaluate(distiller, val_loader)

        epoch_log = (
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} ce={train_ce:.4f} kl={train_kl:.4f} reg={train_reg:.4f} "
            f"train_acc={train_acc:.4f} kd={'on' if kd_weight_scale > 0 else 'off'} | "
            f"val_loss={eval_result.loss:.4f} raw_acc={eval_result.raw_acc:.4f} deploy_acc={eval_result.deploy_acc:.4f} | "
            f"stop_err(fc={eval_result.false_continue} fs={eval_result.false_stop}) "
            f"deploy_recalls[h={eval_result.half_recall:.3f} f={eval_result.full_recall:.3f} a={eval_result.abnormal_recall:.3f}] | "
            f"deploy_per_cls=[{summarize_per_class(eval_result.deploy_conf_mat)}]"
        )
        print(epoch_log)
        print(summarize_confusion_matrix(eval_result.deploy_conf_mat))
        log_lines.append(epoch_log)
        log_lines.append(summarize_confusion_matrix(eval_result.deploy_conf_mat))

        if better_eval(eval_result, best_result):
            best_result = eval_result
            best_epoch = epoch
            bad_epochs = 0
            STUDENT_CKPT.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "student_state_dict": distiller.student.state_dict(),
                    "epoch": epoch,
                    "val_loss": eval_result.loss,
                    "raw_acc": eval_result.raw_acc,
                    "deploy_acc": eval_result.deploy_acc,
                    "false_continue": eval_result.false_continue,
                    "false_stop": eval_result.false_stop,
                },
                STUDENT_CKPT,
            )
        else:
            bad_epochs += 1
            if epoch >= EARLY_STOP_MIN_EPOCH and bad_epochs >= EARLY_STOP_PATIENCE:
                print("Early stopping triggered.")
                log_lines.append("Early stopping triggered.")
                break

    # Load best student and export pure float32 ONNX
    if best_result is None:
        raise RuntimeError("Training finished without producing a best checkpoint.")
    checkpoint = torch.load(STUDENT_CKPT, map_location="cpu")
    distiller.student.load_state_dict(checkpoint["student_state_dict"])
    export_student_onnx(distiller.student, STUDENT_ONNX)

    summary = summarize_best_result(best_epoch, best_result)
    print("\n" + summary)
    log_lines.append("")
    log_lines.append(summary)
    with open(TRAIN_LOG_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    print(f"Training summary saved to: {TRAIN_LOG_TXT.resolve()}")


if __name__ == "__main__":
    main()
