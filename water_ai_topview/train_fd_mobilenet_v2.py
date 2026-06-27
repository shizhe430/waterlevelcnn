# -*- coding: utf-8 -*-
"""FD-MobileNet v2: 特征蒸馏 (Feature-level Distillation) + V2 教师。

相对 v1 (train_fd_mobilenet.py) 的关键改进
----------------------------------------
1. 特征层对齐 —— 教师 backbone GAP 特征 (1280维) → 投影 → 学生特征 → MSE 对齐
2. 更高蒸馏温度 T=4.0 —— 软标签更均匀，传递更多暗知识
3. 余弦退火 LR （从 5e-4 降到 1e-6，含 5 epoch warmup）
4. 更强数据增强 —— gamma + 随机亮度/对比度
5. 稍大宽度 width_mult=0.35 (原 0.25) —— 更多容量但预测 ~50-70ms

Loss = alpha * soft_ordinal_CE
     + (1-alpha) * T^2 * KL(teacher||student)
     + reg_weight * MSE(reg)
     + feat_weight * MSE(proj(teacher_feat), student_feat)    ← 新增

Teacher: MobileNetV2（best_teacher_v2.pth，~91% 新照片）
Student: FD-MobileNet，width_mult=0.35，全 ReLU6，无 SE，无残差

用法
----
python train_fd_mobilenet_v2.py
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torch.utils.data import DataLoader, Dataset
from torchvision import models

# ---------------------------
# Configuration
# ---------------------------
IMG_SIZE = 224
NUM_CLASSES = 5
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
EPOCHS = int(os.getenv("EPOCHS", "60"))                     # 全微调 epoch（Stage 2）
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "5e-5"))    # 微调小学习率
MIN_LR = float(os.getenv("MIN_LR", "1e-7"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "2e-4"))
GRAD_CLIP_NORM = float(os.getenv("GRAD_CLIP_NORM", "1.0"))

TEMPERATURE = float(os.getenv("TEMPERATURE", "4.0"))       # ↑ 从 2.0 提升到 4.0
ALPHA = float(os.getenv("ALPHA", "0.7"))                   # 软标签 CE 权重
WIDTH_MULT = float(os.getenv("WIDTH_MULT", "0.35"))        # ↑ 从 0.25 提升到 0.35
REG_LOSS_WEIGHT = float(os.getenv("REG_LOSS_WEIGHT", "0.15"))
FEAT_LOSS_WEIGHT = float(os.getenv("FEAT_LOSS_WEIGHT", "0.20"))  # ← 特征对齐权重

WARMUP_EPOCHS = 5
SEED = int(os.getenv("SEED", "42"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data directories
REVIEWED_ROOT = Path(os.getenv("REVIEWED_ROOT", "processed_dataset_v3_selected_train"))
REVIEWED_VAL_ROOT = Path(os.getenv("REVIEWED_VAL_ROOT", "processed_dataset_v3_selected_test"))

# Checkpoints / exports
TEACHER_CKPT = Path(os.getenv("TEACHER_CKPT", "best_teacher_v2.pth"))
STUDENT_CKPT = Path(os.getenv("STUDENT_CKPT", "workspace/best_fd_mobilenet_v2.pth"))
STUDENT_ONNX = Path(os.getenv("STUDENT_ONNX", "workspace/fd_mobilenet_v2_float32.onnx"))
TRAIN_LOG_TXT = Path(os.getenv("TRAIN_LOG_TXT", "workspace/train_log_fd_mobilenet_v2.txt"))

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
# Augmentation (增强版)
# ---------------------------
AUG_GAMMA = float(os.getenv("AUG_GAMMA", "0.35"))         # ↑ 从 0.3 提升到 0.35
AUG_BRIGHTNESS = float(os.getenv("AUG_BRIGHTNESS", "0.15"))  # 新增: 亮度扰动


def _apply_online_augment(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """应用 gamma + 亮度/对比度增强，模拟不同光照条件。"""
    mask = (arr > 0.0).astype(np.float32)
    if mask.sum() == 0:
        return np.clip(arr, 0.0, 1.0)

    # 1) 随机 gamma 校正
    if AUG_GAMMA > 0:
        gamma = rng.uniform(max(0.35, 1.0 - AUG_GAMMA), min(2.8, 1.0 + AUG_GAMMA))
        arr = np.power(np.clip(arr, 0.0, 1.0), gamma)

    # 2) 随机亮度/对比度 (仅作用于有内容区域)
    if AUG_BRIGHTNESS > 0 and rng.random() < 0.5:
        # 亮度缩放
        scale = rng.uniform(1.0 - AUG_BRIGHTNESS, 1.0 + AUG_BRIGHTNESS)
        arr = arr * scale
        # 对比度 (以均值中心缩放)
        if rng.random() < 0.5:
            mean_val = arr[mask > 0].mean()
            contrast = rng.uniform(0.85, 1.15)
            arr = (arr - mean_val) * contrast + mean_val

    arr = np.clip(arr, 0.0, 1.0)
    arr = arr * mask  # 保持圆形外为零
    return arr


# ---------------------------
# Dataset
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
            raise FileNotFoundError(f"No .npy files under {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        elif arr.ndim == 3 and arr.shape[-1] == 1:
            arr = np.transpose(arr, (2, 0, 1))
        if self.augment:
            arr = _apply_online_augment(arr, self._rng)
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
# Teacher (V2 backbone，暴露 GAP 特征用于对齐)
# ---------------------------
class WaterCNNTeacher(nn.Module):
    """V2 教师。forward 返回 logits。

    get_feature(x) 返回 1280-dim GAP 特征，用于特征对齐。
    """

    def __init__(self):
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
        self.reg_head = nn.Linear(128, 1)  # 匹配原始 checkpoint

    def forward(self, x):
        x = self.feat(x)
        x = self.pool(x)
        x = self.shared(x)
        return self.cls_head(x)

    def get_features(self, x):
        """返回 backbone GAP 后的 1280-dim 特征向量 (teacher_dim)。"""
        x = self.feat(x)
        x = self.pool(x)
        return x.flatten(1)  # [B, 1280]

    def forward_with_features(self, x):
        x = self.feat(x)
        x = self.pool(x)
        feat = x.flatten(1)
        shared_out = self.shared(feat)
        logits = self.cls_head(shared_out)
        return logits, feat


class TeacherWrapper(nn.Module):
    """加载 best_teacher_v2.pth，暴露 forward + get_features。"""

    def __init__(self, ckpt_path: Path):
        super().__init__()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Teacher checkpoint: {ckpt_path}")
        obj = torch.load(ckpt_path, map_location="cpu")
        if isinstance(obj, nn.Module):
            self.model = obj
        elif isinstance(obj, dict):
            self.model = WaterCNNTeacher()
            state = obj.get("state_dict", obj)
            # 处理可能包装的关键字
            for k in ("model", "teacher", "net"):
                if k in obj and isinstance(obj[k], dict):
                    state = obj[k]
                    break
            self.model.load_state_dict(state, strict=False)
        else:
            raise TypeError(f"Unsupported teacher format: {type(obj)!r}")
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, (tuple, list)):
            return out[0]
        return out

    def get_features(self, x):
        return self.model.get_features(x)


# ---------------------------
# FD-MobileNet student
# ---------------------------
class DepthSeparableConv(nn.Module):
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
    """FD-MobileNet，暴露 get_features() 用于特征对齐。"""

    def __init__(self, num_classes: int = NUM_CLASSES, width_mult: float = 0.35):
        super().__init__()
        base = [32, 64, 128, 256, 512, 1024]
        ch = [max(8, int(c * width_mult)) for c in base]
        self.student_feat_dim = ch[5]  # 学生 GAP 后的特征维度，供投影器使用

        layers: list[nn.Module] = [
            nn.Conv2d(1, ch[0], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ch[0]),
            nn.ReLU6(inplace=True),
            DepthSeparableConv(ch[0], ch[1], stride=2),
            DepthSeparableConv(ch[1], ch[2], stride=2),
            DepthSeparableConv(ch[2], ch[3], stride=2),   # 32x 下采样完成
        ]
        for _ in range(5):
            layers.append(DepthSeparableConv(ch[3], ch[3], stride=1))
        layers.append(DepthSeparableConv(ch[3], ch[4], stride=1))
        layers.append(nn.Conv2d(ch[4], ch[5], kernel_size=1, stride=1, bias=False))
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
        feat = self.feat(x)
        pooled = self.pool(feat)
        flat = pooled.flatten(1)
        shared_out = self.shared(flat)
        cls_logits = self.cls_head(shared_out)
        reg = torch.sigmoid(self.reg_head(shared_out)).squeeze(1)
        return cls_logits, reg

    def get_features(self, x):
        """返回 GAP 后的学生特征向量 (student_feat_dim 维)。"""
        feat = self.feat(x)
        pooled = self.pool(feat)
        return pooled.flatten(1)


# ---------------------------
# 特征投影器 (teacher 1280-dim → student_feat_dim)
# ---------------------------
class FeatureProjector(nn.Module):
    """将教师 1280-dim GAP 特征投影到学生特征空间。"""

    def __init__(self, teacher_dim: int = 1280, student_dim: int = 384):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(teacher_dim, max(student_dim, 256)),
            nn.BatchNorm1d(max(student_dim, 256)),
            nn.ReLU(inplace=True),
            nn.Linear(max(student_dim, 256), student_dim),
            nn.BatchNorm1d(student_dim),
        )

    def forward(self, teacher_feat: torch.Tensor) -> torch.Tensor:
        return self.proj(teacher_feat)


# ---------------------------
# Distiller (含特征对齐)
# ---------------------------
class Distiller(nn.Module):
    """蒸馏 + 特征对齐。"""

    def __init__(self, student: nn.Module, teacher: nn.Module,
                 projector: nn.Module, temperature: float = 4.0,
                 alpha: float = 0.7, feat_weight: float = 0.20):
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.projector = projector
        self.temperature = temperature
        self.alpha = alpha
        self.feat_weight = feat_weight
        self.kl_loss_fn = nn.KLDivLoss(reduction="batchmean")
        self.mse_loss_fn = nn.MSELoss()

    def forward(self, x):
        cls_logits, _ = self.student(x)
        return cls_logits

    def distill_loss(self, x_student, x_teacher, y_true):
        # Teacher forward (frozen)
        with torch.no_grad():
            teacher_logits = self.teacher(x_teacher)
            teacher_feat = self.teacher.get_features(x_teacher)  # [B, 1280]

        # Student forward
        student_logits, student_reg = self.student(x_student)
        student_feat = self.student.get_features(x_student)      # [B, student_dim]

        # --- 分类损失 ---
        soft_targets = SOFT_CLASS_PROBS[y_true].to(student_logits.device)
        log_prob = F.log_softmax(student_logits, dim=1)
        soft_ce_loss = -(soft_targets * log_prob).sum(dim=1).mean()

        # --- KL 蒸馏损失 ---
        kl_loss = self.kl_loss_fn(
            F.log_softmax(student_logits / self.temperature, dim=1),
            F.softmax(teacher_logits / self.temperature, dim=1),
        )

        # --- 回归损失 ---
        reg_loss = F.mse_loss(student_reg, REG_TARGETS[y_true].to(student_logits.device))

        # --- 特征对齐损失 (新) ---
        projected_teacher_feat = self.projector(teacher_feat)  # [B, student_dim]
        feat_loss = self.mse_loss_fn(projected_teacher_feat, student_feat)

        # --- 总损失 ---
        loss = (self.alpha * soft_ce_loss
                + (1.0 - self.alpha) * (self.temperature ** 2) * kl_loss
                + REG_LOSS_WEIGHT * reg_loss
                + self.feat_weight * feat_loss)

        return loss, soft_ce_loss.detach(), kl_loss.detach(), feat_loss.detach(), student_logits


# ---------------------------
# LR warmup + CosineAnnealing
# ---------------------------
def get_cosine_warmup_scheduler(optimizer, warmup_epochs, total_epochs, min_lr=1e-6):
    """5 epoch linear warmup → cosine annealing to min_lr."""
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(cosine_decay, min_lr / LEARNING_RATE)
    return LambdaLR(optimizer, lr_lambda)


# ---------------------------
# 数据 / 评估 / 训练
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
        + summarize_confusion_matrix(best_conf_mat) + "\n"
    )


def evaluate(distiller, loader):
    distiller.eval()
    correct, total, total_loss = 0, 0, 0.0
    conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    ce_loss_fn = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True).float()
            y = y.to(DEVICE, non_blocking=True)
            logits, _ = distiller.student(x)
            loss = ce_loss_fn(logits, y)
            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += x.size(0)
            for yt, pt in zip(y.cpu().numpy(), pred.cpu().numpy()):
                conf_mat[int(yt), int(pt)] += 1
    return total_loss / max(total, 1), correct / max(total, 1), conf_mat


def evaluate_teacher(teacher, loader):
    teacher.eval()
    ce_loss_fn = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0
    conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True).float()
            y = y.to(DEVICE, non_blocking=True)
            logits = teacher(x)
            loss = ce_loss_fn(logits, y)
            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += x.size(0)
            for yt, pt in zip(y.cpu().numpy(), pred.cpu().numpy()):
                conf_mat[int(yt), int(pt)] += 1
    return total_loss / max(total, 1), correct / max(total, 1), conf_mat


def train_one_epoch(distiller, loader, optimizer, scheduler=None):
    distiller.train()
    distiller.teacher.eval()
    total_loss, total_ce, total_kl, total_feat = 0.0, 0.0, 0.0, 0.0
    correct, total = 0, 0
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True).float()
        y = y.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss, ce_loss, kl_loss, feat_loss, student_logits = distiller.distill_loss(x, x, y)
        loss.backward()
        if GRAD_CLIP_NORM > 0:
            torch.nn.utils.clip_grad_norm_(distiller.student.parameters(), max_norm=GRAD_CLIP_NORM)
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        total_ce += ce_loss.item() * x.size(0)
        total_kl += kl_loss.item() * x.size(0)
        total_feat += feat_loss.item() * x.size(0)
        pred = student_logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += x.size(0)
    if scheduler is not None:
        scheduler.step()
    n = max(total, 1)
    return total_loss / n, total_ce / n, total_kl / n, total_feat / n, correct / n


# ---------------------------
# ONNX export
# ---------------------------
def export_student_onnx(student, onnx_path):
    student.eval()
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 1, IMG_SIZE, IMG_SIZE, device=DEVICE)
    torch.onnx.export(
        student.cpu(), dummy.cpu(), str(onnx_path),
        export_params=True, opset_version=13, do_constant_folding=True,
        input_names=["input"], output_names=["logits", "reg"], dynamic_axes=None,
    )
    print(f"ONNX: {onnx_path.resolve()}")


# ---------------------------
# Main
# ---------------------------
def main():
    train_loader, val_loader, train_ds, val_ds = build_datasets()

    # --- Teacher ---
    teacher = TeacherWrapper(TEACHER_CKPT).to(DEVICE)
    teacher.eval()
    t_loss, t_acc, t_cm = evaluate_teacher(teacher, val_loader)
    print(f"Teacher val_loss={t_loss:.4f} acc={t_acc:.4f}")
    print(summarize_confusion_matrix(t_cm))
    if t_acc < 0.2:
        raise RuntimeError("Teacher accuracy too low.")

    # --- Student ---
    student = FDMobileNet(num_classes=NUM_CLASSES, width_mult=WIDTH_MULT).to(DEVICE)
    n_params = sum(p.numel() for p in student.parameters())
    sd = student.student_feat_dim
    print(f"Student params={n_params:,} width_mult={WIDTH_MULT} feat_dim={sd}")

    # --- 预训练权重加载（方案A：通道平均，部署零改动） ---
    PRETRAINED_CKPT = Path(os.getenv("PRETRAINED_CKPT", "best_teacher_v2.pth"))
    if PRETRAINED_CKPT.exists():
        from pretrained_utils import load_mobilenetv2_pretrained
        _ = load_mobilenetv2_pretrained(student, ckpt_path=PRETRAINED_CKPT)
    else:
        print(f"[skip pretrained] {PRETRAINED_CKPT} not found")

    # --- Projector ---
    projector = FeatureProjector(teacher_dim=1280, student_dim=sd).to(DEVICE)
    n_proj = sum(p.numel() for p in projector.parameters())
    print(f"Projector params={n_proj:,}")

    # --- Weights ---
    class_weights = compute_class_weights(train_ds)
    print(f"Class weights: {[f'{w:.3f}' for w in class_weights.tolist()]}")

    # --- Distiller ---
    distiller = Distiller(
        student=student, teacher=teacher, projector=projector,
        temperature=TEMPERATURE, alpha=ALPHA, feat_weight=FEAT_LOSS_WEIGHT,
    ).to(DEVICE)

    # --- 两阶段微调：Stage1 冻层 + Stage2 全微调 ---
    from pretrained_utils import freeze_backbone_ratio, unfreeze_all, create_finetune_optimizer

    # 冻结底部 70% 层
    freeze_backbone_ratio(distiller.student, freeze_ratio=0.7)
    optimizer = create_finetune_optimizer(
        distiller.student, lr=5e-5, weight_decay=WEIGHT_DECAY)
    # 投影器加额外参数组
    optimizer.add_param_group(
        {"params": distiller.projector.parameters(), "lr": 1.5e-4})
    FINETUNE_EPOCHS = int(os.getenv("FINETUNE_EPOCHS", "15"))

    # Stage 1 scheduler（余弦退火，小幅调整）
    scheduler1 = get_cosine_warmup_scheduler(optimizer, 3, FINETUNE_EPOCHS, 1e-6)

    # --- Training loop ---
    best_val_acc, best_epoch = 0.0, 0
    best_conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    patience, bad_epochs = 10, 0
    log_lines = []
    REVIEWED_ROOT.mkdir(parents=True, exist_ok=True)
    REVIEWED_VAL_ROOT.mkdir(parents=True, exist_ok=True)
    TRAIN_LOG_TXT.parent.mkdir(parents=True, exist_ok=True)

    for phase, ep_max, sched, frozen_note in [
        ("Stage1: frozen", FINETUNE_EPOCHS, scheduler1, "frozen 70%"),
        ("Stage2: full", EPOCHS, None, "unfrozen"),
    ]:
        if phase.startswith("Stage2"):
            print(f"\n{'='*60}")
            print(f"Stage 2: Unfreeze all layers, full fine-tune")
            print(f"{'='*60}")
            unfreeze_all(distiller.student)
            optimizer = create_finetune_optimizer(
                distiller.student, lr=2e-5, weight_decay=WEIGHT_DECAY)
            optimizer.add_param_group(
                {"params": distiller.projector.parameters(), "lr": 6e-5})
            sched = get_cosine_warmup_scheduler(optimizer, 2, ep_max - FINETUNE_EPOCHS, 1e-7)

        for epoch in range(1, ep_max + 1):
            if phase.startswith("Stage2"):
                epoch_global = FINETUNE_EPOCHS + epoch
            else:
                epoch_global = epoch

            train_loss, train_ce, train_kl, train_feat, train_acc = train_one_epoch(
                distiller, train_loader, optimizer, sched)
            val_loss, val_acc, conf_mat = evaluate(distiller, val_loader)

            per_class_acc = []
            for cls_id in range(NUM_CLASSES):
                tc = conf_mat[cls_id].sum()
                hc = conf_mat[cls_id, cls_id]
                per_class_acc.append(f"{cls_id}:{(hc / tc):.3f}" if tc > 0 else f"{cls_id}:nan")

            cur_lr = optimizer.param_groups[0]["lr"]
            epoch_log = (
                f"E{epoch_global:03d}/{EPOCHS+FINETUNE_EPOCHS} [{frozen_note}] | "
                f"trL={train_loss:.4f} ce={train_ce:.4f} kl={train_kl:.4f} feat={train_feat:.4f} "
                f"trAcc={train_acc:.4f} | "
                f"valL={val_loss:.4f} valAcc={val_acc:.4f} | "
                f"cls=[{' '.join(per_class_acc)}] | "
                f"lr={cur_lr:.2e}"
            )
            print(epoch_log)
            print(summarize_confusion_matrix(conf_mat))
            log_lines.append(epoch_log)
            log_lines.append(summarize_confusion_matrix(conf_mat))

            if val_acc > best_val_acc:
                best_val_acc, best_epoch = val_acc, epoch_global
                best_conf_mat = conf_mat.copy()
                bad_epochs = 0
                STUDENT_CKPT.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "student_state_dict": distiller.student.state_dict(),
                    "projector_state_dict": distiller.projector.state_dict(),
                    "val_acc": val_acc, "epoch": epoch_global,
                }, STUDENT_CKPT)
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print(f"Early stop ({frozen_note}).")
                    log_lines.append(f"Early stop at {epoch_global} ({frozen_note}).")
                    break

        # Stage 1 结束后更新 bad_epochs 计数器
        if phase.startswith("Stage1"):
            bad_epochs = 0  # 重置进入 Stage 2

    # Load best → export
    ckpt = torch.load(STUDENT_CKPT, map_location="cpu")
    distiller.student.load_state_dict(ckpt["student_state_dict"])
    export_student_onnx(distiller.student, STUDENT_ONNX)

    summary = summarize_best_result(best_epoch, best_val_acc, best_conf_mat)
    print("\n" + summary)
    log_lines.append("")
    log_lines.append(summary)
    with open(TRAIN_LOG_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    print(f"Log: {TRAIN_LOG_TXT.resolve()}")


if __name__ == "__main__":
    main()
