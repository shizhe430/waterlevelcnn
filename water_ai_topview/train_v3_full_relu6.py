# -*- coding: utf-8 -*-
"""MobileNetV3Small ReLU6 版：替换 Hardswish → ReLU6，只微调不做完整训练。

动机
----
MobileNetV3 的 h-swish 激活在 ST Edge AI INT8 量化下极为低效：
  每个 Hardswish = HardSigmoid × x = 2 次逐元素遍历 + 1 次乘法
  每次在 INT8 域外执行 → 前后各插入 QuantizeLinear + DequantizeLinear
  → 每个 Hardswish 多出 4 次内存遍历

ReLU6 在 INT8 域内直接完成 → Conv 可吸收融合 → 零 Q/DQ 开销

方法
----
加载 FullV3Student checkpoint（含 Hardswish 权重系数），
将 backbone 中所有 Hardswish → ReLU6 替换，
低学习率微调 20~30 epoch 让 BN 统计量和激活分布适应。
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
EPOCHS = int(os.getenv("EPOCHS", "30"))         # 微调只需 30 epoch
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "1e-4"))  # 低 lr 微调
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "1e-4"))
GRAD_CLIP_NORM = float(os.getenv("GRAD_CLIP_NORM", "1.0"))
WIDTH_MULT = float(os.getenv("WIDTH_MULT", "1.0"))
REG_LOSS_WEIGHT = float(os.getenv("REG_LOSS_WEIGHT", "0.20"))
SEED = int(os.getenv("SEED", "42"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

REVIEWED_ROOT = Path(os.getenv("REVIEWED_ROOT", "processed_dataset_v3_selected_train"))
REVIEWED_VAL_ROOT = Path(os.getenv("REVIEWED_VAL_ROOT", "processed_dataset_v3_selected_test"))
STUDENT_CKPT = Path(os.getenv("STUDENT_CKPT", "workspace/best_v3_full_relu6.pth"))
STUDENT_ONNX = Path(os.getenv("STUDENT_ONNX", "workspace/v3_full_relu6_float32.onnx"))
TRAIN_LOG_TXT = Path(os.getenv("TRAIN_LOG_TXT", "workspace/train_log_v3_full_relu6.txt"))
PRETRAINED = Path("workspace/best_v3_full.pth")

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
def _replace_hardswish_with_relu6(model: nn.Module) -> nn.Module:
    """递归替换 backbone 内所有 Hardswish 为 ReLU6。"""
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Hardswish):
            setattr(model, name, nn.ReLU6(inplace=True))
        else:
            _replace_hardswish_with_relu6(child)
    return model


class FullV3StudentReLU6(nn.Module):
    """MobileNetV3Small + all Hardswish → ReLU6 + 首层 1ch + 双头。"""

    def __init__(self, num_classes: int = NUM_CLASSES, width_mult: float = 1.0):
        super().__init__()
        base = models.mobilenet_v3_small(weights=None, width_mult=width_mult)

        # 1ch 首层
        first_conv = base.features[0][0]
        new_conv = nn.Conv2d(1, first_conv.out_channels,
                             kernel_size=first_conv.kernel_size,
                             stride=first_conv.stride,
                             padding=first_conv.padding,
                             bias=False)
        with torch.no_grad():
            new_conv.weight.copy_(first_conv.weight.mean(dim=1, keepdim=True))
        base.features[0][0] = new_conv

        # Hardswish → ReLU6
        base.features = _replace_hardswish_with_relu6(base.features)

        last_ch = base.classifier[0].in_features
        self.feat = base.features
        self.pool = base.avgpool
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(last_ch, 128),
            nn.ReLU6(inplace=True),        # classifier 的 Hardswish 也换成 ReLU6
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
def load_pretrained_weights(model: nn.Module, ckpt_path: Path) -> int:
    """加载原 Hardswish checkpoint 权重并处理 channel 不匹配。"""
    obj = torch.load(ckpt_path, map_location="cpu")
    if isinstance(obj, dict):
        for key in ("state_dict", "student_state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                state_dict = obj[key]
                break
        else:
            state_dict = obj
    else:
        state_dict = obj

    # 处理首层 channel 不匹配
    if "feat.0.0.weight" in state_dict:
        ckpt_shape = state_dict["feat.0.0.weight"].shape
        model_shape = model.state_dict()["feat.0.0.weight"].shape
        if ckpt_shape != model_shape:
            print(f"  Adapting feat.0.0.weight: {tuple(ckpt_shape)} → {tuple(model_shape)}")
            with torch.no_grad():
                model.state_dict()["feat.0.0.weight"].copy_(
                    state_dict["feat.0.0.weight"].mean(dim=1, keepdim=True))

    # 加载能匹配的参数
    model_sd = model.state_dict()
    loaded = 0
    for k, v in state_dict.items():
        if k in model_sd and model_sd[k].shape == v.shape:
            model_sd[k].copy_(v)
            loaded += 1
        elif k in model_sd:
            # Hardswish weight 参数被丢弃了，不影响 ReLU6
            pass

    total = len(model_sd)
    print(f"  Loaded {loaded}/{total} weight tensors from checkpoint")
    return loaded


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
        loss_cls = soft_cross_entropy(cls_logits, y)
        loss_reg = F.mse_loss(reg, REG_TARGETS[y].to(DEVICE))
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

    model = FullV3StudentReLU6(num_classes=NUM_CLASSES, width_mult=WIDTH_MULT).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    n_relu6 = sum(1 for m in model.modules() if isinstance(m, nn.ReLU6))
    n_hw = sum(1 for m in model.modules() if isinstance(m, nn.Hardswish))
    print(f"Params: {n_params:,}  ReLU6: {n_relu6}  Hardswish (leftover): {n_hw}")

    # 加载预训练权重
    if PRETRAINED.exists():
        print(f"Loading pretrained weights from {PRETRAINED}")
        load_pretrained_weights(model, PRETRAINED)
    else:
        print(f"WARNING: pretrained checkpoint not found at {PRETRAINED}")

    # 先验证精度
    print("\n=== Pre-finetune validation ===")
    _, val_acc, conf_mat = evaluate(model, val_loader)
    per_cls = []
    for i in range(NUM_CLASSES):
        row = conf_mat[i].sum()
        per_cls.append(f"{i}:{conf_mat[i,i]/row:.3f}" if row > 0 else f"{i}:nan")
    print(f"  val_acc={val_acc:.4f}  per_cls=[{' '.join(per_cls)}]")
    print(summarize_confusion_matrix(conf_mat))

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_val_acc = val_acc
    best_epoch = 0
    best_conf_mat = conf_mat.copy()
    patience = 8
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
            print(f"  → new best! saved to {STUDENT_CKPT}")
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
