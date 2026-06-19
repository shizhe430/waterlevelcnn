# -*- coding: utf-8 -*-
"""
5 分类轻量 CNN 训练脚本（Float32，与 STM32CubeAI ONNX 导出配套）。

当前类别定义：
0: no_cup, 1: low_water(空杯+少杯), 2: half, 3: full, 4: abnormal
"""

import math
import os

import onnx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torch.utils.data import DataLoader, Dataset, Subset

INPUT_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 70
LR = 3e-4

PROCESSED_PATH = "processed_dataset_selected_train"
FALLBACK_PROCESSED_PATH = "processed_dataset"
# 新增：物理分离的 train/val 目录（优先使用，避免相似样本泄漏）
PROCESSED_TRAIN_PATH = "processed_dataset_train"
PROCESSED_VAL_PATH = "processed_dataset_val"
MODEL_PATH = "models/water_cnn_final.pth"
ONNX_PATH = "models/water_cnn_final.onnx"
N_CLASSES = 5
CLASS_NAMES = ["0_no_cup", "1_low_water", "2_half", "3_full", "4_abnormal"]
SPLIT_CACHE_PATH = "models/split_indices.npz"
# 当前物理分离验证集中 0->1 偏高，轻微提高 0 类权重以提升无杯/异常召回。
CLASS0_WEIGHT_SCALE = float(os.getenv("CLASS0_WEIGHT_SCALE", "1.35"))
CLASS1_WEIGHT_SCALE = float(os.getenv("CLASS1_WEIGHT_SCALE", "1.10"))
CLASS2_WEIGHT_SCALE = float(os.getenv("CLASS2_WEIGHT_SCALE", "1.25"))
# 适度上调 full 类权重，提升满杯召回，同时保持边界稳定。
CLASS3_WEIGHT_SCALE = float(os.getenv("CLASS3_WEIGHT_SCALE", "1.12"))
EARLY_STOP_PATIENCE = int(os.getenv("EARLY_STOP_PATIENCE", "8"))
# 软标签：只让 1~3 水位类体现连续关系；0 无杯和 4 异常保持独立。
SOFT_TARGETS = torch.tensor(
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
REG_LOSS_WEIGHT = float(os.getenv("REG_LOSS_WEIGHT", "0.20"))


def stratified_split_indices(ds, train_ratio=0.7, seed=42, n_classes=N_CLASSES):
    """
    按类别分层划分索引，避免验证集类别比例随机偏斜。
    返回 train_indices, val_indices。
    """
    rng = np.random.default_rng(seed)
    cls_to_indices = {i: [] for i in range(n_classes)}
    for idx, (_, cls_id) in enumerate(ds.samples):
        cls_to_indices[int(cls_id)].append(idx)

    train_indices = []
    val_indices = []
    for cls_id in range(n_classes):
        indices = cls_to_indices[cls_id]
        if not indices:
            continue
        perm = rng.permutation(indices).tolist()
        n_cls = len(perm)
        n_train_cls = int(n_cls * train_ratio)
        # 每个有样本的类别，train / val 至少各留 1 个（样本>1 时）
        if n_cls == 1:
            n_train_cls = 1
        else:
            n_train_cls = min(max(n_train_cls, 1), n_cls - 1)
        train_indices.extend(perm[:n_train_cls])
        val_indices.extend(perm[n_train_cls:])

    return train_indices, val_indices


def augment_grayscale_tensor(x, training=True):
    if not training:
        return x

    # 1) 亮度 + 对比度扰动（灰度图）
    # 轻增强：brightness ±15%，contrast ±10%
    brightness = 0.85 + 0.3 * torch.rand(1).item()
    contrast = 0.9 + 0.2 * torch.rand(1).item()
    mean_val = x.mean()
    x = ((x - mean_val) * contrast + mean_val) * brightness
    x = x.clamp(0.0, 1.0)

    # 2) 小角度旋转 + 极轻微平移（不做缩放/裁剪）
    _, h, w = x.shape
    max_rot_deg = 5.0
    max_shift_ratio = 0.02  # 约 ±4~5 像素，模拟拍摄中心轻微误差
    angle_deg = (torch.rand(1).item() * 2.0 - 1.0) * max_rot_deg
    dx = (torch.rand(1).item() * 2.0 - 1.0) * (w * max_shift_ratio)
    dy = (torch.rand(1).item() * 2.0 - 1.0) * (h * max_shift_ratio)

    angle = angle_deg * math.pi / 180.0
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    theta = torch.tensor(
        [[cos_a, -sin_a, dx / w * 2.0], [sin_a, cos_a, dy / h * 2.0]],
        dtype=x.dtype,
        device=x.device,
    ).unsqueeze(0)
    grid = F.affine_grid(theta, x.unsqueeze(0).size(), align_corners=False)
    x = F.grid_sample(x.unsqueeze(0), grid, align_corners=False, padding_mode="border").squeeze(0)

    # 3) 少量高斯噪声（轻增强）
    noise_std = 0.008
    x = (x + torch.randn_like(x) * noise_std).clamp(0.0, 1.0)

    # 4) 轻微模糊（低概率触发，3x3 高斯核）
    if torch.rand(1).item() < 0.15:
        kernel = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
            dtype=x.dtype,
            device=x.device,
        ) / 16.0
        kernel = kernel.view(1, 1, 3, 3)
        x = F.conv2d(x.unsqueeze(0), kernel, padding=1).squeeze(0)

    return x


class WaterDataset(Dataset):
    """从 processed_dataset/0..N-1 读取 .npy，类别顺序见 CLASS_NAMES。"""

    def __init__(self, root):
        self.samples = []
        for i in range(N_CLASSES):
            folder = os.path.join(root, str(i))
            if os.path.exists(folder):
                self.samples += [
                    (os.path.join(folder, f), i)
                    for f in sorted(os.listdir(folder))
                    if f.endswith(".npy")
                ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img = np.expand_dims(np.load(self.samples[idx][0]), 0)
        return torch.tensor(img, dtype=torch.float32), torch.tensor(
            self.samples[idx][1], dtype=torch.long
        )


class SoftTargetCrossEntropy(nn.Module):
    """带类别权重的软标签交叉熵，用于水位连续边界训练。"""

    def __init__(self, soft_targets, class_weights=None):
        super().__init__()
        self.register_buffer("soft_targets", soft_targets)
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

    def forward(self, logits, target):
        soft_target = self.soft_targets[target]
        log_prob = F.log_softmax(logits, dim=1)
        if self.class_weights is not None:
            loss = -(soft_target * self.class_weights * log_prob).sum(dim=1)
        else:
            loss = -(soft_target * log_prob).sum(dim=1)
        return loss.mean()


class TransformSubset(Subset):
    """在 Subset 上应用训练期增强（eval 时不增强）。"""

    def __init__(self, dataset, indices, train_mode):
        super().__init__(dataset, indices)
        self.train_mode = train_mode

    def __getitem__(self, idx):
        x, y = self.dataset[self.indices[idx]]
        x = augment_grayscale_tensor(x, training=self.train_mode)
        return x, y


class ECABlock(nn.Module):
    """保守版通道注意力：仅使用 AdaptiveAvgPool2d + Conv2d + Sigmoid，优先兼容 CubeAI。"""

    def __init__(self, channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y)
        y = self.act(y)
        # 残差式通道门控：范围约 1.0~2.0，避免初始化阶段把特征整体压弱导致训练塌缩。
        return x * (1.0 + y)


class WaterCNN(nn.Module):
    """标准预训练 MobileNetV2 骨干 + 业务多任务头（NPU 友好）。"""

    def __init__(self, freeze_backbone: bool = True):
        super().__init__()
        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        # 将首层从 3 通道改为 1 通道，避免 x.repeat 带来的额外算子/回落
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
        self.cls_head = nn.Linear(128, N_CLASSES)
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
        reg = torch.sigmoid(self.reg_head(x)).squeeze(1)
        return cls_logits, reg


def train():
    """训练主流程：优先使用物理分离的 train/val；回退到旧版随机划分。"""
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    use_physical_split = os.path.isdir(PROCESSED_TRAIN_PATH) and os.path.isdir(PROCESSED_VAL_PATH)

    if use_physical_split:
        print(f"使用物理分离数据集 | train: {PROCESSED_TRAIN_PATH} | val: {PROCESSED_VAL_PATH}")
        ds_train = WaterDataset(PROCESSED_TRAIN_PATH)
        ds_val = WaterDataset(PROCESSED_VAL_PATH)
        n_train = len(ds_train)
        n_val = len(ds_val)
        train_cls_counts = np.zeros(N_CLASSES, dtype=np.int64)
        val_cls_counts = np.zeros(N_CLASSES, dtype=np.int64)
        for _, cls_id in ds_train.samples:
            train_cls_counts[int(cls_id)] += 1
        for _, cls_id in ds_val.samples:
            val_cls_counts[int(cls_id)] += 1
        print(f"train samples={n_train} per_cls={train_cls_counts.tolist()}")
        print(f"val   samples={n_val} per_cls={val_cls_counts.tolist()}")
        if n_train < 1 or n_val < 1:
            raise RuntimeError("物理分离数据集样本过少：请检查 processed_dataset_train / processed_dataset_val")

        train_loader = DataLoader(
            TransformSubset(ds_train, list(range(n_train)), True),
            BATCH_SIZE,
            shuffle=True,
        )
        val_loader = DataLoader(
            TransformSubset(ds_val, list(range(n_val)), False),
            BATCH_SIZE,
            shuffle=False,
        )

        cls_counts = np.zeros(N_CLASSES, dtype=np.int64)
        for _, cls_id in ds_train.samples:
            cls_counts[int(cls_id)] += 1

    else:
        # 兼容旧流程：单目录 + 固定缓存划分（建议逐步迁移到物理分离目录）
        data_root = PROCESSED_PATH if os.path.isdir(PROCESSED_PATH) else FALLBACK_PROCESSED_PATH
        print(f"未发现物理分离目录，回退到旧划分流程，训练数据目录: {data_root}")
        ds = WaterDataset(data_root)
        n_total = len(ds)
        all_cls_counts = np.zeros(N_CLASSES, dtype=np.int64)
        for _, cls_id in ds.samples:
            all_cls_counts[int(cls_id)] += 1
        print(f"all samples={n_total} per_cls={all_cls_counts.tolist()}")
        if n_total < 2:
            raise RuntimeError(
                "可用样本过少，请先运行 preprocess.py（以及可选的 build_reviewed_dataset.py）"
            )

        if os.path.exists(SPLIT_CACHE_PATH):
            cache = np.load(SPLIT_CACHE_PATH)
            cached_total = int(cache["n_total"])
            if cached_total == n_total:
                train_indices = cache["train_indices"].tolist()
                val_indices = cache["val_indices"].tolist()
                print(f"使用固定划分缓存: {SPLIT_CACHE_PATH}")
            else:
                train_indices, val_indices = stratified_split_indices(ds, train_ratio=0.7, seed=42, n_classes=N_CLASSES)
                np.savez(
                    SPLIT_CACHE_PATH,
                    n_total=n_total,
                    train_indices=np.array(train_indices, dtype=np.int64),
                    val_indices=np.array(val_indices, dtype=np.int64),
                )
                print(f"样本数变化，重建划分缓存: {SPLIT_CACHE_PATH}")
        else:
            train_indices, val_indices = stratified_split_indices(ds, train_ratio=0.7, seed=42, n_classes=N_CLASSES)
            np.savez(
                SPLIT_CACHE_PATH,
                n_total=n_total,
                train_indices=np.array(train_indices, dtype=np.int64),
                val_indices=np.array(val_indices, dtype=np.int64),
            )
            print(f"首次创建划分缓存: {SPLIT_CACHE_PATH}")

        n_train = len(train_indices)
        n_val = len(val_indices)
        if n_train < 1 or n_val < 1:
            raise RuntimeError("分层划分失败：请确认每个类别至少有 2 张样本。")

        train_subset = TransformSubset(ds, train_indices, True)
        train_loader = DataLoader(
            train_subset,
            BATCH_SIZE,
            shuffle=True,
        )
        val_loader = DataLoader(
            TransformSubset(ds, val_indices, False),
            BATCH_SIZE,
            shuffle=False,
        )

        cls_counts = np.zeros(N_CLASSES, dtype=np.int64)
        for idx in train_indices:
            _, cls_id = ds.samples[idx]
            cls_counts[int(cls_id)] += 1
    cls_weights = np.zeros(N_CLASSES, dtype=np.float32)
    valid = cls_counts > 0
    cls_weights[valid] = cls_counts[valid].sum() / (float(N_CLASSES) * cls_counts[valid])
    cls_weights[valid] = np.clip(cls_weights[valid], 0.6, 2.0)
    cls_weights[0] = cls_weights[0] * CLASS0_WEIGHT_SCALE
    cls_weights[1] = cls_weights[1] * CLASS1_WEIGHT_SCALE
    cls_weights[2] = cls_weights[2] * CLASS2_WEIGHT_SCALE
    cls_weights[3] = cls_weights[3] * CLASS3_WEIGHT_SCALE
    print(f"class weights={cls_weights.round(4).tolist()}")

    model = WaterCNN(freeze_backbone=True)
    print(f"model params={sum(p.numel() for p in model.parameters())}")
    crit = SoftTargetCrossEntropy(
        soft_targets=SOFT_TARGETS,
        class_weights=torch.tensor(cls_weights, dtype=torch.float32),
    )
    opt = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), LR)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best_acc = 0.0
    best_epoch = -1
    bad_epochs = 0

    for e in range(EPOCHS):
        if e == 2 and model.backbone_frozen:
            model.unfreeze_backbone()
            opt = optim.Adam(model.parameters(), lr=1e-4)
            sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(EPOCHS - e, 1))
            print("epoch 2: 已解冻预训练骨干，切换优化器 lr=1e-4")

        model.train()
        if model.backbone_frozen:
            model.feat.eval()
        loss_t = 0.0
        acc_t = 0
        # 训练阶段：按常规随机打乱的 batch 迭代
        for x, y in train_loader:
            opt.zero_grad()
            cls_out, reg_out = model.forward_aux(x)
            loss_cls = crit(cls_out, y)
            reg_target = REG_TARGETS[y]
            reg_mask = ((y >= 1) & (y <= 3)).float()
            if reg_mask.sum() > 0:
                loss_reg = F.mse_loss(reg_out * reg_mask, reg_target * reg_mask, reduction="sum") / reg_mask.sum()
            else:
                loss_reg = torch.tensor(0.0, dtype=loss_cls.dtype)
            loss = loss_cls + REG_LOSS_WEIGHT * loss_reg
            loss.backward()
            opt.step()
            loss_t += loss.item() * x.size(0)
            acc_t += (cls_out.argmax(1) == y).sum().item()

        model.eval()
        loss_v = 0.0
        acc_v = 0
        class_total = np.zeros(N_CLASSES, dtype=np.int64)
        class_hit = np.zeros(N_CLASSES, dtype=np.int64)
        # 混淆矩阵：行是真实类别，列是预测类别。
        conf_mat = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
        # 验证阶段：统计整体准确率 + 每类准确率，便于看短板类别。
        with torch.no_grad():
            for x, y in val_loader:
                cls_out, reg_out = model.forward_aux(x)
                loss_cls = crit(cls_out, y)
                reg_target = REG_TARGETS[y]
                reg_mask = ((y >= 1) & (y <= 3)).float()
                if reg_mask.sum() > 0:
                    loss_reg = F.mse_loss(reg_out * reg_mask, reg_target * reg_mask, reduction="sum") / reg_mask.sum()
                else:
                    loss_reg = torch.tensor(0.0, dtype=loss_cls.dtype)
                loss = loss_cls + REG_LOSS_WEIGHT * loss_reg
                loss_v += loss.item() * x.size(0)
                pred = cls_out.argmax(1)
                acc_v += (pred == y).sum().item()
                y_np = y.numpy()
                p_np = pred.numpy()
                for yt, pt in zip(y_np, p_np):
                    conf_mat[int(yt), int(pt)] += 1
                for cls_id in range(N_CLASSES):
                    m = y_np == cls_id
                    n_m = int(m.sum())
                    if n_m > 0:
                        class_total[cls_id] += n_m
                        class_hit[cls_id] += int((p_np[m] == cls_id).sum())

        train_acc = acc_t / n_train
        acc_v = acc_v / n_val
        if acc_v > best_acc:
            best_acc = acc_v
            best_epoch = e + 1
            bad_epochs = 0
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            bad_epochs += 1

        # 可选：打印每轮 loss（便于观察收敛）
        avg_train_loss = loss_t / n_train
        avg_val_loss = loss_v / n_val
        per_class_acc = []
        for cls_id in range(N_CLASSES):
            if class_total[cls_id] > 0:
                per_class_acc.append(f"{cls_id}:{class_hit[cls_id] / class_total[cls_id]:.3f}")
            else:
                per_class_acc.append(f"{cls_id}:nan")
        c01_total = int(conf_mat[0].sum())
        c10_total = int(conf_mat[1].sum())
        c0_to_1 = (conf_mat[0, 1] / c01_total) if c01_total > 0 else 0.0
        c1_to_0 = (conf_mat[1, 0] / c10_total) if c10_total > 0 else 0.0
        c12_total = int(conf_mat[1].sum())
        c21_total = int(conf_mat[2].sum())
        c13_total = int(conf_mat[3].sum())
        c1_to_2 = (conf_mat[1, 2] / c12_total) if c12_total > 0 else 0.0
        c2_to_1 = (conf_mat[2, 1] / c21_total) if c21_total > 0 else 0.0
        c3_to_2 = (conf_mat[3, 2] / c13_total) if c13_total > 0 else 0.0
        print(
            f"epoch {e+1}/{EPOCHS}  train_loss={avg_train_loss:.4f}  train_acc={train_acc:.4f}  val_loss={avg_val_loss:.4f}  val_acc={acc_v:.4f}  per_cls=[{' '.join(per_class_acc)}]  c0_to_1={c0_to_1:.3f}  c1_to_0={c1_to_0:.3f}  c1_to_2={c1_to_2:.3f}  c2_to_1={c2_to_1:.3f}  c3_to_2={c3_to_2:.3f}"
        )
        print("conf_mat rows=true cols=pred")
        for r in range(N_CLASSES):
            print(f"  {r}: {conf_mat[r].tolist()}")
        sch.step()

        if bad_epochs >= EARLY_STOP_PATIENCE:
            print(f"Early stopping triggered at epoch {e+1}, best_epoch={best_epoch}, best_acc={best_acc:.4f}")
            break

    print(f"训练完成 | 最佳验证准确率: {best_acc:.4f} | best_epoch={best_epoch}")
    export_onnx(MODEL_PATH, ONNX_PATH)


def export_onnx(model_pth, onnx_path):
    model = WaterCNN()
    model.load_state_dict(torch.load(model_pth, map_location="cpu"))
    model.eval()
    dummy = torch.randn(1, 1, INPUT_SIZE, INPUT_SIZE)
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
    )
    onnx.checker.check_model(onnx.load(onnx_path))
    print(f"ONNX 导出成功: {onnx_path}")


if __name__ == "__main__":
    train()
