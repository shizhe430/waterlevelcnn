# -*- coding: utf-8 -*-
"""通用预训练权重加载工具（方案A：通道平均，部署零改动）。

核心设计
--------
位置匹配法（Positional Matching）：
  将教师（MobileNetV2）和学生的卷积层分别按前向顺序编号，
  按位置一一对应。虽然架构不同，但前向顺序中 Conv 层对应类似
  的特征提取阶段（早期边缘纹理 → 中期语义 → 晚期分类）。

三个功能：
1. 预训练加载：逐层匹配 + 通道截断 + 单通道适配（方案A）
2. 分层冻层：冻结底部 N% 卷积层
3. 微调优化器：AdamW + 分类头高LR

方案A（通道平均 ×3 保持量级）：
  3ch→1ch 取 mean * 3，部署零改动。
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn


def adapt_conv1ch(weight: torch.Tensor) -> torch.Tensor:
    """3ch→1ch 通道平均 ×3 保持数值量级。"""
    if weight.shape[1] == 1:
        return weight
    return weight.mean(dim=1, keepdim=True) * weight.shape[1]


def truncate_to(w: torch.Tensor, target_shape: Tuple[int, ...]) -> torch.Tensor:
    """截断权重每个维度到目标尺寸。"""
    if w.shape == target_shape:
        return w.clone()
    slices = tuple(slice(0, min(a, b)) for a, b in zip(w.shape, target_shape))
    return w[slices].contiguous()


def _depth_sort_key(name: str) -> List[int]:
    """把模块名 'feat.1.conv.0.0' 转成可排序数字列表 [0, 1, 0, 0, 0]。"""
    result = []
    for p in name.replace("features.", "0.").replace("feat.", "0.").split("."):
        try:
            result.append(int(p))
        except ValueError:
            result.append(-1)
    return result


def load_mobilenetv2_pretrained(
    student: nn.Module,
    ckpt_path: Optional[Path] = None,
    teacher_sd: Optional[dict] = None,
    verbose: bool = True,
) -> int:
    """用 MobileNetV2 (best_teacher_v2.pth) 预训练权重逐层匹配学生。

    位置匹配法：教师的 Conv2d.weight 按深度排序，学生的也按深度排序，
    然后按位置一一对应。自动处理 3ch→1ch 和维度截断。

    返回：成功加载的权重数量。
    """
    # --- 加载教师 state_dict ---
    if ckpt_path is not None:
        obj = torch.load(ckpt_path, map_location="cpu")
        if isinstance(obj, dict):
            teacher_sd = obj
            for key in ("state_dict", "model", "student_state_dict", "teacher"):
                if key in obj and isinstance(obj[key], dict):
                    teacher_sd = obj[key]
                    break
        else:
            teacher_sd = obj.state_dict() if hasattr(obj, "state_dict") else {}
    assert teacher_sd is not None, "Must provide ckpt_path or teacher_sd"

    # --- 按深度提取教师的 Conv2d.weight 和 BN 参数 ---
    # 用 Key 的深度排序 + 识别 Conv/BN
    tt_key_order = sorted(teacher_sd.keys(), key=_depth_sort_key)
    teacher_conv_weights = []  # (key, tensor)
    teacher_bn_weights = []
    for k in tt_key_order:
        if k.endswith(".weight") and teacher_sd[k].dim() == 4:
            # Conv2d 权重
            if teacher_sd[k].shape[2] > 1 or teacher_sd[k].shape[3] > 1:
                # kernel > 1x1 → 肯定是 Conv
                teacher_conv_weights.append((k, teacher_sd[k]))
            elif k.endswith("features.18.0.weight") or k.endswith("feat.18.0.weight") or \
                 any(f"feat.{i}.conv.0.0.weight" in k for i in range(1, 17)):
                # InvertedResidual 的 expand/project 1x1 conv → 也算 conv
                teacher_conv_weights.append((k, teacher_sd[k]))
            else:
                # 其他 1x1 → 也算 conv
                teacher_conv_weights.append((k, teacher_sd[k]))
        elif k.endswith(".weight") and teacher_sd[k].dim() == 1:
            parent_name = ".".join(k.split(".")[:-1])
            if any(f"{parent_name}.running_mean" in teacher_sd for _ in [0]):
                teacher_bn_weights.append((k, teacher_sd[k]))

    # --- 按深度提取学生的 Conv2d.weight ---
    student_sd = student.state_dict()
    _student_sorted = sorted(student_sd.keys(), key=_depth_sort_key)
    student_conv_keys = []
    for k in _student_sorted:
        if student_sd[k].dim() == 4:  # 所有 4D 权重都是 Conv2d
            student_conv_keys.append(k)

    if verbose:
        print(f"[pretrained] Teacher convs: {len(teacher_conv_weights)}")
        print(f"             Student convs: {len(student_conv_keys)}")

    # --- 位置匹配 ---
    loaded = 0
    for i, skey in enumerate(student_conv_keys):
        if i >= len(teacher_conv_weights):
            if verbose:
                print(f"  [skip] {skey}: no more teacher layers")
            continue

        tkey, t_w = teacher_conv_weights[i]
        s_w = student_sd[skey]

        # 3ch→1ch 适配（首层卷积）
        if t_w.dim() == 4 and t_w.shape[1] == 3 and s_w.shape[1] == 1:
            t_w = adapt_conv1ch(t_w)

        # 维度截断
        t_w = truncate_to(t_w, s_w.shape)

        if t_w.shape == s_w.shape:
            student_sd[skey].copy_(t_w)
            loaded += 1

    # --- 也尝试匹配 BN 参数 ---
    student_bn_keys = []
    for k in _student_sorted:
        if k.endswith(".weight") and student_sd[k].dim() == 1:
            student_bn_keys.append(k)

    for i, skey in enumerate(student_bn_keys):
        if i >= len(teacher_bn_weights):
            continue
        tkey, t_w = teacher_bn_weights[i]
        t_w = truncate_to(t_w, student_sd[skey].shape)
        if t_w.shape == student_sd[skey].shape:
            student_sd[skey].copy_(t_w)
            loaded += 1
            # 也复制 bias/running_mean/running_var
            suffix = ".".join(skey.split(".")[:-1])
            for attr in ["bias", "running_mean", "running_var", "num_batches_tracked"]:
                s_attr = f"{suffix}.{attr}"
                t_attr = ".".join(tkey.split(".")[:-1]) + f".{attr}"
                if s_attr in student_sd and t_attr in teacher_sd:
                    t_v = truncate_to(teacher_sd[t_attr], student_sd[s_attr].shape)
                    if t_v.shape == student_sd[s_attr].shape:
                        student_sd[s_attr].copy_(t_v)
                        loaded += 1

    student.load_state_dict(student_sd)

    if verbose:
        print(f"[pretrained] Total loaded: {loaded} tensors")

    return loaded


def freeze_backbone_ratio(
    model: nn.Module,
    freeze_ratio: float = 0.7,
    verbose: bool = True,
) -> int:
    """冻结底部 freeze_ratio 比例的 Conv2d。

    按前向顺序取前 N% Conv2d 冻结其梯度。
    BN 也冻结（因为紧跟在 Conv 后）。
    分类头（Linear）始终不冻结。
    """
    convs: List[Tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            convs.append((name, mod))
    convs.sort(key=lambda x: _depth_sort_key(x[0]))

    n_freeze = int(len(convs) * freeze_ratio)
    frozen = 0
    for i, (_, conv) in enumerate(convs):
        if i < n_freeze:
            for p in conv.parameters():
                p.requires_grad = False
            frozen += 1

    # 冻结对应的 BN
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            for p in mod.parameters():
                p.requires_grad = False

    if verbose:
        n_train = sum(1 for p in model.parameters() if p.requires_grad)
        n_total = sum(1 for p in model.parameters())
        print(f"[freeze] Frozen {frozen}/{len(convs)} conv layers (bottom {freeze_ratio*100:.0f}%)")
        print(f"         Trainable: {n_train}/{n_total} params")
    return frozen


def unfreeze_all(model: nn.Module):
    for p in model.parameters():
        p.requires_grad = True


def create_finetune_optimizer(
    model: nn.Module,
    lr: float = 1e-4,
    weight_decay: float = 2e-4,
) -> torch.optim.Optimizer:
    """AdamW，分类头 2× LR。"""
    head_params = []
    backbone_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(h in name for h in ["cls_head", "reg_head", "classifier", "shared"]):
            head_params.append(p)
        else:
            backbone_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr},
            {"params": head_params, "lr": lr * 2.0},
        ],
        weight_decay=weight_decay,
        betas=(0.9, 0.999),
    )
