# -*- coding: utf-8 -*-
"""QAT fine-tuning for the current float baseline.

This script keeps the existing float training route untouched and builds a
separate QAT path starting from the tuned float checkpoint.
"""

from __future__ import annotations

import copy
import os
import random
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn
from torch.ao.nn.intrinsic.qat import ConvBn2d, ConvBnReLU2d, freeze_bn_stats
from torch.ao.quantization import QConfig, QConfigMapping
from torch.ao.quantization.backend_config import DTypeConfig
from torch.ao.quantization.fake_quantize import FakeQuantize
from torch.ao.quantization.observer import (
    MovingAverageMinMaxObserver,
    MovingAveragePerChannelMinMaxObserver,
)
from torch.ao.quantization.quantize_fx import prepare_qat_fx
from torch.utils.data import DataLoader
from torch.nn.utils.fusion import fuse_conv_bn_weights

from clean_qat_qdq_for_st import clean_qat_qdq_for_st
import train_distill_v3_w05_relu6 as base


DEVICE = base.DEVICE
SEED = int(os.getenv("QAT_SEED", str(base.SEED)))
QAT_EPOCHS = int(os.getenv("QAT_EPOCHS", "10"))
QAT_BATCH_SIZE = int(os.getenv("QAT_BATCH_SIZE", os.getenv("BATCH_SIZE", "16")))
QAT_LEARNING_RATE = float(os.getenv("QAT_LEARNING_RATE", "1e-5"))
QAT_WEIGHT_DECAY = float(os.getenv("QAT_WEIGHT_DECAY", "1e-5"))
QAT_GRAD_CLIP_NORM = float(os.getenv("QAT_GRAD_CLIP_NORM", "1.0"))
QAT_TEMPERATURE = float(os.getenv("QAT_TEMPERATURE", "2.0"))
QAT_KD_WEIGHT = float(os.getenv("QAT_KD_WEIGHT", "0.50"))
QAT_REG_WEIGHT = float(os.getenv("QAT_REG_WEIGHT", str(base.REG_LOSS_WEIGHT)))
QAT_REG_DISTILL_WEIGHT = float(os.getenv("QAT_REG_DISTILL_WEIGHT", "0.05"))
QAT_OBSERVER_WARMUP_EPOCHS = int(os.getenv("QAT_OBSERVER_WARMUP_EPOCHS", "2"))
QAT_FREEZE_BN_EPOCH = int(os.getenv("QAT_FREEZE_BN_EPOCH", "3"))
QAT_EARLY_STOP_PATIENCE = int(os.getenv("QAT_EARLY_STOP_PATIENCE", "4"))
QAT_EARLY_STOP_MIN_EPOCH = int(os.getenv("QAT_EARLY_STOP_MIN_EPOCH", "6"))
QAT_EXPORT_ONLY = os.getenv("QAT_EXPORT_ONLY", "0") == "1"
QAT_SELECTION_MODE = os.getenv("QAT_SELECTION_MODE", "safety").lower()
QAT_CLASS_BALANCE_POWER = float(os.getenv("QAT_CLASS_BALANCE_POWER", "0.0"))
QAT_FLOAT_DOMAIN_WEIGHT = float(os.getenv("QAT_FLOAT_DOMAIN_WEIGHT", "0.0"))
QAT_ESP_DL_ALIGNED = os.getenv("QAT_ESP_DL_ALIGNED", "0") == "1"
QAT_POW2_ROUND = os.getenv("QAT_POW2_ROUND", "ceil").lower()
QAT_RESUME_CKPT_VALUE = os.getenv("QAT_RESUME_CKPT", "").strip()
QAT_RESUME_CKPT = Path(QAT_RESUME_CKPT_VALUE) if QAT_RESUME_CKPT_VALUE else None

QAT_INIT_CKPT = Path(
    os.getenv(
        "QAT_INIT_CKPT",
        "workspace/best_v3_w05_origline_plus_newdata_tuned.pth",
    )
)
QAT_TEACHER_CKPT = Path(
    os.getenv(
        "QAT_TEACHER_CKPT",
        str(QAT_INIT_CKPT),
    )
)
QAT_STUDENT_CKPT = Path(
    os.getenv(
        "QAT_STUDENT_CKPT",
        "workspace/best_v3_w05_origline_plus_newdata_qat_st_aligned.pth",
    )
)
QAT_RAW_ONNX = Path(
    os.getenv(
        "QAT_RAW_ONNX",
        "workspace/v3_w05_origline_plus_newdata_qat_st_aligned_raw_qdq.onnx",
    )
)
QAT_ONNX = Path(
    os.getenv(
        "QAT_ONNX",
        "workspace/v3_w05_origline_plus_newdata_qat_st_compatible.onnx",
    )
)
QAT_TRAIN_LOG_TXT = Path(
    os.getenv(
        "QAT_TRAIN_LOG_TXT",
        "workspace/train_log_v3_w05_origline_plus_newdata_qat_st_aligned.txt",
    )
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_student_state(model: nn.Module, ckpt_path: Path) -> None:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    obj = torch.load(ckpt_path, map_location="cpu")
    if isinstance(obj, dict):
        for key in ("student_state_dict", "model_state_dict", "state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                model.load_state_dict(obj[key], strict=True)
                return
        model.load_state_dict(obj, strict=True)
        return
    model.load_state_dict(obj, strict=True)


def load_qat_state_forgiving(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    filtered_state_dict = {
        key: value
        for key, value in state_dict.items()
        if not (
            key.endswith(".activation_post_process.min_val")
            or key.endswith(".activation_post_process.max_val")
            or key.endswith(".activation_post_process.min_vals")
            or key.endswith(".activation_post_process.max_vals")
        )
    }
    missing, unexpected = model.load_state_dict(filtered_state_dict, strict=False)
    allowed_missing = {
        key
        for key in missing
        if key.endswith(".activation_post_process.min_val")
        or key.endswith(".activation_post_process.max_val")
        or key.endswith(".activation_post_process.min_vals")
        or key.endswith(".activation_post_process.max_vals")
    }
    if unexpected or len(allowed_missing) != len(missing):
        raise RuntimeError(
            f"Unexpected QAT state mismatch. missing={missing} unexpected={unexpected}"
        )


class FloatTeacher(nn.Module):
    def __init__(self, ckpt_path: Path):
        super().__init__()
        self.model = base.V3SmallReLU6Student(
            num_classes=base.NUM_CLASSES,
            width_mult=base.WIDTH_MULT,
        )
        load_student_state(self.model, ckpt_path)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, reg = self.model(x)
        return logits, reg


class StudentEvalWrapper(nn.Module):
    def __init__(self, student: nn.Module):
        super().__init__()
        self.student = student


def round_scale_to_power_of_two(scale: torch.Tensor) -> torch.Tensor:
    scale = torch.clamp(scale, min=torch.finfo(scale.dtype).tiny)
    log2_scale = torch.log2(scale)
    if QAT_POW2_ROUND == "nearest":
        exponent = torch.round(log2_scale)
    elif QAT_POW2_ROUND == "floor":
        exponent = torch.floor(log2_scale)
    elif QAT_POW2_ROUND == "ceil":
        exponent = torch.ceil(log2_scale)
    else:
        raise ValueError(f"Unsupported QAT_POW2_ROUND={QAT_POW2_ROUND!r}")
    return torch.pow(torch.full_like(exponent, 2.0), exponent)


class EspDlMovingAverageMinMaxObserver(MovingAverageMinMaxObserver):
    def calculate_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:
        scale, zero_point = super().calculate_qparams()
        return round_scale_to_power_of_two(scale), torch.zeros_like(zero_point)


class EspDlMovingAveragePerChannelMinMaxObserver(MovingAveragePerChannelMinMaxObserver):
    def calculate_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:
        scale, zero_point = super().calculate_qparams()
        return round_scale_to_power_of_two(scale), torch.zeros_like(zero_point)


def build_qconfig() -> QConfig:
    activation_observer = (
        EspDlMovingAverageMinMaxObserver
        if QAT_ESP_DL_ALIGNED
        else MovingAverageMinMaxObserver
    )
    weight_observer = (
        EspDlMovingAveragePerChannelMinMaxObserver
        if QAT_ESP_DL_ALIGNED
        else MovingAveragePerChannelMinMaxObserver
    )
    act_fake_quant = FakeQuantize.with_args(
        observer=activation_observer,
        quant_min=-128,
        quant_max=127,
        dtype=torch.qint8,
        qscheme=(
            torch.per_tensor_symmetric
            if QAT_ESP_DL_ALIGNED
            else torch.per_tensor_affine
        ),
        reduce_range=False,
    )
    weight_fake_quant = FakeQuantize.with_args(
        observer=weight_observer,
        quant_min=-128,
        quant_max=127,
        dtype=torch.qint8,
        qscheme=torch.per_channel_symmetric,
        ch_axis=0,
        reduce_range=False,
    )
    return QConfig(activation=act_fake_quant, weight=weight_fake_quant)


def build_signed_int8_backend_config():
    # PyTorch 2.0.1 does not expose backend_config.utils from the package.
    import torch.ao.quantization.backend_config as backend_config_module
    import torch.ao.quantization.backend_config.utils as backend_config_utils
    from torch.ao.quantization.backend_config import get_native_backend_config

    backend_config_module.utils = backend_config_utils
    backend = get_native_backend_config().set_name("st_signed_int8")
    for pattern_config in backend.configs:
        dtype_configs = list(pattern_config.dtype_configs)
        for dtype_config in list(dtype_configs):
            if (
                dtype_config.input_dtype == torch.quint8
                or dtype_config.output_dtype == torch.quint8
            ):
                dtype_configs.append(
                    DTypeConfig(
                        input_dtype=(
                            torch.qint8
                            if dtype_config.input_dtype == torch.quint8
                            else dtype_config.input_dtype
                        ),
                        output_dtype=(
                            torch.qint8
                            if dtype_config.output_dtype == torch.quint8
                            else dtype_config.output_dtype
                        ),
                        weight_dtype=dtype_config.weight_dtype,
                        bias_dtype=dtype_config.bias_dtype,
                        is_dynamic=dtype_config.is_dynamic,
                    )
                )
        pattern_config.set_dtype_configs(dtype_configs)
    return backend


def align_relu6_observers_with_st(qat_student: torch.fx.GraphModule) -> int:
    """Quantize bounded ReLU6 outputs once, matching ST's fused Conv+ReLU6."""
    rewrites: list[tuple[torch.fx.Node, torch.fx.Node, torch.fx.Node]] = []
    for relu6_node in qat_student.graph.nodes:
        if relu6_node.op != "call_module":
            continue
        if not isinstance(qat_student.get_submodule(relu6_node.target), nn.ReLU6):
            continue
        pre_observer = relu6_node.args[0]
        post_users = list(relu6_node.users)
        if (
            not isinstance(pre_observer, torch.fx.Node)
            or pre_observer.op != "call_module"
            or not isinstance(qat_student.get_submodule(pre_observer.target), FakeQuantize)
            or len(post_users) != 1
            or post_users[0].op != "call_module"
            or not isinstance(qat_student.get_submodule(post_users[0].target), FakeQuantize)
        ):
            raise RuntimeError(f"Unexpected QAT graph around ReLU6 node {relu6_node.target}")
        post_observer = post_users[0]
        if qat_student.get_submodule(pre_observer.target) is not qat_student.get_submodule(
            post_observer.target
        ):
            raise RuntimeError(f"ReLU6 observers are not shared at {relu6_node.target}")
        rewrites.append((relu6_node, pre_observer, post_observer))

    for relu6_node, pre_observer, post_observer in rewrites:
        relu6_node.replace_input_with(pre_observer, pre_observer.args[0])
        setattr(qat_student, post_observer.target, build_qconfig().activation())
        qat_student.graph.erase_node(pre_observer)
        delattr(qat_student, pre_observer.target)

    qat_student.graph.lint()
    qat_student.recompile()
    return len(rewrites)


def build_qat_student(init_ckpt: Path) -> nn.Module:
    student = base.V3SmallReLU6Student(
        num_classes=base.NUM_CLASSES,
        width_mult=base.WIDTH_MULT,
    )
    load_student_state(student, init_ckpt)
    student.train()
    example_inputs = (torch.randn(1, 1, base.IMG_SIZE, base.IMG_SIZE),)
    qat_student = prepare_qat_fx(
        student,
        QConfigMapping().set_global(build_qconfig()),
        example_inputs,
        backend_config=build_signed_int8_backend_config(),
    )
    relu6_rewrites = align_relu6_observers_with_st(qat_student)
    if relu6_rewrites != 19:
        raise RuntimeError(f"Expected 19 ReLU6 observer rewrites, got {relu6_rewrites}.")
    activation_fake_quants = [
        name
        for name, module in qat_student.named_modules()
        if name.startswith("activation_post_process_")
        and isinstance(module, FakeQuantize)
    ]
    if len(activation_fake_quants) < 40:
        raise RuntimeError(
            "Full activation QAT preparation failed: "
            f"only {len(activation_fake_quants)} activation fake-quant modules found."
        )
    return qat_student.to(DEVICE)


def build_dataloaders() -> tuple[DataLoader, DataLoader, base.ReviewedNpyDataset, base.ReviewedNpyDataset]:
    train_ds = base.ReviewedNpyDataset(base.REVIEWED_ROOT, augment=True)
    val_ds = base.ReviewedNpyDataset(base.REVIEWED_VAL_ROOT, augment=False)
    num_workers = min(4, os.cpu_count() or 1)
    train_loader = DataLoader(
        train_ds,
        batch_size=QAT_BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=QAT_BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader, train_ds, val_ds


def soft_ce_loss(student_logits: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    soft_targets = base.SOFT_CLASS_PROBS[y_true].to(student_logits.device)
    log_prob = F.log_softmax(student_logits, dim=1)
    return -(soft_targets * log_prob).sum(dim=1).mean()


def kl_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
) -> torch.Tensor:
    return F.kl_div(
        F.log_softmax(student_logits / QAT_TEMPERATURE, dim=1),
        F.softmax(teacher_logits / QAT_TEMPERATURE, dim=1),
        reduction="batchmean",
    )


def train_one_epoch(
    student: nn.Module,
    teacher: FloatTeacher,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    class_weights: torch.Tensor,
) -> tuple[float, float, float, float, float]:
    student.train()
    teacher.eval()
    total_loss = 0.0
    total_ce = 0.0
    total_kl = 0.0
    total_reg = 0.0
    total_reg_kd = 0.0
    total = 0

    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True).float()
        y = y.to(DEVICE, non_blocking=True)
        x_student = base.make_student_input(x)

        with torch.no_grad():
            teacher_logits, teacher_reg = teacher(x_student)

        student_logits, student_reg = student(x_student)
        soft_targets = base.SOFT_CLASS_PROBS.to(student_logits.device)[y]
        ce_per_sample = -(soft_targets * F.log_softmax(student_logits, dim=1)).sum(dim=1)
        sample_weights = class_weights[y]
        ce_loss = (ce_per_sample * sample_weights).sum() / sample_weights.sum()
        kl_loss = kl_distill_loss(student_logits, teacher_logits)
        reg_per_sample = F.mse_loss(
            student_reg,
            base.REG_TARGETS.to(student_reg.device)[y],
            reduction="none",
        )
        reg_kd_per_sample = F.mse_loss(student_reg, teacher_reg.detach(), reduction="none")
        reg_loss = (reg_per_sample * sample_weights).sum() / sample_weights.sum()
        reg_kd_loss = (reg_kd_per_sample * sample_weights).sum() / sample_weights.sum()
        loss = (
            ce_loss
            + QAT_KD_WEIGHT * (QAT_TEMPERATURE ** 2) * kl_loss
            + QAT_REG_WEIGHT * reg_loss
            + QAT_REG_DISTILL_WEIGHT * reg_kd_loss
        )

        if QAT_FLOAT_DOMAIN_WEIGHT > 0:
            student.apply(torch.ao.quantization.disable_fake_quant)
            float_logits, float_reg = student(x_student)
            student.apply(torch.ao.quantization.enable_fake_quant)
            float_ce_per_sample = -(
                soft_targets * F.log_softmax(float_logits, dim=1)
            ).sum(dim=1)
            float_ce_loss = (
                float_ce_per_sample * sample_weights
            ).sum() / sample_weights.sum()
            float_kl_loss = kl_distill_loss(float_logits, teacher_logits)
            float_reg_per_sample = F.mse_loss(
                float_reg,
                base.REG_TARGETS.to(float_reg.device)[y],
                reduction="none",
            )
            float_reg_kd_per_sample = F.mse_loss(
                float_reg, teacher_reg.detach(), reduction="none"
            )
            float_reg_loss = (
                float_reg_per_sample * sample_weights
            ).sum() / sample_weights.sum()
            float_reg_kd_loss = (
                float_reg_kd_per_sample * sample_weights
            ).sum() / sample_weights.sum()
            float_loss = (
                float_ce_loss
                + QAT_KD_WEIGHT * (QAT_TEMPERATURE ** 2) * float_kl_loss
                + QAT_REG_WEIGHT * float_reg_loss
                + QAT_REG_DISTILL_WEIGHT * float_reg_kd_loss
            )
            loss = loss + QAT_FLOAT_DOMAIN_WEIGHT * float_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if QAT_GRAD_CLIP_NORM > 0:
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=QAT_GRAD_CLIP_NORM)
        optimizer.step()

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        total_ce += ce_loss.item() * batch_size
        total_kl += kl_loss.item() * batch_size
        total_reg += reg_loss.item() * batch_size
        total_reg_kd += reg_kd_loss.item() * batch_size
        total += batch_size

    denom = max(total, 1)
    return (
        total_loss / denom,
        total_ce / denom,
        total_kl / denom,
        total_reg / denom,
        total_reg_kd / denom,
    )


def capture_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def apply_export_freeze(model: nn.Module) -> None:
    model.eval()
    model.apply(torch.ao.quantization.disable_observer)
    model.apply(freeze_bn_stats)


class FrozenQATConv2d(nn.Module):
    def __init__(self, module: ConvBn2d, apply_relu: bool):
        super().__init__()
        if module.padding_mode != "zeros":
            raise ValueError(f"Unsupported QAT Conv padding mode: {module.padding_mode}")
        folded_weight, folded_bias = fuse_conv_bn_weights(
            module.weight.detach(),
            module.bias.detach() if module.bias is not None else None,
            module.bn.running_mean,
            module.bn.running_var,
            module.bn.eps,
            module.bn.weight,
            module.bn.bias,
        )
        self.weight = nn.Parameter(folded_weight.detach(), requires_grad=False)
        self.bias = nn.Parameter(folded_bias.detach(), requires_grad=False)
        self.weight_fake_quant = copy.deepcopy(module.weight_fake_quant)
        self.stride = module.stride
        self.padding = module.padding
        self.dilation = module.dilation
        self.groups = module.groups
        self.apply_relu = apply_relu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight_fake_quant(self.weight)
        output = F.conv2d(
            x,
            weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        return F.relu(output) if self.apply_relu else output


def replace_qat_conv_bn_for_export(model: nn.Module) -> int:
    replaced = 0
    for name, child in list(model.named_children()):
        if isinstance(child, ConvBnReLU2d):
            setattr(model, name, FrozenQATConv2d(child, apply_relu=True))
            replaced += 1
        elif isinstance(child, ConvBn2d):
            setattr(model, name, FrozenQATConv2d(child, apply_relu=False))
            replaced += 1
        else:
            replaced += replace_qat_conv_bn_for_export(child)
    return replaced


def rebuild_qat_student_from_state(state_dict: dict[str, torch.Tensor]) -> nn.Module:
    export_model = build_qat_student(QAT_INIT_CKPT).cpu()
    load_qat_state_forgiving(export_model, state_dict)
    return export_model


def summarize_onnx_eval(name: str, total: int, raw_correct: int, deploy_correct: int, conf_mat: np.ndarray) -> str:
    return (
        f"{name}: total={total} raw_acc={raw_correct / max(total, 1):.4f} "
        f"deploy_acc={deploy_correct / max(total, 1):.4f}\n"
        f"{base.summarize_confusion_matrix(conf_mat)}"
    )


def evaluate_onnx_on_npy_dataset(
    onnx_path: Path,
    dataset: base.ReviewedNpyDataset,
) -> tuple[float, float, np.ndarray]:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
    raw_correct = 0
    deploy_correct = 0
    total = 0
    conf_mat = np.zeros((base.NUM_CLASSES, base.NUM_CLASSES), dtype=np.int64)

    for arr_tensor, label_tensor in dataset:
        x = arr_tensor.numpy()[None, :, :, :].astype(np.float32)
        outputs = sess.run(None, {"input": x})
        logits = np.asarray(outputs[0]).reshape(-1).astype(np.float32)
        reg = float(np.asarray(outputs[1]).reshape(-1)[0])
        reg = max(0.0, min(1.0, reg))
        raw_pred, deploy_pred = base.board_style_class(logits, reg)
        label = int(label_tensor.item())
        raw_correct += int(raw_pred == label)
        deploy_correct += int(deploy_pred == label)
        conf_mat[label, deploy_pred] += 1
        total += 1

    return raw_correct / max(total, 1), deploy_correct / max(total, 1), conf_mat


def export_qdq_onnx(student: nn.Module, onnx_path: Path) -> set[str]:
    export_model = rebuild_qat_student_from_state(capture_state_dict(student))
    with torch.no_grad():
        export_model.eval()
        export_model(torch.randn(1, 1, base.IMG_SIZE, base.IMG_SIZE))
    apply_export_freeze(export_model)
    replaced_conv_bn = replace_qat_conv_bn_for_export(export_model)
    if replaced_conv_bn != 34:
        raise RuntimeError(
            f"Expected to fold 34 QAT Conv-BN modules, got {replaced_conv_bn}."
        )
    with torch.no_grad():
        export_model(torch.randn(1, 1, base.IMG_SIZE, base.IMG_SIZE))

    QAT_RAW_ONNX.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        export_model,
        torch.randn(1, 1, base.IMG_SIZE, base.IMG_SIZE),
        str(QAT_RAW_ONNX),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits", "reg"],
        dynamic_axes=None,
    )
    # PyTorch can emit duplicate node names for repeated FX module paths;
    # ONNX Runtime rejects those names even though tensor wiring is valid.
    raw_model = onnx.load(str(QAT_RAW_ONNX))
    for index, node in enumerate(raw_model.graph.node):
        # ORT creates internal names such as node_0085 while optimizing QDQ.
        node.name = f"qat_export_source_{index:04d}"
    onnx.save(raw_model, str(QAT_RAW_ONNX))
    cleanup = clean_qat_qdq_for_st(QAT_RAW_ONNX, onnx_path)
    activation_q_count = int(cleanup["op_counts"].get("QuantizeLinear", 0))
    if activation_q_count not in {49, 96}:
        raise RuntimeError(
            f"Expected full-QDQ or optimized ST activation Q nodes, got {activation_q_count}."
        )
    print(f"Raw full-QDQ ONNX: {QAT_RAW_ONNX.resolve()}")
    print(f"ST-clean full-QDQ ONNX: {onnx_path.resolve()}")
    print(
        "ST cleanup: "
        f"canonicalized={cleanup['canonicalized_qdq_inputs']} "
        f"activation_q={activation_q_count} "
        f"max_error={cleanup['max_abs_error']:.8g}"
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    op_types = {node.op_type for node in onnx_model.graph.node}
    if "QuantizeLinear" not in op_types or "DequantizeLinear" not in op_types:
        raise RuntimeError("Exported ONNX does not contain QDQ nodes.")
    if "BatchNormalization" in op_types or "Div" in op_types:
        raise RuntimeError("ST-clean ONNX still contains QAT training operators.")
    return op_types


def save_checkpoint(
    model: nn.Module,
    epoch: int,
    best_result: base.EvalResult,
    onnx_op_types: set[str] | None = None,
) -> None:
    QAT_STUDENT_CKPT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": capture_state_dict(model),
        "epoch": epoch,
        "deploy_acc": best_result.deploy_acc,
        "raw_acc": best_result.raw_acc,
        "false_continue": best_result.false_continue,
        "false_stop": best_result.false_stop,
        "half_recall": best_result.half_recall,
        "full_recall": best_result.full_recall,
        "abnormal_recall": best_result.abnormal_recall,
    }
    if onnx_op_types is not None:
        payload["onnx_op_types"] = sorted(onnx_op_types)
    torch.save(payload, QAT_STUDENT_CKPT)


def load_saved_qat_state(model: nn.Module) -> tuple[int, dict[str, object]]:
    if not QAT_STUDENT_CKPT.exists():
        raise FileNotFoundError(f"QAT checkpoint not found: {QAT_STUDENT_CKPT}")
    obj = torch.load(QAT_STUDENT_CKPT, map_location="cpu")
    load_qat_state_forgiving(model, obj["model_state_dict"])
    return int(obj.get("epoch", 0)), obj


def better_qat_eval(current: base.EvalResult, best: base.EvalResult | None) -> bool:
    if QAT_SELECTION_MODE == "safety":
        return base.better_eval(current, best)
    if QAT_SELECTION_MODE != "p4_accuracy":
        raise ValueError(f"Unsupported QAT_SELECTION_MODE={QAT_SELECTION_MODE!r}")
    if best is None:
        return True
    current_key = (
        current.deploy_acc,
        current.raw_acc,
        -current.false_continue,
        -current.false_stop,
        current.abnormal_recall,
        current.half_recall,
        current.full_recall,
        -current.loss,
    )
    best_key = (
        best.deploy_acc,
        best.raw_acc,
        -best.false_continue,
        -best.false_stop,
        best.abnormal_recall,
        best.half_recall,
        best.full_recall,
        -best.loss,
    )
    return current_key > best_key


def better_dual_eval(
    current: base.EvalResult,
    current_float: base.EvalResult,
    best: base.EvalResult | None,
    best_float: base.EvalResult | None,
) -> bool:
    if best is None or best_float is None:
        return True
    current_key = (
        min(current.deploy_acc, current_float.deploy_acc),
        current.deploy_acc + current_float.deploy_acc,
        min(current.half_recall, current_float.half_recall),
        min(current.full_recall, current_float.full_recall),
        min(current.abnormal_recall, current_float.abnormal_recall),
        -current.loss - current_float.loss,
    )
    best_key = (
        min(best.deploy_acc, best_float.deploy_acc),
        best.deploy_acc + best_float.deploy_acc,
        min(best.half_recall, best_float.half_recall),
        min(best.full_recall, best_float.full_recall),
        min(best.abnormal_recall, best_float.abnormal_recall),
        -best.loss - best_float.loss,
    )
    return current_key > best_key


def main() -> None:
    set_seed(SEED)
    train_loader, val_loader, train_ds, val_ds = build_dataloaders()

    train_counts = np.bincount([label for _, label in train_ds.samples], minlength=base.NUM_CLASSES)
    val_counts = np.bincount([label for _, label in val_ds.samples], minlength=base.NUM_CLASSES)
    print(f"Train root: {base.REVIEWED_ROOT}")
    print(f"Val root:   {base.REVIEWED_VAL_ROOT}")
    print(f"Train counts: {train_counts.tolist()}")
    print(f"Val counts:   {val_counts.tolist()}")
    class_weight_values = np.power(
        train_counts.astype(np.float32).mean() / np.maximum(train_counts, 1),
        QAT_CLASS_BALANCE_POWER,
    )
    class_weight_values /= class_weight_values.mean()
    class_weights = torch.tensor(class_weight_values, dtype=torch.float32, device=DEVICE)
    print(f"Class weights: {[round(float(value), 4) for value in class_weight_values]}")
    print(f"Init ckpt:    {QAT_INIT_CKPT}")
    print(f"Teacher ckpt: {QAT_TEACHER_CKPT}")
    print(f"QAT ckpt:     {QAT_STUDENT_CKPT}")
    print(f"QAT onnx:     {QAT_ONNX}")
    print(
        "QAT config: "
        f"epochs={QAT_EPOCHS} batch={QAT_BATCH_SIZE} lr={QAT_LEARNING_RATE:.2e} "
        f"wd={QAT_WEIGHT_DECAY:.2e} temp={QAT_TEMPERATURE:.2f} "
        f"kd_w={QAT_KD_WEIGHT:.3f} reg_w={QAT_REG_WEIGHT:.3f} reg_kd_w={QAT_REG_DISTILL_WEIGHT:.3f} "
        f"selection={QAT_SELECTION_MODE} class_balance_power={QAT_CLASS_BALANCE_POWER:.2f} "
        f"float_domain_w={QAT_FLOAT_DOMAIN_WEIGHT:.3f} "
        f"espdl_aligned={QAT_ESP_DL_ALIGNED} pow2_round={QAT_POW2_ROUND}"
    )
    print(
        "Freeze schedule: "
        f"observer_warmup={QAT_OBSERVER_WARMUP_EPOCHS} "
        f"freeze_bn_epoch={QAT_FREEZE_BN_EPOCH} "
        f"early_stop_patience={QAT_EARLY_STOP_PATIENCE} "
        f"early_stop_min_epoch={QAT_EARLY_STOP_MIN_EPOCH}"
    )

    teacher = FloatTeacher(QAT_TEACHER_CKPT).to(DEVICE)
    student = build_qat_student(QAT_INIT_CKPT)
    if QAT_RESUME_CKPT is not None:
        resume_obj = torch.load(QAT_RESUME_CKPT, map_location="cpu")
        resume_state = resume_obj.get("model_state_dict") if isinstance(resume_obj, dict) else None
        if not isinstance(resume_state, dict):
            raise RuntimeError(f"Missing model_state_dict in resume checkpoint: {QAT_RESUME_CKPT}")
        load_qat_state_forgiving(student, resume_state)
        student.apply(torch.ao.quantization.disable_observer)
        student.apply(freeze_bn_stats)
        print(f"Resumed QAT state: {QAT_RESUME_CKPT}")
    eval_wrapper = StudentEvalWrapper(student)
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=QAT_LEARNING_RATE,
        weight_decay=QAT_WEIGHT_DECAY,
    )

    QAT_TRAIN_LOG_TXT.parent.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    if QAT_EXPORT_ONLY:
        loaded_epoch, saved_obj = load_saved_qat_state(student)
        print(f"Loaded saved QAT state from epoch {loaded_epoch}")
        op_types = export_qdq_onnx(student, QAT_ONNX)
        onnx_raw_acc, onnx_deploy_acc, onnx_conf_mat = evaluate_onnx_on_npy_dataset(QAT_ONNX, val_ds)
        export_summary = (
            f"Export-only QDQ ops: {sorted(op_types)}\n"
            f"{summarize_onnx_eval('Export-only val', len(val_ds), int(round(onnx_raw_acc * len(val_ds))), int(round(onnx_deploy_acc * len(val_ds))), onnx_conf_mat)}\n"
        )
        print(export_summary)
        log_lines.append(export_summary)
        save_checkpoint(
            student,
            loaded_epoch,
            base.EvalResult(
                loss=float(saved_obj.get("loss", 0.0)),
                raw_acc=float(saved_obj.get("raw_acc", onnx_raw_acc)),
                raw_conf_mat=onnx_conf_mat.copy(),
                deploy_acc=float(saved_obj.get("deploy_acc", onnx_deploy_acc)),
                deploy_conf_mat=onnx_conf_mat.copy(),
                false_continue=int(saved_obj.get("false_continue", 0)),
                false_stop=int(saved_obj.get("false_stop", 0)),
                half_recall=float(saved_obj.get("half_recall", 0.0)),
                full_recall=float(saved_obj.get("full_recall", 0.0)),
                abnormal_recall=float(saved_obj.get("abnormal_recall", 0.0)),
            ),
            onnx_op_types=op_types,
        )
        QAT_TRAIN_LOG_TXT.write_text("\n".join(log_lines), encoding="utf-8")
        return

    best_result: base.EvalResult | None = None
    best_float_result: base.EvalResult | None = None
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    bad_epochs = 0
    observers_frozen = QAT_RESUME_CKPT is not None
    bn_frozen = QAT_RESUME_CKPT is not None

    for epoch in range(1, QAT_EPOCHS + 1):
        if (not observers_frozen) and epoch > QAT_OBSERVER_WARMUP_EPOCHS:
            student.apply(torch.ao.quantization.disable_observer)
            observers_frozen = True
            print(f"Observer freeze enabled at epoch {epoch}")
            log_lines.append(f"Observer freeze enabled at epoch {epoch}")
        if (not bn_frozen) and epoch >= QAT_FREEZE_BN_EPOCH:
            student.apply(freeze_bn_stats)
            bn_frozen = True
            print(f"BN stats freeze enabled at epoch {epoch}")
            log_lines.append(f"BN stats freeze enabled at epoch {epoch}")

        train_loss, train_ce, train_kl, train_reg, train_reg_kd = train_one_epoch(
            student,
            teacher,
            train_loader,
            optimizer,
            class_weights,
        )
        eval_result = base.evaluate(eval_wrapper, val_loader)
        float_eval_result: base.EvalResult | None = None
        if QAT_FLOAT_DOMAIN_WEIGHT > 0:
            student.apply(torch.ao.quantization.disable_fake_quant)
            float_eval_result = base.evaluate(eval_wrapper, val_loader)
            student.apply(torch.ao.quantization.enable_fake_quant)
        epoch_log = (
            f"Epoch {epoch:03d}/{QAT_EPOCHS} | "
            f"train_loss={train_loss:.4f} ce={train_ce:.4f} kl={train_kl:.4f} "
            f"reg={train_reg:.4f} reg_kd={train_reg_kd:.4f} "
            f"| val_loss={eval_result.loss:.4f} raw_acc={eval_result.raw_acc:.4f} "
            f"deploy_acc={eval_result.deploy_acc:.4f} "
            f"| stop_err(fc={eval_result.false_continue} fs={eval_result.false_stop}) "
            f"| deploy_recalls[h={eval_result.half_recall:.3f} f={eval_result.full_recall:.3f} a={eval_result.abnormal_recall:.3f}] "
            f"| observers={'off' if observers_frozen else 'on'} "
            f"| bn={'frozen' if bn_frozen else 'train'}"
        )
        print(epoch_log)
        print(base.summarize_confusion_matrix(eval_result.deploy_conf_mat))
        log_lines.append(epoch_log)
        log_lines.append(base.summarize_confusion_matrix(eval_result.deploy_conf_mat))
        if float_eval_result is not None:
            float_epoch_log = (
                f"Float-domain val: loss={float_eval_result.loss:.4f} "
                f"raw_acc={float_eval_result.raw_acc:.4f} "
                f"deploy_acc={float_eval_result.deploy_acc:.4f} "
                f"recalls[h={float_eval_result.half_recall:.3f} "
                f"f={float_eval_result.full_recall:.3f} "
                f"a={float_eval_result.abnormal_recall:.3f}]"
            )
            print(float_epoch_log)
            log_lines.append(float_epoch_log)

        selection_ready = observers_frozen and bn_frozen
        is_better = (
            better_dual_eval(eval_result, float_eval_result, best_result, best_float_result)
            if float_eval_result is not None
            else better_qat_eval(eval_result, best_result)
        )
        if selection_ready and is_better:
            best_result = eval_result
            best_float_result = float_eval_result
            best_epoch = epoch
            best_state_dict = capture_state_dict(student)
            bad_epochs = 0
            save_checkpoint(student, epoch, eval_result)
        elif selection_ready:
            bad_epochs += 1
            if epoch >= QAT_EARLY_STOP_MIN_EPOCH and bad_epochs >= QAT_EARLY_STOP_PATIENCE:
                print("Early stopping triggered.")
                log_lines.append("Early stopping triggered.")
                break

    if best_result is None or best_state_dict is None:
        raise RuntimeError("QAT finished without producing a best checkpoint.")

    load_qat_state_forgiving(student, best_state_dict)
    op_types = export_qdq_onnx(student, QAT_ONNX)
    onnx_raw_acc, onnx_deploy_acc, onnx_conf_mat = evaluate_onnx_on_npy_dataset(QAT_ONNX, val_ds)

    summary = base.summarize_best_result(best_epoch, best_result)
    onnx_summary = (
        f"QDQ ONNX ops: {sorted(op_types)}\n"
        f"QDQ ONNX contains BatchNormalization={'BatchNormalization' in op_types} "
        f"Div={'Div' in op_types}\n"
        f"{summarize_onnx_eval('QDQ val', len(val_ds), int(round(onnx_raw_acc * len(val_ds))), int(round(onnx_deploy_acc * len(val_ds))), onnx_conf_mat)}"
    )
    print("\n" + summary)
    print(onnx_summary)
    log_lines.append("")
    log_lines.append(summary)
    log_lines.append(onnx_summary)
    QAT_TRAIN_LOG_TXT.write_text("\n".join(log_lines), encoding="utf-8")
    save_checkpoint(student, best_epoch, best_result, onnx_op_types=op_types)
    print(f"Training summary saved to: {QAT_TRAIN_LOG_TXT.resolve()}")


if __name__ == "__main__":
    main()
