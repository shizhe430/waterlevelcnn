# -*- coding: utf-8 -*-
"""统一学生模型 ONNX 导出脚本（支持策略 B/C/D 三种学生）。

用法示例
--------
策略 D（V3-Small w=0.5 + ReLU6，禁用 SE）:
  python export_student.py --arch v3_relu6 --width-mult 0.5 --se disable \
      --ckpt workspace/best_v3_w05_relu6_distill.pth

策略 C（FD-MobileNet w=0.25）:
  python export_student.py --arch fd_mobilenet --width-mult 0.25 \
      --ckpt workspace/best_fd_mobilenet.pth

策略 B（SimpleCNN）:
  python export_student.py --arch simple_cnn --width-mult 1.0 \
      --ckpt workspace/best_simple_cnn.pth

导出策略
--------
- 仅导出纯 float32 ONNX（不插入任何量化节点）
- 量化交由下游 ST Edge AI 工具链处理
- 校验输出 ONNX 不含 QuantizeLinear / DequantizeLinear 节点
- 可选 --se disable：将所有 SqueezeExcitation 替换为 Identity（仅 V3 相关）
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch
import torch.nn as nn


IMG_SIZE = 224
NUM_CLASSES = 5
INPUT_SHAPE = (1, 1, IMG_SIZE, IMG_SIZE)
FORBIDDEN_OPS = {"QuantizeLinear", "DequantizeLinear"}


# ---------------------------
# SE 禁用工具（仅对 V3 架构有效）
# ---------------------------
def disable_se(model: nn.Module) -> int:
    """将所有 SqueezeExcitation 替换为 Identity，返回禁用数量。"""
    count = 0
    for name, module in list(model.named_modules()):
        if type(module).__name__ == "SqueezeExcitation":
            parts = name.split(".")
            parent = model
            for p in parts[:-1]:
                # named_modules 的 name 用 . 分隔各级子模块
                parent = getattr(parent, p)
            setattr(parent, parts[-1], nn.Identity())
            count += 1
            print(f"  [DISABLE] SE: {name}")
    return count


# ---------------------------
# 模型加载（按架构分派）
# ---------------------------
def build_model(arch: str, width_mult: float) -> nn.Module:
    if arch == "v3_relu6":
        from train_distill_v3_w05_relu6 import V3SmallReLU6Student
        return V3SmallReLU6Student(num_classes=NUM_CLASSES, width_mult=width_mult)
    elif arch == "fd_mobilenet":
        from train_fd_mobilenet import FDMobileNet
        return FDMobileNet(num_classes=NUM_CLASSES, width_mult=width_mult)
    elif arch == "fd_mobilenet_v2":
        from train_fd_mobilenet_v2 import FDMobileNet
        return FDMobileNet(num_classes=NUM_CLASSES, width_mult=width_mult)
    elif arch == "simple_cnn":
        from train_simple_cnn import SimpleCNN
        return SimpleCNN(num_classes=NUM_CLASSES, width_mult=width_mult)
    else:
        raise ValueError(f"Unknown arch: {arch}. Use v3_relu6 | fd_mobilenet | fd_mobilenet_v2 | simple_cnn")


def load_checkpoint(model: nn.Module, ckpt_path: Path):
    """加载学生 checkpoint，兼容多种 key 容器。"""
    obj = torch.load(ckpt_path, map_location="cpu")
    if isinstance(obj, dict):
        for key in ("student_state_dict", "state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                model.load_state_dict(obj[key])
                return
        model.load_state_dict(obj)
    else:
        model.load_state_dict(obj)


# ---------------------------
# ONNX 导出 + 校验
# ---------------------------
def export_onnx(model: nn.Module, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(*INPUT_SHAPE, dtype=torch.float32)
    torch.onnx.export(
        model.cpu(), dummy, str(output_path),
        export_params=True, opset_version=13, do_constant_folding=True,
        input_names=["input"], output_names=["logits", "reg"], dynamic_axes=None,
    )
    print(f"ONNX export finished: {output_path.resolve()}")


def verify_onnx(onnx_path: Path):
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    print("  ONNX check passed")

    op_types = {n.op_type for n in onnx_model.graph.node}
    bad = op_types & FORBIDDEN_OPS
    if bad:
        raise RuntimeError(
            f"Forbidden quantization nodes found in ONNX: {bad}. "
            "Quantization must be delegated to ST Edge AI toolchain."
        )
    print(f"  No quantization nodes (opset types: {sorted(op_types)})")


# ---------------------------
# Main
# ---------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Export MCU-friendly student ONNX (float32, no quant nodes)."
    )
    parser.add_argument("--arch", required=True,
                        choices=["v3_relu6", "fd_mobilenet", "fd_mobilenet_v2", "simple_cnn"],
                        help="Student architecture")
    parser.add_argument("--ckpt", required=True, help="Checkpoint path")
    parser.add_argument("--output", help="Output ONNX path (default: workspace/<arch>.onnx)")
    parser.add_argument("--width-mult", type=float, default=None,
                        help="Width multiplier (default: per-arch default)")
    parser.add_argument("--se", choices=["keep", "disable"], default="keep",
                        help="SE handling for V3 arch (keep | disable)")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # 推断默认 width_mult
    if args.width_mult is None:
        default_wm = {"v3_relu6": 0.5, "fd_mobilenet": 0.25, "fd_mobilenet_v2": 0.35, "simple_cnn": 1.0}
        width_mult = default_wm[args.arch]
        print(f"Using default width_mult={width_mult} for arch={args.arch}")
    else:
        width_mult = args.width_mult

    output = Path(args.output) if args.output else Path(f"workspace/{args.arch}_float32.onnx")

    print(f"Building {args.arch} (width_mult={width_mult})...")
    model = build_model(args.arch, width_mult)

    print(f"Loading checkpoint from {ckpt_path}")
    load_checkpoint(model, ckpt_path)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {n_params:,}")

    if args.se == "disable":
        print("Disabling SE modules...")
        n_disabled = disable_se(model)
        if n_disabled == 0:
            print("  (no SE modules found — arch may not have any)")
        else:
            print(f"  Disabled {n_disabled} SE module(s)")

    print("Exporting ONNX...")
    export_onnx(model, output)

    print("Verifying ONNX...")
    verify_onnx(output)

    # 前向 sanity check
    with torch.no_grad():
        dummy = torch.randn(*INPUT_SHAPE, dtype=torch.float32)
        cls_out, reg_out = model(dummy)
        print(f"  forward OK: cls={tuple(cls_out.shape)}, reg={tuple(reg_out.shape)}")


if __name__ == "__main__":
    main()
