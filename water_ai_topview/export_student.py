# -*- coding: utf-8 -*-
"""Export student models to float32 ONNX for MCU deployment."""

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


def disable_se(model: nn.Module) -> int:
    """Replace every SqueezeExcitation block with Identity."""
    count = 0
    for name, module in list(model.named_modules()):
        if type(module).__name__ != "SqueezeExcitation":
            continue
        parts = name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], nn.Identity())
        count += 1
        print(f"  [DISABLE] SE: {name}")
    return count


def build_model(arch: str, width_mult: float) -> nn.Module:
    if arch == "v3_relu6":
        from train_distill_v3_w05_relu6 import V3SmallReLU6Student

        return V3SmallReLU6Student(num_classes=NUM_CLASSES, width_mult=width_mult)
    if arch == "fd_mobilenet":
        from train_fd_mobilenet import FDMobileNet

        return FDMobileNet(num_classes=NUM_CLASSES, width_mult=width_mult)
    if arch == "fd_mobilenet_v2":
        from train_fd_mobilenet_v2 import FDMobileNet

        return FDMobileNet(num_classes=NUM_CLASSES, width_mult=width_mult)
    if arch == "simple_cnn":
        from train_simple_cnn import SimpleCNN

        return SimpleCNN(num_classes=NUM_CLASSES, width_mult=width_mult)
    raise ValueError(f"Unknown arch: {arch}")


def load_checkpoint(model: nn.Module, ckpt_path: Path) -> None:
    obj = torch.load(ckpt_path, map_location="cpu")
    if isinstance(obj, dict):
        for key in ("student_state_dict", "state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                model.load_state_dict(obj[key])
                return
        model.load_state_dict(obj)
        return
    model.load_state_dict(obj)


class ClassificationOnlyWrapper(nn.Module):
    """Expose only classification logits for deployment/export."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


def export_onnx(model: nn.Module, output_path: Path, cls_only: bool = False) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(*INPUT_SHAPE, dtype=torch.float32)
    output_names = ["logits"] if cls_only else ["logits", "reg"]
    torch.onnx.export(
        model.cpu(),
        dummy,
        str(output_path),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=output_names,
        dynamic_axes=None,
    )
    print(f"ONNX export finished: {output_path.resolve()}")


def verify_onnx(onnx_path: Path) -> None:
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    print("  ONNX check passed")

    op_types = {node.op_type for node in onnx_model.graph.node}
    bad = op_types & FORBIDDEN_OPS
    if bad:
        raise RuntimeError(
            f"Forbidden quantization nodes found in ONNX: {bad}. "
            "Quantization must be delegated to ST Edge AI toolchain."
        )
    print(f"  No quantization nodes (opset types: {sorted(op_types)})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export MCU-friendly student ONNX (float32, no quant nodes)."
    )
    parser.add_argument(
        "--arch",
        required=True,
        choices=["v3_relu6", "fd_mobilenet", "fd_mobilenet_v2", "simple_cnn"],
        help="Student architecture",
    )
    parser.add_argument("--ckpt", required=True, help="Checkpoint path")
    parser.add_argument("--output", help="Output ONNX path")
    parser.add_argument(
        "--width-mult",
        type=float,
        default=None,
        help="Width multiplier (default: per-arch default)",
    )
    parser.add_argument(
        "--se",
        choices=["keep", "disable"],
        default="keep",
        help="SE handling for V3 arch (keep | disable)",
    )
    parser.add_argument(
        "--cls-only",
        action="store_true",
        help="Export a single-output ONNX that keeps only class logits",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    default_wm = {
        "v3_relu6": 0.5,
        "fd_mobilenet": 0.25,
        "fd_mobilenet_v2": 0.35,
        "simple_cnn": 1.0,
    }
    width_mult = args.width_mult if args.width_mult is not None else default_wm[args.arch]
    if args.width_mult is None:
        print(f"Using default width_mult={width_mult} for arch={args.arch}")

    if args.output:
        output = Path(args.output)
    else:
        suffix = "_cls_only" if args.cls_only else ""
        output = Path(f"workspace/{args.arch}_float32{suffix}.onnx")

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
            print("  (no SE modules found)")
        else:
            print(f"  Disabled {n_disabled} SE module(s)")

    export_model: nn.Module = ClassificationOnlyWrapper(model) if args.cls_only else model

    print("Exporting ONNX...")
    export_onnx(export_model, output, cls_only=args.cls_only)

    print("Verifying ONNX...")
    verify_onnx(output)

    with torch.no_grad():
        dummy = torch.randn(*INPUT_SHAPE, dtype=torch.float32)
        out = export_model(dummy)
        if isinstance(out, (tuple, list)):
            cls_out, reg_out = out
            print(f"  forward OK: cls={tuple(cls_out.shape)}, reg={tuple(reg_out.shape)}")
        else:
            print(f"  forward OK: logits={tuple(out.shape)}")


if __name__ == "__main__":
    main()
