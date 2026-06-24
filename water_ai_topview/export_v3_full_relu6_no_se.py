# -*- coding: utf-8 -*-
"""导出 ReLU6 版 FullV3Student ONNX（禁用 SE + Hardswish→ReLU6）。

适合 ST Edge AI INT8 量化：Conv + ReLU6 可融合，无 Q/DQ 开销。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch
import torch.nn as nn

from train_v3_full_relu6 import FullV3StudentReLU6, NUM_CLASSES, IMG_SIZE

INPUT_SHAPE = (1, 1, IMG_SIZE, IMG_SIZE)
FORBIDDEN_OPS = {"QuantizeLinear", "DequantizeLinear"}


def disable_se(model: nn.Module) -> nn.Module:
    for name, module in list(model.named_modules()):
        if type(module).__name__ == "SqueezeExcitation":
            parts = name.split(".", 1)
            if len(parts) == 1:
                setattr(model, parts[0], nn.Identity())
            else:
                parent = dict(model.named_children())[parts[0]]
                remaining = parts[1]
                for p in remaining.split(".")[:-1]:
                    parent = dict(parent.named_children())[p]
                setattr(parent, remaining.split(".")[-1], nn.Identity())
            print(f"  [DISABLE] SE: {name}")
    return model


def load_student(checkpoint_path: Path, width_mult: float = 1.0) -> nn.Module:
    model = FullV3StudentReLU6(num_classes=NUM_CLASSES, width_mult=width_mult)
    obj = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(obj, dict):
        for key in ("state_dict", "student_state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                model.load_state_dict(obj[key])
                break
        else:
            model.load_state_dict(obj)
    else:
        model.load_state_dict(obj)
    model.eval()
    return model


def export_onnx(model: nn.Module, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(*INPUT_SHAPE, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits", "_Sigmoid_0"],
        dynamic_axes=None,
    )
    print(f"ONNX export finished: {output_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Export ReLU6 FullV3Student ONNX with SE disabled."
    )
    parser.add_argument("--ckpt", default="workspace/best_v3_full_relu6.pth", help="Checkpoint path")
    parser.add_argument("--output", default="workspace/v3_full_relu6_no_se_float32.onnx", help="Output ONNX")
    parser.add_argument("--width-mult", type=float, default=1.0, help="Width multiplier")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"Loading model from {ckpt_path}")
    model = load_student(ckpt_path, width_mult=args.width_mult)

    print("Disabling SE modules...")
    model = disable_se(model)

    print("Exporting ONNX...")
    export_onnx(model, Path(args.output))

    print("Verifying ONNX...")
    onnx_model = onnx.load(str(args.output))
    onnx.checker.check_model(onnx_model)
    print(f"  ONNX check passed")

    with torch.no_grad():
        dummy = torch.randn(*INPUT_SHAPE, dtype=torch.float32)
        cls_out, reg_out = model(dummy)
        print(f"  forward OK: cls={cls_out.shape}, reg={reg_out.shape}")


if __name__ == "__main__":
    main()
