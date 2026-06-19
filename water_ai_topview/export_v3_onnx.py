# -*- coding: utf-8 -*-
"""PyTorch float32 export helper for the student deployment path.

Project role
------------
- Exports the trained MobileNetV2 student for ST Edge AI.
- The exported artifact must remain pure float32 and free of quantization nodes.

Rules
-----
- Do not export the legacy PyTorch WaterCNN model here.
- Do not perform QAT or any Python-side quantization.
- Validate the exported ONNX and fail fast if quantization nodes are present.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch

from train import MobileNetV2Student, NUM_CLASSES, IMG_SIZE

INPUT_SHAPE = (1, 1, IMG_SIZE, IMG_SIZE)
FORBIDDEN_OPS = {"QuantizeLinear", "DequantizeLinear"}


def load_student(checkpoint_path: Path, width_mult: float = 0.5) -> torch.nn.Module:
    student = MobileNetV2Student(num_classes=NUM_CLASSES, width_mult=width_mult)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "student_state_dict" in checkpoint:
        student.load_state_dict(checkpoint["student_state_dict"])
    elif isinstance(checkpoint, dict):
        student.load_state_dict(checkpoint)
    else:
        raise TypeError(f"Unsupported student checkpoint format: {type(checkpoint)!r}")
    student.eval()
    return student


def export_onnx(model: torch.nn.Module, output_path: Path):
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
        output_names=["logits"],
        dynamic_axes=None,
    )
    print(f"ONNX export finished: {output_path.resolve()}")


def validate_float32_onnx(onnx_path: Path):
    model = onnx.load(str(onnx_path))
    found = sorted({node.op_type for node in model.graph.node} & FORBIDDEN_OPS)
    if found:
        raise RuntimeError(f"Forbidden quantization nodes found in ONNX: {found}")
    print("ONNX validation passed: no QuantizeLinear / DequantizeLinear nodes found.")


def main():
    parser = argparse.ArgumentParser(description="Export pure float32 student to ONNX.")
    parser.add_argument("--student-ckpt", default="workspace/best_student_v3.pth", help="Trained student checkpoint path")
    parser.add_argument("--output", default="workspace/mobilenetv2_student_float32.onnx", help="Output ONNX path")
    parser.add_argument("--width-mult", type=float, default=0.5, help="Model width multiplier")
    args = parser.parse_args()

    checkpoint_path = Path(args.student_ckpt)
    output_path = Path(args.output)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Student checkpoint not found: {checkpoint_path}")

    student = load_student(checkpoint_path, width_mult=args.width_mult)
    export_onnx(student, output_path)
    validate_float32_onnx(output_path)


if __name__ == "__main__":
    main()
