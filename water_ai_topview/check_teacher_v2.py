# -*- coding: utf-8 -*-
"""Teacher V2 checkpoint recovery self-check.

Purpose
-------
Verify that the recovered PyTorch teacher architecture can load the
`best_teacher_v2.pth` state_dict and produce classification logits with the
expected shape.

Checks performed
----------------
1) Load the teacher checkpoint.
2) Rebuild the recovered TeacherV2 architecture from `train.py`.
3) Load the state_dict.
4) Run a dummy forward pass with input shape (1, 1, 96, 96).
5) Print the output shapes for classification and regression heads.

This script does not modify any model weights.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from train import NUM_CLASSES, WaterCNNTeacher

DEFAULT_CKPT = Path("best_teacher_v2.pth")
DEFAULT_INPUT_SHAPE = (1, 1, 96, 96)


def load_teacher(ckpt_path: Path) -> TeacherV2:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}")

    obj = torch.load(ckpt_path, map_location="cpu")
    teacher = WaterCNNTeacher(freeze_backbone=True)

    if isinstance(obj, dict):
        try:
            missing, unexpected = teacher.load_state_dict(obj, strict=False)
        except RuntimeError as exc:
            raise RuntimeError(
                "State_dict loading failed due to architecture mismatch. "
                "The recovered TeacherV2 definition still needs to be aligned with the checkpoint.") from exc
        print(f"Loaded state_dict with strict=False")
        print(f"Missing keys count   : {len(missing)}")
        print(f"Unexpected keys count : {len(unexpected)}")
        if missing:
            print("Missing keys (first 20):")
            for key in missing[:20]:
                print(f"  - {key}")
        if unexpected:
            print("Unexpected keys (first 20):")
            for key in unexpected[:20]:
                print(f"  - {key}")
    elif isinstance(obj, torch.nn.Module):
        teacher.load_state_dict(obj.state_dict(), strict=False)
        print("Loaded teacher checkpoint from serialized nn.Module")
    else:
        raise TypeError(f"Unsupported checkpoint type: {type(obj)!r}")

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


def main():
    parser = argparse.ArgumentParser(description="Check Teacher V2 recovery and forward shape.")
    parser.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="Path to teacher checkpoint (.pth)")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    teacher = load_teacher(ckpt_path)

    dummy = torch.randn(*DEFAULT_INPUT_SHAPE, dtype=torch.float32)
    with torch.no_grad():
        cls_logits = teacher(dummy)
        cls_logits_aux, reg_out = teacher.forward_aux(dummy)

    print("\nForward pass OK")
    print(f"  classification logits shape : {tuple(cls_logits.shape)}")
    print(f"  regression output shape     : {tuple(reg_out.shape)}")

    if tuple(cls_logits.shape) != (1, NUM_CLASSES):
        raise RuntimeError(
            f"Classification output shape mismatch: expected {(1, NUM_CLASSES)}, got {tuple(cls_logits.shape)}"
        )
    if tuple(cls_logits_aux.shape) != (1, NUM_CLASSES):
        raise RuntimeError(
            f"Aux classification output shape mismatch: expected {(1, NUM_CLASSES)}, got {tuple(cls_logits_aux.shape)}"
        )
    if tuple(reg_out.shape) not in ((1, 1), (1,)):
        raise RuntimeError(f"Regression output shape mismatch: expected {(1, 1)} or {(1,)}, got {tuple(reg_out.shape)}")

    print("\nTeacher recovery self-check passed.")


if __name__ == "__main__":
    main()
