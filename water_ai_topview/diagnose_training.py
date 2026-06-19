# -*- coding: utf-8 -*-
"""Training result diagnostic helper for the V2-teacher / V3-student pipeline.

What it checks
--------------
1) reviewed dataset class counts for train/val
2) train_log.txt best-epoch summary (if available)
3) checkpoint / ONNX file existence

This script is read-only and does not modify any training artifact.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Optional

CLASS_NAMES = ["no_cup", "low_water", "half", "full", "abnormal"]
DEFAULT_TRAIN_DIR = Path("processed_dataset_v3_selected_train")
DEFAULT_VAL_DIR = Path("processed_dataset_v3_selected_test")
DEFAULT_LOG = Path("workspace/train_log.txt")
DEFAULT_CKPT = Path("workspace/best_student_v3.pth")
DEFAULT_ONNX = Path("workspace/mobilenetv3_student_float32.onnx")


def count_class_samples(root: Path):
    counts = {i: 0 for i in range(len(CLASS_NAMES))}
    for cls_id in range(len(CLASS_NAMES)):
        class_dir = root / str(cls_id)
        if not class_dir.exists():
            class_dir = root / CLASS_NAMES[cls_id]
        if not class_dir.exists():
            continue
        counts[cls_id] = sum(1 for p in class_dir.iterdir() if p.suffix.lower() == ".npy")
    return counts


def parse_best_summary(log_path: Path) -> Optional[str]:
    if not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8", errors="ignore")

    best_epoch = None
    best_val_acc = None
    best_per_cls = None
    conf_mat = []

    m = re.search(r"Best epoch:\s*(\d+)", text)
    if m:
        best_epoch = int(m.group(1))
    m = re.search(r"Best val acc:\s*([0-9.]+)", text)
    if m:
        best_val_acc = float(m.group(1))
    m = re.search(r"Best per-class acc:\s*\[(.*?)\]", text)
    if m:
        best_per_cls = m.group(1)

    for line in text.splitlines():
        if line.startswith("  ") and ":" in line and ".tolist" not in line:
            # Matches confusion matrix lines in the form: "  0: [..]"
            lhs, rhs = line.split(":", 1)
            lhs = lhs.strip()
            rhs = rhs.strip()
            if lhs.isdigit() and rhs.startswith("[") and rhs.endswith("]"):
                conf_mat.append((int(lhs), rhs))

    summary_lines = []
    if best_epoch is not None:
        summary_lines.append(f"Best epoch: {best_epoch}")
    if best_val_acc is not None:
        summary_lines.append(f"Best val acc: {best_val_acc:.4f}")
    if best_per_cls is not None:
        summary_lines.append(f"Best per-class acc: [{best_per_cls}]")
    if conf_mat:
        summary_lines.append("Best confusion matrix:")
        for idx, mat in conf_mat[:5]:
            summary_lines.append(f"  {idx}: {mat}")

    return "\n".join(summary_lines) if summary_lines else None


def file_status(path: Path) -> str:
    return "exists" if path.exists() else "missing"


def main():
    parser = argparse.ArgumentParser(description="Diagnose reviewed dataset and training outputs.")
    parser.add_argument("--train-dir", default=str(DEFAULT_TRAIN_DIR), help="Reviewed train directory")
    parser.add_argument("--val-dir", default=str(DEFAULT_VAL_DIR), help="Reviewed val directory")
    parser.add_argument("--log", default=str(DEFAULT_LOG), help="Training log txt")
    parser.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="Best student checkpoint")
    parser.add_argument("--onnx", default=str(DEFAULT_ONNX), help="Exported student ONNX")
    args = parser.parse_args()

    train_dir = Path(args.train_dir)
    val_dir = Path(args.val_dir)
    log_path = Path(args.log)
    ckpt = Path(args.ckpt)
    onnx = Path(args.onnx)

    print("=== Dataset counts ===")
    for name, root in [("train", train_dir), ("val", val_dir)]:
        print(f"[{name}] {root.resolve()} ({file_status(root)})")
        if root.exists():
            counts = count_class_samples(root)
            total = sum(counts.values())
            print(f"  total: {total}")
            for cls_id, n in counts.items():
                print(f"  {cls_id}:{CLASS_NAMES[cls_id]} -> {n}")
        else:
            print("  directory missing")

    print("\n=== Artifact status ===")
    print(f"log : {log_path.resolve()} ({file_status(log_path)})")
    print(f"ckpt: {ckpt.resolve()} ({file_status(ckpt)})")
    print(f"onnx: {onnx.resolve()} ({file_status(onnx)})")

    print("\n=== Best summary from log ===")
    summary = parse_best_summary(log_path)
    if summary:
        print(summary)
    else:
        print("No best summary found in log.")

    print("\n=== Quick diagnosis ===")
    if train_dir.exists() and val_dir.exists():
        train_counts = count_class_samples(train_dir)
        val_counts = count_class_samples(val_dir)
        train_total = sum(train_counts.values())
        val_total = sum(val_counts.values())
        if train_total == 0 or val_total == 0:
            print("- One of the reviewed datasets is empty.")
        else:
            ratios = []
            for i in range(len(CLASS_NAMES)):
                tr = train_counts[i] / train_total
                vr = val_counts[i] / val_total
                ratios.append(abs(tr - vr))
            imbalance = max(ratios)
            if imbalance > 0.15:
                print("- Train/val class distributions differ noticeably; this can hurt validation accuracy.")
            else:
                print("- Train/val class distributions look reasonably aligned.")
    else:
        print("- Reviewed dataset paths are missing; generate them before training.")

    if not ckpt.exists():
        print("- Best checkpoint missing; training may not have saved a valid student.")
    if not onnx.exists():
        print("- Exported ONNX missing; student export may have failed.")


if __name__ == "__main__":
    main()
