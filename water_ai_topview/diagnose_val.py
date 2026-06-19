# -*- coding: utf-8 -*-
"""Validation-set diagnostic helper for the water-level pipeline.

This script focuses on the validation side because the current suspicion is that
training is fine while validation is distorted by preprocessing / loading / split
issues.

What it checks
--------------
1) Per-class sample counts in the reviewed validation directory.
2) Basic pixel statistics for each class and overall.
3) Visual dump of a few samples per class for quick inspection.
4) A sanity run of the current student forward path on a few val batches.

Usage
-----
python diagnose_val.py

Optional arguments allow overriding the reviewed validation directory and the
output directory used for sample previews.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

from train import CLASS_NAMES, NUM_CLASSES, ReviewedNpyDataset, MobileNetV2Student, make_student_input

DEFAULT_VAL_DIR = Path("processed_dataset_v3_selected_test")
DEFAULT_PREVIEW_DIR = Path("workspace/val_diagnostics")
DEFAULT_SAMPLES_PER_CLASS = 4


def class_dir_candidates(root: Path, cls_id: int) -> List[Path]:
    cands = [root / str(cls_id), root / CLASS_NAMES[cls_id]]
    seen = []
    for p in cands:
        if p not in seen:
            seen.append(p)
    return seen


def count_and_collect(root: Path) -> Tuple[Dict[int, int], Dict[int, List[Path]]]:
    counts = {i: 0 for i in range(NUM_CLASSES)}
    files = {i: [] for i in range(NUM_CLASSES)}
    for cls_id in range(NUM_CLASSES):
        for class_dir in class_dir_candidates(root, cls_id):
            if not class_dir.exists():
                continue
            npy_files = sorted([p for p in class_dir.iterdir() if p.suffix.lower() == ".npy"])
            counts[cls_id] = len(npy_files)
            files[cls_id] = npy_files
            break
    return counts, files


def stats_for_arrays(paths: List[Path]) -> Dict[str, float]:
    if not paths:
        return {"min": float("nan"), "max": float("nan"), "mean": float("nan"), "std": float("nan")}
    mins, maxs, means, stds = [], [], [], []
    for p in paths:
        arr = np.load(p).astype(np.float32)
        mins.append(float(arr.min()))
        maxs.append(float(arr.max()))
        means.append(float(arr.mean()))
        stds.append(float(arr.std()))
    return {
        "min": float(np.min(mins)),
        "max": float(np.max(maxs)),
        "mean": float(np.mean(means)),
        "std": float(np.mean(stds)),
    }


def save_sample_previews(root: Path, files_by_class: Dict[int, List[Path]], out_dir: Path, n_per_class: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    for cls_id, files in files_by_class.items():
        cls_dir = out_dir / str(cls_id)
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(files[:n_per_class]):
            arr = np.load(p).astype(np.float32)
            img = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(str(cls_dir / f"{p.stem}.png"), img)


def summarize_dataset(root: Path, preview_dir: Path, n_per_class: int):
    print(f"=== Validation dataset summary: {root.resolve()} ===")
    counts, files = count_and_collect(root)
    total = sum(counts.values())
    print(f"total samples: {total}")
    for cls_id in range(NUM_CLASSES):
        s = stats_for_arrays(files[cls_id])
        print(
            f"class {cls_id} ({CLASS_NAMES[cls_id]}): count={counts[cls_id]} "
            f"min={s['min']:.4f} max={s['max']:.4f} mean={s['mean']:.4f} std={s['std']:.4f}"
        )
    save_sample_previews(root, files, preview_dir, n_per_class)
    print(f"sample previews saved to: {preview_dir.resolve()}")


def forward_sanity(root: Path, device: torch.device):
    ds = ReviewedNpyDataset(root)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
    student = MobileNetV2Student(num_classes=NUM_CLASSES).to(device)
    student.eval()

    print("=== Student forward sanity ===")
    with torch.no_grad():
        for step, (x, y) in enumerate(loader):
            x = x.to(device).float()
            logits = student(make_student_input(x))
            pred = logits.argmax(dim=1)
            print(f"batch {step}: x={tuple(x.shape)} logits={tuple(logits.shape)} pred={pred[:8].tolist()} label={y[:8].tolist()}")
            if step >= 1:
                break


def main():
    parser = argparse.ArgumentParser(description="Diagnose reviewed validation data and student forward pass.")
    parser.add_argument("--val-dir", default=str(DEFAULT_VAL_DIR), help="Reviewed validation directory")
    parser.add_argument("--preview-dir", default=str(DEFAULT_PREVIEW_DIR), help="Where to save preview PNGs")
    parser.add_argument("--samples-per-class", type=int, default=DEFAULT_SAMPLES_PER_CLASS, help="Preview images per class")
    args = parser.parse_args()

    val_dir = Path(args.val_dir)
    preview_dir = Path(args.preview_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not val_dir.exists():
        raise FileNotFoundError(f"Validation directory not found: {val_dir}")

    summarize_dataset(val_dir, preview_dir, args.samples_per_class)
    forward_sanity(val_dir, device)


if __name__ == "__main__":
    main()
