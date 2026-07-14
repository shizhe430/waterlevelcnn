# -*- coding: utf-8 -*-
"""Build the original training line plus the newly added dataset.

This keeps the original reviewed validation set untouched:
- train base: processed_dataset_v3_selected_train
- val base:   processed_dataset_v3_selected_test

Only the extra dataset is appended into a new train directory after running the
same preprocess_v3 pipeline used by the current MCU deployment line.
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from preprocess_v3 import preprocess_image

CLASS_IDS = [0, 1, 2, 3, 4]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_BASE_TRAIN = "processed_dataset_v3_selected_train"
DEFAULT_BASE_VAL = "processed_dataset_v3_selected_test"
DEFAULT_EXTRA_ROOTS = ["C:\\Users\\heshizhe\\Desktop\\" + "\u65b0\u52a0\u6570\u636e\u96c6"]
DEFAULT_OUT_TRAIN = "processed_dataset_v3_selected_train_plus_newdata"
DEFAULT_OUT_VAL = "processed_dataset_v3_selected_test_keep"
DEFAULT_OUT_PREVIEW = "processed_preview_plus_newdata"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build original line train set plus new added data.")
    parser.add_argument("--base-train", default=DEFAULT_BASE_TRAIN)
    parser.add_argument("--base-val", default=DEFAULT_BASE_VAL)
    parser.add_argument("--extra-roots", nargs="*", default=DEFAULT_EXTRA_ROOTS)
    parser.add_argument("--out-train", default=DEFAULT_OUT_TRAIN)
    parser.add_argument("--out-val", default=DEFAULT_OUT_VAL)
    parser.add_argument("--out-preview", default=DEFAULT_OUT_PREVIEW)
    parser.add_argument("--normalize-target", type=float, default=0.0)
    return parser.parse_args()


def ensure_clean_class_dirs(root: Path) -> None:
    if root.exists():
        shutil.rmtree(root)
    for cls in CLASS_IDS:
        (root / str(cls)).mkdir(parents=True, exist_ok=True)


def copy_existing_split(src_root: Path, dst_root: Path) -> Counter:
    counts: Counter = Counter()
    ensure_clean_class_dirs(dst_root)
    for cls in CLASS_IDS:
        src_dir = src_root / str(cls)
        if not src_dir.exists():
            continue
        for file in sorted(src_dir.iterdir()):
            if not file.is_file() or file.suffix.lower() != ".npy":
                continue
            shutil.copy2(file, dst_root / str(cls) / file.name)
            counts[cls] += 1
    return counts


def iter_label_dirs(root: Path, cls: int) -> list[Path]:
    dirs = sorted([p for p in root.glob(f"label_{cls}*") if p.is_dir()])
    numeric = root / str(cls)
    if numeric.exists() and numeric.is_dir() and numeric not in dirs:
        dirs.insert(0, numeric)
    return dirs


def preprocess_extra_into_train(extra_roots: list[Path], out_train: Path, out_preview: Path, normalize_target: float | None) -> Counter:
    ensure_clean_class_dirs(out_preview)
    counts: Counter = Counter()

    for extra_root in extra_roots:
        for cls in CLASS_IDS:
            for src_dir in iter_label_dirs(extra_root, cls):
                for file in sorted(src_dir.iterdir()):
                    if not file.is_file() or file.suffix.lower() not in IMAGE_EXTS:
                        continue
                    arr = preprocess_image(file, augment=False, normalize_brightness=normalize_target)
                    if arr is None:
                        continue
                    out_name = file.stem + ".npy"
                    preview_name = file.stem + ".png"
                    np.save(out_train / str(cls) / out_name, arr.astype(np.float32))
                    preview = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                    cv2.imwrite(str(out_preview / str(cls) / preview_name), preview)
                    counts[cls] += 1
    return counts


def main() -> None:
    args = parse_args()
    base_train = Path(args.base_train)
    base_val = Path(args.base_val)
    extra_roots = [Path(p) for p in args.extra_roots]
    out_train = Path(args.out_train)
    out_val = Path(args.out_val)
    out_preview = Path(args.out_preview)
    normalize_target = args.normalize_target if args.normalize_target > 0 else None

    base_train_counts = copy_existing_split(base_train, out_train)
    base_val_counts = copy_existing_split(base_val, out_val)
    extra_counts = preprocess_extra_into_train(extra_roots, out_train, out_preview, normalize_target)

    final_train_counts = Counter(base_train_counts)
    final_train_counts.update(extra_counts)

    print("Original-line train+newdata set built.")
    print(f"Base train counts: {[int(base_train_counts.get(i, 0)) for i in CLASS_IDS]}")
    print(f"Extra train counts: {[int(extra_counts.get(i, 0)) for i in CLASS_IDS]}")
    print(f"Final train counts: {[int(final_train_counts.get(i, 0)) for i in CLASS_IDS]}")
    print(f"Kept val counts:   {[int(base_val_counts.get(i, 0)) for i in CLASS_IDS]}")
    print(f"Out train: {out_train.resolve()}")
    print(f"Out val:   {out_val.resolve()}")
    print(f"Preview:   {out_preview.resolve()}")


if __name__ == "__main__":
    main()
