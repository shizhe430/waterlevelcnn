# -*- coding: utf-8 -*-
"""Rebuild train/val datasets with a strict date-disjoint split.

This script merges the current dataset_train and dataset_val image pools,
re-splits them by capture date, and also generates preprocessed .npy files
that can be fed directly into the current training scripts.

Why this exists
---------------
- The original train/val split mixes frames from the same day and even the same
  short capture burst across both sets.
- The current model looks good on that validation set, but this is not a
  trustworthy generalization signal.
- We keep the current deployable model as a git-tagged baseline and rebuild the
  data split without changing the inference graph.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from preprocess_v3 import preprocess_image

CLASS_IDS = [0, 1, 2, 3, 4]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_SOURCE_ROOTS = ["dataset_train", "dataset_val"]
DEFAULT_VAL_DATES = ["20260510", "20260520", "20260525"]
DEFAULT_RAW_TRAIN_DIR = "dataset_by_date_train"
DEFAULT_RAW_VAL_DIR = "dataset_by_date_val"
DEFAULT_PROCESSED_TRAIN_DIR = "processed_dataset_by_date_train"
DEFAULT_PROCESSED_VAL_DIR = "processed_dataset_by_date_val"
DEFAULT_PREVIEW_TRAIN_DIR = "processed_preview_by_date_train"
DEFAULT_PREVIEW_VAL_DIR = "processed_preview_by_date_val"
DEFAULT_MANIFEST = "workspace/date_split_manifest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild a date-disjoint train/val split.")
    parser.add_argument(
        "--source-roots",
        nargs="+",
        default=DEFAULT_SOURCE_ROOTS,
        help="Existing raw image roots to merge before re-splitting.",
    )
    parser.add_argument(
        "--extra-train-roots",
        nargs="*",
        default=[],
        help="Additional roots merged into train only. Supports label_0_xxx style folders.",
    )
    parser.add_argument(
        "--val-dates",
        default=",".join(DEFAULT_VAL_DATES),
        help="Comma-separated capture dates kept only in validation.",
    )
    parser.add_argument("--raw-train-dir", default=DEFAULT_RAW_TRAIN_DIR)
    parser.add_argument("--raw-val-dir", default=DEFAULT_RAW_VAL_DIR)
    parser.add_argument("--processed-train-dir", default=DEFAULT_PROCESSED_TRAIN_DIR)
    parser.add_argument("--processed-val-dir", default=DEFAULT_PROCESSED_VAL_DIR)
    parser.add_argument("--preview-train-dir", default=DEFAULT_PREVIEW_TRAIN_DIR)
    parser.add_argument("--preview-val-dir", default=DEFAULT_PREVIEW_VAL_DIR)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--normalize-target",
        type=float,
        default=0.0,
        help="Optional brightness normalization target passed into preprocess_image.",
    )
    return parser.parse_args()


def ensure_clean_class_dirs(root: Path) -> None:
    if root.exists():
        shutil.rmtree(root)
    for cls in CLASS_IDS:
        (root / str(cls)).mkdir(parents=True, exist_ok=True)


def extract_date_from_stem(stem: str) -> str | None:
    if len(stem) >= 8 and stem[:8].isdigit():
        return stem[:8]
    return None


def iter_class_dirs(root: Path, cls: int) -> list[Path]:
    candidates: list[Path] = []
    numeric_dir = root / str(cls)
    if numeric_dir.exists() and numeric_dir.is_dir():
        candidates.append(numeric_dir)
    pattern_dirs = sorted([p for p in root.glob(f"label_{cls}*") if p.is_dir()])
    for p in pattern_dirs:
        if p not in candidates:
            candidates.append(p)
    return candidates


def collect_samples(source_roots: list[Path], forced_split: str | None = None) -> list[dict]:
    samples: list[dict] = []
    seen = set()
    for src_root in source_roots:
        for cls in CLASS_IDS:
            for cls_dir in iter_class_dirs(src_root, cls):
                for file in sorted(cls_dir.iterdir()):
                    if not file.is_file() or file.suffix.lower() not in IMAGE_EXTS:
                        continue
                    date = extract_date_from_stem(file.stem)
                    if date is None:
                        continue
                    key = (cls, file.name)
                    if key in seen:
                        continue
                    seen.add(key)
                    samples.append(
                        {
                            "class_id": cls,
                            "date": date,
                            "name": file.name,
                            "src": file,
                            "forced_split": forced_split,
                        }
                    )
    return samples


def copy_raw_split(samples: list[dict], raw_train_dir: Path, raw_val_dir: Path, val_dates: set[str]) -> dict:
    split_counts = {
        "train": Counter(),
        "val": Counter(),
        "train_by_date": defaultdict(lambda: [0, 0, 0, 0, 0]),
        "val_by_date": defaultdict(lambda: [0, 0, 0, 0, 0]),
    }

    for sample in samples:
        split_name = sample.get("forced_split") or ("val" if sample["date"] in val_dates else "train")
        dst_root = raw_val_dir if split_name == "val" else raw_train_dir
        dst = dst_root / str(sample["class_id"]) / sample["name"]
        shutil.copy2(sample["src"], dst)
        split_counts[split_name][sample["class_id"]] += 1
        split_counts[f"{split_name}_by_date"][sample["date"]][sample["class_id"]] += 1

    return split_counts


def stem_to_npy(name: str) -> str:
    lower = name.lower()
    if lower.endswith(".jpeg"):
        return name[:-5] + ".npy"
    if lower.endswith(".jpg"):
        return name[:-4] + ".npy"
    return Path(name).stem + ".npy"


def npy_to_png(name: str) -> str:
    return Path(name).stem + ".png"


def preprocess_split(raw_dir: Path, processed_dir: Path, preview_dir: Path, normalize_target: float | None) -> Counter:
    ensure_clean_class_dirs(processed_dir)
    ensure_clean_class_dirs(preview_dir)

    counts = Counter()
    for cls in CLASS_IDS:
        src_dir = raw_dir / str(cls)
        if not src_dir.exists():
            continue
        for file in sorted(src_dir.iterdir()):
            if not file.is_file() or file.suffix.lower() not in IMAGE_EXTS:
                continue
            arr = preprocess_image(file, augment=False, normalize_brightness=normalize_target)
            if arr is None:
                continue
            npy_name = stem_to_npy(file.name)
            np.save(processed_dir / str(cls) / npy_name, arr.astype(np.float32))
            preview = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(str(preview_dir / str(cls) / npy_to_png(npy_name)), preview)
            counts[cls] += 1
    return counts


def counter_to_class_list(counter: Counter) -> list[int]:
    return [int(counter.get(cls, 0)) for cls in CLASS_IDS]


def main() -> None:
    args = parse_args()

    source_roots = [Path(p) for p in args.source_roots]
    extra_train_roots = [Path(p) for p in args.extra_train_roots]
    raw_train_dir = Path(args.raw_train_dir)
    raw_val_dir = Path(args.raw_val_dir)
    processed_train_dir = Path(args.processed_train_dir)
    processed_val_dir = Path(args.processed_val_dir)
    preview_train_dir = Path(args.preview_train_dir)
    preview_val_dir = Path(args.preview_val_dir)
    manifest_path = Path(args.manifest)
    val_dates = {d.strip() for d in args.val_dates.split(",") if d.strip()}
    normalize_target = args.normalize_target if args.normalize_target > 0 else None

    ensure_clean_class_dirs(raw_train_dir)
    ensure_clean_class_dirs(raw_val_dir)

    samples = collect_samples(source_roots)
    if extra_train_roots:
        samples.extend(collect_samples(extra_train_roots, forced_split="train"))
    split_counts = copy_raw_split(samples, raw_train_dir, raw_val_dir, val_dates)

    processed_train_counts = preprocess_split(raw_train_dir, processed_train_dir, preview_train_dir, normalize_target)
    processed_val_counts = preprocess_split(raw_val_dir, processed_val_dir, preview_val_dir, normalize_target)

    manifest = {
        "source_roots": [str(p) for p in source_roots],
        "extra_train_roots": [str(p) for p in extra_train_roots],
        "val_dates": sorted(val_dates),
        "normalize_target": normalize_target,
        "raw_train_dir": str(raw_train_dir),
        "raw_val_dir": str(raw_val_dir),
        "processed_train_dir": str(processed_train_dir),
        "processed_val_dir": str(processed_val_dir),
        "preview_train_dir": str(preview_train_dir),
        "preview_val_dir": str(preview_val_dir),
        "raw_counts": {
            "train": counter_to_class_list(split_counts["train"]),
            "val": counter_to_class_list(split_counts["val"]),
        },
        "processed_counts": {
            "train": counter_to_class_list(processed_train_counts),
            "val": counter_to_class_list(processed_val_counts),
        },
        "train_by_date": {date: vals for date, vals in sorted(split_counts["train_by_date"].items())},
        "val_by_date": {date: vals for date, vals in sorted(split_counts["val_by_date"].items())},
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Date-disjoint split rebuilt.")
    print(f"Validation-only dates: {sorted(val_dates)}")
    print(f"Raw train counts: {manifest['raw_counts']['train']}")
    print(f"Raw val counts:   {manifest['raw_counts']['val']}")
    print(f"Processed train counts: {manifest['processed_counts']['train']}")
    print(f"Processed val counts:   {manifest['processed_counts']['val']}")
    print(f"Manifest: {manifest_path.resolve()}")


if __name__ == "__main__":
    main()
