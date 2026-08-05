from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from preprocess_p4like import preprocess_image_p4like


ROOT = Path(__file__).resolve().parent
CLASS_IDS = range(5)
SPLITS = ("train", "val", "external_test")
DEFAULT_SOURCE = ROOT / "dataset_sources" / "p4_fixed_roi_28_22"
DEFAULT_LEGACY_TRAIN = ROOT / "processed_dataset_v3_selected_train_plus_newdata"
DEFAULT_OUTPUT = ROOT / "processed" / "p4_fixed_roi_28_18"
DEFAULT_COMBINED_TRAIN = ROOT / "processed" / "p4_combined_train_28_18"
DEFAULT_REPORT = ROOT / "eval_reports" / "p4_external" / "p4_preprocess_28_18_manifest.json"


def parse_class_id(name: str) -> int:
    if name.isdigit() and int(name) in CLASS_IDS:
        return int(name)
    parts = name.lower().split("_")
    if len(parts) >= 2 and parts[0] == "label" and parts[1].isdigit():
        value = int(parts[1])
        if value in CLASS_IDS:
            return value
    raise ValueError(f"Cannot infer class id from directory: {name}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_split(root: Path, split: str) -> list[tuple[Path, int]]:
    split_root = root / split
    samples: list[tuple[Path, int]] = []
    for class_dir in sorted(path for path in split_root.iterdir() if path.is_dir()):
        class_id = parse_class_id(class_dir.name)
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}:
                samples.append((path, class_id))
    if not samples:
        raise RuntimeError(f"No JPEG files found in {split_root}")
    return samples


def process_one(task: tuple[str, int, str, int, int]) -> tuple[str, int, float, float]:
    source_text, class_id, destination_text, roi_x, roi_y = task
    source = Path(source_text)
    destination = Path(destination_text)
    arr = preprocess_image_p4like(
        source,
        fixed_roi_offset_x=roi_x,
        fixed_roi_offset_y=roi_y,
    )
    if arr is None:
        raise RuntimeError(f"Failed to decode {source}")
    if arr.shape != (224, 224) or not np.isfinite(arr).all():
        raise RuntimeError(f"Invalid processed tensor {source}: shape={arr.shape}")
    np.save(destination, arr.astype(np.float32))
    return source.name, class_id, float(arr.min()), float(arr.max())


def safe_recreate(path: Path, allowed_parent: Path) -> None:
    resolved = path.resolve()
    if resolved.parent != allowed_parent.resolve():
        raise RuntimeError(f"Refusing to recreate unexpected path: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True)


def link_or_copy(source: Path, destination: Path) -> str:
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def audit_no_cross_split_duplicates(samples: dict[str, list[tuple[Path, int]]]) -> None:
    owners: dict[str, tuple[str, Path]] = {}
    for split, entries in samples.items():
        for path, _ in entries:
            digest = sha256_file(path)
            previous = owners.get(digest)
            if previous is not None and previous[0] != split:
                raise RuntimeError(
                    f"Content leakage across splits: {previous[1]} ({previous[0]}) and {path} ({split})"
                )
            owners[digest] = (split, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build board-aligned P4 train/val/external NPY datasets.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--legacy-train", type=Path, default=DEFAULT_LEGACY_TRAIN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--combined-train", type=Path, default=DEFAULT_COMBINED_TRAIN)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--roi-x", type=int, default=28)
    parser.add_argument("--roi-y", type=int, default=18)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    samples = {split: collect_split(args.source, split) for split in SPLITS}
    audit_no_cross_split_duplicates(samples)

    output_parent = args.output.resolve().parent
    combined_parent = args.combined_train.resolve().parent
    output_parent.mkdir(parents=True, exist_ok=True)
    combined_parent.mkdir(parents=True, exist_ok=True)
    safe_recreate(args.output, output_parent)
    safe_recreate(args.combined_train, combined_parent)

    tasks: list[tuple[str, int, str, int, int]] = []
    for split, entries in samples.items():
        for class_id in CLASS_IDS:
            (args.output / split / str(class_id)).mkdir(parents=True, exist_ok=True)
        for source, class_id in entries:
            destination = args.output / split / str(class_id) / f"p4__{source.stem}.npy"
            tasks.append((str(source), class_id, str(destination), args.roi_x, args.roi_y))

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        processed = list(executor.map(process_one, tasks, chunksize=8))

    link_modes: dict[str, int] = {"hardlink": 0, "copy": 0}
    combined_counts: list[int] = []
    for class_id in CLASS_IDS:
        destination_dir = args.combined_train / str(class_id)
        destination_dir.mkdir(parents=True, exist_ok=True)
        legacy_files = sorted((args.legacy_train / str(class_id)).glob("*.npy"))
        p4_files = sorted((args.output / "train" / str(class_id)).glob("*.npy"))
        for prefix, files in (("legacy", legacy_files), ("p4", p4_files)):
            for index, source in enumerate(files):
                destination = destination_dir / f"{prefix}__{index:05d}__{source.name}"
                mode = link_or_copy(source, destination)
                link_modes[mode] += 1
        combined_counts.append(len(legacy_files) + len(p4_files))

    split_counts = {
        split: [sum(1 for _, label in samples[split] if label == class_id) for class_id in CLASS_IDS]
        for split in SPLITS
    }
    report = {
        "source": str(args.source.resolve()),
        "legacy_train": str(args.legacy_train.resolve()),
        "output": str(args.output.resolve()),
        "combined_train": str(args.combined_train.resolve()),
        "roi": {"x": args.roi_x, "y": args.roi_y},
        "split_counts": split_counts,
        "combined_train_counts": combined_counts,
        "processed": len(processed),
        "tensor_min": min(item[2] for item in processed),
        "tensor_max": max(item[3] for item in processed),
        "link_modes": link_modes,
        "cross_split_content_duplicates": 0,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
