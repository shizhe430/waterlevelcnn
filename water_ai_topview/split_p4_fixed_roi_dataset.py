import argparse
import csv
import re
import shutil
from datetime import datetime
from pathlib import Path


CLASSES = [
    "label_0_no_cup",
    "label_1_low",
    "label_2_half",
    "label_3_full",
    "label_4_abnormal",
]
SPLITS = ["train", "val", "external_test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TS_RE = re.compile(r"^(\d{8})_(\d{6})_(\d{3})_")


def parse_time(path: Path) -> datetime:
    match = TS_RE.match(path.name)
    if match:
        return datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S%f")
    return datetime.fromtimestamp(path.stat().st_mtime)


def list_images(path: Path) -> list[Path]:
    return sorted(
        [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: p.name,
    )


def make_segments(files: list[Path], gap_seconds: float) -> list[list[Path]]:
    segments: list[list[Path]] = []
    current: list[Path] = []
    prev_time: datetime | None = None
    for file in files:
        current_time = parse_time(file)
        if prev_time is not None and (current_time - prev_time).total_seconds() > gap_seconds:
            segments.append(current)
            current = []
        current.append(file)
        prev_time = current_time
    if current:
        segments.append(current)
    return segments


def assign_segments(segments: list[list[Path]], total: int) -> dict[str, list[tuple[int, list[Path]]]]:
    targets = {
        "train": round(total * 0.70),
        "val": round(total * 0.15),
    }
    targets["external_test"] = total - targets["train"] - targets["val"]
    counts = {split: 0 for split in SPLITS}
    assigned: dict[str, list[tuple[int, list[Path]]]] = {split: [] for split in SPLITS}

    indexed_segments = list(enumerate(segments))
    for seg_id, segment in sorted(indexed_segments, key=lambda item: len(item[1]), reverse=True):
        best_split = min(
            SPLITS,
            key=lambda split: abs(targets[split] - (counts[split] + len(segment)))
            - abs(targets[split] - counts[split]),
        )
        assigned[best_split].append((seg_id, segment))
        counts[best_split] += len(segment)
    return assigned


def clear_split_images(root: Path) -> None:
    resolved_root = root.resolve()
    for split in SPLITS:
        split_dir = (root / split).resolve()
        if not str(split_dir).lower().startswith(str(resolved_root).lower()):
            raise RuntimeError(f"refusing to clear outside split root: {split_dir}")
        for class_name in CLASSES:
            class_dir = split_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for file in class_dir.iterdir():
                if file.is_file() and file.suffix.lower() in IMAGE_EXTS:
                    file.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Split P4 fixed-ROI captures by capture segment.")
    parser.add_argument(
        "--root",
        default="dataset_sources/p4_fixed_roi_28_22",
        help="P4 fixed-ROI dataset root containing raw_all/train/val/external_test.",
    )
    parser.add_argument("--gap-seconds", type=float, default=2.0, help="Gap used to separate capture segments.")
    parser.add_argument(
        "--report-dir",
        default="eval_reports/p4_external",
        help="Directory for split manifest and summary CSV files.",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    raw_root = root / "raw_all"
    report_dir = Path(args.report_dir).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    clear_split_images(root)

    manifest_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for class_name in CLASSES:
        files = list_images(raw_root / class_name)
        segments = make_segments(files, args.gap_seconds)
        assigned = assign_segments(segments, len(files))

        row = {"class": class_name, "raw": len(files), "segments": len(segments)}
        for split in SPLITS:
            split_count = sum(len(segment) for _, segment in assigned[split])
            row[split] = split_count
            row[f"{split}_segments"] = len(assigned[split])
            dst_dir = root / split / class_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            for seg_id, segment in assigned[split]:
                for file in segment:
                    shutil.copy2(file, dst_dir / file.name)
                    manifest_rows.append(
                        {
                            "class": class_name,
                            "split": split,
                            "segment_id": seg_id,
                            "filename": file.name,
                            "source": str(file),
                        }
                    )
        summary_rows.append(row)

    manifest_path = report_dir / "p4_fixed_roi_28_22_split_manifest.csv"
    summary_path = report_dir / "p4_fixed_roi_28_22_split_summary.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "split", "segment_id", "filename", "source"])
        writer.writeheader()
        writer.writerows(manifest_rows)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "class",
            "raw",
            "segments",
            "train",
            "val",
            "external_test",
            "train_segments",
            "val_segments",
            "external_test_segments",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    for row in summary_rows:
        print(
            f"{row['class']}: raw={row['raw']} train={row['train']} "
            f"val={row['val']} external_test={row['external_test']} segments={row['segments']}"
        )
    print(f"manifest={manifest_path}")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
