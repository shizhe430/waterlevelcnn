from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from prepare_st_new_multidomain import (
    CLASS_IDS,
    CLASS_NAMES,
    NEW_ST_CONTRACT,
    assign_group_splits,
    build_segments,
    collect_new_captures,
    link_or_copy,
    make_final_contact_sheet,
    materialize_new_domain,
    recreate,
)


ROOT = Path(__file__).resolve().parent


def iter_npy(root: Path):
    for class_id in CLASS_IDS:
        for path in sorted((root / str(class_id)).glob("*.npy")):
            yield path, class_id


def add_tree(source_root: Path, destination_root: Path, prefix: str) -> int:
    count = 0
    for source, class_id in iter_npy(source_root):
        destination = destination_root / str(class_id) / f"{prefix}__{source.name}"
        link_or_copy(source, destination)
        count += 1
    if count == 0:
        raise RuntimeError(f"No NPY samples found under {source_root}")
    return count


def add_weighted_field(
    field_root: Path,
    destination_root: Path,
    baseline_count: int,
    target_weight: float,
) -> tuple[int, int]:
    samples = list(iter_npy(field_root))
    if not samples:
        raise RuntimeError(f"No field training samples found under {field_root}")
    desired = max(len(samples), math.ceil(baseline_count * target_weight / (1.0 - target_weight)))
    for index in range(desired):
        source, class_id = samples[index % len(samples)]
        repeat = index // len(samples)
        destination = destination_root / str(class_id) / f"field_r{repeat:02d}_{index:05d}__{source.name}"
        link_or_copy(source, destination)
    return len(samples), desired


def count_classes(root: Path) -> dict[str, int]:
    return {
        str(class_id): len(list((root / str(class_id)).glob("*.npy")))
        for class_id in CLASS_IDS
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a segment-safe ST field adaptation dataset.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--baseline-train",
        type=Path,
        default=ROOT / "processed" / "st_multidomain_roi_x50_y-1_qat_train_live",
    )
    parser.add_argument(
        "--baseline-val",
        type=Path,
        default=ROOT / "processed" / "st_multidomain_roi_x50_y-1_qat_val_live",
    )
    parser.add_argument("--field-train-weight", type=float, default=0.15)
    parser.add_argument("--gap-seconds", type=float, default=2.0)
    parser.add_argument("--minimum-interval", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=20260810)
    args = parser.parse_args()

    if not 0.05 <= args.field_train_weight <= 0.30:
        raise ValueError("--field-train-weight must be between 0.05 and 0.30")
    if not args.source.exists():
        raise FileNotFoundError(args.source)

    domain_root = ROOT / "dataset_sources" / f"st_field_{args.tag}"
    processed_root = ROOT / "processed" / f"st_field_{args.tag}"
    output_root = ROOT / "processed" / f"field_adapt_{args.tag}"
    report_root = ROOT / "eval_reports" / f"field_adapt_{args.tag}"

    retained, rejected = collect_new_captures(args.source, f"field_{args.tag}")
    selected = assign_group_splits(
        build_segments(retained, args.gap_seconds),
        seed=args.seed,
        ratios={"train": 0.65, "val": 0.15, "external_test": 0.20},
        minimum_interval=args.minimum_interval,
    )
    rows = materialize_new_domain(selected, rejected, domain_root, processed_root)

    recreate(output_root, output_root.parent)
    qat_train = output_root / "qat_train"
    qat_val = output_root / "qat_val"
    baseline_train_count = add_tree(args.baseline_train, qat_train, "baseline")
    field_unique, field_weighted = add_weighted_field(
        processed_root / "train",
        qat_train,
        baseline_train_count,
        args.field_train_weight,
    )
    baseline_val_count = add_tree(args.baseline_val, qat_val, "baseline")
    field_val_count = add_tree(processed_root / "val", qat_val, "field")

    report_root.mkdir(parents=True, exist_ok=True)
    contact_sheet = report_root / "field_preprocess_contact_sheet.png"
    make_final_contact_sheet({f"field {args.tag}": processed_root / "train"}, contact_sheet)

    split_counts = {
        split: dict(Counter(str(row["class_id"]) for row in rows if row["split"] == split))
        for split in ("train", "val", "external_test")
    }
    report = {
        "tag": args.tag,
        "source": str(args.source.resolve()),
        "contract": NEW_ST_CONTRACT.__dict__,
        "split_counts": split_counts,
        "rejected_light500": len(rejected),
        "field_train_weight_target": args.field_train_weight,
        "baseline_train_count": baseline_train_count,
        "field_train_unique": field_unique,
        "field_train_weighted": field_weighted,
        "baseline_val_count": baseline_val_count,
        "field_val_count": field_val_count,
        "qat_train_counts": count_classes(qat_train),
        "qat_val_counts": count_classes(qat_val),
        "field_external_root": str((processed_root / "external_test").resolve()),
        "contact_sheet": str(contact_sheet.resolve()),
        "visual_gate": "pending_manual_inspection",
    }
    report_path = report_root / "field_adaptation_manifest.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"QAT train: {qat_train.resolve()}")
    print(f"QAT val: {qat_val.resolve()}")
    print(f"Field external: {(processed_root / 'external_test').resolve()}")
    print(f"Inspect before training: {contact_sheet.resolve()}")


if __name__ == "__main__":
    main()
