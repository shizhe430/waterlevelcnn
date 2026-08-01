# -*- coding: utf-8 -*-
"""Evaluate an ONNX model on the date-split validation set and external test set.

The external test set is expected to be a flat folder where the first character
of each filename is the class id, matching the current workflow used by the user.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort

from preprocess_v3 import preprocess_image
from preprocess_p4like import preprocess_image_p4like

CLASS_IDS = [0, 1, 2, 3, 4]
NUM_CLASSES = 5
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_ONNX = "workspace/v3_w05_origline_plus_newdata_qat_st_pure_int8.onnx"
DEFAULT_VAL_ROOT = "processed_dataset_v3_selected_test_keep"
DEFAULT_EXTERNAL_ROOT = r"C:\Users\heshizhe\Desktop\teste"

LOW_HALF_SPLIT = 0.395
HALF_FULL_SPLIT = 0.665
RAW_HALF_KEEP_REG = 0.395
RAW_FULL_KEEP_REG = 0.665
FULL_LOGIT_BIAS = 0.000


def format_reg(reg: float | None) -> str:
    return "n/a" if reg is None else f"{reg:.3f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ONNX model on validation and external test sets.")
    parser.add_argument("--onnx", default=DEFAULT_ONNX)
    parser.add_argument("--val-root", default=DEFAULT_VAL_ROOT)
    parser.add_argument("--external-root", default=DEFAULT_EXTERNAL_ROOT)
    parser.add_argument("--normalize-target", type=float, default=0.0)
    parser.add_argument(
        "--preprocess-mode",
        choices=("opencv", "p4like"),
        default="opencv",
        help="Use p4like for PC checks that must match the ESP32-P4/ST firmware preprocessing.",
    )
    parser.add_argument("--low-half-split", type=float, default=LOW_HALF_SPLIT)
    parser.add_argument("--half-full-split", type=float, default=HALF_FULL_SPLIT)
    parser.add_argument("--raw-half-keep-reg", type=float, default=RAW_HALF_KEEP_REG)
    parser.add_argument("--raw-full-keep-reg", type=float, default=RAW_FULL_KEEP_REG)
    parser.add_argument("--full-logit-bias", type=float, default=FULL_LOGIT_BIAS)
    parser.add_argument(
        "--errors-csv",
        default="",
        help="If set, write only external-test misclassifications to this CSV file.",
    )
    parser.add_argument(
        "--raw-argmax-only",
        action="store_true",
        help="Skip the board-style 1/2/3 postprocess and only use raw argmax.",
    )
    return parser.parse_args()


def preprocess_external_image(
    file: Path,
    preprocess_mode: str,
    normalize_target: float | None,
) -> np.ndarray | None:
    if preprocess_mode == "p4like":
        return preprocess_image_p4like(file)
    return preprocess_image(file, normalize_brightness=normalize_target)


def board_style_class(
    logits: np.ndarray,
    reg: float | None,
    raw_argmax_only: bool,
    low_half_split: float = LOW_HALF_SPLIT,
    half_full_split: float = HALF_FULL_SPLIT,
    raw_half_keep_reg: float = RAW_HALF_KEEP_REG,
    raw_full_keep_reg: float = RAW_FULL_KEEP_REG,
    full_logit_bias: float = FULL_LOGIT_BIAS,
) -> tuple[int, int]:
    logits = logits.astype(np.float32).copy()
    logits[3] += full_logit_bias
    raw = int(np.argmax(logits))
    final = raw
    if (not raw_argmax_only) and reg is not None and raw in (1, 2, 3):
        if raw == 3 and reg >= raw_full_keep_reg:
            final = 3
        elif reg >= half_full_split:
            final = 3
        elif raw == 2 and reg >= raw_half_keep_reg:
            final = 2
        elif reg >= low_half_split:
            final = 2
        else:
            final = 1
    return raw, final


def run_onnx(sess: ort.InferenceSession, arr: np.ndarray) -> tuple[np.ndarray, float | None]:
    x = arr[np.newaxis, np.newaxis, :, :].astype(np.float32)
    outputs = sess.run(None, {"input": x})
    if not outputs:
        raise RuntimeError("ONNX model produced no outputs")
    logits = np.asarray(outputs[0]).reshape(-1).astype(np.float32)
    reg: float | None = None
    if len(outputs) >= 2:
        reg = float(np.asarray(outputs[1]).reshape(-1)[0])
        reg = max(0.0, min(1.0, reg))
    return logits, reg


def print_summary(name: str, total: int, correct: int, conf_mat: np.ndarray, pred_counts: Counter) -> None:
    print(f"\n{name}")
    print("-" * len(name))
    if total == 0:
        print("no samples")
        return
    print(f"accuracy: {correct}/{total} = {correct / total * 100:.2f}%")
    print(f"pred counts: {[int(pred_counts.get(i, 0)) for i in CLASS_IDS]}")
    print("conf_mat rows=true cols=pred")
    for row_idx in CLASS_IDS:
        print(f"  {row_idx}: {conf_mat[row_idx].tolist()}")


def write_error_csv(rows: list[dict[str, object]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["relpath", "gt", "raw_pred", "pred", "reg"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"External misclassifications saved to: {csv_path.resolve()}")


def eval_npy_root(
    sess: ort.InferenceSession,
    root: Path,
    raw_argmax_only: bool,
    low_half_split: float,
    half_full_split: float,
    raw_half_keep_reg: float,
    raw_full_keep_reg: float,
    full_logit_bias: float,
) -> None:
    conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    pred_counts: Counter = Counter()
    total = 0
    correct = 0

    for cls in CLASS_IDS:
        cls_dir = root / str(cls)
        if not cls_dir.exists():
            continue
        for file in sorted(cls_dir.iterdir()):
            if not file.is_file() or file.suffix.lower() != ".npy":
                continue
            arr = np.load(file).astype(np.float32)
            logits, reg = run_onnx(sess, arr)
            _, pred = board_style_class(
                logits, reg, raw_argmax_only,
                low_half_split, half_full_split,
                raw_half_keep_reg, raw_full_keep_reg,
                full_logit_bias,
            )
            conf_mat[cls, pred] += 1
            pred_counts[pred] += 1
            total += 1
            correct += int(pred == cls)

    print_summary(f"Internal val: {root}", total, correct, conf_mat, pred_counts)


def eval_external_flat(sess: ort.InferenceSession, root: Path, raw_argmax_only: bool,
                       normalize_target: float | None, errors_csv: Path | None,
                       low_half_split: float, half_full_split: float,
                       raw_half_keep_reg: float, raw_full_keep_reg: float,
                       full_logit_bias: float, preprocess_mode: str) -> None:
    conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    pred_counts: Counter = Counter()
    total = 0
    correct = 0
    error_rows: list[dict[str, object]] = []

    for file in sorted(root.iterdir()):
        if not file.is_file() or file.suffix.lower() not in IMAGE_EXTS:
            continue
        if not file.name[:1].isdigit():
            continue
        gt = int(file.name[0])
        if gt not in CLASS_IDS:
            continue

        arr = preprocess_external_image(file, preprocess_mode, normalize_target)
        if arr is None:
            continue
        logits, reg = run_onnx(sess, arr)
        raw_pred, pred = board_style_class(
            logits, reg, raw_argmax_only,
            low_half_split, half_full_split,
            raw_half_keep_reg, raw_full_keep_reg,
            full_logit_bias,
        )
        conf_mat[gt, pred] += 1
        pred_counts[pred] += 1
        total += 1
        correct += int(pred == gt)
        print(f"{file.name}: gt={gt} raw={raw_pred} pred={pred} reg={format_reg(reg)}")
        if pred != gt:
            error_rows.append({
                "relpath": file.name,
                "gt": gt,
                "raw_pred": raw_pred,
                "pred": pred,
                "reg": "" if reg is None else round(reg, 6),
            })

    print_summary(f"External test: {root}", total, correct, conf_mat, pred_counts)
    if errors_csv is not None:
        write_error_csv(error_rows, errors_csv)


def eval_external_subdirs(sess: ort.InferenceSession, root: Path, raw_argmax_only: bool,
                          normalize_target: float | None, errors_csv: Path | None,
                          low_half_split: float, half_full_split: float,
                          raw_half_keep_reg: float, raw_full_keep_reg: float,
                          full_logit_bias: float, preprocess_mode: str) -> bool:
    conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    pred_counts: Counter = Counter()
    total = 0
    correct = 0
    found_layout = False
    error_rows: list[dict[str, object]] = []

    for subdir in sorted(root.iterdir()):
        if not subdir.is_dir():
            continue
        name = subdir.name.lower()
        cls = None
        if name.startswith("label_"):
            parts = name.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                cls = int(parts[1])
        elif name.isdigit():
            cls = int(name)

        if cls not in CLASS_IDS:
            continue

        found_layout = True
        for file in sorted(subdir.iterdir()):
            if not file.is_file() or file.suffix.lower() not in IMAGE_EXTS:
                continue
            arr = preprocess_external_image(file, preprocess_mode, normalize_target)
            if arr is None:
                continue
            logits, reg = run_onnx(sess, arr)
            raw_pred, pred = board_style_class(
                logits, reg, raw_argmax_only,
                low_half_split, half_full_split,
                raw_half_keep_reg, raw_full_keep_reg,
                full_logit_bias,
            )
            conf_mat[cls, pred] += 1
            pred_counts[pred] += 1
            total += 1
            correct += int(pred == cls)
            print(f"{subdir.name}/{file.name}: gt={cls} raw={raw_pred} pred={pred} reg={format_reg(reg)}")
            if pred != cls:
                error_rows.append({
                    "relpath": f"{subdir.name}/{file.name}",
                    "gt": cls,
                    "raw_pred": raw_pred,
                    "pred": pred,
                    "reg": "" if reg is None else round(reg, 6),
                })

    if found_layout:
        print_summary(f"External test: {root}", total, correct, conf_mat, pred_counts)
        if errors_csv is not None:
            write_error_csv(error_rows, errors_csv)
    return found_layout


def main() -> None:
    args = parse_args()
    sess = ort.InferenceSession(str(Path(args.onnx)))
    if len(sess.get_outputs()) < 2 and not args.raw_argmax_only:
        print("Detected single-output ONNX; deploy threshold postprocess is skipped and raw argmax is used.")
    normalize_target = args.normalize_target if args.normalize_target > 0 else None
    errors_csv = Path(args.errors_csv) if args.errors_csv else None

    val_root = Path(args.val_root)
    if val_root.exists():
        eval_npy_root(
            sess, val_root, args.raw_argmax_only,
            args.low_half_split, args.half_full_split,
            args.raw_half_keep_reg, args.raw_full_keep_reg,
            args.full_logit_bias,
        )
    else:
        print(f"Internal val root not found: {val_root}")

    external_root = Path(args.external_root)
    if external_root.exists():
        if not eval_external_subdirs(
            sess, external_root, args.raw_argmax_only, normalize_target, errors_csv,
            args.low_half_split, args.half_full_split,
            args.raw_half_keep_reg, args.raw_full_keep_reg,
            args.full_logit_bias, args.preprocess_mode,
        ):
            eval_external_flat(
                sess, external_root, args.raw_argmax_only, normalize_target, errors_csv,
                args.low_half_split, args.half_full_split,
                args.raw_half_keep_reg, args.raw_full_keep_reg,
                args.full_logit_bias, args.preprocess_mode,
            )
    else:
        print(f"External test root not found: {external_root}")


if __name__ == "__main__":
    main()
