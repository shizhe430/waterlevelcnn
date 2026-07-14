# -*- coding: utf-8 -*-
"""Grid-scan board-style postprocess thresholds on an exported ONNX model.

Focus:
- improve external-test accuracy without retraining
- report task-oriented stop/continue errors for deployment
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from evaluate_onnx_sets import DEFAULT_EXTERNAL_ROOT, IMAGE_EXTS, run_onnx
from preprocess_v3 import preprocess_image

CLASS_IDS = [0, 1, 2, 3, 4]
STOP_CLASSES = {2, 3, 4}


@dataclass(frozen=True)
class Thresholds:
    low_half_split: float
    half_full_split: float
    raw_half_keep_reg: float
    raw_full_keep_reg: float
    full_logit_bias: float


@dataclass
class Sample:
    relpath: str
    gt: int
    logits: np.ndarray
    reg: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan board-style postprocess thresholds on external test data.")
    parser.add_argument("--onnx", default="workspace/v3_w05_origline_plus_newdata.onnx")
    parser.add_argument("--external-root", default=DEFAULT_EXTERNAL_ROOT)
    parser.add_argument("--normalize-target", type=float, default=0.0)
    parser.add_argument("--topk", type=int, default=10)
    return parser.parse_args()


def classify(logits: np.ndarray, reg: float, th: Thresholds) -> tuple[int, int]:
    logits = logits.astype(np.float32).copy()
    logits[3] += th.full_logit_bias
    raw = int(np.argmax(logits))
    final = raw
    if raw in (1, 2, 3):
        if raw == 3 and reg >= th.raw_full_keep_reg:
            final = 3
        elif reg >= th.half_full_split:
            final = 3
        elif raw == 2 and reg >= th.raw_half_keep_reg:
            final = 2
        elif reg >= th.low_half_split:
            final = 2
        else:
            final = 1
    return raw, final


def load_samples(sess: ort.InferenceSession, external_root: Path, normalize_target: float | None) -> list[Sample]:
    samples: list[Sample] = []
    for subdir in sorted(external_root.iterdir()):
        if not subdir.is_dir():
            continue
        cls = None
        name = subdir.name.lower()
        if name.startswith("label_"):
            parts = name.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                cls = int(parts[1])
        elif name.isdigit():
            cls = int(name)
        if cls not in CLASS_IDS:
            continue

        for file in sorted(subdir.iterdir()):
            if not file.is_file() or file.suffix.lower() not in IMAGE_EXTS:
                continue
            arr = preprocess_image(file, normalize_brightness=normalize_target)
            if arr is None:
                continue
            logits, reg = run_onnx(sess, arr)
            samples.append(Sample(
                relpath=f"{subdir.name}/{file.name}",
                gt=cls,
                logits=logits,
                reg=reg,
            ))
    if not samples:
        raise FileNotFoundError(f"No external test samples found under {external_root}")
    return samples


def eval_thresholds(samples: list[Sample], th: Thresholds) -> dict[str, object]:
    conf_mat = np.zeros((5, 5), dtype=np.int64)
    raw_mismatch = 0
    false_stop = 0
    false_continue = 0
    correct = 0

    for s in samples:
        raw, pred = classify(s.logits, s.reg, th)
        conf_mat[s.gt, pred] += 1
        correct += int(pred == s.gt)
        raw_mismatch += int(raw != pred)

        gt_stop = s.gt in STOP_CLASSES
        pred_stop = pred in STOP_CLASSES
        if (not gt_stop) and pred_stop:
            false_stop += 1
        elif gt_stop and (not pred_stop):
            false_continue += 1

    total = len(samples)
    stop_correct = total - false_stop - false_continue
    return {
        "thresholds": th,
        "total": total,
        "correct": correct,
        "acc": correct / total,
        "false_stop": false_stop,
        "false_continue": false_continue,
        "stop_acc": stop_correct / total,
        "raw_mismatch": raw_mismatch,
        "conf_mat": conf_mat,
    }


def print_result(title: str, result: dict[str, object]) -> None:
    th: Thresholds = result["thresholds"]  # type: ignore[assignment]
    print(title)
    print(
        "  "
        f"acc={result['acc'] * 100:.2f}% "
        f"({result['correct']}/{result['total']}) "
        f"false_continue={result['false_continue']} "
        f"false_stop={result['false_stop']} "
        f"stop_acc={result['stop_acc'] * 100:.2f}% "
        f"raw_mismatch={result['raw_mismatch']}"
    )
    print(
        "  "
        f"low_half={th.low_half_split:.3f} "
        f"half_full={th.half_full_split:.3f} "
        f"raw_half_keep={th.raw_half_keep_reg:.3f} "
        f"raw_full_keep={th.raw_full_keep_reg:.3f} "
        f"full_bias={th.full_logit_bias:.3f}"
    )
    conf_mat: np.ndarray = result["conf_mat"]  # type: ignore[assignment]
    print("  conf_mat rows=true cols=pred")
    for cls in CLASS_IDS:
        print(f"    {cls}: {conf_mat[cls].tolist()}")


def top_unique(results: list[dict[str, object]], topk: int) -> list[dict[str, object]]:
    seen: set[tuple[int, int, int]] = set()
    picked: list[dict[str, object]] = []
    for r in results:
        conf_mat: np.ndarray = r["conf_mat"]  # type: ignore[assignment]
        key = (
            int(conf_mat[1, 2]),
            int(conf_mat[2, 1]),
            int(conf_mat[4, 1]),
        )
        if key in seen:
            continue
        seen.add(key)
        picked.append(r)
        if len(picked) >= topk:
            break
    return picked


def main() -> None:
    args = parse_args()
    normalize_target = args.normalize_target if args.normalize_target > 0 else None
    sess = ort.InferenceSession(str(Path(args.onnx)))
    samples = load_samples(sess, Path(args.external_root), normalize_target)

    base = Thresholds(
        low_half_split=0.400,
        half_full_split=0.750,
        raw_half_keep_reg=0.380,
        raw_full_keep_reg=0.700,
        full_logit_bias=0.000,
    )
    base_result = eval_thresholds(samples, base)
    print_result("Baseline thresholds", base_result)

    stage1_results: list[dict[str, object]] = []
    for low_half in np.arange(0.395, 0.531, 0.005):
        for raw_half_keep in np.arange(0.365, 0.511, 0.005):
            th = Thresholds(
                low_half_split=round(float(low_half), 3),
                half_full_split=base.half_full_split,
                raw_half_keep_reg=round(float(raw_half_keep), 3),
                raw_full_keep_reg=base.raw_full_keep_reg,
                full_logit_bias=base.full_logit_bias,
            )
            stage1_results.append(eval_thresholds(samples, th))

    stage1_by_acc = sorted(
        stage1_results,
        key=lambda r: (-float(r["acc"]), int(r["false_continue"]), int(r["false_stop"]))
    )
    best_stage1 = stage1_by_acc[0]
    print()
    print_result("Best after low/half scan", best_stage1)

    stage2_results: list[dict[str, object]] = []
    best_stage1_th: Thresholds = best_stage1["thresholds"]  # type: ignore[assignment]
    for half_full in np.arange(0.665, 0.761, 0.005):
        for raw_full_keep in np.arange(0.665, 0.761, 0.005):
            th = Thresholds(
                low_half_split=best_stage1_th.low_half_split,
                half_full_split=round(float(half_full), 3),
                raw_half_keep_reg=best_stage1_th.raw_half_keep_reg,
                raw_full_keep_reg=round(float(raw_full_keep), 3),
                full_logit_bias=0.000,
            )
            stage2_results.append(eval_thresholds(samples, th))

    stage2_by_acc = sorted(
        stage2_results,
        key=lambda r: (-float(r["acc"]), int(r["false_continue"]), int(r["false_stop"]))
    )
    stage2_by_stop = sorted(
        stage2_results,
        key=lambda r: (int(r["false_continue"]), -float(r["acc"]), int(r["false_stop"]))
    )

    print()
    print_result("Best overall after full scan", stage2_by_acc[0])
    print()
    print_result("Best safety-oriented after full scan", stage2_by_stop[0])

    print()
    print(f"Top {args.topk} unique overall candidates")
    for idx, result in enumerate(top_unique(stage2_by_acc, args.topk), start=1):
        print_result(f"#{idx}", result)

    print()
    print(f"Top {args.topk} unique safety-oriented candidates")
    for idx, result in enumerate(top_unique(stage2_by_stop, args.topk), start=1):
        print_result(f"#{idx}", result)


if __name__ == "__main__":
    main()
