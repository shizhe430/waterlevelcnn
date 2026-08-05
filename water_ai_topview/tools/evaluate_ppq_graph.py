from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from esp_ppq.api import espdl_quantize_onnx
from esp_ppq.executor import TorchExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from convert_to_espdl import CalibrationDataset, collate_batch
from convert_to_espdl_preserve_qat_scales import (
    audit_quantization_configs,
    extract_qat_output_scales,
    overwrite_input_tqcs,
    overwrite_output_tqcs,
    overwrite_weight_tqcs,
    recompute_bias_tqcs,
)
from preprocess_v3 import preprocess_image


CLASS_IDS = [0, 1, 2, 3, 4]
NUM_CLASSES = 5
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LOW_HALF_SPLIT = 0.395
HALF_FULL_SPLIT = 0.665
RAW_HALF_KEEP_REG = 0.395
RAW_FULL_KEEP_REG = 0.665
FULL_LOGIT_BIAS = 0.000

DEFAULT_ONNX = ROOT / "workspace" / "v3_w05_origline_plus_newdata_qat_repacked_float.onnx"
DEFAULT_CALIB = ROOT / "workspace" / "calib_500_weighted_plus_hardset.npz"
DEFAULT_VAL_ROOT = ROOT / "processed_dataset_v3_selected_test_keep"
DEFAULT_EXTERNAL_ROOT = Path(r"C:\Users\heshizhe\Desktop\teste")
DEFAULT_TMP_DIR = ROOT / "workspace" / "espdl_p4" / "tmp_eval"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the ESP-PPQ quantized graph on water-level sets.")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    parser.add_argument("--calib-key", default="input")
    parser.add_argument("--calib-steps", type=int, default=500)
    parser.add_argument("--num-bits", type=int, default=8)
    parser.add_argument("--val-root", type=Path, default=DEFAULT_VAL_ROOT)
    parser.add_argument("--external-root", type=Path, default=DEFAULT_EXTERNAL_ROOT)
    parser.add_argument("--tmp-dir", type=Path, default=DEFAULT_TMP_DIR)
    parser.add_argument("--sample-limit", type=int, default=0, help="Debug only: limit samples per set.")
    parser.add_argument("--raw-argmax-only", action="store_true")
    parser.add_argument("--low-half-split", type=float, default=LOW_HALF_SPLIT)
    parser.add_argument("--half-full-split", type=float, default=HALF_FULL_SPLIT)
    parser.add_argument("--raw-half-keep-reg", type=float, default=RAW_HALF_KEEP_REG)
    parser.add_argument("--raw-full-keep-reg", type=float, default=RAW_FULL_KEEP_REG)
    parser.add_argument("--half-logit-bias", type=float, default=0.0)
    parser.add_argument("--full-logit-bias", type=float, default=FULL_LOGIT_BIAS)
    parser.add_argument(
        "--scores-npz",
        type=Path,
        default=None,
        help="Optionally save internal-validation labels, logits, and regression outputs.",
    )
    parser.add_argument(
        "--qat-onnx",
        type=Path,
        default=None,
        help="Optional QAT ONNX used to overwrite PPQ output scales before evaluation.",
    )
    parser.add_argument(
        "--qat-scale-mode",
        choices=("raw", "pow2-nearest", "pow2-floor", "pow2-ceil"),
        default="raw",
        help="How to project QAT scales when overwriting PPQ outputs.",
    )
    parser.add_argument(
        "--include-dominated",
        action="store_true",
        help="Update dominated configs by writing through to their master config as well.",
    )
    parser.add_argument(
        "--force-zero-offset",
        action="store_true",
        help="Force activation zero-point to 0 instead of reusing the QAT zero-point.",
    )
    parser.add_argument(
        "--include-weight-qat",
        action="store_true",
        help="Also overwrite Conv/Gemm weight scales from the QAT ONNX.",
    )
    return parser.parse_args()


def board_style_class(
    logits: np.ndarray,
    reg: float | None,
    raw_argmax_only: bool,
    low_half_split: float = LOW_HALF_SPLIT,
    half_full_split: float = HALF_FULL_SPLIT,
    raw_half_keep_reg: float = RAW_HALF_KEEP_REG,
    raw_full_keep_reg: float = RAW_FULL_KEEP_REG,
    half_logit_bias: float = 0.0,
    full_logit_bias: float = FULL_LOGIT_BIAS,
) -> tuple[int, int]:
    logits = logits.astype(np.float32).copy()
    logits[2] += half_logit_bias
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


def make_executor(args: argparse.Namespace) -> TorchExecutor:
    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    work_onnx = args.tmp_dir / f"{args.onnx.stem}_ppq_eval.onnx"
    shutil.copy2(args.onnx, work_onnx)

    dataset = CalibrationDataset(args.calib, args.calib_key, args.calib_steps)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_batch)
    graph = espdl_quantize_onnx(
        onnx_import_file=str(work_onnx),
        espdl_export_file=str(ROOT / "workspace" / "espdl_p4" / "waterlevel_v3_eval_tmp.espdl"),
        calib_dataloader=dataloader,
        calib_steps=min(args.calib_steps, len(dataset)),
        input_shape=[1, 1, 224, 224],
        inputs=[torch.zeros((1, 1, 224, 224), dtype=torch.float32)],
        target="esp32p4",
        num_of_bits=args.num_bits,
        collate_fn=collate_batch,
        device="cpu",
        error_report=False,
        skip_export=True,
        export_config=False,
        export_test_values=False,
    )
    if args.qat_onnx is not None:
        op_scales, scale_metadata, weight_scales = extract_qat_output_scales(args.qat_onnx)
        overwrite_output_tqcs(
            graph,
            op_scales,
            scale_mode=args.qat_scale_mode,
            include_dominated=args.include_dominated,
            force_zero_offset=args.force_zero_offset,
        )
        input_names = list(graph.inputs)
        if len(input_names) != 1:
            raise RuntimeError(f"Expected one graph input, got {input_names}")
        overwrite_input_tqcs(
            graph,
            input_names[0],
            float(scale_metadata["input_scale"]),
            int(scale_metadata["input_zero_point"]),
            scale_mode=args.qat_scale_mode,
            force_zero_offset=args.force_zero_offset,
        )
        if args.include_weight_qat:
            overwrite_weight_tqcs(
                graph,
                weight_scales,
                scale_mode=args.qat_scale_mode,
                force_zero_offset=args.force_zero_offset,
            )
        recompute_bias_tqcs(graph)
        audit_quantization_configs(graph)
    return TorchExecutor(graph=graph, device="cpu")


def run_ppq(executor: TorchExecutor, arr: np.ndarray) -> tuple[np.ndarray, float | None]:
    x = torch.from_numpy(arr[np.newaxis, np.newaxis, :, :].astype(np.float32))
    outputs = executor.forward(inputs=[x])
    if not outputs:
        raise RuntimeError("PPQ graph produced no outputs")

    logits = outputs[0].detach().cpu().numpy().reshape(-1).astype(np.float32)
    reg = None
    if len(outputs) >= 2:
        reg = float(outputs[1].detach().cpu().numpy().reshape(-1)[0])
        reg = max(0.0, min(1.0, reg))
    return logits, reg


def eval_npy_root(
    executor: TorchExecutor,
    root: Path,
    raw_argmax_only: bool,
    sample_limit: int,
    scores_npz: Path | None,
    postprocess: dict[str, float],
) -> None:
    conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    pred_counts: Counter = Counter()
    total = 0
    correct = 0
    score_labels: list[int] = []
    score_logits: list[np.ndarray] = []
    score_regs: list[float] = []
    score_files: list[str] = []

    for cls in CLASS_IDS:
        cls_dir = root / str(cls)
        if not cls_dir.exists():
            continue
        for file in sorted(cls_dir.iterdir()):
            if not file.is_file() or file.suffix.lower() != ".npy":
                continue
            arr = np.load(file).astype(np.float32)
            logits, reg = run_ppq(executor, arr)
            score_labels.append(cls)
            score_logits.append(logits)
            score_regs.append(float("nan") if reg is None else reg)
            score_files.append(str(file.resolve()))
            _, pred = board_style_class(
                logits, reg, raw_argmax_only, **postprocess
            )
            conf_mat[cls, pred] += 1
            pred_counts[pred] += 1
            total += 1
            correct += int(pred == cls)
            if sample_limit > 0 and total >= sample_limit:
                print_summary(f"PPQ internal val: {root}", total, correct, conf_mat, pred_counts)
                if scores_npz is not None:
                    save_internal_scores(
                        scores_npz, score_labels, score_logits, score_regs, score_files
                    )
                return

    print_summary(f"PPQ internal val: {root}", total, correct, conf_mat, pred_counts)
    if scores_npz is not None:
        save_internal_scores(scores_npz, score_labels, score_logits, score_regs, score_files)


def save_internal_scores(
    path: Path,
    labels: list[int],
    logits: list[np.ndarray],
    regs: list[float],
    files: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        labels=np.asarray(labels, dtype=np.int64),
        logits=np.asarray(logits, dtype=np.float32),
        regs=np.asarray(regs, dtype=np.float32),
        files=np.asarray(files),
    )
    print(f"Internal scores: {path.resolve()}")


def eval_external(executor: TorchExecutor, root: Path, raw_argmax_only: bool, sample_limit: int) -> None:
    conf_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    pred_counts: Counter = Counter()
    total = 0
    correct = 0

    candidate_dirs: list[tuple[int, Path]] = []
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
        if cls in CLASS_IDS:
            candidate_dirs.append((cls, subdir))

    if candidate_dirs:
        iterator = (
            (cls, file)
            for cls, subdir in candidate_dirs
            for file in sorted(subdir.iterdir())
            if file.is_file() and file.suffix.lower() in IMAGE_EXTS
        )
    else:
        iterator = (
            (int(file.name[0]), file)
            for file in sorted(root.iterdir())
            if file.is_file() and file.suffix.lower() in IMAGE_EXTS and file.name[:1].isdigit()
        )

    for gt, file in iterator:
        if gt not in CLASS_IDS:
            continue
        arr = preprocess_image(file)
        if arr is None:
            continue
        logits, reg = run_ppq(executor, arr)
        _, pred = board_style_class(logits, reg, raw_argmax_only)
        conf_mat[gt, pred] += 1
        pred_counts[pred] += 1
        total += 1
        correct += int(pred == gt)
        if sample_limit > 0 and total >= sample_limit:
            print_summary(f"PPQ external test: {root}", total, correct, conf_mat, pred_counts)
            return

    print_summary(f"PPQ external test: {root}", total, correct, conf_mat, pred_counts)


def main() -> None:
    args = parse_args()
    executor = make_executor(args)
    postprocess = {
        "low_half_split": args.low_half_split,
        "half_full_split": args.half_full_split,
        "raw_half_keep_reg": args.raw_half_keep_reg,
        "raw_full_keep_reg": args.raw_full_keep_reg,
        "half_logit_bias": args.half_logit_bias,
        "full_logit_bias": args.full_logit_bias,
    }
    if args.val_root.exists():
        eval_npy_root(
            executor,
            args.val_root,
            args.raw_argmax_only,
            args.sample_limit,
            args.scores_npz,
            postprocess,
        )
    else:
        print(f"Internal val root not found: {args.val_root}")

    if args.external_root.exists():
        eval_external(executor, args.external_root, args.raw_argmax_only, args.sample_limit)
    else:
        print(f"External test root not found: {args.external_root}")


if __name__ == "__main__":
    main()
