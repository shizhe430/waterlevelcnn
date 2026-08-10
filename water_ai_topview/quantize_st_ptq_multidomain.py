from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)


ROOT = Path(__file__).resolve().parent
CLASS_IDS = range(5)


def collect_samples(root: Path) -> dict[int, list[Path]]:
    samples: dict[int, list[Path]] = defaultdict(list)
    for class_id in CLASS_IDS:
        class_dir = root / str(class_id)
        if not class_dir.is_dir():
            continue
        samples[class_id].extend(sorted(class_dir.glob("*.npy")))
    return samples


def stratified_sample(root: Path, count: int, rng: np.random.Generator) -> list[Path]:
    by_class = collect_samples(root)
    queues = {
        class_id: [candidates[int(index)] for index in rng.permutation(len(candidates))]
        for class_id, candidates in by_class.items()
        if candidates
    }
    if sum(len(paths) for paths in queues.values()) < count:
        raise RuntimeError(f"Need {count} samples under {root}, found fewer unique samples")
    selected: list[Path] = []
    offsets = {class_id: 0 for class_id in queues}
    while len(selected) < count:
        progressed = False
        for class_id in sorted(queues):
            offset = offsets[class_id]
            if offset >= len(queues[class_id]):
                continue
            selected.append(queues[class_id][offset])
            offsets[class_id] += 1
            progressed = True
            if len(selected) == count:
                break
        if not progressed:
            raise RuntimeError(f"Could not select {count} unique samples under {root}")
    return selected


class NpyCalibrationReader(CalibrationDataReader):
    def __init__(self, paths: list[Path], input_name: str) -> None:
        self.paths = paths
        self.input_name = input_name
        self.index = 0

    def get_next(self):
        if self.index >= len(self.paths):
            return None
        path = self.paths[self.index]
        self.index += 1
        array = np.load(path).astype(np.float32)
        if array.ndim == 2:
            array = array[None, None, :, :]
        elif array.ndim == 3 and array.shape[0] == 1:
            array = array[None, :, :, :]
        elif array.ndim == 3 and array.shape[-1] == 1:
            array = np.transpose(array, (2, 0, 1))[None, :, :, :]
        else:
            raise RuntimeError(f"Unexpected calibration tensor {array.shape}: {path}")
        if array.shape != (1, 1, 224, 224):
            raise RuntimeError(f"Unexpected calibration tensor {array.shape}: {path}")
        return {self.input_name: np.clip(array, 0.0, 1.0)}

    def rewind(self) -> None:
        self.index = 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-domain PTQ for the ST water-level model")
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "workspace" / "waterlevel_st_roi_x50_y-1_fill180_clahe_r100_v3_cupmix_float.onnx",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "workspace" / "waterlevel_st_roi_x50_y-1_fill180_clahe_r100_v3_cupmix_ptq_per_tensor.onnx",
    )
    parser.add_argument("--input-name", default="input")
    parser.add_argument("--per-channel", action="store_true")
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument("--legacy-count", type=int, default=125)
    parser.add_argument("--p4-count", type=int, default=75)
    parser.add_argument("--new-count", type=int, default=225)
    parser.add_argument("--extension-count", type=int, default=75)
    parser.add_argument(
        "--legacy-root", type=Path, default=ROOT / "processed_dataset_v3_selected_train_plus_newdata"
    )
    parser.add_argument(
        "--p4-root", type=Path, default=ROOT / "processed" / "p4_fixed_roi_28_18" / "train"
    )
    parser.add_argument(
        "--new-root",
        type=Path,
        default=ROOT / "processed" / "st_new_roi_x50_y-1_fill180_clahe_r100_v2" / "train",
    )
    parser.add_argument(
        "--extension-root",
        type=Path,
        default=ROOT / "processed" / "st_new_roi_x50_y-1_fill180_clahe_r100_v2_cup_extension" / "train",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    domains = {
        "legacy": (args.legacy_root, args.legacy_count),
        "p4": (args.p4_root, args.p4_count),
        "new": (args.new_root, args.new_count),
        "extension": (args.extension_root, args.extension_count),
    }
    selected_by_domain = {
        domain: stratified_sample(path, count, rng)
        for domain, (path, count) in domains.items()
    }
    selected = [path for paths in selected_by_domain.values() for path in paths]
    rng.shuffle(selected)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    reader = NpyCalibrationReader(selected, args.input_name)
    quantize_static(
        model_input=str(args.model),
        model_output=str(args.output),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=args.per_channel,
        calibrate_method=CalibrationMethod.MinMax,
        extra_options={
            "ActivationSymmetric": False,
            "WeightSymmetric": True,
        },
    )

    report = {
        "model": str(args.model.resolve()),
        "output": str(args.output.resolve()),
        "seed": args.seed,
        "per_channel": args.per_channel,
        "calibration_method": "MinMax",
        "domains": {
            domain: {
                "root": str(domains[domain][0].resolve()),
                "count": len(paths),
                "samples": [str(path.resolve()) for path in paths],
            }
            for domain, paths in selected_by_domain.items()
        },
    }
    report_path = args.output.with_suffix(".calibration.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Quantized model: {args.output}")
    print(f"Calibration samples: {len(selected)}")
    print(f"Calibration manifest: {report_path}")


if __name__ == "__main__":
    main()
