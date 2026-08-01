from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from esp_ppq.api import espdl_quantize_onnx
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ONNX = ROOT / "workspace" / "v3_w05_origline_plus_newdata_qat_repacked_float.onnx"
DEFAULT_CALIB = ROOT / "workspace" / "calib_500_weighted_plus_hardset.npz"
DEFAULT_OUT_DIR = ROOT / "workspace" / "espdl_p4"
DEFAULT_MODEL_NAME = "waterlevel_v3_from_qat_float_int8"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CalibrationDataset(Dataset):
    def __init__(self, npz_path: Path, key: str, limit: int | None) -> None:
        data = np.load(npz_path)
        if key not in data:
            raise KeyError(f"Calibration npz has keys {data.files}, missing {key!r}")

        array = data[key]
        if limit is not None:
            if limit < len(array):
                indices = np.linspace(0, len(array) - 1, limit, dtype=np.int64)
                array = array[indices]
            else:
                array = array[:limit]

        if array.ndim != 4 or tuple(array.shape[1:]) != (1, 224, 224):
            raise ValueError(f"Expected calibration shape (N, 1, 224, 224), got {array.shape}")
        if array.dtype != np.float32:
            array = array.astype(np.float32)

        self.tensor = torch.from_numpy(array)

    def __len__(self) -> int:
        return int(self.tensor.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.tensor[index]


def collate_batch(batch: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
    if isinstance(batch, torch.Tensor):
        return batch.to(dtype=torch.float32, device="cpu")
    return torch.stack(batch, dim=0).to(dtype=torch.float32, device="cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert the water-level ONNX model to ESP-DL .espdl.")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    parser.add_argument("--calib-key", default="input")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--calib-steps", type=int, default=500)
    parser.add_argument("--target", default="esp32p4")
    parser.add_argument("--num-bits", type=int, default=8)
    parser.add_argument("--error-report", action="store_true")
    parser.add_argument(
        "--export-test-values",
        action="store_true",
        help="Embed one input/output pair into .espdl for ESP-DL Model::test().",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    source_hash = sha256_file(args.onnx)
    work_onnx = args.out_dir / f"{args.model_name}_source_copy.onnx"
    espdl_path = args.out_dir / f"{args.model_name}.espdl"
    manifest_path = args.out_dir / f"{args.model_name}_conversion_manifest.json"

    shutil.copy2(args.onnx, work_onnx)
    dataset = CalibrationDataset(args.calib, args.calib_key, args.calib_steps)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_batch)

    calib_steps = min(args.calib_steps, len(dataset))
    dummy_input = [torch.zeros((1, 1, 224, 224), dtype=torch.float32)]

    manifest = {
        "source_onnx": str(args.onnx),
        "source_onnx_sha256": source_hash,
        "working_onnx": str(work_onnx),
        "calibration_npz": str(args.calib),
        "calibration_key": args.calib_key,
        "calibration_shape": list(dataset.tensor.shape),
        "calibration_min": float(dataset.tensor.min()),
        "calibration_max": float(dataset.tensor.max()),
        "target": args.target,
        "num_bits": args.num_bits,
        "input_shape": [1, 1, 224, 224],
        "espdl": str(espdl_path),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Using ONNX copy: {work_onnx}")
    print(f"Source SHA256: {source_hash.upper()}")
    print(f"Calibration samples: {len(dataset)}")
    print(f"Exporting ESP-DL model: {espdl_path}")

    espdl_quantize_onnx(
        onnx_import_file=str(work_onnx),
        espdl_export_file=str(espdl_path),
        calib_dataloader=dataloader,
        calib_steps=calib_steps,
        input_shape=[1, 1, 224, 224],
        inputs=dummy_input,
        target=args.target,
        num_of_bits=args.num_bits,
        collate_fn=collate_batch,
        device="cpu",
        error_report=args.error_report,
        export_config=True,
        export_test_values=args.export_test_values,
        test_output_names=["logits", "reg"] if args.export_test_values else None,
    )

    manifest["working_onnx_sha256_after_conversion"] = sha256_file(work_onnx)
    manifest["exported_files"] = sorted(p.name for p in args.out_dir.glob(f"{args.model_name}*"))
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Exported files:")
    for name in manifest["exported_files"]:
        print(f"  {name}")


if __name__ == "__main__":
    main()
