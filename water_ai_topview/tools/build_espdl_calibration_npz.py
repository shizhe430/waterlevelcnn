from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "processed_dataset_v3_selected_train_plus_newdata"
DEFAULT_OUTPUT = ROOT / "workspace" / "calib_500_balanced_train_plus_newdata.npz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a balanced ESP-DL calibration npz from preprocessed .npy files.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=430)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    arrays: list[np.ndarray] = []
    selected: dict[str, list[str]] = {}

    for cls in range(5):
        cls_dir = args.source / str(cls)
        files = sorted(cls_dir.glob("*.npy"))
        if len(files) < args.per_class:
            raise RuntimeError(f"Class {cls} has {len(files)} files, need {args.per_class}")

        indices = rng.choice(len(files), size=args.per_class, replace=False)
        chosen = [files[int(i)] for i in indices]
        selected[str(cls)] = [str(p.relative_to(args.source)) for p in chosen]

        for file in chosen:
            arr = np.load(file).astype(np.float32)
            if arr.shape == (224, 224):
                arr = arr[np.newaxis, :, :]
            if arr.shape != (1, 224, 224):
                raise RuntimeError(f"Unexpected shape {arr.shape}: {file}")
            arrays.append(arr)

    calib = np.stack(arrays, axis=0).astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, input=calib)

    manifest_path = args.output.with_suffix(".manifest.json")
    manifest = {
        "source": str(args.source),
        "output": str(args.output),
        "seed": args.seed,
        "per_class": args.per_class,
        "shape": list(calib.shape),
        "dtype": str(calib.dtype),
        "min": float(calib.min()),
        "max": float(calib.max()),
        "mean": float(calib.mean()),
        "selected": selected,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "selected"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
