from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from evaluate_onnx_sets import board_style_class


def evaluate(session: ort.InferenceSession, root: Path) -> dict[str, object]:
    input_name = session.get_inputs()[0].name
    raw_conf = np.zeros((5, 5), dtype=np.int64)
    deploy_conf = np.zeros((5, 5), dtype=np.int64)
    errors: list[dict[str, object]] = []
    for class_id in range(5):
        for path in sorted((root / str(class_id)).glob("*.npy")):
            arr = np.load(path).astype(np.float32)
            outputs = session.run(None, {input_name: arr.reshape(1, 1, 224, 224)})
            logits = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            reg = float(np.clip(np.asarray(outputs[1]).reshape(-1)[0], 0.0, 1.0)) if len(outputs) > 1 else None
            raw, deploy = board_style_class(logits, reg, False)
            raw_conf[class_id, raw] += 1
            deploy_conf[class_id, deploy] += 1
            if deploy != class_id:
                errors.append({"file": str(path), "gt": class_id, "raw": raw, "deploy": deploy, "reg": reg})
    total = int(deploy_conf.sum())
    per_class = [
        float(deploy_conf[index, index] / deploy_conf[index].sum()) if deploy_conf[index].sum() else None
        for index in range(5)
    ]
    return {
        "root": str(root.resolve()),
        "total": total,
        "raw_accuracy": float(np.trace(raw_conf) / total),
        "deploy_accuracy": float(np.trace(deploy_conf) / total),
        "per_class_recall": per_class,
        "raw_conf_mat": raw_conf.tolist(),
        "deploy_conf_mat": deploy_conf.tolist(),
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one ONNX on one or more processed P4/legacy NPY sets.")
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--set", action="append", required=True, help="NAME=PATH; may be supplied multiple times")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    results: dict[str, object] = {"onnx": str(args.onnx.resolve()), "sets": {}}
    for item in args.set:
        name, separator, path_text = item.partition("=")
        if not separator or not name or not path_text:
            raise ValueError(f"Invalid --set {item!r}; expected NAME=PATH")
        result = evaluate(session, Path(path_text))
        results["sets"][name] = result
        print(f"{name}: deploy={result['deploy_accuracy']:.4%} raw={result['raw_accuracy']:.4%} per_class={result['per_class_recall']}")
        print("conf_mat rows=true cols=pred")
        for class_id, row in enumerate(result["deploy_conf_mat"]):
            print(f"  {class_id}: {row}")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report: {args.report.resolve()}")


if __name__ == "__main__":
    main()
