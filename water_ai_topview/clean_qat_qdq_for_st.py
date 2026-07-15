"""Convert PyTorch QAT export into a clean ST-compatible QDQ graph."""

from __future__ import annotations

import argparse
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper


def _constant_values(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    values = {
        tensor.name: numpy_helper.to_array(tensor)
        for tensor in model.graph.initializer
    }
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        value_attr = next((attr for attr in node.attribute if attr.name == "value"), None)
        if value_attr is not None:
            values[node.output[0]] = numpy_helper.to_array(value_attr.t)
    return values


def canonicalize_per_tensor_qdq(model: onnx.ModelProto) -> int:
    """Fix PyTorch 2.0 exports that encode per-tensor params as shape [1]."""
    values = _constant_values(model)
    producers = {output: node for node in model.graph.node for output in node.output}

    def resolve(name: str) -> np.ndarray | None:
        current = name
        while current in producers and producers[current].op_type == "Identity":
            current = producers[current].input[0]
        return values.get(current)

    replacements: dict[tuple[str, str], str] = {}
    changed = 0
    for node in model.graph.node:
        if node.op_type not in {"QuantizeLinear", "DequantizeLinear"}:
            continue
        if any(attr.name == "axis" for attr in node.attribute):
            continue
        for index, label in ((1, "scale"), (2, "zero_point")):
            if len(node.input) <= index:
                continue
            value = resolve(node.input[index])
            if value is None or value.ndim != 1 or value.size != 1:
                continue
            key = (node.input[index], label)
            new_name = replacements.get(key)
            if new_name is None:
                new_name = f"st_qdq.{label}.{len(replacements)}"
                model.graph.initializer.append(
                    numpy_helper.from_array(np.asarray(value).reshape(()), name=new_name)
                )
                replacements[key] = new_name
            node.input[index] = new_name
            changed += 1
    return changed


def _optimize_basic(source: Path, target: Path) -> None:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(target)
    ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])


def _compare_outputs(
    source: Path,
    target: Path,
    input_shape: tuple[int, ...],
) -> tuple[float, int, float]:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    source_session = ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
    target_session = ort.InferenceSession(str(target), options, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(20260715)
    max_abs_error = 0.0
    argmax_mismatches = 0
    max_reg_error = 0.0
    for _ in range(8):
        sample = rng.random(input_shape, dtype=np.float32)
        source_outputs = source_session.run(None, {source_session.get_inputs()[0].name: sample})
        target_outputs = target_session.run(None, {target_session.get_inputs()[0].name: sample})
        for source_output, target_output in zip(source_outputs, target_outputs):
            max_abs_error = max(
                max_abs_error,
                float(np.max(np.abs(np.asarray(source_output) - np.asarray(target_output)))),
            )
        argmax_mismatches += int(
            np.argmax(np.asarray(source_outputs[0])) != np.argmax(np.asarray(target_outputs[0]))
        )
        max_reg_error = max(
            max_reg_error,
            float(np.max(np.abs(np.asarray(source_outputs[1]) - np.asarray(target_outputs[1])))),
        )
    return max_abs_error, argmax_mismatches, max_reg_error


def _max_output_qdq_step(model: onnx.ModelProto) -> float:
    values = _constant_values(model)
    producers = {output: node for node in model.graph.node for output in node.output}
    steps = []
    for output in model.graph.output:
        node = producers.get(output.name)
        if node is not None and node.op_type == "DequantizeLinear":
            steps.append(float(np.max(np.asarray(values[node.input[1]]))))
    return max(steps, default=0.0)


def clean_qat_qdq_for_st(source: Path, target: Path) -> dict[str, object]:
    source = source.resolve()
    target = target.resolve()
    model = onnx.load(str(source))
    source_op_counts = Counter(node.op_type for node in model.graph.node)
    if source_op_counts["BatchNormalization"] or source_op_counts["Div"]:
        raise ValueError(
            "QAT Conv-BN must be folded in PyTorch before ONNX cleanup."
        )
    canonicalized = canonicalize_per_tensor_qdq(model)
    onnx.checker.check_model(model)
    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=str(target.parent)) as temp_dir:
        normalized_path = Path(temp_dir) / "normalized.onnx"
        onnx.save(model, str(normalized_path))
        _optimize_basic(normalized_path, target)

        input_shape = tuple(
            dim.dim_value
            for dim in model.graph.input[0].type.tensor_type.shape.dim
        )
        max_abs_error, argmax_mismatches, max_reg_error = _compare_outputs(
            normalized_path,
            target,
            input_shape,
        )

    cleaned = onnx.load(str(target))
    onnx.checker.check_model(cleaned)
    op_counts = Counter(node.op_type for node in cleaned.graph.node)
    if op_counts["BatchNormalization"] or op_counts["Div"]:
        raise ValueError("Cleaned graph still contains BatchNormalization or Div.")
    if op_counts["QuantizeLinear"] <= op_counts["Conv"]:
        raise ValueError("Cleaned graph does not contain full activation QDQ coverage.")

    allowed_output_error = _max_output_qdq_step(model) * 1.01 + 1e-6
    if (
        max_abs_error > allowed_output_error
        or argmax_mismatches
        or max_reg_error > 1e-4
    ):
        raise ValueError(
            "Graph cleanup changed decisions or exceeded one output quantization step: "
            f"max_abs_error={max_abs_error:.8g} allowed={allowed_output_error:.8g} "
            f"argmax_mismatches={argmax_mismatches} max_reg_error={max_reg_error:.8g}"
        )
    return {
        "canonicalized_qdq_inputs": canonicalized,
        "max_abs_error": max_abs_error,
        "argmax_mismatches": argmax_mismatches,
        "max_reg_error": max_reg_error,
        "op_counts": dict(sorted(op_counts.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    result = clean_qat_qdq_for_st(args.source, args.target)
    print(f"ST QDQ model: {args.target.resolve()}")
    print(f"Canonicalized QDQ inputs: {result['canonicalized_qdq_inputs']}")
    print(f"Max cleanup error: {result['max_abs_error']:.8g}")
    print(
        "Cleanup decision check: "
        f"argmax_mismatches={result['argmax_mismatches']} "
        f"max_reg_error={result['max_reg_error']:.8g}"
    )
    print(f"Ops: {result['op_counts']}")


if __name__ == "__main__":
    main()
