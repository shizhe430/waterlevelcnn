"""Convert PyTorch QAT export into a clean ST-compatible QDQ graph."""

from __future__ import annotations

import argparse
import os
import shutil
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
    """Match ORT/ST's scalar QDQ form for per-tensor quantization."""
    values = _constant_values(model)
    producers = {output: node for node in model.graph.node for output in node.output}

    def resolve(name: str) -> np.ndarray | None:
        current = name
        while current in producers and producers[current].op_type == "Identity":
            current = producers[current].input[0]
        return values.get(current)

    replacements: dict[tuple[str, str], str] = {}
    existing_names = set(values)
    name_index = 0

    def unique_initializer_name(label: str) -> str:
        nonlocal name_index
        while True:
            name = f"st_qdq.{label}.{name_index}"
            name_index += 1
            if name not in existing_names:
                existing_names.add(name)
                return name

    changed = 0
    for node in model.graph.node:
        if node.op_type not in {"QuantizeLinear", "DequantizeLinear"}:
            continue
        scale = resolve(node.input[1]) if len(node.input) > 1 else None
        data = resolve(node.input[0]) if node.input else None
        axis_attr = next((attr for attr in node.attribute if attr.name == "axis"), None)
        if scale is None or scale.size != 1:
            continue
        # axis=0 with a one-channel weight is still per-channel quantization.
        if axis_attr is not None and axis_attr.i == 0:
            continue
        if axis_attr is not None:
            node.attribute.remove(axis_attr)
            changed += 1
        if node.op_type == "DequantizeLinear" and data is not None and data.dtype == np.int32:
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
                new_name = unique_initializer_name(label)
                model.graph.initializer.append(
                    numpy_helper.from_array(np.asarray(value).reshape(()), name=new_name)
                )
                replacements[key] = new_name
            node.input[index] = new_name
            changed += 1
    return changed


def _add_explicit_qdq_zero_points(model: onnx.ModelProto) -> int:
    values = _constant_values(model)
    existing_names = set(values)
    added = 0
    for node in model.graph.node:
        if node.op_type not in {"QuantizeLinear", "DequantizeLinear"} or len(node.input) != 2:
            continue
        data = values.get(node.input[0])
        scale = values.get(node.input[1])
        if data is None or scale is None or not np.issubdtype(data.dtype, np.integer):
            continue
        index = added
        name = f"st_qdq.explicit_zero_point.{index}"
        while name in existing_names:
            index += 1
            name = f"st_qdq.explicit_zero_point.{index}"
        existing_names.add(name)
        zero_point = np.zeros(np.asarray(scale).shape, dtype=data.dtype)
        model.graph.initializer.append(numpy_helper.from_array(zero_point, name=name))
        node.input.append(name)
        added += 1
    return added


def _optimize_basic(source: Path, target: Path) -> None:
    if os.getenv("ST_SKIP_ORT_QDQ_OPTIMIZE", "0") == "1":
        shutil.copy2(source, target)
        return
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(target)
    try:
        ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
    except Exception as exc:
        # Some ORT builds reject an otherwise valid QDQ graph when their optimizer
        # creates an internal duplicate fused-node name. Keep the checked graph.
        if "same node name" not in str(exc):
            raise
        shutil.copy2(source, target)


def _remove_unused_initializers(model: onnx.ModelProto) -> int:
    used = {name for node in model.graph.node for name in node.input}
    kept = [tensor for tensor in model.graph.initializer if tensor.name in used]
    removed = len(model.graph.initializer) - len(kept)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    return removed


def _deduplicate_dequantize_nodes(model: onnx.ModelProto) -> int:
    values = _constant_values(model)
    graph_outputs = {output.name for output in model.graph.output}
    canonical: dict[tuple[object, ...], str] = {}
    replacements: dict[str, str] = {}
    kept = []

    def tensor_key(name: str) -> tuple[object, ...]:
        value = np.asarray(values[name])
        return value.dtype.str, tuple(value.shape), value.tobytes()

    for node in model.graph.node:
        if (
            node.op_type != "DequantizeLinear"
            or node.output[0] in graph_outputs
            or any(name not in values for name in node.input[1:])
        ):
            kept.append(node)
            continue
        key = (
            node.input[0],
            tuple(tensor_key(name) for name in node.input[1:]),
            tuple(attr.SerializeToString() for attr in node.attribute),
        )
        existing_output = canonical.get(key)
        if existing_output is None:
            canonical[key] = node.output[0]
            kept.append(node)
        else:
            replacements[node.output[0]] = existing_output

    if not replacements:
        return 0
    for node in kept:
        for index, name in enumerate(node.input):
            while name in replacements:
                name = replacements[name]
            node.input[index] = name
    del model.graph.node[:]
    model.graph.node.extend(kept)
    return len(replacements)


def _validate_st_qdq_axes(model: onnx.ModelProto) -> None:
    values = _constant_values(model)
    invalid = []
    for node in model.graph.node:
        if node.op_type not in {"QuantizeLinear", "DequantizeLinear"}:
            continue
        scale = values.get(node.input[1]) if len(node.input) > 1 else None
        axis_attr = next((attr for attr in node.attribute if attr.name == "axis"), None)
        if scale is not None and scale.size == 1 and axis_attr is not None and axis_attr.i != 0:
            invalid.append(node.name or node.output[0])
    if invalid:
        raise ValueError(f"ST-incompatible scalar QDQ axis on nodes: {invalid[:5]}")


def _compare_outputs(
    source: Path,
    target: Path,
    input_shape: tuple[int, ...],
) -> tuple[float, int, float]:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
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
    explicit_zero_points = _add_explicit_qdq_zero_points(model)
    onnx.checker.check_model(model)
    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=str(target.parent)) as temp_dir:
        normalized_path = Path(temp_dir) / "normalized.onnx"
        onnx.save(model, str(normalized_path))
        _optimize_basic(normalized_path, target)

        optimized = onnx.load(str(target))
        canonicalized += canonicalize_per_tensor_qdq(optimized)
        explicit_zero_points += _add_explicit_qdq_zero_points(optimized)
        deduplicated_dq = _deduplicate_dequantize_nodes(optimized)
        removed_unused = _remove_unused_initializers(optimized)
        _validate_st_qdq_axes(optimized)
        onnx.checker.check_model(optimized)
        onnx.save(optimized, str(target))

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
    _validate_st_qdq_axes(cleaned)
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
        "explicit_zero_points": explicit_zero_points,
        "deduplicated_dq_nodes": deduplicated_dq,
        "removed_unused_initializers": removed_unused,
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
    print(f"Added explicit zero-points: {result['explicit_zero_points']}")
    print(f"Deduplicated DQ nodes: {result['deduplicated_dq_nodes']}")
    print(f"Removed unused initializers: {result['removed_unused_initializers']}")
    print(f"Max cleanup error: {result['max_abs_error']:.8g}")
    print(
        "Cleanup decision check: "
        f"argmax_mismatches={result['argmax_mismatches']} "
        f"max_reg_error={result['max_reg_error']:.8g}"
    )
    print(f"Ops: {result['op_counts']}")


if __name__ == "__main__":
    main()
