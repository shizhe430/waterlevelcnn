"""Fold quantization-redundant ReLU/ReLU6 nodes in an ST QAT QDQ graph."""

from __future__ import annotations

import argparse
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from clean_qat_qdq_for_st import clean_qat_qdq_for_st


def constant_values(model: onnx.ModelProto) -> dict[str, np.ndarray]:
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


def fold_redundant_activations(model: onnx.ModelProto) -> Counter[str]:
    values = constant_values(model)
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in model.graph.node:
        for input_name in node.input:
            consumers.setdefault(input_name, []).append(node)

    folded: Counter[str] = Counter()
    kept_nodes = []
    for node in model.graph.node:
        if node.op_type not in {"Relu", "Clip"}:
            kept_nodes.append(node)
            continue

        users = consumers.get(node.output[0], [])
        if len(users) != 1 or users[0].op_type != "QuantizeLinear":
            raise RuntimeError(
                f"Activation {node.name or node.output[0]} is not directly followed by one QuantizeLinear"
            )
        quantizer = users[0]
        scale = np.asarray(values[quantizer.input[1]])
        zero_point = np.asarray(values[quantizer.input[2]])
        if scale.size != 1 or zero_point.size != 1 or int(zero_point.item()) != -128:
            raise RuntimeError(
                f"Activation {node.name or node.output[0]} does not use signed nonnegative QDQ"
            )

        if node.op_type == "Clip":
            if len(node.input) < 3:
                raise RuntimeError(f"Clip bounds are missing at {node.name or node.output[0]}")
            clip_min = float(np.asarray(values[node.input[1]]).item())
            clip_max = float(np.asarray(values[node.input[2]]).item())
            quant_min = 0.0
            quant_max = float(scale.item()) * 255.0
            if abs(clip_min) > 1e-7 or quant_min < clip_min or quant_max > clip_max + 1e-5:
                raise RuntimeError(
                    f"Q saturation does not cover Clip bounds at {node.name}: "
                    f"clip=({clip_min},{clip_max}) quant=({quant_min},{quant_max})"
                )

        quantizer.input[0] = node.input[0]
        folded[node.op_type] += 1

    del model.graph.node[:]
    model.graph.node.extend(kept_nodes)
    return folded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("workspace/v3_w05_origline_plus_newdata_qat_st_compatible.onnx"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("workspace/v3_w05_origline_plus_newdata_qat_st_pure_int8.onnx"),
    )
    args = parser.parse_args()

    model = onnx.load(str(args.input))
    folded = fold_redundant_activations(model)
    if folded != Counter({"Clip": 19, "Relu": 5}):
        raise RuntimeError(f"Unexpected activation fold count: {dict(folded)}")
    onnx.checker.check_model(model)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(args.output.parent)) as temp_dir:
        folded_path = Path(temp_dir) / "activation_folded.onnx"
        onnx.save(model, str(folded_path))
        result = clean_qat_qdq_for_st(folded_path, args.output)

    cleaned = onnx.load(str(args.output))
    op_counts = Counter(node.op_type for node in cleaned.graph.node)
    if op_counts["Clip"] or op_counts["Relu"]:
        raise RuntimeError(f"Folded graph still has activation nodes: {dict(op_counts)}")
    print(f"Folded activations: {dict(folded)}")
    print(f"Max cleanup output error: {result['max_abs_error']:.8g}")
    print(f"ST pure-INT8 candidate: {args.output.resolve()}")
    print(f"ONNX ops: {dict(sorted(op_counts.items()))}")


if __name__ == "__main__":
    main()
