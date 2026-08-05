from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dequantize_initializer(
    node: onnx.NodeProto,
    initializers: dict[str, np.ndarray],
) -> np.ndarray:
    if node.op_type != "DequantizeLinear" or len(node.input) < 2:
        raise ValueError(f"Expected DequantizeLinear, got {node.op_type}")
    quantized = np.asarray(initializers[node.input[0]])
    scale = np.asarray(initializers[node.input[1]], dtype=np.float32)
    if len(node.input) >= 3:
        zero_point = np.asarray(initializers[node.input[2]])
    else:
        zero_point = np.zeros(scale.shape, dtype=quantized.dtype)

    axis_attr = next((attr for attr in node.attribute if attr.name == "axis"), None)
    axis = int(axis_attr.i) if axis_attr is not None else 1
    if scale.ndim == 1 and scale.size > 1:
        shape = [1] * quantized.ndim
        shape[axis] = scale.size
        scale = scale.reshape(shape)
        zero_point = zero_point.reshape(shape)
    return (quantized.astype(np.float32) - zero_point.astype(np.float32)) * scale


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write QDQ-quantized Conv/Gemm parameters into a clean float ONNX skeleton."
    )
    parser.add_argument(
        "--float-onnx",
        type=Path,
        default=ROOT / "workspace" / "v3_w05_p4_fixed_roi_28_18_qat_v2_repacked_float.onnx",
    )
    parser.add_argument(
        "--qdq-onnx",
        type=Path,
        default=ROOT / "workspace" / "v3_w05_p4_fixed_roi_28_18_qat_v2_pure_int8.onnx",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "workspace" / "v3_w05_p4_fixed_roi_28_18_qat_v2_qdq_params_float.onnx",
    )
    args = parser.parse_args()

    float_model = onnx.load(args.float_onnx)
    qdq_model = onnx.load(args.qdq_onnx)
    float_nodes = {node.name: node for node in float_model.graph.node}
    qdq_producers = {output: node for node in qdq_model.graph.node for output in node.output}
    qdq_initializers = {
        tensor.name: numpy_helper.to_array(tensor) for tensor in qdq_model.graph.initializer
    }
    float_initializers = {tensor.name: tensor for tensor in float_model.graph.initializer}

    layer_count = 0
    parameter_count = 0
    for qdq_node in qdq_model.graph.node:
        if qdq_node.op_type not in {"Conv", "Gemm"}:
            continue
        float_node = float_nodes.get(qdq_node.name)
        if float_node is None or float_node.op_type != qdq_node.op_type:
            raise RuntimeError(f"Missing float operation for {qdq_node.name}")
        if len(qdq_node.input) != len(float_node.input):
            raise RuntimeError(f"Input count mismatch for {qdq_node.name}")

        for input_index in (1, 2):
            qdq_source = qdq_producers.get(qdq_node.input[input_index])
            if qdq_source is None or qdq_source.op_type != "DequantizeLinear":
                raise RuntimeError(
                    f"Input {input_index} of {qdq_node.name} is not QDQ-encoded"
                )
            value = dequantize_initializer(qdq_source, qdq_initializers).astype(np.float32)
            float_name = float_node.input[input_index]
            old_tensor = float_initializers.get(float_name)
            if old_tensor is None:
                raise RuntimeError(f"Missing float initializer {float_name}")
            old_value = numpy_helper.to_array(old_tensor)
            if value.shape != old_value.shape:
                raise RuntimeError(
                    f"Shape mismatch for {float_name}: QDQ {value.shape}, float {old_value.shape}"
                )
            old_tensor.CopyFrom(numpy_helper.from_array(value, name=float_name))
            parameter_count += 1
        layer_count += 1

    if layer_count != 37 or parameter_count != 74:
        raise RuntimeError(
            f"Expected 37 layers and 74 parameters, got {layer_count} and {parameter_count}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.checker.check_model(float_model)
    onnx.save(float_model, args.output)
    manifest = {
        "float_onnx": str(args.float_onnx.resolve()),
        "qdq_onnx": str(args.qdq_onnx.resolve()),
        "output": str(args.output.resolve()),
        "output_sha256": sha256_file(args.output),
        "layers_repacked": layer_count,
        "parameters_repacked": parameter_count,
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
