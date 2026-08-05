from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from esp_ppq.api import espdl_quantize_onnx
from esp_ppq.core import QuantizationProperty, QuantizationStates
from esp_ppq.executor import TorchExecutor
from esp_ppq.IR import QuantableOperation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from convert_to_espdl import CalibrationDataset, collate_batch


DEFAULT_FLOAT_ONNX = ROOT / "workspace" / "v3_w05_origline_plus_newdata_qat_repacked_float.onnx"
DEFAULT_QAT_ONNX = ROOT / "workspace" / "v3_w05_origline_plus_newdata_qat_st_pure_int8.onnx"
DEFAULT_CALIB = ROOT / "workspace" / "calib_500_weighted_plus_hardset.npz"
DEFAULT_OUT_DIR = ROOT / "workspace" / "espdl_p4"
DEFAULT_MODEL_NAME = "waterlevel_v3_preserve_qat_scales"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export ESP-DL while preserving QAT activation scales where possible.")
    parser.add_argument("--float-onnx", type=Path, default=DEFAULT_FLOAT_ONNX)
    parser.add_argument("--qat-onnx", type=Path, default=DEFAULT_QAT_ONNX)
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    parser.add_argument("--calib-key", default="input")
    parser.add_argument("--calib-steps", type=int, default=500)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--target", default="esp32p4")
    parser.add_argument("--num-bits", type=int, default=8)
    parser.add_argument(
        "--scale-mode",
        choices=("raw", "pow2-nearest", "pow2-floor", "pow2-ceil"),
        default="raw",
        help="How to project QAT activation scales before writing them into PPQ config.",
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
    parser.add_argument(
        "--export-test-values",
        action="store_true",
        help="Embed one input/output pair into .espdl so ESP-DL Model::test() can verify board-side runtime.",
    )
    parser.add_argument(
        "--intermediate-test-limit",
        type=int,
        default=0,
        help="Also embed the first N mapped activation outputs for layer-by-layer board diagnostics.",
    )
    return parser.parse_args()


def initializer_map(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    return {init.name: onnx.numpy_helper.to_array(init) for init in model.graph.initializer}


def project_scale(scale: float, mode: str) -> float:
    if scale <= 0:
        raise ValueError(f"invalid scale: {scale}")
    if mode == "raw":
        return scale
    log2_scale = float(np.log2(scale))
    if mode == "pow2-nearest":
        exponent = int(np.round(log2_scale))
    elif mode == "pow2-floor":
        exponent = int(np.floor(log2_scale))
    elif mode == "pow2-ceil":
        exponent = int(np.ceil(log2_scale))
    else:
        raise ValueError(f"unsupported scale mode: {mode}")
    return float(np.power(2.0, exponent))


def project_scale_array(scale: np.ndarray, mode: str) -> np.ndarray:
    scale = np.asarray(scale, dtype=np.float32)
    if np.any(scale <= 0):
        raise ValueError("invalid non-positive scale in array")
    if mode == "raw":
        return scale
    log2_scale = np.log2(scale)
    if mode == "pow2-nearest":
        exponent = np.round(log2_scale)
    elif mode == "pow2-floor":
        exponent = np.floor(log2_scale)
    elif mode == "pow2-ceil":
        exponent = np.ceil(log2_scale)
    else:
        raise ValueError(f"unsupported scale mode: {mode}")
    return np.power(2.0, exponent).astype(np.float32)


def extract_qat_output_scales(
    qat_onnx: Path,
) -> tuple[
    dict[str, tuple[float, int]],
    dict[str, float | int],
    dict[str, tuple[np.ndarray, np.ndarray]],
]:
    model = onnx.load(str(qat_onnx))
    inits = initializer_map(model)
    producer: dict[str, onnx.NodeProto] = {}
    for node in model.graph.node:
        for output in node.output:
            producer[output] = node

    op_output_scales: dict[str, tuple[float, int]] = {}
    op_weight_scales: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    input_scale: float | None = None
    input_zp: int | None = None
    for node in model.graph.node:
        if node.op_type not in {"Conv", "Gemm"} or len(node.input) < 2:
            continue
        weight_source = producer.get(node.input[1])
        if weight_source is None or weight_source.op_type != "DequantizeLinear" or len(weight_source.input) < 3:
            continue
        scale_arr = inits.get(weight_source.input[1])
        zp_arr = inits.get(weight_source.input[2])
        if scale_arr is not None and zp_arr is not None:
            op_weight_scales[node.name] = (np.asarray(scale_arr), np.asarray(zp_arr))

    for node in model.graph.node:
        if node.op_type != "QuantizeLinear" or len(node.input) < 3:
            continue
        source_name, scale_name, zp_name = node.input[:3]
        scale_arr = inits.get(scale_name)
        zp_arr = inits.get(zp_name)
        if scale_arr is None or zp_arr is None:
            continue

        scale = float(np.asarray(scale_arr).reshape(-1)[0])
        zp = int(np.asarray(zp_arr).reshape(-1)[0])
        source = producer.get(source_name)
        if source is None and source_name == "input":
            input_scale = scale
            input_zp = zp
            continue
        if source is None:
            continue
        if source.op_type in {
            "Conv",
            "Gemm",
            "Add",
            "Relu",
            "Clip",
            "GlobalAveragePool",
            "Flatten",
            "Sigmoid",
            "Squeeze",
        }:
            op_output_scales[source.name] = (scale, zp)

    metadata = {
        "input_scale": input_scale,
        "input_zero_point": input_zp,
        "mapped_output_scales": len(op_output_scales),
        "mapped_weight_scales": len(op_weight_scales),
    }
    return op_output_scales, metadata, op_weight_scales


def overwrite_output_tqcs(
    graph,
    op_scales: dict[str, tuple[float, int]],
    *,
    scale_mode: str,
    include_dominated: bool,
    force_zero_offset: bool,
) -> dict[str, int]:
    stats = {
        "matched_ops": 0,
        "updated_outputs": 0,
        "updated_dominated": 0,
        "skipped_dominated": 0,
        "missing_ops": 0,
    }
    updated_targets: set[int] = set()
    for op_name, (scale, zero_point) in op_scales.items():
        op = graph.operations.get(op_name)
        if op is None:
            stats["missing_ops"] += 1
            continue
        if not isinstance(op, QuantableOperation) or not op.output_quant_config:
            continue
        stats["matched_ops"] += 1
        cfg = op.output_quant_config[0]
        target_cfg = cfg.dominated_by if include_dominated and cfg.dominated_by is not cfg else cfg
        if not include_dominated and target_cfg is not cfg:
            stats["skipped_dominated"] += 1
            continue
        target_id = id(target_cfg)
        if target_id in updated_targets:
            continue
        updated_targets.add(target_id)

        target_scale = project_scale(scale, scale_mode)
        target_offset = 0 if force_zero_offset else zero_point
        target_cfg.state = QuantizationStates.INITIAL
        target_cfg.scale = torch.tensor(target_scale, dtype=torch.float32)
        target_cfg.offset = torch.tensor(target_offset, dtype=torch.float32)
        target_cfg.state = QuantizationStates.ACTIVATED
        stats["updated_outputs"] += 1
        if include_dominated and cfg.dominated_by is not cfg:
            stats["updated_dominated"] += 1
    return stats


def overwrite_weight_tqcs(
    graph,
    weight_scales: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    scale_mode: str,
    force_zero_offset: bool,
) -> dict[str, int]:
    stats = {"matched_ops": 0, "updated_weights": 0, "missing_ops": 0}
    for op_name, (scale, zero_point) in weight_scales.items():
        op = graph.operations.get(op_name)
        if op is None:
            stats["missing_ops"] += 1
            continue
        if not isinstance(op, QuantableOperation) or len(op.input_quant_config) < 2:
            continue
        cfg = op.input_quant_config[1]
        if cfg.dominated_by is not cfg:
            cfg = cfg.dominated_by
        if cfg is None:
            continue

        target_scale = project_scale_array(scale, scale_mode)
        target_offset = np.zeros_like(zero_point) if force_zero_offset else np.asarray(zero_point)
        cfg.state = QuantizationStates.INITIAL
        cfg.scale = torch.tensor(target_scale, dtype=torch.float32)
        cfg.offset = torch.tensor(target_offset, dtype=torch.float32)
        cfg.state = QuantizationStates.ACTIVATED
        stats["matched_ops"] += 1
        stats["updated_weights"] += 1
    return stats


def recompute_bias_tqcs(graph) -> dict[str, int]:
    stats = {"matched_ops": 0, "updated_biases": 0}
    for op in graph.operations.values():
        if not isinstance(op, QuantableOperation) or op.type not in {"Conv", "Gemm"}:
            continue
        if len(op.inputs) < 3 or len(op.input_quant_config) < 3:
            continue
        activation_cfg = op.input_quant_config[0]
        weight_cfg = op.input_quant_config[1]
        bias_cfg = op.input_quant_config[2]
        activation_cfg = (
            activation_cfg.dominated_by
            if activation_cfg.dominated_by is not activation_cfg
            else activation_cfg
        )
        weight_cfg = weight_cfg.dominated_by if weight_cfg.dominated_by is not weight_cfg else weight_cfg
        if activation_cfg.scale is None or weight_cfg.scale is None:
            continue
        stats["matched_ops"] += 1
        bias_scale = activation_cfg.scale.detach().clone() * weight_cfg.scale.detach().clone()
        bias_cfg.state = QuantizationStates.INITIAL
        bias_cfg.scale = bias_scale.to(dtype=torch.float32)
        bias_cfg.offset = torch.zeros_like(bias_scale, dtype=torch.float32)
        bias_cfg.state = QuantizationStates.PASSIVE
        stats["updated_biases"] += 1
    return stats


def overwrite_input_tqcs(
    graph,
    input_name: str,
    scale: float,
    zero_point: int,
    *,
    scale_mode: str,
    force_zero_offset: bool,
) -> dict[str, int]:
    stats = {"matched_configs": 0, "updated_configs": 0}
    updated_targets: set[int] = set()
    for op in graph.operations.values():
        if not isinstance(op, QuantableOperation):
            continue
        for cfg, var in op.config_with_variable:
            if var is None or var.name != input_name:
                continue
            stats["matched_configs"] += 1
            target_cfg = cfg.dominated_by if cfg.dominated_by is not cfg else cfg
            target_id = id(target_cfg)
            if target_id in updated_targets:
                continue
            updated_targets.add(target_id)
            target_cfg.state = QuantizationStates.INITIAL
            target_cfg.scale = torch.tensor(project_scale(scale, scale_mode), dtype=torch.float32)
            target_cfg.offset = torch.tensor(
                0 if force_zero_offset else zero_point,
                dtype=torch.float32,
            )
            target_cfg.state = QuantizationStates.ACTIVATED
            stats["updated_configs"] += 1
    return stats


def audit_quantization_configs(graph) -> dict[str, int]:
    stats = {
        "unique_active_configs": 0,
        "nonzero_offsets": 0,
        "non_power_of_two_scales": 0,
        "asymmetric_policies": 0,
        "non_power_of_two_policies": 0,
    }
    seen: set[int] = set()
    for op in graph.operations.values():
        if not isinstance(op, QuantableOperation):
            continue
        for cfg, _ in op.config_with_variable:
            target_cfg = cfg.dominated_by if cfg.dominated_by is not cfg else cfg
            target_id = id(target_cfg)
            if target_id in seen or target_cfg.state == QuantizationStates.FP32:
                continue
            seen.add(target_id)
            if target_cfg.scale is None or target_cfg.offset is None:
                continue
            stats["unique_active_configs"] += 1
            scale = target_cfg.scale.detach().cpu().numpy().astype(np.float64)
            offset = target_cfg.offset.detach().cpu().numpy()
            if np.any(offset != 0):
                stats["nonzero_offsets"] += 1
            if np.any(scale <= 0) or not np.allclose(
                np.log2(scale), np.round(np.log2(scale)), atol=1e-6
            ):
                stats["non_power_of_two_scales"] += 1
            if target_cfg.policy.has_property(QuantizationProperty.ASYMMETRICAL):
                stats["asymmetric_policies"] += 1
            if not target_cfg.policy.has_property(QuantizationProperty.POWER_OF_2):
                stats["non_power_of_two_policies"] += 1

    failures = sum(
        stats[key]
        for key in (
            "nonzero_offsets",
            "non_power_of_two_scales",
            "asymmetric_policies",
            "non_power_of_two_policies",
        )
    )
    if failures:
        raise RuntimeError(f"ESP-DL quantization audit failed: {stats}")
    return stats


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    work_onnx = args.out_dir / f"{args.model_name}_source_copy.onnx"
    shutil.copy2(args.float_onnx, work_onnx)

    dataset = CalibrationDataset(args.calib, args.calib_key, args.calib_steps)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_batch)
    calib_steps = min(args.calib_steps, len(dataset))
    espdl_path = args.out_dir / f"{args.model_name}.espdl"

    op_scales, scale_metadata, weight_scales = extract_qat_output_scales(args.qat_onnx)
    graph = espdl_quantize_onnx(
        onnx_import_file=str(work_onnx),
        espdl_export_file=str(espdl_path),
        calib_dataloader=dataloader,
        calib_steps=calib_steps,
        input_shape=[1, 1, 224, 224],
        inputs=[torch.zeros((1, 1, 224, 224), dtype=torch.float32)],
        target=args.target,
        num_of_bits=args.num_bits,
        collate_fn=collate_batch,
        device="cpu",
        error_report=False,
        skip_export=True,
        export_config=False,
        export_test_values=False,
    )
    overwrite_stats = overwrite_output_tqcs(
        graph,
        op_scales,
        scale_mode=args.scale_mode,
        include_dominated=args.include_dominated,
        force_zero_offset=args.force_zero_offset,
    )
    input_names = list(graph.inputs)
    if len(input_names) != 1:
        raise RuntimeError(f"Expected one graph input, got {input_names}")
    input_scale = scale_metadata.get("input_scale")
    input_zero_point = scale_metadata.get("input_zero_point")
    if input_scale is None or input_zero_point is None:
        raise RuntimeError("QAT ONNX does not expose input quantization parameters")
    input_overwrite_stats = overwrite_input_tqcs(
        graph,
        input_names[0],
        float(input_scale),
        int(input_zero_point),
        scale_mode=args.scale_mode,
        force_zero_offset=args.force_zero_offset,
    )
    weight_overwrite_stats = {"matched_ops": 0, "updated_weights": 0, "missing_ops": 0}
    if args.include_weight_qat:
        weight_overwrite_stats = overwrite_weight_tqcs(
            graph,
            weight_scales,
            scale_mode=args.scale_mode,
            force_zero_offset=args.force_zero_offset,
        )
    bias_recompute_stats = recompute_bias_tqcs(graph)

    quantization_audit = audit_quantization_configs(graph)

    # Sanity check executor can run after TQC override before exporting.
    executor = TorchExecutor(graph=graph, device="cpu")
    executor.forward(inputs=[torch.zeros((1, 1, 224, 224), dtype=torch.float32)])

    import esp_ppq.lib as PFL
    from esp_ppq.api.espdl_interface import generate_test_value
    from esp_ppq.api.espdl_interface import get_target_platform

    values_for_test = None
    if args.export_test_values:
        test_output_names: list[str] = []
        if args.intermediate_test_limit > 0:
            for op_name in op_scales:
                op = graph.operations.get(op_name)
                if op is None or not op.outputs:
                    continue
                output_name = op.outputs[0].name
                if output_name not in test_output_names:
                    test_output_names.append(output_name)
                if len(test_output_names) >= args.intermediate_test_limit:
                    break
        for output_name in ("logits", "reg"):
            if output_name not in test_output_names:
                test_output_names.append(output_name)
        values_for_test = generate_test_value(
            graph,
            "cpu",
            [torch.zeros((1, 1, 224, 224), dtype=torch.float32)],
            test_output_names,
        )

    PFL.Exporter(platform=get_target_platform(args.target, args.num_bits)).export(
        file_path=str(espdl_path),
        graph=graph,
        values_for_test=values_for_test,
        export_config=True,
    )

    manifest = {
        "route": "ppq_quantize_then_overwrite_output_tqc_from_qat_qdq",
        "float_onnx": str(args.float_onnx),
        "qat_onnx": str(args.qat_onnx),
        "calib": str(args.calib),
        "calib_steps": calib_steps,
        "scale_mode": args.scale_mode,
        "include_dominated": args.include_dominated,
        "force_zero_offset": args.force_zero_offset,
        "include_weight_qat": args.include_weight_qat,
        "export_test_values": args.export_test_values,
        "intermediate_test_limit": args.intermediate_test_limit,
        "espdl": str(espdl_path),
        "scale_metadata": scale_metadata,
        "overwrite_stats": overwrite_stats,
        "input_overwrite_stats": input_overwrite_stats,
        "weight_overwrite_stats": weight_overwrite_stats,
        "bias_recompute_stats": bias_recompute_stats,
        "quantization_audit": quantization_audit,
    }
    manifest_path = args.out_dir / f"{args.model_name}_conversion_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
