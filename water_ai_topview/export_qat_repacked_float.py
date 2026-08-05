from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import onnx
import torch
import torch.nn as nn
from torch.ao.quantization import FakeQuantize

import train_qat_v3_w05_origline_plus_newdata as qat


ROOT = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def replace_fake_quant_with_identity(module: nn.Module) -> int:
    replaced = 0
    for name, child in list(module._modules.items()):
        if child is None:
            continue
        if isinstance(child, FakeQuantize):
            module._modules[name] = nn.Identity()
            replaced += 1
        else:
            replaced += replace_fake_quant_with_identity(child)
    return replaced


def main() -> None:
    parser = argparse.ArgumentParser(description="Export learned QAT weights as a clean float ONNX for ESP-DL packaging.")
    parser.add_argument(
        "--init-ckpt",
        type=Path,
        default=ROOT / "workspace" / "best_v3_w05_p4_fixed_roi_28_18_float.pth",
    )
    parser.add_argument(
        "--qat-ckpt",
        type=Path,
        default=ROOT / "workspace" / "best_v3_w05_p4_fixed_roi_28_18_qat_v2.pth",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "workspace" / "v3_w05_p4_fixed_roi_28_18_qat_v2_repacked_float.onnx",
    )
    args = parser.parse_args()

    payload = torch.load(args.qat_ckpt, map_location="cpu")
    if not isinstance(payload, dict) or not isinstance(payload.get("model_state_dict"), dict):
        raise RuntimeError(f"Missing model_state_dict in {args.qat_ckpt}")

    model = qat.build_qat_student(args.init_ckpt).cpu()
    qat.load_qat_state_forgiving(model, payload["model_state_dict"])
    qat.apply_export_freeze(model)
    model = copy.deepcopy(model)
    folded = qat.replace_qat_conv_bn_for_export(model)
    fake_quant_replaced = replace_fake_quant_with_identity(model)
    model.eval()
    if folded != 34:
        raise RuntimeError(f"Expected 34 folded Conv-BN modules, got {folded}")
    if fake_quant_replaced < 40:
        raise RuntimeError(f"Expected at least 40 FakeQuant replacements, got {fake_quant_replaced}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        torch.zeros((1, 1, 224, 224), dtype=torch.float32),
        str(args.output),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits", "reg"],
        dynamic_axes=None,
    )
    graph = onnx.load(args.output)
    onnx.checker.check_model(graph)
    op_types = sorted({node.op_type for node in graph.graph.node})
    if "QuantizeLinear" in op_types or "DequantizeLinear" in op_types or "BatchNormalization" in op_types:
        raise RuntimeError(f"Unexpected operators in repacked float graph: {op_types}")

    manifest = {
        "init_ckpt": str(args.init_ckpt.resolve()),
        "qat_ckpt": str(args.qat_ckpt.resolve()),
        "qat_epoch": int(payload.get("epoch", 0)),
        "output": str(args.output.resolve()),
        "output_sha256": sha256_file(args.output),
        "folded_conv_bn": folded,
        "fake_quant_replaced": fake_quant_replaced,
        "op_types": op_types,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
