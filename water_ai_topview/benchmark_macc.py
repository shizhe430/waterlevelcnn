# -*- coding: utf-8 -*-
"""测量并对比各学生模型的 MACC 和参数量。

输出对比表，辅助选择 MCU 部署模型。MACC（multiply-accumulate operations）
是 MCU 推理时间的主要驱动因素之一（另一个是内存/调度开销，需在 ST 工具链实测）。

依赖：pip install thop

用法
----
  python benchmark_macc.py
  python benchmark_macc.py --width-mult-v3 0.5 --width-mult-fd 0.25
"""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn


IMG_SIZE = 224
NUM_CLASSES = 5


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_macc(model: nn.Module, input_shape=(1, 1, IMG_SIZE, IMG_SIZE)):
    """用 thop 统计 MACC。若 thop 未安装则回退到手动估计。"""
    try:
        from thop import profile
        dummy = torch.randn(*input_shape)
        macs, _ = profile(model, inputs=(dummy,), verbose=False)
        # thop 返回的是 MACs（multiply-accumulate），即 MACC
        return int(macs)
    except ImportError:
        return _estimate_macc_fallback(model, input_shape)


def _estimate_macc_fallback(model: nn.Module, input_shape) -> int:
    """无 thop 时的粗略估计：遍历 Conv2d/Linear，按 kernel 面积×通道计算。"""
    total = 0
    hooks = []
    layer_inputs = {}

    def hook_fn(module, inp, out, name=""):
        if isinstance(module, nn.Conv2d):
            x = inp[0]
            oh, ow = out.shape[-2], out.shape[-1]
            kh, kw = module.kernel_size
            in_ch = module.in_channels // module.groups
            out_ch = module.out_channels
            total_macc = oh * ow * kh * kw * in_ch * out_ch
            layer_inputs[name] = total_macc
        elif isinstance(module, nn.Linear):
            layer_inputs[name] = module.in_features * module.out_features

    handles = []
    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            h = m.register_forward_hook(lambda mod, inp, out, n=name: hook_fn(mod, inp, out, n))
            handles.append(h)
    with torch.no_grad():
        dummy = torch.randn(*input_shape)
        model(dummy)
    for h in handles:
        h.remove()
    return sum(layer_inputs.values())


def count_struct(model: nn.Module) -> dict:
    """统计结构指标：层数、DW数、SE数、残差等。"""
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    dw_convs = [m for m in convs if m.groups == m.in_channels and m.in_channels > 1]
    se = [m for m in model.modules() if "SqueezeExcitation" in type(m).__name__]
    relu6 = [m for m in model.modules() if isinstance(m, nn.ReLU6)]
    hardswish = [m for m in model.modules() if isinstance(m, nn.Hardswish)]
    return {
        "conv_layers": len(convs),
        "dw_convs": len(dw_convs),
        "se_blocks": len(se),
        "relu6": len(relu6),
        "hardswish": len(hardswish),
    }


def benchmark_model(name: str, model: nn.Module, width_mult: float, extra_note: str = ""):
    model.eval()
    params = count_params(model)
    macc = count_macc(model)
    struct = count_struct(model)
    return {
        "name": name,
        "width_mult": width_mult,
        "params": params,
        "macc": macc,
        "note": extra_note,
        **struct,
    }


def format_table(rows: list[dict]) -> str:
    headers = ["Model", "WM", "Params", "MACC", "Conv", "DW", "SE", "ReLU6", "Note"]
    lines = []
    lines.append(f"{headers[0]:<24} {headers[1]:<5} {headers[2]:<12} {headers[3]:<14} "
                 f"{headers[4]:<6} {headers[5]:<5} {headers[6]:<5} {headers[7]:<7} {headers[8]}")
    lines.append("-" * 100)
    for r in rows:
        params_s = f"{r['params']:,}"
        macc_s = f"{r['macc']:,}"
        lines.append(f"{r['name']:<24} {r['width_mult']:<5.2f} {params_s:<12} {macc_s:<14} "
                     f"{r['conv_layers']:<6} {r['dw_convs']:<5} {r['se_blocks']:<5} "
                     f"{r['relu6']:<7} {r['note']}")
    return "\n".join(lines)


def estimate_latency_note(rows: list[dict]) -> str:
    """基于已知基线估算推理时间。"""
    lines = ["", "Latency estimate (linear scaling from V3-Small w=1.0 baseline 168ms INT8):"]
    lines.append("  NOTE: 线性比例仅作参考。MCU 实际时间取决于层数/SE/激活/DW-PW切换。")
    baseline_macc = None
    baseline_ms = 168.0
    for r in rows:
        if "V3-Small w=1.0" in r["name"]:
            baseline_macc = r["macc"]
            break
    if baseline_macc is None:
        return "\n".join(lines) + "\n  (基线 V3-Small w=1.0 不在列表，无法估算)"
    for r in rows:
        ratio = r["macc"] / baseline_macc if baseline_macc else 0
        est_ms = ratio * baseline_ms
        lines.append(f"  {r['name']:<24} ~{est_ms:6.0f}ms (MACC ratio={ratio:.2f})")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Benchmark student model MACC/params.")
    parser.add_argument("--width-mult-v3", type=float, default=0.5)
    parser.add_argument("--width-mult-fd", type=float, default=0.25)
    parser.add_argument("--width-mult-cnn", type=float, default=1.0)
    args = parser.parse_args()

    rows = []

    # 基线：V3-Small w=1.0（含 SE + Hardswish，原部署模型）
    try:
        from torchvision import models
        import torch.nn as nn
        # 用 train_v3_full 的 FullV3Student 作为基线参考（如果可导入）
        from train_v3_full import FullV3Student
        base = FullV3Student(num_classes=NUM_CLASSES, width_mult=1.0).eval()
        rows.append(benchmark_model("V3-Small w=1.0 (baseline)", base, 1.0,
                                    "原部署, 168ms INT8"))
    except Exception as e:
        print(f"[skip baseline] {e}")

    # 策略 D：V3-Small + ReLU6 + w=0.5
    try:
        from train_distill_v3_w05_relu6 import V3SmallReLU6Student
        wm = args.width_mult_v3
        m = V3SmallReLU6Student(num_classes=NUM_CLASSES, width_mult=wm).eval()
        rows.append(benchmark_model("V3-Small ReLU6 (策略D)", m, wm,
                                    "ReLU6, SE训练保留"))
    except Exception as e:
        print(f"[skip D] {e}")

    # 策略 D 变体：禁用 SE 后的纯结构指标（仅统计，不计入 ONNX 导出）
    try:
        from train_distill_v3_w05_relu6 import V3SmallReLU6Student
        from export_student import disable_se
        wm = args.width_mult_v3
        m = V3SmallReLU6Student(num_classes=NUM_CLASSES, width_mult=wm).eval()
        disable_se(m)
        rows.append(benchmark_model("V3-Small ReLU6 NoSE (策略D)", m, wm,
                                    "ReLU6 + SE禁用（导出态）"))
    except Exception as e:
        print(f"[skip D-NoSE] {e}")

    # 策略 C：FD-MobileNet
    try:
        from train_fd_mobilenet import FDMobileNet
        wm = args.width_mult_fd
        m = FDMobileNet(num_classes=NUM_CLASSES, width_mult=wm).eval()
        rows.append(benchmark_model("FD-MobileNet (策略C)", m, wm,
                                    "无SE, 无残差, DW+PW"))
    except Exception as e:
        print(f"[skip C] {e}")

    # 策略 B：SimpleCNN
    try:
        from train_simple_cnn import SimpleCNN
        wm = args.width_mult_cnn
        m = SimpleCNN(num_classes=NUM_CLASSES, width_mult=wm).eval()
        rows.append(benchmark_model("SimpleCNN (策略B)", m, wm,
                                    "无SE, 无DW, 标准conv"))
    except Exception as e:
        print(f"[skip B] {e}")

    print("\n" + format_table(rows))
    print(estimate_latency_note(rows))


if __name__ == "__main__":
    main()
