# -*- coding: utf-8 -*-
"""
导出用于 ST Edge AI / ST.AI 量化的 NPZ 数据集。

默认从 processed_dataset_train 或 processed_dataset_val 读取 .npy，
将样本打包为一个或多个 .npz 文件，便于 ST Edge AI 做校准/量化。
当前输入尺寸默认与预处理/训练保持一致（当前为 224x224）。

输出格式：
- 输入键名：默认 `input`，可通过 --input_name 修改
- input: float32，默认形状 [N, 1, 224, 224]（NCHW，需与 ONNX 输入保持一致）
- y: int64，形状 [N]（可选，便于回溯样本类别）
- classes: int64，形状 [N]（与 y 同义，兼容部分工具链）

用法示例：
python export_npz_dataset.py --input_dir processed_dataset_train --output npz_out/calib_train.npz
python export_npz_dataset.py --input_dir processed_dataset_val --output npz_out/calib_val.npz
python export_npz_dataset.py --input_dir processed_dataset_train --output_dir npz_out --split_per_class
"""

import argparse
import os
from pathlib import Path

import numpy as np

N_CLASSES = 5
CLASS_NAMES = [
    "0_no_cup",
    "1_low_water",
    "2_half",
    "3_full",
    "4_abnormal",
]


def list_samples(root: str):
    samples = []
    for cls_id in range(N_CLASSES):
        folder = os.path.join(root, str(cls_id))
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if name.lower().endswith(".npy"):
                samples.append((os.path.join(folder, name), cls_id))
    return samples


def sample_balanced(samples, max_per_class=0, shuffle=True, seed=42):
    if max_per_class <= 0:
        return samples
    rng = np.random.default_rng(seed)
    by_class = {i: [] for i in range(N_CLASSES)}
    for p, cls_id in samples:
        by_class[int(cls_id)].append((p, int(cls_id)))

    out = []
    for cls_id in range(N_CLASSES):
        cls_samples = by_class[cls_id]
        if shuffle and len(cls_samples) > 1:
            idx = rng.permutation(len(cls_samples))
            cls_samples = [cls_samples[i] for i in idx]
        out.extend(cls_samples[:max_per_class])

    if shuffle and len(out) > 1:
        idx = rng.permutation(len(out))
        out = [out[i] for i in idx]
    return out


def load_samples(samples, layout="nchw"):
    xs = []
    ys = []
    for path, cls_id in samples:
        arr = np.load(path)
        if arr.ndim != 2:
            raise ValueError(f"Unexpected array shape in {path}: {arr.shape}")
        arr = arr.astype(np.float32)
        if layout == "nchw":
            xs.append(arr[None, ...])  # 1xHxW
        else:
            xs.append(arr[..., None])  # HxWx1
        ys.append(cls_id)
    if not xs:
        raise RuntimeError("No .npy samples found.")
    x = np.stack(xs, axis=0).astype(np.float32)
    y = np.array(ys, dtype=np.int64)
    return x, y


def save_npz(output_path: str, x: np.ndarray, y: np.ndarray, input_name: str, input_only: bool = True):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if input_only:
        np.savez_compressed(output_path, **{input_name: x})
        print(f"saved: {output_path} | {input_name}={x.shape} dtype={x.dtype} | input_only=True")
    else:
        np.savez_compressed(output_path, **{input_name: x, "y": y, "classes": y})
        print(f"saved: {output_path} | {input_name}={x.shape} dtype={x.dtype} | y={y.shape} dtype={y.dtype}")


def save_split_per_class(output_dir: str, samples, input_name: str, layout="nchw", input_only: bool = True):
    os.makedirs(output_dir, exist_ok=True)
    by_class = {i: [] for i in range(N_CLASSES)}
    for path, cls_id in samples:
        by_class[cls_id].append(path)

    for cls_id, paths in by_class.items():
        if not paths:
            continue
        xs = []
        ys = []
        for p in paths:
            arr = np.load(p)
            if arr.ndim != 2:
                raise ValueError(f"Unexpected array shape in {p}: {arr.shape}")
            arr = arr.astype(np.float32)
            if layout == "nchw":
                xs.append(arr[None, ...])
            else:
                xs.append(arr[..., None])
            ys.append(cls_id)
        x = np.stack(xs, axis=0).astype(np.float32)
        y = np.array(ys, dtype=np.int64)
        out = os.path.join(output_dir, f"class_{cls_id}_{CLASS_NAMES[cls_id]}.npz")
        if input_only:
            np.savez_compressed(out, **{input_name: x})
            print(f"saved: {out} | {input_name}={x.shape} | input_only=True")
        else:
            np.savez_compressed(out, **{input_name: x, "y": y, "classes": y})
            print(f"saved: {out} | {input_name}={x.shape} | y={y.shape}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="processed_dataset_train", help="输入 .npy 数据目录")
    parser.add_argument("--output", type=str, default="", help="输出单个 npz 文件路径")
    parser.add_argument("--output_dir", type=str, default="", help="输出目录（split_per_class 时使用）")
    parser.add_argument("--split_per_class", action="store_true", help="按类别分别导出 npz")
    parser.add_argument("--input_name", type=str, default="input", help="npz 内部输入键名，必须与 ST.AI 模型输入名一致（当前 ONNX 默认 input）")
    parser.add_argument("--layout", type=str, default="nchw", choices=["nhwc", "nchw"], help="导出张量布局：nhwc 或 nchw（默认 nchw，与 ONNX 对齐）")
    parser.add_argument("--input_only", action="store_true", help="仅导出输入张量（推荐用于 ST.AI 校准）")
    parser.add_argument("--max_per_class", type=int, default=0, help="每类最多导出样本数（0 表示不限制）")
    parser.add_argument("--shuffle", action="store_true", help="抽样前打乱并最终打乱输出顺序")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（用于可复现抽样）")
    args = parser.parse_args()

    samples = list_samples(args.input_dir)
    if not samples:
        raise RuntimeError(f"No samples found in {args.input_dir}")

    samples = sample_balanced(
        samples,
        max_per_class=args.max_per_class,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    print(f"selected samples={len(samples)} | max_per_class={args.max_per_class} | shuffle={args.shuffle} | seed={args.seed}")

    if args.split_per_class:
        if not args.output_dir:
            raise ValueError("--split_per_class requires --output_dir")
        save_split_per_class(args.output_dir, samples, args.input_name, layout=args.layout, input_only=args.input_only)
        return

    if not args.output:
        raise ValueError("Please provide --output or use --split_per_class")

    x, y = load_samples(samples, layout=args.layout)
    save_npz(args.output, x, y, args.input_name, input_only=args.input_only)


if __name__ == "__main__":
    main()
