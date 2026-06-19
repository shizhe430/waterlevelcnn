# -*- coding: utf-8 -*-
"""
PC 端预处理：与 STM32 推理路径对齐

对齐约定（Float32 NCHW，与 PyTorch / ONNX 一致）：
- 输入相机分辨率：OV2640 典型 320×240（JPEG 解码后为 BGR）。
- 先统一到 320×240，再补边成 320×320，中心裁剪 224×224 灰度图，值域 [0,1]，形状在训练/导出时为 [1,1,224,224]。
- 字节序：小端 float32；numpy 默认 C-contiguous，与 STM32 侧按行主序拷贝一致。
"""

import argparse
import os

import cv2
import numpy as np

# 与 train.py / export_onnx.py 中网络输入一致
INPUT_SIZE = 224
# 原始相机分辨率（如 OV2640 QVGA）
SRC_W = 320
# 原始相机分辨率（如 OV2640 QVGA）
SRC_H = 240
# 目标补边后的正方形边长
PAD_SIZE = 320

DATASET_PATH = "dataset"
PROCESSED_PATH = "processed_dataset"
PREVIEW_PATH = "processed_preview"
# 安全圆遮罩半径（像素）：仅保留中心圆区域，减少周围环境干扰。
SAFE_CIRCLE_RADIUS = 100
# 预处理阶段增强模式：none / clahe / stretch
PREPROCESS_ENHANCE_MODE = os.getenv("PREPROCESS_ENHANCE_MODE", "clahe").lower()
CLAHE_CLIP_LIMIT = float(os.getenv("CLAHE_CLIP_LIMIT", "2.0"))
CLAHE_TILE_GRID_SIZE = int(os.getenv("CLAHE_TILE_GRID_SIZE", "8"))


def preprocess_image(img_path):
    """
    单张图像：BGR -> 灰度 -> 中心裁切 224x224 -> float32 /255。
    返回 shape (224, 224) 的 float32；失败返回 None。
    """
    img = cv2.imread(img_path)
    if img is None:
        return None
    # 先保持杯子几何比例：统一到 320x240，再补边成 320x320，最后中心裁剪 244x244
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if PREPROCESS_ENHANCE_MODE == "clahe":
        clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=(CLAHE_TILE_GRID_SIZE, CLAHE_TILE_GRID_SIZE),
        )
        gray = clahe.apply(gray)
    elif PREPROCESS_ENHANCE_MODE == "stretch":
        min_val = int(gray.min())
        max_val = int(gray.max())
        if max_val > min_val:
            gray = ((gray.astype(np.float32) - min_val) * 255.0 / (max_val - min_val)).clip(0, 255).astype(np.uint8)
    if gray.shape[1] != SRC_W or gray.shape[0] != SRC_H:
        gray = cv2.resize(gray, (SRC_W, SRC_H), interpolation=cv2.INTER_LINEAR)
    pad_top = (PAD_SIZE - SRC_H) // 2
    pad_bottom = PAD_SIZE - SRC_H - pad_top
    pad_left = (PAD_SIZE - SRC_W) // 2
    pad_right = PAD_SIZE - SRC_W - pad_left
    square = cv2.copyMakeBorder(gray, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0)
    x_start = (PAD_SIZE - INPUT_SIZE) // 2
    y_start = (PAD_SIZE - INPUT_SIZE) // 2
    cropped = square[y_start : y_start + INPUT_SIZE, x_start : x_start + INPUT_SIZE]
    mask = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.uint8)
    cv2.circle(mask, (INPUT_SIZE // 2, INPUT_SIZE // 2), SAFE_CIRCLE_RADIUS, 255, thickness=-1)
    masked = cv2.bitwise_and(cropped, mask)
    return masked.astype(np.float32) / 255.0


def _stem_to_npy(filename):
    """将 .jpg / .jpeg 统一映射为 .npy 文件名（避免仅 replace('.jpg') 遗漏 .jpeg）。"""
    lower = filename.lower()
    if lower.endswith(".jpeg"):
        return filename[:-5] + ".npy"
    if lower.endswith(".jpg"):
        return filename[:-4] + ".npy"
    return os.path.splitext(filename)[0] + ".npy"


def _npy_to_png(filename):
    """将 .npy 文件名映射为可人工筛选的 .png 文件名。"""
    return os.path.splitext(filename)[0] + ".png"


def batch_preprocess(input_dir=DATASET_PATH, output_dir=PROCESSED_PATH, preview_dir=PREVIEW_PATH):
    """遍历 input_dir/0..4（兼容旧的 0_no_cup..4_abnormal），写出到 output_dir（.npy）和 preview_dir（.png）。"""
    for i in range(5):
        os.makedirs(os.path.join(output_dir, str(i)), exist_ok=True)
        os.makedirs(os.path.join(preview_dir, str(i)), exist_ok=True)

    class_names = [
        "0",
        "1",
        "2",
        "3",
        "4",
    ]
    legacy_names = [
        "0_no_cup",
        "1_low_water",
        "2_half",
        "3_full",
        "4_abnormal",
    ]
    for idx, name in enumerate(class_names):
        src = os.path.join(input_dir, name)
        if not os.path.exists(src):
            src = os.path.join(input_dir, legacy_names[idx])
        dst = os.path.join(output_dir, str(idx))
        preview_dst = os.path.join(preview_dir, str(idx))
        if not os.path.exists(src):
            continue
        for file in os.listdir(src):
            if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                out_name = _stem_to_npy(file)
                img = preprocess_image(os.path.join(src, file))
                if img is not None:
                    np.save(os.path.join(dst, out_name), img)
                    preview_img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
                    cv2.imwrite(os.path.join(preview_dst, _npy_to_png(out_name)), preview_img)
    print(
        f"预处理完成 | input: {input_dir} | npy: {output_dir} | 预览图: {preview_dir} | enhance={PREPROCESS_ENHANCE_MODE}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default=DATASET_PATH, help="原始数据目录（含 0..4 或旧的 0_no_cup..4_abnormal 子目录）")
    parser.add_argument("--output_dir", type=str, default=PROCESSED_PATH, help="输出 .npy 目录")
    parser.add_argument("--preview_dir", type=str, default=PREVIEW_PATH, help="输出预览图目录")
    args = parser.parse_args()
    batch_preprocess(args.input_dir, args.output_dir, args.preview_dir)


if __name__ == "__main__":
    main()
