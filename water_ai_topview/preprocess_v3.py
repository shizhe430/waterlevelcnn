# -*- coding: utf-8 -*-
"""V3 student 专用预处理脚本。

项目角色
--------
- 该脚本服务于新的 V2-teacher / V3-student 蒸馏路线。
- 当前预处理方式直接对齐旧 V2 `preprocess.py`：
  - 输入相机分辨率统一到 320×240
  - 补边成 320×320
  - 中心裁切 224×224
  - 再做直径 100 的中心圆形遮罩
  - 输出 float32 /255 归一化结果

输入约定
--------
- 原始数据目录中包含 5 类子目录。
- 支持新旧命名：
  - 0, 1, 2, 3, 4
  - 0_no_cup, 1_low_water, 2_half, 3_full, 4_abnormal
- 输入图像格式支持 jpg/jpeg/png/bmp/webp。

输出约定
--------
- 输出为 .npy float32 数组，形状为 (224, 224)
- 预览图为 .png，便于人工检查
- 不在这里做任何量化处理，保持 float32 纯净
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

import preprocess as legacy_preprocess

# ---------------------------
# Basic configuration
# ---------------------------
INPUT_SIZE = 224
CHANNELS = 1
SRC_W = 320
SRC_H = 240
PAD_SIZE = 320
SAFE_CIRCLE_RADIUS = 100
DATASET_TRAIN_PATH = "dataset_train"
DATASET_VAL_PATH = "dataset_val"
PROCESSED_PATH = "processed_dataset_v3"
PREVIEW_PATH = "processed_preview_v3"
PREPROCESS_ENHANCE_MODE = os.getenv("PREPROCESS_ENHANCE_MODE", "clahe").lower()
CLAHE_CLIP_LIMIT = float(os.getenv("CLAHE_CLIP_LIMIT", "2.0"))
CLAHE_TILE_GRID_SIZE = int(os.getenv("CLAHE_TILE_GRID_SIZE", "8"))
NORMALIZE_TARGET = float(os.getenv("NORMALIZE_TARGET", "0.0"))  # 0=off, e.g. 0.55=normalize to 0.55

CLASS_NAMES = ["0", "1", "2", "3", "4"]
LEGACY_CLASS_NAMES = [
    "0_no_cup",
    "1_low_water",
    "2_half",
    "3_full",
    "4_abnormal",
]

AUGMENTATION_DEFAULTS = {
    "flip_prob": float(os.getenv("AUG_FLIP_PROB", "0.0")),
    "brightness_delta": float(os.getenv("AUG_BRIGHTNESS_DELTA", "0.0")),
    "contrast_lower": float(os.getenv("AUG_CONTRAST_LOWER", "1.0")),
    "contrast_upper": float(os.getenv("AUG_CONTRAST_UPPER", "1.0")),
    "gamma_range": float(os.getenv("AUG_GAMMA_RANGE", "0.0")),
}


# ---------------------------
# Image preprocessing helpers
# ---------------------------
def _apply_enhancement(gray: np.ndarray) -> np.ndarray:
    if PREPROCESS_ENHANCE_MODE == "clahe":
        clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=(CLAHE_TILE_GRID_SIZE, CLAHE_TILE_GRID_SIZE),
        )
        return clahe.apply(gray)
    if PREPROCESS_ENHANCE_MODE == "stretch":
        min_val = int(gray.min())
        max_val = int(gray.max())
        if max_val > min_val:
            return (
                (gray.astype(np.float32) - min_val) * 255.0 / (max_val - min_val)
            ).clip(0, 255).astype(np.uint8)
    return gray


def _pad_and_resize(gray: np.ndarray) -> np.ndarray:
    """Legacy-v2 exact geometry: 320x240 -> 320x320 -> crop 224x224 -> mask on cropped image."""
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
    return cropped


def _apply_legacy_mask(cropped: np.ndarray) -> np.ndarray:
    mask = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.uint8)
    cv2.circle(mask, (INPUT_SIZE // 2, INPUT_SIZE // 2), SAFE_CIRCLE_RADIUS, 255, thickness=-1)
    return cv2.bitwise_and(cropped, mask)


def _maybe_augment(gray: np.ndarray) -> np.ndarray:
    """保留轻量增强，但默认不强制启用，以免破坏工业场景几何信息。"""
    out = gray

    if AUGMENTATION_DEFAULTS["flip_prob"] > 0 and np.random.rand() < AUGMENTATION_DEFAULTS["flip_prob"]:
        out = cv2.flip(out, 1)

    if AUGMENTATION_DEFAULTS["brightness_delta"] > 0:
        delta = np.random.uniform(-AUGMENTATION_DEFAULTS["brightness_delta"], AUGMENTATION_DEFAULTS["brightness_delta"])
        out = np.clip(out.astype(np.float32) + delta, 0, 255).astype(np.uint8)

    if AUGMENTATION_DEFAULTS["contrast_lower"] != 1.0 or AUGMENTATION_DEFAULTS["contrast_upper"] != 1.0:
        alpha = np.random.uniform(AUGMENTATION_DEFAULTS["contrast_lower"], AUGMENTATION_DEFAULTS["contrast_upper"])
        out = np.clip(out.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    if AUGMENTATION_DEFAULTS["gamma_range"] > 0:
        g = np.random.uniform(1.0 - AUGMENTATION_DEFAULTS["gamma_range"], 1.0 + AUGMENTATION_DEFAULTS["gamma_range"])
        g = max(0.4, min(2.5, g))
        out = np.clip(np.power(out.astype(np.float32) / 255.0, g) * 255.0, 0, 255).astype(np.uint8)

    return out


def _load_bgr_image(img_path: str | Path) -> np.ndarray | None:
    path = str(img_path)
    if os.name == "nt" and any(ord(ch) > 127 for ch in path):
        try:
            data = np.fromfile(path, dtype=np.uint8)
            if data.size > 0:
                return cv2.imdecode(data, cv2.IMREAD_COLOR)
        except OSError:
            return None
        return None
    return cv2.imread(path)


# ---------------------------
# Public API
# ---------------------------
def preprocess_image(img_path: str | Path, augment: bool = False,
                     normalize_brightness: float | None = None) -> np.ndarray | None:
    """单张图像预处理。

    直接对齐旧 preprocess.py 的核心几何流程：
    - BGR -> 灰度
    - CLAHE / stretch
    - 320x240 -> 320x320 -> 224x224
    - 224x224 上做中心圆形遮罩
    - float32 /255

    Parameters
    ----------
    normalize_brightness : float or None
        如果设置，将圆形区域内非零像素的均值线性缩放到该目标值。
        用于补偿新照片与训练数据之间的系统亮度偏移。
    """
    img = _load_bgr_image(img_path)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = _apply_enhancement(gray)
    gray = _pad_and_resize(gray)
    gray = _apply_legacy_mask(gray)
    if augment:
        gray = _maybe_augment(gray)

    result = gray.astype(np.float32) / 255.0

    if normalize_brightness is not None and normalize_brightness > 0:
        mask = result > 0.001
        if mask.sum() > 0:
            current_mean = result[mask].mean()
            if current_mean > 0.001:
                scale = normalize_brightness / current_mean
                result = result * scale
                result = np.clip(result, 0.0, 1.0)
                # 恢复圆形外的零值
                result[~mask] = 0.0

    return result


def _stem_to_npy(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".jpeg"):
        return filename[:-5] + ".npy"
    if lower.endswith(".jpg"):
        return filename[:-4] + ".npy"
    return os.path.splitext(filename)[0] + ".npy"


def _npy_to_png(filename: str) -> str:
    return os.path.splitext(filename)[0] + ".png"


def batch_preprocess(
    input_train_dir: str | Path = DATASET_TRAIN_PATH,
    input_val_dir: str | Path = DATASET_VAL_PATH,
    output_dir: str | Path = PROCESSED_PATH,
    preview_dir: str | Path = PREVIEW_PATH,
    augment: bool = False,
):
    """批量预处理数据集。

    遍历 input_train_dir/input_val_dir 下的 0..4（兼容旧的 0_no_cup..4_abnormal），
    写出到 output_dir（.npy）和 preview_dir（.png）。
    每次运行前会清空旧输出，避免残留上一次的结果。
    """
    input_train_dir = Path(input_train_dir)
    input_val_dir = Path(input_val_dir)
    output_dir = Path(output_dir)
    preview_dir = Path(preview_dir)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    if preview_dir.exists():
        shutil.rmtree(preview_dir)

    for split in ("train", "val"):
        for i in range(5):
            (output_dir / split / str(i)).mkdir(parents=True, exist_ok=True)
            (preview_dir / split / str(i)).mkdir(parents=True, exist_ok=True)

    def _process_split(src_root: Path, split_name: str):
        for idx, name in enumerate(CLASS_NAMES):
            src = src_root / name
            if not src.exists():
                src = src_root / LEGACY_CLASS_NAMES[idx]
            if not src.exists():
                continue

            dst = output_dir / split_name / str(idx)
            preview_dst = preview_dir / split_name / str(idx)

            for file in src.iterdir():
                if file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    continue

                norm_target = NORMALIZE_TARGET if NORMALIZE_TARGET > 0 else None
                img = preprocess_image(file, augment=augment and split_name == "train",
                                       normalize_brightness=norm_target)
                if img is None:
                    continue

                out_name = _stem_to_npy(file.name)
                np.save(dst / out_name, img)

                preview_img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
                cv2.imwrite(str(preview_dst / _npy_to_png(out_name)), preview_img)

    _process_split(input_train_dir, "train")
    _process_split(input_val_dir, "val")

    print(
        "V3 预处理完成 | "
        f"train: {input_train_dir} | val: {input_val_dir} | npy: {output_dir} | preview: {preview_dir} | "
        f"size={INPUT_SIZE} | safe_circle_radius={SAFE_CIRCLE_RADIUS} | enhance={PREPROCESS_ENHANCE_MODE} | augment(train)={augment}"
    )


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="V3 student preprocessing pipeline.")
    parser.add_argument("--train_dir", type=str, default=DATASET_TRAIN_PATH, help="训练原始数据目录（含 0..4 或旧的 0_no_cup..4_abnormal 子目录）")
    parser.add_argument("--val_dir", type=str, default=DATASET_VAL_PATH, help="验证原始数据目录（含 0..4 或旧的 0_no_cup..4_abnormal 子目录）")
    parser.add_argument("--output_dir", type=str, default=PROCESSED_PATH, help="输出 .npy 目录")
    parser.add_argument("--preview_dir", type=str, default=PREVIEW_PATH, help="输出预览图目录")
    parser.add_argument("--augment", action="store_true", help="启用训练集轻量数据增强（默认开启；若需关闭请在代码中改为 False）")
    return parser


def main():
    parser = build_argparser()
    args = parser.parse_args()
    batch_preprocess(args.train_dir, args.val_dir, args.output_dir, args.preview_dir, augment=args.augment)


if __name__ == "__main__":
    main()
