# -*- coding: utf-8 -*-
"""根据人工筛选后的 preview 生成 reviewed 数据集。

流程说明
--------
1) 先运行 preprocess_v3.py，得到：
   - processed_dataset_v3/train/0..4/*.npy
   - processed_dataset_v3/val/0..4/*.npy
   - processed_preview_v3/train/0..4/*.png
   - processed_preview_v3/val/0..4/*.png
2) 人工筛选 preview：删除不想要的 png
3) 运行本脚本，输出：
   - processed_dataset_v3_selected_train/0..4/*.npy  (from train, filtered)
   - processed_dataset_v3_selected_test/0..4/*.npy   (from val, filtered)

关键变更（v2）：
- 保留原始 train/val 划分：train 数据来自 processed_dataset_v3/train/，
  test 数据来自 processed_dataset_v3/val/，不再从 train 中随机切分。
- 这样可以保证验证集是真正未见过的数据，避免 train/val 同源导致的
  过拟合假象。
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

SRC_NPY_PATH = Path(os.getenv("SRC_NPY_PATH", "processed_dataset_v3"))
REVIEWED_PREVIEW_PATH = Path(os.getenv("REVIEWED_PREVIEW_PATH", "processed_preview_v3"))
OUT_TRAIN_PATH = Path(os.getenv("OUT_TRAIN_PATH", "processed_dataset_v3_selected_train"))
OUT_TEST_PATH = Path(os.getenv("OUT_TEST_PATH", "processed_dataset_v3_selected_test"))
CLASS_COUNT = 5


def _ensure_empty_dir(path: Path):
    if path.is_dir():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _copy_filtered(src_npy_dir: Path, preview_dir: Path, dst_dir: Path) -> int:
    """Copy .npy files whose corresponding .png still exists in preview_dir.

    Returns the number of copied files.
    """
    if not src_npy_dir.is_dir() or not preview_dir.is_dir():
        return 0

    keep_stems = {
        Path(name).stem
        for name in os.listdir(preview_dir)
        if name.lower().endswith(".png")
    }

    copied = 0
    for npy_name in sorted(os.listdir(src_npy_dir)):
        if not npy_name.endswith(".npy"):
            continue
        stem = Path(npy_name).stem
        if stem in keep_stems:
            shutil.copy2(src_npy_dir / npy_name, dst_dir / npy_name)
            copied += 1
    return copied


def build_reviewed_dataset():
    if OUT_TRAIN_PATH.exists():
        shutil.rmtree(OUT_TRAIN_PATH)
    if OUT_TEST_PATH.exists():
        shutil.rmtree(OUT_TEST_PATH)

    for i in range(CLASS_COUNT):
        _ensure_empty_dir(OUT_TRAIN_PATH / str(i))
        _ensure_empty_dir(OUT_TEST_PATH / str(i))

    total_train = 0
    total_test = 0

    for i in range(CLASS_COUNT):
        # Train: from processed_dataset_v3/train/
        n_train = _copy_filtered(
            SRC_NPY_PATH / "train" / str(i),
            REVIEWED_PREVIEW_PATH / "train" / str(i),
            OUT_TRAIN_PATH / str(i),
        )
        # Test: from processed_dataset_v3/val/
        n_test = _copy_filtered(
            SRC_NPY_PATH / "val" / str(i),
            REVIEWED_PREVIEW_PATH / "val" / str(i),
            OUT_TEST_PATH / str(i),
        )
        print(f"class {i}: train {n_train} | test {n_test}")
        total_train += n_train
        total_test += n_test

    print(f"Total: train {total_train} | test {total_test}")
    print(f"Train set: {OUT_TRAIN_PATH.resolve()}")
    print(f"Test set:  {OUT_TEST_PATH.resolve()}")


if __name__ == "__main__":
    build_reviewed_dataset()
