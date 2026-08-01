# -*- coding: utf-8 -*-
"""ESP32-P4/ST-style preprocessing for board-parity PC checks."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CAMERA_W = 320
CAMERA_H = 240
MODEL_SIZE = 224
PAD_SIZE = 320
CROP_START = (PAD_SIZE - MODEL_SIZE) // 2
PAD_TOP = (PAD_SIZE - CAMERA_H) // 2
MASK_CENTER = MODEL_SIZE // 2
MASK_RADIUS = 100
AFFINE_SCALE = 0.98
AFFINE_DX = 0.0
AFFINE_DY = -2.0
CLAHE_GRID_X = 8
CLAHE_GRID_Y = 8
CLAHE_TILE_W = CAMERA_W // CLAHE_GRID_X
CLAHE_TILE_H = CAMERA_H // CLAHE_GRID_Y
CLAHE_TILE_PIXELS = CLAHE_TILE_W * CLAHE_TILE_H
CLAHE_CLIP_LIMIT = 2


def _load_bgr(path: str | Path) -> np.ndarray | None:
    path = str(path)
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _rgb_to_gray_st(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.uint32)
    return ((77 * rgb[:, :, 0] + 150 * rgb[:, :, 1] + 29 * rgb[:, :, 2] + 128) >> 8).astype(np.uint8)


def _build_clahe_luts(gray: np.ndarray) -> np.ndarray:
    luts = np.zeros((CLAHE_GRID_Y, CLAHE_GRID_X, 256), dtype=np.uint8)
    clip_limit = max((CLAHE_CLIP_LIMIT * CLAHE_TILE_PIXELS) // 256, 1)

    for tile_y in range(CLAHE_GRID_Y):
        for tile_x in range(CLAHE_GRID_X):
            tile = gray[
                tile_y * CLAHE_TILE_H : (tile_y + 1) * CLAHE_TILE_H,
                tile_x * CLAHE_TILE_W : (tile_x + 1) * CLAHE_TILE_W,
            ]
            hist = np.bincount(tile.reshape(-1), minlength=256).astype(np.uint32)
            over = hist > clip_limit
            excess = int((hist[over] - clip_limit).sum())
            hist[over] = clip_limit
            if excess:
                hist += excess // 256
                hist[: excess % 256] += 1
            luts[tile_y, tile_x] = (
                (np.cumsum(hist, dtype=np.uint32) * 255 + (CLAHE_TILE_PIXELS // 2))
                // CLAHE_TILE_PIXELS
            ).clip(0, 255).astype(np.uint8)
    return luts


def _clahe_apply(luts: np.ndarray, gray: np.ndarray, src_x: int, src_y: int) -> int:
    tx0 = src_x // CLAHE_TILE_W
    ty0 = src_y // CLAHE_TILE_H
    tx1 = min(tx0 + 1, CLAHE_GRID_X - 1)
    ty1 = min(ty0 + 1, CLAHE_GRID_Y - 1)
    fx = src_x % CLAHE_TILE_W
    fy = src_y % CLAHE_TILE_H
    wx0 = CLAHE_TILE_W - fx
    wy0 = CLAHE_TILE_H - fy
    value = int(gray[src_y, src_x])
    top = int(luts[ty0, tx0, value]) * wx0 + int(luts[ty0, tx1, value]) * fx
    bottom = int(luts[ty1, tx0, value]) * wx0 + int(luts[ty1, tx1, value]) * fx
    return (top * wy0 + bottom * fy + (CLAHE_TILE_PIXELS // 2)) // CLAHE_TILE_PIXELS


def _affine_sample_prewarp(prewarp: np.ndarray, sx: float, sy: float) -> int:
    if sx < 0.0 or sy < 0.0 or sx >= float(MODEL_SIZE - 1) or sy >= float(MODEL_SIZE - 1):
        return 0

    x0 = int(np.floor(sx))
    y0 = int(np.floor(sy))
    x1 = x0 + 1
    y1 = y0 + 1
    fx = sx - float(x0)
    fy = sy - float(y0)
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy
    value = (
        float(prewarp[y0, x0]) * w00
        + float(prewarp[y0, x1]) * w10
        + float(prewarp[y1, x0]) * w01
        + float(prewarp[y1, x1]) * w11
    )
    return int(np.clip(np.floor(value + 0.5), 0, 255))


def preprocess_image_p4like(
    path: str | Path,
    crop_offset_x: int = 0,
    crop_offset_y: int = 0,
    fixed_roi_offset_x: int | None = None,
    fixed_roi_offset_y: int | None = None,
    view_shift_x: int = 0,
    view_shift_y: int = 0,
    view_fill_value: int = 180,
) -> np.ndarray | None:
    img = _load_bgr(path)
    if img is None:
        return None
    if img.shape[1] != CAMERA_W or img.shape[0] != CAMERA_H:
        img = cv2.resize(img, (CAMERA_W, CAMERA_H), interpolation=cv2.INTER_LINEAR)
    if fixed_roi_offset_x is None:
        fixed_roi_offset_x = view_shift_x
    if fixed_roi_offset_y is None:
        fixed_roi_offset_y = view_shift_y

    if fixed_roi_offset_x or fixed_roi_offset_y:
        img = cv2.warpAffine(
            img,
            np.float32([[1.0, 0.0, -float(fixed_roi_offset_x)],
                        [0.0, 1.0, -float(fixed_roi_offset_y)]]),
            (CAMERA_W, CAMERA_H),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(int(view_fill_value),) * 3,
        )

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = _rgb_to_gray_st(rgb)
    luts = _build_clahe_luts(gray)
    prewarp = np.zeros((MODEL_SIZE, MODEL_SIZE), dtype=np.uint8)

    for y in range(MODEL_SIZE):
        src_y = y + CROP_START - PAD_TOP
        if src_y < 0 or src_y >= CAMERA_H:
            continue
        dy = y - MASK_CENTER
        for x in range(MODEL_SIZE):
            dx = x - MASK_CENTER
            if dx * dx + dy * dy > MASK_RADIUS * MASK_RADIUS:
                continue
            src_x = x + CROP_START + crop_offset_x
            src_y_offset = src_y + crop_offset_y
            if 0 <= src_x < CAMERA_W and 0 <= src_y_offset < CAMERA_H:
                prewarp[y, x] = _clahe_apply(luts, gray, src_x, src_y_offset)

    cropped = np.zeros((MODEL_SIZE, MODEL_SIZE), dtype=np.uint8)
    tx = ((1.0 - AFFINE_SCALE) * float(MODEL_SIZE) * 0.5) + AFFINE_DX
    ty = ((1.0 - AFFINE_SCALE) * float(MODEL_SIZE) * 0.5) + AFFINE_DY
    for y in range(MODEL_SIZE):
        for x in range(MODEL_SIZE):
            sx = (float(x) - tx) / AFFINE_SCALE
            sy = (float(y) - ty) / AFFINE_SCALE
            cropped[y, x] = _affine_sample_prewarp(prewarp, sx, sy)

    q = np.floor(cropped.astype(np.float32) * 128.0 / 255.0 + 0.5).clip(-128, 127).astype(np.int8)
    return q.astype(np.float32) / 128.0
