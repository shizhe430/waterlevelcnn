# -*- coding: utf-8 -*-
"""学生模型推理/验证脚本（MobileNetV2Student）。

适用于当前 V2-teacher → V2-student 蒸馏路线。
- 加载 MobileNetV2Student checkpoint
- 使用与训练一致的预处理（preprocess_v3）
- 支持单图、批量目录、按类评估

用法
----
1) 单张图片（新拍照片最常用）：
   python test_student.py --image "photo.jpg"

2) 单张图片 + 保存预处理预览（检查预处理是否正确）：
   python test_student.py --image "photo.jpg" --save-preview

3) 文件夹批量推理（无真值）：
   python test_student.py --dir "my_photos"

4) 按类别子文件夹评估（有真值）：
   python test_student.py --dir "testset" --eval

5) npy 验证集评估：
   python test_student.py --eval-npy
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from preprocess_v3 import preprocess_image

LABEL_TEXT = [
    "0: 无杯",
    "1: 低水位 / 少水",
    "2: 半杯",
    "3: 满杯",
    "4: 异常（遮挡/倾倒等）",
]

CLASS_FOLDERS: Dict[str, int] = {
    "0_no_cup": 0, "1_low_water": 1, "2_half": 2, "3_full": 3, "4_abnormal": 4,
    "0": 0, "1": 1, "2": 2, "3": 3, "4": 4,
}

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_student(checkpoint_path: str = "workspace/best_student_v3.pth",
                 width_mult: float = 0.5) -> Optional[torch.nn.Module]:
    from train import FullV3Student, NUM_CLASSES

    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        print(f"[ERROR] checkpoint not found: {ckpt}")
        return None

    student = FullV3Student(num_classes=NUM_CLASSES, width_mult=width_mult)
    obj = torch.load(ckpt, map_location="cpu")
    if isinstance(obj, dict):
        for key in ("state_dict", "student_state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                student.load_state_dict(obj[key])
                break
        else:
            student.load_state_dict(obj)
        info = f"epoch={obj.get('epoch','?')}, val_acc={obj.get('val_acc','?')}"
    else:
        student.load_state_dict(obj)
        info = "direct"
    student.eval()

    n_params = sum(p.numel() for p in student.parameters())
    print(f"Model: {ckpt} ({info})")
    print(f"Params: {n_params:,}  width_mult={width_mult}")
    return student


# ---------------------------------------------------------------------------
# Single-image inference
# ---------------------------------------------------------------------------
def predict_one(model: torch.nn.Module, image_path: str,
                save_preview: bool = False,
                normalize_brightness: float | None = None) -> Optional[dict]:
    """返回 {"pred": int, "conf": float, "top2": [(cls,conf),...], "logits": np.ndarray}"""
    img = preprocess_image(image_path, normalize_brightness=normalize_brightness)
    if img is None:
        return None

    with torch.no_grad():
        t = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        output = model(t)
        logits = output[0] if isinstance(output, tuple) else output
        prob = torch.softmax(logits, dim=1)

    top3_prob, top3_idx = torch.topk(prob, k=3, dim=1)

    if save_preview:
        preview_dir = Path("workspace/test_previews")
        preview_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        preview_img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        cv2.imwrite(str(preview_dir / f"{stem}_preprocessed.png"), preview_img)
        print(f"[preview saved] {preview_dir / f'{stem}_preprocessed.png'}")

    return {
        "pred": int(top3_idx[0, 0].item()),
        "conf": float(top3_prob[0, 0].item()),
        "top3": [(int(top3_idx[0, i].item()), float(top3_prob[0, i].item())) for i in range(3)],
        "logits": logits.squeeze(0).cpu().numpy(),
    }


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------
def format_result(image_path: str, result: dict, ground_truth: int | None = None) -> str:
    pred = result["pred"]
    conf = result["conf"]
    top3 = result["top3"]

    lines = [f"Image: {image_path}"]
    lines.append(f"Pred : class={pred} ({LABEL_TEXT[pred]})  confidence={conf*100:.1f}%")
    lines.append(f"Top-3: " + " | ".join(
        f"class={c} {LABEL_TEXT[c].split(':')[1].strip()} ({p*100:.1f}%)" for c, p in top3
    ))

    if ground_truth is not None:
        status = "OK" if pred == ground_truth else f"MISMATCH (true={ground_truth})"
        lines.append(f"GT   : class={ground_truth}  [{status}]")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# File listing
# ---------------------------------------------------------------------------
def list_images_flat(root: str) -> List[str]:
    files = []
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if os.path.isfile(p) and name.lower().endswith(IMG_EXTS):
            files.append(p)
    return files


def list_images_with_label(root: str) -> List[Tuple[str, int]]:
    samples = []
    for sub in sorted(os.listdir(root)):
        sub_path = os.path.join(root, sub)
        if not os.path.isdir(sub_path) or sub not in CLASS_FOLDERS:
            continue
        gt = CLASS_FOLDERS[sub]
        for name in sorted(os.listdir(sub_path)):
            p = os.path.join(sub_path, name)
            if os.path.isfile(p) and name.lower().endswith(IMG_EXTS):
                samples.append((p, gt))
    return samples


# ---------------------------------------------------------------------------
# Run modes
# ---------------------------------------------------------------------------
def run_single(model: torch.nn.Module, image_path: str, save_preview: bool = False,
               normalize_brightness: float | None = None):
    if not os.path.isfile(image_path):
        print(f"[ERROR] file not found: {image_path}")
        return
    result = predict_one(model, image_path, save_preview=save_preview,
                         normalize_brightness=normalize_brightness)
    if result is None:
        print(f"[ERROR] failed to read image: {image_path}")
        return
    print(format_result(image_path, result))
    print()


def run_dir_no_eval(model: torch.nn.Module, root: str, save_preview: bool = False,
                    normalize_brightness: float | None = None):
    files = list_images_flat(root)
    if not files:
        print(f"[ERROR] no image files found in: {root}")
        return

    print(f"Found {len(files)} images in {root}")
    if normalize_brightness:
        print(f"Brightness normalization target: {normalize_brightness:.3f}")
    print("=" * 60)
    for i, p in enumerate(files, 1):
        result = predict_one(model, p, save_preview=(save_preview and i == 1),
                             normalize_brightness=normalize_brightness)
        if result is None:
            print(f"[{i}/{len(files)}] {p} -> READ ERROR")
        else:
            pred, conf = result["pred"], result["conf"]
            print(f"[{i}/{len(files)}] {os.path.basename(p)} -> class={pred} ({LABEL_TEXT[pred].split(':')[1].strip()}) conf={conf*100:.1f}%")
    print("=" * 60)


def run_dir_eval(model: torch.nn.Module, root: str,
                 normalize_brightness: float | None = None):
    samples = list_images_with_label(root)
    if not samples:
        print("[ERROR] no eval samples found. Expected subfolders: 0,1,2,3,4 or 0_no_cup..4_abnormal")
        return

    conf_mat = np.zeros((5, 5), dtype=np.int64)
    total, correct = 0, 0
    errors = []

    for p, gt in samples:
        result = predict_one(model, p, normalize_brightness=normalize_brightness)
        if result is None:
            print(f"[SKIP] {p} -> read failed")
            continue
        pred, conf = result["pred"], result["conf"]
        conf_mat[gt, pred] += 1
        total += 1
        if pred == gt:
            correct += 1
        else:
            errors.append((p, gt, pred, conf))

    if total == 0:
        print("no valid samples")
        return

    acc = correct / total
    per_cls = []
    for i in range(5):
        row_sum = int(conf_mat[i].sum())
        per_cls.append(f"{i}:{conf_mat[i, i] / row_sum:.3f}" if row_sum > 0 else f"{i}:nan")

    print(f"\n{'='*60}")
    print(f"EVAL RESULT  samples={total}  acc={acc:.4f}")
    print(f"per-class: [{' '.join(per_cls)}]")
    print("confusion matrix (row=true, col=pred):")
    for r in range(5):
        print(f"  {r}: {conf_mat[r].tolist()}")

    if errors:
        print(f"\nErrors ({len(errors)}):")
        for p, gt, pred, conf in errors:
            print(f"  {p} -> true={gt} pred={pred} conf={conf*100:.1f}%")
    print(f"{'='*60}")


def run_eval_npy(model: torch.nn.Module):
    from train import ReviewedNpyDataset

    val_dir = Path(os.getenv("REVIEWED_VAL_ROOT", "processed_dataset_v3_selected_test"))
    if not val_dir.exists():
        print(f"[ERROR] val dir not found: {val_dir}")
        return

    ds = ReviewedNpyDataset(val_dir)
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False)

    conf_mat = np.zeros((5, 5), dtype=np.int64)
    total, correct = 0, 0

    model.eval()
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
            for yt, pt in zip(y.cpu().numpy(), pred.cpu().numpy()):
                conf_mat[int(yt), int(pt)] += 1

    acc = correct / total
    per_cls = []
    for i in range(5):
        row_sum = int(conf_mat[i].sum())
        per_cls.append(f"{i}:{conf_mat[i, i] / row_sum:.3f}" if row_sum > 0 else f"{i}:nan")

    print(f"\n{'='*60}")
    print(f"NPY EVAL  samples={total}  acc={acc:.4f}")
    print(f"per-class: [{' '.join(per_cls)}]")
    print("confusion matrix (row=true, col=pred):")
    for r in range(5):
        print(f"  {r}: {conf_mat[r].tolist()}")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="MobileNetV2Student inference script")
    parser.add_argument("--image", type=str, default="", help="single image path")
    parser.add_argument("--dir", type=str, default="", help="image folder (flat or with class subfolders)")
    parser.add_argument("--eval", action="store_true", help="eval mode: expect class subfolders under --dir")
    parser.add_argument("--eval-npy", action="store_true", help="eval on processed_dataset_v3_selected_test npy files")
    parser.add_argument("--save-preview", action="store_true", help="save preprocessed image to workspace/test_previews/")
    parser.add_argument("--normalize", type=float, default=None,
                        help="normalize brightness to target value (e.g. 0.39 to match training data)")
    parser.add_argument("--model", type=str, default="workspace/best_v3_full.pth", help="checkpoint path")
    parser.add_argument("--width-mult", type=float, default=1.0, help="width multiplier (must match training)")
    args = parser.parse_args()

    model = load_student(args.model, width_mult=args.width_mult)
    if model is None:
        return

    norm_val = args.normalize

    if args.eval_npy:
        run_eval_npy(model)
        return
    if args.image:
        run_single(model, args.image, save_preview=args.save_preview,
                   normalize_brightness=norm_val)
        return
    if args.dir:
        if not os.path.isdir(args.dir):
            print(f"[ERROR] directory not found: {args.dir}")
            return
        if args.eval:
            run_dir_eval(model, args.dir, normalize_brightness=norm_val)
        else:
            run_dir_no_eval(model, args.dir, save_preview=args.save_preview,
                            normalize_brightness=norm_val)
        return

    # default: npy eval
    print("No arguments, defaulting to npy eval.")
    run_eval_npy(model)


if __name__ == "__main__":
    main()
