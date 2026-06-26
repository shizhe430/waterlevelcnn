# -*- coding: utf-8 -*-
"""多模型新照片泛化能力对比测试。

用同一批新拍照片，并行测试三个学生模型（D/C/B）+ 基线 + V2教师，
横向对比泛化能力。重点是"新照片"（不在训练/验证集中的照片），
这是判断 MCU 学生模型是否真正可部署的关键指标。

支持模式
--------
1) 单张照片对比：
   python test_generalize.py --image "new_photo.jpg"

2) 文件夹批量对比（无真值，看预测分布）：
   python test_generalize.py --dir "my_new_photos"

3) 按类别子文件夹评估（有真值，出混淆矩阵和准确率）：
   python test_generalize.py --dir "labeled_testset" --eval

输出
----
- 逐张对比表：每个模型对每张照片的 top-1 预测 + 置信度
- 汇总：各模型总体准确率、per-class、一致率（多模型预测相同的比例）
- 错误样本清单（带真值时）

用法示例
--------
# 测新照片目录（全部三个学生 + 基线 + 教师）
python test_generalize.py --dir "C:/photos/new_batch"

# 只测某个学生，跳过其他
python test_generalize.py --dir "C:/photos/new_batch" --models v3_relu6

# 按类文件夹评估，带真值
python test_generalize.py --dir "C:/photos/labeled" --eval

# 保存预处理预览图（检查预处理是否正确）
python test_generalize.py --image "photo.jpg" --save-preview

# 亮度归一化（部署环境与训练光照不同时）
python test_generalize.py --dir "C:/photos/new" --normalize 0.39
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
    "0:无杯",
    "1:低水位",
    "2:半杯",
    "3:满杯",
    "4:异常",
]

CLASS_FOLDERS: Dict[str, int] = {
    "0_no_cup": 0, "1_low_water": 1, "2_half": 2, "3_full": 3, "4_abnormal": 4,
    "0": 0, "1": 1, "2": 2, "3": 3, "4": 4,
}

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ---------------------------
# 模型注册：每个模型的构建 + 加载 + width_mult 默认值
# ---------------------------
# 注意：模型类的 forward 返回 (cls_logits, reg) 二元组或单个 logits
# 本脚本统一取 cls_logits 做 softmax
MODEL_REGISTRY = {
    # 学生策略
    "v3_relu6": {
        "desc": "策略D: V3-Small w=0.5+ReLU6",
        "ckpt": "workspace/best_v3_w05_relu6_distill.pth",
        "width_mult": 0.5,
        "import_spec": ("train_distill_v3_w05_relu6", "V3SmallReLU6Student"),
    },
    "fd_mobilenet": {
        "desc": "策略C: FD-MobileNet w=0.25",
        "ckpt": "workspace/best_fd_mobilenet.pth",
        "width_mult": 0.25,
        "import_spec": ("train_fd_mobilenet", "FDMobileNet"),
    },
    "fd_mobilenet_v2": {
        "desc": "FD-MobileNet v2: 特征蒸馏 w=0.35",
        "ckpt": "workspace/best_fd_mobilenet_v2.pth",
        "width_mult": 0.35,
        "import_spec": ("train_fd_mobilenet_v2", "FDMobileNet"),
    },
    "mobilenet_v2": {
        "desc": "MobileNetV2 w=0.5 蒸馏 (已有, 98.35%)",
        "ckpt": "workspace/best_student_v3.pth",
        "width_mult": 0.5,
        "import_spec": ("train_distill", "MobileNetV2Student"),
    },
    "simple_cnn": {
        "desc": "策略B: SimpleCNN",
        "ckpt": "workspace/best_simple_cnn.pth",
        "width_mult": 1.0,
        "import_spec": ("train_simple_cnn", "SimpleCNN"),
    },
    # 基线参考（可选）
    "v3_baseline": {
        "desc": "基线: V3-Small w=1.0 (原部署)",
        "ckpt": "workspace/best_v3_full.pth",
        "width_mult": 1.0,
        "import_spec": ("train_v3_full", "FullV3Student"),
    },
    "v2_teacher": {
        "desc": "教师: V2 MobileNetV2",
        "ckpt": "best_teacher_v2.pth",
        "width_mult": 1.0,
        "import_spec": ("train_distill_v3_w05_relu6", "TeacherWrapper"),
    },
}


def build_and_load(name: str, ckpt_override: Optional[str] = None,
                   width_mult_override: Optional[float] = None) -> Optional[torch.nn.Module]:
    """根据注册表构建并加载模型。checkpoint 不存在则跳过（返回 None）。"""
    spec = MODEL_REGISTRY[name]
    ckpt_path = Path(ckpt_override) if ckpt_override else Path(spec["ckpt"])
    if not ckpt_path.exists():
        print(f"  [skip {name}] checkpoint not found: {ckpt_path}")
        return None

    module_name, class_name = spec["import_spec"]
    module = __import__(module_name, fromlist=[class_name])
    cls = getattr(module, class_name)

    width_mult = width_mult_override if width_mult_override is not None else spec["width_mult"]

    # TeacherWrapper 构造签名不同（直接吃 ckpt 路径）
    if name == "v2_teacher":
        model = cls(ckpt_path)
    else:
        model = cls(num_classes=5, width_mult=width_mult)
        obj = torch.load(ckpt_path, map_location="cpu")
        if isinstance(obj, dict):
            state_dict = obj
            info_key = None
            for key in ("student_state_dict", "state_dict", "model"):
                if key in obj and isinstance(obj[key], dict):
                    state_dict = obj[key]
                    info_key = key
                    break
            info = f"epoch={obj.get('epoch', '?')}, val_acc={obj.get('val_acc', '?')}"
        else:
            state_dict = obj
            info = "direct"

        # 处理首层 channel 不匹配（3ch checkpoint → 1ch 模型 或反过来）
        model_sd = model.state_dict()
        if "feat.0.0.weight" in state_dict and "feat.0.0.weight" in model_sd:
            if state_dict["feat.0.0.weight"].shape != model_sd["feat.0.0.weight"].shape:
                ckpt_ch = state_dict["feat.0.0.weight"].shape[1]
                model_ch = model_sd["feat.0.0.weight"].shape[1]
                print(f"  [adapt] feat.0.0.weight: {ckpt_ch}ch → {model_ch}ch (mean pooling)")
                with torch.no_grad():
                    model_sd["feat.0.0.weight"].copy_(
                        state_dict["feat.0.0.weight"].mean(dim=1, keepdim=True)
                        if ckpt_ch > model_ch
                        else state_dict["feat.0.0.weight"].repeat(1, model_ch // ckpt_ch, 1, 1) / (model_ch // ckpt_ch)
                    )

        # 加载所有能匹配的参数
        loaded_count = 0
        for k, v in state_dict.items():
            if k in model_sd and model_sd[k].shape == v.shape:
                model_sd[k].copy_(v)
                loaded_count += 1
        model.load_state_dict(model_sd)

        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  [loaded {name}] {ckpt_path.name} ({info}) params={n_params:,}")
    return model


def _get_logits(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """统一提取 cls_logits（学生返回 (cls, reg) 二元组，教师返回单值）。"""
    out = model(x)
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


# ---------------------------
# 推理
# ---------------------------
def predict_one(model: torch.nn.Module, image_path: str,
                save_preview: bool = False,
                normalize_brightness: Optional[float] = None) -> Optional[dict]:
    img = preprocess_image(image_path, normalize_brightness=normalize_brightness)
    if img is None:
        return None
    with torch.no_grad():
        t = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        logits = _get_logits(model, t)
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
    }


# ---------------------------
# 文件列表
# ---------------------------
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


# ---------------------------
# 输出格式化
# ---------------------------
def fmt_pred(result: Optional[dict]) -> str:
    if result is None:
        return "READ_ERR"
    return f"{result['pred']}({result['conf']*100:4.0f}%)"


def run_compare(models: Dict[str, torch.nn.Module], image_paths: List[str],
                labels: Optional[List[int]] = None, save_preview_first: bool = False,
                normalize_brightness: Optional[float] = None):
    """对一批照片逐张对比各模型预测。"""
    names = list(models.keys())
    n = len(image_paths)
    print(f"\n{'='*90}")
    print(f"Comparing {len(names)} models on {n} image(s)")
    if normalize_brightness:
        print(f"Brightness normalization target: {normalize_brightness:.3f}")
    print(f"Models: {', '.join(names)}")
    print(f"{'='*90}")

    # 表头
    header = f"{'#':<4} {'Image':<32} " + " ".join(f"{nm:<22}" for nm in names)
    if labels is not None:
        header += f" {'GT':<5}"
    print(header)
    print("-" * len(header))

    # 收集结果用于汇总
    all_preds: Dict[str, List[int]] = {nm: [] for nm in names}
    all_correct: Dict[str, int] = {nm: 0 for nm in names}
    error_samples = []
    n_valid = 0

    for i, img_path in enumerate(image_paths, 1):
        fname = os.path.basename(img_path)[:30]
        gt = labels[i - 1] if labels else None

        row = f"{i:<4} {fname:<32} "
        preds_this = []
        any_err = False
        first_model = True
        for nm in names:
            res = predict_one(models[nm], img_path,
                              save_preview=(save_preview_first and first_model and i == 1),
                              normalize_brightness=normalize_brightness)
            first_model = False
            row += fmt_pred(res) + " " * (22 - len(fmt_pred(res)))
            if res is None:
                any_err = True
                continue
            preds_this.append(res["pred"])
            all_preds[nm].append(res["pred"])
            if gt is not None and res["pred"] == gt:
                all_correct[nm] += 1

        if gt is not None:
            row += f" {gt:<5}"
        print(row)

        if not any_err and gt is not None:
            n_valid += 1
            # 记录任何模型错误的样本
            wrong_models = [nm for nm, p in zip(names, preds_this) if p != gt]
            if wrong_models:
                error_samples.append((img_path, gt, dict(zip(names, preds_this))))

    # 汇总
    print(f"\n{'='*90}")
    print("SUMMARY")
    print(f"{'='*90}")
    if labels is not None and n_valid > 0:
        print(f"Valid samples (with GT): {n_valid}")
        print(f"\n{'Model':<24} {'Accuracy':<12} {'Predictions(0/1/2/3/4)'}")
        print("-" * 70)
        for nm in names:
            if not all_preds[nm]:
                continue
            acc = all_correct[nm] / max(len(all_preds[nm]), 1)
            counts = [all_preds[nm].count(c) for c in range(5)]
            print(f"{nm:<24} {acc*100:>6.1f}%       {counts}")
    else:
        print(f"\n{'Model':<24} {'Predictions(0/1/2/3/4)'}")
        print("-" * 50)
        for nm in names:
            if not all_preds[nm]:
                continue
            counts = [all_preds[nm].count(c) for c in range(5)]
            print(f"{nm:<24} {counts}")

    # 模型间一致率
    if len(names) >= 2:
        print(f"\n{'='*90}")
        print("MODEL AGREEMENT (all models predict the same class)")
        min_len = min(len(all_preds[nm]) for nm in names) if all(all_preds[nm] for nm in names) else 0
        if min_len > 0:
            agree = 0
            for i in range(min_len):
                ps = {all_preds[nm][i] for nm in names}
                if len(ps) == 1:
                    agree += 1
            print(f"  Agreement: {agree}/{min_len} ({agree/min_len*100:.1f}%)")

    if error_samples:
        print(f"\n{'='*90}")
        print(f"DISAGREEMENT / ERROR SAMPLES ({len(error_samples)})")
        print(f"{'='*90}")
        for img_path, gt, preds in error_samples:
            fname = os.path.basename(img_path)
            wrong = [nm for nm, p in preds.items() if p != gt]
            pred_str = " ".join(f"{nm}={p}" for nm, p in preds.items())
            print(f"  {fname} | GT={gt} | {pred_str} | wrong: {wrong}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare generalization across MCU student models on new photos."
    )
    parser.add_argument("--image", type=str, default="", help="single image path")
    parser.add_argument("--dir", type=str, default="", help="image folder (flat or with class subfolders)")
    parser.add_argument("--eval", action="store_true",
                        help="eval mode: expect class subfolders (0,1,2,3,4) under --dir")
    parser.add_argument("--models", type=str, default="",
                        help="comma-separated model names to test (default: v3_relu6,fd_mobilenet,fd_mobilenet_v2,simple_cnn). "
                             "Options: v3_relu6,fd_mobilenet,fd_mobilenet_v2,mobilenet_v2,simple_cnn,v3_baseline,v2_teacher")
    parser.add_argument("--save-preview", action="store_true", help="save preprocessed image preview")
    parser.add_argument("--normalize", type=float, default=None,
                        help="normalize brightness to target value (e.g. 0.39 to match training)")
    # checkpoint 覆盖（可选）
    parser.add_argument("--ckpt-v3-relu6", default=None)
    parser.add_argument("--ckpt-fd", default=None)
    parser.add_argument("--ckpt-cnn", default=None)
    parser.add_argument("--width-mult-v3-relu6", type=float, default=None)
    parser.add_argument("--width-mult-fd", type=float, default=None)
    parser.add_argument("--width-mult-cnn", type=float, default=None)
    args = parser.parse_args()

    # 选择要测的模型
    if args.models:
        names = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        names = ["v3_relu6", "fd_mobilenet", "simple_cnn"]

    print("Loading models...")
    models: Dict[str, torch.nn.Module] = {}
    for nm in names:
        ckpt_override = None
        wm_override = None
        if nm == "v3_relu6":
            ckpt_override = args.ckpt_v3_relu6
            wm_override = args.width_mult_v3_relu6
        elif nm == "fd_mobilenet":
            ckpt_override = args.ckpt_fd
            wm_override = args.width_mult_fd
        elif nm == "simple_cnn":
            ckpt_override = args.ckpt_cnn
            wm_override = args.width_mult_cnn
        m = build_and_load(nm, ckpt_override=ckpt_override, width_mult_override=wm_override)
        if m is not None:
            models[nm] = m

    if not models:
        print("[ERROR] no models loaded. Check checkpoint paths.")
        return

    # 收集图片
    if args.image:
        if not os.path.isfile(args.image):
            print(f"[ERROR] file not found: {args.image}")
            return
        run_compare(models, [args.image], labels=None,
                    save_preview_first=args.save_preview,
                    normalize_brightness=args.normalize)
        return

    if args.dir:
        if not os.path.isdir(args.dir):
            print(f"[ERROR] directory not found: {args.dir}")
            return
        if args.eval:
            samples = list_images_with_label(args.dir)
            if not samples:
                print("[ERROR] no eval samples. Expected subfolders: 0,1,2,3,4 or 0_no_cup..4_abnormal")
                return
            paths = [p for p, _ in samples]
            labels = [g for _, g in samples]
            run_compare(models, paths, labels=labels,
                        normalize_brightness=args.normalize)
        else:
            paths = list_images_flat(args.dir)
            if not paths:
                print(f"[ERROR] no images found in: {args.dir}")
                return
            run_compare(models, paths, labels=None,
                        save_preview_first=args.save_preview,
                        normalize_brightness=args.normalize)
        return

    print("No --image or --dir specified. Use --help for usage.")
    print("Example: python test_generalize.py --dir C:/photos/new_batch")


if __name__ == "__main__":
    main()
