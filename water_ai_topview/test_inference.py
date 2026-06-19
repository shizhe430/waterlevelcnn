# -*- coding: utf-8 -*-
"""
Legacy PyTorch inference script for the old WaterCNN pipeline.

Current project direction:
- Teacher: trained MobileNetV2 variant (Keras)
- Student: MobileNetV3Small(minimalistic=True) (Keras)
- Final deployment export: pure float32 SavedModel / ONNX for ST Edge AI

This file is retained for backward compatibility only and is not the
primary inference path for the new teacher-student training workflow.

用法（旧流程）：
1) 单张图片：
   python test_inference.py --image "dataset/2/test.jpg"

2) 文件夹批量推理（不带真值，仅输出预测）：
   python test_inference.py --dir "my_test_images"

3) 按类别子文件夹评估（有真值，输出准确率/混淆矩阵）：
   目录结构示例：
   my_testset/
     0_no_cup/
     1_low_water/
     2_half/
     3_full/
     4_abnormal/
   python test_inference.py --dir "my_testset" --eval
"""

import argparse
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from preprocess import preprocess_image
from train import WaterCNN

LABEL_TEXT = [
    "0: 无杯",
    "1: 低水位（空杯+少杯）",
    "2: 半杯",
    "3: 满杯",
    "4: 异常（手部遮挡/杯子倾倒）",
]

CLASS_FOLDERS = {
    "0_no_cup": 0,
    "1_low_water": 1,
    "2_half": 2,
    "3_full": 3,
    "4_abnormal": 4,
    # 兼容仅数字目录
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
}

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_model(model_path: str = "models/water_cnn_final.pth") -> Optional[WaterCNN]:
    if not os.path.isfile(model_path):
        print(f"未找到模型文件: {model_path}，请先训练")
        return None
    model = WaterCNN()
    state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def predict_one(
    model: WaterCNN,
    image_path: str,
    post_12_swap: bool = False,
    post_12_thr: float = 0.75,
    tta_brightness: bool = False,
) -> Optional[Tuple[int, int, List[int], float]]:
    img = preprocess_image(image_path)
    if img is None:
        return None

    with torch.no_grad():
        if tta_brightness:
            br_scales = (0.95, 1.0, 1.05)
            prob_sum = None
            cls_sum = None
            reg_sum = None
            for s in br_scales:
                img_s = np.clip(img * s, 0.0, 1.0).astype(np.float32)
                t = torch.tensor(img_s, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                cls_s, reg_s = model.forward_aux(t)
                prob_s = torch.softmax(cls_s, dim=1)
                prob_sum = prob_s if prob_sum is None else (prob_sum + prob_s)
                cls_sum = cls_s if cls_sum is None else (cls_sum + cls_s)
                reg_sum = reg_s if reg_sum is None else (reg_sum + reg_s)
            prob = prob_sum / float(len(br_scales))
            cls_out = cls_sum / float(len(br_scales))
            reg_out = reg_sum / float(len(br_scales))
        else:
            t = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            cls_out, reg_out = model.forward_aux(t)
            prob = torch.softmax(cls_out, dim=1)

    top2_prob, top2_idx = torch.topk(prob, k=2, dim=1)
    pred = int(top2_idx[0, 0].item())
    pred_conf = float(top2_prob[0, 0].item())
    second = int(top2_idx[0, 1].item())

    # 仅针对 1/2 类互混做安全后处理：
    # top1、top2 都在 {1,2} 且 top1 置信度低于阈值时，切换到 top2。
    if post_12_swap:
        if pred in (1, 2) and second in (1, 2) and pred_conf < post_12_thr:
            pred = second
            pred_conf = float(top2_prob[0, 1].item())

    conf = int(round(pred_conf * 100.0))
    raw = cls_out.squeeze(0).detach().cpu().numpy().tolist()
    raw_i = [int(round(v * 100.0)) for v in raw]
    reg_val = float(reg_out.squeeze(0).item())
    return pred, conf, raw_i, reg_val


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
        if not os.path.isdir(sub_path):
            continue
        if sub not in CLASS_FOLDERS:
            continue
        gt = CLASS_FOLDERS[sub]
        for name in sorted(os.listdir(sub_path)):
            p = os.path.join(sub_path, name)
            if os.path.isfile(p) and name.lower().endswith(IMG_EXTS):
                samples.append((p, gt))
    return samples


def run_single(
    model: WaterCNN,
    image_path: str,
    post_12_swap: bool,
    post_12_thr: float,
    tta_brightness: bool,
):
    ret = predict_one(
        model,
        image_path,
        post_12_swap=post_12_swap,
        post_12_thr=post_12_thr,
        tta_brightness=tta_brightness,
    )
    if ret is None:
        print(f"{image_path} -> 读取失败")
        return
    pred, conf, raw_i, reg_val = ret
    print(f"{image_path} -> pred={pred} ({LABEL_TEXT[pred]})  reg={reg_val:.3f}")
    raw_text = ",".join(str(v) for v in raw_i)
    print(f"class={pred} conf={conf}% reg={reg_val:.3f} raw=[{raw_text}]")


def run_dir_no_eval(
    model: WaterCNN,
    root: str,
    post_12_swap: bool,
    post_12_thr: float,
    tta_brightness: bool,
):
    files = list_images_flat(root)
    if not files:
        print("目录下未找到图片文件")
        return
    for p in files:
        ret = predict_one(
            model,
            p,
            post_12_swap=post_12_swap,
            post_12_thr=post_12_thr,
            tta_brightness=tta_brightness,
        )
        if ret is None:
            print(f"{p} -> 读取失败")
        else:
            pred, conf, raw_i, reg_val = ret
            print(f"{p} -> pred={pred} ({LABEL_TEXT[pred]})  reg={reg_val:.3f}")
            raw_text = ",".join(str(v) for v in raw_i)
            print(f"class={pred} conf={conf}% reg={reg_val:.3f} raw=[{raw_text}]")


def run_dir_eval(
    model: WaterCNN,
    root: str,
    post_12_swap: bool,
    post_12_thr: float,
    tta_brightness: bool,
):
    samples = list_images_with_label(root)
    if not samples:
        print("未发现可评估样本，请按 0_no_cup..4_abnormal（或 0..4）子文件夹放图")
        return

    conf = np.zeros((5, 5), dtype=np.int64)
    total = 0
    correct = 0

    for p, gt in samples:
        ret = predict_one(
            model,
            p,
            post_12_swap=post_12_swap,
            post_12_thr=post_12_thr,
            tta_brightness=tta_brightness,
        )
        if ret is None:
            print(f"{p} -> 读取失败，跳过")
            continue
        pred, conf_pct, raw_i, reg_val = ret
        conf[gt, pred] += 1
        total += 1
        correct += int(pred == gt)
        print(f"{p} -> gt={gt} pred={pred} ({LABEL_TEXT[pred]})  reg={reg_val:.3f}")
        print(f"class={pred} conf={conf_pct}% reg={reg_val:.3f} raw=[{raw_i[0]},{raw_i[1]},{raw_i[2]},{raw_i[3]},{raw_i[4]}]")

    if total == 0:
        print("没有有效样本")
        return

    acc = correct / total
    per_cls = []
    for i in range(5):
        row_sum = int(conf[i].sum())
        if row_sum > 0:
            per_cls.append(f"{i}:{conf[i, i] / row_sum:.3f}")
        else:
            per_cls.append(f"{i}:nan")

    print("\n===== 测试集评估结果 =====")
    print(f"samples={total}  acc={acc:.4f}  per_cls=[{' '.join(per_cls)}]")
    print("conf_mat rows=true cols=pred")
    for r in range(5):
        print(f"  {r}: {conf[r].tolist()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default="", help="单张图片路径")
    parser.add_argument("--dir", type=str, default="", help="图片目录")
    parser.add_argument("--eval", action="store_true", help="按类别子文件夹评估")
    parser.add_argument("--model", type=str, default="models/water_cnn_final.pth", help="模型路径")
    parser.add_argument("--post_12_swap", action="store_true", help="启用 1/2 类低置信互换后处理")
    parser.add_argument("--post_12_thr", type=float, default=0.75, help="1/2 类后处理阈值（默认 0.75）")
    parser.add_argument("--tta_brightness", action="store_true", help="启用亮度 TTA（0.95/1.0/1.05 三次推理平均）")
    args = parser.parse_args()

    model = load_model(args.model)
    if model is None:
        return

    if args.image:
        run_single(model, args.image, args.post_12_swap, args.post_12_thr, args.tta_brightness)
        return

    if args.dir:
        if not os.path.isdir(args.dir):
            print(f"目录不存在: {args.dir}")
            return
        if args.eval:
            run_dir_eval(model, args.dir, args.post_12_swap, args.post_12_thr, args.tta_brightness)
        else:
            run_dir_no_eval(model, args.dir, args.post_12_swap, args.post_12_thr, args.tta_brightness)
        return

    # 默认示例
    default_path = "dataset/2/test.jpg"
    print("未传参数，使用默认单图测试:")
    run_single(model, default_path, args.post_12_swap, args.post_12_thr, args.tta_brightness)


if __name__ == "__main__":
    main()
