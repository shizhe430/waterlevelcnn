# -*- coding: utf-8 -*-
"""测试文件夹根目录中的图片，并分别报告原始与部署后分类。"""

from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

from evaluate_onnx_sets import board_style_class
from preprocess_v3 import preprocess_image


ONNX_PATH = Path(__file__).resolve().parent / "workspace" / "v3_w05_origline_plus_newdata_qat_st_compatible.onnx"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ["无杯", "低水", "半杯", "满杯", "异常"]


if len(sys.argv) < 2:
    print(f'用法: python {Path(sys.argv[0]).name} "文件夹路径"')
    sys.exit(1)

folder = Path(sys.argv[1])
if not folder.is_dir():
    print(f"文件夹不存在: {folder}")
    sys.exit(1)

session = ort.InferenceSession(str(ONNX_PATH))
raw_correct = 0
deploy_correct = 0
total = 0

for path in sorted(folder.iterdir()):
    if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
        continue
    if not path.name[:1].isdigit() or int(path.name[0]) not in range(len(CLASS_NAMES)):
        continue

    image = preprocess_image(path)
    if image is None:
        print(f"读取失败: {path.name}")
        continue

    outputs = session.run(None, {"input": image[np.newaxis, np.newaxis].astype(np.float32)})
    logits = np.asarray(outputs[0]).reshape(-1)
    reg = float(np.asarray(outputs[1]).reshape(-1)[0]) if len(outputs) >= 2 else None
    raw_pred, deploy_pred = board_style_class(logits, reg, raw_argmax_only=False)
    true_class = int(path.name[0])

    raw_correct += int(raw_pred == true_class)
    deploy_correct += int(deploy_pred == true_class)
    total += 1
    mark = "OK" if deploy_pred == true_class else "ERR"
    reg_text = "n/a" if reg is None else f"{reg:.3f}"
    print(
        f"{mark} {path.name}: gt={true_class} "
        f"raw={raw_pred}({CLASS_NAMES[raw_pred]}) "
        f"deploy={deploy_pred}({CLASS_NAMES[deploy_pred]}) reg={reg_text}"
    )

if total == 0:
    print("没有找到以 0-4 开头的图片文件。")
    sys.exit(1)

print(f"\n模型: {ONNX_PATH}")
print(f"原始分类准确率: {raw_correct}/{total} = {raw_correct / total * 100:.2f}%")
print(f"部署后准确率: {deploy_correct}/{total} = {deploy_correct / total * 100:.2f}%")
