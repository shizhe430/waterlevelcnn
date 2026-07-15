# -*- coding: utf-8 -*-
"""测试单张原始照片，并分别报告原始与部署后分类。"""

from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

from evaluate_onnx_sets import board_style_class
from preprocess_v3 import preprocess_image


ONNX_PATH = Path(__file__).resolve().parent / "workspace" / "v3_w05_origline_plus_newdata_qat_st_compatible.onnx"
CLASS_NAMES = ["无杯", "低水", "半杯", "满杯", "异常"]


if len(sys.argv) < 2:
    print(f'用法: python {Path(sys.argv[0]).name} "图片路径"')
    sys.exit(1)

path = Path(sys.argv[1])
image = preprocess_image(path)
if image is None:
    print(f"无法读取: {path}")
    sys.exit(1)

session = ort.InferenceSession(str(ONNX_PATH))
outputs = session.run(None, {"input": image[np.newaxis, np.newaxis].astype(np.float32)})
logits = np.asarray(outputs[0]).reshape(-1)
reg = float(np.asarray(outputs[1]).reshape(-1)[0]) if len(outputs) >= 2 else None
raw_pred, deploy_pred = board_style_class(logits, reg, raw_argmax_only=False)
reg_text = "n/a" if reg is None else f"{reg:.3f}"

print(f"模型: {ONNX_PATH}")
print(f"原始分类: {raw_pred} ({CLASS_NAMES[raw_pred]})")
print(f"部署后分类: {deploy_pred} ({CLASS_NAMES[deploy_pred]})")
print(f"reg={reg_text}")
