# -*- coding: utf-8 -*-
"""测试单张原始照片（自动预处理 + ONNX推理）

用法：
    python test_single.py "C:/照片路径.jpg"

输出：
    pred=3 (满杯) reg=0.947
"""

import onnxruntime as ort, numpy as np, sys
from preprocess_v3 import preprocess_image

# 当前使用的 ONNX 模型文件
ONNX_PATH = 'workspace/v3_w05_origline_plus_newdata_tuned.onnx'

if len(sys.argv) < 2:
    print(f'用法: python {sys.argv[0]} "图片路径.jpg"')
    sys.exit(1)

path = sys.argv[1]
img = preprocess_image(path)
if img is None:
    print(f'无法读取: {path}')
    sys.exit(1)

x = img[np.newaxis, np.newaxis, :, :].astype(np.float32)
logits, reg = ort.InferenceSession(ONNX_PATH).run(None, {'input': x})
pred = logits[0].argmax()
reg_val = float(np.array(reg).flatten()[0])
names = ['无杯(0)', '低水(1)', '半杯(2)', '满杯(3)', '异常(4)']
print(f'pred={pred} ({names[pred]}) reg={reg_val:.3f}')
