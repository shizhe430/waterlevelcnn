# -*- coding: utf-8 -*-
"""测试整个文件夹中的图片"""
import onnxruntime as ort, numpy as np, os, sys
from preprocess_v3 import preprocess_image

ONNX_PATH = 'workspace/v3_w05_origline_plus_newdata_tuned.onnx'

if len(sys.argv) < 2:
    print(f'用法: python {sys.argv[0]} "文件夹路径"')
    sys.exit(1)

folder = sys.argv[1]
sess = ort.InferenceSession(ONNX_PATH)
names = ['无杯','低水','半杯','满杯','异常']

for p in sorted(os.listdir(folder)):
    if not p[0].isdigit():
        continue
    path = os.path.join(folder, p)
    img = preprocess_image(path)
    if img is None:
        print(f'{p}: 读取失败')
        continue
    x = img[np.newaxis, np.newaxis, :, :].astype(np.float32)
    logits, reg = sess.run(None, {'input': x})
    pred = logits[0].argmax()
    reg_val = float(np.array(reg).flatten()[0])
    true_c = int(p[0])
    mark = '✅' if pred == true_c else '❌'
    print(f'{mark} {p}: pred={pred}({names[pred]}) reg={reg_val:.3f}')
