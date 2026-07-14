# -*- coding: utf-8 -*-
"""验证 v3_w05_nose.onnx 的验证集精度 + 新照片泛化"""
import onnxruntime as ort, numpy as np, glob, sys, os

sess = ort.InferenceSession('workspace/v3_w05_nose.onnx')

# Part 1: 验证集精度
print('=' * 60)
print('PART 1: 验证集精度')
print('=' * 60)
for c in range(5):
    files = sorted(glob.glob(f'processed_dataset_v3_selected_test/{c}/*.npy'))
    if not files:
        continue
    ok = 0
    for f in files:
        arr = np.load(f).astype(np.float32)
        x = arr[np.newaxis, np.newaxis, :, :]
        out = sess.run(None, {'input': x})
        if out[0][0].argmax() == c:
            ok += 1
    print(f'  class {c}: {ok}/{len(files)} = {ok/len(files)*100:.2f}%')

# Part 2: 新照片泛化
test_dir = "C:/Users/heshizhe/Desktop/teste"
if os.path.isdir(test_dir):
    print()
    print('=' * 60)
    print('PART 2: 新照片泛化')
    print('=' * 60)
    from preprocess_v3 import preprocess_image
    photos = sorted(glob.glob(os.path.join(test_dir, '*.*g')))  # jpg/png
    for p in photos:
        name = os.path.basename(p)
        img = preprocess_image(p, normalize_brightness=None)
        if img is None:
            print(f'  {name}: READ ERROR')
            continue
        x = img[np.newaxis, np.newaxis, :, :]
        out = sess.run(None, {'input': x.astype(np.float32)})
        logits, reg_arr = out[0][0], out[1]
        reg_val = reg_arr[0][0] if reg_arr.ndim == 2 else reg_arr[0]
        pred = logits.argmax()
        conf = np.max(np.exp(logits) / np.sum(np.exp(logits)))
        names = ['无杯(0)', '低水(1)', '半杯(2)', '满杯(3)', '异常(4)']
        # 从文件名判断真实类（首数字）
        true_label = int(name[0]) if name[0].isdigit() else -1
        mark = '✅' if pred == true_label else '' if true_label >= 0 else ''
        print(f'  {mark} {name}: pred={pred} {names[pred]} conf={conf*100:.1f}% reg={reg_val:.3f}')
else:
    print(f'\n测试目录不存在: {test_dir}')
