# Model Baselines

## 2026-07-14 New Main Baseline

Code commit:
- `9dbbb52` `Add original-line plus newdata training flow`

Artifacts:
- `workspace/v3_w05_origline_plus_newdata.onnx`
- `workspace/best_v3_w05_origline_plus_newdata.pth`

Training route:
- Keep original reviewed split as validation
- Append `C:\Users\heshizhe\Desktop\新加数据集` only into train

External test:
- Root: `C:\Users\heshizhe\Desktop\teste`
- Accuracy: `540/623 = 86.68%`
- Confusion matrix rows=true cols=pred:
  - `0: [82, 0, 0, 0, 0]`
  - `1: [0, 75, 65, 0, 0]`
  - `2: [0, 3, 120, 0, 0]`
  - `3: [0, 0, 5, 139, 0]`
  - `4: [0, 9, 0, 1, 124]`

Compared with previous baseline:
- Previous ONNX: `workspace/v3_w05_final.onnx`
- Previous external test: `468/623 = 75.12%`
- Absolute gain: `+11.56%`
