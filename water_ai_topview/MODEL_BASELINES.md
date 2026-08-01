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

## 2026-07-15 STM32H743 Pure-INT8 QAT Baseline

Artifacts:
- deploy ONNX: `workspace/v3_w05_origline_plus_newdata_qat_st_pure_int8.onnx`
  - sha256: `64D934A0607BB3BADA1D6CE9494356F0DD2EA3185F02C65F0781383901321C18`
- QAT checkpoint: `workspace/best_v3_w05_origline_plus_newdata_qat_st_aligned.pth`
  - sha256: `9B486284E91BA265082A971581542338C334C05F1687CA2B9B56BA3FDB415A20`
- rollback QAT ONNX: `workspace/v3_w05_origline_plus_newdata_qat_st_compatible.onnx`

Accuracy with deploy thresholds `0.395/0.665`:
- internal val: `480/486 = 98.77%`
- external `teste` subdirectories: `609/624 = 97.60%`
- ST compiled C-model external result: `609/624 = 97.60%`
- separate 35-image root hard set: `21/35 = 60.00%`

X-CUBE-AI 10.2 STM32H7 analysis:
- model format: `ss/sa per channel`
- integer MACs: `99.8% smul_s8_s8`
- weights: `182,008 B`
- activations: `167,280 B`
- total RAM: `187,088 B`
- total Flash: `259,024 B`

Quantized tensor contract:
- input: int8, scale `0.003920059`, zero-point `-128`, shape `1x224x224x1`
- classification output: int8, scale `0.074205332`, zero-point `9`, shape `1x5`
- regression output: int8, scale `0.002708061`, zero-point `-128`, shape `1x1`

Deployment note:
- Deploy only the `qat_st_pure_int8.onnx` artifact. The intermediate
  `qat_st_compatible.onnx` has identical ONNX decisions but leaves 11 Conv
  layers in FP32 under X-CUBE-AI, increasing total RAM to `626,332 B`.
