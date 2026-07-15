# Quantized Accuracy Recovery Plan

## Goal
Recover INT8 ONNX accuracy on the fixed external `teste` set while preserving the existing float baseline and MCU inference graph/cost.

## Success Criteria
- Primary: quantized ONNX raw accuracy on the 624-image external subdir set approaches the float raw baseline of 94.87%.
- Internal validation remains near the current float result and no class collapses at the 1/2 boundary.
- No extra inference head or post-processing is required to recover classifier accuracy.

## Phases
- [completed] Inspect model graph, training path, and quantized-vs-float numerical drift.
- [completed] Rank recovery routes by expected accuracy, MCU cost, and implementation risk.
- [pending] Prepare the smallest concrete retraining route if evidence supports it.
- [pending] Verify scripts and leave one training command for the user if training is required.

## Baseline Facts
- Float raw external accuracy: 592/624 = 94.87%.
- Per-channel INT8 classifier-only external accuracy: 466/624 = 74.68%.
- Per-channel INT8 internal val accuracy: 798/813 = 98.15%.
- Per-tensor INT8 is unusable; increasing calibration to 500 did not solve the issue.
- Removing the regression head did not improve classifier-only PTQ accuracy.

## Errors Encountered
- Session catchup default path under `.codex` was absent; actual skill is under `.agents`.
- QAT dry-run ONNX export attempt 1: active fake-quant observers emitted unsupported `aten::copy`; next attempt will disable observers before export.
- Local ORT quantizer import failed due environment version mismatch (`onnxruntime 1.23.2` vs `onnx 1.14.0`); do not mutate the working Python environment blindly.
- Planning record patch initially targeted an error section in the wrong file; no project code was affected and the patch was corrected against current contents.
- First calibration-comparison command used an insufficient timeout and was terminated; rerun with a proper timeout completed successfully.
- First narrow-percentile scan also used an insufficient timeout and was terminated; rerun completed with the intended parameters.
