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
- [completed] Diagnose the first QAT route and prove it quantized weights but not activations.
- [completed] Implement true signed-affine full-activation QAT and clean ST QDQ export.
- [completed] Run full QAT and verify the exact ONNX: val remains high but external class 2 collapses.
- [completed] Localize harmful activation QDQ boundaries: shared pre/post ReLU6 observers add 19 coarse quantizers.
- [completed] Implement ST-aligned ReLU6 QAT topology and verify graph/backward/export contracts.
- [completed] Train the ST-aligned QAT model and verify val, `teste`, and graph structure.
- [in_progress] Confirm ST Developer Cloud recognizes/benchmarks the ST-compatible artifact; local ST Edge AI analyze and host validation now pass.

## Baseline Facts
- Float raw external accuracy: 592/624 = 94.87%.
- Per-channel INT8 classifier-only external accuracy: 466/624 = 74.68%.
- Per-channel INT8 internal val accuracy: 798/813 = 98.15%.
- Per-tensor INT8 is unusable; increasing calibration to 500 did not solve the issue.
- Removing the regression head did not improve classifier-only PTQ accuracy.
- Full-activation QAT clean QDQ: internal raw `98.15%`, external raw `81.41%`; true class 2 is `24/123`, with `99` samples becoming class 1.
- ST-aligned QAT clean QDQ: internal deploy `480/486 = 98.77%`, external deploy `609/624 = 97.60%`, and the graph has 49 activation Q nodes with no BatchNormalization/Div.
- The separate 35-image root hard set remains weak for both models: float raw `68.57%`, aligned-QAT raw `65.71%`. This is a baseline low/half boundary problem, not a new quantization collapse.
- The original aligned QDQ artifact reproducibly crashes ST analysis with `list index out of range`; the ST-compatible artifact fixes this locally and is the only QAT ONNX that should be uploaded.
- ST C-model simulation on all 624 external images reaches raw `590/624 = 94.55%` and deploy `603/624 = 96.63%`.

## Errors Encountered
- Session catchup default path under `.codex` was absent; actual skill is under `.agents`.
- `rg.exe` was present but denied execution in the current shell; source searches use PowerShell `Select-String` as fallback.
- QAT dry-run ONNX export attempt 1: active fake-quant observers emitted unsupported `aten::copy`; next attempt will disable observers before export.
- Local ORT quantizer import failed due environment version mismatch (`onnxruntime 1.23.2` vs `onnx 1.14.0`); do not mutate the working Python environment blindly.
- Planning record patch initially targeted an error section in the wrong file; no project code was affected and the patch was corrected against current contents.
- First calibration-comparison command used an insufficient timeout and was terminated; rerun with a proper timeout completed successfully.
- First narrow-percentile scan also used an insufficient timeout and was terminated; rerun completed with the intended parameters.
- Initial full-QAT guard expected 50 unique activation fake-quant modules; FX shares observers across residual paths, so the actual unique count is 48 (78 graph insertion points). Guard corrected to reject only counts below 40.
- Direct ONNX-layer Conv/BN folding accumulated floating-point order differences and changed random-sample decisions; that route was removed. Conv/BN is now folded in the PyTorch export module before ONNX generation.
- Final graph-contract check was initially launched in parallel with artifact generation and read before the file existed; rerunning it after generation passed.
- Rewriting all ReLU6 QDQ scales directly in the already-trained QAT ONNX collapsed accuracy; existing weights have adapted to the old coarse scales, so observer alignment must happen before retraining from the float baseline.
- First ST compatibility cleanup was applied before ORT optimization, which restored the invalid scalar `axis=1`; moved final canonicalization after optimization.
- The second cleanup pass initially generated duplicate initializer names; unique whole-graph naming fixed the checker error without touching model values.
