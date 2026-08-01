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
- [completed] Confirm ST tooling recognizes the deploy artifact; local X-CUBE-AI analyze and compiled C-model validation pass.

## Pure-INT8 QAT Packaging Follow-up

### Goal
Preserve the accuracy benefit of the trained ST-aligned QAT checkpoint while packaging it into the same fully integer X-CUBE-AI execution pattern as the old PTQ model.

### Acceptance Criteria
- Exact candidate ONNX external `teste` deploy accuracy remains competitive with the current QAT artifact (`97.60%` ONNX reference).
- X-CUBE-AI reports no FP32 Conv MACs and `smul_s8_s8` close to the old PTQ result (`99.8%`).
- Activation memory returns to approximately `160-190 KB`; total RAM must fit internal STM32H743 SRAM without placing the AI activation arena in external SDRAM.
- Total Flash should return near the old PTQ range (`235-260 KB`) rather than the current mixed QAT result (`366 KB`).
- Existing training data, `teste`, float rollback artifacts, and current QAT artifacts remain unchanged.

### Phase 1: Pure-INT8 QAT Packaging
**Status:** complete

- [completed] Inspect QAT checkpoint format and reproduce the old ORT pure-INT8 packaging pipeline locally.
- [completed] Export a clean float inference ONNX from the best ST-aligned QAT-trained weights.
- [completed] Quantize the exported model with the existing 500-image calibration set using per-tensor and per-channel candidates.
- [completed] Evaluate the re-calibrated candidates on internal val and external `teste`; reject both for insufficient accuracy.
- [completed] Preserve trained QAT scales and remove only quantization-redundant Clip/ReLU nodes so ST can map Conv directly to INT8.
- [completed] Evaluate the activation-folded exact QAT ONNX on internal val, external `teste`, and the separate root hard set.
- [completed] Analyze the surviving candidate with X-CUBE-AI and select the pure-INT8, internal-RAM-fitting artifact.
- [completed] Update deployment/test script defaults and record the final model contract.

### Phase 2: ESP32-P4 ESP-DL Packaging
**Status:** complete

- [completed] Keep ESP-DL/ESP-PPQ in the isolated `.venv_espdl` environment.
- [completed] Re-evaluate the uploaded ESP-DL baseline on external `teste`: `551/624 = 88.30%`.
- [completed] Add QAT activation-scale override and dominated-master config update support to the conversion/evaluation scripts.
- [completed] Reject power-of-two projection and QAT weight overwrite candidates.
- [completed] Select `waterlevel_v3_qat_act_raw_dom.espdl`, external `teste` `606/624 = 97.12%`.
- [completed] Copy `.espdl/.info/.json/manifest` into the ESP32P4 project `models/` directory and record the rule in `docs/BLUEPRINT_RULE.md`.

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
- Planning skill catchup initially used its documented `.codex` path, but this installation is under `.agents`; rerunning from the installed path succeeded.
- `rg.exe` remains blocked by Windows access policy in this shell; repository searches continue with `Get-ChildItem | Select-String`.
- First packaging run found two shared FX FakeQuant aliases skipped by `named_children()` and the temporary ONNX package path also injected NumPy 2 into PyTorch. Module traversal now uses `_modules`; the next run will expose only ONNX 1.17, not its vendored NumPy.
- Re-calibrated QAT-weight PerTensor collapsed to `13.62%` external deploy accuracy; PerChannel reached only `91.67%` versus the current QAT reference `97.60%`. Both are rejected as final deployment models.
