# P4 New-Data Training and Deployment Plan

## Goal
Train a P4-specific model with the deployed fixed ROI `(28,18)` dataset, preserve the stable ST route, convert the selected model to ESP-DL, flash the connected ESP32-P4, and verify the live half-cup result.

## Success Criteria
- No filename or content overlap across P4 train, validation, and external test splits.
- Selected model is chosen using P4 validation only; P4 external test is evaluated once after selection.
- P4 external-test accuracy and per-class recalls are reported, with no collapse of low/half to no-cup or abnormal.
- Old ST external data is evaluated as a regression set and the stable ST artifact is unchanged.
- ESP-DL conversion agrees with the selected PC ONNX on the reserved P4 external test and exact board inputs.
- Firmware builds, flashes to the connected board, and live half-cup inference is stable and correct over consecutive frames.

## Phases
- [completed] Audit Git state, datasets, training scripts, model contracts, ESP-DL tooling, and connected hardware.
- [completed] Build the P4-specific train/validation inputs without touching reserved external test data.
- [completed] Train candidate model(s) from the validated source checkpoint with bounded, evidence-driven tuning.
- [completed] Evaluate PC checkpoint/ONNX on P4 validation, P4 external test, and old ST regression data.
- [completed] Convert the selected ONNX to ESP-DL and verify PC ONNX/ESP-DL agreement.
- [completed] Integrate the selected ESP-DL artifact, build, flash, and inspect live half-cup inference.
- [completed] Record artifacts, hashes, metrics, rollback points, and final deployment status.

## Constraints
- Keep ST stable datasets and deployment model untouched.
- Do not train on or calibrate with P4 `external_test`.
- Do not use temporal smoothing to conceal a per-frame model or preprocessing mismatch.
- Preserve JPEG decode and fixed ROI `(28,18)` preprocessing used by the board.
- Preserve unrelated local changes, including `.claude/settings.local.json`.

## Errors Encountered
- Formal export was first invoked with the system Python, which lacks `esp_ppq`; rerunning with the repository's pinned `.venv_espdl` interpreter succeeded.
- Planning catch-up was first attempted from the documented `.codex` path, but this installation stores the skill under `.agents`; rerun succeeded from the installed path.
- First float fine-tuning run reached `95.26%` P4 validation deploy accuracy at epoch 10, but the inherited safety-first checkpoint comparator retained epoch 2 at `77.72%`; P4-specific selection was corrected to maximize deploy accuracy while enforcing old validation >= 96%.
- Official clean PPQ conversion collapsed P4 validation from `96.66%` to `59.61%` and old validation from `98.77%` to `78.81%`; the candidate was rejected and QAT was activated.
- First P4 QAT run selected epoch 3 at `90.81%` P4 validation, then export failed because PyTorch 2.0.1 does not support the newer `torch.onnx.export(dynamo=...)` argument; the saved checkpoint is intact and the exporter was made version-compatible.
- First QAT-v2 ESP-DL packaging attempt used the pre-QAT float ONNX and matched only 5 activation scales with 19 missing; the candidate was rejected before board integration. Packaging must use a repacked float ONNX exported from the same QAT checkpoint.
- First repacked-float export attempt used `StudentEvalWrapper`, which has no `forward()` method; export was corrected to call the QAT student model directly because it already returns `logits, reg`.
- Same-checkpoint ESP-PPQ conversion mapped all 24 available QAT op scales with zero missing operations, but its internal P4 validation accuracy was only `71.31%`; adding all 37 QAT weight scales reduced accuracy to `67.97%`. Both candidates were rejected before firmware integration.
- Eight-epoch dual-domain QAT from v2 did not restore conversion robustness: selected QDQ validation was `94.99%`, while the no-FakeQuant domain remained `91.64%`. This candidate was rejected in favor of evaluating the supported higher-precision ESP-DL route.
- First live flash of the selected PPQ package produced `30/30 class=3` for the half-cup scene with contradictory `raw=1, reg≈0.91`; live acceptance failed and exact-input/self-test diagnostics were enabled before any further model decision.
