# Findings

## 2026-08-05 ESP-DL Export Audit
- The ESP-DL-aligned QDQ is valid: all 49 activation Q nodes use zero-point 0 and power-of-two scales. The conversion extractor was omitting 19 `Clip` and 5 `Relu` boundaries, so it mapped only 24 of 48 operation outputs and updated only 15 independent PPQ activation configs.
- Extending extraction to `Clip` and `Relu`, explicitly applying the input scale `2^-7`, and auditing all active PPQ configs yields 48 mapped activation operations and 37 mapped weight operations. The corrected PPQ executor scores `337/359 = 93.87%` on P4 validation with frozen board postprocessing.
- Recomputing every bias quantizer after applying QAT input and weight scales fixed the first-layer mismatch. The corrected debug package passes all embedded intermediate/output checks (`Model::test() = ESP_OK`).
- The final package scores `336/359 = 93.59%` on P4 validation, `335/355 = 94.37%` on sealed P4 external test, and `480/486 = 98.77%` on the old ST validation regression set using the exact frozen board postprocessing.
- Live production firmware classified the current half-cup scene correctly for `30/30` consecutive frames with no temporal smoothing. Raw head output was class 2 for 29 frames; one class-1 boundary frame was classified as class 2 by the same-frame regression head.
- Exact board-input replay against the source QDQ matched the board raw class for `30/30` diagnostic frames.

## Starting State
- P4 raw fixed-ROI dataset: 2,444 JPEGs.
- Segment-aware split: train 1,730; validation 359; external test 355.
- Per-class train counts: 145, 361, 379, 420, 425.
- Per-class validation counts: 29, 77, 79, 87, 87.
- Per-class external-test counts: 22, 76, 84, 87, 86.
- Fixed board ROI is `(X=28, Y=18)`; exact board-input replay previously proved P4/PC numerical alignment.
- Existing stable ST route and artifacts must remain unchanged.

## Decisions
- Treat the new P4 external test as sealed until model selection is complete.
- Fine-tune from the established high-accuracy source model rather than training a new architecture from scratch unless evidence requires it.

## Audit Discoveries
- Local `HEAD` and `origin/main` trees are identical; the ahead/behind state is commit-identity-only.
- Connected board is available as `USB-Enhanced-SERIAL CH343 (COM25)`.
- Main Python has PyTorch 2.0.1 CPU-only even though an RTX 4060 is present; training runtime must be measured before committing to a long run.
- Existing generic preprocessing and ESP-PPQ external evaluation use legacy OpenCV preprocessing, not the exact P4 fixed-ROI firmware path.
- `preprocess_p4like.py` can reproduce board grayscale/CLAHE/affine/int8 behavior, but its fixed ROI defaults to zero and must be called with the deployed offsets.
- Current P4 source defines ROI `(28,18)`, while the dataset framework and prior accepted geometry state `(28,22)`. This mismatch must be resolved before preprocessing or training.
- Git history shows `(28,18)` was committed as the final P4 deployment state on 2026-08-01, and the P4 viewer wrapper also uses `(28,18)`. New captures are raw JPEGs, so the stale source directory name does not alter their pixels.
- The old stable training set has per-class counts `[194,955,622,712,437]`; adding P4 train gives `[339,1316,1001,1132,862]`.
- SHA-256 audit found no duplicate JPEG content across P4 train, validation, and external-test splits.
- Board-aligned processing produced all 2,444 tensors with range `[0, 0.9921875]`; the combined training set contains 4,650 hard-linked NPY files and no duplicated storage.
- Current deployed P4 source ONNX baseline on P4 validation is only `36.49%` deploy accuracy; half and full recalls are both zero. Its old validation accuracy remains `98.15%`.
- Original tuned float baseline is similarly weak on P4 validation (`38.44%`) while retaining `98.97%` on old validation, proving a camera-domain generalization failure rather than a board-only postprocessing issue.
- Definitive float fine-tuning selected epoch 14: P4 validation deploy `347/359 = 96.66%`, per-class recalls `[1.000, 0.974, 0.924, 1.000, 0.954]`; old validation deploy remains `480/486 = 98.77%`.
- Exported float ONNX exactly reproduces the selected checkpoint validation metrics and has the expected 34 Conv / 3 Gemm dual-output graph.
- ESP-DL calibration set contains 500 P4-train-only tensors, balanced at 100 per class; no validation or external-test data is included.
- Official clean PPQ is not accurate enough: P4 validation deploy `214/359 = 59.61%`; old validation deploy `383/486 = 78.81%`. This candidate must not be deployed.
- New clean PPQ output contract is symmetric (`input exp=-7`, `logits exp=-3`, `reg exp=-7`), confirming firmware can use tensor exponents for this route, but accuracy rejection takes precedence.
- First QAT checkpoint exported successfully after the compatibility fix, but exact QDQ validation is only `329/359 = 91.64%`; half recall is `73.4%`, so it is not deployable.
- Second QAT pass selected epoch 10. Exact QDQ validation is `344/359 = 95.82%`, per-class `[1.000, 0.935, 0.924, 0.989, 0.966]`; old validation remains `479/486 = 98.56%`.
- Selected QDQ output contract: logits scale `0.0960204`, zero-point `4`; regression scale `0.00357649`, zero-point `-128`.
- Same-checkpoint QAT-weight float repack exported successfully (34 Conv-BN folds, 96 FakeQuant modules removed, SHA-256 `12da4a278d0795de6c795e2f87901a5d9d201d9e95228784dfe2c19388db89a4`). Without restored activation quantization it scores `90.53%` on P4 validation and `98.56%` on old validation; it is an ESP-DL conversion skeleton, not a deployment candidate by itself.
- Current QAT cleanup exposes 24 mappable op-output scales, while the prior successful P4 packaging route exposed 48. PPQ with all 24 activation scales scores only `71.31%`; also applying all 37 QAT weight scales scores `67.97%`. The deployment blocker is graph quantization-boundary/alignment equivalence, not calibration-set size.
- Folding 19 Clip and 5 ReLU nodes moves all 49 QDQ boundaries onto the 48 mappable source operations with zero ONNX output error and preserves `95.82%` P4 validation accuracy. However, PPQ rebuilt from the current float skeleton still reaches only `73.54%`; the same PPQ procedure on the prior stable QAT skeleton reaches `97.53%` old validation, so the tool is viable and the current float/QAT weight contract remains mismatched.
- Parameter baking raised current PPQ validation to `92.20%`, but half recall stayed at `81.0%`. Resumed dual-domain QAT then selected QDQ `94.99%` with no-FakeQuant validation only `91.64%`; it did not meet the deployment target and must not replace v2.
- Exact-input replay proved two independent deployment defects. The source QDQ predicts half (`raw=2`) on 9/10 captured frames, and the final PPQ executor also predicts half on 9/10, but the ESP-DL board runtime reports low (`raw=1`) on all 10 frames. This agrees with `Model::test() == ESP_FAIL` and proves the exported/runtime package does not reproduce the PPQ graph.
- Firmware decodes ESP-DL outputs with the source QDQ asymmetric scales, but the packaged tensors are symmetric power-of-two (`logits exponent=-3`, `reg exponent=-8`). Thus `reg_raw=127` should be about `0.496`, not `0.912`; this dequantization bug alone changes the final half result to full.
- The final ESP-DL graph declares `return %reg, %logits`, while embedded test values are generated with the requested list `["logits", "reg"]`. Name-based runtime output lookup is valid, but the reversed graph order is a specific exporter/self-test risk to verify.
- Directly projecting the affine QAT scales to ESP-DL-compatible power-of-two scales with zero offsets collapses validation to class 0 (`8.08%`), confirming that the weights must be trained under the deployable quantization grid rather than converted after affine QAT.
- Validation-only boundary optimization selected `class2_bias=-0.09`, `low_half_split=0.375`, and `raw_half_keep_reg=0.20`. On the frozen PPQ candidate this yields `94.43%` validation accuracy, `92.41%` half recall, and minimum per-class recall `90.91%`; these parameters are frozen before external-test evaluation.
- Reserved P4 external test scored `91.83%` after frozen postprocessing (half `90.48%`, full `95.40%`, abnormal `100%`, low `77.63%`). First live half-cup capture failed at `30/30 class=3`, consistently `raw=1` with `reg≈0.91`, indicating an output/runtime or exact-input mismatch rather than ordinary low/half threshold error.
