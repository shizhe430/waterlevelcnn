# Findings

## Established Evidence
- ST Edge AI Core reproduces the cloud failure on the old aligned artifact: analysis stops with `TOOL ERROR: list index out of range`.
- Root causes in the QAT QDQ encoding were scalar activation Q/DQ nodes carrying `axis=1` and 37 INT32 bias DQ nodes omitting the optional zero-point that ST's parser expects as a third input.
- The compatible cleanup removes scalar activation axes, adds 37 explicit INT32 bias zero-points, merges 8 duplicate DQ nodes, and removes unused initializers. Its QDQ counts now match ST PTQ: 49 Q and 123 DQ.
- Local ST Edge AI `analyze` and host `validate` pass on `v3_w05_origline_plus_newdata_qat_st_compatible.onnx`; ST recognizes int8 input and both int8 outputs.
- ST analyze reports 17.83 MMAC, 282.98 KiB weights, 588.04 KiB activations, and 626,332 B total RAM estimate for the STM32H7 runtime summary.
- Full 624-image ST C-model execution gives raw `590/624 = 94.55%` and deploy `603/624 = 96.63%`, versus ONNX raw/deploy `595/624 = 95.35%` and `609/624 = 97.60%`.
- Thresholds selected only on the internal ST C-model validation set (`0.320/0.635`) overfit and reduce external deploy accuracy to `588/624`; keep production `0.395/0.665`.
- The final ST-aligned QAT ONNX reaches `595/624 = 95.35%` raw and `609/624 = 97.60%` with the production deploy policy on the external subdirectory set.
- Its exact internal ONNX result is `481/486 = 98.97%` raw and `480/486 = 98.77%` deploy.
- The aligned graph contract is confirmed on the trained artifact: 49 QuantizeLinear, 131 DequantizeLinear, 34 Conv, 3 Gemm, and no BatchNormalization or Div.
- The evaluator previously used stale `0.400/0.750/0.380/0.700` thresholds. Training uses `0.395/0.665/0.395/0.665`; the old full threshold falsely changed all full-cup predictions to half-cup in one evaluation.
- On the 35 root hard-set images, float raw/deploy are `68.57%/71.43%`; aligned QAT raw/deploy are `65.71%/60.00%`. Raw QAT differs by only one image, while the deploy regression policy is not robust on this small hard set.
- The external failure is concentrated around the low/half boundary, especially true class 1 becoming class 2.
- The same classification-only float graph matches dual-output raw argmax, so export correctness is established.
- The classification-only per-channel QDQ graph still gives 74.68% externally, so the regression head is not the cause.
- High internal INT8 validation with low external INT8 accuracy indicates quantization amplifies a fragile domain-dependent feature boundary.
- The trained full-activation QAT graph does not solve the domain boundary: external raw is `508/624 = 81.41%`, and postprocess is slightly worse at `501/624 = 80.29%`.
- Full-QAT external raw confusion is class2 `[0, 99, 24, 0, 0]`; postprocess is not the root cause.
- Exact graph mismatch found: full-QAT has 68 activation Q nodes versus ST PTQ's 49. Each ReLU6 path has QDQ both before and after clipping, with a shared observer; ST quantizes only the clipped output.
- Shared pre/post ReLU6 observers produce coarse clipped-output scales (`0.04-0.068` in several layers) instead of the expected `6/255 = 0.02353`, directly reducing bounded-activation precision.
- A post-training ONNX rewrite is invalid: changing 18 Conv-ReLU6 paths and scales after weights adapted to the old simulation dropped external raw to 22.76%. The correction must be present during QAT from the float checkpoint.
- FX graph rewrite now removes all 19 pre-ReLU6 fake-quant nodes and gives each post-ReLU6 output its own observer before training.
- The corrected smoke export has exactly 49 activation QuantizeLinear nodes, matching the ST PTQ topology, with no pre-ReLU6 fake quantizers.
- Corrected post-ReLU6 scales are `0.00890-0.02353`; bounded outputs now receive at least the expected 8-bit precision instead of the previous `0.04-0.068` coarse steps.
- One-batch forward/backward on the rewritten graph has finite gradients, and raw-to-clean ONNX remains exactly equivalent.

## Open Questions
- Which layer first develops material float-vs-QDQ activation drift?
- Are BatchNorm folding ranges or classifier weight/logit scales the dominant source?
- Can ONNX QDQ fine-tuning/QAT be implemented with the installed PyTorch stack and still export to ST-compatible ONNX?

## Repository State
- Existing user/workflow changes are present in the main training and evaluation scripts; preserve them.
- No existing QAT/FakeQuant implementation was found by source search.
- Current model is defined directly in `train_distill_v3_w05_relu6.py` and exported from the same class, which makes a separate fine-tuning script feasible without changing the baseline path.

## Graph Inspection
- Float classification-only graph: 34 Conv, 19 Clip, 5 Relu, 7 Add, 1 GAP, 2 Gemm.
- ST per-channel QDQ graph quantizes 46 activation tensors and all Conv/Gemm weights; it removes explicit Clip/Relu nodes by folding their ranges into QDQ tensors.
- Input scale is exactly `1/255`, so input dynamic range is not the obvious failure.
- Several early/mid residual tensors use coarse activation steps (`0.10` to `0.21`) versus clipped ReLU6 tensors near `6/255 = 0.02353`.
- This makes early feature loss a stronger hypothesis than classifier-head-only damage.

## Layerwise Drift on External Images
- Compared 30 boundary samples that are float-correct/INT8-wrong against 30 boundary samples correct in both models.
- Backbone QDQ drift grows progressively and is large, but its magnitude is nearly the same for the fail and correct groups.
- The groups separate sharply at the final shared 128-D feature after `GAP -> Linear -> ReLU6`: normalized error is `0.639` for failures versus `0.384` for successes; cosine similarity is `0.773` versus `0.938`.
- On failed samples, mean class 1/2 decision margin flips from `+1.79` in float to `-1.90` in INT8 (mean shift `-3.69`).
- This is a real representation-boundary flip, too large for a threshold-only correction.

## Hybrid Head/Backbone Experiment
- Float backbone features + quantized shared/classification head: `95.03%` external accuracy, essentially identical to the `94.87%` float baseline.
- Quantized backbone features + float shared/classification head: `74.36%`, essentially identical to the `74.68%` fully quantized model.
- Quantized backbone + float weights but quantized head activations: `74.68%`.
- Therefore classification-head weight/activation quantization is not the root cause. The loss is already present in backbone features at GAP.
- Calibration-size, output-head removal, threshold tuning, or head-only retraining cannot be the primary recovery route.
- The two technically credible routes are backbone QAT/fake-quant fine-tuning, or mixed precision that leaves sensitive backbone operations above INT8.

## QAT Feasibility
- PyTorch 2.0.1 `prepare_qat_fx` successfully prepares this exact model and fuses Conv-BN modules; 85 fake-quant modules are inserted.
- A custom signed 8-bit activation observer can match ST's signed activation convention, while per-channel symmetric weight observers match the useful ST setting.
- First direct ONNX export attempt failed because active observers emitted unsupported `aten::copy`; retry must freeze observers before export.
- Freezing observers before export succeeds and produces a valid ONNX with standard QDQ nodes. Direct QAT-to-ONNX is therefore technically possible in this environment.
- The dry-run graph still contains unfused BatchNorm/Div from QAT Conv-BN modules, so the production exporter must fold these or convert back to a clean deploy graph before X-CUBE-AI handoff.
- The trained QAT export has 37 Q/DQ pairs: they correspond to the 34 Conv and 3 Gemm weights. There is no full set of input/intermediate activation QDQ boundaries.
- Therefore the current high-accuracy QAT ONNX is a weight-fake-quantized, float-activation graph. This explains why ST reports `STAI_FORMAT_FLOAT`; its 94.55% external result is not evidence for full INT8 deployment accuracy.
- Every Conv uses the PyTorch QAT training-export pattern `Conv -> Div -> BatchNormalization`. For all 34 groups, the combined output multiplier differs from 1 by at most `2.38e-7`, so `Div+BN` can be folded into Conv without a meaningful numerical change.
- Root cause in the first QAT script: PyTorch 2.0.1's native backend rejects the configured `qint8` activation dtype, so `prepare_qat_fx` silently inserted zero activation fake-quant modules while still inserting 37 weight fake-quant modules.
- The corrected custom backend adds signed activation dtype support and produces 48 unique activation fake-quant modules (78 FX graph insertion points), plus all 37 weight fake-quant modules.
- Activations now use signed per-tensor affine quantization (`qint8`, typically zero-point `-128` after positive input calibration), matching ST's use of the full 256-level range for nonnegative ReLU/ReLU6 tensors. Weights remain signed symmetric per-channel.
- Export folds all 34 QAT Conv-BN modules in PyTorch, then emits full QDQ. The cleanup pass fixes PyTorch 2.0's shape-[1] per-tensor QDQ parameters and canonicalizes constant weights without changing outputs.
- Verified clean smoke graph: 34 Conv, 3 Gemm, 68 QuantizeLinear, 150 DequantizeLinear, no BatchNormalization/Div, direct input QuantizeLinear, and all 37 Conv/Gemm weights are int8 initializers feeding DequantizeLinear.
- ONNX cleanup equivalence on eight random inputs is exact (`max_abs_error=0`, zero argmax mismatches, zero regression error).
- The old `best_v3_w05_origline_plus_newdata_qat.pth` and `v3_w05_origline_plus_newdata_qat_qdq.onnx` remain weight-only QAT artifacts and must not be deployed as full INT8.
- Local calibration-method comparison is currently blocked in the main Python environment because `onnxruntime 1.23.2` expects a newer ONNX enum (`TensorProto.INT4`) than installed `onnx 1.14.0` provides.

## Calibration Algorithm Experiment
- Used an isolated temporary ONNX 1.17 package without modifying the project Python environment.
- Reproduced the ST per-channel model exactly with local MinMax calibration: `74.68%` and the identical confusion matrix.
- Entropy calibration is also `74.68%`.
- Percentile 99.9 improves external accuracy to `82.05%`; class 2 recovers fully, but class 1 remains poor (`36/141`, with `105` becoming class 2).
- Calibration clipping addresses some outlier-range damage but cannot by itself restore the float boundary.
- Broad scan results: 99.0=`84.62%`, 99.5=`89.58%`, 99.8=`86.06%`, 99.95=`86.06%`, 99.99=`84.13%`.
- Narrow scan results: 99.3=`91.19%`, 99.4=`91.51%`, 99.45=`93.27%`, 99.55=`88.94%`, 99.6=`87.66%`, 99.7=`87.18%`.
- Best observed 99.45 confusion recalls: class1 `120/141`, class2 `110/123`, class3 `142/144`, class4 `128/134`; class0 was previously stable.
- Important validity caveat: percentile was selected by inspecting the external `teste` results, so `93.27%` is a deployment-candidate diagnostic, not an unbiased generalization estimate. A fresh untouched set is required for final confirmation.
- Cross-set verification rejects 99.45 as the final solution: internal selected val is `464/486 = 95.47%`, while the 35-image root hard set falls to `20/35 = 57.14%`.
- The percentile candidate is useful only as a temporary fallback; its gain is not consistent enough for the required safety behavior.

## Ranked Recovery Routes
1. Full-backbone QAT initialized from the tuned float checkpoint, with per-channel symmetric weights and signed per-tensor activations matching ST. Keep the current float model frozen as the distillation teacher.
2. If QAT remains below target, run mixed-precision sensitivity testing and retain only the smallest sensitive backbone prefix/residual operations above INT8.
3. If mixed precision is too slow, retrain a quantization-friendlier graph with bounded residual outputs (for example post-add clipping) before considering a wider model.
4. Additional data should target low/half boundary transitions across sessions; do not mix `teste` into training or model selection.

## Recommended QAT Shape
- Fine-tune from the current best float checkpoint rather than train from scratch.
- Use a short observer warm-up, then freeze observers and BatchNorm statistics; continue low-LR fake-quant fine-tuning.
- Distill from the frozen current float student so QAT preserves the already-good external decision function.
- Select checkpoints on simulated-INT8 validation behavior, not float validation accuracy.
- Export a clean QDQ ONNX with frozen scales and evaluate that exact ONNX before X-CUBE-AI; do not run a second PTQ pass over the QAT model.
- Keep the regression head during QAT unless deployment explicitly drops it; it is only 128 extra weights/MACs and was proven not to cause the PTQ collapse.
- Checkpoint selection now starts only after both activation observers and BatchNorm statistics are frozen, preventing an unstable pre-freeze epoch from becoming the final deployment model.
