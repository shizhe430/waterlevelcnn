# Progress

- 2026-07-15: Started evidence-based INT8 accuracy recovery analysis.
- 2026-07-15: Confirmed prior baselines and recorded the failed calibration-only and cls-only routes.
- 2026-07-15: Inspected repository state; existing baseline files are dirty and will be preserved.
- 2026-07-15: Source search found no current QAT support.
- 2026-07-15: Compared float and ST QDQ graph structure and extracted all activation scales.
- 2026-07-15: Ran layerwise drift analysis on external boundary successes/failures; localized the decisive divergence to the pooled/shared-feature transition.
- 2026-07-15: Ran hybrid head/backbone numerical evaluation; proved that backbone quantization accounts for essentially all external accuracy loss.
- 2026-07-15: Confirmed FX QAT preparation works; first direct ONNX QDQ export exposed an observer-freezing issue.
- 2026-07-15: Confirmed frozen-observer QAT ONNX export works; identified clean BN folding as an export requirement.
- 2026-07-15: Compared MinMax, Percentile 99.9, and Entropy calibration; Percentile improved to 82.05% but remained far below float accuracy.
- 2026-07-15: Scanned percentile clipping; 99.45 reached 93.27% external accuracy, with explicit test-selection bias caveat.
- 2026-07-15: Cross-checked percentile 99.45 on internal val and root hard set; inconsistent performance confirms QAT as the main route.
- 2026-07-15: Completed evidence-based route ranking without modifying the existing model/training baseline.
- 2026-07-15: Committed the current float rollback point as `baseline: freeze float origline plus newdata tuned model` (`5ede2a2`).
- 2026-07-15: Added a separate QAT training/export path in `train_qat_v3_w05_origline_plus_newdata.py` and `run_train_qat_origline_plus_newdata.ps1`.
- 2026-07-15: Verified the new QAT route locally with py_compile, one-batch train/backprop, and direct QDQ ONNX smoke export.
- 2026-07-15: The current QDQ export is valid and runnable in ONNX Runtime, but still contains `BatchNormalization` and `Div` nodes from QAT Conv-BN modules.
