# New ST ROI x50 y-1 Training and Deployment Plan

## Goal
Train a new ST water-level model for the black-shell, wide-view environment while retaining legacy ST and P4 data as domain variation, then atomically align the H7serial model, camera configuration, and preprocessing.

## Non-Negotiable Contracts
- Class IDs remain `0=no cup, 1=low, 2=half, 3=full, 4=abnormal`.
- Each source domain uses its own acquisition-time preprocessing contract before reaching common `1x224x224` model space.
- New ST transform is `aligned[y][x] = source[y - 1][x + 50]`, fill `180`, then CLAHE, pad 320x320, center crop 224x224, circular mask `(112,112), r=100`.
- `light500` images are quarantined and excluded from all splits.
- Split by capture session/batch/cup, never by random adjacent frame.
- Training cannot begin until visual preprocessing QA confirms low/half/full cups and water surfaces are correctly located in each domain ROI.
- Hardware inference is deferred until the collection is complete; the collection firmware itself is now flashed and live inference is not part of this data-capture step.
- Shut down the PC only after all feasible phases pass. On failure, keep it on and preserve diagnostics.

## Phases
- [completed] Audit repositories, source datasets, preprocessing implementations, toolchains, and rollback baselines.
- [completed] Implement versioned three-domain preprocessing contracts, manifests, and group-aware splits.
- [completed] Generate visual QA contact sheets and numeric preprocessing audits for old ST, new ST, and P4.
- [completed] Build domain-balanced training loaders and train/fine-tune the float model after the three-cup extension capture is added.
- [completed] Evaluate new ST val, sealed new ST external test, old ST regression, and P4 regression.
- [completed] Run ST-aligned QAT, export/fold pure INT8 ONNX, and verify graph, accuracy, memory, and flash.
- [completed] Replace H7serial waterlevel generated model plus new camera and ROI preprocessing as one deployment unit.
- [completed] Build, flash, and validate H7serial visual inference with the final model and calibrated low/half threshold.
- [completed] Prepare completion records and a repeatable field-adaptation workflow for the competition site.

## Acceptance Gates
- Visual QA contact sheets cover classes 1/2/3 in all three domains and show valid cup/water geometry inside the mask.
- New ST source test is independent from training/validation by capture group.
- New ST is the primary checkpoint criterion; legacy ST/P4 regressions remain reported and cannot silently collapse.
- ONNX reference and pure INT8 candidate use the same output order and class mapping.
- X-CUBE-AI analysis/build succeeds with no float Conv/Gemm fallback and fits the established H743 memory budget.
- H7serial Release build succeeds after model, camera, and preprocessing replacement.

## Final Result

- Final pure-INT8 ONNX: `workspace/waterlevel_st_roi_x50_y-1_fill180_clahe_r100_v4c_cupmix_live_empty_pure_int8.onnx`.
- Final QAT checkpoint: `workspace/best_waterlevel_st_roi_x50_y-1_fill180_clahe_r100_v4c_cupmix_live_empty_qat.pth`.
- Cube.AI and ONNX agree on all host comparison inputs with RMSE 0.
- Final deployed visual firmware uses low/half boundary `0.470`, half/full boundary `0.665`, and the production three-frame decision rejects all observed isolated false-half runs.
- Production integration requirements and field adaptation are documented in `ST_V4C_COMPLETION_RECORD_20260810.md` and `ST_FIELD_ADAPTATION_RUNBOOK.md`.

## Errors Encountered
- Planning catchup initially used the absent `.codex` install path; this machine installs the skill under `.agents`.
- The board is connected for collection only. The existing stable model was left in place; no new-model live inference claim is made.
