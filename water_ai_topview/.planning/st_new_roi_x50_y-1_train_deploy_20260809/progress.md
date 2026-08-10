# Progress

## 2026-08-09
- Created a dedicated scoped plan for the new ST black-shell/wide-view route.
- Locked the three-domain independent-preprocessing rule and visual QA gate before training.
- Identified `H7serial` as the integrated STM32H743 target project.
- Recorded dirty-worktree constraint: preserve unrelated PC and H7 changes.
- Adjusted acceptance because the board is not connected: offline deployment/build now, flash and live inference later.
- Added `prepare_st_new_multidomain.py` with the exact new ST shift/CLAHE/crop/mask contract.
- Quarantined `light500`, created group-aware splits, processed new ST tensors, and created combined float/QAT training roots.
- Inspected `preprocess_final_three_domains.png` and `preprocess_new_st_stages.png`; visual QA passed for classes 1/2/3 in old ST, P4, and new ST.
- Confirmed the new ST素材 is dominated by one common paper-cup shape; added `cup_extension_collection_contract.json` with 3x100 capture and low extension weight.
- Confirmed H7serial was configured for `APP_MODE_AI_VISUAL`, new SVGA view, ROI `(50,-1)`, and fill `180`.
- Built Release successfully and flashed/verified `Release/H7serial.elf` with STM32CubeProgrammer; left the existing model unchanged for collection.

## 2026-08-10

- Imported the three additional cup types as a lower-weight extension domain while retaining the common paper cup as the primary domain.
- Trained the multidomain float candidate and continued ST-aligned QAT from the established checkpoint.
- Diagnosed the 768 KB QDQ graph and Cube.AI mismatch as an ONNX node-name collision, not an inherent QAT memory increase.
- Renamed exported source nodes to `qat_export_source_NNNN`, folded the graph to a 282,298-byte pure-INT8 ONNX, and obtained 100% Cube.AI/ONNX host agreement with RMSE 0.
- Replaced the seven generated Cube.AI waterlevel files as one unit, built Release, flashed the board, and verified the normal JPEG visual path.
- Calibrated low/half thresholds from `0.395` to `0.470`. The final 100-frame low-water sequence contained no run of three false-half decisions.
- Verified final artifact hashes and created the completion record, deployment manifest, field dataset preparation script, incremental QAT wrapper, and competition-site runbook.
