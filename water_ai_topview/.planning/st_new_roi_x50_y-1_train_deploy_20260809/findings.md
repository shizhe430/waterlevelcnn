# Findings

## Baselines
- PC repository: `C:\Users\heshizhe\Desktop\cnntry`, branch `feat/mcu-friendly-student`, HEAD `844d6c9`.
- H7 target repository: `C:\Users\heshizhe\Desktop\STM32\H7serial`, branch `codex/dual-ov2640-face-prototype`, baseline commit `eafad9e`.
- Stable legacy ST pure INT8 model: `workspace/v3_w05_origline_plus_newdata_qat_st_pure_int8.onnx`.
- Stable P4 source model: `workspace/v3_w05_p4_fixed_roi_28_18_qat_espdl_qdq.onnx`.
- New ST raw images: `C:\Users\heshizhe\Desktop\STM32\H7serial\imagennew`.

## New ST Source Audit From Prior Session
- 2,175 valid 320x240 JPEGs, no corrupt files, no exact duplicates, no JSON.
- Counts: class0=108, class1=664, class2=504, class3=500, class4=399.
- Exclude 28 `light0500` class-1 files; retained total 2,147.
- Retained lighting mix: 80=296, 180=1500, 320=351.
- Filename predictions are not labels; parent folders are ground truth.

## Deployment Status
- Hardware is connected for collection only. The existing stable model remains installed; new-model live inference is deferred.

## Dataset And Visual QA
- New ST compliant source: 2,147 images after excluding 28 `light500` images.
- Time thinning and whole-segment assignment selected 858 images: train 554, val 131, external test 173.
- No segment crosses train/val/external splits.
- New ST train counts are `[24,167,131,132,100]`; the class-balanced domain sampler must compensate for class-0 scarcity.
- Visual inspection passed for low/half/full across all three final input domains.
- New ST source ROI center `(210,119)` and final ROI center `(112,112)` retain the complete cup rim, water surface, and cup body after shift, CLAHE, crop, and mask.
- Class-0 holdout is segment-disjoint but comes from one short capture session, so its independence is weaker than classes 1-4.
- New ST visual material is dominated by one common paper-cup shape. Three additional cup types, 100 images each, are required before claiming cup-shape generalization.
- The extension domain is intentionally weighted to 15% of the new-ST domain, while the common paper-cup domain remains 85%; old ST and P4 remain separate regression/variation domains.

## Collection Firmware
- H7serial `APP_MODE_AI_VISUAL` with ROI `(50,-1)` and fill `180` compiled and flashed successfully on 2026-08-10.
- STM32CubeProgrammer verified `Release/H7serial.elf` on STM32H743 at `0x08000000`; live new-model inference was not evaluated in this step.
