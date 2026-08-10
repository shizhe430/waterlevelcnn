# ST Field Adaptation Runbook

This procedure is for a short, controlled model update after collecting competition-site data. Do not change the production model in place until every gate below passes.

## 1. Freeze The Current Baseline

Keep these rollback artifacts available before collecting data:

- v4c pure-INT8 ONNX and QAT checkpoint
- Cube.AI generated `waterlevel*` sources
- `H7serial_st_cupmix_v4c_lowhalf0470_ai_visual.hex`
- camera configuration, ROI `(50,-1)`, fill 180, CLAHE and mask parameters
- current validation manifests and completion record

Do not modify or relabel the existing legacy ST, P4, new-ST, new-cup, or live-hardset test splits.

## 2. Collect Field Data

Use the board's normal 320x240 JPEG visual stream. Save original JPEGs only, without a drawn ROI circle. Keep the production camera position, SVGA sensor view, light hardware, ROI and fill value unchanged.

Create five directories:

```text
label_0_no_cup
label_1_low
label_2_half
label_3_full
label_4_abnormal
```

Collect separate temporal sessions for each class. Include the actual exhibition lighting, nearby people, background movement, cup placement variation, reflections, and every cup that will be demonstrated. Prefer 100-200 useful frames per class from several sessions over thousands of adjacent frames.

Keep at least one complete late session per class sealed for external testing. Hard failures should be included, but do not copy the same or adjacent frames into train and test.

## 3. Prepare And Inspect

Run `prepare_st_field_adaptation.py` with a unique tag. The script:

- rejects `light500`
- groups by class, capture time and light phase
- thins adjacent frames
- creates segment-aware train/validation/external splits
- applies the exact ST preprocessing contract
- combines field training data with the frozen v4c multidomain baseline
- creates a contact sheet and manifest

Example:

```powershell
python .\prepare_st_field_adaptation.py `
  --source C:\field_data\competition_site `
  --tag competition_202608 `
  --field-train-weight 0.15
```

Open the generated contact sheet before training. Low, half and full cups must all remain inside the final circle, and the visible water surfaces must be plausible. Stop if ROI, camera view, JPEG dimensions or preprocessing are wrong.

## 4. Incremental QAT

Use the generated combined roots and resume from v4c. The default field route uses a small learning rate, frozen observers and frozen batch normalization:

```powershell
.\run_st_field_qat.ps1 `
  -TrainRoot processed\field_adapt_competition_202608\qat_train `
  -ValRoot processed\field_adapt_competition_202608\qat_val `
  -Tag competition_202608 `
  -RegressionRoots @(
    'processed\st_field_competition_202608\external_test',
    'processed\st_new_roi_x50_y-1_fill180_clahe_r100_v2\external_test',
    'processed\st_new_roi_x50_y-1_fill180_clahe_r100_v2_cup_extension\external_test'
  )
```

Do not train from scratch at the venue. Use 4-6 QAT epochs and stop on regression, not only field accuracy.

## 5. Acceptance Gates

The candidate must satisfy all of the following:

- field external test is independent and meets the required classes
- new-ST, new-cup, legacy ST and P4 regressions are reported
- no important domain drops by more than 2 percentage points without an explicit decision
- class 0 and class 4 safety behavior does not regress
- low/half/full confusion is evaluated with board thresholds `0.470/0.665`
- pure-INT8 ONNX contains the expected optimized graph and no redundant Clip/ReLU path
- Cube.AI host decisions match ONNX decisions
- generated output scales and zero points are copied into firmware
- Release build fits RAM/Flash and uses ordinary JPEG visual mode
- exact board input replay matches ONNX raw output
- live no-cup, low, half, full and abnormal sequences pass the production three-frame logic

## 6. Board Integration

Replace all seven generated `waterlevel*` C/header files as one unit. Never mix `waterlevel.c` from one model with `waterlevel_data_params.c` from another.

Verify these items before pump control:

- `APP_MODE_AI_VISUAL` for independent inference testing, then `APP_MODE_PUMP_CTRL` for the integrated workflow
- normal SVGA-to-320x240 JPEG camera configuration
- ROI `(50,-1)`, fill 180, CLAHE 8x8, center crop and radius-100 mask
- `CAMERA_AI_DUMP_INPUT_ONCE=0`, `CAMERA_AI_DUMP_ONLY=0`, gray-only stream disabled
- dataset light cycling disabled
- INT8 input uses `gray - 128`
- firmware output quantization matches the new Cube.AI report
- low/half threshold remains a documented board parameter, not an untracked tuning change
- three-frame state transition and five-frame regression window remain enabled

First test visual inference without the pump. Then test pump start, cup removal, abnormal obstruction, half stop and full stop separately. Keep the v4c HEX ready for immediate rollback.

## 7. Time-Saving Rule

At the competition site, collect and label data first. Do not spend time changing the architecture, input size, camera view or ROI unless the hardware geometry has actually changed. Most environment adaptation should be handled by a small corrective field domain and resumed QAT.
