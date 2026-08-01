# Dataset Framework

## Current Policy
- Keep the existing ST stable data and current training scripts unchanged.
- Put all new P4 fixed-ROI captures under `dataset_sources/p4_fixed_roi_28_22/raw_all/`.
- Split P4 data only after collection, then build P4-specific processed sets.
- Do not mix P4 validation/test data into ST test sets.

## Directory Map

```text
water_ai_topview/
|-- dataset_sources/
|   |-- common_base/
|   |   |-- label_0_no_cup/
|   |   |-- label_1_low/
|   |   |-- label_2_half/
|   |   |-- label_3_full/
|   |   `-- label_4_abnormal/
|   |-- st_stable_external/
|   |   |-- label_0_no_cup/
|   |   |-- label_1_low/
|   |   |-- label_2_half/
|   |   |-- label_3_full/
|   |   `-- label_4_abnormal/
|   `-- p4_fixed_roi_28_22/
|       |-- raw_all/
|       |   |-- label_0_no_cup/
|       |   |-- label_1_low/
|       |   |-- label_2_half/
|       |   |-- label_3_full/
|       |   `-- label_4_abnormal/
|       |-- train/
|       |-- val/
|       `-- external_test/
|-- processed/
|   |-- st_train/
|   |-- st_val/
|   |-- p4_train/
|   |-- p4_val/
|   `-- p4_external_test/
`-- eval_reports/
    |-- st_external/
    |-- p4_external/
    `-- old_distribution_regression/
```

## Legacy Paths Kept for Compatibility
- `dataset_train/` and `dataset_val/` stay as the original ST split.
- `processed_dataset_v3_selected_train_plus_newdata/` and `processed_dataset_v3_selected_test_keep/` stay usable by the current training scripts.
- `build_origline_plus_newdata.py` still defaults to the legacy extra-data path until the new P4 data is ready.

## New P4 Data Placement
- Put all newly captured P4 images and metadata into `dataset_sources/p4_fixed_roi_28_22/raw_all/label_*/`.
- Use the fixed P4 board ROI: `X=28`, `Y=22`.
- Capture every class in the same board, camera, lighting, cup placement, and preprocessing chain used by deployment.
- Recommended target per class: 500 frames total, later split into about 350 train, 75 val, and 75 P4 external test.

## Notes
- P4 images should be captured with the fixed ROI and camera configuration already verified on the board.
- Keep one external test set reserved for P4 only.
- Keep one separate holdout for old/ST regression checks if retraining with P4 data.
- Do not use P4 external test images for training or calibration.
