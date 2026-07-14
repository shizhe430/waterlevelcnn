# Date-Split Workflow

This keeps the current MCU-friendly model structure and changes the data split
and evaluation flow first.

## Current policy

- One date means one environment.
- No date may appear in both train and validation.
- External test is kept completely outside the train/val loop.

## Current validation-only dates

- `20260510`
- `20260520`
- `20260525`

These dates were chosen so validation still covers all five classes while
keeping more training samples for the main water-level classes `1/2/3`.

## Rebuild the split

```bash
python rebuild_date_split.py
```

Outputs:

- raw train: `dataset_by_date_train`
- raw val: `dataset_by_date_val`
- processed train: `processed_dataset_by_date_train`
- processed val: `processed_dataset_by_date_val`
- preview train: `processed_preview_by_date_train`
- preview val: `processed_preview_by_date_val`
- manifest: `workspace/date_split_manifest.json`

## Train without changing the inference graph

Example:

```bash
$env:REVIEWED_ROOT='processed_dataset_by_date_train'
$env:REVIEWED_VAL_ROOT='processed_dataset_by_date_val'
python train_distill_v3_w05_relu6.py
```

For the current experiment with the newly added training data, use the prepared
PowerShell launcher:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_train_plus_newdata.ps1
```

To test only whether the new added dataset helps the original training line,
without switching to the date-split validation line, use:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_train_origline_plus_newdata.ps1
```

## Evaluate the exported ONNX

```bash
python evaluate_onnx_sets.py --onnx workspace/v3_w05_final.onnx
```

This evaluates:

- internal date-split validation set
- external flat test folder `C:\Users\heshizhe\Desktop\teste`

The external folder uses the first character of each filename as the class id.
