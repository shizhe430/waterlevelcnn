$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

python .\build_origline_plus_newdata.py

$env:REVIEWED_ROOT = "processed_dataset_v3_selected_train_plus_newdata"
$env:REVIEWED_VAL_ROOT = "processed_dataset_v3_selected_test_keep"

$env:QAT_INIT_CKPT = "workspace/best_v3_w05_origline_plus_newdata_tuned.pth"
$env:QAT_TEACHER_CKPT = "workspace/best_v3_w05_origline_plus_newdata_tuned.pth"
$env:QAT_STUDENT_CKPT = "workspace/best_v3_w05_origline_plus_newdata_qat_st_aligned.pth"
$env:QAT_RAW_ONNX = "workspace/v3_w05_origline_plus_newdata_qat_st_aligned_raw_qdq.onnx"
$env:QAT_ONNX = "workspace/v3_w05_origline_plus_newdata_qat_st_compatible.onnx"
$env:QAT_TRAIN_LOG_TXT = "workspace/train_log_v3_w05_origline_plus_newdata_qat_st_aligned.txt"

$env:QAT_EPOCHS = "20"
$env:QAT_BATCH_SIZE = "16"
$env:QAT_LEARNING_RATE = "1e-5"
$env:QAT_WEIGHT_DECAY = "1e-5"
$env:QAT_GRAD_CLIP_NORM = "1.0"
$env:QAT_TEMPERATURE = "2.0"
$env:QAT_KD_WEIGHT = "0.50"
$env:QAT_REG_WEIGHT = "0.15"
$env:QAT_REG_DISTILL_WEIGHT = "0.05"
$env:QAT_OBSERVER_WARMUP_EPOCHS = "2"
$env:QAT_FREEZE_BN_EPOCH = "3"
$env:QAT_EARLY_STOP_PATIENCE = "6"
$env:QAT_EARLY_STOP_MIN_EPOCH = "8"

Write-Host "Project root: $projectRoot"
Write-Host "Train set:    $env:REVIEWED_ROOT"
Write-Host "Val set:      $env:REVIEWED_VAL_ROOT"
Write-Host "Init ckpt:    $env:QAT_INIT_CKPT"
Write-Host "Teacher ckpt: $env:QAT_TEACHER_CKPT"
Write-Host "Checkpoint:   $env:QAT_STUDENT_CKPT"
Write-Host "Raw QDQ ONNX: $env:QAT_RAW_ONNX"
Write-Host "QDQ ONNX:     $env:QAT_ONNX"
Write-Host "Log:          $env:QAT_TRAIN_LOG_TXT"
Write-Host "Epochs:       $env:QAT_EPOCHS"
Write-Host "Batch size:   $env:QAT_BATCH_SIZE"
Write-Host "LR:           $env:QAT_LEARNING_RATE"
Write-Host "Observer warmup: $env:QAT_OBSERVER_WARMUP_EPOCHS"
Write-Host "Freeze BN:       $env:QAT_FREEZE_BN_EPOCH"

python .\train_qat_v3_w05_origline_plus_newdata.py
python .\fold_qat_activations_for_st.py

Write-Host "Pure INT8 ONNX: workspace/v3_w05_origline_plus_newdata_qat_st_pure_int8.onnx"
