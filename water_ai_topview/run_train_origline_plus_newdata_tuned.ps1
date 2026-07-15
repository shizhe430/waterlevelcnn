$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

python .\build_origline_plus_newdata.py

$env:REVIEWED_ROOT = "processed_dataset_v3_selected_train_plus_newdata"
$env:REVIEWED_VAL_ROOT = "processed_dataset_v3_selected_test_keep"
$env:PRETRAINED_CKPT = "workspace/best_v3_w05_origline_plus_newdata.pth"
$env:STUDENT_CKPT = "workspace/best_v3_w05_origline_plus_newdata_tuned.pth"
$env:STUDENT_ONNX = "workspace/v3_w05_origline_plus_newdata_tuned.onnx"
$env:TRAIN_LOG_TXT = "workspace/train_log_v3_w05_origline_plus_newdata_tuned.txt"

$env:LEARNING_RATE = "5e-5"
$env:EPOCHS = "30"
$env:BATCH_SIZE = "32"
$env:ALPHA = "0.7"
$env:REG_LOSS_WEIGHT = "0.15"
$env:ORDINAL_SMOOTHING = "0.05"
$env:KD_DISABLE_LAST_N = "8"
$env:EARLY_STOP_PATIENCE = "8"
$env:EARLY_STOP_MIN_EPOCH = "23"

$env:DEPLOY_LOW_HALF_SPLIT = "0.395"
$env:DEPLOY_HALF_FULL_SPLIT = "0.665"
$env:DEPLOY_RAW_HALF_KEEP_REG = "0.395"
$env:DEPLOY_RAW_FULL_KEEP_REG = "0.665"
$env:DEPLOY_FULL_LOGIT_BIAS = "0.000"

$env:AUG_GAMMA = "0.30"
$env:AUG_BRIGHTNESS = "0.15"
$env:AUG_CONTRAST = "0.15"
$env:AUG_ROTATE = "3.0"
$env:AUG_SHIFT = "3.0"
$env:AUG_BLUR_P = "0.20"
$env:AUG_NOISE_P = "0.20"
$env:AUG_OCCLUDE_P = "0.15"
$env:AUG_OCCLUDE_ON_NORMAL = "0"
$env:AUG_REFLECTION_P = "0.20"

Write-Host "Project root: $projectRoot"
Write-Host "Train set:    $env:REVIEWED_ROOT"
Write-Host "Val set:      $env:REVIEWED_VAL_ROOT"
Write-Host "Pretrained:   $env:PRETRAINED_CKPT"
Write-Host "Checkpoint:   $env:STUDENT_CKPT"
Write-Host "ONNX:         $env:STUDENT_ONNX"
Write-Host "Log:          $env:TRAIN_LOG_TXT"
Write-Host "Epochs:       $env:EPOCHS"
Write-Host "LR:           $env:LEARNING_RATE"
Write-Host "KD off last:  $env:KD_DISABLE_LAST_N"
Write-Host "Val metric:   deploy-style"

python .\train_distill_v3_w05_relu6.py
