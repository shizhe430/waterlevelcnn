$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

python .\build_origline_plus_newdata.py

$env:REVIEWED_ROOT = "processed_dataset_v3_selected_train_plus_newdata"
$env:REVIEWED_VAL_ROOT = "processed_dataset_v3_selected_test_keep"
$env:PRETRAINED_CKPT = "workspace/best_v3_w05_relu6_distill.pth"
$env:STUDENT_CKPT = "workspace/best_v3_w05_origline_plus_newdata.pth"
$env:STUDENT_ONNX = "workspace/v3_w05_origline_plus_newdata.onnx"
$env:TRAIN_LOG_TXT = "workspace/train_log_v3_w05_origline_plus_newdata.txt"
$env:LEARNING_RATE = "5e-5"
$env:EPOCHS = "20"
$env:BATCH_SIZE = "32"

Write-Host "Project root: $projectRoot"
Write-Host "Train set:    $env:REVIEWED_ROOT"
Write-Host "Val set:      $env:REVIEWED_VAL_ROOT"
Write-Host "Pretrained:   $env:PRETRAINED_CKPT"
Write-Host "Checkpoint:   $env:STUDENT_CKPT"
Write-Host "ONNX:         $env:STUDENT_ONNX"
Write-Host "Log:          $env:TRAIN_LOG_TXT"
Write-Host "LR:           $env:LEARNING_RATE"
Write-Host "Epochs:       $env:EPOCHS"
Write-Host "Batch size:   $env:BATCH_SIZE"

python .\train_distill_v3_w05_relu6.py
