[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$TrainRoot,
    [Parameter(Mandatory = $true)]
    [string]$ValRoot,
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9._-]+$')]
    [string]$Tag,
    [string[]]$RegressionRoots = @(),
    [string]$ResumeCheckpoint = 'workspace\best_waterlevel_st_roi_x50_y-1_fill180_clahe_r100_v4c_cupmix_live_empty_qat.pth',
    [string]$InitCheckpoint = 'workspace\best_waterlevel_st_roi_x50_y-1_fill180_clahe_r100_v3_cupmix_float.pth',
    [string]$TeacherCheckpoint = 'workspace\best_waterlevel_st_roi_x50_y-1_fill180_clahe_r100_v3_cupmix_float.pth',
    [int]$Epochs = 6,
    [double]$LearningRate = 2e-6,
    [int]$BatchSize = 16,
    [switch]$SkipCubeAI
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

function Resolve-RequiredPath([string]$PathValue) {
    $resolved = Resolve-Path -LiteralPath $PathValue -ErrorAction Stop
    return $resolved.Path
}

function Assert-ClassFolders([string]$DatasetRoot) {
    foreach ($classId in 0..4) {
        $classPath = Join-Path $DatasetRoot ([string]$classId)
        if (-not (Test-Path -LiteralPath $classPath)) {
            throw "Missing class folder: $classPath"
        }
        if ((Get-ChildItem -LiteralPath $classPath -Filter '*.npy' -File).Count -eq 0) {
            throw "Empty class folder: $classPath"
        }
    }
}

$python = Join-Path $root '.venv_train_cuda\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    $python = (Get-Command python.exe -ErrorAction Stop).Source
}
$trainRootPath = Resolve-RequiredPath $TrainRoot
$valRootPath = Resolve-RequiredPath $ValRoot
$resumePath = Resolve-RequiredPath $ResumeCheckpoint
$initPath = Resolve-RequiredPath $InitCheckpoint
$teacherPath = Resolve-RequiredPath $TeacherCheckpoint
Assert-ClassFolders $trainRootPath
Assert-ClassFolders $valRootPath

$artifactRoot = Join-Path $root 'workspace'
$checkpoint = Join-Path $artifactRoot "best_${Tag}_qat.pth"
$rawOnnx = Join-Path $artifactRoot "${Tag}_raw_qdq.onnx"
$compatibleOnnx = Join-Path $artifactRoot "${Tag}_st_compatible.onnx"
$pureOnnx = Join-Path $artifactRoot "${Tag}_pure_int8.onnx"
$trainLog = Join-Path $artifactRoot "train_log_${Tag}.txt"

$env:REVIEWED_ROOT = $trainRootPath
$env:REVIEWED_VAL_ROOT = $valRootPath
$env:QAT_RESUME_CKPT = $resumePath
$env:QAT_INIT_CKPT = $initPath
$env:QAT_TEACHER_CKPT = $teacherPath
$env:QAT_STUDENT_CKPT = $checkpoint
$env:QAT_RAW_ONNX = $rawOnnx
$env:QAT_ONNX = $compatibleOnnx
$env:QAT_TRAIN_LOG_TXT = $trainLog
$env:QAT_EPOCHS = [string]$Epochs
$env:QAT_BATCH_SIZE = [string]$BatchSize
$env:QAT_LEARNING_RATE = $LearningRate.ToString('G', [Globalization.CultureInfo]::InvariantCulture)
$env:QAT_KD_WEIGHT = '0.20'
$env:QAT_REG_WEIGHT = '0.15'
$env:QAT_REG_DISTILL_WEIGHT = '0.05'
$env:QAT_EARLY_STOP_PATIENCE = '3'
$env:QAT_EARLY_STOP_MIN_EPOCH = '3'
$env:QAT_SELECTION_MODE = 'safety'

Write-Host "Training field candidate: $Tag"
& $python '.\train_qat_v3_w05_origline_plus_newdata.py'
if ($LASTEXITCODE -ne 0) { throw "QAT training failed with exit code $LASTEXITCODE" }

& $python '.\fold_qat_activations_for_st.py' --input $compatibleOnnx --output $pureOnnx
if ($LASTEXITCODE -ne 0) { throw "Pure-INT8 folding failed with exit code $LASTEXITCODE" }

$allEvalRoots = @($valRootPath) + @($RegressionRoots)
foreach ($evalRoot in $allEvalRoots) {
    $evalPath = Resolve-RequiredPath $evalRoot
    Write-Host "Evaluating: $evalPath"
    & $python '.\evaluate_onnx_sets.py' `
        --onnx $pureOnnx `
        --val-root $evalPath `
        --external-root '__no_external__' `
        --low-half-split 0.470 `
        --raw-half-keep-reg 0.470
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $evalPath" }
}

if (-not $SkipCubeAI) {
    $stedgeai = 'C:\Users\heshizhe\STM32Cube\Repository\Packs\STMicroelectronics\X-CUBE-AI\10.2.0\Utilities\windows\stedgeai.exe'
    if (-not (Test-Path -LiteralPath $stedgeai)) { throw "stedgeai not found: $stedgeai" }
    $cubeWorkspace = Join-Path $artifactRoot "stedgeai_${Tag}"
    $cubeOutput = Join-Path $cubeWorkspace 'out'
    & $stedgeai generate `
        --target stm32 `
        --type onnx `
        --model $pureOnnx `
        --name waterlevel `
        --optimization balanced `
        --workspace $cubeWorkspace `
        --output $cubeOutput `
        --no-onnx-optimizer `
        --verbosity 1
    if ($LASTEXITCODE -ne 0) { throw "Cube.AI generation failed with exit code $LASTEXITCODE" }
    Write-Host "Cube.AI output: $cubeOutput"
}

Write-Host "Candidate checkpoint: $checkpoint"
Write-Host "Candidate pure INT8 ONNX: $pureOnnx"
Write-Host 'Do not replace board sources until the runbook acceptance gates pass.'
