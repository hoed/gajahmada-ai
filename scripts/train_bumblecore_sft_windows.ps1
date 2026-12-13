# GajahMada GNNM-BumbleCore-300M — Windows local SFT runner.
# Run from any directory:
#   .\scripts\train_bumblecore_sft_windows.ps1

param(
    [string]$PythonExe = "",
    [string]$DatasetDir = "datasets\bumblecore_sft_windows_v2",
    [string]$CheckpointInit = "models\bumblecore-300m-card-sync",
    [string]$OutputDir = "runs\bumblecore_sft_windows_v2",
    [string]$RepoId = "Hoedhud/GNNM_bumblecore_300m",
    [string]$Resume = "auto",
    [int]$Steps = 200,
    [int]$SaveEvery = 25,
    [int]$HfUploadEvery = 25
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_XET = "1"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
Set-Location $RepoRoot

if ($PythonExe) {
    $Py = $PythonExe
} else {
    $Py = "python"
    foreach ($candidate in @("scripts\.venv-bumblecore\Scripts\python.exe", ".venv-bumblecore\Scripts\python.exe", ".venv312\Scripts\python.exe", ".venv\Scripts\python.exe")) {
        if (Test-Path $candidate) {
            $Py = (Resolve-Path $candidate).Path
            break
        }
    }
}
if (-not (Get-Command $Py -ErrorAction SilentlyContinue) -and -not (Test-Path $Py)) {
    throw "Python tidak ditemukan: $Py"
}

$datasetPath = Join-Path $RepoRoot $DatasetDir
$trainFile = Join-Path $datasetPath "train.jsonl"
$manifestFile = Join-Path $datasetPath "dataset_manifest.json"
if (-not (Test-Path $trainFile) -or -not (Test-Path $manifestFile)) {
    throw "Dataset SFT tidak lengkap di '$datasetPath'. Gunakan dataset terkurasi yang berisi train/validation/test JSONL dan dataset_manifest.json; builder lama tidak tersedia di repo."
}

Write-Host "[1/4] Memvalidasi dataset SFT dan manifest..." -ForegroundColor Cyan
$validateCode = @'
import json, sys
from gajahmada_ai.gnnm.bumblecore.dataset_governance import validate_sft_dataset
result = validate_sft_dataset(sys.argv[1], min_examples=100, require_approved=True)
print(json.dumps({"valid": result["valid"], "examples": result["sft_train_examples"], "errors": result["errors"]}, ensure_ascii=False))
sys.exit(0 if result["valid"] else 2)
'@
& $Py -c $validateCode $datasetPath
if ($LASTEXITCODE -ne 0) { throw "Dataset SFT gagal validasi; tidak memulai training." }

Write-Host "[2/4] Mengecek PyTorch CUDA..." -ForegroundColor Cyan
$gpuCode = "import torch, sys; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); sys.exit(0 if torch.cuda.is_available() else 2)"
& $Py -c $gpuCode
if ($LASTEXITCODE -ne 0) { throw "CUDA tidak tersedia pada interpreter '$Py'. Gunakan Python environment yang berisi PyTorch CUDA." }

$weightsPresent = (Test-Path (Join-Path $CheckpointInit "model.safetensors")) -or (Test-Path (Join-Path $CheckpointInit "model.pt"))
$tokenizerPresent = Test-Path (Join-Path $CheckpointInit "tokenizer.json")
$configPresent = Test-Path (Join-Path $CheckpointInit "config.json")
if (-not ($weightsPresent -and $tokenizerPresent -and $configPresent)) {
    Write-Host "[3/4] Mengunduh checkpoint dasar lengkap dari Hugging Face..." -ForegroundColor Yellow
    $downloadCode = @'
import sys
from huggingface_hub import snapshot_download
repo_id, local_dir = sys.argv[1:3]
snapshot_download(
    repo_id=repo_id,
    repo_type="model",
    local_dir=local_dir,
    allow_patterns=["config.json", "tokenizer.json", "model.safetensors", "model.pt", "artifact_manifest.json", "run_metadata.json"],
)
'@
    & $Py -c $downloadCode $RepoId $CheckpointInit
    if ($LASTEXITCODE -ne 0) { throw "Gagal mengunduh checkpoint dasar $RepoId." }
}
$weightsPresent = (Test-Path (Join-Path $CheckpointInit "model.safetensors")) -or (Test-Path (Join-Path $CheckpointInit "model.pt"))
if (-not $weightsPresent -or -not (Test-Path (Join-Path $CheckpointInit "tokenizer.json")) -or -not (Test-Path (Join-Path $CheckpointInit "config.json"))) {
    throw "Checkpoint tidak lengkap: dibutuhkan config.json, tokenizer.json, dan model.safetensors atau model.pt di '$CheckpointInit'."
}

Write-Host "[4/4] Memulai SFT BumbleCore-300M..." -ForegroundColor Green
$trainArgs = @(
    "-u", "-m", "gajahmada_ai.gnnm.train",
    "--config", "configs\bumblecore_300m.yaml",
    "--stage", "sft",
    "--dataset", $DatasetDir,
    "--output-dir", $OutputDir,
    "--init-from", $CheckpointInit,
    "--resume", $Resume,
    "--steps", "$Steps",
    "--save-every", "$SaveEvery",
    "--hf-repo", $RepoId,
    "--hf-upload-every", "$HfUploadEvery"
)
& $Py @trainArgs
if ($LASTEXITCODE -ne 0) { throw "SFT gagal dengan exit code $LASTEXITCODE. Periksa output training di atas." }

Write-Host "[DONE] SFT selesai. Checkpoint lokal: $OutputDir; Hub repo: $RepoId" -ForegroundColor Green
