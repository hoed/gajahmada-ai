<#
GajahMada AI — Windows 11 SFT Runner untuk GNNM-BumbleCore-300M
Target default: 200 step (10% dari sft.max_steps=2000), auto-save & auto-upload HF tiap 25 step.

Contoh pemakaian di PowerShell / CMD (dari root folder repo):
  $env:HF_TOKEN = "hf_xxx"
  .\scripts\train_bumblecore_curated_windows11.bat
  .\scripts\train_bumblecore_curated_windows11.ps1 -Steps 200 -SaveEvery 25 -HfUploadEvery 25 -Resume auto
#>

param(
    [string]$PythonExe = "",
    [int]$Steps = 200,
    [string]$Resume = "none",
    [int]$SaveEvery = 25,
    [string]$HfRepo = "Hoedhud/GNNM_bumblecore_300m",
    [int]$HfUploadEvery = 25
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoRoot

$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_XET = "1"

if (-not (Test-Path "runs")) {
    New-Item -ItemType Directory -Path "runs" | Out-Null
}

function Resolve-Python {
    param([string]$Preferred)
    if ($Preferred -and (Test-Path $Preferred)) { return $Preferred }
    $candidates = @(
        ".venv\Scripts\python.exe",
        ".venv312\Scripts\python.exe",
        "venv\Scripts\python.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    return "python"
}

$Py = Resolve-Python -Preferred $PythonExe
Write-Host "=== GajahMada AI Windows 11 SFT Runner (BumbleCore-300M) ===" -ForegroundColor Cyan
Write-Host "Python       : $Py"
Write-Host "Target Steps : $Steps (10% dari max_steps=2000)"
Write-Host "Save/Upload  : setiap $SaveEvery step -> $HfRepo"

& $Py -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
if ($LASTEXITCODE -ne 0) {
    throw "PyTorch belum terpasang di $Py. Instal PyTorch CUDA terlebih dahulu."
}

if ($HfRepo -and $HfUploadEvery -gt 0 -and (-not $env:HF_TOKEN)) {
    $hasCached = & $Py -c "from huggingface_hub import get_token; print('1' if get_token() else '0')" 2>$null
    if ($hasCached -ne "1") {
        Write-Host "[PERINGATAN] HF_TOKEN belum diset dan login hf belum terdeteksi. Auto-upload akan dilewati sampai token tersedia." -ForegroundColor Yellow
    }
}

$dsDir = "datasets\bumblecore_300m_sft_curated"
if (-not (Test-Path "$dsDir\train.jsonl")) {
    throw "Dataset kurasi tidak ditemukan di $dsDir. Script builder tidak tersedia di clone ini; pulihkan dataset train/validation/test dan manifest sebelum training."
} else {
    Write-Host "[1/2] Dataset kurasi tersedia di $dsDir" -ForegroundColor Green
}

$initDir = "models\bumblecore-300m-card-sync"
if (-not (Test-Path "$initDir\config.json") -or -not (Test-Path "$initDir\tokenizer.json") -or (-not (Test-Path "$initDir\model.safetensors") -and -not (Test-Path "$initDir\model.pt"))) {
    Write-Host "[INFO] Checkpoint tidak lengkap, mengunduh config/tokenizer/weights dari Hoedhud/GNNM_bumblecore_300m..." -ForegroundColor Yellow
    & $Py -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id='Hoedhud/GNNM_bumblecore_300m', repo_type='model', local_dir=sys.argv[1], allow_patterns=['config.json','tokenizer.json','model.safetensors','model.pt','artifact_manifest.json','run_metadata.json'])" $initDir
    if ($LASTEXITCODE -ne 0) { throw "Gagal mengunduh checkpoint Hoedhud/GNNM_bumblecore_300m." }
}

$outDir = "runs\bumblecore_300m_sft_curated"
Write-Host "[2/2] Memulai SFT BumbleCore-300M -> $outDir..." -ForegroundColor Green

$trainArgs = @(
    "-u", "-m", "gajahmada_ai.gnnm.train",
    "--config", "configs\bumblecore_300m.yaml",
    "--stage", "sft",
    "--dataset", $dsDir,
    "--output-dir", $outDir,
    "--init-from", $initDir,
    "--resume", $Resume,
    "--steps", "$Steps",
    "--save-every", "$SaveEvery"
)
if ($HfRepo) {
    $trainArgs += @("--hf-repo", $HfRepo, "--hf-upload-every", "$HfUploadEvery")
}

& $Py @trainArgs 2>&1 | Tee-Object -FilePath "runs\train_300m_windows11.log"
if ($LASTEXITCODE -ne 0) { throw "Training 300M gagal. Cek runs\train_300m_windows11.log" }

Write-Host "`n[DONE] SFT BumbleCore-300M selesai! Checkpoint tersimpan di $outDir dan diupload ke $HfRepo" -ForegroundColor Green
