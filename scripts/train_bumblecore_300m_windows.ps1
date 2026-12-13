#Requires -Version 5.1
<#
.SYNOPSIS
    BumbleCore 300M - Local Windows Training Launcher (PowerShell).

.DESCRIPTION
    Owner training policy (2026-12-11): local training runs ONLY on Windows
    (with NVIDIA GPU). This launcher prepares everything in one run:
      1. Verifies Windows + NVIDIA GPU (nvidia-smi).
      2. Creates/reuses a Python venv next to this script (.venv-bumblecore).
      3. Installs/updates dependencies (torch CUDA build, datasets, etc.).
      4. Resolves HF_TOKEN (environment or cached HF login).
      5. Resumes from a verified local/HF checkpoint by default.
      6. Uses an exclusive Hub writer lease to prevent concurrent Colab/Windows
         runs from overwriting one another's weights or recovery state.

    Usage examples:
        .\train_bumblecore_300m_windows.ps1                          # 50M tokens
        .\train_bumblecore_300m_windows.ps1 -TargetTokens 100000000
        .\train_bumblecore_300m_windows.ps1 -TrainerArgs @("--until-total-tokens", "163840000", "--micro-batch-size", "1")
#>
param(
    [int]$TargetTokens = 50000000,
    [string[]]$TrainerArgs = @(),
    [string]$RepoId = "Hoedhud/GNNM_bumblecore_300m",
    [string]$WorkDir = "runs\bumblecore_local"
)

$ErrorActionPreference = "Stop"

Write-Host "=== BumbleCore 300M Windows Training Launcher ===" -ForegroundColor Cyan

# --- 1. Windows check ---------------------------------------------------------
if (-not $IsWindows -and $env:OS -ne "Windows_NT") {
    throw "TRAINING_HOST_FORBIDDEN: local training is restricted to Windows only (kebijakan 2026-12-11). Training GPU lain gunakan Google Colab."
}
Write-Host "[OK] Windows host."

# --- 2. GPU check -------------------------------------------------------------
try {
    $gpu = & nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null
    if (-not $gpu) { throw "no output" }
    Write-Host "[OK] GPU terdeteksi: $gpu"
} catch {
    throw "CUDA GPU tidak ditemukan (nvidia-smi gagal). Training BumbleCore-300M wajib NVIDIA GPU, atau gunakan Google Colab: notebooks/colab_train_bumblecore_300m.ipynb"
}

# --- 3. Python & venv ---------------------------------------------------------
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent $scriptDir
Set-Location $repoRoot
$venvDir = Join-Path $scriptDir ".venv-bumblecore"
$venvPython = Join-Path $venvDir "Scripts\python.exe"

$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { throw "Python tidak ditemukan di PATH. Install Python 3.11+ dari python.org (centang 'Add to PATH')." }
Write-Host "[OK] Python: $(& python --version)"
$pythonMinor = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($pythonMinor -notin @("3.11", "3.12")) {
    throw "Python $pythonMinor tidak didukung runner CUDA ini. Gunakan Python 3.11 atau 3.12."
}

if (-not (Test-Path $venvPython)) {
    Write-Host "[SETUP] Membuat virtualenv di $venvDir ..."
    & python -m venv $venvDir
}
& $venvPython -m pip install --quiet --upgrade pip

# --- 4. Dependencies (torch CUDA build) ---------------------------------------
Write-Host "[SETUP] Memastikan dependencies (torch CUDA, datasets, hub, safetensors, httpx) ..."
& $venvPython -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cu124
if ($LASTEXITCODE -ne 0) { throw "Instalasi PyTorch CUDA gagal." }
& $venvPython -m pip install --quiet "datasets>=3.0.0,<5.0.0" "safetensors>=0.4.3" "huggingface_hub>=0.25.0,<3.0.0" "httpx>=0.27.0" "psycopg[binary]>=3.1.18"
if ($LASTEXITCODE -ne 0) { throw "Instalasi dependency training gagal." }
$torchVer = & $venvPython -c "import torch; print(torch.__version__, 'cuda=', torch.cuda.is_available())"
Write-Host "[OK] torch: $torchVer"
if ($torchVer -notmatch "cuda= True") { throw "torch tanpa CUDA terpasang. Cek driver NVIDIA / ulangi install torch --index-url https://download.pytorch.org/whl/cu124" }

# --- 5. Trainer script --------------------------------------------------------
$trainer = Join-Path $scriptDir "train_bumblecore_300m_local.py"
if (-not (Test-Path $trainer)) {
    throw "Trainer tidak ditemukan: $trainer. Jalankan launcher dari clone repository yang lengkap."
}

# --- 6. HF_TOKEN --------------------------------------------------------------
if (-not $env:HF_TOKEN -and -not ($TrainerArgs -contains "--no-push")) {
    $hasCachedToken = & $venvPython -c "from huggingface_hub import get_token; print('1' if get_token() else '0')"
    if ($hasCachedToken -eq "1") {
        Write-Host "[OK] Hugging Face login cache ditemukan."
    } else {
    Write-Host "[TOKEN] HF_TOKEN belum diset." -ForegroundColor Yellow
    $tok = Read-Host "Tempel HF_TOKEN (token write Hugging Face)"
    if (-not $tok) { throw "HF_TOKEN wajib: kebijakan training mengharuskan upload ke HF tiap 25 step / 10% milestone." }
    $env:HF_TOKEN = $tok.Trim()
    }
}

# --- 6b. GAJAHMADA_REGISTRY_DATABASE_URL (Supabase PostgreSQL Governance) ----
if (-not ($TrainerArgs -contains "--probe-streams")) {
    if (-not $env:GAJAHMADA_REGISTRY_DATABASE_URL) {
        Write-Host "[GOVERNANCE] GAJAHMADA_REGISTRY_DATABASE_URL belum diset." -ForegroundColor Yellow
        $regUrl = Read-Host "Tempel GAJAHMADA_REGISTRY_DATABASE_URL (Supabase PostgreSQL pooler URI)"
        if (-not $regUrl) {
            throw "GAJAHMADA_REGISTRY_DATABASE_URL wajib untuk memeriksa/mencatat governance dataset di Supabase PostgreSQL."
        }
        $env:GAJAHMADA_REGISTRY_DATABASE_URL = $regUrl.Trim()
    }
    $regCheck = & $venvPython -c "import os; from urllib.parse import urlsplit; u = os.environ.get('GAJAHMADA_REGISTRY_DATABASE_URL',''); p = urlsplit(u); print('FRAGMENT' if p.fragment else ('BAD_SCHEME' if p.scheme not in ('postgres','postgresql') or not p.hostname else 'OK'))"
    if ($regCheck -eq "FRAGMENT") {
        throw "GAJAHMADA_REGISTRY_DATABASE_URL mengandung karakter '#' yang belum di-URL-encode (ubah '#' pada password menjadi '%23')."
    }
    if ($regCheck -ne "OK") {
        throw "GAJAHMADA_REGISTRY_DATABASE_URL harus berupa PostgreSQL URI yang valid (postgresql://...)."
    }
    Write-Host "[OK] GAJAHMADA_REGISTRY_DATABASE_URL tervalidasi."
}

# --- 7. Launch training -------------------------------------------------------
Write-Host "=== Memulai training (target $TargetTokens tokens) ===" -ForegroundColor Green
$trainingArgs = @(
    $trainer,
    "--repo-id", $RepoId,
    "--target-tokens", "$TargetTokens",
    "--work-dir", $WorkDir
)
if (-not ($TrainerArgs -contains "--resume-local") -and -not ($TrainerArgs -contains "--resume-dir")) {
    $trainingArgs += "--resume-local"
}
$trainingArgs += $TrainerArgs
& $venvPython @trainingArgs
if ($LASTEXITCODE -ne 0) { throw "Training berakhir dengan exit code $LASTEXITCODE" }
Write-Host "=== Training selesai. Periksa log Hub untuk status recovery dan model upload ke $RepoId ===" -ForegroundColor Green
