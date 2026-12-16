<#
.SYNOPSIS
    GajahMada GNNM OptiCore-1B Windows 11 Training Launcher (CUDA GPU).
    Initializes from BumbleCore-300M (read-only) and resumes automatically from checkpoints/opticore-1b/.
#>
param(
    [string]$RepoId = "Hoedhud/GNNM_opticore_1b",
    [string]$CheckpointsDir = ".\checkpoints\opticore-1b",
    [int]$TargetTokens = 50000000,
    [int]$PushEverySteps = 20,
    [switch]$HardwareCheck,
    [switch]$SmokeTest,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$TrainerArgs
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "=== GNNM OPTICORE-1B WINDOWS 11 TRAINING ===" -ForegroundColor Cyan

# 1. Detect Python 3.12+
$py = $null
foreach ($cand in @("py -3.12", "python")) {
    try {
        $ver = Invoke-Expression "$cand --version" 2>$null
        if ($ver -match "Python 3\.(1[2-9]|[2-9]\d)") {
            $py = $cand
            break
        }
    } catch {}
}
if (-not $py) { throw "Python 3.12+ tidak ditemukan. Install Python 3.12 dari python.org." }
Write-Host "[OK] Python: $ver"

# 2. Setup .venv312
$venvPython = Join-Path $RepoRoot ".venv312\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "[SETUP] Membuat virtual environment .venv312 ..." -ForegroundColor Yellow
    Invoke-Expression "$py -m venv .venv312"
}

Write-Host "[SETUP] Memastikan dependencies (torch CUDA, datasets, hub, safetensors, psycopg, bitsandbytes) ..."
& $venvPython -m pip install --upgrade pip -q
& $venvPython -m pip install -q torch --index-url https://download.pytorch.org/whl/cu124
& $venvPython -m pip install -q "datasets>=3.0.0" "huggingface_hub>=0.24.0" safetensors httpx "psycopg[binary]>=3.1.18" pyyaml
& $venvPython -m pip install -q bitsandbytes 2>$null

if ($SmokeTest) {
    & $venvPython scripts\train_opticore_1b_local.py --smoke-test
    exit $LASTEXITCODE
}

if ($HardwareCheck) {
    & $venvPython scripts\train_opticore_1b_local.py --hardware-check
    exit $LASTEXITCODE
}

# 3. Validate HF_TOKEN & GAJAHMADA_REGISTRY_DATABASE_URL
if (-not $env:HF_TOKEN) {
    $env:HF_TOKEN = (Read-Host "Tempel HF_TOKEN (Hugging Face write token)").Trim()
    if (-not $env:HF_TOKEN) { throw "HF_TOKEN wajib untuk download baseline & upload checkpoint OptiCore-1B." }
}

if (-not $env:GAJAHMADA_REGISTRY_DATABASE_URL) {
    $regUrl = (Read-Host "Tempel GAJAHMADA_REGISTRY_DATABASE_URL (Supabase PostgreSQL pooler URI)").Trim()
    if (-not $regUrl) { throw "GAJAHMADA_REGISTRY_DATABASE_URL wajib untuk dataset governance." }
    $env:GAJAHMADA_REGISTRY_DATABASE_URL = $regUrl
}

# 4. Run hardware check first
& $venvPython scripts\train_opticore_1b_local.py --hardware-check
if ($LASTEXITCODE -ne 0) { throw "Hardware check gagal." }

# 5. Launch training
Write-Host "=== Memulai training OptiCore-1B (target $TargetTokens tokens, push every $PushEverySteps steps) ===" -ForegroundColor Green
$argsList = @(
    "scripts\train_opticore_1b_local.py",
    "--repo-id", $RepoId,
    "--checkpoints-dir", $CheckpointsDir,
    "--target-tokens", "$TargetTokens",
    "--push-every-steps", "$PushEverySteps"
) + $TrainerArgs

& $venvPython @argsList
if ($LASTEXITCODE -ne 0) { throw "Training berakhir dengan exit code $LASTEXITCODE" }
