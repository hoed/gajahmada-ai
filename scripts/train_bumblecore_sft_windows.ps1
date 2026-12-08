# GajahMada GNNM-BumbleCore-300M — Windows Local SFT Runner
# Jalankan di PowerShell dari root folder repository gajahmada-ai:
#   .\scripts\train_bumblecore_sft_windows.ps1

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_DISABLE_XET = "1"

$DatasetDir = "datasets\bumblecore_sft_windows_v2"
$CheckpointInit = "models\bumblecore-300m-card-sync"
$OutputDir = "runs\bumblecore_sft_windows_v2"

if (-not (Test-Path "$DatasetDir\train.jsonl")) {
    Write-Host "[1/3] Membangun dataset SFT lengkap (Tourism + Cybersecurity + Bitcoin BIPs + GajahMada)..." -ForegroundColor Cyan
    python scripts\prepare_bumblecore_sft_windows.py --output-dir $DatasetDir
} else {
    Write-Host "[1/3] Dataset SFT sudah tersedia di $DatasetDir" -ForegroundColor Green
}

Write-Host "[2/3] Mengecek PyTorch & GPU CUDA di Windows..." -ForegroundColor Cyan
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

Write-Host "[3/3] Memulai Supervised Fine-Tuning (SFT) BumbleCore 300M..." -ForegroundColor Cyan
python -m gajahmada_ai.gnnm.train `
    --config configs\bumblecore_300m.yaml `
    --stage sft `
    --dataset $DatasetDir `
    --output-dir $OutputDir `
    --init-from $CheckpointInit

Write-Host "`n[DONE] SFT selesai! Checkpoint tersimpan di $OutputDir" -ForegroundColor Green
Write-Host "Evaluasi lokal: python scripts\eval_conversational.py" -ForegroundColor Yellow
