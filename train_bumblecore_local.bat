@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv312\Scripts\python.exe" (
    echo [ERROR] .venv312\Scripts\python.exe tidak ditemukan.
    echo Jalankan setup Python 3.12 + PyTorch CUDA terlebih dahulu.
    exit /b 1
)

set HF_HUB_DISABLE_XET=1
set PYTHONUNBUFFERED=1

echo === GajahMada BumbleCore-300M Local Colab-Style Runner ===
".venv312\Scripts\python.exe" scripts\run_bumblecore_colab_local.py %*
