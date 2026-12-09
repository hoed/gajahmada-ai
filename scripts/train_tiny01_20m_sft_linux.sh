#!/usr/bin/env bash
# GajahMada AI — Linux Fine-Tuning (CPT + SFT) Runner untuk GNNM-Tiny-01-GK-v1.0-20M
# Jalankan di terminal Linux:
#   bash scripts/train_tiny01_20m_sft_linux.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON_BIN:-.venv312/bin/python}"
if [ ! -x "$PY" ]; then
    echo "[ERROR] Python environment tidak ditemukan di $PY" >&2
    exit 1
fi

export PYTHONUNBUFFERED=1
mkdir -p runs

if [ ! -f "datasets/tiny01_20m_sft/train/train_vtiny_v1.jsonl" ]; then
    echo "[1/2] Membangun dataset kurasi Tiny-01-20M..."
    "$PY" scripts/prepare_tiny01_low_hallucination_sft.py
fi

CPT_STEPS="${CPT_STEPS:-200}"
SFT_STEPS="${SFT_STEPS:-2000}"

echo "=== GajahMada GNNM-Tiny-01-GK-v1.0-20M -> v1.1 (CPT=$CPT_STEPS, SFT=$SFT_STEPS) ==="
echo "Log: runs/train_tiny01_20m_linux.log (pantau: tail -f runs/train_tiny01_20m_linux.log)"

"$PY" -u - <<PYEOF 2>&1 | tee runs/train_tiny01_20m_linux.log
import json, sys
sys.path.insert(0, ".")
from gajahmada_ai.gnnm.shared_knowledge.pipeline import run_shared_knowledge_training

meta = run_shared_knowledge_training(
    model_profile="gnnm-01-tiny",
    base_checkpoint_dir="./models/gnnm-tiny-01-gk-v1.0",
    output_dir="./models/gnnm-tiny-01-gk-v1.1",
    corpus_root="./datasets/tiny01_20m_sft",
    manifest_version="tiny_v1",
    cpt_steps=int("$CPT_STEPS"),
    sft_steps=int("$SFT_STEPS"),
    seed=42,
)
print("\n=== RESULT 20M ===")
print(json.dumps(meta, indent=2, default=str))
PYEOF

echo "[DONE] Output model: models/gnnm-tiny-01-gk-v1.1/"
