#!/usr/bin/env bash
# Fine-tune BumbleCore-12M -> bumblecore-12m-gk-v1.1 (Shared Corpus v1.1, CPU lokal)
# Jalankan: bash scripts/train_bumblecore_12m_gk_v1_1_local.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -x ".venv312/bin/python" ]; then
    echo "[ERROR] .venv312/bin/python tidak ditemukan." >&2
    exit 1
fi

export PYTHONUNBUFFERED=1
mkdir -p runs

echo "=== GajahMada BumbleCore-12M GK v1.1 — CPT 4000 + SFT 800 (CPU) ==="
echo "Log: runs/train_12m_gk_v1_1_local.log (progress: tail -f runs/train_12m_gk_v1_1_local.log)"
echo

.venv312/bin/python -u - <<'PYEOF' 2>&1 | tee runs/train_12m_gk_v1_1_local.log
import json, sys
sys.path.insert(0, '.')
from gajahmada_ai.gnnm.shared_knowledge.pipeline import run_shared_knowledge_training

meta = run_shared_knowledge_training(
    model_profile='gnnm-01-12m',
    base_checkpoint_dir='./models/gnnm-01-12m',
    output_dir='./models/bumblecore-12m-gk-v1.1',
    manifest_version='1.1',
    cpt_steps=4000,
    sft_steps=6000,
    seed=42,
)
print('\n=== RESULT ===')
print(json.dumps(meta, indent=2, default=str))
PYEOF

echo
echo "Selesai. Output model: models/bumblecore-12m-gk-v1.1/"
echo "Evaluasi benchmark (opsional):"
echo "  .venv312/bin/python scripts/evaluate_gk_v1_1.py --checkpoint models/bumblecore-12m-gk-v1.1"
