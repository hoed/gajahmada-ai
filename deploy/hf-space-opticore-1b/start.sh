#!/usr/bin/env bash
set -euo pipefail

if [ -z "${GAJAHMADA_INFERENCE_KEY_OPTICORE_1B:-}" ]; then
  echo "[OPTICORE-SPACE][FATAL] GAJAHMADA_INFERENCE_KEY_OPTICORE_1B is required (fail-closed auth)." >&2
  exit 1
fi

REPO_ID="${GAJAHMADA_HF_MODEL_REPO_OPTICORE_1B:-Hoedhud/GNNM_opticore_1b}"
MODEL_DIR="${OPTICORE_MODEL_DIR:-/app/model}"
PORT="${PORT:-7860}"

echo "[OPTICORE-SPACE] Downloading ${REPO_ID} to ${MODEL_DIR} ..."
python3 - <<'PYEOF'
import os
from huggingface_hub import snapshot_download

repo_id = os.environ.get("GAJAHMADA_HF_MODEL_REPO_OPTICORE_1B", "Hoedhud/GNNM_opticore_1b")
model_dir = os.environ.get("OPTICORE_MODEL_DIR", "/app/model")
token = os.environ.get("HF_TOKEN", "").strip() or None

snapshot_download(
    repo_id=repo_id,
    local_dir=model_dir,
    token=token,
    allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "release_metadata.json"],
)
print(f"[OPTICORE-SPACE] Model downloaded to {model_dir}")
PYEOF

echo "[OPTICORE-SPACE] Starting opticore-engine (Rust Candle) on 0.0.0.0:${PORT} ..."
exec /usr/local/bin/opticore-engine \
  --model-dir "${MODEL_DIR}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --auth-token-env GAJAHMADA_INFERENCE_KEY_OPTICORE_1B
