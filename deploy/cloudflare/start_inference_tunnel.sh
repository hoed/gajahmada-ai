#!/bin/bash
# =============================================================================
# GajahMada AI — Inference Node Launcher (Local + Cloudflare Tunnel)
# Jalankan dari root repo: bash deploy/cloudflare/start_inference_tunnel.sh
# =============================================================================
set -euo pipefail

INFERENCE_PORT=8090
INFERENCE_KEY="${GAJAHMADA_INFERENCE_KEY:-gm-gajahmada-inference-secret-2024}"
if [ -n "${GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR:-}" ]; then
    CHECKPOINT_DIR="$GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR"
elif [ -f "./models/bumblecore-300m-export/model.safetensors" ] || [ -f "./models/bumblecore-300m-export/model.pt" ]; then
    CHECKPOINT_DIR="./models/bumblecore-300m-export"
elif [ -f "./models/gnnm-01-12m/model.pt" ]; then
    CHECKPOINT_DIR="./models/gnnm-01-12m"
else
    CHECKPOINT_DIR="./models/gnnm-01-tiny"
fi
VENV="${VENV_PATH:-.venv312}"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info()  { echo -e "${GREEN}[GajahMada]${NC} $*"; }
warn()  { echo -e "${YELLOW}[GajahMada]${NC} $*"; }
error() { echo -e "${RED}[GajahMada]${NC} $*"; exit 1; }

# --- Cek cloudflared ---
if ! command -v cloudflared &>/dev/null; then
    warn "cloudflared tidak ditemukan. Install dengan:"
    echo ""
    echo "  macOS  : brew install cloudflare/cloudflare/cloudflared"
    echo "  Linux  : curl -L https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared"
    echo ""
    error "Install cloudflared dulu, lalu jalankan ulang script ini."
fi

# --- Cek Python venv ---
PYTHON="$VENV/bin/python"
if [ ! -f "$PYTHON" ]; then
    error "Python venv tidak ditemukan di $VENV. Pastikan .venv312 sudah ada."
fi

# --- Cek checkpoint ---
if [ ! -d "$CHECKPOINT_DIR" ] || [ ! -f "$CHECKPOINT_DIR/config.json" ] || [ ! -f "$CHECKPOINT_DIR/tokenizer.json" ]; then
    error "Checkpoint valid (config.json + tokenizer.json + model.safetensors/model.pt) tidak ditemukan di $CHECKPOINT_DIR."
fi
if [ ! -f "$CHECKPOINT_DIR/model.safetensors" ] && [ ! -f "$CHECKPOINT_DIR/model.pt" ]; then
    error "File bobot model (model.safetensors atau model.pt) tidak ditemukan di $CHECKPOINT_DIR."
fi

info "============================================="
info "  GajahMada BumbleCore Inference + Tunnel"
info "============================================="
info "  Checkpoint : $CHECKPOINT_DIR"
info "  Port       : $INFERENCE_PORT"
info "  Python     : $PYTHON"
info "============================================="
echo ""

# --- Cleanup handler ---
cleanup() {
    info "Menghentikan server dan tunnel..."
    kill "$SERVER_PID" 2>/dev/null || true
    kill "$TUNNEL_PID" 2>/dev/null || true
    exit 0
}
trap cleanup SIGINT SIGTERM

# --- Start inference server ---
info "Menjalankan BumbleCore inference server..."
GAJAHMADA_INFERENCE_KEY="$INFERENCE_KEY" \
GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR="$CHECKPOINT_DIR" \
GAJAHMADA_INFERENCE_HOST="127.0.0.1" \
GAJAHMADA_INFERENCE_PORT="$INFERENCE_PORT" \
GAJAHMADA_INFERENCE_DEVICE="cpu" \
GAJAHMADA_INFERENCE_MODE="NATIVE_WITH_KNOWLEDGE" \
"$PYTHON" scripts/run_bumblecore_inference_server.py \
    --host 127.0.0.1 --port "$INFERENCE_PORT" &
SERVER_PID=$!

# Tunggu server siap
info "Menunggu server siap..."
for i in $(seq 1 30); do
    if curl -sf "http://127.0.0.1:$INFERENCE_PORT/health" &>/dev/null; then
        info "✅ Inference server siap!"
        break
    fi
    sleep 2
    if [ "$i" -eq 30 ]; then
        error "Server gagal start dalam 60 detik. Cek log di atas."
    fi
done

# --- Start Cloudflare tunnel ---
info "Membuka Cloudflare Tunnel..."
info "(Salin URL https://xxxx.trycloudflare.com yang muncul di bawah)"
echo ""
cloudflared tunnel --url "http://127.0.0.1:$INFERENCE_PORT" &
TUNNEL_PID=$!

# Tangkap URL tunnel dari output cloudflared
sleep 5
echo ""
warn "============================================="
warn "  LANGKAH SELANJUTNYA:"
warn ""
warn "  1. Salin URL https://xxxx.trycloudflare.com"
warn "     yang muncul di output cloudflared di atas"
warn ""
warn "  2. Set di Vercel Project → Settings → Env Vars:"
warn "     GAJAHMADA_INFERENCE_URL = https://xxxx.trycloudflare.com"
warn "     GAJAHMADA_INFERENCE_KEY = $INFERENCE_KEY"
warn "     GAJAHMADA_INFERENCE_MODE = NATIVE_WITH_KNOWLEDGE"
warn ""
warn "  3. Redeploy Vercel"
warn ""
warn "  ⚠️  Tunnel aktif selama script ini berjalan."
warn "     Jangan tutup terminal ini."
warn "============================================="

# Tunggu sampai di-kill
wait "$TUNNEL_PID"
