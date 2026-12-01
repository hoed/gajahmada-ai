#!/bin/bash
# =============================================================================
# GajahMada AI — Inference Node Launcher (Local + Cloudflare Tunnel)
# Jalankan dari root repo: bash deploy/cloudflare/start_inference_tunnel.sh
# =============================================================================
set -euo pipefail

INFERENCE_PORT=8090
INFERENCE_KEY="${GAJAHMADA_INFERENCE_KEY:-}"
if [ -z "$INFERENCE_KEY" ]; then
    echo -e "\033[0;31m[GajahMada]\033[0m GAJAHMADA_INFERENCE_KEY wajib diset dari environment eksternal (min 24 karakter)."
    echo "  Contoh: export GAJAHMADA_INFERENCE_KEY=\"\$(openssl rand -base64 32)\""
    exit 1
fi
if [ "${#INFERENCE_KEY}" -lt 24 ] || [ "$INFERENCE_KEY" = "gm-gajahmada-inference-secret-2024" ]; then
    echo -e "\033[0;31m[GajahMada]\033[0m GAJAHMADA_INFERENCE_KEY terlalu lemah atau menggunakan kunci default yang sudah dicabut."
    echo "  Generate kunci baru: export GAJAHMADA_INFERENCE_KEY=\"\$(openssl rand -base64 32)\""
    exit 1
fi
if [ -n "${GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR:-}" ]; then
    CHECKPOINT_DIR="$GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR"
elif [ -f "./models/bumblecore-300m-card-sync/model.safetensors" ] || [ -f "./models/bumblecore-300m-card-sync/model.pt" ]; then
    CHECKPOINT_DIR="./models/bumblecore-300m-card-sync"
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

# --- Cek cloudflared (PATH atau ~/.local/bin/cloudflared) ---
CLOUDFLARED_BIN="$(command -v cloudflared || true)"
if [ -z "$CLOUDFLARED_BIN" ] && [ -x "$HOME/.local/bin/cloudflared" ]; then
    CLOUDFLARED_BIN="$HOME/.local/bin/cloudflared"
fi
if [ -z "$CLOUDFLARED_BIN" ]; then
    warn "cloudflared tidak ditemukan. Install permanen (tanpa sudo) dengan:"
    echo ""
    echo "  mkdir -p ~/.local/bin && curl -L https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o ~/.local/bin/cloudflared && chmod +x ~/.local/bin/cloudflared"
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

# Tunggu server siap dan verifikasi auth aktif + model termuat SEBELUM membuka tunnel
info "Menunggu server siap (memuat bobot model + verifikasi auth & integrity, maks 240 detik)..."
for i in $(seq 1 120); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        error "Proses inference server berhenti sebelum siap. Cek pesan error di atas."
    fi
    HEALTH_JSON="$(curl -sf "http://127.0.0.1:$INFERENCE_PORT/health" 2>/dev/null || true)"
    if [ -n "$HEALTH_JSON" ]; then
        READY_STATE="$(printf '%s' "$HEALTH_JSON" | "$PYTHON" -c 'import json,sys; d=json.load(sys.stdin); print("OK" if (d.get("auth_configured") and d.get("model_loaded")) else "NOT_READY:%s:%s" % (d.get("load_status"), d.get("load_error")))' 2>/dev/null || true)"
        if [ "$READY_STATE" = "OK" ]; then
            info "✅ Inference server siap (auth aktif & model termuat)!"
            break
        elif [ -n "$READY_STATE" ]; then
            error "Server merespons /health tetapi tidak siap ($READY_STATE). Tunnel TIDAK dibuka."
        fi
    fi
    if [ $((i % 5)) -eq 0 ]; then
        info "  ... masih memuat model ($((i * 2))s)..."
    fi
    sleep 2
    if [ "$i" -eq 120 ]; then
        error "Server gagal siap dengan auth + model aktif dalam 240 detik. Tunnel TIDAK dibuka demi keamanan."
    fi
done

# --- Start Cloudflare tunnel ---
info "Membuka Cloudflare Tunnel..."
info "(Salin URL https://xxxx.trycloudflare.com yang muncul di bawah)"
echo ""
"$CLOUDFLARED_BIN" tunnel --url "http://127.0.0.1:$INFERENCE_PORT" &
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
warn "     GAJAHMADA_INFERENCE_URL  = https://xxxx.trycloudflare.com"
warn "     GAJAHMADA_INFERENCE_KEY  = <gunakan nilai rahasia dari environment Anda; tidak dicetak di sini>"
warn "     GAJAHMADA_INFERENCE_MODE = NATIVE_WITH_KNOWLEDGE"
warn ""
warn "  3. Redeploy Vercel"
warn ""
warn "  ⚠️  Tunnel aktif selama script ini berjalan."
warn "     Jangan tutup terminal ini."
warn "============================================="

# Tunggu sampai di-kill
wait "$TUNNEL_PID"
