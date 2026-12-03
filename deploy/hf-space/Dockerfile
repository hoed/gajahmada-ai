# GajahMada AI — BumbleCore-12M-GK-v1.1 Inference Gateway for Hugging Face Spaces (Free 16 GB RAM CPU)
# Connects directly to Vercel (`gajahmada.vercel.app`) via:
#   GAJAHMADA_INFERENCE_URL=https://<your-user>-<your-space>.hf.space
#   GAJAHMADA_INFERENCE_KEY=<same-secret-key-as-hf-space>

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    GAJAHMADA_INFERENCE_HOST=0.0.0.0 \
    GAJAHMADA_INFERENCE_PORT=7860 \
    GAJAHMADA_INFERENCE_DEVICE=cpu \
    GAJAHMADA_INFERENCE_PRECISION=fp32 \
    GAJAHMADA_INFERENCE_MODE=NATIVE_WITH_KNOWLEDGE \
    GAJAHMADA_HF_MODEL_REPO=Hoedhud/GNNM_bumblecore_12m \
    GAJAHMADA_HF_MODEL_CACHE_DIR=/tmp/gajahmada_hf_model

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Clone latest GajahMada AI inference runtime
RUN git clone --depth 1 https://github.com/hoed/gajahmada-ai.git /app

# Install lightweight control-plane deps + CPU-only PyTorch (fast build, small image)
RUN pip install --upgrade pip \
    && pip install -r /app/requirements.txt \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch

# HF Spaces runs containers as non-root UID 1000
RUN useradd -m -u 1000 user \
    && mkdir -p /tmp/gajahmada_hf_model \
    && chown -R user:user /app /tmp/gajahmada_hf_model
USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/health', timeout=3)" || exit 1

CMD ["python", "scripts/run_bumblecore_inference_server.py", "--host", "0.0.0.0", "--port", "7860"]
