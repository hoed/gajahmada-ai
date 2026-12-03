"""
GajahMada AI — BumbleCore-12M-GK-v1.1 Gateway for FREE Hugging Face Spaces (Gradio SDK, CPU Basic).

Serves BOTH:
  1. Authenticated BumbleCore Native Inference API at root:
       GET  /health
       GET  /v1/models
       POST /v1/generate
       POST /v1/chat/completions
     (connects directly to Vercel via GAJAHMADA_INFERENCE_URL + GAJAHMADA_INFERENCE_KEY)
  2. Lightweight Gradio status UI at /gradio (root / redirects to /gradio).
"""
from __future__ import annotations

import importlib
import os

from fastapi.responses import RedirectResponse
import uvicorn

from gajahmada_ai.inference_server.app import InferenceServiceConfig, create_inference_app

os.environ.setdefault("GAJAHMADA_HF_MODEL_REPO", "Hoedhud/GNNM_bumblecore_12m")
os.environ.setdefault("GAJAHMADA_HF_MODEL_CACHE_DIR", "/tmp/gajahmada_hf_model")
os.environ.setdefault("GAJAHMADA_INFERENCE_DEVICE", "cpu")
os.environ.setdefault("GAJAHMADA_INFERENCE_PRECISION", "fp32")

cfg = InferenceServiceConfig.from_env()
app = create_inference_app(config=cfg)


@app.get("/", include_in_schema=False)
def _root_redirect():
    return RedirectResponse(url="/gradio")


gr = importlib.import_module("gradio")
with gr.Blocks(title="GajahMada BumbleCore-12M Gateway") as demo:
    gr.Markdown(
        "# GajahMada AI — BumbleCore-12M-GK-v1.1 Inference Gateway\n"
        f"- **Model Repo:** `{cfg.hf_model_repo}`\n"
        "- **Health Check:** `/health`\n"
        "- **API Endpoints:** `/v1/models`, `/v1/generate`, `/v1/chat/completions` "
        "(diproteksi `GAJAHMADA_INFERENCE_KEY`)\n"
        "- **Vercel Integration:** Set `GAJAHMADA_INFERENCE_URL` dan `GAJAHMADA_INFERENCE_KEY` di Vercel."
    )

app = gr.mount_gradio_app(app, demo, path="/gradio")

if __name__ == "__main__":
    port = int(
        os.environ.get("GRADIO_SERVER_PORT")
        or os.environ.get("PORT")
        or os.environ.get("GAJAHMADA_INFERENCE_PORT")
        or "7860"
    )
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
