"""
GajahMada AI — BumbleCore-12M-GK-v1.1 Gateway for FREE Hugging Face Spaces
(works natively on both Gradio ZeroGPU and Gradio CPU Basic).

Uses `demo.launch(prevent_thread_lock=True)` so Hugging Face's ZeroGPU proxy
handles port binding without conflicts, then attaches the authenticated
BumbleCore Native Inference ASGI app for `/health` and `/v1/*`.
"""
from __future__ import annotations

import importlib
import os
import threading

from gajahmada_ai.inference_server.app import InferenceServiceConfig, create_inference_app

os.environ.setdefault("GAJAHMADA_HF_MODEL_REPO", "Hoedhud/GNNM_bumblecore_12m")
os.environ.setdefault("GAJAHMADA_HF_MODEL_CACHE_DIR", "/tmp/gajahmada_hf_model")
os.environ.setdefault("GAJAHMADA_INFERENCE_DEVICE", "cpu")
os.environ.setdefault("GAJAHMADA_INFERENCE_PRECISION", "fp32")

cfg = InferenceServiceConfig.from_env()
bumblecore_app = create_inference_app(config=cfg)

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

demo.launch(prevent_thread_lock=True)

if getattr(demo, "app", None) is not None:
    _gradio_stack = demo.app.middleware_stack or demo.app.build_middleware_stack()

    async def _bumblecore_dispatch(scope, receive, send):
        if scope.get("type") == "http":
            path = scope.get("path", "")
            if path == "/health" or path.startswith("/v1/"):
                return await bumblecore_app(scope, receive, send)
        return await _gradio_stack(scope, receive, send)

    demo.app.middleware_stack = _bumblecore_dispatch

threading.Event().wait()
