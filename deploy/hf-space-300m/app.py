"""
GajahMada AI — BumbleCore-300M Inference Gateway for Hugging Face Spaces
(works on both Gradio ZeroGPU and Gradio CPU Basic).

Disables Gradio SSR Node proxy (`ssr_mode=False`) so `/health` and `/v1/*`
are served directly by Python FastAPI without Node proxy interception.
"""
from __future__ import annotations

import importlib
import os
import threading

try:
    import spaces  # type: ignore
except Exception:
    spaces = None

from gajahmada_ai.inference_server.app import InferenceServiceConfig, create_inference_app

os.environ.setdefault("GAJAHMADA_HF_MODEL_REPO", "Hoedhud/GNNM_bumblecore_300m")
os.environ.setdefault("GAJAHMADA_HF_MODEL_CACHE_DIR", "/tmp/gajahmada_hf_model")
os.environ.setdefault("GAJAHMADA_INFERENCE_DEVICE", "cpu")
os.environ.setdefault("GAJAHMADA_INFERENCE_PRECISION", "fp32")

cfg = InferenceServiceConfig.from_env()
bumblecore_app = create_inference_app(config=cfg)

gr = importlib.import_module("gradio")


def _status_check() -> str:
    return f"OK — model={cfg.hf_model_repo}"


if spaces is not None:
    _status_check = spaces.GPU(_status_check)

with gr.Blocks(title="GajahMada BumbleCore-300M Gateway") as demo:
    gr.Markdown(
        "# GajahMada AI — GNNM-BumbleCore-300M Inference Gateway\n"
        f"- **Model Repo:** `{cfg.hf_model_repo}` (`303,350,784` params)\n"
        "- **Health Check:** `/health`\n"
        "- **API Endpoints:** `/v1/models`, `/v1/generate`, `/v1/chat/completions` "
        "(diproteksi `GAJAHMADA_INFERENCE_KEY`)\n"
        "- **Vercel Integration:** Set `GAJAHMADA_INFERENCE_URL_300M` dan `GAJAHMADA_INFERENCE_KEY_300M` di Vercel."
    )
    out = gr.Textbox(label="Gateway Status", value=f"Ready ({cfg.hf_model_repo})")
    gr.Button("Check Status").click(fn=_status_check, outputs=out)

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
    ssr_mode=False,
    prevent_thread_lock=True,
)

if getattr(demo, "app", None) is not None:
    _gradio_stack = demo.app.middleware_stack or demo.app.build_middleware_stack()

    async def _bumblecore_dispatch(scope, receive, send):
        if scope.get("type") == "http":
            path = scope.get("path", "")
            if path == "/health" or path.startswith("/v1/"):
                return await bumblecore_app(scope, receive, send)
        return await _gradio_stack(scope, receive, send)

    demo.app.middleware_stack = _bumblecore_dispatch
    print("BumbleCore-300M Gateway ASGI dispatch attached (ssr_mode=False)", flush=True)

threading.Event().wait()
