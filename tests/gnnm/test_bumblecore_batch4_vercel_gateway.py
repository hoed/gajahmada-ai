"""
Batch 4 Acceptance Tests — Vercel Control Plane <-> BumbleCore Gateway Integration
(`test_bumblecore_batch4_vercel_gateway.py`).

Verifies:
1. Simulated `VERCEL=1` with `GAJAHMADA_INFERENCE_URL` + `GAJAHMADA_INFERENCE_KEY` routes
   `RemoteBumbleCoreGatewayBackend`, `ModelRouter`, `/api/v2/platform/status`, and `/ai/chat`
   to the dedicated BumbleCore Inference API without loading PyTorch locally on Vercel.
2. `GAJAHMADA_INFERENCE_KEY` and raw gateway URLs are NEVER exposed to browser/client responses.
3. SSRF guard blocks cloud metadata URLs (`169.254.169.254`) in `GAJAHMADA_INFERENCE_URL`.
4. `VERCEL=1` without `GAJAHMADA_INFERENCE_URL` keeps `neural_inference_active=False`.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

try:
    import pytest
except ImportError:
    pytest = None  # type: ignore

from fastapi.testclient import TestClient
import httpx

from gajahmada_ai.api import server
from gajahmada_ai.gnnm.bumblecore.architecture import build_bumblecore_smoke_config
from gajahmada_ai.gnnm.inference import BumbleCoreInferenceRuntime
from gajahmada_ai.gnnm.model import GNNMTransformer, HAS_TORCH, torch
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.inference_server.app import InferenceServiceConfig, create_inference_app
from gajahmada_ai.neural.gateway_backend import RemoteBumbleCoreGatewayBackend
from gajahmada_ai.neural.router import ModelRouter


def test_gateway_ssrf_and_secret_redaction_without_torch(monkeypatch) -> None:
    secret_key = "gm-infer-vercel-gateway-secret-99887766"
    gw_ssrf = RemoteBumbleCoreGatewayBackend(
        inference_url="http://169.254.169.254/latest/meta-data",
        inference_key=secret_key,
    )
    assert gw_ssrf.load_model() is False
    assert "SSRF" in (gw_ssrf._load_error or "")
    assert secret_key not in repr(gw_ssrf)
    assert secret_key not in json.dumps(gw_ssrf.health())

    # Simulated VERCEL=1 without gateway URL -> native_model_inference.active must be False
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("GAJAHMADA_INFERENCE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_INFERENCE_KEY", raising=False)
    router = ModelRouter()
    res = router.load_available_models()
    assert res["gajahmada-native"] is False
    assert res["bumblecore-gateway"] is False
    assert router.get_active_neural_backend() is None


def test_vercel_prefers_300m_gateway_as_default_when_both_gateways_are_healthy(monkeypatch) -> None:
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("GAJAHMADA_INFERENCE_URL", "https://gateway-12m.example.test")
    monkeypatch.setenv("GAJAHMADA_INFERENCE_KEY", "gateway-12m-secret-key-123456")
    monkeypatch.setenv("GAJAHMADA_INFERENCE_URL_300M", "https://gateway-300m.example.test")
    monkeypatch.setenv("GAJAHMADA_INFERENCE_KEY_300M", "gateway-300m-secret-key-123456")
    auth_headers = {}

    def handler(request: httpx.Request) -> httpx.Response:
        auth_headers[request.url.host] = request.headers.get("Authorization")
        model_id = "GNNM-BumbleCore-300M" if "300m" in request.url.host else "GNNM-01-12M"
        return httpx.Response(
            200,
            json={
                "model_loaded": True,
                "node_id": f"node-{model_id}",
                "model": {"id": model_id, "context_length": 2048, "precision": "fp32"},
            },
        )

    import gajahmada_ai.neural.gateway_backend as gateway_module

    monkeypatch.setattr(gateway_module, "validate_peer_url", lambda url, **kwargs: (True, url.rstrip("/")))
    router = ModelRouter(gateway_transport=httpx.MockTransport(handler))
    loaded = router.load_available_models()

    assert loaded["bumblecore-gateway"] is True
    assert loaded["bumblecore-300m-gateway"] is True
    assert router.registry.active_model_id == "bumblecore-300m-gateway"
    active = router.get_active_neural_backend()
    assert active is not None
    assert active.metadata.model_id == "GNNM-BumbleCore-300M"
    assert auth_headers["gateway-300m.example.test"] == "Bearer gateway-300m-secret-key-123456"


def _run_pytorch_vercel_gateway_e2e() -> None:
    assert HAS_TORCH and torch is not None
    secret_key = "gm-infer-e2e-vercel-secret-key-2026"
    secret_url = "https://bumblecore-gpu-node.internal.example:8090"

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "ckpt"
        ckpt.mkdir()
        tok = GNNMBPETokenizer()
        tok.train(["GajahMada BumbleCore berjalan di inference node khusus."] * 6, target_vocab_size=300)
        cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size)
        model = GNNMTransformer(cfg)
        cfg.save(str(ckpt / "config.json"))
        tok.save(str(ckpt / "tokenizer.json"))
        torch.save(model.state_dict(), str(ckpt / "model.pt"))

        runtime = BumbleCoreInferenceRuntime(str(ckpt), device="cpu")
        inf_app = create_inference_app(
            config=InferenceServiceConfig(api_key=secret_key, node_id="gpu-docker-01", auto_load_on_startup=False),
            runtime=runtime,
        )
        inf_client = TestClient(inf_app)

        class _SyncASGITransport(httpx.BaseTransport):
            def handle_request(self, request: httpx.Request) -> httpx.Response:
                r = inf_client.request(
                    method=request.method,
                    url=request.url.raw_path.decode("ascii"),
                    headers=dict(request.headers),
                    content=request.content,
                )
                return httpx.Response(status_code=r.status_code, headers=r.headers, content=r.content)

        transport = _SyncASGITransport()

        old_vercel = server.os.environ.get("VERCEL")
        server.ensure_initialized()
        assert server.engine is not None
        orig_router = server.engine.router
        orig_cog_router = server.cognitive_pipeline.model_router
        try:
            server.os.environ["VERCEL"] = "1"
            gw_router = ModelRouter(
                inference_gateway_url=secret_url,
                inference_gateway_key=secret_key,
                gateway_transport=transport,
            )
            # Mock validate_peer_url DNS check for synthetic test hostname while keeping SSRF logic intact
            import gajahmada_ai.neural.gateway_backend as gw_mod

            orig_val = gw_mod.validate_peer_url
            gw_mod.validate_peer_url = lambda u, **kw: (True, u.rstrip("/"))
            try:
                loaded = gw_router.load_available_models()
            finally:
                gw_mod.validate_peer_url = orig_val

            assert loaded["bumblecore-gateway"] is True
            assert loaded["gajahmada-native"] is False  # NEVER loads PyTorch on Vercel!

            server.engine.router = gw_router
            server.cognitive_pipeline.model_router = gw_router
            client = TestClient(server.app)

            # 1. Platform status reflects active remote BumbleCore gateway & NEVER leaks key/URL
            st = client.get("/api/v2/platform/status")
            assert st.status_code == 200
            st_body = st.json()
            assert st_body["native_model_inference"]["active"] is True
            assert st_body["native_model_inference"]["gateway_connected"] is True
            assert st_body["native_model_inference"]["active_backend"] == "bumblecore-gateway"
            assert st_body["native_model_inference"]["checkpoint_sha256"] == runtime.checkpoint_sha256
            assert secret_key not in st.text
            assert secret_url not in st.text

            # 2. Chat endpoint routes through BumbleCore gateway & never exposes key/URL
            chat_r = client.post("/ai/chat", json={"prompt": "Jelaskan singkat tentang GajahMada!"})
            assert chat_r.status_code == 200
            chat_body = chat_r.json()
            assert chat_body["capabilities_used"]["neural_used_in_this_call"] is True
            assert chat_body["capabilities_used"]["active_neural_backend"] == "bumblecore-gateway"
            assert secret_key not in chat_r.text
            assert secret_url not in chat_r.text
        finally:
            if old_vercel is None:
                server.os.environ.pop("VERCEL", None)
            else:
                server.os.environ["VERCEL"] = old_vercel
            server.engine.router = orig_router
            server.cognitive_pipeline.model_router = orig_cog_router

    print("ALL_PYTORCH_BATCH4_VERCEL_GATEWAY_TESTS_PASSED")


def test_gateway_auto_fallback_and_auto_reconnect() -> None:
    """When local node goes offline, Vercel falls back cleanly; when back online, it auto-reconnects."""
    import httpx
    from gajahmada_ai.neural.router import ModelRouter

    node_online = {"value": True}

    def handler(request: httpx.Request) -> httpx.Response:
        if not node_online["value"]:
            return httpx.Response(530, json={"error": {"code": "TUNNEL_OFFLINE"}})
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "model_loaded": True,
                    "node_id": "local-pc",
                    "model": {"id": "GNNM-BumbleCore-300M", "context_length": 2048, "precision": "fp32"},
                },
            )
        if request.url.path == "/v1/generate":
            return httpx.Response(
                200,
                json={"text": "Jawaban native BumbleCore", "model": "GNNM-BumbleCore-300M", "usage": {"completion_tokens": 3}},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    router = ModelRouter(
        inference_gateway_url="https://inference-node.example.com",
        inference_gateway_key="test-gateway-key-1234",
        gateway_transport=transport,
    )
    router.gateway_backend.retry_cooldown_sec = 0.0
    assert router.gateway_backend.load_model() is True
    assert router.get_active_neural_backend() is router.gateway_backend

    # Simulate local PC shutting down
    node_online["value"] = False
    res = router.route_generation("Halo")
    assert res.neural_used is False
    assert router.gateway_backend.metadata.is_loaded is False

    # While offline, router returns None so Vercel automatically uses built-in RAG + symbolic
    assert router.get_active_neural_backend() is None

    # Simulate local PC turning back on
    node_online["value"] = True
    reconnected = router.get_active_neural_backend()
    assert reconnected is router.gateway_backend
    assert router.gateway_backend.metadata.is_loaded is True


if pytest is not None:
    @pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for live BumbleCore gateway E2E test")
    def test_pytorch_vercel_gateway_e2e() -> None:
        _run_pytorch_vercel_gateway_e2e()


if __name__ == "__main__":
    _run_pytorch_vercel_gateway_e2e()
