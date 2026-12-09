"""
Batch 3 Acceptance Tests — Standalone FastAPI BumbleCore Inference API (`test_bumblecore_batch3_inference_api.py`).

Verifies:
1. Standard CI tests (no PyTorch required):
   - GET /health degraded status & resource telemetry when model not loaded
   - Fail-closed API key authentication (503 when server key unset, 401 missing, 403 wrong key)
   - Structured validation errors (422 without leaking raw prompt in error details)
   - Sliding-window per-IP rate limiting (429 + Retry-After)
   - Model unavailable structured 503 on /v1/generate and /v1/chat/completions
   - Privacy-safe request logging (NEVER records raw user prompt or API key!)
2. Full PyTorch Inference API tests (runs in `.venv312` / CUDA hosts):
   - Live native BumbleCore checkpoint served via GET /health & GET /v1/models
   - POST /v1/generate (JSON + SSE `text/event-stream` token streaming)
   - POST /v1/chat/completions (JSON + SSE `chat.completion.chunk` streaming)
   - Request timeout enforcement (504 `INFERENCE_TIMEOUT`)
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

from gajahmada_ai.gnnm.bumblecore.architecture import build_bumblecore_smoke_config
from gajahmada_ai.gnnm.inference import BumbleCoreInferenceRuntime
from gajahmada_ai.gnnm.model import GNNMTransformer, HAS_TORCH, torch
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.inference_server.app import InferenceServiceConfig, create_inference_app

TEST_KEY = "gm-infer-test-secret-key-2026-valid"


def test_inference_api_auth_validation_ratelimit_and_privacy_without_torch() -> None:
    # 1. Server with unconfigured key fails closed (503)
    unconf_app = create_inference_app(
        config=InferenceServiceConfig(api_key="", auto_load_on_startup=False, node_id="node-unconf")
    )
    unconf_client = TestClient(unconf_app)
    r_unconf = unconf_client.get("/v1/models", headers={"Authorization": f"Bearer {TEST_KEY}"})
    assert r_unconf.status_code == 503
    assert r_unconf.json()["error"]["code"] == "SERVER_KEY_UNCONFIGURED"

    # 2. Configured server without loaded model: /health returns degraded, auth/validation/rate-limit enforced
    cfg = InferenceServiceConfig(
        api_key=TEST_KEY,
        auto_load_on_startup=False,
        node_id="node-ci-01",
        rate_limit_per_minute=3,
    )
    app = create_inference_app(config=cfg)
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    hb = h.json()
    assert hb["status"] == "degraded"
    assert hb["model_loaded"] is False
    assert hb["external_providers_used"] is False
    assert hb["node_id"] == "node-ci-01"
    assert "cpu_percent" in hb["resources"]

    # Missing key -> 401; wrong key -> 403
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong-secret-key-999"}).status_code == 403

    # Validation error -> structured 422 & prompt secret NEVER stored in logs
    sensitive_prompt = "RAHASIA_PENGGUNA_TIDAK_BOLEH_BOCOR_998877"
    r_422 = client.post(
        "/v1/generate",
        headers={"Authorization": f"Bearer {TEST_KEY}"},
        json={"prompt": sensitive_prompt, "temperature": 9.9},  # invalid temperature > 2.0
    )
    assert r_422.status_code == 422
    assert r_422.json()["error"]["code"] == "INVALID_REQUEST"
    assert sensitive_prompt not in r_422.text

    # Valid auth when model not loaded -> structured 503 MODEL_UNAVAILABLE (3 requests within limit=4)
    r_503_a = client.post(
        "/v1/generate",
        headers={"Authorization": f"Bearer {TEST_KEY}"},
        json={"prompt": sensitive_prompt},
    )
    assert r_503_a.status_code == 503
    assert r_503_a.json()["error"]["code"] == "MODEL_UNAVAILABLE"

    r_503_b = client.post(
        "/v1/chat/completions",
        headers={"X-Inference-Key": TEST_KEY},
        json={"messages": [{"role": "user", "content": sensitive_prompt}]},
    )
    # Grounded-abstention contract: chat returns 200 with honest abstention when
    # model is unavailable but the curated knowledge base is enabled.
    assert r_503_b.status_code == 200
    assert r_503_b.json()["gajahmada_provenance"]["engine"] == "grounded-knowledge-abstention"

    r_ok_models = client.get("/v1/models", headers={"Authorization": f"Bearer {TEST_KEY}"})
    assert r_ok_models.status_code == 200
    assert r_ok_models.json()["data"] == []

    # 5th authenticated request within 60s window exceeds rate_limit_per_minute=4 -> 429
    r_429 = client.get("/v1/models", headers={"Authorization": f"Bearer {TEST_KEY}"})
    assert r_429.status_code == 429
    assert r_429.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
    assert r_429.headers.get("retry-after") == "60"

    # Privacy audit check: neither `sensitive_prompt` nor `TEST_KEY` appears anywhere in server request_logs
    logs_dump = json.dumps(list(app.state.inference.request_logs))
    assert sensitive_prompt not in logs_dump
    assert TEST_KEY not in logs_dump


def _run_pytorch_inference_api_suite() -> None:
    assert HAS_TORCH and torch is not None
    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = Path(td) / "bumblecore_smoke_ckpt"
        ckpt_dir.mkdir()

        tok = GNNMBPETokenizer()
        tok.train(["GajahMada BumbleCore adalah engine inferensi native."] * 8, target_vocab_size=300)
        cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size)
        torch.manual_seed(7)
        model = GNNMTransformer(cfg)
        cfg.save(str(ckpt_dir / "config.json"))
        tok.save(str(ckpt_dir / "tokenizer.json"))
        torch.save(model.state_dict(), str(ckpt_dir / "model.pt"))

        runtime = BumbleCoreInferenceRuntime(str(ckpt_dir), device="cpu")
        svc_cfg = InferenceServiceConfig(
            api_key=TEST_KEY,
            node_id="gpu-node-01",
            auto_load_on_startup=False,
            rate_limit_per_minute=100,
        )
        app = create_inference_app(config=svc_cfg, runtime=runtime)
        client = TestClient(app)
        hdrs = {"Authorization": f"Bearer {TEST_KEY}"}

        # 1. /health & /v1/models with loaded native model
        rh = client.get("/health")
        assert rh.status_code == 200
        assert rh.json()["status"] == "ok"
        assert rh.json()["model_loaded"] is True
        assert rh.json()["model"]["checkpoint_sha256"] == runtime.checkpoint_sha256

        rm = client.get("/v1/models", headers=hdrs)
        assert rm.status_code == 200
        assert len(rm.json()["data"]) == 1
        assert rm.json()["data"][0]["id"] == cfg.name

        # 2. POST /v1/generate (sync JSON + SSE stream)
        rg = client.post(
            "/v1/generate",
            headers=hdrs,
            json={"prompt": "GajahMada", "max_new_tokens": 8, "temperature": 0.0},
        )
        assert rg.status_code == 200
        gb = rg.json()
        assert gb["object"] == "text_completion"
        assert gb["checkpoint_sha256"] == runtime.checkpoint_sha256
        assert gb["usage"]["completion_tokens"] <= 8

        rg_stream = client.post(
            "/v1/generate",
            headers=hdrs,
            json={"prompt": "GajahMada", "max_new_tokens": 8, "temperature": 0.0, "stream": True},
        )
        assert rg_stream.status_code == 200
        assert "text/event-stream" in rg_stream.headers.get("content-type", "")
        assert "data: [DONE]" in rg_stream.text
        deltas = []
        for line in rg_stream.text.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                pkt = json.loads(line[6:])
                if pkt.get("delta"):
                    deltas.append(pkt["delta"])
        assert "".join(deltas).strip() == gb["text"]

        # 3. POST /v1/chat/completions (sync JSON + SSE stream)
        rc = client.post(
            "/v1/chat/completions",
            headers=hdrs,
            json={
                "messages": [{"role": "user", "content": "Apa itu GajahMada?"}],
                "max_tokens": 10,
                "temperature": 0.0,
            },
        )
        assert rc.status_code == 200
        cb = rc.json()
        assert cb["object"] == "chat.completion"
        assert cb["choices"][0]["message"]["role"] == "assistant"
        assert cb["gajahmada_provenance"]["engine"] == "bumblecore-native"

        rc_stream = client.post(
            "/v1/chat/completions",
            headers=hdrs,
            json={
                "messages": [{"role": "user", "content": "Apa itu GajahMada?"}],
                "max_tokens": 10,
                "temperature": 0.0,
                "stream": True,
            },
        )
        assert rc_stream.status_code == 200
        assert "data: [DONE]" in rc_stream.text
        chat_deltas = []
        for line in rc_stream.text.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                pkt = json.loads(line[6:])
                choices = pkt.get("choices") or []
                if choices and choices[0].get("delta", {}).get("content"):
                    chat_deltas.append(choices[0]["delta"]["content"])
        assert "".join(chat_deltas).strip() == cb["choices"][0]["message"]["content"]

        # 4. Timeout guard -> 504 INFERENCE_TIMEOUT
        r_to = client.post(
            "/v1/generate",
            headers=hdrs,
            json={"prompt": "GajahMada", "max_new_tokens": 64, "timeout_sec": 1e-7},
        )
        assert r_to.status_code == 504
        assert r_to.json()["error"]["code"] == "INFERENCE_TIMEOUT"

    print("ALL_PYTORCH_BATCH3_INFERENCE_API_TESTS_PASSED")


if pytest is not None:
    @pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for live BumbleCore Inference API execution")
    def test_pytorch_bumblecore_inference_api() -> None:
        _run_pytorch_inference_api_suite()


if __name__ == "__main__":
    test_inference_api_auth_validation_ratelimit_and_privacy_without_torch()
    _run_pytorch_inference_api_suite()
