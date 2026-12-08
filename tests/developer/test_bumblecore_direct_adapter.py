"""
Tests for Direct Native BumbleCore 300M Inference Adapter & /v1 Gateway integration.
"""
from __future__ import annotations

import os
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.developer import DeveloperPlatformService
from gajahmada_ai.developer.bumblecore_adapter import (
    BumbleCoreAdapterError,
    BumbleCoreGenerationResponse,
    BumbleCoreInferenceAdapter,
)


class _StubNativeAdapter(BumbleCoreInferenceAdapter):
    """Deterministic stub adapter verifying gateway wiring without loading 1.34GB weights in fast unit runs."""

    def __init__(self):
        super().__init__(auto_load_local=False)
        self._readiness_state = "READY"
        self._warmup_verified = True
        self._startup_time_ms = 1234.5

    def is_ready(self) -> bool:
        return not self._shutting_down

    def generate_chat(self, *, messages, max_tokens=256, temperature=0.7, top_p=0.9, top_k=None, repetition_penalty=None, stop=None, seed=None, stream=False, n=1, extra_params=None):
        self.validate_parameters(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            stop=stop,
            n=n,
            extra_params=extra_params,
        )
        if stream:
            raise BumbleCoreAdapterError("Streaming not enabled", code="STREAMING_NOT_SUPPORTED", status_code=400)
        return BumbleCoreGenerationResponse(
            text="BumbleCore 300M native response.",
            model_id="gnnm-bumblecore-300m",
            prompt_tokens=14,
            completion_tokens=7,
            total_tokens=21,
            metering_mode="actual",
            tokenizer_source="GNNMBPETokenizer",
            latency_ms=42.5,
            first_token_latency_ms=11.2,
            tokens_per_second=164.7,
            finish_reason="stop",
            runtime_mode="local_native",
            checkpoint_sha256="abcdef1234567890abcdef1234567890",
        )


def test_parameter_validation_rejects_unsupported_openai_fields():
    # Valid BumbleCore params pass
    stops = BumbleCoreInferenceAdapter.validate_parameters(
        max_tokens=128, temperature=0.7, top_p=0.9, top_k=40, repetition_penalty=1.15, stop=["\n\n"]
    )
    assert stops == ["\n\n"]

    # Unsupported params rejected explicitly
    with pytest.raises(BumbleCoreAdapterError) as exc_tools:
        BumbleCoreInferenceAdapter.validate_parameters(
            max_tokens=128, temperature=0.7, top_p=0.9, extra_params={"tools": [{"type": "function"}]}
        )
    assert exc_tools.value.code == "UNSUPPORTED_PARAMETER"

    with pytest.raises(BumbleCoreAdapterError) as exc_n:
        BumbleCoreInferenceAdapter.validate_parameters(max_tokens=128, temperature=0.7, top_p=0.9, n=2)
    assert exc_n.value.code == "UNSUPPORTED_PARAMETER"


def test_gateway_routes_bumblecore_300m_via_adapter_with_actual_token_metering(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DATABASE_URL", raising=False)
    server.ensure_initialized()
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DATABASE_URL", raising=False)

    svc = DeveloperPlatformService(db_path=str(tmp_path / "bc_adapter.db"), require_durable=False)
    stub_adapter = _StubNativeAdapter()
    svc.bumblecore_adapter = stub_adapter
    svc.gateway.bumblecore_adapter = stub_adapter
    svc.catalog._bumblecore_adapter = stub_adapter
    monkeypatch.setattr(server, "developer_service", svc)

    c = TestClient(server.app)
    reg = c.post(
        "/api/v2/developer/auth/register",
        json={"email": "bc@gajahmada.id", "password": "StrongPassword123!", "display_name": "BC Dev"},
    ).json()
    key = c.post(
        "/api/v2/developer/keys",
        headers={"X-Developer-Session": reg["session_token"]},
        json={"name": "BC Key", "environment": "live"},
    ).json()["api_key"]
    hdr = {"Authorization": f"Bearer {key}"}

    # Runtime health endpoint
    rh = c.get("/api/v2/developer/runtime/health")
    assert rh.status_code == 200
    assert rh.json()["model_id"] == "gnnm-bumblecore-300m"

    # Unsupported parameter rejected with 400 (never silently ignored)
    bad = c.post(
        "/v1/chat/completions",
        headers=hdr,
        json={
            "model": "gnnm-bumblecore-300m",
            "messages": [{"role": "user", "content": "Halo"}],
            "response_format": {"type": "json_object"},
        },
    )
    assert bad.status_code == 400
    assert bad.json()["detail"]["error"]["code"] == "UNSUPPORTED_PARAMETER"

    # Native adapter completion returns actual tokenizer usage & first-token latency
    ok = c.post(
        "/v1/chat/completions",
        headers=hdr,
        json={
            "model": "gnnm-bumblecore-300m",
            "messages": [{"role": "user", "content": "Jelaskan AI."}],
            "max_tokens": 64,
            "temperature": 0.7,
            "top_k": 40,
            "repetition_penalty": 1.15,
            "stop": ["\n\n"],
        },
    )
    assert ok.status_code == 200, ok.text
    body = ok.json()
    assert body["choices"][0]["message"]["content"] == "BumbleCore 300M native response."
    assert body["usage"]["metering_mode"] == "actual"
    assert body["usage"]["tokenizer_source"] == "GNNMBPETokenizer"
    assert body["usage"]["total_tokens"] == 21
    assert body["gajahmada"]["first_token_latency_ms"] == 11.2
    assert body["gajahmada"]["runtime_mode"] == "local_native"
    assert body["gajahmada"]["checkpoint_sha256_prefix"] == "abcdef1234567890"


def test_real_bumblecore_300m_checkpoint_native_inference():
    """Loads actual local BumbleCore 300M safetensors checkpoint when PyTorch + weights are present."""
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("PyTorch not installed in this Python environment")

    ckpt_dir = Path(__file__).resolve().parents[2] / "models" / "bumblecore-300m-card-sync"
    if not (ckpt_dir / "model.safetensors").exists():
        pytest.skip("Local BumbleCore 300M checkpoint not found")

    adapter = BumbleCoreInferenceAdapter(checkpoint_dir=str(ckpt_dir), max_concurrent=2, auto_load_local=False)
    health = adapter.startup_load_local(str(ckpt_dir))
    assert health["ready"] is True
    assert health["warmup_verified"] is True
    assert health["context_length"] == 2048
    assert health["vocab_size"] == 32000

    res = adapter.generate_chat(
        messages=[{"role": "user", "content": "Apa itu Indonesia?"}],
        max_tokens=16,
        temperature=0.7,
        top_k=40,
        repetition_penalty=1.15,
    )
    assert res.metering_mode == "actual"
    assert res.tokenizer_source == "GNNMBPETokenizer"
    assert res.prompt_tokens > 0
    assert res.completion_tokens >= 1
    assert res.latency_ms > 0
    assert res.first_token_latency_ms > 0
    adapter.shutdown()
    assert adapter.is_ready() is False
