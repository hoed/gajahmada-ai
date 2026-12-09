"""
Routing tests for the dedicated BumbleCore 12M adapter path in the /v1 gateway.

Regression guard: the 12M adapter must be wired into DeveloperAPIGateway and every
request for `gnnm-bumblecore-12m` must be served by that adapter (dedicated
GAJAHMADA_INFERENCE_URL_12M node), never fall through to the generic router
(which yields MODEL_RUNTIME_UNAVAILABLE on serverless control planes).
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.developer import DeveloperPlatformService
from gajahmada_ai.developer.bumblecore_adapter import (
    BumbleCoreGenerationResponse,
    BumbleCoreInferenceAdapter,
)


class _StubAdapter(BumbleCoreInferenceAdapter):
    """Ready stub that identifies which node served the request."""

    def __init__(self, label: str, model_id: str):
        super().__init__(auto_load_local=False)
        self.label = label
        self.model_id = model_id

    def is_ready(self) -> bool:
        return True

    def generate_chat(self, *, messages, max_tokens=256, temperature=0.7, top_p=0.9, **kwargs):
        return BumbleCoreGenerationResponse(
            text=f"served-by-{self.label}",
            model_id=self.model_id,
            prompt_tokens=5,
            completion_tokens=3,
            total_tokens=8,
            metering_mode="actual",
            tokenizer_source="stub",
            latency_ms=1.0,
            first_token_latency_ms=0.5,
            tokens_per_second=100.0,
            runtime_mode="remote_inference_node",
        )


def _make_client(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DATABASE_URL", raising=False)
    server.ensure_initialized()
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DATABASE_URL", raising=False)

    svc = DeveloperPlatformService(db_path=str(tmp_path / "bc12m.db"), require_durable=False)
    svc.catalog.upsert_model(
        {
            "model_id": "gnnm-bumblecore-12m",
            "display_name": "GNNM BumbleCore 12M",
            "canonical_name": "GNNM-BumbleCore-12M",
            "context_length": 2048,
            "max_output_tokens": 512,
            "status": "ACTIVE",
            "min_plan_tier": "FREE",
        },
        actor_id="test",
    )
    monkeypatch.setattr(server, "developer_service", svc)

    c = TestClient(server.app)
    reg = c.post(
        "/api/v2/developer/auth/register",
        json={"email": "bc12m@gajahmada.id", "password": "StrongPassword123!", "display_name": "BC12M"},
    ).json()
    key = c.post(
        "/api/v2/developer/keys",
        headers={"X-Developer-Session": reg["session_token"]},
        json={"name": "12M Key", "environment": "live"},
    ).json()["api_key"]
    return c, svc, {"Authorization": f"Bearer {key}"}


def test_service_wires_dedicated_12m_adapter_into_gateway(tmp_path, monkeypatch):
    monkeypatch.setenv("GAJAHMADA_INFERENCE_URL_12M", "https://bc12m.example.test")
    monkeypatch.setenv("GAJAHMADA_INFERENCE_KEY_12M", "test-12m-key")

    _, svc, _ = _make_client(tmp_path, monkeypatch)

    assert svc.bumblecore_adapter_12m is not None
    # The gateway must receive the SAME 12M adapter instance (regression: it was omitted).
    assert svc.gateway.bumblecore_adapter_12m is svc.bumblecore_adapter_12m
    assert svc.bumblecore_adapter_12m._remote_url == "https://bc12m.example.test"
    assert svc.bumblecore_adapter_12m._remote_api_key == "test-12m-key"


def test_chat_completions_12m_routes_to_dedicated_adapter(tmp_path, monkeypatch):
    monkeypatch.setenv("GAJAHMADA_INFERENCE_URL_12M", "https://bc12m.example.test")
    monkeypatch.setenv("GAJAHMADA_INFERENCE_KEY_12M", "test-12m-key")

    c, svc, hdr = _make_client(tmp_path, monkeypatch)

    twelve = _StubAdapter("12m", "gnnm-bumblecore-12m")
    threehundred = _StubAdapter("300m", "gnnm-bumblecore-300m")
    svc.bumblecore_adapter_12m = twelve
    svc.bumblecore_adapter = threehundred
    svc.gateway.bumblecore_adapter_12m = twelve
    svc.gateway.bumblecore_adapter = threehundred
    svc.catalog._bumblecore_adapter = threehundred

    r12 = c.post(
        "/v1/chat/completions",
        headers=hdr,
        json={"model": "gnnm-bumblecore-12m", "messages": [{"role": "user", "content": "siapa kamu"}], "max_tokens": 64},
    )
    assert r12.status_code == 200, r12.text
    body = r12.json()
    assert body["choices"][0]["message"]["content"] == "served-by-12m"
    assert body["model"] == "gnnm-bumblecore-12m"

    r300 = c.post(
        "/v1/chat/completions",
        headers=hdr,
        json={"model": "gnnm-bumblecore-300m", "messages": [{"role": "user", "content": "siapa kamu"}], "max_tokens": 64},
    )
    assert r300.status_code == 200, r300.text
    assert r300.json()["choices"][0]["message"]["content"] == "served-by-300m"


def test_chat_completions_12m_does_not_fall_through_when_adapter_not_ready(tmp_path, monkeypatch):
    monkeypatch.setenv("GAJAHMADA_INFERENCE_URL_12M", "https://bc12m.example.test")
    monkeypatch.setenv("GAJAHMADA_INFERENCE_KEY_12M", "test-12m-key")

    c, svc, hdr = _make_client(tmp_path, monkeypatch)

    twelve = _StubAdapter("12m", "gnnm-bumblecore-12m")
    twelve.is_ready = lambda: False  # type: ignore[assignment]
    svc.bumblecore_adapter_12m = twelve
    svc.gateway.bumblecore_adapter_12m = twelve

    r = c.post(
        "/v1/chat/completions",
        headers=hdr,
        json={"model": "gnnm-bumblecore-12m", "messages": [{"role": "user", "content": "siapa kamu"}], "max_tokens": 64},
    )
    assert r.status_code == 503, r.text
    assert r.json()["detail"]["error"]["code"] == "MODEL_RUNTIME_UNAVAILABLE"


class _FakeResp:
    status_code = 200

    def __init__(self, model_name: str):
        self._model = model_name

    def json(self):
        return {
            "model": self._model,
            "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            "gajahmada_provenance": {"checkpoint_sha256": "abc"},
        }


class _FakeClient:
    captured: dict = {}

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def post(self, url, headers=None, json=None):
        _FakeClient.captured = {"url": url, "headers": headers, "json": json}
        return _FakeResp("GNNM-01-12M")


def _adapter(monkeypatch, **kwargs):
    import gajahmada_ai.developer.bumblecore_adapter as mod

    monkeypatch.setattr(mod.httpx, "Client", _FakeClient)
    return BumbleCoreInferenceAdapter(
        remote_url="https://bc12m.example.test",
        remote_api_key="k",
        auto_load_local=False,
        **kwargs,
    )


def test_remote_payload_omits_model_when_not_pinned(monkeypatch):
    a = _adapter(monkeypatch)
    res = a.generate_chat(messages=[{"role": "user", "content": "siapa kamu"}], max_tokens=8)
    assert "model" not in _FakeClient.captured["json"]
    assert _FakeClient.captured["url"] == "https://bc12m.example.test/v1/chat/completions"
    # Response reports the model the node actually served.
    assert res.model_id == "GNNM-01-12M"


def test_remote_payload_includes_explicit_model_id(monkeypatch):
    a = _adapter(monkeypatch, remote_model_id="GNNM-01-12M")
    a.generate_chat(messages=[{"role": "user", "content": "halo"}], max_tokens=8)
    assert _FakeClient.captured["json"]["model"] == "GNNM-01-12M"


def test_service_12m_adapter_does_not_pin_300m_model_name(tmp_path, monkeypatch):
    monkeypatch.setenv("GAJAHMADA_INFERENCE_URL_12M", "https://bc12m.example.test")
    monkeypatch.setenv("GAJAHMADA_INFERENCE_KEY_12M", "test-12m-key")
    monkeypatch.delenv("GAJAHMADA_INFERENCE_MODEL_12M", raising=False)

    _, svc, _ = _make_client(tmp_path, monkeypatch)
    assert svc.bumblecore_adapter_12m._remote_model_id is None
    # 300M adapter keeps its pinned name for backward compatibility.
    assert svc.bumblecore_adapter._remote_model_id == "GNNM-BumbleCore-300M"
