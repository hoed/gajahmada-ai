"""
Integration & routing tests for GNNM-Tiny-01-GK-v1.0-20M (`gnnm-bumblecore-20m`)
in the Host API Dashboard (/developer), ModelCatalogService, and /v1 Gateway.
"""
from __future__ import annotations

import json
import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.developer import DeveloperPlatformService
from gajahmada_ai.developer.bumblecore_adapter import (
    BumbleCoreGenerationResponse,
    BumbleCoreInferenceAdapter,
)


class _StubModelAdapter(BumbleCoreInferenceAdapter):
    def __init__(self, label: str, model_id: str, canonical_name: str, *, ready: bool = True, max_seq: int = 256):
        super().__init__(
            model_id=model_id,
            canonical_name=canonical_name,
            default_context_length=max_seq,
            auto_load_local=False,
            allow_default_env_remote=False,
            allow_shared_native_runtime=False,
        )
        self.label = label
        self._stub_ready = ready

    def is_ready(self) -> bool:
        return self._stub_ready and not self._shutting_down

    def health_report(self):
        return {
            "model_id": self._model_id,
            "canonical_name": self._canonical_name,
            "ready": self.is_ready(),
            "readiness_state": "READY" if self.is_ready() else "NOT_LOADED",
            "runtime_mode": "remote_inference_node" if self.is_ready() else "unconfigured",
            "context_length": self._default_context_length,
            "vocab_size": 1024,
        }

    def generate_chat(self, *, messages, max_tokens=256, temperature=0.7, top_p=0.9, **kwargs):
        return BumbleCoreGenerationResponse(
            text=f"served-by-{self.label}",
            model_id=self._model_id,
            prompt_tokens=6,
            completion_tokens=4,
            total_tokens=10,
            metering_mode="actual",
            tokenizer_source="GNNMBPETokenizer (remote node)",
            latency_ms=1.5,
            first_token_latency_ms=0.8,
            tokens_per_second=80.0,
            runtime_mode="remote_inference_node",
        )


def _setup_client(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DATABASE_URL", raising=False)
    server.ensure_initialized()
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DATABASE_URL", raising=False)

    svc = DeveloperPlatformService(db_path=str(tmp_path / "bc20m.db"), require_durable=False)
    monkeypatch.setattr(server, "developer_service", svc)

    c = TestClient(server.app)
    reg = c.post(
        "/api/v2/developer/auth/register",
        json={"email": "bc20m@gajahmada.id", "password": "StrongPassword123!", "display_name": "BC20M"},
    ).json()
    key = c.post(
        "/api/v2/developer/keys",
        headers={"X-Developer-Session": reg["session_token"]},
        json={"name": "20M Key", "environment": "live"},
    ).json()["api_key"]
    return c, svc, {"Authorization": f"Bearer {key}"}


def test_20m_catalog_seed_and_default_plan_upgrade(tmp_path, monkeypatch):
    c, svc, hdr = _setup_client(tmp_path, monkeypatch)

    models_resp = c.get("/api/v2/developer/models")
    assert models_resp.status_code == 200
    by_id = {m["model_id"]: m for m in models_resp.json()["models"]}
    assert "gnnm-bumblecore-20m" in by_id
    m20 = by_id["gnnm-bumblecore-20m"]
    assert m20["canonical_name"] == "GNNM-Tiny-01-GK-v1.0-20M"
    assert m20["hf_repo"] == "Hoedhud/GNNM_tiny_01"
    assert m20["context_length"] == 256
    assert m20["max_output_tokens"] == 256
    assert m20["metadata"]["parameters"] == 984192

    # Aliases resolve cleanly in catalog lookup
    assert svc.catalog.get_model("GNNM-Tiny-01-GK-v1.0-20M")["model_id"] == "gnnm-bumblecore-20m"
    assert svc.catalog.get_model("gnnm-01-tiny")["model_id"] == "gnnm-bumblecore-20m"

    # Existing plans that had only [300m, 12m] get upgraded with 20m idempotently,
    # whereas custom admin plans are preserved untouched.
    with svc.storage.transaction() as conn:
        conn.execute(
            "UPDATE developer_pricing_plans SET allowed_models_json = ? WHERE plan_code = 'FREE'",
            (json.dumps(["gnnm-bumblecore-300m", "gnnm-bumblecore-12m"]),),
        )
        conn.execute(
            "UPDATE developer_pricing_plans SET allowed_models_json = ? WHERE plan_code = 'PRO'",
            (json.dumps(["gnnm-bumblecore-300m", "custom-model"]),),
        )
    svc.storage.seed_defaults()
    with svc.storage.read_conn() as conn:
        free_allowed = json.loads(
            conn.execute("SELECT allowed_models_json FROM developer_pricing_plans WHERE plan_code = 'FREE'").fetchone()[0]
        )
        pro_allowed = json.loads(
            conn.execute("SELECT allowed_models_json FROM developer_pricing_plans WHERE plan_code = 'PRO'").fetchone()[0]
        )
    assert "gnnm-bumblecore-20m" in free_allowed
    assert pro_allowed == ["gnnm-bumblecore-300m", "custom-model"]


def test_20m_never_borrows_300m_or_12m_env_or_runtime(tmp_path, monkeypatch):
    monkeypatch.delenv("GAJAHMADA_INFERENCE_URL_20M", raising=False)
    monkeypatch.delenv("GAJAHMADA_BUMBLECORE_20M_AUTOLOAD", raising=False)
    monkeypatch.setenv("GAJAHMADA_INFERENCE_URL_300M", "https://bc300m.example.test")
    monkeypatch.setenv("GAJAHMADA_INFERENCE_URL", "https://bc12m.example.test")
    monkeypatch.setenv("GAJAHMADA_INFERENCE_KEY", "secret-key")

    c, svc, hdr = _setup_client(tmp_path, monkeypatch)

    # Without GAJAHMADA_INFERENCE_URL_20M, 20M remote URL stays unconfigured
    assert svc.bumblecore_adapter_20m._remote_url == ""

    threehundred = _StubModelAdapter("300m", "gnnm-bumblecore-300m", "GNNM-BumbleCore-300M", ready=True, max_seq=2048)
    twelve = _StubModelAdapter("12m", "gnnm-bumblecore-12m", "GNNM-01-12M", ready=True, max_seq=512)
    twenty_off = _StubModelAdapter("20m", "gnnm-bumblecore-20m", "GNNM-Tiny-01-GK-v1.0-20M", ready=False, max_seq=256)

    svc.bumblecore_adapter = threehundred
    svc.bumblecore_adapter_12m = twelve
    svc.bumblecore_adapter_20m = twenty_off
    svc.gateway.bumblecore_adapter = threehundred
    svc.gateway.bumblecore_adapter_12m = twelve
    svc.gateway.bumblecore_adapter_20m = twenty_off
    svc.catalog._bumblecore_adapter = threehundred
    svc.catalog._bumblecore_adapter_12m = twelve
    svc.catalog._bumblecore_adapter_20m = twenty_off

    # /api/v2/developer/models honestly shows 300m AVAILABLE while 20m is RUNTIME_OFFLINE
    list_res = c.get("/api/v2/developer/models").json()
    by_id = {m["model_id"]: m for m in list_res["models"]}
    assert by_id["gnnm-bumblecore-300m"]["api_available"] is True
    assert by_id["gnnm-bumblecore-20m"]["api_available"] is False
    assert by_id["gnnm-bumblecore-20m"]["availability_status"] == "RUNTIME_OFFLINE"

    # Calling /v1/chat/completions for 20m MUST fail closed with 503, never falling back to 300m/12m
    r_off = c.post(
        "/v1/chat/completions",
        headers=hdr,
        json={"model": "gnnm-bumblecore-20m", "messages": [{"role": "user", "content": "halo"}]},
    )
    assert r_off.status_code == 503
    assert r_off.json()["detail"]["error"]["code"] == "MODEL_RUNTIME_UNAVAILABLE"

    usage = c.get("/v1/usage", headers=hdr).json()
    assert usage["succeeded_requests"] == 0
    assert usage["failed_requests"] == 1


def test_20m_routes_to_dedicated_adapter_when_ready(tmp_path, monkeypatch):
    monkeypatch.setenv("GAJAHMADA_INFERENCE_URL_20M", "https://bc20m.example.test")
    monkeypatch.setenv("GAJAHMADA_INFERENCE_KEY_20M", "key-20m")

    c, svc, hdr = _setup_client(tmp_path, monkeypatch)
    assert svc.bumblecore_adapter_20m._remote_url == "https://bc20m.example.test"
    assert svc.bumblecore_adapter_20m._remote_api_key == "key-20m"
    assert svc.gateway.bumblecore_adapter_20m is svc.bumblecore_adapter_20m

    twenty = _StubModelAdapter("20m", "gnnm-bumblecore-20m", "GNNM-Tiny-01-GK-v1.0-20M", ready=True, max_seq=256)
    threehundred = _StubModelAdapter("300m", "gnnm-bumblecore-300m", "GNNM-BumbleCore-300M", ready=True, max_seq=2048)

    svc.bumblecore_adapter = threehundred
    svc.bumblecore_adapter_20m = twenty
    svc.gateway.bumblecore_adapter = threehundred
    svc.gateway.bumblecore_adapter_20m = twenty
    svc.catalog._bumblecore_adapter = threehundred
    svc.catalog._bumblecore_adapter_20m = twenty

    by_id = {m["model_id"]: m for m in c.get("/api/v2/developer/models").json()["models"]}
    assert by_id["gnnm-bumblecore-20m"]["api_available"] is True
    assert by_id["gnnm-bumblecore-20m"]["availability_status"] == "AVAILABLE"

    # Both canonical model_id and release canonical_name route to 20M adapter
    for req_model in ("gnnm-bumblecore-20m", "GNNM-Tiny-01-GK-v1.0-20M"):
        r = c.post(
            "/v1/chat/completions",
            headers=hdr,
            json={"model": req_model, "messages": [{"role": "user", "content": "siapa kamu"}], "max_tokens": 64},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["choices"][0]["message"]["content"] == "served-by-20m"
        assert body["model"] == "gnnm-bumblecore-20m"
        assert body["usage"]["total_tokens"] == 10
