"""
Tests for Unified Hosted API Developer & Admin Global Model Intelligence
and Independent Model Execution (12M, 20M, 300M, and dynamic HF models).
"""
from __future__ import annotations

import os
from pathlib import Path
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.developer import DeveloperPlatformService
from gajahmada_ai.developer.bumblecore_adapter import (
    BumbleCoreGenerationResponse,
    BumbleCoreInferenceAdapter,
)


class _FakeHFResponse:
    def __init__(self, status_code: int, payload, headers=None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        return self._payload


class _StubIsolatedAdapter(BumbleCoreInferenceAdapter):
    def __init__(self, label: str, model_id: str):
        super().__init__(
            model_id=model_id,
            canonical_name=model_id,
            auto_load_local=False,
            allow_default_env_remote=False,
            allow_shared_native_runtime=False,
        )
        self.label = label

    def is_ready(self) -> bool:
        return not self._shutting_down

    def generate_chat(self, *, messages, max_tokens=256, temperature=0.7, top_p=0.9, **kwargs):
        return BumbleCoreGenerationResponse(
            text=f"isolated-{self.label}",
            model_id=self._model_id,
            prompt_tokens=7,
            completion_tokens=5,
            total_tokens=12,
            metering_mode="actual",
            tokenizer_source="GNNMBPETokenizer",
            latency_ms=4.0,
            first_token_latency_ms=1.5,
            tokens_per_second=120.0,
            runtime_mode="remote_inference_node",
        )


def _setup(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DATABASE_URL", raising=False)
    server.ensure_initialized()
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DATABASE_URL", raising=False)

    svc = DeveloperPlatformService(db_path=str(tmp_path / "hf_intel.db"), require_durable=False)
    monkeypatch.setattr(server, "developer_service", svc)
    c = TestClient(server.app)

    dev_reg = c.post(
        "/api/v2/developer/auth/register",
        json={"email": "dev@gajahmada.id", "password": "StrongPassword123!", "display_name": "Dev"},
    ).json()
    assert dev_reg["account"]["role"] == "developer"

    adm_reg = c.post(
        "/api/v2/developer/auth/register",
        json={"email": "admin_hf@gajahmada.id", "password": "StrongPassword123!", "display_name": "Admin"},
    ).json()
    with svc.storage.transaction() as conn:
        conn.execute(
            "UPDATE developer_accounts SET role = 'admin' WHERE user_id = ?",
            (adm_reg["account"]["user_id"],),
        )
    adm_login = c.post(
        "/api/v2/developer/auth/login",
        json={"email": "admin_hf@gajahmada.id", "password": "StrongPassword123!"},
    ).json()

    dev_hdr = {"X-Developer-Session": dev_reg["session_token"]}
    adm_hdr = {"X-Developer-Session": adm_login["session_token"]}
    dev_key = c.post(
        "/api/v2/developer/keys",
        headers=dev_hdr,
        json={"name": "Dev Key", "environment": "live"},
    ).json()["api_key"]
    return c, svc, dev_hdr, adm_hdr, {"Authorization": f"Bearer {dev_key}"}


def test_rbac_blocks_developer_from_all_global_intelligence_endpoints(tmp_path, monkeypatch):
    c, svc, dev_hdr, adm_hdr, key_hdr = _setup(tmp_path, monkeypatch)

    admin_gets = [
        "/api/v2/admin/developer/global-overview",
        "/api/v2/admin/developer/hf/models",
        "/api/v2/admin/developer/hf/sync-logs",
        "/api/v2/admin/developer/deployments",
        "/api/v2/admin/developer/analytics/global",
    ]
    for path in admin_gets:
        assert c.get(path).status_code == 403
        assert c.get(path, headers=dev_hdr).status_code == 403
        assert c.get(path, headers=key_hdr).status_code == 403
        assert c.get(path, headers=adm_hdr).status_code == 200

    # Developer cannot sync HF, modify deployments, or escalate own role
    assert c.post("/api/v2/admin/developer/hf/sync", headers=dev_hdr).status_code == 403
    assert c.post(
        "/api/v2/admin/developer/deployments",
        headers=dev_hdr,
        json={"model_id": "gnnm-bumblecore-300m", "is_enabled": False},
    ).status_code == 403
    assert c.patch(
        "/api/v2/admin/developer/users/usr_any",
        headers=dev_hdr,
        json={"role": "admin"},
    ).status_code == 403


def test_hf_paginated_sync_adoption_and_secret_non_leakage(tmp_path, monkeypatch):
    c, svc, dev_hdr, adm_hdr, _ = _setup(tmp_path, monkeypatch)
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_token_never_leak")
    monkeypatch.setenv("GAJAHMADA_INFERENCE_KEY_20M", "secret_20m_node_key_never_leak")

    page1 = [
        {
            "id": "Hoedhud/GNNM_bumblecore_300m",
            "author": "Hoedhud",
            "downloads": 2500,
            "downloadsLastWeek": 420,
            "likes": 5,
            "pipeline_tag": "text-generation",
            "library_name": "gajahmada-gnnm",
            "tags": ["license:apache-2.0", "bumblecore"],
            "private": False,
            "lastModified": "2026-12-10T15:00:00Z",
            "siblings": [{"rfilename": "model.safetensors"}, {"rfilename": "config.json"}],
        }
    ]
    page2 = [
        {
            "id": "Hoedhud/GNNM_new_experimental_70m",
            "author": "Hoedhud",
            "downloads": 40,
            "likes": 1,
            "pipeline_tag": "text-generation",
            "library_name": "gajahmada-gnnm",
            "tags": ["license:mit"],
            "private": True,
            "lastModified": "2026-12-10T16:00:00Z",
            "siblings": [{"rfilename": "model.pt"}],
        }
    ]

    class _MockHFClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, headers=None):
            assert headers.get("Authorization") == "Bearer hf_super_secret_token_never_leak"
            if "page=2" in url:
                return _FakeHFResponse(200, page2)
            return _FakeHFResponse(
                200,
                page1,
                headers={"Link": '<https://huggingface.co/api/models?author=Hoedhud&page=2>; rel="next"'},
            )

    import gajahmada_ai.developer.hf_intelligence as hf_mod
    monkeypatch.setattr(hf_mod.httpx, "Client", _MockHFClient)

    r_sync1 = c.post("/api/v2/admin/developer/hf/sync", headers=adm_hdr)
    assert r_sync1.status_code == 200
    assert r_sync1.json()["sync"]["models_discovered"] == 2

    # Second sync with higher downloads computes growth_pct accurately
    page1[0]["downloads"] = 3000
    c.post("/api/v2/admin/developer/hf/sync", headers=adm_hdr)

    r_list = c.get("/api/v2/admin/developer/hf/models", headers=adm_hdr)
    assert r_list.status_code == 200
    body = r_list.json()
    by_repo = {m["repo_id"]: m for m in body["models"]}
    assert "Hoedhud/GNNM_new_experimental_70m" in by_repo
    assert by_repo["Hoedhud/GNNM_new_experimental_70m"]["visibility"] == "private"
    assert by_repo["Hoedhud/GNNM_bumblecore_300m"]["growth_pct"] == 20.0

    # HF downloads MUST stay separate from Hosted API usage (0 API requests so far)
    gov = c.get("/api/v2/admin/developer/global-overview", headers=adm_hdr).json()["overview"]
    assert gov["huggingface"]["total_downloads"] == 3040
    assert gov["hosted_api"]["total_requests"] == 0

    # Newly discovered HF model is NOT marked API-ready on public /models just by existing on HF
    pub_models = c.get("/api/v2/developer/models").json()["models"]
    assert all(m["hf_repo"] != "Hoedhud/GNNM_new_experimental_70m" for m in pub_models)

    # Secrets must never appear anywhere in Admin JSON responses
    dumped = str(gov) + str(body) + str(c.get("/api/v2/admin/developer/deployments", headers=adm_hdr).json())
    assert "hf_super_secret_token_never_leak" not in dumped
    assert "secret_20m_node_key_never_leak" not in dumped


def test_independent_model_execution_12m_20m_300m_isolation(tmp_path, monkeypatch):
    c, svc, dev_hdr, adm_hdr, key_hdr = _setup(tmp_path, monkeypatch)

    a300 = _StubIsolatedAdapter("300m", "gnnm-bumblecore-300m")
    a12 = _StubIsolatedAdapter("12m", "gnnm-bumblecore-12m")
    a20 = _StubIsolatedAdapter("20m", "gnnm-bumblecore-20m")
    svc.bumblecore_adapter = a300
    svc.bumblecore_adapter_12m = a12
    svc.bumblecore_adapter_20m = a20
    svc.gateway.bumblecore_adapter = a300
    svc.gateway.bumblecore_adapter_12m = a12
    svc.gateway.bumblecore_adapter_20m = a20
    svc.catalog._bumblecore_adapter = a300
    svc.catalog._bumblecore_adapter_12m = a12
    svc.catalog._bumblecore_adapter_20m = a20

    # Ensure 12M exists in catalog
    c.post(
        "/api/v2/admin/developer/models",
        headers=adm_hdr,
        json={"model_id": "gnnm-bumblecore-12m", "display_name": "GNNM BumbleCore 12M", "status": "ACTIVE"},
    )

    # Disable ONLY 12M via Independent Deployment Control -> 300M and 20M keep working!
    r_dis = c.post(
        "/api/v2/admin/developer/deployments",
        headers=adm_hdr,
        json={"model_id": "gnnm-bumblecore-12m", "provider": "gajahmada_hosted_api", "is_enabled": False},
    )
    assert r_dis.status_code == 200
    assert r_dis.json()["deployment"]["status"] == "DISABLED"

    r12 = c.post(
        "/v1/chat/completions",
        headers=key_hdr,
        json={"model": "gnnm-bumblecore-12m", "messages": [{"role": "user", "content": "halo"}]},
    )
    assert r12.status_code == 404

    r300 = c.post(
        "/v1/chat/completions",
        headers=key_hdr,
        json={"model": "gnnm-bumblecore-300m", "messages": [{"role": "user", "content": "halo"}]},
    )
    assert r300.status_code == 200
    assert r300.json()["choices"][0]["message"]["content"] == "isolated-300m"

    r20 = c.post(
        "/v1/chat/completions",
        headers=key_hdr,
        json={"model": "gnnm-bumblecore-20m", "messages": [{"role": "user", "content": "halo"}]},
    )
    assert r20.status_code == 200
    assert r20.json()["choices"][0]["message"]["content"] == "isolated-20m"

    # Per-model metrics in Global API Analytics reflect isolated counts
    ana = c.get("/api/v2/admin/developer/analytics/global", headers=adm_hdr).json()["analytics"]
    by_m = {m["model_id"]: m for m in ana["by_model"]}
    assert by_m["gnnm-bumblecore-300m"]["succeeded_requests"] == 1
    assert by_m["gnnm-bumblecore-20m"]["succeeded_requests"] == 1


def test_admin_ui_contains_all_global_intelligence_and_payment_sections():
    js_txt = Path("interface/html/developer.js").read_text(encoding="utf-8")
    html_txt = Path("interface/html/developer.html").read_text(encoding="utf-8")
    for label in (
        "ADMIN ONLY",
        "1. Overview",
        "2. Global Model Intelligence",
        "3. Hugging Face Registry",
        "4. Deployment Monitoring",
        "5. Global API Analytics",
        "6. Customer & Developer",
        "7. Revenue & Billing",
        "8. Sync & System Logs",
        "9. Pembelian Midtrans",
    ):
        assert label in js_txt
    assert 'id="tab-btn-midtrans"' in html_txt
    assert 'id="panel-midtrans"' in html_txt
    assert "async function renderMidtransSettings" in js_txt
