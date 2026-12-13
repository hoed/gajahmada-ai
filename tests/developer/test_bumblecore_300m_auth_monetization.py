"""
Security, Auth, Isolation, and Monetization Tests for BumbleCore 300M
(`/v1/models/gnnm-bumblecore-300m/*`, per-key model permissions,
direct inference server auth, and PAYG/subscription billing).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.developer import DeveloperPlatformService
from gajahmada_ai.developer import metering as metering_module
from gajahmada_ai.developer.bumblecore_adapter import (
    BumbleCoreGenerationResponse,
    BumbleCoreInferenceAdapter,
)
from gajahmada_ai.inference_server.app import InferenceServiceConfig, create_inference_app


class _Stub300MAdapter(BumbleCoreInferenceAdapter):
    def __init__(self, label: str = "300m", model_id: str = "gnnm-bumblecore-300m"):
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
            text=f"response-from-{self.label}",
            model_id=self._model_id,
            prompt_tokens=1000,
            completion_tokens=1000,
            total_tokens=2000,
            metering_mode="actual",
            tokenizer_source="GNNMBPETokenizer",
            latency_ms=12.5,
            first_token_latency_ms=4.2,
            tokens_per_second=160.0,
            runtime_mode="remote_inference_node",
        )


def _setup_app(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DATABASE_URL", raising=False)
    server.ensure_initialized()
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DATABASE_URL", raising=False)

    svc = DeveloperPlatformService(db_path=str(tmp_path / "bc300m_auth.db"), require_durable=False)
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
    a300 = _Stub300MAdapter("300m", "gnnm-bumblecore-300m")
    a12 = _Stub300MAdapter("12m", "gnnm-bumblecore-12m")
    svc.bumblecore_adapter = a300
    svc.bumblecore_adapter_12m = a12
    svc.gateway.bumblecore_adapter = a300
    svc.gateway.bumblecore_adapter_12m = a12
    svc.catalog._bumblecore_adapter = a300
    svc.catalog._bumblecore_adapter_12m = a12
    monkeypatch.setattr(server, "developer_service", svc)

    c = TestClient(server.app)
    reg = c.post(
        "/api/v2/developer/auth/register",
        json={"email": "dev300@gajahmada.id", "password": "StrongPassword123!", "display_name": "Dev 300M"},
    ).json()
    sess_hdr = {"X-Developer-Session": reg["session_token"]}
    return c, svc, reg["account"]["user_id"], sess_hdr


def test_300m_endpoint_auth_lifecycle_per_key_models_and_quota(tmp_path, monkeypatch):
    c, svc, user_id, sess_hdr = _setup_app(tmp_path, monkeypatch)

    # 1. Create a 300M-only API key with tight request cap (1 request)
    k_300_only = c.post(
        "/api/v2/developer/keys",
        headers=sess_hdr,
        json={
            "name": "300M Only Key",
            "environment": "live",
            "allowed_models": ["gnnm-bumblecore-300m"],
            "monthly_request_limit": 2,
        },
    ).json()
    raw_300 = k_300_only["api_key"]
    kid_300 = k_300_only["key"]["key_id"]
    assert k_300_only["key"]["allowed_models"] == ["gnnm-bumblecore-300m"]

    # Invalid / missing key rejected with 401
    assert c.post("/v1/models/gnnm-bumblecore-300m/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 401
    assert c.post("/v1/models/gnnm-bumblecore-300m/chat/completions", headers={"Authorization": "Bearer gm_live_invalid"}, json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 401

    # Valid key can read 300M metadata & call 300M dedicated endpoint
    r_meta = c.get("/v1/models/gnnm-bumblecore-300m", headers={"Authorization": f"Bearer {raw_300}"})
    assert r_meta.status_code == 200
    assert r_meta.json()["model_id"] == "gnnm-bumblecore-300m"

    # Mismatched model field in body rejected with 400
    r_mis = c.post(
        "/v1/models/gnnm-bumblecore-300m/chat/completions",
        headers={"Authorization": f"Bearer {raw_300}"},
        json={"model": "gnnm-bumblecore-12m", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_mis.status_code == 400

    # Per-key model restriction blocks 12M even via generic /v1/chat/completions
    r_block_12 = c.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_300}"},
        json={"model": "gnnm-bumblecore-12m", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_block_12.status_code == 403
    assert r_block_12.json()["detail"]["error"]["code"] == "MODEL_NOT_ALLOWED_FOR_KEY"

    # Valid 300M call succeeds & meters tokens
    r_ok = c.post(
        "/v1/models/gnnm-bumblecore-300m/chat/completions",
        headers={"Authorization": f"Bearer {raw_300}"},
        json={"messages": [{"role": "user", "content": "Halo 300M"}]},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["choices"][0]["message"]["content"] == "response-from-300m"
    assert r_ok.json()["usage"]["total_tokens"] == 2000

    # Rotate key preserves allowed_models=['gnnm-bumblecore-300m'] and invalidates old secret
    rot = c.post(f"/api/v2/developer/keys/{kid_300}/rotate", headers=sess_hdr).json()
    new_300 = rot["api_key"]
    assert rot["key"]["allowed_models"] == ["gnnm-bumblecore-300m"]
    assert c.post("/v1/models/gnnm-bumblecore-300m/chat/completions", headers={"Authorization": f"Bearer {raw_300}"}, json={"messages": [{"role": "user", "content": "old"}]}).status_code == 401

    # New rotated key has fresh usage_count=0 with monthly_request_limit=2: 2 succeed, 3rd hits 429
    assert c.post("/v1/models/gnnm-bumblecore-300m/chat/completions", headers={"Authorization": f"Bearer {new_300}"}, json={"messages": [{"role": "user", "content": "2a"}]}).status_code == 200
    assert c.post("/v1/models/gnnm-bumblecore-300m/chat/completions", headers={"Authorization": f"Bearer {new_300}"}, json={"messages": [{"role": "user", "content": "2b"}]}).status_code == 200
    r_quota = c.post("/v1/models/gnnm-bumblecore-300m/chat/completions", headers={"Authorization": f"Bearer {new_300}"}, json={"messages": [{"role": "user", "content": "3"}]})
    assert r_quota.status_code == 429

    # Revoke key -> 401
    new_kid = rot["key"]["key_id"]
    assert c.post(f"/api/v2/developer/keys/{new_kid}/revoke", headers=sess_hdr, json={"reason": "done"}).status_code == 200
    assert c.post("/v1/models/gnnm-bumblecore-300m/chat/completions", headers={"Authorization": f"Bearer {new_300}"}, json={"messages": [{"role": "user", "content": "rev"}]}).status_code == 401

    # Expired key -> 401 API_KEY_EXPIRED
    past_iso = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    exp_k = c.post(
        "/api/v2/developer/keys",
        headers=sess_hdr,
        json={"name": "Expired Key", "environment": "test", "expires_at": past_iso},
    ).json()["api_key"]
    r_exp = c.post("/v1/models/gnnm-bumblecore-300m/chat/completions", headers={"Authorization": f"Bearer {exp_k}"}, json={"messages": [{"role": "user", "content": "exp"}]})
    assert r_exp.status_code == 401
    assert r_exp.json()["detail"]["error"]["code"] == "API_KEY_EXPIRED"


def test_300m_secret_isolation_and_direct_inference_server_auth(tmp_path, monkeypatch):
    # Setting 12M/generic env vars MUST NOT bleed into 300M adapter
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_INFERENCE_URL_300M", raising=False)
    monkeypatch.delenv("GAJAHMADA_INFERENCE_KEY_300M", raising=False)
    monkeypatch.setenv("GAJAHMADA_INFERENCE_URL", "https://node-12m-only.example.test")
    monkeypatch.setenv("GAJAHMADA_INFERENCE_KEY", "secret-12m-must-not-bleed")

    svc = DeveloperPlatformService(db_path=str(tmp_path / "iso.db"), require_durable=False)
    assert svc.bumblecore_adapter._remote_url == ""
    assert svc.bumblecore_adapter._remote_api_key == ""

    # Now set dedicated 300M server-to-server secret and verify direct inference app rejects unauthorized callers
    monkeypatch.setenv("GAJAHMADA_INFERENCE_KEY_300M", "srv300m-secret-abcdef123456")
    cfg = InferenceServiceConfig.from_env()
    cfg.auto_load_on_startup = False
    assert cfg.api_key == "srv300m-secret-abcdef123456"

    inf_app = create_inference_app(config=cfg)
    ic = TestClient(inf_app)
    assert ic.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 401
    assert ic.post("/v1/chat/completions", headers={"Authorization": "Bearer wrong-secret"}, json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 403
    # Valid server-to-server key passes auth (reaches model-loaded check -> 503 since weights aren't loaded)
    r_auth_ok = ic.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer srv300m-secret-abcdef123456"},
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_auth_ok.status_code != 401 and r_auth_ok.status_code != 403


def test_300m_payg_billing_accuracy_and_per_model_revenue(tmp_path, monkeypatch):
    c, svc, user_id, sess_hdr = _setup_app(tmp_path, monkeypatch)
    monkeypatch.setattr(metering_module, "_is_promo_free_active", lambda now=None: False)

    # Top up balance & activate DEVELOPER plan (payg_enabled=True) with 0 monthly token quota to trigger PAYG billing
    svc.billing.record_balance_transaction(
        user_id=user_id,
        tx_type="TOPUP",
        amount_minor=1000,
        idempotency_key="topup_300m_test",
        reference="ref_topup",
        description="Test PAYG topup",
        actor_id="admin_test",
        actor_role="admin",
    )
    svc.billing.activate_subscription(
        user_id=user_id,
        plan_code="DEVELOPER",
        actor_id="admin_test",
        actor_role="admin",
        custom_token_quota=1,
        charge_balance=False,
    )
    key = c.post("/api/v2/developer/keys", headers=sess_hdr, json={"name": "PAYG 300M"}).json()["api_key"]
    r = c.post(
        "/v1/models/gnnm-bumblecore-300m/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"messages": [{"role": "user", "content": "hitung payg"}]},
    )
    assert r.status_code == 200
    body = r.json()
    # 1000 input * 15/1K + 1000 output * 30/1K = 45 IDR (from developer_catalog_models rates)
    assert body["gajahmada"]["billing_status"] == "BILLED_PAYG"
    assert body["gajahmada"]["cost_minor"] == 45

    ana = svc.metering.get_admin_analytics()
    by_m = {m["model_id"]: m for m in ana["by_model"]}
    assert by_m["gnnm-bumblecore-300m"]["revenue_minor"] == 45


def test_promo_free_payg_usage_needs_no_balance(tmp_path, monkeypatch):
    monkeypatch.setattr(metering_module, "_is_promo_free_active", lambda now=None: True)
    c, svc, user_id, sess_hdr = _setup_app(tmp_path, monkeypatch)
    svc.billing.activate_subscription(
        user_id=user_id,
        plan_code="DEVELOPER",
        actor_id="admin_test",
        actor_role="admin",
        custom_token_quota=1,
        charge_balance=False,
    )
    key = c.post("/api/v2/developer/keys", headers=sess_hdr, json={"name": "Promo 300M"}).json()["api_key"]

    response = c.post(
        "/v1/models/gnnm-bumblecore-300m/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"messages": [{"role": "user", "content": "promo test"}]},
    )

    assert response.status_code == 200
    assert response.json()["gajahmada"]["billing_status"] == "PROMO_FREE"
    assert response.json()["gajahmada"]["cost_minor"] == 0
    assert svc.billing.get_billing_summary(user_id)["balance_minor"] == 0


def test_promo_free_period_includes_january_11_utc():
    assert metering_module._is_promo_free_active(datetime(2027, 1, 11, 23, 59, tzinfo=timezone.utc))
    assert not metering_module._is_promo_free_active(datetime(2027, 1, 12, 0, 0, tzinfo=timezone.utc))
