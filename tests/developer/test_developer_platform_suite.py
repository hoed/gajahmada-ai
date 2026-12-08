"""
Comprehensive Automated Functional & Security Tests for GajahMada AI Developer Portal,
Hosted /v1 API Gateway, Usage Metering, Monetization, Payment Webhooks & Admin RBAC.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.developer import DeveloperPlatformService


class _FakeBumbleCoreBackend:
    """Test double simulating a healthy authorized BumbleCore 300M inference runtime."""

    def __init__(self, *, text: str = "Kecerdasan buatan adalah bidang ilmu komputer.", available: bool = True, fail: bool = False, with_usage: bool = True):
        self._text = text
        self._available = available
        self._fail = fail
        self._with_usage = with_usage
        self.runtime = None

    def is_available(self) -> bool:
        return self._available

    def generate(self, *, prompt: str, context: str = "", max_tokens: int = 256, temperature: float = 0.7, top_p: float = 0.9):
        if self._fail:
            raise RuntimeError("simulated upstream GPU timeout")
        meta = {"usage": {"prompt_tokens": 12, "completion_tokens": 9, "tokenizer_source": "GNNMBPETokenizer"}} if self._with_usage else {}
        return SimpleNamespace(neural_used=True, text=self._text, metadata=meta)


@pytest.fixture()
def dev_env(tmp_path, monkeypatch):
    """Isolated DeveloperPlatformService + TestClient wired to temporary SQLite WAL DB."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DB_PATH", raising=False)
    server.ensure_initialized()
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DB_PATH", raising=False)
    db_file = tmp_path / "dev_monetization_test.db"

    fake_backend = _FakeBumbleCoreBackend()
    fake_router = SimpleNamespace(backends={"bumblecore-300m-gateway": fake_backend})
    fake_engine = SimpleNamespace(router=fake_router)

    def _ctx():
        ctx = server.get_runtime_context()
        ctx["engine"] = fake_engine
        return ctx

    svc = DeveloperPlatformService(db_path=str(db_file), require_durable=False, runtime_ctx_getter=_ctx)
    monkeypatch.setattr(server, "developer_service", svc)
    client = TestClient(server.app)
    return {
        "client": client,
        "svc": svc,
        "backend": fake_backend,
        "admin_key": server.auth_manager.admin_api_key,
        "db_file": db_file,
    }


def _register(client: TestClient, email: str, password: str = "StrongPass123!", name: str = "Dev One"):
    r = client.post("/api/v2/developer/auth/register", json={"email": email, "password": password, "display_name": name})
    assert r.status_code == 200, r.text
    return r.json()


def test_1_registration_login_brute_force_and_session_isolation(dev_env):
    c = dev_env["client"]
    reg = _register(c, "alice@gajahmada.id", "AlicePass123!", "Alice Dev")
    assert reg["account"]["role"] == "developer"  # cannot self-register as admin
    assert reg["plan_code"] == "FREE"
    sess = reg["session_token"]
    assert sess.startswith("gm_sess_")

    # Login succeeds
    lg = c.post("/api/v2/developer/auth/login", json={"email": "alice@gajahmada.id", "password": "AlicePass123!"})
    assert lg.status_code == 200

    # Brute-force lockout after 5 wrong passwords
    for _ in range(5):
        bad = c.post("/api/v2/developer/auth/login", json={"email": "alice@gajahmada.id", "password": "WrongPassword!"})
        assert bad.status_code == 401
    locked = c.post("/api/v2/developer/auth/login", json={"email": "alice@gajahmada.id", "password": "AlicePass123!"})
    assert locked.status_code == 429

    # Logout revokes session
    out = c.post("/api/v2/developer/auth/logout", headers={"X-Developer-Session": sess})
    assert out.status_code == 200
    me_after = c.get("/api/v2/developer/auth/me", headers={"X-Developer-Session": sess})
    assert me_after.status_code == 401


def test_2_api_key_lifecycle_no_plaintext_storage_and_cross_user_isolation(dev_env):
    c = dev_env["client"]
    svc = dev_env["svc"]
    alice = _register(c, "alice2@gajahmada.id")
    bob = _register(c, "bob2@gajahmada.id")
    a_hdr = {"X-Developer-Session": alice["session_token"]}
    b_hdr = {"X-Developer-Session": bob["session_token"]}

    # Create live & test keys
    k_live = c.post("/api/v2/developer/keys", headers=a_hdr, json={"name": "Prod Key", "environment": "live"}).json()
    raw_secret = k_live["api_key"]
    key_id = k_live["key"]["key_id"]
    assert raw_secret.startswith("gm_live_")

    # Verify DB NEVER contains plaintext API key
    with svc.storage.read_conn() as conn:
        row = dict(conn.execute("SELECT * FROM developer_api_keys WHERE key_id = ?", (key_id,)).fetchone())
        assert raw_secret not in json.dumps(row)
        assert row["token_hash"] != raw_secret

    # API key CANNOT be used as dashboard login session
    bad_dash = c.get("/api/v2/developer/overview", headers={"Authorization": f"Bearer {raw_secret}"})
    assert bad_dash.status_code == 403

    # Query-param API key MUST be rejected with 400
    qp_res = c.get(f"/v1/models?api_key={raw_secret}")
    assert qp_res.status_code == 400

    # Cross-user key revocation MUST be blocked (403)
    cross_rev = c.post(f"/api/v2/developer/keys/{key_id}/revoke", headers=b_hdr, json={"reason": "hijack"})
    assert cross_rev.status_code == 403

    # Rotate key -> old key becomes ROTATED and invalid, new key works
    rot = c.post(f"/api/v2/developer/keys/{key_id}/rotate", headers=a_hdr, json={}).json()
    new_secret = rot["api_key"]
    assert new_secret.startswith("gm_live_") and new_secret != raw_secret
    assert c.get("/v1/models", headers={"Authorization": f"Bearer {raw_secret}"}).status_code == 401
    assert c.get("/v1/models", headers={"Authorization": f"Bearer {new_secret}"}).status_code == 200

    # Revoke new key -> rejected
    new_kid = rot["key"]["key_id"]
    assert c.post(f"/api/v2/developer/keys/{new_kid}/revoke", headers=a_hdr, json={"reason": "done"}).status_code == 200
    assert c.get("/v1/models", headers={"Authorization": f"Bearer {new_secret}"}).status_code == 401


def test_3_scope_enforcement_and_node_credential_boundary(dev_env):
    c = dev_env["client"]
    alice = _register(c, "scope@gajahmada.id")
    a_hdr = {"X-Developer-Session": alice["session_token"]}

    # Key with ONLY model:read cannot call /v1/chat/completions or /v1/usage
    ro_key = c.post(
        "/api/v2/developer/keys",
        headers=a_hdr,
        json={"name": "ReadOnly", "environment": "test", "scopes": ["model:read"]},
    ).json()["api_key"]
    assert ro_key.startswith("gm_test_")
    assert c.get("/v1/models", headers={"Authorization": f"Bearer {ro_key}"}).status_code == 200
    assert c.get("/v1/usage", headers={"Authorization": f"Bearer {ro_key}"}).status_code == 403
    assert c.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {ro_key}"},
        json={"model": "gnnm-bumblecore-300m", "messages": [{"role": "user", "content": "halo"}]},
    ).status_code == 403

    # GDPACS node/model credentials MUST be rejected on /v1/* Developer API Gateway
    for internal_prefix in ("gm_node_fake123", "gm_model_fake123", "gm_service_fake123", "gm_admin_fake123"):
        r = c.get("/v1/models", headers={"Authorization": f"Bearer {internal_prefix}"})
        assert r.status_code == 403


def test_4_successful_inference_actual_vs_estimated_metering_and_idempotency(dev_env):
    c = dev_env["client"]
    backend = dev_env["backend"]
    alice = _register(c, "meter@gajahmada.id")
    a_hdr = {"X-Developer-Session": alice["session_token"]}
    api_key = c.post(
        "/api/v2/developer/keys",
        headers=a_hdr,
        json={"name": "Inference Key", "environment": "live", "scopes": ["model:inference", "model:read", "usage:read", "billing:read"]},
    ).json()["api_key"]
    k_hdr = {"Authorization": f"Bearer {api_key}"}

    # 1. Successful inference with actual tokenizer usage
    r1 = c.post(
        "/v1/chat/completions",
        headers={**k_hdr, "Idempotency-Key": "req-idem-001"},
        json={"model": "gnnm-bumblecore-300m", "messages": [{"role": "user", "content": "Jelaskan AI."}]},
    )
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    assert d1["model"] == "gnnm-bumblecore-300m"
    assert d1["usage"]["metering_mode"] == "actual"
    assert d1["usage"]["total_tokens"] == 21
    assert d1["gajahmada"]["request_id"] == "req-idem-001"

    # 2. Duplicate Idempotency-Key MUST NOT double-count quota
    r1_dup = c.post(
        "/v1/chat/completions",
        headers={**k_hdr, "Idempotency-Key": "req-idem-001"},
        json={"model": "gnnm-bumblecore-300m", "messages": [{"role": "user", "content": "Jelaskan AI."}]},
    )
    assert r1_dup.status_code == 200
    assert r1_dup.json()["gajahmada"]["idempotent_replay"] is True
    usage_after_dup = c.get("/v1/usage", headers=k_hdr).json()
    assert usage_after_dup["succeeded_requests"] == 1
    assert usage_after_dup["total_tokens"] == 21

    # 3. Fallback when upstream doesn't return token counts -> explicitly labeled `estimated`
    backend._with_usage = False
    r2 = c.post(
        "/v1/chat/completions",
        headers=k_hdr,
        json={"model": "gnnm-bumblecore-300m", "messages": [{"role": "user", "content": "Halo dunia"}]},
    )
    assert r2.status_code == 200
    assert r2.json()["usage"]["metering_mode"] == "estimated"

    # 4. /v1/account reflects actual subscription & key metadata
    acc = c.get("/v1/account", headers=k_hdr)
    assert acc.status_code == 200
    assert acc.json()["subscription"]["plan_code"] == "FREE"


def test_5_offline_and_failed_inference_never_deduct_quota_and_rate_limit_works(dev_env):
    c = dev_env["client"]
    backend = dev_env["backend"]
    alice = _register(c, "fail@gajahmada.id")
    a_hdr = {"X-Developer-Session": alice["session_token"]}
    api_key = c.post(
        "/api/v2/developer/keys",
        headers=a_hdr,
        json={"name": "RL Key", "environment": "live", "rpm_limit": 3},
    ).json()["api_key"]
    k_hdr = {"Authorization": f"Bearer {api_key}"}

    # Offline runtime -> honest 503, zero quota deducted
    backend._available = False
    r_off = c.post(
        "/v1/chat/completions",
        headers=k_hdr,
        json={"model": "gnnm-bumblecore-300m", "messages": [{"role": "user", "content": "tes"}]},
    )
    assert r_off.status_code == 503
    assert r_off.json()["detail"]["error"]["code"] == "MODEL_RUNTIME_UNAVAILABLE"
    u = c.get("/v1/usage", headers=k_hdr).json()
    assert u["succeeded_requests"] == 0
    assert u["failed_requests"] == 1
    assert u["monthly_quota"]["requests_used"] == 0

    # Re-enable and verify RPM=2 rate limit blocks 3rd call (no bypass)
    backend._available = True
    assert c.post("/v1/chat/completions", headers=k_hdr, json={"model": "gnnm-bumblecore-300m", "messages": [{"role": "user", "content": "1"}]}).status_code == 200
    assert c.post("/v1/chat/completions", headers=k_hdr, json={"model": "gnnm-bumblecore-300m", "messages": [{"role": "user", "content": "2"}]}).status_code == 200
    r_rl = c.post("/v1/chat/completions", headers=k_hdr, json={"model": "gnnm-bumblecore-300m", "messages": [{"role": "user", "content": "3"}]})
    assert r_rl.status_code == 429


def test_6_quota_payg_webhook_verification_and_admin_rbac(dev_env, monkeypatch):
    c = dev_env["client"]
    adm_hdr = {"X-API-Key": dev_env["admin_key"]}
    alice = _register(c, "biz@gajahmada.id")
    uid = alice["account"]["user_id"]
    a_hdr = {"X-Developer-Session": alice["session_token"]}

    # Regular developer CANNOT access admin endpoints (privilege escalation blocked -> 403)
    assert c.get("/api/v2/admin/developer/overview", headers=a_hdr).status_code == 403

    # Admin activates DEVELOPER plan with tiny custom quota=1 request so 2nd request triggers PAYG
    act = c.post(
        "/api/v2/admin/developer/subscriptions/activate",
        headers=adm_hdr,
        json={"user_id": uid, "plan_code": "DEVELOPER", "custom_request_quota": 1, "custom_token_quota": 1000},
    )
    assert act.status_code == 200

    # Payment webhook forgery MUST be rejected (401)
    monkeypatch.setenv("GAJAHMADA_PAYMENT_WEBHOOK_SECRET", "super-secret-webhook-key")
    payload_bytes = json.dumps({
        "event_id": "evt_topup_001",
        "event_type": "payment.topup.succeeded",
        "user_id": uid,
        "amount_minor": 50000,
        "currency": "IDR",
    }).encode("utf-8")
    forged = c.post(
        "/api/v2/developer/payments/webhook/indonesia_gateway",
        content=payload_bytes,
        headers={"Content-Type": "application/json", "X-GajahMada-Signature": "sha256=deadbeef"},
    )
    assert forged.status_code == 401

    # Valid HMAC-SHA256 webhook credits balance ONCE (replay-safe)
    good_sig = hmac.new(b"super-secret-webhook-key", payload_bytes, hashlib.sha256).hexdigest()
    ok_wh = c.post(
        "/api/v2/developer/payments/webhook/indonesia_gateway",
        content=payload_bytes,
        headers={"Content-Type": "application/json", "X-GajahMada-Signature": f"sha256={good_sig}"},
    )
    assert ok_wh.status_code == 200
    assert ok_wh.json()["status"] == "APPLIED"
    # Replay same webhook -> ALREADY_PROCESSED, balance NOT doubled
    replay_wh = c.post(
        "/api/v2/developer/payments/webhook/indonesia_gateway",
        content=payload_bytes,
        headers={"Content-Type": "application/json", "X-GajahMada-Signature": f"sha256={good_sig}"},
    )
    assert replay_wh.status_code == 200
    assert replay_wh.json()["status"] == "ALREADY_PROCESSED"
    bill = c.get("/api/v2/developer/billing", headers=a_hdr).json()
    assert bill["balance_minor"] == 50000

    # Run 2 completions: 1st included in quota, 2nd billed via PAYG
    api_key = c.post("/api/v2/developer/keys", headers=a_hdr, json={"name": "PAYG Key"}).json()["api_key"]
    k_hdr = {"Authorization": f"Bearer {api_key}"}
    r1 = c.post("/v1/chat/completions", headers=k_hdr, json={"model": "gnnm-bumblecore-300m", "messages": [{"role": "user", "content": "q1"}]})
    assert r1.status_code == 200 and r1.json()["gajahmada"]["billing_status"] == "INCLUDED_IN_QUOTA"
    r2 = c.post("/v1/chat/completions", headers=k_hdr, json={"model": "gnnm-bumblecore-300m", "messages": [{"role": "user", "content": "q2"}]})
    assert r2.status_code == 200 and r2.json()["gajahmada"]["billing_status"] == "BILLED_PAYG"
    assert r2.json()["gajahmada"]["cost_minor"] > 0

    # Admin overview & audit logs & zero secret leakage in admin keys list
    adm_keys = c.get("/api/v2/admin/developer/keys", headers=adm_hdr).json()["keys"]
    assert all(api_key not in json.dumps(k) for k in adm_keys)
    adm_aud = c.get("/api/v2/admin/developer/audit-logs", headers=adm_hdr).json()["audit_logs"]
    assert len(adm_aud) >= 1


def test_7_migration_rollback_and_backward_compatibility(dev_env):
    c = dev_env["client"]
    svc = dev_env["svc"]

    # Unified UI routes & legacy routes remain healthy
    assert c.get("/health").status_code == 200
    assert c.get("/developer").status_code == 200
    assert c.get("/admin").status_code == 200
    assert c.get("/dashboard").status_code == 200

    # Safe rollback & re-apply of Migration 006
    svc.storage.rollback_migration_006()
    svc.storage.apply_migrations()
    svc.storage.seed_defaults()
    assert len(svc.billing.list_plans()) >= 5


def test_8_recaptcha_config_enforcement_google_button_and_supabase_sync(dev_env, monkeypatch):
    from pathlib import Path
    c = dev_env["client"]

    # 1. Public auth config exposes ONLY site key, NEVER secret key
    monkeypatch.setenv("RECAPTCHA_SITE_KEY", "6LfTestSiteKey")
    monkeypatch.setenv("RECAPTCHA_SECRET_KEY", "6LfSuperSecretKeyNeverExpose")
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    cfg = c.get("/api/v2/developer/auth/config")
    assert cfg.status_code == 200
    cfg_json = cfg.json()
    assert cfg_json["recaptcha_enabled"] is True
    assert cfg_json["recaptcha_site_key"] == "6LfTestSiteKey"
    assert cfg_json["google_oauth_enabled"] is True
    assert "6LfSuperSecretKeyNeverExpose" not in json.dumps(cfg_json)

    # 2. When reCAPTCHA enforcement is active, missing token is rejected with 400 RECAPTCHA_REQUIRED
    monkeypatch.setenv("GAJAHMADA_ENFORCE_RECAPTCHA_IN_TEST", "1")
    r_missing = c.post(
        "/api/v2/developer/auth/login",
        json={"email": "hoedhud@gmail.com", "password": "SomePassword123!"},
    )
    assert r_missing.status_code == 400
    assert r_missing.json()["detail"]["error"]["code"] == "RECAPTCHA_REQUIRED"
    monkeypatch.delenv("GAJAHMADA_ENFORCE_RECAPTCHA_IN_TEST", raising=False)

    # 3. Supabase Auth user sync assigns admin role to configured admin email
    synced = dev_env["svc"].auth.sync_supabase_user(
        email="hoedhud@gmail.com",
        display_name="Hoed Admin",
        supabase_user_id="supa-uid-001",
    )
    assert synced["account"]["role"] == "admin"
    assert synced["session_token"].startswith("gm_sess_")

    # 4. UI contains reCAPTCHA widget & Google Login button
    repo_root = Path(__file__).resolve().parents[2]
    dev_html = (repo_root / "interface" / "html" / "developer.html").read_text(encoding="utf-8")
    dev_js = (repo_root / "interface" / "html" / "developer.js").read_text(encoding="utf-8")
    assert "dev-recaptcha-widget" in dev_html
    assert "btn-google-login" in dev_html
    assert "Masuk dengan Google" in dev_html
    assert "/api/v2/developer/auth/supabase-exchange" in dev_js

