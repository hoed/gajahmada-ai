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

    # During the promotion, both included and over-quota token usage are free.
    api_key = c.post("/api/v2/developer/keys", headers=a_hdr, json={"name": "PAYG Key"}).json()["api_key"]
    k_hdr = {"Authorization": f"Bearer {api_key}"}
    r1 = c.post("/v1/chat/completions", headers=k_hdr, json={"model": "gnnm-bumblecore-300m", "messages": [{"role": "user", "content": "q1"}]})
    assert r1.status_code == 200 and r1.json()["gajahmada"]["billing_status"] == "PROMO_FREE"
    r2 = c.post("/v1/chat/completions", headers=k_hdr, json={"model": "gnnm-bumblecore-300m", "messages": [{"role": "user", "content": "q2"}]})
    assert r2.status_code == 200 and r2.json()["gajahmada"]["billing_status"] == "PROMO_FREE"
    assert r1.json()["gajahmada"]["cost_minor"] == r2.json()["gajahmada"]["cost_minor"] == 0
    assert c.get("/api/v2/developer/billing", headers=a_hdr).json()["balance_minor"] == 50000

    # Admin overview & audit logs & zero secret leakage in admin keys list
    adm_keys = c.get("/api/v2/admin/developer/keys", headers=adm_hdr).json()["keys"]
    assert all(api_key not in json.dumps(k) for k in adm_keys)
    adm_aud = c.get("/api/v2/admin/developer/audit-logs", headers=adm_hdr).json()["audit_logs"]
    assert len(adm_aud) >= 1


def test_midtrans_topup_checkout_and_verified_notification(dev_env, monkeypatch):
    c = dev_env["client"]
    svc = dev_env["svc"]
    with svc.storage.transaction() as conn:
        conn.execute(
            """
            UPDATE developer_pricing_plans
            SET payg_enabled = 0, payg_input_per_1k_minor = 0, payg_output_per_1k_minor = 0
            WHERE plan_code = 'FREE'
            """
        )
        conn.execute("DELETE FROM developer_schema_migrations WHERE version = '012'")
    svc.storage.apply_migrations()
    with svc.storage.read_conn() as conn:
        free_plan = dict(conn.execute(
            "SELECT payg_enabled, payg_input_per_1k_minor, payg_output_per_1k_minor FROM developer_pricing_plans WHERE plan_code = 'FREE'"
        ).fetchone())
        developer_plan = dict(conn.execute(
            "SELECT payg_input_per_1k_minor, payg_output_per_1k_minor FROM developer_pricing_plans WHERE plan_code = 'DEVELOPER'"
        ).fetchone())
    assert free_plan["payg_enabled"] == 1
    assert free_plan["payg_input_per_1k_minor"] == developer_plan["payg_input_per_1k_minor"]
    assert free_plan["payg_output_per_1k_minor"] == developer_plan["payg_output_per_1k_minor"]

    alice = _register(c, "midtrans@gajahmada.id")
    alice_headers = {"X-Developer-Session": alice["session_token"]}
    monkeypatch.setenv("GAJAHMADA_MIDTRANS_SERVER_KEY", "SB-test-server-key")
    monkeypatch.setenv("GAJAHMADA_MIDTRANS_CLIENT_KEY", "SB-test-client-key")
    monkeypatch.setenv("GAJAHMADA_MIDTRANS_TOPUP_MIN_IDR", "10000")
    monkeypatch.setenv("GAJAHMADA_MIDTRANS_TOPUP_MAX_IDR", "1000000")
    monkeypatch.delenv("GAJAHMADA_MIDTRANS_IS_PRODUCTION", raising=False)
    authoritative_status = {"value": "pending"}

    class _SnapResponse:
        def raise_for_status(self):
            return None

        @staticmethod
        def json():
            return {"token": "snap-test-token", "redirect_url": "https://app.sandbox.midtrans.com/snap/v2/vtweb/test"}

    class _StatusResponse:
        def __init__(self, url):
            self.url = url

        def raise_for_status(self):
            return None

        def json(self):
            order_id = self.url.split("/v2/", 1)[1].removesuffix("/status")
            transaction_status = authoritative_status["value"]
            return {
                "order_id": order_id,
                "transaction_id": f"midtrans-status-{transaction_status}",
                "transaction_status": transaction_status,
                "gross_amount": "25000.00",
                "currency": "IDR",
                "payment_type": "qris",
                "fraud_status": "accept" if transaction_status == "capture" else None,
            }

    def fake_midtrans_post(url, *, auth, json, timeout):
        assert url == "https://app.sandbox.midtrans.com/snap/v1/transactions"
        assert auth == ("SB-test-server-key", "")
        assert json["transaction_details"]["gross_amount"] == 25000
        assert timeout == 15.0
        return _SnapResponse()

    def fake_midtrans_get(url, *, auth, timeout):
        assert url.startswith("https://api.sandbox.midtrans.com/v2/")
        assert url.endswith("/status")
        assert auth == ("SB-test-server-key", "")
        assert timeout == 10.0
        return _StatusResponse(url)

    monkeypatch.setattr("gajahmada_ai.developer.payments.httpx.post", fake_midtrans_post)
    monkeypatch.setattr("gajahmada_ai.developer.payments.httpx.get", fake_midtrans_get)

    assert c.post("/api/v2/developer/payments/topup", json={"amount_minor": 25000}).status_code == 401
    too_small = c.post(
        "/api/v2/developer/payments/topup",
        headers=alice_headers,
        json={"amount_minor": 9000},
    )
    assert too_small.status_code == 400
    checkout = c.post(
        "/api/v2/developer/payments/topup",
        headers=alice_headers,
        json={"amount_minor": 25000},
    )
    assert checkout.status_code == 200, checkout.text
    order = checkout.json()
    assert order["status"] == "PENDING"
    assert order["snap_token"] == "snap-test-token"
    assert c.get("/api/v2/developer/billing", headers=alice_headers).json()["balance_minor"] == 0

    bob = _register(c, "midtrans-bob@gajahmada.id")
    bob_headers = {"X-Developer-Session": bob["session_token"]}
    assert c.get(
        f"/api/v2/developer/payments/orders/{order['order_id']}",
        headers=bob_headers,
    ).status_code == 404

    notification = {
        "order_id": order["order_id"],
        "status_code": "200",
        "gross_amount": "25000.00",
        "transaction_id": "midtrans-tx-1",
        "transaction_status": "settlement",
        "payment_type": "qris",
        "currency": "IDR",
    }
    notification["signature_key"] = hashlib.sha512(
        f"{notification['order_id']}{notification['status_code']}{notification['gross_amount']}SB-test-server-key".encode()
    ).hexdigest()

    forged_payload = dict(notification, signature_key="invalid")
    forged = c.post(
        "/api/v2/developer/payments/webhook/midtrans",
        json=forged_payload,
    )
    assert forged.status_code == 401

    mismatched_amount = dict(notification, gross_amount="25001.00")
    mismatched_amount["signature_key"] = hashlib.sha512(
        f"{mismatched_amount['order_id']}{mismatched_amount['status_code']}{mismatched_amount['gross_amount']}SB-test-server-key".encode()
    ).hexdigest()
    mismatch = c.post("/api/v2/developer/payments/webhook/midtrans", json=mismatched_amount)
    assert mismatch.status_code == 400

    pending_notification = dict(
        notification,
        transaction_id="midtrans-tx-pending",
        transaction_status="pending",
    )
    pending_notification["signature_key"] = hashlib.sha512(
        f"{pending_notification['order_id']}{pending_notification['status_code']}{pending_notification['gross_amount']}SB-test-server-key".encode()
    ).hexdigest()
    pending = c.post("/api/v2/developer/payments/webhook/midtrans", json=pending_notification)
    assert pending.status_code == 200
    assert pending.json()["status"] == "PENDING"
    assert c.get("/api/v2/developer/billing", headers=alice_headers).json()["balance_minor"] == 0

    forged_status = dict(pending_notification, transaction_status="settlement")
    unconfirmed_success = c.post("/api/v2/developer/payments/webhook/midtrans", json=forged_status)
    assert unconfirmed_success.status_code == 200
    assert unconfirmed_success.json()["status"] == "PENDING"
    assert c.get("/api/v2/developer/billing", headers=alice_headers).json()["balance_minor"] == 0

    authoritative_status["value"] = "settlement"
    paid = c.post("/api/v2/developer/payments/webhook/midtrans", json=notification)
    assert paid.status_code == 200, paid.text
    assert paid.json()["status"] == "APPLIED"
    assert c.get(
        f"/api/v2/developer/payments/orders/{order['order_id']}",
        headers=alice_headers,
    ).json()["status"] == "PAID"
    assert c.get("/api/v2/developer/billing", headers=alice_headers).json()["balance_minor"] == 25000

    admin_headers = {"X-API-Key": dev_env["admin_key"]}
    assert c.get("/api/v2/admin/developer/payments/config", headers=alice_headers).status_code == 403
    admin_config = c.get("/api/v2/admin/developer/payments/config", headers=admin_headers)
    assert admin_config.status_code == 200
    assert admin_config.json()["enabled"] is True
    assert admin_config.json()["server_key_configured"] is True
    assert "SB-test-server-key" not in admin_config.text
    paid_orders = c.get(
        "/api/v2/admin/developer/payments/orders?status=PAID",
        headers=admin_headers,
    )
    assert paid_orders.status_code == 200
    assert paid_orders.json()["total"] == 1
    assert paid_orders.json()["orders"][0]["email"] == "midtrans@gajahmada.id"
    assert c.get(
        "/api/v2/admin/developer/payments/orders?status=UNKNOWN",
        headers=admin_headers,
    ).status_code == 400

    replay = c.post("/api/v2/developer/payments/webhook/midtrans", json=notification)
    assert replay.status_code == 200
    assert replay.json()["status"] == "ALREADY_PROCESSED"
    assert c.get("/api/v2/developer/billing", headers=alice_headers).json()["balance_minor"] == 25000

    subscription = svc.billing.get_active_subscription(alice["account"]["user_id"])
    with svc.storage.transaction() as conn:
        conn.execute(
            """
            UPDATE developer_subscriptions
            SET period_tokens_used = ?, period_requests_used = ?
            WHERE subscription_id = ?
            """,
            (
                subscription["monthly_token_quota"],
                subscription["monthly_request_quota"],
                subscription["subscription_id"],
            ),
        )
    api_key = c.post(
        "/api/v2/developer/keys",
        headers=alice_headers,
        json={"name": "Midtrans PAYG"},
    ).json()["api_key"]
    usage = c.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": "gnnm-bumblecore-300m", "messages": [{"role": "user", "content": "PAYG setelah kuota FREE"}]},
    )
    assert usage.status_code == 200, usage.text
    assert usage.json()["gajahmada"]["billing_status"] == "PROMO_FREE"
    assert usage.json()["gajahmada"]["cost_minor"] == 0
    usage_history = c.get("/api/v2/developer/usage?limit=100", headers=alice_headers)
    assert usage_history.status_code == 200
    assert usage_history.json()["succeeded_requests"] == 1
    assert usage_history.json()["history"][0]["key_id"]
    remaining = 25000 - usage.json()["gajahmada"]["cost_minor"]
    assert c.get("/api/v2/developer/billing", headers=alice_headers).json()["balance_minor"] == remaining

    authoritative_status["value"] = "deny"
    reversal_notification = dict(
        notification,
        transaction_id="midtrans-tx-reversal",
        transaction_status="deny",
    )
    reversal_notification["signature_key"] = hashlib.sha512(
        f"{reversal_notification['order_id']}{reversal_notification['status_code']}{reversal_notification['gross_amount']}SB-test-server-key".encode()
    ).hexdigest()
    reversal = c.post(
        "/api/v2/developer/payments/webhook/midtrans",
        json=reversal_notification,
    )
    assert reversal.status_code == 200
    assert reversal.json()["status"] == "APPLIED"
    assert c.get(
        f"/api/v2/developer/payments/orders/{order['order_id']}",
        headers=alice_headers,
    ).json()["status"] == "REVERSED"
    assert c.get("/api/v2/developer/billing", headers=alice_headers).json()["balance_minor"] == remaining - 25000

    reversal_replay = c.post(
        "/api/v2/developer/payments/webhook/midtrans",
        json=reversal_notification,
    )
    assert reversal_replay.status_code == 200
    assert reversal_replay.json()["status"] == "ALREADY_PROCESSED"
    assert c.get("/api/v2/developer/billing", headers=alice_headers).json()["balance_minor"] == remaining - 25000
    assert c.put(
        "/api/v2/admin/developer/payments/config",
        headers=alice_headers,
        json={
            "enabled": False,
            "is_production": True,
            "min_amount_minor": 20000,
            "max_amount_minor": 500000,
        },
    ).status_code == 403
    updated_config = c.put(
        "/api/v2/admin/developer/payments/config",
        headers=admin_headers,
        json={
            "enabled": False,
            "is_production": True,
            "min_amount_minor": 20000,
            "max_amount_minor": 500000,
        },
    )
    assert updated_config.status_code == 200
    assert updated_config.json()["enabled"] is False
    assert updated_config.json()["mode"] == "production"
    assert updated_config.json()["min_amount_minor"] == 20000
    assert c.get("/api/v2/developer/payments/config").json()["midtrans"]["enabled"] is False
    assert c.post(
        "/api/v2/developer/payments/topup",
        headers=alice_headers,
        json={"amount_minor": 25000},
    ).status_code == 503
    assert c.put(
        "/api/v2/admin/developer/payments/config",
        headers=admin_headers,
        json={
            "enabled": True,
            "is_production": False,
            "min_amount_minor": 60000,
            "max_amount_minor": 50000,
        },
    ).status_code == 422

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

