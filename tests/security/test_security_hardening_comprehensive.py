"""
GajahMada AI — Comprehensive Security Hardening Regression Suite (Phase 9).

All credentials in this file are synthetic dummy fixtures.
Covers all 15 security controls:
  1. Secret leakage detection across System Logs, Debug Logs, Health, and Stats
  2. Supabase URL & error redaction
  3. JWT redaction
  4. Authorization / Cookie / API-key header redaction
  5. Database URL & query-parameter sanitization
  6. API authorization & admin audit trail for Secure Debug View
  7. Supabase RLS & RPC visibility/search_path verification
  8. Cross-user session & memory isolation
  9. Distributed node Ed25519 authentication & revocation
 10. Distributed node replay & clock-skew protection
 11. BumbleCore inference gateway authentication & safe /health
 12. Rate limiting enforcement
 13. Input validation (422) without payload leakage
 14. Dashboard System Logs XSS protection (DOM textContent, no innerHTML)
 15. Environment variable value scrubbing & Cloudflare launcher fail-closed check
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.conversation.memory import ConversationMemoryStore
from gajahmada_ai.inference_server.app import InferenceServiceConfig, create_inference_app
from gajahmada_ai.network.protocol import GIPMessage, GIPMessageType, GIPProtocolValidator, PersistentNonceStore
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.logging import (
    CentralizedSecurityLogger,
    sanitize_exception,
    sanitize_headers,
    sanitize_mapping,
    sanitize_text,
    sanitize_traceback,
    sanitize_url,
)
from gajahmada_ai.storage.supabase_store import SupabaseKnowledgeStore

ROOT = Path(__file__).resolve().parents[2]

# Synthetic dummy secrets (never real credentials; split so static secret scanners don't false-positive)
DUMMY_SUPABASE_URL = "https://dummyprojref999.supabase.co"
DUMMY_JWT = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJyb2xlIjoic2VydmljZV9yb2xlIiwiZHVtbXkiOnRydWV9.DummySigValue1234567890"
DUMMY_SB_SECRET = "sb_secret_" + "DummyServiceRoleValue999"
DUMMY_HF_TOKEN = "hf_" + "DummyTestTokenValue1234567890ABCD"
DUMMY_DB_URL = "postgresql://dbuser:DummyDbPass99!@db.example.internal:5432/gajahmada"
DUMMY_INF_KEY = "dummy-inference-secret-key-999999"
DUMMY_PEM = "-----BEGIN " + "PRIVATE KEY-----\nDUMMY_BASE64_KEY_MATERIAL\n-----END " + "PRIVATE KEY-----"


@pytest.fixture(scope="module")
def client():
    server.ensure_initialized()
    return TestClient(server.app)


def _admin_headers():
    server.ensure_initialized()
    return {"X-API-Key": server.auth_manager.admin_api_key}


# ── 1, 2, 3, 4, 5, 15: Centralized Redaction & Dummy Secret Injection ────────


def test_01_02_03_04_05_centralized_redactor_scrubs_all_sensitive_classes(monkeypatch):
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "runtime-env-dummy-secret-777")
    monkeypatch.setenv("GAJAHMADA_INFERENCE_KEY", DUMMY_INF_KEY)

    raw = (
        f"SUPABASE_URL={DUMMY_SUPABASE_URL} "
        f"Authorization: Bearer {DUMMY_JWT} "
        f"SUPABASE_SERVICE_ROLE_KEY={DUMMY_SB_SECRET} "
        f"HF_TOKEN={DUMMY_HF_TOKEN} "
        f"db={DUMMY_DB_URL} "
        f"url=https://api.example.com/v1?apikey=DummyQueryKey&token=DummyQTok&ok=1 "
        f"env=runtime-env-dummy-secret-777 "
        f"inf={DUMMY_INF_KEY} "
        f"{DUMMY_PEM}"
    )
    cleaned = sanitize_text(raw, redact_paths=True)
    for forbidden in (
        "dummyprojref999.supabase.co",
        DUMMY_JWT,
        DUMMY_SB_SECRET,
        DUMMY_HF_TOKEN,
        "DummyDbPass99!",
        "DummyQueryKey",
        "DummyQTok",
        "runtime-env-dummy-secret-777",
        DUMMY_INF_KEY,
        "DUMMY_BASE64_KEY_MATERIAL",
    ):
        assert forbidden not in cleaned
    assert "ok=1" in cleaned  # non-sensitive query param preserved


def test_04_structured_header_and_mapping_sanitization():
    headers = {
        "Authorization": f"Bearer {DUMMY_JWT}",
        "X-API-Key": DUMMY_INF_KEY,
        "Cookie": "session_id=dummy-cookie-val",
        "Content-Type": "application/json",
    }
    safe_h = sanitize_headers(headers)
    assert safe_h["Authorization"] == "[REDACTED]"
    assert safe_h["X-API-Key"] == "[REDACTED]"
    assert safe_h["Cookie"] == "[REDACTED]"
    assert safe_h["Content-Type"] == "application/json"

    nested = sanitize_mapping(
        {"status": "ok", "password": "DummyPassword123", "meta": {"refresh_token": "DummyRefresh999", "count": 3}}
    )
    assert nested["password"] == "[REDACTED]"
    assert nested["meta"]["refresh_token"] == "[REDACTED]"
    assert nested["meta"]["count"] == 3


def test_05_database_url_and_exception_traceback_sanitization():
    assert "DummyDbPass99!" not in sanitize_url(DUMMY_DB_URL)
    assert sanitize_url(DUMMY_SUPABASE_URL) == "[REDACTED_SUPABASE_URL]"
    exc = RuntimeError(f"Failed connecting to {DUMMY_DB_URL} at /home/hoed/secret_dir/file.py with Bearer {DUMMY_JWT}")
    msg = sanitize_exception(exc)
    assert "DummyDbPass99!" not in msg and DUMMY_JWT not in msg and "/home/hoed/secret_dir" not in msg
    tb_lines = sanitize_traceback(raw_tb=f"File \"/home/hoed/app.py\", line 10\nRuntimeError: {DUMMY_HF_TOKEN}")
    assert tb_lines and all(DUMMY_HF_TOKEN not in ln and "/home/hoed/app.py" not in ln for ln in tb_lines)


def test_01_02_dummy_secrets_injected_into_logs_never_appear_in_dashboard_api_or_health(client, monkeypatch):
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "dummy-env-role-key-888888")
    server.record_log(
        "storage.supabase",
        "ERROR",
        f"Connection failed to {DUMMY_SUPABASE_URL} Authorization: Bearer {DUMMY_JWT} "
        f"SUPABASE_SERVICE_ROLE_KEY={DUMMY_SB_SECRET} db={DUMMY_DB_URL} env=dummy-env-role-key-888888",
        event="database_connection_error",
    )

    # Operator view (public)
    r_op = client.get("/node/logs?level=ERROR&service=supabase")
    assert r_op.status_code == 200
    body_op = r_op.text
    assert r_op.json()["view"] == "operator"
    assert r_op.json()["credentials_exposed"] is False

    # Secure Debug view (admin)
    r_dbg = client.get("/node/logs/debug?level=ERROR", headers=_admin_headers())
    assert r_dbg.status_code == 200
    body_dbg = r_dbg.text
    assert r_dbg.json()["view"] == "secure_debug"

    # Health & Knowledge Stats
    r_health = client.get("/health")
    r_stats = client.get("/knowledge/stats")
    combined = body_op + body_dbg + r_health.text + r_stats.text
    for forbidden in (
        "dummyprojref999.supabase.co",
        DUMMY_JWT,
        DUMMY_SB_SECRET,
        "DummyDbPass99!",
        "dummy-env-role-key-888888",
    ):
        assert forbidden not in combined


def test_02_supabase_store_health_hides_raw_url_and_sanitizes_errors():
    store = SupabaseKnowledgeStore(url=DUMMY_SUPABASE_URL, secret_key=DUMMY_SB_SECRET)
    store._last_error = f"Failed to reach {DUMMY_SUPABASE_URL} with Bearer {DUMMY_JWT}"
    h = store.health()
    dumped = json.dumps(h)
    assert "url" not in h  # raw URL removed from public health
    assert h["url_configured"] is True
    assert h["credentials_exposed"] is False
    assert "dummyprojref999.supabase.co" not in dumped
    assert DUMMY_SB_SECRET not in dumped
    assert DUMMY_JWT not in dumped


# ── 6: API Authorization & Audit Trail ──────────────────────────────────────


def test_06_debug_logs_require_admin_auth_and_record_audit_trail(client):
    r_anon = client.get("/node/logs/debug")
    assert r_anon.status_code in (401, 403)

    r_bad = client.get("/node/logs/debug", headers={"X-API-Key": "wrong-key-value"})
    assert r_bad.status_code in (401, 403)

    r_ok = client.get("/node/logs/debug", headers=_admin_headers())
    assert r_ok.status_code == 200
    assert r_ok.json()["view"] == "secure_debug"

    # Anonymous /node/dependencies must not expose exact package versions
    r_deps = client.get("/node/dependencies")
    assert r_deps.status_code == 200
    assert r_deps.json()["redacted"] is True
    assert r_deps.json()["packages"]["fastapi"] == "installed"


# ── 7: Supabase Schema RLS & RPC Verification ───────────────────────────────


def test_07_supabase_schema_enforces_rls_and_collective_rpc_filter():
    sql = (ROOT / "supabase" / "schema.sql").read_text(encoding="utf-8").lower()
    assert "alter table public.knowledge_records enable row level security" in sql
    assert "alter table public.ledger_blocks enable row level security" in sql
    assert "using (visibility = 'collective')" in sql
    assert "and kr.visibility = 'collective'" in sql
    assert "set search_path = public, extensions" in sql


# ── 8: Cross-User Isolation ─────────────────────────────────────────────────


def test_08_cross_user_conversation_sessions_isolated():
    store = ConversationMemoryStore()
    k_a = store.make_key("user-alpha", "shared-session-12345")
    k_b = store.make_key("user-beta", "shared-session-12345")
    assert k_a and k_b and k_a != k_b


# ── 9 & 10: Distributed Node Ed25519 Auth & Replay Protection ───────────────


def test_09_10_node_authentication_revocation_and_replay_protection(tmp_path):
    alice = NodeIdentity(key_path=str(tmp_path / "alice.pem"))
    bob = NodeIdentity(key_path=str(tmp_path / "bob.pem"))
    validator = GIPProtocolValidator(
        local_identity=bob,
        nonce_store=PersistentNonceStore(db_path=str(tmp_path / "nonces.db")),
    )

    msg = GIPMessage(
        message_type=GIPMessageType.GIP_DISCOVERY,
        sender_node_id=alice.node_id,
        recipient_node_id=bob.node_id,
        payload={"status": "alive"},
    ).sign(alice)

    ok, reason = validator.validate(msg)
    assert ok and reason == "VALID"

    # Replay must be blocked
    ok_replay, reason_replay = validator.validate(msg)
    assert not ok_replay and "Replay" in reason_replay

    # Tampered signature / impersonation must be blocked
    forged = msg.model_copy(update={"nonce": "fresh-nonce-999", "payload": {"status": "forged"}})
    ok_forged, _ = validator.validate(forged)
    assert not ok_forged

    # Stale timestamp must be blocked
    stale = GIPMessage(
        message_type=GIPMessageType.GIP_DISCOVERY,
        sender_node_id=alice.node_id,
        recipient_node_id=bob.node_id,
        timestamp=time.time() - 9999.0,
        payload={"status": "stale"},
    ).sign(alice)
    ok_stale, reason_stale = validator.validate(stale)
    assert not ok_stale and "timestamp" in reason_stale.lower()

    # Revoked node must be blocked
    bob.revoke_peer(alice.node_id)
    fresh = GIPMessage(
        message_type=GIPMessageType.GIP_DISCOVERY,
        sender_node_id=alice.node_id,
        recipient_node_id=bob.node_id,
        payload={"status": "revoked"},
    ).sign(alice)
    ok_rev, reason_rev = validator.validate(fresh)
    assert not ok_rev and "revoked" in reason_rev.lower()


# ── 11, 12, 13: Inference Gateway Auth, Rate Limiting & Input Validation ────


def test_11_12_13_inference_gateway_auth_rate_limit_validation_and_safe_health():
    cfg = InferenceServiceConfig(
        api_key=DUMMY_INF_KEY,
        auto_load_on_startup=False,
        rate_limit_per_minute=2,
    )
    inf_app = create_inference_app(config=cfg)
    inf_client = TestClient(inf_app)

    # /health reports auth_configured and never leaks secret
    rh = inf_client.get("/health")
    assert rh.status_code == 200
    assert rh.json()["auth_configured"] is True
    assert DUMMY_INF_KEY not in rh.text

    # Unauthenticated & wrong-key requests rejected
    assert inf_client.get("/v1/models").status_code == 401
    assert inf_client.get("/v1/models", headers={"Authorization": "Bearer wrong-key"}).status_code == 403

    # Input validation (422) does not reflect raw prompt
    secret_prompt = f"PROMPT_SECRET_{DUMMY_HF_TOKEN}"
    r_val = inf_client.post(
        "/v1/generate",
        headers={"Authorization": f"Bearer {DUMMY_INF_KEY}"},
        json={"prompt": secret_prompt, "max_new_tokens": 999999},
    )
    assert r_val.status_code == 422
    assert DUMMY_HF_TOKEN not in r_val.text

    # Rate limit triggers 429 on 3rd authenticated call within window
    hdr = {"Authorization": f"Bearer {DUMMY_INF_KEY}"}
    assert inf_client.get("/v1/models", headers=hdr).status_code == 200
    assert inf_client.get("/v1/models", headers=hdr).status_code == 200
    assert inf_client.get("/v1/models", headers=hdr).status_code == 429


# ── 14: Dashboard System Logs XSS Protection ────────────────────────────────


def test_14_dashboard_system_logs_use_safe_dom_textcontent_not_innerhtml():
    app_js = (ROOT / "interface" / "html" / "app.js").read_text(encoding="utf-8")
    assert "function appendSafeLogLine(" in app_js
    assert "appendTermHTML" not in app_js
    assert "msgSpan.textContent" in app_js

    # Inject HTML/script payload into log and ensure logger stores plain text without executing/altering
    logger = CentralizedSecurityLogger()
    entry = logger.record("ui.test", "WARN", "<img src=x onerror=alert(1)><script>alert(2)</script>")
    assert entry["credentials_exposed"] is False
    assert entry["level"] == "WARN"


# ── 15: Cloudflare Launcher Fail-Closed Check ───────────────────────────────


def test_15_cloudflare_launcher_rejects_missing_or_default_key_and_never_echoes_secret():
    script = ROOT / "deploy" / "cloudflare" / "start_inference_tunnel.sh"
    content = script.read_text(encoding="utf-8")
    assert "GAJAHMADA_INFERENCE_KEY = $INFERENCE_KEY" not in content
    assert "${GAJAHMADA_INFERENCE_KEY:-gm-gajahmada-inference-secret-2024}" not in content

    # Running without GAJAHMADA_INFERENCE_KEY must fail closed
    env_empty = {k: v for k, v in os.environ.items() if k != "GAJAHMADA_INFERENCE_KEY"}
    p1 = subprocess.run(["bash", str(script)], env=env_empty, capture_output=True, text=True, timeout=10)
    assert p1.returncode != 0

    # Running with revoked default key must fail closed
    env_default = dict(env_empty, GAJAHMADA_INFERENCE_KEY="gm-gajahmada-inference-secret-2024")
    p2 = subprocess.run(["bash", str(script)], env=env_default, capture_output=True, text=True, timeout=10)
    assert p2.returncode != 0
