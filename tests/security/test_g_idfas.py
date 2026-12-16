"""
G-IDFAS Comprehensive Security & Regression Test Suite (15+ Required Scenarios + Incidents A, B, C).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import time
from pathlib import Path
from typing import Any, Dict

import httpx
from fastapi.testclient import TestClient

from gajahmada_ai.api.server import app, get_runtime_context
from gajahmada_ai.security.g_idfas import (
    CloudflareWAFClient,
    GIDFASService,
    detect_api_auth_abuse,
    detect_infrastructure_anomaly,
    detect_node_scope_or_pairing_violation,
    format_security_alert,
)


def _sign_cf_payload(secret: str, raw: bytes, ts: str) -> str:
    msg = f"{ts}.".encode("utf-8") + raw
    return "sha256=" + hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


# ── 1 & 2. Real Incidents A, B (CVE-2025-55182) & C (/wp-config.php) ─────────
def test_incidents_a_b_c_cloudflare_regression_and_origin_post_root(tmp_path: Path):
    svc = GIDFASService(db_path=str(tmp_path / "gidfas.db"), mode="ALERT_ONLY")

    # Incident A: 3 Ray IDs from 34.176.237.242 (CL, ASN 396982)
    inc_a_events = [
        {
            "rayName": f"ray-a-{i}",
            "action": "BLOCK",
            "clientIP": "34.176.237.242",
            "clientAsn": "396982",
            "clientCountryName": "CL",
            "clientRequestHTTPMethodName": "POST",
            "clientRequestHTTPHost": "www.gajahmada.web.id",
            "clientRequestPath": "/",
            "description": "React - RCE - CVE-2025-55182",
        }
        for i in range(3)
    ]
    res_a = svc.ingest_cloudflare_events(inc_a_events)
    assert res_a["total"] == 3 and res_a["new"] == 3

    # Incident B: 3 Ray IDs from 35.203.44.64 (CA, ASN 396982)
    inc_b_events = [
        {
            "rayName": f"ray-b-{i}",
            "action": "BLOCK",
            "clientIP": "35.203.44.64",
            "clientAsn": "396982",
            "clientCountryName": "CA",
            "clientRequestHTTPMethodName": "POST",
            "clientRequestHTTPHost": "ai.gajahmada.web.id",
            "clientRequestPath": "/",
            "description": "React - RCE - CVE-2025-55182",
        }
        for i in range(3)
    ]
    res_b = svc.ingest_cloudflare_events(inc_b_events)
    assert res_b["total"] == 3 and res_b["new"] == 3

    # Incident C: 185.177.72.66 (FR, ASN 211590) GET /wp-config.php curl/8.7.1
    res_c = svc.ingest_cloudflare_events([
        {
            "rayName": "ray-c-1",
            "action": "BLOCK",
            "clientIP": "185.177.72.66",
            "clientAsn": "211590",
            "clientCountryName": "FR",
            "clientRequestHTTPMethodName": "GET",
            "clientRequestHTTPHost": "www.gajahmada.web.id",
            "clientRequestPath": "/wp-config.php",
            "userAgent": "curl/8.7.1",
            "description": "Wordpress - Broken Access Control, File Inclusion",
        }
    ])
    assert res_c["new"] == 1
    assert res_c["results"][0]["severity"] == "HIGH"

    # Origin HTTP check: generic POST / without RSC headers is NOT a React RCE false positive (P0-2)
    generic_post = svc.inspect_http_request(method="POST", path="/", source_ip="34.176.237.242")
    assert generic_post is None

    # Verifiable RSC header / Next-Action triggers CVE-2025-55182 detection
    rsc_hit = svc.inspect_http_request(
        method="POST",
        path="/",
        headers={"Next-Action": "deadbeef"},
        source_ip="34.176.237.242",
    )
    assert rsc_hit is not None
    assert rsc_hit["severity"] == "CRITICAL"

    client = TestClient(app)
    r_post = client.post("/")
    assert r_post.status_code == 405
    r_wp = client.get("/wp-config.php")
    assert r_wp.status_code == 404


# ── 3 & 4. SQL Injection & Path Traversal Signatures ─────────────────────────
def test_sqli_and_path_traversal_detection(tmp_path: Path):
    svc = GIDFASService(db_path=str(tmp_path / "gidfas.db"), mode="CONTROLLED")
    sqli = svc.inspect_http_request(
        method="GET",
        path="/knowledge/search",
        query="q=1' UNION SELECT password FROM users--",
        source_ip="198.51.100.10",
    )
    assert sqli is not None
    assert sqli["severity"] == "HIGH"

    trav = svc.inspect_http_request(
        method="GET",
        path="/ui/../../etc/passwd",
        source_ip="198.51.100.11",
    )
    assert trav is not None
    assert trav["severity"] == "HIGH"


# ── 5 & 6. Brute-force Auth & Invalid API Key ────────────────────────────────
def test_brute_force_and_invalid_api_key_detection(tmp_path: Path):
    svc = GIDFASService(db_path=str(tmp_path / "gidfas.db"), mode="CONTROLLED")
    ev1 = detect_api_auth_abuse(
        event_type="INVALID_API_KEY",
        source_ip="203.0.113.5",
        path="/v1/chat/completions",
        failure_count=1,
    )
    r1 = svc.process_event(ev1)
    assert r1["processed"] is True
    # Single failure must not permanently block
    assert r1["action"] == "MONITOR"

    ev2 = detect_api_auth_abuse(
        event_type="BRUTE_FORCE",
        source_ip="203.0.113.5",
        path="/api/v2/developer/auth/login",
        failure_count=6,
    )
    r2 = svc.process_event(ev2)
    assert r2["severity"] == "HIGH"
    assert r2["action"] in ("RATE_LIMIT", "BLOCK")


# ── 7. Invalid Node Pairing & Model vs Node Scope Separation ─────────────────
def test_node_pairing_and_scope_separation(tmp_path: Path):
    svc = GIDFASService(db_path=str(tmp_path / "gidfas.db"), mode="CONTROLLED")
    ev = detect_node_scope_or_pairing_violation(
        violation_type="SCOPE_MIXING",
        source_ip="203.0.113.77",
        node_id="node-evil-1",
        presented_scopes=["model:inference"],
        required_scope="node:heartbeat",
    )
    assert ev.details["scope_mismatch_model_vs_node"] is True
    res = svc.process_event(ev)
    assert res["severity"] == "HIGH"


# ── 8. Repeated Suspicious Requests Escalate Risk Score ──────────────────────
def test_repeated_requests_increase_risk_without_single_hit_permanent_ban(tmp_path: Path):
    svc = GIDFASService(db_path=str(tmp_path / "gidfas.db"), mode="CONTROLLED")
    first = svc.inspect_http_request(method="GET", path="/.env", source_ip="203.0.113.88")
    second = svc.inspect_http_request(method="GET", path="/wp-config.php", source_ip="203.0.113.88")
    assert first["action"] == "MONITOR"
    assert second["action"] == "BLOCK"
    assert second["firewall"] is not None
    assert second["firewall"]["expires_at"] is not None  # Always temporary TTL


# ── 9 & 10. Duplicate Webhook Event & Forged Webhook Signature ───────────────
def test_webhook_signature_and_idempotent_deduplication(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_WEBHOOK_SECRET", "cf-webhook-test-secret-32chars!!")
    client = TestClient(app)
    rt = get_runtime_context()
    svc = rt["g_idfas"]
    svc.cloudflare.webhook_secret = "cf-webhook-test-secret-32chars!!"

    payload = {
        "rayName": "dedup-ray-999",
        "action": "BLOCK",
        "clientIP": "198.51.100.99",
        "clientAsn": "13335",
        "clientCountryName": "SG",
        "clientRequestHTTPMethodName": "POST",
        "clientRequestPath": "/",
        "description": "React - RCE - CVE-2025-55182",
    }
    raw = json.dumps(payload).encode("utf-8")
    ts = str(int(time.time()))

    # Forged signature -> 401
    r_forged = client.post(
        "/api/v2/security/g-idfas/webhook/cloudflare",
        content=raw,
        headers={"X-GIDFAS-Signature": "sha256=deadbeef", "X-GIDFAS-Timestamp": ts},
    )
    assert r_forged.status_code == 401

    # Valid signature -> 200, second identical -> duplicate=1
    sig = _sign_cf_payload("cf-webhook-test-secret-32chars!!", raw, ts)
    r1 = client.post(
        "/api/v2/security/g-idfas/webhook/cloudflare",
        content=raw,
        headers={"X-GIDFAS-Signature": sig, "X-GIDFAS-Timestamp": ts},
    )
    assert r1.status_code == 200
    assert r1.json()["new"] == 1

    # Freshly signed delivery of the same rayName -> 200 with duplicates=1
    ts2 = str(int(time.time()) + 1)
    sig2 = _sign_cf_payload("cf-webhook-test-secret-32chars!!", raw, ts2)
    r2 = client.post(
        "/api/v2/security/g-idfas/webhook/cloudflare",
        content=raw,
        headers={"X-GIDFAS-Signature": sig2, "X-GIDFAS-Timestamp": ts2},
    )
    assert r2.status_code == 200
    assert r2.json()["duplicates"] == 1


# ── 11. Notification Service Unavailable (Dead-Letter Handling) ──────────────
def test_notification_unavailable_logs_dead_letter(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot-secret-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")

    def fail_transport(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"ok": False})

    svc = GIDFASService(db_path=str(tmp_path / "gidfas.db"), mode="ALERT_ONLY")
    svc.notifier._transport = httpx.MockTransport(fail_transport)
    res = svc.inspect_http_request(
        method="POST",
        path="/",
        headers={"Next-Action": "deadbeef"},
        source_ip="198.51.100.55",
    )
    assert res["notifications"]["channels"]["telegram"] == "DEAD_LETTER"


# ── 12 & 13. DB Connection Failure & PostgreSQL Deadlock Recovery ────────────
def test_db_failure_posture_and_deadlock_retry(tmp_path: Path):
    svc = GIDFASService(db_path=str(tmp_path / "gidfas.db"), mode="ALERT_ONLY")
    # Simulate DB error -> posture must never falsely report PROTECTED
    svc.storage.last_db_error = "OperationalError"
    health = svc.get_health_status()
    assert health["security_posture"] == "UNPROTECTED"

    # Simulate deadlock anomaly detection
    ev = detect_infrastructure_anomaly(
        anomaly_type="POSTGRES_DEADLOCK_40P01",
        component="postgres",
        message="Deadlock detected and recovered after retry",
    )
    svc.storage.last_db_error = None
    out = svc.process_event(ev)
    assert out["processed"] is True


# ── 14 & 15. False-Positive Allowlist Rollback & Firewall Failure ────────────
def test_false_positive_rollback_and_firewall_failure_posture(tmp_path: Path):
    def cf_fail_transport(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"success": False})

    cf = CloudflareWAFClient(
        api_token="cf-token-secret",
        zone_id="zone-12345678",
        transport=httpx.MockTransport(cf_fail_transport),
    )
    svc = GIDFASService(db_path=str(tmp_path / "gidfas.db"), cloudflare_client=cf, mode="FULL")

    # Enforcement failure -> DEGRADED posture
    res = svc.inspect_http_request(method="GET", path="/wp-config.php", source_ip="203.0.113.120")
    assert res["firewall"]["status"] == "FAILED"
    assert svc.get_health_status()["security_posture"] == "DEGRADED"

    # False positive allowlist automatically rolls back active actions & sets score=0
    svc.storage.set_ip_allowlist("203.0.113.120", allowlisted=True, actor_id="admin", reason="False positive")
    fp = svc.inspect_http_request(method="GET", path="/wp-config.php", source_ip="203.0.113.120")
    assert fp["action"] == "ALLOW"
    assert fp["risk_score"] == 0


# ── 16. Admin RBAC, Incident Workflow & Secret Redaction ─────────────────────
def test_admin_rbac_incident_workflow_and_secret_redaction():
    client = TestClient(app)
    rt = get_runtime_context()
    admin_key = rt["auth"].admin_api_key

    # Unauthenticated -> 401
    assert client.get("/api/v2/admin/security/overview").status_code == 401

    # Authenticated admin -> 200
    r_ov = client.get("/api/v2/admin/security/overview", headers={"X-API-Key": admin_key})
    assert r_ov.status_code == 200

    # Secret redaction in alerts
    ev = detect_api_auth_abuse(
        event_type="INVALID_API_KEY",
        source_ip="203.0.113.9",
        path="/v1/chat/completions?api_key=gm_live_SUPERSECRET123",
    )
    alert = format_security_alert(ev, incident_id="inc_test_1")
    assert "gm_live_SUPERSECRET123" not in alert
    assert "GAJAHMADA SECURITY ALERT" in alert


# ── P0 Acceptance Tests (P0-1 through P0-5) ──────────────────────────────────
def test_p0_1_production_never_falls_back_to_ephemeral_sqlite(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    svc = GIDFASService(db_path=str(tmp_path / "ephemeral.db"), db_url="", mode="ALERT_ONLY")
    h = svc.get_health_status()
    assert h["components"]["database"]["healthy"] is False
    assert h["components"]["database"]["backend"] == "postgresql_unavailable"
    assert h["security_posture"] == "UNPROTECTED"


def test_p0_3_detector_failure_degrades_posture_and_logs_audit(tmp_path: Path):
    svc = GIDFASService(db_path=str(tmp_path / "gidfas.db"), mode="ALERT_ONLY")
    svc.record_detector_failure(RuntimeError("regex timeout"), path="/ai/chat", correlation_id="req_test123")
    h = svc.get_health_status()
    assert h["components"]["detection_engine"]["healthy"] is False
    assert h["security_posture"] == "DEGRADED"
    audits = svc.storage.list_audit_logs(limit=10)
    assert any(a["action"] == "DETECTOR_FAILURE" for a in audits)


def test_p0_4_webhook_requires_timestamp_and_blocks_replay(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_WEBHOOK_SECRET", "cf-webhook-test-secret-32chars!!")
    client = TestClient(app)
    rt = get_runtime_context()
    svc = rt["g_idfas"]
    svc.cloudflare.webhook_secret = "cf-webhook-test-secret-32chars!!"
    svc.cloudflare._seen_webhooks.clear()

    raw = json.dumps({"rayName": "p0-4-ray", "action": "BLOCK", "clientIP": "198.51.100.77"}).encode("utf-8")
    ts = str(int(time.time()))
    sig = _sign_cf_payload("cf-webhook-test-secret-32chars!!", raw, ts)

    # Missing timestamp -> 401
    r_no_ts = client.post(
        "/api/v2/security/g-idfas/webhook/cloudflare",
        content=raw,
        headers={"X-GIDFAS-Signature": sig},
    )
    assert r_no_ts.status_code == 401

    # First valid request -> 200, exact replay with same (ts, sig) -> 401
    r1 = client.post(
        "/api/v2/security/g-idfas/webhook/cloudflare",
        content=raw,
        headers={"X-GIDFAS-Signature": sig, "X-GIDFAS-Timestamp": ts},
    )
    assert r1.status_code == 200
    r_replay = client.post(
        "/api/v2/security/g-idfas/webhook/cloudflare",
        content=raw,
        headers={"X-GIDFAS-Signature": sig, "X-GIDFAS-Timestamp": ts},
    )
    assert r_replay.status_code == 401


def test_p0_5_firewall_expiration_verifies_ownership_and_cleans_cloudflare(tmp_path: Path):
    deleted_ids = []

    def cf_mock(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"success": True, "result": {"id": "cf-rule-1", "notes": "G-IDFAS inc_1"}})
        if request.method == "DELETE":
            deleted_ids.append(request.url.path.split("/")[-1])
            return httpx.Response(200, json={"success": True})
        return httpx.Response(404)

    cf = CloudflareWAFClient(api_token="cf-tok", zone_id="zone-12345678", transport=httpx.MockTransport(cf_mock))
    svc = GIDFASService(db_path=str(tmp_path / "gidfas.db"), cloudflare_client=cf, mode="CONTROLLED")
    act = svc.storage.record_firewall_action(
        incident_id="inc_exp",
        target_type="IP",
        target_value="203.0.113.200",
        action_type="BLOCK",
        provider="cloudflare",
        external_rule_id="cf-rule-1",
        reason="test expiry",
        status="ACTIVE",
        ttl_seconds=1,
    )
    # Force expires_at in the past
    with svc.storage.transaction() as conn:
        conn.execute(
            "UPDATE firewall_actions SET expires_at = '2020-01-01T00:00:00+00:00' WHERE action_id = ?",
            (act["action_id"],),
        )
    res = svc.cleanup_expired_firewall_actions()
    assert res["expired_cleaned"] == 1
    assert deleted_ids == ["cf-rule-1"]
    updated = [a for a in svc.storage.list_firewall_actions(limit=10) if a["action_id"] == act["action_id"]][0]
    assert updated["status"] == "EXPIRED"
