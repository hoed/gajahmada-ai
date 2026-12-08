"""
P2 Automated Test Suite — GajahMada AI Health Check System Upgrade.

Covers:
- Liveness (`/health/live`): independent of GUNE, GDPACS, DB, and slow external checks.
- Readiness (`/health/ready`): profile-based dependency checks (`default`, `authorization`, `enrollment`, `full`).
- Comprehensive Health (`/health`): real subsystem checks, timeout isolation, exception isolation,
  critical vs important vs optional classification, secret scrubbing, and admin diagnostics.
- Regression: backward compatibility with existing `/health` fields and `/api/v2/system/health*`.
"""
from __future__ import annotations

import json
import sqlite3
import time
from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.monitoring.health import HealthCheckService, HealthStatus


class _HealthyStore:
    backend_type = "sqlite_wal"

    def read_conn(self):
        class _Ctx:
            def __enter__(self_inner):
                conn = sqlite3.connect(":memory:")
                conn.row_factory = sqlite3.Row
                conn.execute("CREATE TABLE gdpacs_node_registry (node_id TEXT)")
                conn.execute("CREATE TABLE gune_enrollments (enrollment_id TEXT)")
                self_inner._c = conn
                return conn

            def __exit__(self_inner, *args):
                self_inner._c.close()

        return _Ctx()


def _make_healthy_ctx() -> dict:
    store = _HealthyStore()
    return {
        "engine": SimpleNamespace(capability_status=lambda: {"neural_inference_active": False}),
        "identity": SimpleNamespace(node_id="node-test"),
        "auth": SimpleNamespace(_tokens={"secret-token-123": "admin"}),
        "gune_registry_store": store,
        "gdpacs_service": SimpleNamespace(status=lambda: {"active_credentials": 2, "registered_nodes": 1}),
        "gune_service": SimpleNamespace(store=store),
        "gip_validator": SimpleNamespace(protocol_version="GIP/2.0"),
        "memory": SimpleNamespace(storage=SimpleNamespace(health=lambda: {"status": "ok"})),
        "scheduler": SimpleNamespace(),
        "supabase": SimpleNamespace(configured=False, health=lambda: {"configured": False}),
        "gdpacs_init_error": None,
        "gune_init_error": None,
        "developer_init_error": None,
    }


# ─── 1. Liveness Tests ───────────────────────────────────────────────────────
def test_liveness_always_200_even_when_all_subsystems_unavailable():
    broken_ctx = {
        "engine": None,
        "identity": None,
        "auth": None,
        "gune_registry_store": None,
        "gdpacs_service": None,
        "gune_service": None,
        "gip_validator": None,
        "memory": None,
    }
    svc = HealthCheckService(runtime_ctx_getter=lambda: broken_ctx, cache_ttl_sec=0.0)
    code, body = svc.check_liveness()
    assert code == 200
    assert body["ok"] is True
    assert body["status"] == "alive"
    assert body["application"] == "GajahMada AI"
    assert "timestamp" in body


# ─── 2. Readiness Tests ──────────────────────────────────────────────────────
def test_readiness_healthy_and_profile_isolation(monkeypatch):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setenv("GAJAHMADA_GDPACS_ENABLED", "true")
    ctx = _make_healthy_ctx()
    svc = HealthCheckService(runtime_ctx_getter=lambda: ctx, cache_ttl_sec=0.0)

    # All healthy -> default, authorization, enrollment, full are 200 ready
    for prof in ("default", "authorization", "enrollment", "full"):
        code, body = svc.check_readiness(profile=prof)
        assert code == 200, (prof, body)
        assert body["ok"] is True
        assert body["status"] == "ready"

    # Simulate GUNE unavailable: enrollment profile fails (503), authorization profile stays ready (200)
    ctx["gune_service"] = None
    code_enr, body_enr = svc.check_readiness(profile="enrollment")
    assert code_enr == 503
    assert body_enr["ok"] is False
    assert body_enr["status"] == "not_ready"
    assert "gune" in body_enr["failed_checks"]

    code_auth, body_auth = svc.check_readiness(profile="authorization")
    assert code_auth == 200
    assert body_auth["ok"] is True

    # Simulate GDPACS unavailable: authorization & default profiles MUST fail (503)
    ctx["gdpacs_service"] = None
    code_auth2, body_auth2 = svc.check_readiness(profile="authorization")
    assert code_auth2 == 503
    assert body_auth2["ok"] is False
    assert "gdpacs" in body_auth2["failed_checks"]

    # Disabled / not_configured GDPACS must NOT be treated as healthy for authorization readiness
    monkeypatch.setenv("GAJAHMADA_GDPACS_ENABLED", "false")
    code_nc, body_nc = svc.check_readiness(profile="authorization")
    assert code_nc == 503
    assert body_nc["checks"]["gdpacs"]["status"] == HealthStatus.NOT_CONFIGURED


# ─── 3. Comprehensive Health, Timeout Isolation & Security Tests ─────────────
def test_comprehensive_health_gune_and_gdpacs_failure_never_false_healthy(monkeypatch):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setenv("GAJAHMADA_GDPACS_ENABLED", "true")
    ctx = _make_healthy_ctx()
    svc = HealthCheckService(runtime_ctx_getter=lambda: ctx, cache_ttl_sec=0.0)

    # Baseline all healthy (optional inference_runtime is not_configured -> does not fail overall health)
    code, rep = svc.build_health_report()
    assert code == 200
    assert rep["ok"] is True
    assert rep["status"] == HealthStatus.HEALTHY
    assert rep["components"]["inference_runtime"]["status"] == HealthStatus.NOT_CONFIGURED

    # Simulate GUNE unavailable -> 503, ok=False, status=degraded
    ctx["gune_service"] = None
    code_g, rep_g = svc.build_health_report()
    assert code_g == 503
    assert rep_g["ok"] is False
    assert rep_g["status"] == HealthStatus.DEGRADED
    assert rep_g["components"]["gune"]["status"] == HealthStatus.UNAVAILABLE

    # Simulate GDPACS unavailable too -> 503, ok=False, status=unavailable
    ctx["gdpacs_service"] = None
    code_b, rep_b = svc.build_health_report()
    assert code_b == 503
    assert rep_b["ok"] is False
    assert rep_b["status"] == HealthStatus.UNAVAILABLE
    assert rep_b["components"]["gdpacs"]["status"] == HealthStatus.UNAVAILABLE
    assert rep_b["components"]["gune"]["status"] == HealthStatus.UNAVAILABLE


def test_optional_degraded_returns_200_degraded_and_timeout_exception_isolation(monkeypatch):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setenv("GAJAHMADA_GDPACS_ENABLED", "true")
    monkeypatch.setenv("GAJAHMADA_INFERENCE_URL", "https://offline-node.example")
    ctx = _make_healthy_ctx()
    svc = HealthCheckService(runtime_ctx_getter=lambda: ctx, per_check_timeout_sec=0.15, cache_ttl_sec=0.0)

    # Optional inference_runtime unavailable -> 200 with status=degraded (never 503)
    code, rep = svc.build_health_report()
    assert code == 200
    assert rep["status"] == HealthStatus.DEGRADED
    assert rep["components"]["inference_runtime"]["status"] == HealthStatus.UNAVAILABLE

    # Inject hanging check on external_dependencies + crashing check on gip: neither blocks other checks or leaks secrets
    def _hang(_c):
        time.sleep(1.0)
        return {"status": HealthStatus.HEALTHY}

    def _boom(_c):
        raise RuntimeError("postgresql://admin:TopSecretPass@10.0.0.5:5432/db /home/secret/key.pem")

    monkeypatch.setattr(svc, "check_external_dependencies", _hang)
    monkeypatch.setattr(svc, "check_gip", _boom)
    code2, rep2 = svc.build_health_report()
    assert code2 == 503
    assert rep2["components"]["external_dependencies"]["status"] == HealthStatus.UNAVAILABLE
    assert "timed out" in rep2["components"]["external_dependencies"]["reason"].lower()
    assert rep2["components"]["gip"]["status"] == HealthStatus.UNAVAILABLE
    assert rep2["components"]["gdpacs"]["status"] == HealthStatus.HEALTHY  # other checks still ran!
    serialized = json.dumps(rep2)
    assert "TopSecretPass" not in serialized
    assert "10.0.0.5" not in serialized
    assert "/home/secret/key.pem" not in serialized


def test_http_endpoints_live_ready_health_and_admin_diagnostics(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DATABASE_URL", raising=False)
    server.ensure_initialized()
    server.health_check_service.invalidate_cache()
    client = TestClient(server.app)

    r_live = client.get("/health/live")
    assert r_live.status_code == 200
    assert r_live.json()["status"] == "alive"
    assert r_live.json()["ok"] is True

    r_ready = client.get("/health/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["ok"] is True

    r_health = client.get("/health")
    assert r_health.status_code == 200
    hb = r_health.json()
    assert hb["ok"] is True
    assert "components" in hb
    assert "diagnostics" not in hb  # public response omits internal diagnostics

    # Admin gets diagnostics when requested
    r_adm = client.get(
        "/health?include_diagnostics=true",
        headers={"X-API-Key": server.auth_manager.admin_api_key},
    )
    assert r_adm.status_code == 200
    assert "diagnostics" in r_adm.json()
