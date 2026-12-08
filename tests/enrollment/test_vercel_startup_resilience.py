"""
Regression tests for Vercel startup resilience, psycopg error classification,
unified GDPACS+GUNE shared storage, and fail-closed FastAPI lifespan behavior.
"""
from __future__ import annotations

import builtins
import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

from gajahmada_ai.enrollment import (
    GUNEPersistentStore,
    GUNEService,
    GUNEStorageError,
    build_gune_challenge_payload,
    detect_local_capability_manifest,
)
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.gdpacs import GDPACSService


def test_missing_psycopg_driver_vs_connection_failure_distinction(tmp_path, monkeypatch):
    # 1. Missing driver raises MISSING_POSTGRES_DRIVER
    real_import = builtins.__import__

    def _block_psycopg(name, *args, **kwargs):
        if name == "psycopg" or name.startswith("psycopg."):
            raise ImportError("Simulated missing psycopg")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_psycopg)
    with pytest.raises(GUNEStorageError) as exc_missing:
        GUNEPersistentStore(db_path=str(tmp_path / "m.db"), db_url="postgresql://user:pass@127.0.0.1:5432/db")
    assert exc_missing.value.code == "MISSING_POSTGRES_DRIVER"

    # 2. Restored driver with unreachable Postgres raises POSTGRES_CONNECTION_FAILED
    monkeypatch.setattr(builtins, "__import__", real_import)
    with pytest.raises(GUNEStorageError) as exc_conn:
        GUNEPersistentStore(db_path=str(tmp_path / "c.db"), db_url="postgresql://user:pass@127.0.0.1:59999/db")
    assert exc_conn.value.code == "POSTGRES_CONNECTION_FAILED"


def test_unified_gdpacs_and_gune_shared_store_zero_split_brain(tmp_path):
    db_file = str(tmp_path / "unified.db")
    authority = NodeIdentity(key_path=None)
    shared = GUNEPersistentStore(db_path=db_file)
    gdpacs = GDPACSService(db_path=db_file, authority_identity=authority, shared_store=shared)
    gune = GUNEService(gdpacs=gdpacs, store=shared, authority_identity=authority)

    worker = NodeIdentity(key_path=None)
    req = gune.request_enrollment(
        node_id=worker.node_id,
        ed25519_pubkey=worker.node_id,
        deployment_id="dpl-unified-01",
        runtime_environment="vercel",
        software_version="2.9.1",
    )
    chal = req["challenge"]
    sig = worker.sign_message(
        build_gune_challenge_payload(
            challenge_id=chal["challenge_id"],
            nonce=chal["nonce"],
            expires_at_epoch=chal["expires_at_epoch"],
            node_id=worker.node_id,
            deployment_id="dpl-unified-01",
            issuer_node_id=chal["issuer_node_id"],
        )
    )
    res = gune.verify_and_activate(
        enrollment_id=req["enrollment_id"],
        challenge_id=chal["challenge_id"],
        node_id=worker.node_id,
        deployment_id="dpl-unified-01",
        challenge_signature=sig,
        capability_manifest=detect_local_capability_manifest(worker, runtime_environment="vercel").to_dict(),
    )
    assert res["state"] == "ACTIVE"
    # Immediately verifiable via GDPACSService using shared store
    assert gdpacs.authorize(raw_api_key=res["credential"]["api_key"], required_scope="node:heartbeat", expected_owner_id=worker.node_id).allowed is True
    assert len(gdpacs.credentials.list_audit_logs()) >= 1


def test_server_lifespan_resilient_fail_closed_on_postgres_outage(monkeypatch):
    import gajahmada_ai.api.server as srv

    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:secretpass@127.0.0.1:59999/db")
    monkeypatch.setenv("GAJAHMADA_REQUIRE_DURABLE_STORAGE", "0")
    monkeypatch.setattr(srv, "IS_VERCEL", True)
    monkeypatch.setattr(srv, "gune_registry_store", None)
    monkeypatch.setattr(srv, "gdpacs_service", None)
    monkeypatch.setattr(srv, "gune_service", None)

    with TestClient(srv.app) as client:
        # P2 Liveness: process is alive even when Postgres/GUNE/GDPACS are down
        live = client.get("/health/live")
        assert live.status_code == 200
        assert live.json()["ok"] is True
        assert live.json()["status"] == "alive"

        # P2 Readiness & Comprehensive Health: never report false healthy (503, ok=False)
        ready = client.get("/health/ready")
        assert ready.status_code == 503
        assert ready.json()["ok"] is False

        h = client.get("/health")
        assert h.status_code == 503
        body = h.json()
        assert body["ok"] is False
        assert body["components"]["gune"]["status"] == "unavailable"
        assert body["components"]["gdpacs"]["status"] == "unavailable"
        assert body["gune"]["status"] == "UNAVAILABLE"
        assert body["gdpacs"]["status"] == "UNAVAILABLE"
        assert "secretpass" not in json.dumps(body)

        # GUNE & GDPACS endpoints fail closed with 503 instead of crashing the whole app
        assert client.get("/api/v2/gdpacs/status").status_code == 503
        assert client.get("/api/v2/nodes/status", headers={"X-API-Key": srv.auth_manager.admin_api_key}).status_code == 503


def test_vercel_api_index_entrypoint_and_json():
    from api.index import app as vercel_app

    assert vercel_app is not None
    vjson = json.loads(Path("vercel.json").read_text(encoding="utf-8"))
    py_builds = [b for b in vjson.get("builds", []) if b.get("use") == "@vercel/python"]
    assert len(py_builds) == 1
    assert "configs/bumblecore_300m.yaml" in py_builds[0]["config"]["includeFiles"]
