"""End-to-end tests for Node 1 Central Control Plane <-> Node 2 Federation Fixes 1-4."""
from __future__ import annotations

import json
from pathlib import Path
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from gajahmada_ai.api.gune_routes import create_gune_router
from gajahmada_ai.enrollment import (
    FileBackedVault,
    GUNEPersistentStore,
    GUNEService,
    VercelNodeAdapter,
)
from gajahmada_ai.network.discovery import PeerDiscoveryRegistry
from gajahmada_ai.security.auth import AuthManager
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.gdpacs import GDPACSService


def _make_node1_app(tmp_path: Path):
    db_path = tmp_path / "node1_control_plane.db"
    authority = NodeIdentity(key_path=str(tmp_path / "node1_authority.pem"))
    gdpacs = GDPACSService(db_path=str(db_path), authority_identity=authority)
    discovery = PeerDiscoveryRegistry()
    store = GUNEPersistentStore(db_path=str(db_path))
    gune = GUNEService(
        gdpacs=gdpacs,
        store=store,
        discovery=discovery,
        authority_identity=authority,
        allow_local_endpoints=True,
    )
    auth = AuthManager(identity=authority, admin_key_file=str(tmp_path / "admin.key"))
    rt = {"gune_service": gune, "gdpacs_service": gdpacs, "auth": auth}
    app = FastAPI()
    app.include_router(create_gune_router(lambda: rt))
    return app, gune, store, authority, auth.admin_api_key


def test_fix1_to_fix4_quarantine_pinning_job_contract_reaper_and_cold_start(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GAJAHMADA_GUNE_REQUIRE_ADMIN_APPROVAL", "1")
    app, gune, store, authority, admin_key = _make_node1_app(tmp_path)
    client = TestClient(app)
    admin_hdr = {"X-API-Key": admin_key}

    # ── FIX 1A: Wrong authority pin must fail closed before signing challenge ──
    bad_node = NodeIdentity(key_path=str(tmp_path / "bad_pin_node.pem"))
    bad_adapter = VercelNodeAdapter(
        central_url="http://testserver",
        identity=bad_node,
        deployment_id="node2-bad-pin",
        runtime_environment="local",
        allow_local_central=True,
        http_client=client,
        expected_authority_node_id="wrong_authority_pin_id_00000000000000000000",
    )
    with pytest.raises(RuntimeError, match="AUTHORITY_PIN_MISMATCH"):
        bad_adapter.enroll_or_resume()

    # Admin approval cannot bypass proof-of-possession (CHALLENGE_ISSUED -> 409)
    r_bypass = client.post(
        "/api/v2/nodes/approve",
        headers=admin_hdr,
        json={"node_id": bad_node.node_id, "reason": "ATTEMPT_BYPASS_POP"},
    )
    assert r_bypass.status_code == 409

    # ── FIX 1B: Valid Node 2 enrollment with authority pin -> QUARANTINED + persisted credential ──
    node2_id = NodeIdentity(key_path=str(tmp_path / "node2_key.pem"))
    vault = FileBackedVault(str(tmp_path / "node2_vault.json"))
    adapter = VercelNodeAdapter(
        central_url="http://testserver",
        identity=node2_id,
        vault=vault,
        deployment_id="gajahmada-node-2-windows",
        fork_repo="hoed/gajahmada-node-2",
        runtime_environment="local",
        allow_local_central=True,
        http_client=client,
        expected_authority_node_id=authority.node_id,
    )

    enr = adapter.enroll_or_resume()
    assert enr["state"] == "QUARANTINED"
    assert enr["authorized_scopes"] == ["node:heartbeat"]
    assert adapter.api_key and adapter.api_key.startswith("gm_node_")

    # Restart recovery while QUARANTINED: new adapter instance reloads vault and polls Node 1 status
    adapter_restarted = VercelNodeAdapter(
        central_url="http://testserver",
        identity=node2_id,
        vault=vault,
        deployment_id="gajahmada-node-2-windows",
        fork_repo="hoed/gajahmada-node-2",
        runtime_environment="local",
        allow_local_central=True,
        http_client=client,
        expected_authority_node_id=authority.node_id,
    )
    resumed = adapter_restarted.enroll_or_resume()
    assert resumed["resumed_from_vault"] is True
    assert resumed["state"] == "QUARANTINED"

    # While QUARANTINED, operational heartbeat & job dispatch are blocked
    with pytest.raises(RuntimeError):
        adapter_restarted.send_heartbeat_and_poll_jobs()
    r_block = client.post(
        "/api/v2/nodes/jobs",
        headers=admin_hdr,
        json={"target_node_id": node2_id.node_id, "job_type": "health_ping", "payload": {}},
    )
    assert r_block.status_code == 409

    # ── FIX 1C: Admin approves Node 2 -> ACTIVE + re-signed receipt + status poll detects ACTIVE ──
    r_app = client.post(
        "/api/v2/nodes/approve",
        headers=admin_hdr,
        json={"node_id": node2_id.node_id, "reason": "VERIFIED_NODE_2_WINDOWS"},
    )
    assert r_app.status_code == 200
    assert r_app.json()["state"] == "ACTIVE"
    assert "node:communication" in r_app.json()["authorized_scopes"]

    polled = adapter_restarted.poll_enrollment_status()
    assert polled["state"] == "ACTIVE"
    with store.read_conn() as conn:
        rcpt_raw = conn.execute(
            "SELECT receipt_json FROM gune_enrollments WHERE node_id = ?", (node2_id.node_id,)
        ).fetchone()["receipt_json"]
    assert json.loads(rcpt_raw)["state"] == "ACTIVE"

    # ── FIX 2: Authoritative job allowlist (positive & negative cases) ──
    # Negative: unsupported job types (`symbolic_eval`, `capability_probe`) and unexpected payload keys rejected
    for bad_type, bad_payload in (
        ("symbolic_eval", {"expr": "1+1"}),
        ("capability_probe", {}),
        ("shell_exec", {"cmd": "whoami"}),
        ("health_ping", {"shell_cmd": "whoami"}),
    ):
        r_bad = client.post(
            "/api/v2/nodes/jobs",
            headers=admin_hdr,
            json={"target_node_id": node2_id.node_id, "job_type": bad_type, "payload": bad_payload},
        )
        assert r_bad.status_code == 400

    # Positive: `health_ping` and `capability_refresh` accepted, leased, signed-acked
    r_j1 = client.post(
        "/api/v2/nodes/jobs",
        headers=admin_hdr,
        json={"target_node_id": node2_id.node_id, "job_type": "health_ping", "payload": {"ping_id": "p-001"}},
    )
    r_j2 = client.post(
        "/api/v2/nodes/jobs",
        headers=admin_hdr,
        json={"target_node_id": node2_id.node_id, "job_type": "capability_refresh", "payload": {"reason": "sync"}},
    )
    assert r_j1.status_code == 200 and r_j2.status_code == 200
    j1_id, j2_id = r_j1.json()["job_id"], r_j2.json()["job_id"]

    hb = adapter_restarted.send_heartbeat_and_poll_jobs(
        job_handler=lambda job: {"ok": True, "job_type": job["job_type"]},
    )
    assert hb["state"] == "ACTIVE"
    assert set(hb["acked_jobs"]) == {j1_id, j2_id}

    assert client.get(f"/api/v2/nodes/jobs/{j1_id}", headers=admin_hdr).json()["status"] == "ACKED"
    assert client.get(f"/api/v2/nodes/jobs/{j2_id}", headers=admin_hdr).json()["status"] == "ACKED"

    # ── FIX 4: Stale reaper idempotency + Cold-start persistence verification ──
    r_j3 = client.post(
        "/api/v2/nodes/jobs",
        headers=admin_hdr,
        json={"target_node_id": node2_id.node_id, "job_type": "health_ping", "payload": {}},
    )
    j3_id = r_j3.json()["job_id"]
    adapter_restarted.send_heartbeat_and_poll_jobs()  # leases j3 without acking

    old_ts = time.time() - 600.0
    with store.transaction() as conn:
        conn.execute("UPDATE gune_enrollments SET last_heartbeat_epoch = ? WHERE node_id = ?", (old_ts, node2_id.node_id))
        conn.execute("UPDATE gune_serverless_jobs SET leased_until_epoch = ? WHERE job_id = ?", (old_ts, j3_id))

    sw1 = client.post("/api/v2/nodes/maintenance/sweep-stale", headers=admin_hdr, json={"heartbeat_timeout_sec": 180.0}).json()
    sw2 = client.post("/api/v2/nodes/maintenance/sweep-stale", headers=admin_hdr, json={"heartbeat_timeout_sec": 180.0}).json()
    assert node2_id.node_id in sw1["degraded_nodes"] and j3_id in sw1["requeued_jobs"]
    assert sw2["degraded_nodes"] == [] and sw2["requeued_jobs"] == []  # Strictly idempotent

    # Cold-start recovery: brand new GUNEService instance against same persistent DB
    fresh_store = GUNEPersistentStore(db_path=str(tmp_path / "node1_control_plane.db"))
    fresh_gdpacs = GDPACSService(db_path=str(tmp_path / "node1_control_plane.db"), authority_identity=authority)
    fresh_gune = GUNEService(
        gdpacs=fresh_gdpacs,
        store=fresh_store,
        discovery=PeerDiscoveryRegistry(),
        authority_identity=authority,
        allow_local_endpoints=True,
    )
    assert fresh_gune.get_node_status(node2_id.node_id)["state"] == "DEGRADED"
    assert fresh_gune.get_serverless_job(j1_id)["status"] == "ACKED"
    assert fresh_gune.get_serverless_job(j3_id)["status"] == "QUEUED"
