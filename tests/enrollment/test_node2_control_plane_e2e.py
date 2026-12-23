"""End-to-end tests for Node 1 Central Control Plane <-> Node 2 Federation lifecycle."""
from __future__ import annotations

from pathlib import Path
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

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
    return app, gune, store, auth.admin_api_key


def test_node2_quarantine_approve_job_dispatch_ack_and_stale_sweep(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GAJAHMADA_GUNE_REQUIRE_ADMIN_APPROVAL", "1")
    app, gune, store, admin_key = _make_node1_app(tmp_path)
    client = TestClient(app)
    admin_hdr = {"X-API-Key": admin_key}

    # 1. Node 2 generates its own independent Ed25519 identity and enrolls via VercelNodeAdapter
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
    )

    enr = adapter.enroll_or_resume()
    assert enr["state"] == "QUARANTINED"
    assert enr["authorized_scopes"] == ["node:heartbeat"]

    # While QUARANTINED, Node 1 refuses dispatching jobs to Node 2 (409)
    r_block = client.post(
        "/api/v2/nodes/jobs",
        headers=admin_hdr,
        json={"target_node_id": node2_id.node_id, "job_type": "health_ping", "payload": {}},
    )
    assert r_block.status_code == 409

    # 2. Node 1 Admin explicitly approves Node 2 -> ACTIVE with full scopes unlocked
    r_app = client.post(
        "/api/v2/nodes/approve",
        headers=admin_hdr,
        json={"node_id": node2_id.node_id, "reason": "VERIFIED_NODE_2_WINDOWS"},
    )
    assert r_app.status_code == 200
    app_data = r_app.json()
    assert app_data["state"] == "ACTIVE"
    assert "node:heartbeat" in app_data["authorized_scopes"]
    assert "node:communication" in app_data["authorized_scopes"]

    # 3. Node 1 Admin enqueues a job for Node 2
    r_job = client.post(
        "/api/v2/nodes/jobs",
        headers=admin_hdr,
        json={
            "target_node_id": node2_id.node_id,
            "job_type": "health_ping",
            "payload": {"ping_id": "p-001"},
            "idempotency_key": "idem-node2-ping-001",
        },
    )
    assert r_job.status_code == 200
    job_id = r_job.json()["job_id"]
    assert r_job.json()["status"] == "QUEUED"

    # 4. Node 2 heartbeats -> leases the queued job -> submits signed ack automatically
    hb = adapter.send_heartbeat_and_poll_jobs(
        job_handler=lambda job: {"ok": True, "pong": job["payload"].get("ping_id")},
    )
    assert hb["state"] == "ACTIVE"
    assert hb["acked_jobs"] == [job_id]

    # 5. Control Plane & Node 2 can inspect ACKED job status
    r_get = client.get(f"/api/v2/nodes/jobs/{job_id}", headers=admin_hdr)
    assert r_get.status_code == 200
    assert r_get.json()["status"] == "ACKED"
    assert r_get.json()["result"]["pong"] == "p-001"

    # 6. Stale heartbeat + expired lease reaper
    r_job2 = client.post(
        "/api/v2/nodes/jobs",
        headers=admin_hdr,
        json={"target_node_id": node2_id.node_id, "job_type": "health_ping", "payload": {}},
    )
    job2_id = r_job2.json()["job_id"]
    adapter.send_heartbeat_and_poll_jobs()  # leases job2 without acking

    # Backdate heartbeat and job2 lease to trigger reaper deterministically
    old_ts = time.time() - 600.0
    with store.transaction() as conn:
        conn.execute("UPDATE gune_enrollments SET last_heartbeat_epoch = ? WHERE node_id = ?", (old_ts, node2_id.node_id))
        conn.execute("UPDATE gune_serverless_jobs SET leased_until_epoch = ? WHERE job_id = ?", (old_ts, job2_id))

    r_sweep = client.post(
        "/api/v2/nodes/maintenance/sweep-stale",
        headers=admin_hdr,
        json={"heartbeat_timeout_sec": 180.0},
    )
    assert r_sweep.status_code == 200
    sw = r_sweep.json()
    assert node2_id.node_id in sw["degraded_nodes"]
    assert job2_id in sw["requeued_jobs"]

    r_j2 = client.get(f"/api/v2/nodes/jobs/{job2_id}", headers=admin_hdr)
    assert r_j2.json()["status"] == "QUEUED"
