"""Tests for OrchestratorWorkerClient + Signed Checkpoint Manifests + GDPACS GQSA Status."""
from __future__ import annotations

import json
from fastapi.testclient import TestClient

from gajahmada_ai.api.server import app, get_runtime_context
from gajahmada_ai.learning.worker_client import OrchestratorWorkerClient
from gajahmada_ai.security.gdpacs.pqc import verify_artifact_manifest


def test_worker_client_end_to_end_with_signed_checkpoint_manifest():
    client = TestClient(app)
    rt = get_runtime_context()
    admin_key = rt["auth"].admin_api_key

    # 1. Admin registers worker & creates OptiCore-1B job
    wrk = client.post(
        "/api/v2/admin/training/workers",
        headers={"X-API-Key": admin_key},
        json={"worker_name": "colab-worker-e2e", "provider_type": "colab", "gpu_name": "Tesla T4", "vram_gb": 15.6},
    ).json()
    job = client.post(
        "/api/v2/admin/training/jobs",
        headers={"X-API-Key": admin_key},
        json={"model_profile": "gnnm-opticore-1b", "target_tokens": 50000000},
    ).json()

    # 2. Worker client uses TestClient as its HTTP transport
    wc = OrchestratorWorkerClient(
        base_url="",
        worker_id=wrk["worker_id"],
        worker_token=wrk["worker_token"],
        http_client=client,
    )
    assignment = wc.claim_job(model_profile="gnnm-opticore-1b")
    assert assignment is not None
    assert assignment["job"]["job_id"] == job["job_id"]

    hb = wc.heartbeat()
    assert hb["ok"] is True

    ckpt_res = wc.report_checkpoint(
        step=20,
        tokens_seen=655_360,
        train_loss=3.21,
        val_loss=3.35,
        lr=1.4e-4,
        tokens_per_sec=1200.5,
        peak_vram_gb=11.4,
        checkpoint_ref="Hoedhud/GNNM_opticore_1b@step_20",
        checkpoint_sha256="deadbeef1234",
    )
    assert ckpt_res["step"] == 20

    finished = wc.finish(outcome="PAUSED_CHECKPOINTED")
    assert finished["status"] == "PAUSED_CHECKPOINTED"

    # Re-claim and mark COMPLETED so shared DB remains clean for subsequent tests
    reclaimed = wc.claim_job(model_profile="gnnm-opticore-1b")
    assert reclaimed is not None
    assert reclaimed["resume_from"]["step"] == 20
    completed = wc.finish(outcome="COMPLETED")
    assert completed["status"] == "COMPLETED"

    # 3. Verify signed checkpoint manifest stored in Control Plane
    metrics_resp = client.get(
        f"/api/v2/admin/training/jobs/{job['job_id']}/metrics",
        headers={"X-API-Key": admin_key},
    )
    assert metrics_resp.status_code == 200
    metrics = metrics_resp.json()["metrics"]
    assert len(metrics) == 1
    manifest = json.loads(metrics[0]["checkpoint_manifest_json"])
    ok, reason = verify_artifact_manifest(manifest)
    assert ok is True
    assert reason == "VERIFIED"
    assert manifest["payload"]["checkpoint_sha256"] == "deadbeef1234"


def test_gdpacs_status_exposes_honest_gqsa_pqc_status():
    rt = get_runtime_context()
    summary = rt["gdpacs_service"].status_summary()
    assert "gqsa_pqc" in summary
    assert summary["gqsa_pqc"]["quantum_safe_claim"] is False
    assert summary["pqc_readiness"] == "INTERFACE_READY_NOT_QUANTUM_SAFE"


def test_admin_worker_revoke_job_cancel_and_manifest_verify_endpoint():
    client = TestClient(app)
    rt = get_runtime_context()
    admin_key = rt["auth"].admin_api_key

    wrk = client.post(
        "/api/v2/admin/training/workers",
        headers={"X-API-Key": admin_key},
        json={"worker_name": "win11-revoke-test", "provider_type": "local_windows"},
    ).json()
    job = client.post(
        "/api/v2/admin/training/jobs",
        headers={"X-API-Key": admin_key},
        json={"model_profile": "gnnm-opticore-1b"},
    ).json()

    # Worker claims job
    wc = OrchestratorWorkerClient(
        base_url="",
        worker_id=wrk["worker_id"],
        worker_token=wrk["worker_token"],
        http_client=client,
    )
    assert wc.claim_job(model_profile="gnnm-opticore-1b") is not None

    # Admin revokes worker -> worker token rejected (403) and job returned to QUEUED
    rev = client.post(
        f"/api/v2/admin/training/workers/{wrk['worker_id']}/revoke",
        headers={"X-API-Key": admin_key},
    )
    assert rev.status_code == 200
    assert rev.json()["status"] == "REVOKED"
    assert rev.json()["fenced_leases"] >= 1

    hb_after = client.post(
        f"/api/v2/training/workers/{wrk['worker_id']}/heartbeat",
        headers={"Authorization": f"Bearer {wrk['worker_token']}"},
        json={"job_id": job["job_id"], "fencing_token": 1},
    )
    assert hb_after.status_code == 403

    # Admin cancels job
    canc = client.post(
        f"/api/v2/admin/training/jobs/{job['job_id']}/cancel",
        headers={"X-API-Key": admin_key},
    )
    assert canc.status_code == 200
    assert canc.json()["status"] == "CANCELLED"

    # Admin verifies a signed manifest via API
    from gajahmada_ai.security.crypto import NodeIdentity
    from gajahmada_ai.security.gdpacs.pqc import sign_artifact_manifest

    signer = NodeIdentity(key_path=None)
    signed = sign_artifact_manifest({"step": 100, "model": "gnnm-opticore-1b"}, signer, artifact_type="checkpoint")
    ver_ok = client.post(
        "/api/v2/admin/training/manifests/verify",
        headers={"X-API-Key": admin_key},
        json={"signed_manifest": signed, "min_key_version": 1},
    )
    assert ver_ok.status_code == 200
    assert ver_ok.json()["verified"] is True
    assert ver_ok.json()["gqsa_pqc"]["quantum_safe_claim"] is False

    ver_revoked = client.post(
        "/api/v2/admin/training/manifests/verify",
        headers={"X-API-Key": admin_key},
        json={"signed_manifest": signed, "revoked_key_ids": [signer.node_id]},
    )
    assert ver_revoked.status_code == 200
    assert ver_revoked.json()["verified"] is False
