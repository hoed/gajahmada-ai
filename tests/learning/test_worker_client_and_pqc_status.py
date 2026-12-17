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
