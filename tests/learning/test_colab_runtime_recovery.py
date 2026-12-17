"""Colab Runtime Disconnect Recovery & Worker Observability Tests."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from fastapi.testclient import TestClient

from gajahmada_ai.api.server import app, get_runtime_context
from gajahmada_ai.learning.orchestrator import LeaseFencedError, TrainingOrchestratorService
from gajahmada_ai.learning.worker_client import OrchestratorWorkerClient
from gajahmada_ai.security.gdpacs.pqc import verify_artifact_manifest


def test_colab_runtime_disconnect_recovery_and_worker_observability(tmp_path):
    svc = TrainingOrchestratorService(db_path=str(tmp_path / "colab_rec.db"), database_url="")
    colab_1 = svc.register_worker(
        worker_name="colab-session-1",
        provider_type="colab",
        gpu_name="Tesla T4",
        vram_gb=15.6,
    )
    colab_2 = svc.register_worker(
        worker_name="colab-session-2",
        provider_type="colab",
        gpu_name="Tesla T4",
        vram_gb=15.6,
    )
    job = svc.create_job(
        model_profile="gnnm-opticore-1b",
        target_repo_id="Hoedhud/GNNM_opticore_1b",
        target_tokens=50_000_000,
    )

    # 1. Colab Session 1 claims job, sends GPU telemetry heartbeat, saves step 20 checkpoint
    c1 = svc.claim_next_job(colab_1["worker_id"], model_profile="gnnm-opticore-1b", lease_ttl_seconds=60)
    assert c1 is not None
    fence1 = c1["lease"]["fencing_token"]
    svc.heartbeat(
        colab_1["worker_id"],
        job["job_id"],
        fencing_token=fence1,
        lease_ttl_seconds=60,
        telemetry={"gpu_temp_c": 68, "vram_used_gb": 11.8, "tokens_per_sec": 1340.0, "step": 15},
    )
    svc.record_checkpoint_and_metrics(
        colab_1["worker_id"],
        job["job_id"],
        fencing_token=fence1,
        step=20,
        tokens_seen=655_360,
        train_loss=3.35,
        val_loss=3.44,
        checkpoint_ref="Hoedhud/GNNM_opticore_1b@step_20",
        checkpoint_sha256="colab_step20_sha256",
    )

    obs = svc.get_worker_observability(colab_1["worker_id"])
    assert obs["telemetry"]["gpu_temp_c"] == 68
    assert obs["active_lease"]["fencing_token"] == fence1
    assert len(obs["recent_metrics"]) == 1

    # 2. Simulate Colab Session 1 sudden disconnect (NO finish() call) -> lease expires
    future_iso = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
    reaped = svc.reap_expired_leases(now_iso=future_iso)
    assert reaped == 1
    assert svc.get_job(job["job_id"])["status"] == "PAUSED_CHECKPOINTED"

    # 3. Colab Session 2 (new runtime) claims & automatically resumes from step 20
    c2 = svc.claim_next_job(colab_2["worker_id"], model_profile="gnnm-opticore-1b")
    assert c2 is not None
    assert c2["lease"]["fencing_token"] == 2
    assert c2["resume_from"]["step"] == 20
    assert c2["resume_from"]["tokens_seen"] == 655_360
    assert c2["resume_from"]["checkpoint_sha256"] == "colab_step20_sha256"

    # 4. Zombie Colab Session 1 with fence1 is fenced out
    try:
        svc.record_checkpoint_and_metrics(
            colab_1["worker_id"],
            job["job_id"],
            fencing_token=fence1,
            step=21,
            tokens_seen=688_128,
        )
        raise AssertionError("Zombie Colab session should be fenced")
    except LeaseFencedError:
        pass


def test_worker_observability_api_and_signed_resume_flow():
    client = TestClient(app)
    rt = get_runtime_context()
    admin_key = rt["auth"].admin_api_key

    wrk = client.post(
        "/api/v2/admin/training/workers",
        headers={"X-API-Key": admin_key},
        json={"worker_name": "colab-obs-api", "provider_type": "colab", "gpu_name": "T4", "vram_gb": 15.6},
    ).json()
    job = client.post(
        "/api/v2/admin/training/jobs",
        headers={"X-API-Key": admin_key},
        json={"model_profile": "gnnm-opticore-1b"},
    ).json()

    wc = OrchestratorWorkerClient(
        base_url="",
        worker_id=wrk["worker_id"],
        worker_token=wrk["worker_token"],
        http_client=client,
    )
    assert wc.claim_job(model_profile="gnnm-opticore-1b") is not None
    wc.heartbeat(telemetry={"gpu_temp_c": 71, "vram_used_gb": 12.1})
    wc.report_checkpoint(
        step=20,
        tokens_seen=655_360,
        train_loss=3.29,
        checkpoint_sha256="sha_obs_20",
    )

    obs_resp = client.get(
        f"/api/v2/admin/training/workers/{wrk['worker_id']}/observability",
        headers={"X-API-Key": admin_key},
    )
    assert obs_resp.status_code == 200
    obs = obs_resp.json()
    assert obs["telemetry"]["gpu_temp_c"] == 71
    assert obs["stale_warning"] is False
    assert len(obs["recent_metrics"]) == 1

    # Verify manifest from recent_metrics
    manifest = json.loads(obs["recent_metrics"][0]["checkpoint_manifest_json"])
    ok, _ = verify_artifact_manifest(manifest)
    assert ok is True

    # Clean up job state for shared DB
    wc.finish(outcome="COMPLETED")
