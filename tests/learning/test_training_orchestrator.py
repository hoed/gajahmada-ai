"""Multi-Compute Training Orchestrator Tests (Leases, Fencing, Sequential Resume)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient

from gajahmada_ai.api.server import app, get_runtime_context
from gajahmada_ai.learning.orchestrator import LeaseFencedError, TrainingOrchestratorService


def test_orchestrator_sequential_colab_to_windows_resume_and_fencing(tmp_path):
    svc = TrainingOrchestratorService(db_path=str(tmp_path / "orch.db"), database_url="")

    colab = svc.register_worker(
        worker_name="colab-t4-01",
        provider_type="colab",
        gpu_name="Tesla T4",
        vram_gb=15.6,
        precision_support="bf16",
    )
    win11 = svc.register_worker(
        worker_name="win11-rtx-01",
        provider_type="local_windows",
        gpu_name="NVIDIA RTX 4070",
        vram_gb=12.0,
        precision_support="bf16",
    )
    assert colab["worker_token"].startswith("gm_wrk_")
    assert svc.authenticate_worker(colab["worker_id"], colab["worker_token"])["worker_name"] == "colab-t4-01"

    job = svc.create_job(
        model_profile="gnnm-opticore-1b",
        target_repo_id="Hoedhud/GNNM_opticore_1b",
        target_tokens=50_000_000,
        checkpoint_interval=20,
    )
    assert job["status"] == "QUEUED"

    # 1. Colab claims job (fencing_token = 1)
    claim1 = svc.claim_next_job(colab["worker_id"], model_profile="gnnm-opticore-1b")
    assert claim1 is not None
    fence1 = claim1["lease"]["fencing_token"]
    assert fence1 == 1

    # Colab records checkpoint at step 20 and pauses cleanly
    svc.record_checkpoint_and_metrics(
        colab["worker_id"],
        job["job_id"],
        fencing_token=fence1,
        step=20,
        tokens_seen=655_360,
        train_loss=3.42,
        val_loss=3.51,
        checkpoint_ref="Hoedhud/GNNM_opticore_1b@step20",
        checkpoint_sha256="sha256_step20",
    )
    paused = svc.finish_worker_session(
        colab["worker_id"], job["job_id"], fencing_token=fence1, outcome="PAUSED_CHECKPOINTED"
    )
    assert paused["status"] == "PAUSED_CHECKPOINTED"
    assert paused["current_step"] == 20

    # 2. Windows 11 claims and resumes from step 20 (fencing_token = 2)
    claim2 = svc.claim_next_job(win11["worker_id"], model_profile="gnnm-opticore-1b")
    assert claim2 is not None
    fence2 = claim2["lease"]["fencing_token"]
    assert fence2 == 2
    assert claim2["resume_from"]["step"] == 20
    assert claim2["resume_from"]["checkpoint_sha256"] == "sha256_step20"

    # 3. Stale Colab worker with fence1 MUST be fenced
    try:
        svc.record_checkpoint_and_metrics(
            colab["worker_id"],
            job["job_id"],
            fencing_token=fence1,
            step=21,
            tokens_seen=700_000,
        )
        raise AssertionError("Expected LeaseFencedError for stale fencing_token")
    except LeaseFencedError:
        pass


def test_orchestrator_expired_lease_reaper(tmp_path):
    svc = TrainingOrchestratorService(db_path=str(tmp_path / "orch_reap.db"), database_url="")
    w1 = svc.register_worker(worker_name="colab-01", provider_type="colab")
    job = svc.create_job(model_profile="gnnm-opticore-1b")
    claim = svc.claim_next_job(w1["worker_id"])
    assert claim is not None
    svc.record_checkpoint_and_metrics(
        w1["worker_id"],
        job["job_id"],
        fencing_token=claim["lease"]["fencing_token"],
        step=10,
        tokens_seen=327_680,
    )
    future_iso = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
    reaped = svc.reap_expired_leases(now_iso=future_iso)
    assert reaped == 1
    refreshed = svc.get_job(job["job_id"])
    assert refreshed["status"] == "PAUSED_CHECKPOINTED"


def test_orchestrator_api_routes_rbac_and_worker_flow():
    client = TestClient(app)
    rt = get_runtime_context()
    admin_key = rt["auth"].admin_api_key

    # Unauthenticated admin route must fail (403)
    assert client.get("/api/v2/admin/training/overview").status_code == 403

    r_wrk = client.post(
        "/api/v2/admin/training/workers",
        headers={"X-API-Key": admin_key},
        json={"worker_name": "api-test-colab", "provider_type": "colab", "gpu_name": "T4", "vram_gb": 15.6},
    )
    assert r_wrk.status_code == 200
    wrk = r_wrk.json()

    r_job = client.post(
        "/api/v2/admin/training/jobs",
        headers={"X-API-Key": admin_key},
        json={"model_profile": "gnnm-opticore-1b", "target_tokens": 50000000},
    )
    assert r_job.status_code == 200
    job = r_job.json()

    r_claim = client.post(
        f"/api/v2/training/workers/{wrk['worker_id']}/claim",
        headers={"Authorization": f"Bearer {wrk['worker_token']}"},
        json={"model_profile": "gnnm-opticore-1b"},
    )
    assert r_claim.status_code == 200
    claim_data = r_claim.json()
    assert claim_data["claimed"] is True
    assert claim_data["assignment"]["job"]["job_id"] == job["job_id"]
