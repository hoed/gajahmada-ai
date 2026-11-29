"""
BATCH 7 Acceptance Tests — Observatory Dataset Telemetry, HF_TOKEN Redaction,
Vercel Serverless Guard, and Gate B Evidence (`test_hf_dataset_batch7_observatory_gates.py`).

Verifies:
1. Discovered datasets are NEVER displayed as ready or consumed in training; prepared tokens
   are strictly separated from `actually_consumed_in_training_tokens`; `manifest_path` is RBAC-gated.
2. `HF_TOKEN` is NEVER leaked in `/api/v2/observatory/datasets`, `/api/v2/observatory/learning`,
   or `/api/v2/platform/bumblecore` responses even when set in server environment.
3. Simulated `VERCEL=1` mode transparently falls back to `/tmp/hf_dataset_registry.db`
   (`EPHEMERAL_VERCEL_TMP`), `requirements.txt` stays free of heavy ML binaries, and
   `vercel.json` bundles `configs/bumblecore_dataset_mix.yaml`.
4. Gate B (`verify_training_pipeline_evidence`) dynamically verifies the Hugging Face
   dataset governance & mixer pipeline and SFT weight-init guard.
"""
from __future__ import annotations

import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.gnnm.bumblecore.gate_evidence import verify_training_pipeline_evidence
from gajahmada_ai.gnnm.data.huggingface.dataset_registry import (
    DatasetStatus,
    HuggingFaceDatasetRegistry,
)
from gajahmada_ai.gnnm.data.huggingface.license_validator import ReviewerApprovalEvidence


@pytest.fixture(scope="module")
def client() -> TestClient:
    server.ensure_initialized()
    return TestClient(server.app)


def _admin_headers() -> dict:
    server.ensure_initialized()
    assert server.auth_manager is not None
    return {"x-api-key": server.auth_manager.admin_api_key}


def test_observatory_datasets_epistemic_honesty_and_rbac(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "batch7_hf_registry.db"
    monkeypatch.setenv("GAJAHMADA_HF_REGISTRY_DB", str(db_file))

    reg = HuggingFaceDatasetRegistry()
    assert reg.storage_mode == "PERSISTENT_SQLITE_WAL"

    # 1. Register a DISCOVERED dataset — must NEVER count as ready or used in training
    reg.register_discovered(
        dataset_id="hf-wiki-id-disc",
        repository="wikimedia/wikipedia",
        revision="20231101.id",
        category="indonesian_language",
        languages=["id"],
        raw_license="cc-by-sa-4.0",
    )

    resp1 = client.get("/api/v2/observatory/datasets")
    assert resp1.status_code == 200
    body1 = resp1.json()
    summary1 = body1["summary"]
    assert summary1["registered_total"] == 1
    assert summary1["discovered_only_count"] == 1
    assert summary1["ready_for_training_count"] == 0
    assert summary1["tokens"]["ready_training_tokens"] == 0
    assert summary1["tokens"]["actually_consumed_in_training_tokens"] == 0
    assert summary1["lifecycle_breakdown"] == {
        "discovered": 1,
        "downloaded": 0,
        "processed": 0,
        "approved": 0,
        "actually_consumed_in_training": 0,
    }
    assert body1["datasets"][0]["actually_used_in_training"] is False

    # 2. Promote a second dataset through full governance to READY_FOR_TRAINING (prepared, NOT yet consumed)
    reg.register_discovered(
        dataset_id="hf-code-py-ready",
        repository="bigcode/starcoderdata",
        revision="rev-py-001",
        category="programming",
        languages=["python"],
        raw_license="apache-2.0",
    )
    ev = ReviewerApprovalEvidence(
        dataset_id="hf-code-py-ready",
        repository="bigcode/starcoderdata",
        reviewed_revision="rev-py-001",
        reviewed_license="Apache-2.0",
        reviewer_id="lead-data-gov",
        decision="APPROVED",
        rationale="Verified permissive Apache-2.0 license card",
        attribution_text="Source: https://huggingface.co/datasets/bigcode/starcoderdata (Apache-2.0)",
        commercial_use_intended=True,
    ).seal()
    reg.approve_dataset("hf-code-py-ready", ev)
    reg.update_processing_progress(
        "hf-code-py-ready",
        status=DatasetStatus.DOWNLOADING,
        download_progress=1.0,
    )
    reg.update_processing_progress(
        "hf-code-py-ready",
        status=DatasetStatus.PROCESSING,
        filtering_progress=1.0,
    )
    reg.update_processing_progress(
        "hf-code-py-ready",
        status=DatasetStatus.VALIDATED,
        raw_records=500,
        accepted_records=460,
        rejected_records=40,
        training_tokens=524_288,
        validation_tokens=32_768,
        quality_score=0.942,
        manifest_path="/internal/curated/hf-code-py-ready/dataset_manifest.json",
        content_hash="a" * 64,
        tokenizer_hash="b" * 64,
    )
    reg.mark_ready_for_training("hf-code-py-ready")

    # Anonymous viewer: manifest_path redacted, prepared tokens visible, consumed tokens STILL 0
    resp_anon = client.get("/api/v2/observatory/datasets")
    assert resp_anon.status_code == 200
    anon_json = resp_anon.json()
    assert anon_json["summary"]["ready_for_training_count"] == 1
    assert anon_json["summary"]["tokens"]["ready_training_tokens"] == 524_288
    assert anon_json["summary"]["tokens"]["actually_consumed_in_training_tokens"] == 0
    assert anon_json["summary"]["lifecycle_breakdown"]["actually_consumed_in_training"] == 0
    ready_row_anon = next(d for d in anon_json["datasets"] if d["dataset_id"] == "hf-code-py-ready")
    assert ready_row_anon["manifest_path"] is None
    assert ready_row_anon["actually_used_in_training"] is False

    # Privileged admin viewer: manifest_path visible
    resp_adm = client.get("/api/v2/observatory/datasets", headers=_admin_headers())
    assert resp_adm.status_code == 200
    ready_row_adm = next(d for d in resp_adm.json()["datasets"] if d["dataset_id"] == "hf-code-py-ready")
    assert ready_row_adm["manifest_path"] == "/internal/curated/hf-code-py-ready/dataset_manifest.json"

    # 3. Record real trainer token consumption -> now reflected honestly in consumed metrics
    reg.record_actual_training_consumption("hf-code-py-ready", 65_536)
    resp_after = client.get("/api/v2/observatory/learning")
    assert resp_after.status_code == 200
    hf_sum = resp_after.json()["hf_dataset_summary"]
    assert hf_sum["tokens"]["ready_training_tokens"] == 524_288
    assert hf_sum["tokens"]["actually_consumed_in_training_tokens"] == 65_536
    assert hf_sum["lifecycle_breakdown"]["actually_consumed_in_training"] == 1


def test_observatory_never_exposes_hf_token_secret(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "hf_SUPER_SECRET_NEVER_EXPOSE_TOKEN_999888777"
    monkeypatch.setenv("GAJAHMADA_HF_REGISTRY_DB", str(tmp_path / "secret_check.db"))
    monkeypatch.setenv("HF_TOKEN", secret)

    for url in (
        "/api/v2/observatory/datasets",
        "/api/v2/observatory/learning",
        "/api/v2/platform/bumblecore",
    ):
        r = client.get(url, headers=_admin_headers())
        assert r.status_code == 200
        assert secret not in r.text

    ds_payload = client.get("/api/v2/observatory/datasets").json()
    assert ds_payload["hub_connection"]["authenticated"] is True
    assert "token" not in json.dumps(ds_payload["hub_connection"]).lower()


def test_vercel_serverless_ephemeral_tmp_fallback_and_bundle_hygiene(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GAJAHMADA_HF_REGISTRY_DB", raising=False)
    monkeypatch.setenv("VERCEL", "1")

    reg = HuggingFaceDatasetRegistry()
    assert reg.db_path == "/tmp/hf_dataset_registry.db"
    assert reg.storage_mode == "EPHEMERAL_VERCEL_TMP"

    resp = client.get("/api/v2/observatory/datasets")
    assert resp.status_code == 200
    assert resp.json()["summary"]["storage_mode"] == "EPHEMERAL_VERCEL_TMP"

    repo_root = Path(__file__).resolve().parents[2]
    req_txt = (repo_root / "requirements.txt").read_text(encoding="utf-8").lower()
    for forbidden in ("torch", "datasets", "faiss", "safetensors", "nvidia", "triton"):
        assert forbidden not in req_txt

    vercel_cfg = json.loads((repo_root / "vercel.json").read_text(encoding="utf-8"))
    py_build = next(b for b in vercel_cfg["builds"] if b.get("use") == "@vercel/python")
    include_files = py_build["config"]["includeFiles"]
    assert "configs/bumblecore_300m.yaml" in include_files
    assert "configs/bumblecore_dataset_mix.yaml" in include_files


def test_gate_b_verifies_hf_dataset_pipeline_and_mix_yaml() -> None:
    ev = verify_training_pipeline_evidence()
    assert ev["passed"] is True, f"Gate B failed: {ev['issues']}"
    assert ev["checks"]["hf_dataset_pipeline_available"] is True
    assert ev["checks"]["yaml_token_budget_consistent"] is True
