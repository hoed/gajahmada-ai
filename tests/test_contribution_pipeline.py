"""
Tests for Federated Contribution Protocol:
  - ContributionStorage (SQLite WAL queue + atomic status transitions)
  - ContributionVerifier (6-gate verification & rejection scenarios)
  - run_contribution_pipeline (with mocked HF push + signed blockchain ledger)
  - FastAPI `/api/v2/model/*` endpoints via TestClient
  - CLI `scripts/contribute_checkpoint.py` (`validate_checkpoint_local`)
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import struct
from typing import Any, Dict, Tuple

from fastapi.testclient import TestClient
import pytest

from gajahmada_ai.api import server
from gajahmada_ai.api.contribution_routes import configure_contribution_routes
from gajahmada_ai.blockchain.chain import AIBlockchain
from gajahmada_ai.gnnm.contribution import (
    ContributionConfig,
    ContributionStatus,
    ContributionStorage,
    ContributionVerifier,
    EXPECTED_300M_PARAMS,
    run_contribution_pipeline,
)
from gajahmada_ai.gnnm.contribution.verifier import _expected_300m_tensor_shapes
from gajahmada_ai.security.crypto import NodeIdentity
from scripts.contribute_checkpoint import validate_checkpoint_local


def _write_synthetic_safetensors(path: str, shapes: Dict[str, Tuple[int, ...]]) -> str:
    """Write a valid zero-byte-payload safetensors file header for fast structural tests."""
    header: Dict[str, Any] = {}
    offset = 0
    for name in sorted(shapes):
        shape = list(shapes[name])
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset]}
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw_header)))
        f.write(raw_header)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def _valid_300m_config() -> Dict[str, Any]:
    return {
        "name": "GNNM-BumbleCore-300M",
        "family": "BUMBLECORE",
        "architecture_type": "dense",
        "vocab_size": 32000,
        "d_model": 1024,
        "n_layers": 24,
        "n_heads": 16,
        "n_kv_heads": 4,
        "d_ff": 2816,
        "max_seq_len": 2048,
        "tie_embeddings": True,
        "lr": 2e-4,
    }


def _make_checkpoint_fixture(tmp_path, *, shapes: Dict[str, Tuple[int, ...]] | None = None, step: int = 900, val_loss: float = 5.40) -> tuple[str, str]:
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    use_shapes = shapes if shapes is not None else _expected_300m_tensor_shapes()
    sha = _write_synthetic_safetensors(str(ckpt_dir / "model.safetensors"), use_shapes)
    (ckpt_dir / "checkpoint.json").write_text(
        json.dumps({
            "global_step": step,
            "val_loss": val_loss,
            "tokens_processed": 50_000_000,
            "training_config": _valid_300m_config(),
        }),
        encoding="utf-8",
    )
    return str(ckpt_dir), sha


def test_verifier_passes_all_six_gates(tmp_path):
    ckpt_dir, sha = _make_checkpoint_fixture(tmp_path, step=900, val_loss=5.40)
    cfg = ContributionConfig(
        enabled=True,
        db_path=str(tmp_path / "q.db"),
        staging_dir=str(tmp_path / "staging"),
        canonical_config_path="./configs/bumblecore_300m.yaml",
    )
    storage = ContributionStorage(cfg.db_path)
    rec = storage.create(
        hf_username="alice",
        global_step=900,
        val_loss=5.40,
        tokens_processed=50_000_000,
        sha256=sha,
        parameter_count=EXPECTED_300M_PARAMS,
        training_config=_valid_300m_config(),
    )
    verifier = ContributionVerifier(
        storage=storage,
        config=cfg,
        hf_stats_fetcher=lambda _repo: {"global_step": 760, "val_loss": 5.90179},
    )
    res = verifier.verify_all(rec["contribution_id"], checkpoint_dir=ckpt_dir)
    assert res.passed is True, res.rejection_reason
    assert all(g["passed"] for g in res.gates.values())


def test_verifier_rejection_scenarios(tmp_path):
    cfg = ContributionConfig(
        enabled=True,
        db_path=str(tmp_path / "q.db"),
        staging_dir=str(tmp_path / "staging"),
        canonical_config_path="./configs/bumblecore_300m.yaml",
    )
    storage = ContributionStorage(cfg.db_path)
    verifier = ContributionVerifier(
        storage=storage,
        config=cfg,
        hf_stats_fetcher=lambda _repo: {"global_step": 760, "val_loss": 5.90179},
    )

    # 1. Worse val_loss (>= 5.90179)
    ckpt1, sha1 = _make_checkpoint_fixture(tmp_path / "c1", step=900, val_loss=6.20)
    r1 = storage.create(
        hf_username="bob",
        global_step=900,
        val_loss=6.20,
        tokens_processed=50_000_000,
        sha256=sha1,
        parameter_count=EXPECTED_300M_PARAMS,
        training_config=_valid_300m_config(),
    )
    v1 = verifier.verify_all(r1["contribution_id"], checkpoint_dir=ckpt1)
    assert v1.passed is False and v1.gates["loss_improvement"]["passed"] is False

    # 2. Smaller global_step (<= 760)
    ckpt2, sha2 = _make_checkpoint_fixture(tmp_path / "c2", step=700, val_loss=5.10)
    r2 = storage.create(
        hf_username="bob",
        global_step=700,
        val_loss=5.10,
        tokens_processed=50_000_000,
        sha256=sha2,
        parameter_count=EXPECTED_300M_PARAMS,
        training_config=_valid_300m_config(),
    )
    v2 = verifier.verify_all(r2["contribution_id"], checkpoint_dir=ckpt2)
    assert v2.passed is False and v2.gates["step_improvement"]["passed"] is False

    # 3. Wrong parameter count / missing layer tensor
    bad_shapes = _expected_300m_tensor_shapes()
    del bad_shapes["layers.23.ffn.w_down.weight"]
    ckpt3, sha3 = _make_checkpoint_fixture(tmp_path / "c3", shapes=bad_shapes, step=900, val_loss=5.10)
    r3 = storage.create(
        hf_username="bob",
        global_step=900,
        val_loss=5.10,
        tokens_processed=50_000_000,
        sha256=sha3,
        parameter_count=EXPECTED_300M_PARAMS,
        training_config=_valid_300m_config(),
    )
    v3 = verifier.verify_all(r3["contribution_id"], checkpoint_dir=ckpt3)
    assert v3.passed is False
    assert v3.gates["parameter_count"]["passed"] is False
    assert v3.gates["safetensors_parity"]["passed"] is False

    # 4. Architecture tampering in training_config
    bad_cfg = _valid_300m_config()
    bad_cfg["d_model"] = 512
    assert verifier.verify_training_provenance(bad_cfg)["passed"] is False


def test_full_pipeline_with_mock_hf_push_and_ledger(tmp_path):
    ckpt_dir, sha = _make_checkpoint_fixture(tmp_path, step=920, val_loss=5.25)
    cfg = ContributionConfig(
        enabled=True,
        db_path=str(tmp_path / "q.db"),
        staging_dir=str(tmp_path / "staging"),
        canonical_config_path="./configs/bumblecore_300m.yaml",
    )
    storage = ContributionStorage(cfg.db_path)
    rec = storage.create(
        hf_username="alice",
        global_step=920,
        val_loss=5.25,
        tokens_processed=52_000_000,
        sha256=sha,
        parameter_count=EXPECTED_300M_PARAMS,
        training_config=_valid_300m_config(),
        upload_token="tok-abc-1234567890",
    )
    assert storage.set_upload(rec["contribution_id"], ckpt_dir) is True

    verifier = ContributionVerifier(
        storage=storage,
        config=cfg,
        hf_stats_fetcher=lambda _repo: {"global_step": 760, "val_loss": 5.90179},
    )
    ledger = AIBlockchain(storage_path=str(tmp_path / "ledger.json"))
    ident = NodeIdentity(key_path=None)

    push_calls = []

    def _mock_push(**kwargs):
        push_calls.append(kwargs)
        return {"status": "PUSHED", "commit_sha": "deadbeef1234"}

    out = asyncio.run(
        run_contribution_pipeline(
            rec["contribution_id"],
            storage=storage,
            verifier=verifier,
            config=cfg,
            hf_uploader=_mock_push,
            ledger=ledger,
            identity=ident,
        )
    )
    assert out["status"] == ContributionStatus.PUSHED_TO_HF.value
    assert out["hf_push_commit_sha"] == "deadbeef1234"
    assert len(push_calls) == 1
    assert len(ledger.chain) == 2
    assert ledger.is_chain_valid() is True

    final_rec = storage.get(rec["contribution_id"])
    assert final_rec["status"] == ContributionStatus.PUSHED_TO_HF.value
    assert final_rec["hf_push_commit_sha"] == "deadbeef1234"


def test_api_contribute_upload_status_and_admin_list(tmp_path):
    server.ensure_initialized()
    ckpt_dir, sha = _make_checkpoint_fixture(tmp_path, step=950, val_loss=5.12)

    cfg = ContributionConfig(
        enabled=True,
        db_path=str(tmp_path / "api_q.db"),
        staging_dir=str(tmp_path / "api_staging"),
        canonical_config_path="./configs/bumblecore_300m.yaml",
    )
    storage = ContributionStorage(cfg.db_path)
    configure_contribution_routes(
        storage=storage,
        config=cfg,
        hf_token_verifier=lambda tok, _repo: {"valid": True, "username": "alice", "role": "write"},
        hf_stats_fetcher=lambda _repo: {"global_step": 760, "val_loss": 5.90179},
        hf_uploader=lambda **kwargs: {"status": "PUSHED", "commit_sha": "cafebabe5678"},
    )

    client = TestClient(server.app)
    resp = client.post(
        "/api/v2/model/contribute",
        headers={"X-API-Key": "hf_mock_write_token"},
        json={
            "global_step": 950,
            "val_loss": 5.12,
            "tokens_processed": 55_000_000,
            "sha256_model": sha,
            "parameter_count": EXPECTED_300M_PARAMS,
            "training_config": _valid_300m_config(),
            "contributor_hf_username": "alice",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    cid = body["contribution_id"]
    assert body["status"] == "PENDING"
    assert "/upload?token=" in body["upload_url"]

    # Upload weights to returned URL (path relative to testclient)
    up_path = body["upload_url"].split("testserver", 1)[1]
    with open(os.path.join(ckpt_dir, "model.safetensors"), "rb") as f:
        up_resp = client.put(up_path, headers={"X-API-Key": "hf_mock_write_token"}, content=f.read())
    assert up_resp.status_code == 200, up_resp.text

    # BackgroundTasks runs inline in TestClient before returning
    st_resp = client.get(f"/api/v2/model/contribute/{cid}/status")
    assert st_resp.status_code == 200, st_resp.text
    assert st_resp.json()["status"] == "PUSHED_TO_HF"
    assert st_resp.json()["hf_push_commit_sha"] == "cafebabe5678"

    # Admin-only list endpoint
    unauth = client.get("/api/v2/model/contributions")
    assert unauth.status_code == 401

    admin_list = client.get(
        "/api/v2/model/contributions",
        headers={"X-API-Key": server.auth_manager.admin_api_key},
    )
    assert admin_list.status_code == 200
    assert admin_list.json()["total"] == 1
    assert admin_list.json()["items"][0]["contribution_id"] == cid


def test_cli_validate_checkpoint_local(tmp_path):
    ckpt_dir, sha = _make_checkpoint_fixture(tmp_path, step=880, val_loss=5.55)
    meta = validate_checkpoint_local(ckpt_dir)
    assert meta["sha256_model"] == sha
    assert meta["parameter_count"] == EXPECTED_300M_PARAMS
    assert meta["global_step"] == 880
    assert meta["parity_verified"] is True
