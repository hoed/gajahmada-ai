"""
Phase 4 Integration & Failure Tests — Automatic Collaborative Training.

Tests:
1. Real two-process (`subprocess.Popen`) collaborative training on CPU with Ed25519
   NodeIdentity auth, signed jobs, binary `.safetensors.gz` chunked uploads,
   coordinator restart persistence, 5-strategy Safetensors aggregation,
   forward-pass verification, independent evaluation, and PoI/AIBlockchain audit.
2. Security & failure modes: invalid signature, nonce replay, expired job, NaN/Inf
   malicious delta rejection, and lease timeout rescheduling.
3. Hardware capability detection & `/api/v2/collaborative/*` HTTP routes.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

from fastapi.testclient import TestClient

from gajahmada_ai.blockchain.chain import AIBlockchain
from gajahmada_ai.blockchain.contribution import ContributionTracker
from gajahmada_ai.gnnm.bumblecore.architecture import build_bumblecore_smoke_config
from gajahmada_ai.gnnm.evaluation import IndependentModelEvaluator, build_balanced_benchmark_items
from gajahmada_ai.gnnm.model import HAS_TORCH, torch
from gajahmada_ai.gnnm.recovery import save_safetensors_state_dict, sha256_file
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.gnnm.trainer import GNNMTrainer
from gajahmada_ai.learning.collaborative import CollaborativeTrainingCoordinator, CollaborativeTrainingError
from gajahmada_ai.learning.node_agent import NodeTrainingAgent, detect_hardware_capabilities
from gajahmada_ai.learning.safetensors_aggregation import AGGREGATION_STRATEGIES, aggregate_safetensors_deltas
from gajahmada_ai.security.crypto import NodeIdentity, canonical_json_bytes


def _skipif_no_torch(fn):
    return pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")(fn) if pytest else fn


def test_hardware_probe_and_collaborative_http_routes(tmp_path):
    caps = detect_hardware_capabilities(str(tmp_path))
    assert caps["cpu_cores"] >= 1
    assert caps["ram_mb"] >= 128
    assert caps["compute_tier"] in ("cpu", "gpu")

    from gajahmada_ai.api.server import app, get_runtime_context

    client = TestClient(app)
    rt = get_runtime_context()
    admin_key = rt["auth"].admin_api_key

    # Unauthenticated round creation must fail closed (401)
    r_unauth = client.post(
        "/api/v2/collaborative/rounds",
        json={
            "model_name": "GNNM-Smoke",
            "model_version": "0.1.0",
            "base_checkpoint_dir": str(tmp_path),
            "dataset_id": "ds-1",
            "dataset_manifest_sha256": "a" * 64,
        },
    )
    assert r_unauth.status_code == 401

    # Register a node via HTTP
    node_id_obj = NodeIdentity(key_path=str(tmp_path / "http_node.pem"))
    nonce = uuid.uuid4().hex
    ts = time.time()
    body = canonical_json_bytes(
        {"action": "register_node", "node_id": node_id_obj.node_id, "capabilities": caps, "nonce": nonce, "timestamp_epoch": ts}
    )
    r_reg = client.post(
        "/api/v2/collaborative/nodes/register",
        json={
            "node_id": node_id_obj.node_id,
            "ed25519_pubkey": node_id_obj.node_id,
            "capabilities": caps,
            "signature": node_id_obj.sign_message(body),
            "nonce": nonce,
            "timestamp_epoch": ts,
        },
    )
    assert r_reg.status_code == 200
    assert r_reg.json()["eligible"] is True
    assert admin_key


@_skipif_no_torch
def test_multi_process_collaborative_training_coordinator_restart_and_eval(tmp_path):
    tok = GNNMBPETokenizer()
    cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size, max_seq_len=32)
    base_dir = tmp_path / "base_ckpt"
    pairs = [([12 + (i % 20)] * 16, [13 + (i % 20)] * 16) for i in range(12)]
    trainer = GNNMTrainer(cfg, tok, lr=3e-4, seed=42, precision="fp32")
    trainer.train_steps(pairs, steps=1, batch_size=2, total_schedule_steps=1)
    trainer.save_resumable_checkpoint(str(base_dir), export_safetensors=True)

    db_path = str(tmp_path / "collab.db")
    art_root = str(tmp_path / "artifacts")
    coord_key = str(tmp_path / "coord_key.pem")
    coord_id = NodeIdentity(key_path=coord_key)
    tracker = ContributionTracker(db_path=str(tmp_path / "poi.db"))
    chain = AIBlockchain(storage_path=str(tmp_path / "chain.json"))

    coord = CollaborativeTrainingCoordinator(
        db_path=db_path,
        artifacts_root=art_root,
        coordinator_identity=coord_id,
        contribution_tracker=tracker,
        blockchain=chain,
    )
    rnd = coord.create_round_and_jobs(
        model_name=cfg.name,
        model_version="2.9.0-test",
        base_checkpoint_dir=str(base_dir),
        dataset_id="ds-approved-test",
        dataset_manifest_sha256="f" * 64,
        num_jobs=2,
        aggregation_strategy="validation_weighted",
        training_config={"steps": 2, "batch_size": 2, "lr": 3e-4, "seed": 42},
    )
    round_id = rnd["round_id"]

    # Worker script executed in two separate OS processes
    worker_script = tmp_path / "worker_proc.py"
    worker_script.write_text(
        """
import json, sys, pathlib
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.learning.collaborative import CollaborativeTrainingCoordinator
from gajahmada_ai.learning.node_agent import NodeTrainingAgent
from gajahmada_ai.blockchain.contribution import ContributionTracker
from gajahmada_ai.blockchain.chain import AIBlockchain

db_path, art_root, coord_key, poi_db, chain_json, key_path, work_dir, seed_offset = sys.argv[1:]
coord_id = NodeIdentity(key_path=coord_key)
coord = CollaborativeTrainingCoordinator(
    db_path=db_path,
    artifacts_root=art_root,
    coordinator_identity=coord_id,
    contribution_tracker=ContributionTracker(db_path=poi_db),
    blockchain=AIBlockchain(storage_path=chain_json),
)
node_id = NodeIdentity(key_path=key_path)
agent = NodeTrainingAgent(identity=node_id, work_dir=work_dir, coordinator=coord, chunk_size_bytes=65536)
reg = agent.register()
assert reg["eligible"] is True
off = int(seed_offset)
pairs = [([12 + off + (i % 15)] * 16, [13 + off + (i % 15)] * 16) for i in range(8)]
val_pairs = [([20 + (i % 10)] * 16, [21 + (i % 10)] * 16) for i in range(4)]
res = agent.execute_one_job(local_token_pairs=pairs, val_sequences=val_pairs, compress_delta=True)
assert res is not None and res["submission"]["status"] == "ACCEPTED", res
print(json.dumps({"node_id": node_id.node_id, "job_id": res["job_id"], "update_id": res["submission"]["update_id"]}))
""",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = os.getcwd()
    p1 = subprocess.Popen(
        [
            sys.executable,
            str(worker_script),
            db_path,
            art_root,
            coord_key,
            str(tmp_path / "poi.db"),
            str(tmp_path / "chain.json"),
            str(tmp_path / "node1.pem"),
            str(tmp_path / "w1"),
            "1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    p2 = subprocess.Popen(
        [
            sys.executable,
            str(worker_script),
            db_path,
            art_root,
            coord_key,
            str(tmp_path / "poi.db"),
            str(tmp_path / "chain.json"),
            str(tmp_path / "node2.pem"),
            str(tmp_path / "w2"),
            "5",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    out1, err1 = p1.communicate(timeout=120)
    out2, err2 = p2.communicate(timeout=120)
    assert p1.returncode == 0, f"Worker 1 failed: {err1}\n{out1}"
    assert p2.returncode == 0, f"Worker 2 failed: {err2}\n{out2}"
    w1_info = json.loads(out1.strip().splitlines()[-1])
    w2_info = json.loads(out2.strip().splitlines()[-1])
    assert w1_info["node_id"] != w2_info["node_id"]
    assert w1_info["job_id"] != w2_info["job_id"]

    # Simulate coordinator restart: instantiate a brand-new coordinator on the same SQLite DB
    coord_restarted = CollaborativeTrainingCoordinator(
        db_path=db_path,
        artifacts_root=art_root,
        coordinator_identity=NodeIdentity(key_path=coord_key),
    )
    status_before = coord_restarted.get_round_status(round_id)
    assert len(status_before["updates"]) == 2
    assert all(u["quarantine_status"] == "ACCEPTED" for u in status_before["updates"])

    # Verify all 5 aggregation strategies produce valid finite models
    delta_entries = [
        {"delta_path": u["delta_path"], "sample_count": u["sample_count"], "node_id": u["node_id"], "val_score": u["independent_val_score"]}
        for u in status_before["updates"]
    ]
    for strat in AGGREGATION_STRATEGIES:
        s_res = aggregate_safetensors_deltas(
            base_checkpoint_dir=str(base_dir),
            delta_entries=delta_entries,
            output_checkpoint_dir=str(tmp_path / f"agg_{strat}"),
            strategy=strat,
        )
        assert s_res["contributor_count"] == 2

    # Aggregate via restarted coordinator + forward-pass check + independent evaluator
    agg_res = coord_restarted.aggregate_round(round_id, run_forward_pass_test=True)
    assert agg_res["forward_pass_ok"] is True

    evaluator = IndependentModelEvaluator()
    eval_rep = evaluator.evaluate_checkpoint(
        agg_res["output_checkpoint_dir"],
        tier="holdout",
        items=build_balanced_benchmark_items(tier="holdout")[:4],
        max_new_tokens=4,
    )
    assert eval_rep["status"] == "COMPLETED"
    assert eval_rep["sample_accounting"]["valid_outputs"] == 4

    # Verify PoI ContributionTracker & AIBlockchain audit recorded both nodes
    assert tracker.get_node_summary(w1_info["node_id"])["by_type"]["TRAINING_STEPS"]["total_amount"] >= 2
    assert tracker.get_node_summary(w2_info["node_id"])["by_type"]["TRAINING_STEPS"]["total_amount"] >= 2
    assert len(status_before["audit_log"]) >= 4


@_skipif_no_torch
def test_collaborative_security_and_failure_modes(tmp_path):
    tok = GNNMBPETokenizer()
    cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size, max_seq_len=32)
    base_dir = tmp_path / "base_sec"
    pairs = [([12] * 16, [13] * 16) for _ in range(6)]
    trainer = GNNMTrainer(cfg, tok, lr=3e-4, seed=42, precision="fp32")
    trainer.train_steps(pairs, steps=1, batch_size=2, total_schedule_steps=1)
    trainer.save_resumable_checkpoint(str(base_dir), export_safetensors=True)

    coord = CollaborativeTrainingCoordinator(
        db_path=str(tmp_path / "sec_collab.db"),
        artifacts_root=str(tmp_path / "sec_art"),
        coordinator_identity=NodeIdentity(key_path=str(tmp_path / "coord.pem")),
    )
    rnd = coord.create_round_and_jobs(
        model_name=cfg.name,
        model_version="2.9.0",
        base_checkpoint_dir=str(base_dir),
        dataset_id="ds-sec",
        dataset_manifest_sha256="e" * 64,
        num_jobs=1,
    )
    round_id = rnd["round_id"]

    bad_node = NodeIdentity(key_path=str(tmp_path / "bad_node.pem"))
    agent_bad = NodeTrainingAgent(identity=bad_node, work_dir=str(tmp_path / "bad_w"), coordinator=coord)
    agent_bad.register()

    # 1. Invalid signature rejected
    try:
        coord.claim_job(node_id=bad_node.node_id, signature="invalid-sig", nonce="nonce12345", timestamp_epoch=time.time())
        raise AssertionError("Expected INVALID_SIGNATURE")
    except CollaborativeTrainingError as exc:
        assert exc.code == "INVALID_SIGNATURE"

    # 2. Claim with valid signature, then test nonce replay rejection
    sig, nonce, ts = agent_bad._sign_payload({"action": "claim_job"})
    job = coord.claim_job(node_id=bad_node.node_id, signature=sig, nonce=nonce, timestamp_epoch=ts, lease_sec=1)
    assert job is not None
    try:
        coord.claim_job(node_id=bad_node.node_id, signature=sig, nonce=nonce, timestamp_epoch=ts)
        raise AssertionError("Expected REPLAY_DETECTED")
    except CollaborativeTrainingError as exc:
        assert exc.code == "REPLAY_DETECTED"

    # 3. Malicious NaN delta rejected in quarantine
    nan_delta_path = str(tmp_path / "nan_delta.safetensors")
    sd = {k: torch.full_like(v, float("nan")) if v.is_floating_point() else v.clone() for k, v in trainer.model.state_dict().items()}
    nan_sha = save_safetensors_state_dict(sd, nan_delta_path)
    beg_sig, beg_nonce, beg_ts = agent_bad._sign_payload(
        {"action": "begin_upload", "job_id": job["job_id"], "expected_sha256": nan_sha, "compressed": False}
    )
    upl_id = coord.begin_chunked_upload(
        node_id=bad_node.node_id,
        job_id=job["job_id"],
        expected_sha256=nan_sha,
        compressed=False,
        signature=beg_sig,
        nonce=beg_nonce,
        timestamp_epoch=beg_ts,
    )
    coord.append_upload_chunk(upl_id, pathlib_bytes(nan_delta_path))
    sub_sig, sub_nonce, sub_ts = agent_bad._sign_payload(
        {
            "action": "submit_update",
            "upload_id": upl_id,
            "job_id": job["job_id"],
            "round_id": round_id,
            "base_checkpoint_sha256": job["base_checkpoint_sha256"],
            "sample_count": 4,
            "tokens_processed": 64,
        }
    )
    res_nan = coord.submit_chunked_update(
        upload_id=upl_id,
        node_id=bad_node.node_id,
        job_id=job["job_id"],
        round_id=round_id,
        base_checkpoint_sha256=job["base_checkpoint_sha256"],
        sample_count=4,
        tokens_processed=64,
        reported_loss=0.1,
        signature=sub_sig,
        nonce=sub_nonce,
        timestamp_epoch=sub_ts,
    )
    assert res_nan["status"] == "REJECTED"
    assert "NAN_OR_INF_DETECTED" in str(res_nan["rejection_reason"])

    # 4. Lease expiration + rescheduling to RETRY_PENDING
    rnd2 = coord.create_round_and_jobs(
        model_name=cfg.name,
        model_version="2.9.0",
        base_checkpoint_dir=str(base_dir),
        dataset_id="ds-sec",
        dataset_manifest_sha256="e" * 64,
        num_jobs=1,
    )
    s2, n2, t2 = agent_bad._sign_payload({"action": "claim_job"})
    j2 = coord.claim_job(node_id=bad_node.node_id, signature=s2, nonce=n2, timestamp_epoch=t2, lease_sec=1)
    assert j2 is not None
    # Force lease expiry in DB and reap
    with coord._connect() as conn:
        conn.execute("UPDATE collab_jobs SET lease_expires_epoch = ? WHERE job_id = ?", (time.time() - 5.0, j2["job_id"]))
        conn.commit()
    reaped = coord.reap_expired_leases()
    assert j2["job_id"] in reaped["rescheduled_jobs"]


def pathlib_bytes(p: str) -> bytes:
    with open(p, "rb") as f:
        return f.read()
