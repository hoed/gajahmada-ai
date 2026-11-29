"""
Batch 5 Acceptance Tests — Verifiable Dataset Manifest, Interrupted Processing Recovery,
and Distributed Multi-Node Shard Processing & Coordinator Validation.
"""
from __future__ import annotations

import json
import os
import pytest

from gajahmada_ai.gnnm.bumblecore.dataset_governance import validate_dataset_and_manifest
from gajahmada_ai.gnnm.data.huggingface import (
    DatasetStatus,
    DistributedDatasetCoordinator,
    DistributedDatasetShardWorker,
    HuggingFaceDatasetPipeline,
    HuggingFaceDatasetRegistry,
    ReviewerApprovalEvidence,
    verify_hf_dataset_manifest,
)
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.security.crypto import NodeIdentity


def _make_sample_raw_jsonl(path: str, n: int = 16) -> None:
    lines = []
    for i in range(n):
        lines.append(
            json.dumps({
                "id": f"wiki-{i}",
                "text": f"Artikel pengetahuan ilmiah nomor {i} membahas arsitektur GajahMada BumbleCore 300M di Indonesia.",
                "language": "id",
            })
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _make_sealed_approval(dataset_id: str, repo: str = "wikimedia/wikipedia", rev: str = "sha_2026") -> ReviewerApprovalEvidence:
    return ReviewerApprovalEvidence(
        dataset_id=dataset_id,
        repository=repo,
        reviewed_revision=rev,
        reviewed_license="cc-by-sa-4.0",
        reviewer_id="lead-data-auditor",
        decision="APPROVED",
        rationale="Verified CC-BY-SA-4.0 license and clean encyclopedic articles.",
        attribution_text=f"Source: {repo} ({rev}) — CC-BY-SA-4.0",
    ).seal()


def test_interrupted_processing_recovery_matches_continuous_run_and_promotes_registry(tmp_path):
    raw_path = str(tmp_path / "raw.jsonl")
    _make_sample_raw_jsonl(raw_path, n=16)
    tok = GNNMBPETokenizer()
    signer = NodeIdentity(key_path=str(tmp_path / "node.pem"))

    # 1. Continuous reference run
    ev_cont = _make_sealed_approval("ds-cont")
    pipe_cont = HuggingFaceDatasetPipeline(tok)
    res_cont = pipe_cont.process_jsonl_resumable(
        input_jsonl_path=raw_path,
        output_dir=str(tmp_path / "out_cont"),
        dataset_id="ds-cont",
        repository="wikimedia/wikipedia",
        revision="sha_2026",
        category="indonesian_language",
        approval_evidence=ev_cont,
        checkpoint_interval=3,
        signer_identity=signer,
    )
    assert res_cont["status"] == "READY_FOR_TRAINING"

    # 2. Interrupted run crashing at line 7 -> recovers to exact same content_hash!
    reg = HuggingFaceDatasetRegistry(db_path=str(tmp_path / "reg.db"))
    reg.register_discovered("ds-rec", "wikimedia/wikipedia", "sha_2026", "indonesian_language", ["id"], "cc-by-sa-4.0")
    ev_rec = _make_sealed_approval("ds-rec")
    reg.approve_dataset("ds-rec", ev_rec)

    pipe_rec = HuggingFaceDatasetPipeline(tok, registry=reg)
    out_rec = tmp_path / "out_rec"

    def crash_at_seven(line_idx: int) -> None:
        if line_idx == 7:
            raise RuntimeError("Simulated power loss at line 7")

    with pytest.raises(RuntimeError, match="Simulated power loss"):
        pipe_rec.process_jsonl_resumable(
            input_jsonl_path=raw_path,
            output_dir=str(out_rec),
            dataset_id="ds-rec",
            repository="wikimedia/wikipedia",
            revision="sha_2026",
            category="indonesian_language",
            approval_evidence=ev_rec,
            checkpoint_interval=3,
            signer_identity=signer,
            line_hook=crash_at_seven,
        )

    cur = json.loads((out_rec / "processing_cursor.json").read_text(encoding="utf-8"))
    assert cur["status"] == "INTERRUPTED"
    assert cur["raw_lines_processed"] == 7

    # Resume to completion
    recovered = pipe_rec.process_jsonl_resumable(
        input_jsonl_path=raw_path,
        output_dir=str(out_rec),
        dataset_id="ds-rec",
        repository="wikimedia/wikipedia",
        revision="sha_2026",
        category="indonesian_language",
        approval_evidence=ev_rec,
        checkpoint_interval=3,
        resume=True,
        signer_identity=signer,
    )
    assert recovered["status"] == "READY_FOR_TRAINING"
    assert recovered["manifest"]["content_hash"] == res_cont["manifest"]["content_hash"]
    assert reg.get("ds-rec")["status"] == DatasetStatus.READY_FOR_TRAINING.value  # type: ignore[index]


def test_manifest_tamper_fake_approval_and_tokenizer_mismatch_rejected(tmp_path):
    raw_path = str(tmp_path / "raw.jsonl")
    _make_sample_raw_jsonl(raw_path, n=10)
    tok = GNNMBPETokenizer()
    signer = NodeIdentity(key_path=str(tmp_path / "signer.pem"))
    out_dir = tmp_path / "ds"

    ev = _make_sealed_approval("ds-tamper")
    HuggingFaceDatasetPipeline(tok).process_jsonl_resumable(
        input_jsonl_path=raw_path,
        output_dir=str(out_dir),
        dataset_id="ds-tamper",
        repository="wikimedia/wikipedia",
        revision="sha_2026",
        category="indonesian_language",
        approval_evidence=ev,
        signer_identity=signer,
    )

    # Valid signed manifest passes
    ok = verify_hf_dataset_manifest(str(out_dir), expected_tokenizer=tok, require_manifest_signature=True)
    assert ok["valid"] is True, ok["errors"]

    # Incompatible / modified tokenizer MUST fail
    tok_other = GNNMBPETokenizer()
    tok_other.train(["kata tambahan berbeda sekali"] * 5, target_vocab_size=280)
    bad_tok = verify_hf_dataset_manifest(str(out_dir), expected_tokenizer=tok_other)
    assert bad_tok["valid"] is False
    assert "TOKENIZER_HASH_MISMATCH" in bad_tok["errors"]

    # Forging `approval_status: "approved"` while stripping/faking approval_evidence MUST fail
    m_path = out_dir / "dataset_manifest.json"
    orig_text = m_path.read_text(encoding="utf-8")
    forged = json.loads(orig_text)
    forged["approval_evidence"] = {"reviewer_id": "hacker", "decision": "APPROVED"}
    m_path.write_text(json.dumps(forged), encoding="utf-8")
    res_forged = verify_hf_dataset_manifest(str(out_dir))
    assert res_forged["valid"] is False
    assert "MANIFEST_CHECKSUM_MISMATCH" in res_forged["errors"]

    # Restore valid manifest, then tamper with train.jsonl -> SPLIT_HASH_MISMATCH & CONTENT_HASH_MISMATCH
    m_path.write_text(orig_text, encoding="utf-8")
    with open(out_dir / "train.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"text": "injected line", "document_hash": "00"}) + "\n")
    res_split = verify_hf_dataset_manifest(str(out_dir))
    assert res_split["valid"] is False
    assert "SPLIT_HASH_MISMATCH:train" in res_split["errors"]
    assert "CONTENT_HASH_MISMATCH" in res_split["errors"]


def test_distributed_multi_node_sharding_hash_consistency_duplicate_guard_and_assembly(tmp_path):
    raw_path = str(tmp_path / "corpus.jsonl")
    _make_sample_raw_jsonl(raw_path, n=12)

    tok = GNNMBPETokenizer()
    coord_id = NodeIdentity(key_path=str(tmp_path / "coord.pem"))
    worker_a_id = NodeIdentity(key_path=str(tmp_path / "worker_a.pem"))
    worker_b_id = NodeIdentity(key_path=str(tmp_path / "worker_b.pem"))

    reg = HuggingFaceDatasetRegistry(db_path=str(tmp_path / "dist_reg.db"))
    reg.register_discovered("ds-dist", "wikimedia/wikipedia", "sha_2026", "indonesian_language", ["id"], "cc-by-sa-4.0")
    ev = _make_sealed_approval("ds-dist")
    reg.approve_dataset("ds-dist", ev)

    coord = DistributedDatasetCoordinator(coord_id, tok, registry=reg)
    shards = coord.plan_shards("ds-dist", "wikimedia/wikipedia", "sha_2026", "indonesian_language", total_records=12, shard_size=6)
    assert len(shards) == 2

    worker_a = DistributedDatasetShardWorker(worker_a_id, tok)
    worker_b = DistributedDatasetShardWorker(worker_b_id, tok)

    # 1. Cross-node hash consistency: Worker A and Worker B processing shard 0 produce IDENTICAL shard_content_hash!
    sm0_a = worker_a.process_shard(shards[0], raw_path, str(tmp_path / "w_a_s0"), ev)
    sm0_b = worker_b.process_shard(shards[0], raw_path, str(tmp_path / "w_b_s0"), ev)
    assert sm0_a.shard_content_hash == sm0_b.shard_content_hash

    # 2. Worker B crashes mid-shard on shard 1 and recovers after restart
    def fail_once(idx: int) -> None:
        if idx == 3 and not os.path.isfile(tmp_path / "crashed.flag"):
            (tmp_path / "crashed.flag").write_text("1", encoding="utf-8")
            raise ConnectionError("Worker node restart mid-shard")

    with pytest.raises(ConnectionError):
        worker_b.process_shard(shards[1], raw_path, str(tmp_path / "w_b_s1"), ev, checkpoint_interval=2, line_hook=fail_once)

    sm1_b = worker_b.process_shard(shards[1], raw_path, str(tmp_path / "w_b_s1"), ev, checkpoint_interval=2, resume=True)

    # 3. Coordinator rejects forged signature
    forged_sm = sm0_a.to_dict()
    forged_sm["training_tokens"] += 9999
    assert coord.submit_shard(forged_sm)["reason"] == "INVALID_SHARD_SIGNATURE"

    # 4. Coordinator accepts shard 0, rejects duplicate shard 0 submission, accepts shard 1
    assert coord.submit_shard(sm0_a)["accepted"] is True
    assert coord.submit_shard(sm0_b)["reason"] == "DUPLICATE_SHARD_ALREADY_ACCEPTED"
    assert coord.submit_shard(sm1_b)["accepted"] is True

    # 5. Revoked worker node is rejected
    revoked_id = NodeIdentity(key_path=str(tmp_path / "revoked.pem"))
    coord_id.revoke_peer(revoked_id.node_id)
    sm_rev = DistributedDatasetShardWorker(revoked_id, tok).process_shard(shards[0], raw_path, str(tmp_path / "w_rev"), ev)
    assert coord.submit_shard(sm_rev)["reason"] == "REVOKED_WORKER_NODE"

    # 6. Assemble final READY_FOR_TRAINING dataset and verify compatibility with BumbleCore governance
    assembled_dir = tmp_path / "assembled"
    assembled = coord.assemble_dataset("ds-dist", str(assembled_dir), ev)
    assert assembled["status"] == "READY_FOR_TRAINING"
    assert assembled["shards_assembled"] == 2
    assert reg.get("ds-dist")["status"] == DatasetStatus.READY_FOR_TRAINING.value  # type: ignore[index]

    assert verify_hf_dataset_manifest(str(assembled_dir), expected_tokenizer=tok, require_manifest_signature=True)["valid"] is True
    assert validate_dataset_and_manifest(str(assembled_dir), require_approved=True)["valid"] is True
