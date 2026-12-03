"""
Phase 4 Automated Test Suite — Federated Learning Coordinator
(`gajahmada_ai/learning/federated.py`).

Covers all Section 13E requirements:
- Feature flag disabled by default (truthful status)
- Valid round + robust coordinate_median aggregation
- Incompatible model architecture / tokenizer rejection
- Poisoned update rejection (NaN/Inf & L2 norm explosion) + privacy raw-data rejection
- Malicious / untrusted participant rejection
- Failed aggregation (quorum not met)
- Failed evaluation gate (blocks promotion)
- Mandatory human approval & instant rollback
"""
from __future__ import annotations

import json
import pytest

from gajahmada_ai.learning.federated import (
    FederatedLearningCoordinator,
    FederatedParticipantUpdate,
    FederatedRoundConfig,
    sign_operator_approval,
)
from gajahmada_ai.security.crypto import NodeIdentity

ARCH_HASH = "arch-bumblecore-300m-v282"
TOK_HASH = "tok-gnnm-bpe-32k-v1"


def test_federated_learning_disabled_by_default():
    coord = FederatedLearningCoordinator(enabled=False)
    st = coord.status()
    assert st["federated_learning_enabled"] is False
    assert st["federated_learning_active"] is False
    assert st["completed_rounds_count"] == 0
    with pytest.raises(RuntimeError, match="disabled"):
        coord.start_round(
            FederatedRoundConfig(
                base_model_id="bumblecore-300m",
                model_architecture_hash=ARCH_HASH,
                tokenizer_sha256=TOK_HASH,
            )
        )


def test_valid_federated_round_robust_aggregation_approval_and_rollback(tmp_path):
    p1 = NodeIdentity(key_path=str(tmp_path / "p1.pem"))
    p2 = NodeIdentity(key_path=str(tmp_path / "p2.pem"))
    p3 = NodeIdentity(key_path=str(tmp_path / "p3.pem"))
    op = NodeIdentity(key_path=str(tmp_path / "op.pem"))
    base_dir = tmp_path / "base_w"
    base_dir.mkdir()
    (base_dir / "weights.json").write_text(json.dumps({"layer0": [0.0, 0.0]}), encoding="utf-8")
    coord = FederatedLearningCoordinator(
        local_identity=NodeIdentity(key_path=str(tmp_path / "coord.pem")),
        db_path=str(tmp_path / "fl1.db"),
        checkpoints_root=str(tmp_path / "ckpts1"),
        enabled=True,
    )
    cfg = FederatedRoundConfig(
        base_model_id="bumblecore-300m",
        model_architecture_hash=ARCH_HASH,
        tokenizer_sha256=TOK_HASH,
        min_participants=3,
        max_update_l2_norm=5.0,
        aggregation_method="coordinate_median",
        max_eval_loss=5.5,
        min_eval_score=0.70,
        eligible_node_ids={p1.node_id, p2.node_id, p3.node_id},
        base_checkpoint_dir=str(base_dir),
        authorized_approver_ids={op.node_id},
    )
    rnd = coord.start_round(cfg, round_id="fl-r1")
    assert rnd["state"] == "OPEN"

    # Submit 3 signed valid updates (p3 has a mild outlier within norm ceiling, median stays robust!)
    u1 = FederatedParticipantUpdate(
        round_id="fl-r1", node_id=p1.node_id, model_architecture_hash=ARCH_HASH, tokenizer_sha256=TOK_HASH,
        sample_count=100, local_loss=5.1, weight_deltas={"layer0": [0.10, -0.20]},
    ).sign(p1)
    u2 = FederatedParticipantUpdate(
        round_id="fl-r1", node_id=p2.node_id, model_architecture_hash=ARCH_HASH, tokenizer_sha256=TOK_HASH,
        sample_count=120, local_loss=5.0, weight_deltas={"layer0": [0.12, -0.18]},
    ).sign(p2)
    u3 = FederatedParticipantUpdate(
        round_id="fl-r1", node_id=p3.node_id, model_architecture_hash=ARCH_HASH, tokenizer_sha256=TOK_HASH,
        sample_count=110, local_loss=5.2, weight_deltas={"layer0": [2.50, 2.50]},
    ).sign(p3)

    assert coord.submit_update(u1)["accepted"] is True
    assert coord.submit_update(u2)["accepted"] is True
    assert coord.submit_update(u3)["accepted"] is True

    agg = coord.aggregate_round("fl-r1")
    assert agg["status"] == "AGGREGATED"
    assert agg["participants"] == 3
    # Coordinate median ignores the single outlier (2.50) and selects 0.12 / -0.18
    assert agg["aggregated_deltas"]["layer0"] == [0.12, -0.18]
    assert len(agg["candidate_checkpoint_sha256"]) == 64

    # Evaluation gate passes
    ev = coord.evaluate_candidate("fl-r1", eval_loss=4.85, eval_score=0.78)
    assert ev["state"] == "EVAL_PASSED"

    # Promotion requires explicit signed human approver
    with pytest.raises(PermissionError):
        coord.approve_and_promote("fl-r1", approver_id="", approval_signature="")

    op_sig = sign_operator_approval(
        op,
        round_id="fl-r1",
        candidate_checkpoint_sha256=agg["candidate_checkpoint_sha256"],
        evaluation_report_sha256=ev["evaluation"]["report_sha256"],
    )
    prom = coord.approve_and_promote("fl-r1", approver_id=op.node_id, approval_signature=op_sig, reason="Benchmarks improved")
    assert prom["status"] == "PROMOTED"
    assert coord.status()["active_promoted_round_id"] == "fl-r1"

    # Rollback restores previous state (None -> base model)
    rb = coord.rollback_promotion(operator_id=op.node_id, reason="Post-deploy regression check")
    assert rb["status"] == "ROLLED_BACK"
    assert rb["active_promoted_round_id"] is None


def test_rejects_incompatible_poisoned_malicious_and_failed_eval(tmp_path):
    good_p = NodeIdentity(key_path=str(tmp_path / "good.pem"))
    evil_p = NodeIdentity(key_path=str(tmp_path / "evil.pem"))
    coord = FederatedLearningCoordinator(local_identity=NodeIdentity(key_path=str(tmp_path / "coord2.pem")), enabled=True)
    cfg = FederatedRoundConfig(
        base_model_id="bumblecore-300m",
        model_architecture_hash=ARCH_HASH,
        tokenizer_sha256=TOK_HASH,
        min_participants=2,
        max_update_l2_norm=3.0,
        max_eval_loss=5.0,
        min_eval_score=0.75,
        eligible_node_ids={good_p.node_id},
    )
    coord.start_round(cfg, round_id="fl-sec")

    # 1. Malicious ineligible participant rejected
    u_evil = FederatedParticipantUpdate(
        round_id="fl-sec", node_id=evil_p.node_id, model_architecture_hash=ARCH_HASH, tokenizer_sha256=TOK_HASH,
        sample_count=50, local_loss=5.0, weight_deltas={"w": [0.1]},
    ).sign(evil_p)
    assert coord.submit_update(u_evil)["reason"] == "PARTICIPANT_NOT_ELIGIBLE"

    # 2. Incompatible model architecture rejected
    u_arch = FederatedParticipantUpdate(
        round_id="fl-sec", node_id=good_p.node_id, model_architecture_hash="wrong-arch", tokenizer_sha256=TOK_HASH,
        sample_count=50, local_loss=5.0, weight_deltas={"w": [0.1]},
    ).sign(good_p)
    assert coord.submit_update(u_arch)["reason"] == "INCOMPATIBLE_MODEL_ARCHITECTURE"

    # 3. Poisoned update (NaN) rejected
    u_nan = FederatedParticipantUpdate(
        round_id="fl-sec", node_id=good_p.node_id, model_architecture_hash=ARCH_HASH, tokenizer_sha256=TOK_HASH,
        sample_count=50, local_loss=5.0, weight_deltas={"w": [float("nan")]},
    ).sign(good_p)
    assert "POISONED_UPDATE" in coord.submit_update(u_nan)["reason"]

    # 4. Poisoned update (huge L2 norm) rejected
    u_big = FederatedParticipantUpdate(
        round_id="fl-sec", node_id=good_p.node_id, model_architecture_hash=ARCH_HASH, tokenizer_sha256=TOK_HASH,
        sample_count=50, local_loss=5.0, weight_deltas={"w": [99.0, -99.0]},
    ).sign(good_p)
    assert "POISONED_UPDATE_NORM_EXCEEDED" in coord.submit_update(u_big)["reason"]

    # 5. Privacy violation (raw training texts in metadata) rejected
    u_priv = FederatedParticipantUpdate(
        round_id="fl-sec", node_id=good_p.node_id, model_architecture_hash=ARCH_HASH, tokenizer_sha256=TOK_HASH,
        sample_count=50, local_loss=5.0, weight_deltas={"w": [0.1]},
        metadata={"raw_texts": ["confidential client legal memo"]},
    ).sign(good_p)
    assert "PRIVACY_VIOLATION" in coord.submit_update(u_priv)["reason"]

    # 6. Failed aggregation when quorum (< min_participants) is not met
    u_ok = FederatedParticipantUpdate(
        round_id="fl-sec", node_id=good_p.node_id, model_architecture_hash=ARCH_HASH, tokenizer_sha256=TOK_HASH,
        sample_count=50, local_loss=5.0, weight_deltas={"w": [0.1]},
    ).sign(good_p)
    assert coord.submit_update(u_ok)["accepted"] is True
    agg_fail = coord.aggregate_round("fl-sec")
    assert agg_fail["status"] == "AGGREGATION_FAILED"
    assert agg_fail["reason"] == "INSUFFICIENT_PARTICIPANTS"

    # 7. Failed evaluation gate blocks promotion
    cfg2 = FederatedRoundConfig(
        base_model_id="bumblecore-300m",
        model_architecture_hash=ARCH_HASH,
        tokenizer_sha256=TOK_HASH,
        min_participants=1,
        max_eval_loss=4.0,
        min_eval_score=0.80,
        eligible_node_ids={good_p.node_id},
    )
    coord.start_round(cfg2, round_id="fl-eval-fail")
    u_ok2 = FederatedParticipantUpdate(
        round_id="fl-eval-fail", node_id=good_p.node_id, model_architecture_hash=ARCH_HASH, tokenizer_sha256=TOK_HASH,
        sample_count=50, local_loss=5.0, weight_deltas={"w": [0.1]},
    ).sign(good_p)
    assert coord.submit_update(u_ok2)["accepted"] is True
    assert coord.aggregate_round("fl-eval-fail")["status"] == "AGGREGATED"
    ev = coord.evaluate_candidate("fl-eval-fail", eval_loss=6.5, eval_score=0.50)
    assert ev["state"] == "EVAL_FAILED"
    with pytest.raises(RuntimeError, match="EVAL_FAILED"):
        coord.approve_and_promote("fl-eval-fail", approver_id="operator-hoed", approval_signature="dummy_sig_blocked_by_state")
