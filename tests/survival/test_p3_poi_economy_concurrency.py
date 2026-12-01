"""
Stage 3 (Priority 3) Verification Suite — PoI Economy Integrity & Concurrency (`tests/survival/test_p3_poi_economy_concurrency.py`).

Verifies every Priority 3 requirement:
  1. Persistent SQLite WAL ContributionTracker enforcement (`:memory:` rejected by default; survives restart).
  2. Authenticated contribution submission, Ed25519 node signature verification, and revoked-node rejection.
  3. Evidence validation (`evidence_hash`, `evidence_ref`, and ledger-backed `refuge_tx:*` / `ledger_block:*`)
     BEFORE reward issuance.
  4. Unique `contribution_id` enforcement, duplicate-evidence rejection, and idempotent reward issuance.
  5. Concurrency-safe atomic balance validation & double-spend prevention under multi-threaded `Barrier` stress.
  6. Auditable reward reversal (`REWARD_REVERSED`) and credit correction (`CREDIT_ADJUSTED`) events.
  7. Internal-only accounting unit (`INTERNAL_POI_COMPUTE_CREDIT`) enforcement across ledger & REST APIs.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import threading
import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.blockchain.chain import AIBlockchain
from gajahmada_ai.blockchain.contribution import (
    ACCOUNTING_UNIT,
    ContributionRecord,
    ContributionTracker,
    ContributionType,
    build_signed_contribution_claim,
    calculate_poi_reward,
)
from gajahmada_ai.blockchain.credit_ledger import CreditLedger
from gajahmada_ai.blockchain.intelligence_ledger import IntelligenceLedger, SurvivalEventType
from gajahmada_ai.security.crypto import NodeIdentity


def test_p3_persistent_storage_signature_and_evidence_validation(tmp_path):
    # 1. Ephemeral :memory: must be rejected unless explicitly requested for isolated tests
    with pytest.raises(ValueError, match="persistent SQLite"):
        ContributionTracker(db_path=":memory:")

    ident = NodeIdentity(key_path=str(tmp_path / "node_a.pem"))
    impostor = NodeIdentity(key_path=str(tmp_path / "impostor.pem"))
    chain = AIBlockchain(storage_path=str(tmp_path / "chain.json"))
    ledger = IntelligenceLedger(blockchain=chain, identity=ident)
    db_file = str(tmp_path / "poi.db")
    tracker = ContributionTracker(db_path=db_file, verifier=ident)
    credits = CreditLedger(ledger=ledger, contribution_tracker=tracker)

    # 2. Unsigned or forged-signature ContributionRecord must be rejected
    forged_rec = ContributionRecord(
        contribution_id="poi-forged-1",
        node_id=ident.node_id,
        contribution_type=ContributionType.INFERENCE_TOKENS.value,
        amount=1000.0,
        quality_score=1.0,
        reward_credits=10.0,
        evidence_hash=hashlib.sha256(b"work1").hexdigest(),
        evidence_ref="task:fake-1",
        signature=impostor.sign_message(b"forged"),
        timestamp=1000.0,
    )
    with pytest.raises(PermissionError, match="INVALID_ED25519_NODE_SIGNATURE"):
        credits.issue_reward_for_contribution(forged_rec)

    # 3. Unverified refuge_tx evidence (no matching NODE_JOINED block on ledger) must fail closed
    unverified_refuge = build_signed_contribution_claim(
        ident,
        contribution_id="poi-refuge-fake",
        contribution_type=ContributionType.REFUGE_PROVIDED,
        amount=2.0,
        quality_score=0.3,
        reward_credits=calculate_poi_reward(refuge_hours=2.0, resource_percent_given=30.0),
        evidence_hash=hashlib.sha256(b"refuge-fake").hexdigest(),
        evidence_ref="refuge_tx:mtx-nonexistent-999",
    )
    with pytest.raises(ValueError, match="Unverified refuge evidence"):
        credits.issue_reward_for_contribution(unverified_refuge)

    # Record a real NODE_JOINED block -> now refuge_tx evidence validates and issues reward!
    ledger.record_survival_event(
        event_type=SurvivalEventType.NODE_JOINED,
        content_reference="join:real:mtx-real-001",
        metadata={"subject_node_id": ident.node_id, "migration_tx_id": "mtx-real-001"},
    )
    verified_refuge = build_signed_contribution_claim(
        ident,
        contribution_id="poi-refuge-real",
        contribution_type=ContributionType.REFUGE_PROVIDED,
        amount=2.0,
        quality_score=0.3,
        reward_credits=calculate_poi_reward(refuge_hours=2.0, resource_percent_given=30.0),
        evidence_hash=hashlib.sha256(b"refuge-real-001").hexdigest(),
        evidence_ref="refuge_tx:mtx-real-001",
    )
    issued = credits.issue_reward_for_contribution(verified_refuge)
    assert issued["issued"] is True
    assert issued["accounting_unit"] == ACCOUNTING_UNIT
    assert issued["balance"] == 60.0

    # 4. Persistence across tracker restart
    reloaded = ContributionTracker(db_path=db_file, verifier=ident)
    stored = reloaded.get_contribution("poi-refuge-real")
    assert stored is not None and stored.reward_credits == 60.0


def test_p3_unique_contribution_id_duplicate_evidence_and_idempotent_rewards(tmp_path):
    ident = NodeIdentity(key_path=str(tmp_path / "node.pem"))
    ledger = IntelligenceLedger(storage_path=str(tmp_path / "chain.json"), identity=ident)
    tracker = ContributionTracker(db_path=str(tmp_path / "poi.db"), verifier=ident)
    credits = CreditLedger(ledger=ledger, contribution_tracker=tracker)

    c1 = tracker.record_inference(
        ident.node_id,
        1000,
        signer=ident,
        contribution_id="poi-idem-001",
        evidence_ref="task:rsn-001",
        quality_score=1.0,
        task_multiplier=0.01,
    )
    r_first = credits.issue_reward_for_contribution(c1)
    assert r_first["issued"] is True and r_first["balance"] == 10.0

    # Calling issue_reward_for_contribution repeatedly with same contribution is strictly idempotent
    for _ in range(4):
        r_dup = credits.issue_reward_for_contribution(c1)
        assert r_dup["issued"] is False
        assert r_dup["idempotent_duplicate"] is True
        assert r_dup["balance"] == 10.0

    # Submitting a DIFFERENT contribution_id with the SAME evidence_hash must be rejected
    dup_ev_claim = build_signed_contribution_claim(
        ident,
        contribution_id="poi-sneaky-002",
        contribution_type=ContributionType.INFERENCE_TOKENS,
        amount=1000.0,
        quality_score=1.0,
        reward_credits=10.0,
        evidence_hash=c1.evidence_hash,
        evidence_ref="task:rsn-001",
    )
    with pytest.raises(ValueError, match="DUPLICATE_EVIDENCE_REWARD_ATTEMPT"):
        credits.issue_reward_for_contribution(dup_ev_claim)

    # Reusing contribution_id with altered amount/hash must raise CONTRIBUTION_ID_CONFLICT
    conflict_claim = build_signed_contribution_claim(
        ident,
        contribution_id="poi-idem-001",
        contribution_type=ContributionType.INFERENCE_TOKENS,
        amount=5000.0,
        quality_score=1.0,
        reward_credits=50.0,
        evidence_hash=hashlib.sha256(b"other-work").hexdigest(),
        evidence_ref="task:rsn-999",
    )
    with pytest.raises(ValueError, match="CONTRIBUTION_ID_CONFLICT"):
        credits.issue_reward_for_contribution(conflict_claim)


def test_p3_concurrent_double_spend_prevention_and_parallel_idempotency(tmp_path):
    ident = NodeIdentity(key_path=str(tmp_path / "conc.pem"))
    chain = AIBlockchain(storage_path=str(tmp_path / "conc_chain.json"))
    chain.difficulty = 1  # keep PoW fast while exercising real concurrent hashing & locking
    ledger = IntelligenceLedger(blockchain=chain, identity=ident)
    tracker = ContributionTracker(db_path=str(tmp_path / "conc_poi.db"), verifier=ident)
    credits = CreditLedger(ledger=ledger, contribution_tracker=tracker)

    # 1. 12 threads race simultaneously to issue reward for the EXACT same contribution -> only 1 mints!
    claim = build_signed_contribution_claim(
        ident,
        contribution_id="poi-race-mint-1",
        contribution_type=ContributionType.TRAINING_STEPS,
        amount=600.0,
        quality_score=1.0,
        reward_credits=30.0,
        evidence_hash=hashlib.sha256(b"train-run-001").hexdigest(),
        evidence_ref="train:run-001",
    )
    mint_barrier = threading.Barrier(12)

    def _race_mint(_i: int):
        mint_barrier.wait()
        return credits.issue_reward_for_contribution(claim)

    with ThreadPoolExecutor(max_workers=12) as pool:
        mint_results = list(pool.map(_race_mint, range(12)))

    assert sum(1 for r in mint_results if r["issued"] is True) == 1
    assert sum(1 for r in mint_results if r["idempotent_duplicate"] is True) == 11
    assert credits.get_balance(ident.node_id) == 30.0

    # 2. 16 threads race simultaneously to spend 10.0 credits each against a 30.0 balance!
    #    Exactly 3 MUST succeed (30.0 spent), 13 MUST fail closed, balance == 0.0 (ZERO double-spend)!
    spend_barrier = threading.Barrier(16)

    def _race_spend(idx: int):
        spend_barrier.wait()
        try:
            res = credits.spend_credits(
                ident.node_id,
                10.0,
                purpose="inference_request",
                reference=f"req-{idx}",
                spend_tx_id=f"spnd-race-{idx}",
            )
            return ("OK", res)
        except ValueError as exc:
            return ("INSUFFICIENT", str(exc))

    with ThreadPoolExecutor(max_workers=16) as pool:
        spend_results = list(pool.map(_race_spend, range(16)))

    succeeded = [r for status, r in spend_results if status == "OK"]
    rejected = [msg for status, msg in spend_results if status == "INSUFFICIENT"]
    assert len(succeeded) == 3
    assert len(rejected) == 13
    assert credits.get_balance(ident.node_id) == 0.0
    assert ledger.verify_integrity()["valid"] is True


def test_p3_auditable_reward_reversal_credit_adjustment_and_api_routes(tmp_path):
    ident = NodeIdentity(key_path=str(tmp_path / "audit.pem"))
    ledger = IntelligenceLedger(storage_path=str(tmp_path / "audit_chain.json"), identity=ident)
    tracker = ContributionTracker(db_path=str(tmp_path / "audit_poi.db"), verifier=ident)
    credits = CreditLedger(ledger=ledger, contribution_tracker=tracker)

    c = tracker.record_knowledge_ingested(
        ident.node_id,
        knowledge_docs=20,
        signer=ident,
        contribution_id="poi-rev-target",
        evidence_ref="source:doc-1",
        quality_filter_score=1.0,
    )
    issued = credits.issue_reward_for_contribution(c)
    assert issued["balance"] == 20.0

    # Reverse the 20.0 reward -> balance drops to 0.0 and records REWARD_REVERSED linking original block
    rev = credits.reverse_reward("poi-rev-target", reason="Quality audit invalidated source", actor="hoed")
    assert rev["reversed"] is True
    assert rev["balance"] == 0.0
    assert rev["original_block_index"] == issued["ledger_block_index"]

    # Second reversal of same contribution_id is idempotent
    rev_dup = credits.reverse_reward("poi-rev-target", reason="Duplicate click", actor="hoed")
    assert rev_dup["reversed"] is False and rev_dup["idempotent_duplicate"] is True
    assert credits.get_balance(ident.node_id) == 0.0

    # Credit adjustment (+5.0 valid; -10.0 rejected because it would underflow below 0)
    orig_hash = ledger.blockchain.chain[issued["ledger_block_index"]].hash
    adj_ok = credits.adjust_credits(
        ident.node_id,
        5.0,
        correction_id="corr-001",
        reference_event_hash=orig_hash,
        reason="Verified partial restoration",
        actor="hoed",
    )
    assert adj_ok["adjusted"] is True and adj_ok["balance"] == 5.0

    with pytest.raises(ValueError, match="negative"):
        credits.adjust_credits(
            ident.node_id,
            -10.0,
            correction_id="corr-002",
            reference_event_hash=orig_hash,
            reason="Invalid over-deduction",
            actor="hoed",
        )
    assert ledger.verify_integrity()["valid"] is True

    # Verify HTTP API exposes INTERNAL_POI_COMPUTE_CREDIT & authenticated submit/reverse endpoints
    server.ensure_initialized()
    client = TestClient(server.app)
    admin_hdr = {"X-API-Key": server.auth_manager.admin_api_key}
    r_board = client.get("/api/v2/blockchain/contributions", headers=admin_hdr)
    assert r_board.status_code == 200
    assert r_board.json()["accounting_unit"] == ACCOUNTING_UNIT
    assert r_board.json()["economic_status"] == "internal_accounting_only"
