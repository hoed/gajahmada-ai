"""
GajahMada AI — Concurrency-Safe Proof-of-Intelligence CreditLedger (`gajahmada_ai/blockchain/credit_ledger.py`).

Purpose:
    Extends `IntelligenceLedger` with immutable, Ed25519-signed, concurrency-safe internal
    compute credit accounting (`INTERNAL_POI_COMPUTE_CREDIT`) for the Proof-of-Intelligence
    economy:
      - Idempotent reward issuance (`REWARD_ISSUED`) gated on verified Ed25519 node signature
        and validated contribution evidence (`evidence_hash`, `evidence_ref`, optional ledger proof).
      - Atomic, mutex-serialized credit expenditure (`CREDIT_SPENT`) preventing TOCTOU double-spending.
      - Auditable reward reversal (`REWARD_REVERSED`) and credit correction (`CREDIT_ADJUSTED`)
        events linking original ledger block hashes.

Policy Notice:
    PoI credits remain strictly internal accounting units until a separate economic and legal
    model is defined; they carry zero external token, cryptocurrency, or fiat redemption status.
"""
from __future__ import annotations

import math
import threading
import uuid
from typing import Any, Dict, List, Optional

from gajahmada_ai.blockchain.contribution import (
    ACCOUNTING_UNIT,
    ContributionRecord,
    ContributionTracker,
    verify_contribution_record,
)
from gajahmada_ai.blockchain.intelligence_ledger import IntelligenceLedger, SurvivalEventType
from gajahmada_ai.security.crypto import NodeIdentity

ECONOMIC_POLICY_NOTICE = (
    "Internal non-monetary PoI compute accounting unit only; "
    "not a public token, security, or redeemable currency."
)

ALLOWED_SPEND_PURPOSES = frozenset({
    "inference_request",
    "refuge_request",
    "premium_knowledge_access",
})

_BALANCE_EVENT_TYPES = frozenset({
    SurvivalEventType.REWARD_ISSUED.value,
    SurvivalEventType.CREDIT_SPENT.value,
    SurvivalEventType.REWARD_REVERSED.value,
    SurvivalEventType.CREDIT_ADJUSTED.value,
})


class CreditLedger:
    """
    Concurrency-safe Ed25519-signed PoI internal credit balance & reputation engine.
    """

    def __init__(
        self,
        ledger: IntelligenceLedger,
        contribution_tracker: Optional[ContributionTracker] = None,
    ):
        self.ledger = ledger
        self.contribution_tracker = contribution_tracker or ContributionTracker(verifier=ledger.identity)
        self._tx_lock = threading.RLock()

    def _validate_ledger_backed_evidence(self, contribution: ContributionRecord) -> None:
        """
        Validate structured evidence references before issuing rewards:
          - `ledger_block:<idx>` must match an existing verified non-genesis block on `self.ledger`.
          - `refuge_tx:<migration_tx_id>` must match a verified `NODE_JOINED` block on `self.ledger`.
        """
        ref = (contribution.evidence_ref or "").strip()
        if ref.startswith("ledger_block:"):
            try:
                blk_idx = int(ref.split(":", 1)[1])
            except ValueError as exc:
                raise ValueError(f"Malformed ledger_block evidence_ref: '{ref}'") from exc
            chain = self.ledger.blockchain.chain
            if blk_idx <= 0 or blk_idx >= len(chain):
                raise ValueError(f"Referenced ledger_block '{blk_idx}' does not exist on IntelligenceLedger.")
            blk = chain[blk_idx]
            if not self.ledger.blockchain.verify_block_signature(blk):
                raise ValueError(f"Referenced ledger_block '{blk_idx}' failed Ed25519 signature verification.")

        elif ref.startswith("refuge_tx:"):
            tx_id = ref.split(":", 1)[1].strip()
            matched = False
            for blk in self.ledger.blockchain.chain:
                if blk.index == 0 or blk.event_type != SurvivalEventType.NODE_JOINED.value:
                    continue
                meta = blk.metadata or {}
                if meta.get("migration_tx_id") == tx_id and (
                    meta.get("subject_node_id") == contribution.node_id
                    or meta.get("target_node_id") == contribution.node_id
                    or blk.node_id == contribution.node_id
                ):
                    matched = True
                    break
            if not matched:
                raise ValueError(
                    f"Unverified refuge evidence: no NODE_JOINED ledger block found for migration_tx_id='{tx_id}' and node='{contribution.node_id[:12]}...'."
                )

    def issue_reward_for_contribution(
        self,
        contribution: ContributionRecord,
        reason: str = "poi_verified_contribution",
    ) -> Dict[str, Any]:
        """
        Idempotently issue signed internal PoI credits for a verified `ContributionRecord`:
          1. Verifies Ed25519 node signature, non-revocation, and evidence integrity.
          2. Validates optional ledger-backed evidence references (`ledger_block:*`, `refuge_tx:*`).
          3. Deduplicates idempotently by `contribution_id` and rejects conflicting IDs or
             duplicate `(node_id, contribution_type, evidence_hash)` claims.
          4. Persists verified `ContributionRecord` in `ContributionTracker` and appends
             signed `REWARD_ISSUED` block atomically under `self._tx_lock`.
        """
        ok, ver_reason = verify_contribution_record(contribution, verifier=self.ledger.identity)
        if not ok:
            if "SIGNATURE" in ver_reason or "REVOKED" in ver_reason or "MISSING_NODE" in ver_reason:
                raise PermissionError(f"Cannot issue PoI reward: {ver_reason}")
            raise ValueError(f"Cannot issue PoI reward: {ver_reason}")

        with self._tx_lock:
            if not self.ledger.blockchain.is_chain_valid(verify_signatures=True):
                raise RuntimeError("Cannot issue PoI reward: underlying IntelligenceLedger failed integrity check.")

            self._validate_ledger_backed_evidence(contribution)
            expected_credits = round(float(contribution.reward_credits), 6)

            # Check existing REWARD_ISSUED blocks for idempotency & anti-double-claim
            for blk in self.ledger.blockchain.chain:
                if blk.index == 0 or blk.event_type != SurvivalEventType.REWARD_ISSUED.value:
                    continue
                meta = blk.metadata or {}
                if meta.get("contribution_id") == contribution.contribution_id:
                    if (
                        meta.get("subject_node_id") == contribution.node_id
                        and round(float(meta.get("credits_delta", 0.0)), 6) == expected_credits
                        and meta.get("evidence_hash") == contribution.evidence_hash
                    ):
                        return {
                            "issued": False,
                            "idempotent_duplicate": True,
                            "accounting_unit": ACCOUNTING_UNIT,
                            "node_id": contribution.node_id,
                            "contribution_id": contribution.contribution_id,
                            "credits": 0.0,
                            "ledger_block_index": blk.index,
                            "balance": self.get_balance(contribution.node_id),
                        }
                    raise ValueError(
                        f"CONTRIBUTION_ID_CONFLICT: '{contribution.contribution_id}' was already rewarded with different parameters."
                    )
                if (
                    meta.get("subject_node_id") == contribution.node_id
                    and meta.get("contribution_type") == contribution.contribution_type
                    and meta.get("evidence_hash") == contribution.evidence_hash
                ):
                    raise ValueError(
                        f"DUPLICATE_EVIDENCE_REWARD_ATTEMPT: evidence_hash '{contribution.evidence_hash[:16]}...' already rewarded."
                    )

            if expected_credits <= 0:
                return {
                    "issued": False,
                    "idempotent_duplicate": False,
                    "accounting_unit": ACCOUNTING_UNIT,
                    "node_id": contribution.node_id,
                    "contribution_id": contribution.contribution_id,
                    "credits": 0.0,
                    "balance": self.get_balance(contribution.node_id),
                }

            # Ensure persistent ContributionTracker holds the verified record
            self.contribution_tracker.submit_authenticated(contribution)

            blk = self.ledger.record_survival_event(
                event_type=SurvivalEventType.REWARD_ISSUED,
                content_reference=f"reward:{contribution.contribution_id}",
                metadata={
                    "accounting_unit": ACCOUNTING_UNIT,
                    "subject_node_id": contribution.node_id,
                    "contribution_id": contribution.contribution_id,
                    "contribution_type": contribution.contribution_type,
                    "credits_delta": expected_credits,
                    "quality_score": contribution.quality_score,
                    "evidence_hash": contribution.evidence_hash,
                    "evidence_ref": contribution.evidence_ref,
                    "contributor_signature": contribution.signature,
                    "reason": reason[:120],
                },
            )
            return {
                "issued": True,
                "idempotent_duplicate": False,
                "accounting_unit": ACCOUNTING_UNIT,
                "node_id": contribution.node_id,
                "contribution_id": contribution.contribution_id,
                "credits": expected_credits,
                "ledger_block_index": blk.index,
                "balance": self.get_balance(contribution.node_id),
            }

    def spend_credits(
        self,
        node_id: str,
        amount: float,
        purpose: str,
        reference: str = "",
        *,
        spend_tx_id: Optional[str] = None,
        spender_signature: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Concurrency-safe, atomic PoI credit expenditure (`CREDIT_SPENT`).
        Serializes balance validation and ledger block append under `self._tx_lock` so
        concurrent spend requests can NEVER double-spend or drive balances negative.
        """
        clean_purpose = (purpose or "").strip().lower()
        if clean_purpose not in ALLOWED_SPEND_PURPOSES:
            raise ValueError(f"Unsupported spend purpose '{purpose}'. Allowed: {sorted(ALLOWED_SPEND_PURPOSES)}")
        amt = round(float(amount), 6)
        if amt <= 0 or not math.isfinite(amt):
            raise ValueError("Spend amount must be a finite positive number.")
        if self.ledger.identity.is_revoked(node_id):
            raise PermissionError(f"Revoked node '{node_id[:12]}...' cannot spend PoI credits.")

        tx_id = (spend_tx_id or "").strip() or f"spnd-{uuid.uuid4().hex[:16]}"
        clean_ref = (reference or "").strip()[:120]

        if spender_signature is not None:
            spend_claim = {
                "spend_tx_id": tx_id,
                "node_id": node_id,
                "amount": amt,
                "purpose": clean_purpose,
                "reference": clean_ref,
                "accounting_unit": ACCOUNTING_UNIT,
            }
            if not self.ledger.identity.verify_dict(spend_claim, spender_signature, node_id):
                raise PermissionError("Invalid Ed25519 spender_signature on PoI credit spend request.")

        with self._tx_lock:
            if not self.ledger.blockchain.is_chain_valid(verify_signatures=True):
                raise RuntimeError("Cannot spend PoI credits: underlying IntelligenceLedger failed integrity check.")

            # Idempotency check on spend_tx_id
            for blk in self.ledger.blockchain.chain:
                if blk.index == 0 or blk.event_type != SurvivalEventType.CREDIT_SPENT.value:
                    continue
                meta = blk.metadata or {}
                if meta.get("spend_tx_id") == tx_id:
                    if (
                        meta.get("subject_node_id") == node_id
                        and round(abs(float(meta.get("credits_delta", 0.0))), 6) == amt
                        and meta.get("purpose") == clean_purpose
                    ):
                        return {
                            "spent": False,
                            "idempotent_duplicate": True,
                            "accounting_unit": ACCOUNTING_UNIT,
                            "spend_tx_id": tx_id,
                            "node_id": node_id,
                            "amount": 0.0,
                            "purpose": clean_purpose,
                            "ledger_block_index": blk.index,
                            "balance": self.get_balance(node_id),
                        }
                    raise ValueError(f"SPEND_TX_ID_CONFLICT: '{tx_id}' already exists with different parameters.")

            current_bal = self.get_balance(node_id)
            if current_bal < amt:
                raise ValueError(
                    f"Insufficient PoI credits for '{node_id[:12]}...': balance={current_bal:.6f} < required={amt:.6f}"
                )

            blk = self.ledger.record_survival_event(
                event_type=SurvivalEventType.CREDIT_SPENT,
                content_reference=f"spend:{clean_purpose}:{tx_id}",
                metadata={
                    "accounting_unit": ACCOUNTING_UNIT,
                    "spend_tx_id": tx_id,
                    "subject_node_id": node_id,
                    "purpose": clean_purpose,
                    "credits_delta": -amt,
                    "reference": clean_ref,
                },
            )
            return {
                "spent": True,
                "idempotent_duplicate": False,
                "accounting_unit": ACCOUNTING_UNIT,
                "spend_tx_id": tx_id,
                "node_id": node_id,
                "amount": amt,
                "purpose": clean_purpose,
                "ledger_block_index": blk.index,
                "balance": self.get_balance(node_id),
            }

    def reverse_reward(
        self,
        contribution_id: str,
        *,
        reason: str,
        actor: str = "admin",
        allow_deficit: bool = False,
        signer: Optional[NodeIdentity] = None,
    ) -> Dict[str, Any]:
        """
        Append an auditable, Ed25519-signed `REWARD_REVERSED` event referencing the original
        `REWARD_ISSUED` block. Idempotent: reversing an already-reversed contribution returns
        the existing reversal receipt without double-deducting.
        """
        cid = (contribution_id or "").strip()
        clean_reason = (reason or "").strip()
        if not cid or len(clean_reason) < 4:
            raise ValueError("contribution_id and a descriptive reason (>= 4 chars) are required for reward reversal.")

        with self._tx_lock:
            if not self.ledger.blockchain.is_chain_valid(verify_signatures=True):
                raise RuntimeError("Cannot reverse reward: underlying IntelligenceLedger failed integrity check.")

            orig_blk = None
            for blk in self.ledger.blockchain.chain:
                if blk.index == 0:
                    continue
                meta = blk.metadata or {}
                if blk.event_type == SurvivalEventType.REWARD_REVERSED.value and meta.get("contribution_id") == cid:
                    subj = str(meta.get("subject_node_id") or "")
                    return {
                        "reversed": False,
                        "idempotent_duplicate": True,
                        "contribution_id": cid,
                        "node_id": subj,
                        "ledger_block_index": blk.index,
                        "balance": self.get_balance(subj),
                    }
                if blk.event_type == SurvivalEventType.REWARD_ISSUED.value and meta.get("contribution_id") == cid:
                    orig_blk = blk

            if orig_blk is None:
                raise KeyError(f"No REWARD_ISSUED block found for contribution_id='{cid}'.")

            orig_meta = orig_blk.metadata or {}
            subj_node = str(orig_meta.get("subject_node_id") or "")
            orig_credits = round(float(orig_meta.get("credits_delta", 0.0)), 6)
            current_bal = self.get_balance(subj_node)
            if not allow_deficit and current_bal < orig_credits:
                raise ValueError(
                    f"Cannot reverse {orig_credits:.6f} credits from '{subj_node[:12]}...' (current balance={current_bal:.6f}) without allow_deficit=True."
                )

            rev_blk = self.ledger.record_survival_event(
                event_type=SurvivalEventType.REWARD_REVERSED,
                content_reference=f"reverse:{cid}:blk-{orig_blk.index}",
                metadata={
                    "accounting_unit": ACCOUNTING_UNIT,
                    "subject_node_id": subj_node,
                    "contribution_id": cid,
                    "original_block_index": orig_blk.index,
                    "original_block_hash": orig_blk.hash,
                    "credits_delta": -orig_credits,
                    "reversed_by": actor,
                    "reason": clean_reason[:200],
                },
                signer=signer,
            )
            return {
                "reversed": True,
                "idempotent_duplicate": False,
                "accounting_unit": ACCOUNTING_UNIT,
                "contribution_id": cid,
                "node_id": subj_node,
                "reversed_credits": orig_credits,
                "original_block_index": orig_blk.index,
                "ledger_block_index": rev_blk.index,
                "balance": self.get_balance(subj_node),
            }

    def adjust_credits(
        self,
        node_id: str,
        credits_delta: float,
        *,
        correction_id: str,
        reference_event_hash: str,
        reason: str,
        actor: str = "admin",
        signer: Optional[NodeIdentity] = None,
    ) -> Dict[str, Any]:
        """
        Append an auditable, Ed25519-signed `CREDIT_ADJUSTED` accounting correction event
        linking `reference_event_hash` and deduplicated by `correction_id`.
        """
        corr_id = (correction_id or "").strip()
        ref_hash = (reference_event_hash or "").strip()
        clean_reason = (reason or "").strip()
        delta = round(float(credits_delta), 6)
        if not node_id or not corr_id or len(ref_hash) < 8 or len(clean_reason) < 4:
            raise ValueError("node_id, correction_id, reference_event_hash (>=8 chars), and reason (>=4 chars) are required.")
        if delta == 0.0 or not math.isfinite(delta):
            raise ValueError("credits_delta must be a finite non-zero number.")

        with self._tx_lock:
            if not self.ledger.blockchain.is_chain_valid(verify_signatures=True):
                raise RuntimeError("Cannot adjust credits: underlying IntelligenceLedger failed integrity check.")

            for blk in self.ledger.blockchain.chain:
                if blk.index == 0 or blk.event_type != SurvivalEventType.CREDIT_ADJUSTED.value:
                    continue
                meta = blk.metadata or {}
                if meta.get("correction_id") == corr_id:
                    if meta.get("subject_node_id") == node_id and round(float(meta.get("credits_delta", 0.0)), 6) == delta:
                        return {
                            "adjusted": False,
                            "idempotent_duplicate": True,
                            "correction_id": corr_id,
                            "node_id": node_id,
                            "ledger_block_index": blk.index,
                            "balance": self.get_balance(node_id),
                        }
                    raise ValueError(f"CORRECTION_ID_CONFLICT: '{corr_id}' already exists with different parameters.")

            current_bal = self.get_balance(node_id)
            if delta < 0 and (current_bal + delta) < -1e-9:
                raise ValueError(
                    f"Credit adjustment ({delta:.6f}) would drive '{node_id[:12]}...' negative (balance={current_bal:.6f})."
                )

            adj_blk = self.ledger.record_survival_event(
                event_type=SurvivalEventType.CREDIT_ADJUSTED,
                content_reference=f"adjust:{corr_id}:{ref_hash[:24]}",
                metadata={
                    "accounting_unit": ACCOUNTING_UNIT,
                    "correction_id": corr_id,
                    "subject_node_id": node_id,
                    "credits_delta": delta,
                    "reference_event_hash": ref_hash[:128],
                    "adjusted_by": actor,
                    "reason": clean_reason[:200],
                },
                signer=signer,
            )
            return {
                "adjusted": True,
                "idempotent_duplicate": False,
                "accounting_unit": ACCOUNTING_UNIT,
                "correction_id": corr_id,
                "node_id": node_id,
                "credits_delta": delta,
                "ledger_block_index": adj_blk.index,
                "balance": self.get_balance(node_id),
            }

    def get_all_balances(self) -> Dict[str, float]:
        """Recompute all node credit balances directly from verified `IntelligenceLedger` blocks."""
        with self._tx_lock:
            balances: Dict[str, float] = {}
            for blk in self.ledger.blockchain.chain:
                if blk.index == 0 or blk.event_type not in _BALANCE_EVENT_TYPES:
                    continue
                meta = blk.metadata or {}
                nid = str(meta.get("subject_node_id") or blk.node_id or "")
                if not nid:
                    continue
                delta = float(meta.get("credits_delta", 0.0))
                balances[nid] = round(balances.get(nid, 0.0) + delta, 6)
            return balances

    def get_balance(self, node_id: str) -> float:
        with self._tx_lock:
            return round(self.get_all_balances().get(node_id, 0.0), 6)

    def discovery_priority_boost(self, node_id: str) -> float:
        """Bounded priority multiplier in [1.0, 1.35] for high-credit nodes during peer discovery."""
        bal = max(0.0, self.get_balance(node_id))
        boost = min(0.35, math.log1p(bal) * 0.06)
        return round(1.0 + boost, 4)

    def retrieval_reputation_weight(self, node_id: str) -> float:
        """Bounded retrieval weight multiplier in [0.85, 1.25] based on verified ledger trust & PoI credits."""
        if self.ledger.identity.is_revoked(node_id):
            return 0.0
        trust = self.ledger.compute_node_ledger_trust(node_id)
        bal = max(0.0, self.get_balance(node_id))
        weight = 0.85 + (0.25 * trust) + min(0.15, math.log1p(bal) * 0.03)
        return round(max(0.85, min(1.25, weight)), 4)

    def leaderboard(self, limit: int = 25) -> List[Dict[str, Any]]:
        """Return ranked PoI internal compute credit & contribution leaderboard."""
        with self._tx_lock:
            balances = self.get_all_balances()
            contrib_map = {s["node_id"]: s for s in self.contribution_tracker.list_all_summaries()}
            all_nodes = set(balances.keys()) | set(contrib_map.keys())

            board: List[Dict[str, Any]] = []
            for nid in all_nodes:
                bal = balances.get(nid, 0.0)
                summary = contrib_map.get(nid, {"total_earned_credits": 0.0, "total_events": 0, "by_type": {}})
                board.append({
                    "node_id": nid,
                    "accounting_unit": ACCOUNTING_UNIT,
                    "credit_balance": round(bal, 6),
                    "total_earned_credits": summary["total_earned_credits"],
                    "contribution_events": summary["total_events"],
                    "by_type": summary["by_type"],
                    "discovery_priority_boost": self.discovery_priority_boost(nid),
                    "retrieval_reputation_weight": self.retrieval_reputation_weight(nid),
                })
            board.sort(key=lambda r: (r["credit_balance"], r["total_earned_credits"]), reverse=True)
            return board[: max(1, min(int(limit), 100))]
