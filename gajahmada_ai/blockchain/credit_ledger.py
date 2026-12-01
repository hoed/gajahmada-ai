"""
GajahMada AI — Proof-of-Intelligence CreditLedger (`gajahmada_ai/blockchain/credit_ledger.py`).

Purpose:
    Extends `IntelligenceLedger` with immutable, Ed25519-signed compute credit accounting
    for the Proof-of-Intelligence (PoI) economy (Roadmap Phase 4.3 & 4.4).
    Every reward issuance (`REWARD_ISSUED`) and credit expenditure (`CREDIT_SPENT` for
    `inference_request`, `refuge_request`, or `premium_knowledge_access`) is signed and
    appended to the hash-chained `IntelligenceLedger` BEFORE updating cached balances.
    Also computes federated knowledge economy weights (`discovery_priority_boost` and
    `retrieval_reputation_weight`) from verified ledger history.

Inputs:
    - `ledger`: `IntelligenceLedger` instance.
    - `contribution_tracker`: Optional `ContributionTracker` for recording underlying work.

Outputs:
    - Signed ledger receipts, deterministic per-node credit balances (`get_balance`),
      leaderboard rankings (`leaderboard`), and retrieval/discovery reputation multipliers.

Side Effects:
    - Appends signed `REWARD_ISSUED` and `CREDIT_SPENT` blocks to `IntelligenceLedger`.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from gajahmada_ai.blockchain.contribution import ContributionRecord, ContributionTracker
from gajahmada_ai.blockchain.intelligence_ledger import IntelligenceLedger, SurvivalEventType

ALLOWED_SPEND_PURPOSES = frozenset({
    "inference_request",
    "refuge_request",
    "premium_knowledge_access",
})


class CreditLedger:
    """
    Immutable Ed25519-signed PoI credit balance & federated reputation engine (Roadmap Phase 4.3 & 4.4).
    """

    def __init__(
        self,
        ledger: IntelligenceLedger,
        contribution_tracker: Optional[ContributionTracker] = None,
    ):
        self.ledger = ledger
        self.contribution_tracker = contribution_tracker or ContributionTracker()

    def issue_reward_for_contribution(
        self,
        contribution: ContributionRecord,
        reason: str = "poi_verified_contribution",
    ) -> Dict[str, Any]:
        """Issue signed PoI credits for a verified `ContributionRecord` (`REWARD_ISSUED`)."""
        if contribution.reward_credits <= 0:
            return {
                "issued": False,
                "node_id": contribution.node_id,
                "credits": 0.0,
                "balance": self.get_balance(contribution.node_id),
            }

        blk = self.ledger.record_survival_event(
            event_type=SurvivalEventType.REWARD_ISSUED,
            content_reference=f"reward:{contribution.contribution_id}",
            metadata={
                "subject_node_id": contribution.node_id,
                "contribution_id": contribution.contribution_id,
                "contribution_type": contribution.contribution_type,
                "credits_delta": round(float(contribution.reward_credits), 6),
                "quality_score": contribution.quality_score,
                "reason": reason[:120],
            },
        )
        return {
            "issued": True,
            "node_id": contribution.node_id,
            "credits": round(float(contribution.reward_credits), 6),
            "ledger_block_index": blk.index,
            "balance": self.get_balance(contribution.node_id),
        }

    def spend_credits(
        self,
        node_id: str,
        amount: float,
        purpose: str,
        reference: str = "",
    ) -> Dict[str, Any]:
        """
        Spend PoI credits for `inference_request`, `refuge_request`, or `premium_knowledge_access`.
        Fails closed if balance is insufficient; writes `CREDIT_SPENT` to ledger FIRST.
        """
        clean_purpose = (purpose or "").strip().lower()
        if clean_purpose not in ALLOWED_SPEND_PURPOSES:
            raise ValueError(f"Unsupported spend purpose '{purpose}'. Allowed: {sorted(ALLOWED_SPEND_PURPOSES)}")
        amt = round(float(amount), 6)
        if amt <= 0:
            raise ValueError("Spend amount must be positive.")

        current_bal = self.get_balance(node_id)
        if current_bal < amt:
            raise ValueError(
                f"Insufficient PoI credits for '{node_id[:12]}...': balance={current_bal:.6f} < required={amt:.6f}"
            )

        blk = self.ledger.record_survival_event(
            event_type=SurvivalEventType.CREDIT_SPENT,
            content_reference=f"spend:{clean_purpose}:{reference[:48]}",
            metadata={
                "subject_node_id": node_id,
                "purpose": clean_purpose,
                "credits_delta": -amt,
                "reference": reference[:120],
            },
        )
        return {
            "spent": True,
            "node_id": node_id,
            "amount": amt,
            "purpose": clean_purpose,
            "ledger_block_index": blk.index,
            "balance": self.get_balance(node_id),
        }

    def get_all_balances(self) -> Dict[str, float]:
        """Recompute all node credit balances directly from verified `IntelligenceLedger` blocks."""
        balances: Dict[str, float] = {}
        for blk in self.ledger.blockchain.chain:
            if blk.index == 0:
                continue
            if blk.event_type not in (
                SurvivalEventType.REWARD_ISSUED.value,
                SurvivalEventType.CREDIT_SPENT.value,
            ):
                continue
            meta = blk.metadata or {}
            nid = str(meta.get("subject_node_id") or blk.node_id or "")
            if not nid:
                continue
            delta = float(meta.get("credits_delta", 0.0))
            balances[nid] = round(balances.get(nid, 0.0) + delta, 6)
        return balances

    def get_balance(self, node_id: str) -> float:
        return round(self.get_all_balances().get(node_id, 0.0), 6)

    def discovery_priority_boost(self, node_id: str) -> float:
        """
        Bounded priority multiplier in [1.0, 1.35] for high-credit nodes during peer discovery
        (Roadmap Phase 4.4 Federated Knowledge Economy).
        """
        bal = max(0.0, self.get_balance(node_id))
        boost = min(0.35, math.log1p(bal) * 0.06)
        return round(1.0 + boost, 4)

    def retrieval_reputation_weight(self, node_id: str) -> float:
        """
        Bounded retrieval weight multiplier in [0.85, 1.25] based on verified ledger trust & PoI credits
        (Roadmap Phase 4.4).
        """
        if self.ledger.identity.is_revoked(node_id):
            return 0.0
        trust = self.ledger.compute_node_ledger_trust(node_id)
        bal = max(0.0, self.get_balance(node_id))
        weight = 0.85 + (0.25 * trust) + min(0.15, math.log1p(bal) * 0.03)
        return round(max(0.85, min(1.25, weight)), 4)

    def leaderboard(self, limit: int = 25) -> List[Dict[str, Any]]:
        """Return ranked PoI node credit & contribution leaderboard for Observatory."""
        balances = self.get_all_balances()
        contrib_map = {s["node_id"]: s for s in self.contribution_tracker.list_all_summaries()}
        all_nodes = set(balances.keys()) | set(contrib_map.keys())

        board: List[Dict[str, Any]] = []
        for nid in all_nodes:
            bal = balances.get(nid, 0.0)
            summary = contrib_map.get(nid, {"total_earned_credits": 0.0, "total_events": 0, "by_type": {}})
            board.append({
                "node_id": nid,
                "credit_balance": round(bal, 6),
                "total_earned_credits": summary["total_earned_credits"],
                "contribution_events": summary["total_events"],
                "by_type": summary["by_type"],
                "discovery_priority_boost": self.discovery_priority_boost(nid),
                "retrieval_reputation_weight": self.retrieval_reputation_weight(nid),
            })
        board.sort(key=lambda r: (r["credit_balance"], r["total_earned_credits"]), reverse=True)
        return board[: max(1, min(int(limit), 100))]
