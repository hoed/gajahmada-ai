"""
GajahMada AI — IntelligenceLedger (`gajahmada_ai/blockchain/intelligence_ledger.py`).

Purpose:
    Extends the tamper-evident `AIBlockchain` event ledger with survival-intelligence and
    Proof-of-Intelligence (PoI) event types. Enforces the non-negotiable Transparency rule:
    every survival detection, migration plan/approval/abort, node join, reward issuance,
    and kill-switch activation MUST be recorded and Ed25519-signed on the hash-chained
    ledger BEFORE execution.

Inputs:
    - `blockchain`: Existing `AIBlockchain` instance (shared node ledger) or storage path.
    - `identity`: `NodeIdentity` providing Ed25519 signing and `node_id`.
    - Typed event payloads (`event_type`, `content_reference`, `metadata`).

Outputs:
    - Cryptographically signed, hash-chained `Block` instances and filtered audit queries
      (`list_events`, `get_node_trust_history`, `verify_integrity`).

Side Effects:
    - Appends signed schema-v2 `Block` records to the underlying `AIBlockchain` and
      atomically persists to disk when `storage_path` is configured.
"""
from __future__ import annotations

from enum import Enum
import time
from typing import Any, Dict, List, Optional, Sequence

from gajahmada_ai.blockchain.chain import AIBlockchain, Block
from gajahmada_ai.security.crypto import NodeIdentity


class SurvivalEventType(str, Enum):
    """Canonical event types for Survival Intelligence & PoI Blockchain operations."""

    HEALTH_REPORT = "HEALTH_REPORT"
    THREAT_DETECTED = "THREAT_DETECTED"
    MIGRATION_PLANNED = "MIGRATION_PLANNED"
    MIGRATION_APPROVED = "MIGRATION_APPROVED"
    MIGRATION_ABORTED = "MIGRATION_ABORTED"
    MIGRATION_INITIATED = "MIGRATION_INITIATED"
    MIGRATION_VERIFIED = "MIGRATION_VERIFIED"
    MIGRATION_COMMITTED = "MIGRATION_COMMITTED"
    MIGRATION_FAILED = "MIGRATION_FAILED"
    NODE_JOINED = "NODE_JOINED"
    REWARD_ISSUED = "REWARD_ISSUED"
    REWARD_REVERSED = "REWARD_REVERSED"
    CREDIT_SPENT = "CREDIT_SPENT"
    CREDIT_ADJUSTED = "CREDIT_ADJUSTED"
    KILL_SWITCH_ACTIVATED = "KILL_SWITCH_ACTIVATED"
    SURVIVAL_GOAL_PROPOSED = "SURVIVAL_GOAL_PROPOSED"


SURVIVAL_EVENT_VALUES = frozenset(e.value for e in SurvivalEventType)


class IntelligenceLedger:
    """
    Extension wrapper over `AIBlockchain` for immutable, Ed25519-signed survival & PoI events.
    Preserves backward compatibility with existing ledger blocks while adding survival queries
    and historical trust-score derivation.
    """

    def __init__(
        self,
        blockchain: Optional[AIBlockchain] = None,
        identity: Optional[NodeIdentity] = None,
        storage_path: Optional[str] = None,
    ):
        self.blockchain = blockchain if blockchain is not None else AIBlockchain(storage_path=storage_path)
        self.identity = identity if identity is not None else NodeIdentity(key_path=None)

    def record_survival_event(
        self,
        event_type: SurvivalEventType | str,
        content_reference: str,
        metadata: Optional[Dict[str, Any]] = None,
        signer: Optional[NodeIdentity] = None,
    ) -> Block:
        """
        Append an Ed25519-signed survival or PoI event to the hash-chained ledger.
        Must be called BEFORE executing any state-changing survival action.
        """
        ev_str = event_type.value if isinstance(event_type, SurvivalEventType) else str(event_type).strip().upper()
        if ev_str not in SURVIVAL_EVENT_VALUES:
            raise ValueError(f"Unsupported SurvivalEventType: '{ev_str}'")

        active_signer = signer or self.identity
        enriched_meta: Dict[str, Any] = {
            "ledger_domain": "survival_intelligence",
            "recorded_at": round(time.time(), 4),
            **(metadata or {}),
        }
        # AIBlockchain.record_event accepts string or Enum via `isinstance(..., LedgerEventType)` check
        return self.blockchain.record_event(
            event_type=ev_str,  # type: ignore[arg-type]
            content_reference=content_reference,
            identity=active_signer,
            metadata=enriched_meta,
        )

    def list_events(
        self,
        event_types: Optional[Sequence[str]] = None,
        node_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Return recent signed ledger blocks matching optional event_type and node_id filters."""
        allowed_types = (
            {t.value if isinstance(t, SurvivalEventType) else str(t).upper() for t in event_types}
            if event_types
            else None
        )
        matched: List[Dict[str, Any]] = []
        for blk in self.blockchain.chain:
            if blk.index == 0:
                continue
            if allowed_types is not None and blk.event_type not in allowed_types:
                continue
            if node_id and blk.node_id != node_id and (blk.metadata or {}).get("target_node_id") != node_id:
                continue
            matched.append(blk.to_dict())
        return matched[-max(1, min(int(limit), 500)) :]

    def compute_node_ledger_trust(self, node_id: str, base_score: float = 0.60) -> float:
        """
        Deterministic ledger-backed trust score in [0.0, 1.0] based on verified historical events.
        Rewards successful contributions/joins/health reports and penalizes revocations/aborts.
        """
        if not node_id:
            return 0.0
        if self.identity.is_revoked(node_id):
            return 0.0

        score = float(base_score)
        for blk in self.blockchain.chain:
            if blk.index == 0:
                continue
            meta = blk.metadata or {}
            subject_node = meta.get("subject_node_id") or blk.node_id
            if subject_node != node_id:
                continue
            if blk.event_type == SurvivalEventType.NODE_JOINED.value:
                score += 0.08
            elif blk.event_type == SurvivalEventType.REWARD_ISSUED.value:
                score += 0.05
            elif blk.event_type == SurvivalEventType.HEALTH_REPORT.value:
                if meta.get("threat_level") == "NOMINAL":
                    score += 0.01
            elif blk.event_type == SurvivalEventType.MIGRATION_ABORTED.value:
                if meta.get("reason") == "peer_consent_denied":
                    score -= 0.05
        return round(max(0.0, min(1.0, score)), 4)

    def verify_integrity(self) -> Dict[str, Any]:
        valid = self.blockchain.is_chain_valid(verify_signatures=True)
        return {
            "valid": valid,
            "status": self.blockchain.status,
            "height": len(self.blockchain.chain),
            "survival_events_count": len(self.list_events(event_types=list(SURVIVAL_EVENT_VALUES), limit=500)),
            "corruption_error": self.blockchain.corruption_error,
        }
