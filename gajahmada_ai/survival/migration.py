"""
GajahMada AI — MigrationPlanner & State Lifecycle (`gajahmada_ai/survival/migration.py`).

Purpose:
    Formulates deterministic, human-auditable survival migration plans (`SHADOW`,
    `FAILOVER`, `SPLIT`) with deterministic idempotent per-target `migration_tx_ids`,
    single-use approval state tracking, and truthful runtime status transitions:
      `PENDING_APPROVAL` / `APPROVED` -> `MIGRATION_PREPARING` -> `MIGRATION_TRANSFERRING`
      -> `MIGRATION_VERIFIED` -> `MIGRATION_COMMITTED` (or `MIGRATION_FAILED` / `ABORTED`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Set

from gajahmada_ai.survival.scout import RefugeCandidate
from gajahmada_ai.survival.state import MAX_SNAPSHOT_BYTES, RefugeGuestVault, StateSerializer
from gajahmada_ai.survival.threat import ThreatLevel

__all__ = [
    "MAX_SNAPSHOT_BYTES",
    "MigrationPlan",
    "MigrationPlanner",
    "MigrationStrategy",
    "RefugeGuestVault",
    "StateSerializer",
]


class MigrationStrategy(str, Enum):
    """Canonical survival migration strategies (Roadmap Phase 3.2)."""

    SHADOW = "SHADOW"      # Replicate state to refuge node while staying active on primary
    FAILOVER = "FAILOVER"  # Full cutover to refuge node when primary is TERMINAL (only after verified commit)
    SPLIT = "SPLIT"        # Distribute survival load across multiple consenting nodes


def derive_migration_tx_id(origin_node_id: str, plan_id: str, target_node_id: str) -> str:
    """Deterministic idempotent transaction ID per `(origin_node_id, plan_id, target_node_id)`."""
    digest = hashlib.sha256(
        f"migtx-v27|{origin_node_id}|{plan_id}|{target_node_id}".encode("utf-8")
    ).hexdigest()[:24]
    return f"mtx-{digest}"


@dataclass
class MigrationPlan:
    """Auditable migration plan with idempotent transaction IDs and cryptographic receipts."""

    plan_id: str
    strategy: MigrationStrategy
    threat_level: ThreatLevel
    origin_node_id: str
    target_nodes: List[Dict[str, Any]]
    requires_human_approval: bool
    new_unapproved_node_ids: List[str]
    justification: str
    status: str = "PLANNED"
    created_at: float = field(default_factory=time.time)
    expires_at: float = 0.0
    approval_consumed: bool = False
    migration_tx_ids: Dict[str, str] = field(default_factory=dict)
    verified_acks: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    commit_acks: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    failure_reason: Optional[str] = None
    ledger_block_index: Optional[int] = None
    execution_receipt: Optional[Dict[str, Any]] = None

    @property
    def is_committed(self) -> bool:
        return self.status == "MIGRATION_COMMITTED"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "strategy": self.strategy.value,
            "threat_level": self.threat_level.value,
            "origin_node_id": self.origin_node_id,
            "target_nodes": list(self.target_nodes),
            "requires_human_approval": self.requires_human_approval,
            "new_unapproved_node_ids": list(self.new_unapproved_node_ids),
            "justification": self.justification,
            "status": self.status,
            "committed": self.is_committed,
            "approval_consumed": self.approval_consumed,
            "migration_tx_ids": dict(self.migration_tx_ids),
            "verified_acks": dict(self.verified_acks),
            "commit_acks": dict(self.commit_acks),
            "failure_reason": self.failure_reason,
            "created_at": round(self.created_at, 4),
            "expires_at": round(self.expires_at, 4),
            "ledger_block_index": self.ledger_block_index,
            "execution_receipt": self.execution_receipt,
        }


class MigrationPlanner:
    """
    Deterministic migration planner (Roadmap Phase 3.2).
    Never plans migration when `threat_level == NOMINAL` or `kill_switch_active == True`.
    """

    def __init__(self, origin_node_id: str):
        self.origin_node_id = origin_node_id
        self.kill_switch_active: bool = False

    def activate_kill_switch(self) -> None:
        """Non-negotiable owner kill switch."""
        self.kill_switch_active = True

    def reset_kill_switch(self) -> None:
        self.kill_switch_active = False

    def create_plan(
        self,
        *,
        threat_level: ThreatLevel,
        candidates: Sequence[RefugeCandidate],
        known_approved_nodes: Optional[Set[str]] = None,
        active_node_count: int = 1,
        max_nodes: int = 10,
        require_human_approval_for_new: bool = True,
        approval_timeout_seconds: int = 300,
        reasons: Optional[Sequence[str]] = None,
        preferred_strategy: Optional[MigrationStrategy] = None,
        now: Optional[float] = None,
    ) -> Optional[MigrationPlan]:
        if self.kill_switch_active:
            raise PermissionError("Migration planning blocked: owner kill switch is active.")
        if threat_level < ThreatLevel.WARNING:
            return None

        remaining_slots = max(0, int(max_nodes) - int(active_node_count))
        if remaining_slots <= 0:
            return None

        eligible = [c for c in candidates if c.eligible and c.allow_refuge]
        if not eligible:
            return None

        if preferred_strategy is not None:
            strategy = preferred_strategy
        elif threat_level == ThreatLevel.TERMINAL:
            strategy = MigrationStrategy.FAILOVER
        elif threat_level == ThreatLevel.CRITICAL and len(eligible) >= 2 and remaining_slots >= 2:
            strategy = MigrationStrategy.SPLIT
        else:
            strategy = MigrationStrategy.SHADOW

        target_count = min(len(eligible), remaining_slots, 2 if strategy == MigrationStrategy.SPLIT else 1)
        chosen = list(eligible[:target_count])

        approved_set = known_approved_nodes or set()
        new_nodes = [c.node_id for c in chosen if c.node_id not in approved_set]
        needs_approval = bool(require_human_approval_for_new and len(new_nodes) > 0)

        ts = float(now if now is not None else time.time())
        reason_str = "; ".join(reasons) if reasons else f"Ancaman level {threat_level.value} terdeteksi."
        target_summary = ", ".join(
            f"{c.node_name} ({c.node_id[:10]}..., skor={c.suitability_score:.2f}, batas={c.resource_limit_percent}%)"
            for c in chosen
        )
        justification = (
            f"Strategi {strategy.value} dipilih karena {reason_str} "
            f"Kandidat refuge ber-consent: {target_summary}. "
            f"{'Menunggu persetujuan eksplisit pemilik sebelum migrasi ke node baru.' if needs_approval else 'Seluruh node tujuan sudah disetujui sebelumnya.'}"
        )

        plan_id = f"mig-{uuid.uuid4().hex[:12]}"
        tx_ids = {
            c.node_id: derive_migration_tx_id(self.origin_node_id, plan_id, c.node_id)
            for c in chosen
        }
        return MigrationPlan(
            plan_id=plan_id,
            strategy=strategy,
            threat_level=threat_level,
            origin_node_id=self.origin_node_id,
            target_nodes=[c.to_dict() for c in chosen],
            requires_human_approval=needs_approval,
            new_unapproved_node_ids=new_nodes,
            justification=justification,
            status="PENDING_APPROVAL" if needs_approval else "APPROVED",
            created_at=ts,
            expires_at=ts + float(approval_timeout_seconds),
            migration_tx_ids=tx_ids,
        )
