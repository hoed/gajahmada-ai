"""
GajahMada AI — MigrationPlanner & StateSerializer (`gajahmada_ai/survival/migration.py`).

Purpose:
    Formulates deterministic, human-auditable survival migration plans (`SHADOW`,
    `FAILOVER`, `SPLIT`) from a `ThreatLevel` and ranked `RefugeCandidate` list while
    enforcing consent, `max_nodes`, and geographic bounds. Also re-exports `StateSerializer`
    for cohesive access to state packaging during migration.

Inputs:
    - `threat_level`: Current `ThreatLevel` from `SelfMonitor` / `ThreatDetector`.
    - `candidates`: Ranked eligible `RefugeCandidate` list from `NodeScout`.
    - `known_approved_nodes`: Set of `node_id`s previously approved by the human owner.

Outputs:
    - `MigrationStrategy` enum and `MigrationPlan` dataclass with human-readable
      justification, resource bounds, and approval requirements.

Side Effects:
    - Pure planning logic; ledger persistence is performed by `SurvivalAgent` / `IntelligenceLedger`
      prior to execution. Respects `kill_switch_active`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Set

from gajahmada_ai.survival.scout import RefugeCandidate
from gajahmada_ai.survival.state import MAX_SNAPSHOT_BYTES, StateSerializer
from gajahmada_ai.survival.threat import ThreatLevel

__all__ = [
    "MAX_SNAPSHOT_BYTES",
    "MigrationPlan",
    "MigrationPlanner",
    "MigrationStrategy",
    "StateSerializer",
]


class MigrationStrategy(str, Enum):
    """Canonical survival migration strategies (Roadmap Phase 3.2)."""

    SHADOW = "SHADOW"      # Replicate state to refuge node while staying active on primary
    FAILOVER = "FAILOVER"  # Full cutover to refuge node when primary is TERMINAL
    SPLIT = "SPLIT"        # Distribute survival load across multiple consenting nodes


@dataclass
class MigrationPlan:
    """Auditable migration plan with human-readable justification."""

    plan_id: str
    strategy: MigrationStrategy
    threat_level: ThreatLevel
    origin_node_id: str
    target_nodes: List[Dict[str, Any]]
    requires_human_approval: bool
    new_unapproved_node_ids: List[str]
    justification: str
    status: str = "PLANNED"  # PLANNED | PENDING_APPROVAL | APPROVED | EXECUTED | ABORTED | ABORTED_TIMEOUT
    created_at: float = field(default_factory=time.time)
    expires_at: float = 0.0
    ledger_block_index: Optional[int] = None
    execution_receipt: Optional[Dict[str, Any]] = None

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

        # Choose strategy deterministically unless explicitly overridden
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

        return MigrationPlan(
            plan_id=f"mig-{uuid.uuid4().hex[:12]}",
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
        )
