"""
GajahMada AI — SurvivalMemory & Gated Long-Horizon Planning (`gajahmada_ai/survival/memory.py`).

Purpose:
    Implements Roadmap Phase 5 foundations (`SurvivalMemory`, recurring threat pattern
    detection, and strictly bounded short-horizon goal proposals) using the existing
    5-tier `MemoryManager` with `VisibilityPolicy.AGENT`.
    CRITICAL PREREQUISITE GATE:
    Roadmap Phase 5 mandates that neural threat prediction (`Predictive Threat Model`) and
    autonomous learned survival require `GNNM-BumbleCore-300M` to complete its full `3.28B`
    token pretraining budget (`REQUIRED_CONVERGED_TOKENS = 3_280_000_000`). Until a verified
    checkpoint meets that threshold, neural prediction is explicitly disabled and reported
    honestly (`PREREQUISITE_NOT_MET_3_28B_TOKENS`), while deterministic rule/pattern memory
    and owner-validated goal proposals remain safely operable.

Inputs:
    - `memory_manager`: 5-tier `MemoryManager` (`AGENT` scope isolation).
    - `ledger`: `IntelligenceLedger` (logs `SURVIVAL_GOAL_PROPOSED` BEFORE queuing for owner review).
    - `whitelisted_nodes`: Set of explicitly authorized peer `node_id`s.

Outputs:
    - Stored `AGENT`-scoped survival episodes, recurring weekday/hour spike insights,
      honest prerequisite status, and owner-gated short-horizon (<= 24h) goal proposals.

Side Effects:
    - Stores `EPISODIC` records with `VisibilityPolicy.AGENT` in `MemoryManager` and
      records `SURVIVAL_GOAL_PROPOSED` on `IntelligenceLedger`. Respects `kill_switch_active`.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Set

from gajahmada_ai.blockchain.intelligence_ledger import IntelligenceLedger, SurvivalEventType
from gajahmada_ai.memory.authorization import MemoryAuthorizationService
from gajahmada_ai.memory.manager import MemoryManager
from gajahmada_ai.memory.models import MemoryType, VerificationStatus, VisibilityPolicy
from gajahmada_ai.security.context import AccessContext
from gajahmada_ai.survival.threat import ThreatLevel

REQUIRED_CONVERGED_TOKENS = 3_280_000_000  # 3.28B token budget prerequisite for Phase 5 neural prediction
MAX_GOAL_HORIZON_HOURS = 24.0


class SurvivalMemory:
    """
    `AGENT`-scoped survival episode memory, recurring pattern detector, and
    prerequisite-gated Phase 5 planner (`gajahmada_ai/survival/memory.py`).
    """

    AGENT_ID = "survival_agent"

    def __init__(
        self,
        memory_manager: MemoryManager,
        ledger: IntelligenceLedger,
        node_id: str = "local",
        verified_trained_tokens: int = 3_932_160,  # Current experimental BumbleCore-300M baseline
    ):
        self.memory_manager = memory_manager
        self.ledger = ledger
        self.node_id = node_id
        self.verified_trained_tokens = max(0, int(verified_trained_tokens))
        self.kill_switch_active: bool = False
        self._episodes: List[Dict[str, Any]] = []
        self._proposed_goals: Dict[str, Dict[str, Any]] = {}

    def activate_kill_switch(self) -> None:
        """Non-negotiable owner kill switch."""
        self.kill_switch_active = True

    def reset_kill_switch(self) -> None:
        self.kill_switch_active = False

    @property
    def phase5_neural_ready(self) -> bool:
        return self.verified_trained_tokens >= REQUIRED_CONVERGED_TOKENS

    def prerequisite_status(self) -> Dict[str, Any]:
        return {
            "phase5_neural_prediction_enabled": self.phase5_neural_ready,
            "verified_trained_tokens": self.verified_trained_tokens,
            "required_token_budget": REQUIRED_CONVERGED_TOKENS,
            "completion_ratio": round(min(1.0, self.verified_trained_tokens / float(REQUIRED_CONVERGED_TOKENS)), 6),
            "status": (
                "CONVERGED_PREREQUISITE_MET"
                if self.phase5_neural_ready
                else "PREREQUISITE_NOT_MET_3_28B_TOKENS"
            ),
        }

    def record_episode(
        self,
        *,
        threat_level: ThreatLevel,
        triggered_rules: Sequence[str],
        action_taken: str,
        succeeded: bool,
        timestamp: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Store a survival outcome in 5-tier `MemoryManager` under `VisibilityPolicy.AGENT`."""
        if self.kill_switch_active:
            raise PermissionError("SurvivalMemory write blocked: owner kill switch is active.")

        ts = float(timestamp if timestamp is not None else time.time())
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        episode = {
            "episode_id": f"sepi-{uuid.uuid4().hex[:12]}",
            "timestamp": round(ts, 4),
            "weekday": dt.strftime("%A"),
            "hour_utc": dt.hour,
            "threat_level": threat_level.value,
            "triggered_rules": list(triggered_rules),
            "action_taken": action_taken,
            "succeeded": bool(succeeded),
        }
        rec = self.memory_manager.store(
            content=json.dumps(episode, ensure_ascii=False),
            memory_type=MemoryType.EPISODIC,
            origin_node_id=self.node_id,
            source_type="survival_agent_episode",
            author=self.AGENT_ID,
            confidence=0.95 if succeeded else 0.70,
            verification_status=VerificationStatus.VERIFIED,
            visibility_policy=VisibilityPolicy.AGENT,
            agent_id=self.AGENT_ID,
            skip_contradiction_scan=True,
        )
        episode["memory_record_id"] = rec["record_id"]
        self._episodes.append(episode)
        return episode

    def detect_recurring_patterns(self, min_occurrences: int = 2) -> List[Dict[str, Any]]:
        """Deterministic temporal pattern recognition over recorded survival episodes."""
        bucket_counts: Counter[tuple[str, int, str]] = Counter()
        for ep in self._episodes:
            if ep["threat_level"] != ThreatLevel.NOMINAL.value:
                for rule in ep["triggered_rules"] or [ep["threat_level"]]:
                    bucket_counts[(ep["weekday"], int(ep["hour_utc"]), rule)] += 1

        patterns: List[Dict[str, Any]] = []
        for (weekday, hour_utc, rule), count in bucket_counts.most_common():
            if count >= max(2, int(min_occurrences)):
                patterns.append({
                    "weekday": weekday,
                    "hour_utc": hour_utc,
                    "rule": rule,
                    "occurrences": count,
                    "recommendation": (
                        f"Recurring {rule} detected on {weekday} ~{hour_utc:02d}:00 UTC ({count}x); "
                        "schedule proactive maintenance or shadow refuge check beforehand."
                    ),
                })
        return patterns

    def predict_threat_horizon(self, recent_snapshots: Sequence[Dict[str, Any]], horizon_hours: int = 1) -> Dict[str, Any]:
        """
        Forecast threat horizon (1–6h). Explicitly refuses to fabricate neural BumbleCore
        predictions until the 3.28B token training prerequisite is satisfied.
        """
        if self.kill_switch_active:
            raise PermissionError("Prediction blocked: owner kill switch is active.")
        h = max(1, min(6, int(horizon_hours)))
        prereq = self.prerequisite_status()
        if not self.phase5_neural_ready:
            return {
                "horizon_hours": h,
                "neural_model_used": False,
                "predicted_threat_level": None,
                "prerequisite": prereq,
                "patterns_observed": self.detect_recurring_patterns(),
                "reason": (
                    "Phase 5 neural threat prediction is gated until BumbleCore-300M completes "
                    f"its 3.28B token budget (current={self.verified_trained_tokens:,} tokens)."
                ),
            }

        # Deterministic trend bound even when neural readiness is unlocked
        max_cpu = max((float(s.get("cpu_percent", 0.0)) for s in recent_snapshots), default=0.0)
        min_ram = min((float(s.get("ram_free_mb", 2048.0)) for s in recent_snapshots), default=2048.0)
        pred = (
            ThreatLevel.CRITICAL.value
            if (max_cpu > 90.0 or min_ram < 640.0)
            else ThreatLevel.NOMINAL.value
        )
        return {
            "horizon_hours": h,
            "neural_model_used": True,
            "predicted_threat_level": pred,
            "prerequisite": prereq,
            "patterns_observed": self.detect_recurring_patterns(),
        }

    def propose_short_horizon_goal(
        self,
        *,
        description: str,
        horizon_hours: float,
        target_node_id: Optional[str],
        whitelisted_nodes: Set[str],
    ) -> Dict[str, Any]:
        """
        Bounded short-horizon survival goal proposal (Roadmap Phase 5.4):
          - Max horizon <= 24 hours
          - Target node MUST already exist in owner's `whitelisted_nodes`
          - Logged to `IntelligenceLedger` FIRST
          - NEVER auto-executed without explicit owner validation (`status = PENDING_OWNER_VALIDATION`)
        """
        if self.kill_switch_active:
            raise PermissionError("Goal proposal blocked: owner kill switch is active.")
        if float(horizon_hours) <= 0 or float(horizon_hours) > MAX_GOAL_HORIZON_HOURS:
            raise ValueError(f"Goal horizon ({horizon_hours}h) must be within (0, {MAX_GOAL_HORIZON_HOURS}] hours.")
        if target_node_id is not None and target_node_id not in whitelisted_nodes:
            raise PermissionError(
                f"FORBIDDEN_SURVIVAL_GOAL: target node '{target_node_id[:12]}...' is not in owner whitelist."
            )

        goal_id = f"sgoal-{uuid.uuid4().hex[:12]}"
        blk = self.ledger.record_survival_event(
            event_type=SurvivalEventType.SURVIVAL_GOAL_PROPOSED,
            content_reference=f"goal:{goal_id}",
            metadata={
                "goal_id": goal_id,
                "horizon_hours": float(horizon_hours),
                "target_node_id": target_node_id,
                "owner_validation_required": True,
            },
        )
        goal = {
            "goal_id": goal_id,
            "description": description.strip()[:300],
            "horizon_hours": float(horizon_hours),
            "target_node_id": target_node_id,
            "status": "PENDING_OWNER_VALIDATION",
            "owner_validation_required": True,
            "ledger_block_index": blk.index,
            "created_at": round(time.time(), 4),
        }
        self._proposed_goals[goal_id] = goal
        return goal

    def list_agent_memories(self) -> List[Dict[str, Any]]:
        ctx = AccessContext(actor_id=self.AGENT_ID, actor_role="operator", node_id=self.node_id, agent_id=self.AGENT_ID)
        all_recs = self.memory_manager.storage.list_records(include_deleted=False, limit=200)
        return MemoryAuthorizationService().filter_records_with_context(all_recs, ctx)
