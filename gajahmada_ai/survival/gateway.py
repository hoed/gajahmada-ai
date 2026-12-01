"""
GajahMada AI — Human Approval Gateway (`gajahmada_ai/survival/gateway.py`).

Purpose:
    Enforces Owner Supremacy & Human-in-the-Loop single-use approval for survival migrations.
    Pending migration approvals expire after `approval_timeout_seconds` (default 300s) to safe
    stay (`ABORTED_TIMEOUT`), and once consumed for transfer execution (`consume_approval`),
    an approval can NEVER be replayed or reused.
"""
from __future__ import annotations

from collections import deque
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional

import httpx

from gajahmada_ai.blockchain.intelligence_ledger import IntelligenceLedger, SurvivalEventType
from gajahmada_ai.security.logging import sanitize_text
from gajahmada_ai.security.ssrf import validate_peer_url
from gajahmada_ai.survival.migration import MigrationPlan

_TERMINAL_PLAN_STATES = frozenset({
    "MIGRATION_COMMITTED",
    "MIGRATION_FAILED",
    "ABORTED",
    "ABORTED_TIMEOUT",
})


class HumanApprovalGateway:
    """
    Human-in-the-loop single-use approval gateway for survival migrations.
    Honors non-negotiable `kill_switch_active`.
    """

    def __init__(
        self,
        ledger: IntelligenceLedger,
        webhook_url: Optional[str] = None,
        log_fn: Optional[Callable[[str, str], None]] = None,
    ):
        self.ledger = ledger
        self.webhook_url = (webhook_url or "").strip() or None
        self.log_fn = log_fn
        self.kill_switch_active: bool = False
        self._lock = threading.RLock()
        self._plans: Dict[str, MigrationPlan] = {}
        self._alerts: Deque[Dict[str, Any]] = deque(maxlen=100)

    def activate_kill_switch(self) -> None:
        """Non-negotiable owner kill switch: immediately abort all non-terminal pending/approved plans."""
        with self._lock:
            self.kill_switch_active = True
            for plan in list(self._plans.values()):
                if plan.status in ("PENDING_APPROVAL", "APPROVED", "PLANNED"):
                    plan.status = "ABORTED"
                    plan.approval_consumed = True

    def reset_kill_switch(self) -> None:
        with self._lock:
            self.kill_switch_active = False

    def _emit_alert(self, plan: MigrationPlan, event: str) -> None:
        alert = {
            "timestamp": round(time.time(), 4),
            "event": event,
            "plan_id": plan.plan_id,
            "strategy": plan.strategy.value,
            "threat_level": plan.threat_level.value,
            "target_node_ids": [t["node_id"] for t in plan.target_nodes],
            "expires_at": plan.expires_at,
            "justification": sanitize_text(plan.justification),
        }
        self._alerts.append(alert)
        if self.log_fn is not None:
            try:
                self.log_fn("WARN", f"[Survival Approval] {event} plan={plan.plan_id} strategy={plan.strategy.value}")
            except Exception:
                pass
        if self.webhook_url:
            ok, clean_url = validate_peer_url(self.webhook_url, allow_local=False)
            if ok:
                try:
                    with httpx.Client(timeout=3.0, follow_redirects=False) as client:
                        client.post(clean_url, json=alert)
                except Exception:
                    pass

    def submit_for_approval(self, plan: MigrationPlan) -> MigrationPlan:
        with self._lock:
            if self.kill_switch_active:
                raise PermissionError("Approval submission blocked: owner kill switch is active.")
            plan.status = "PENDING_APPROVAL"
            self._plans[plan.plan_id] = plan
            self._emit_alert(plan, "MIGRATION_APPROVAL_REQUIRED")
            return plan

    def register_preapproved_plan(self, plan: MigrationPlan) -> MigrationPlan:
        with self._lock:
            if self.kill_switch_active:
                raise PermissionError("Plan registration blocked: owner kill switch is active.")
            self._plans[plan.plan_id] = plan
            return plan

    def expire_timed_out_plans(self, now: Optional[float] = None) -> List[str]:
        """Default to safe action (stay / abort) when `now >= plan.expires_at`."""
        ts = float(now if now is not None else time.time())
        expired_ids: List[str] = []
        with self._lock:
            for pid, plan in list(self._plans.items()):
                if plan.status in ("PENDING_APPROVAL", "APPROVED") and not plan.approval_consumed and ts >= plan.expires_at:
                    blk = self.ledger.record_survival_event(
                        event_type=SurvivalEventType.MIGRATION_ABORTED,
                        content_reference=f"abort-timeout:{pid}",
                        metadata={
                            "plan_id": pid,
                            "reason": "approval_timeout_expired_safe_stay",
                            "expired_at": ts,
                        },
                    )
                    plan.status = "ABORTED_TIMEOUT"
                    plan.approval_consumed = True
                    plan.ledger_block_index = blk.index
                    expired_ids.append(pid)
                    self._emit_alert(plan, "MIGRATION_ABORTED_TIMEOUT")
        return expired_ids

    def approve(self, plan_id: str, actor: str = "admin", note: str = "", now: Optional[float] = None) -> MigrationPlan:
        """Explicit owner approval (`POST /api/v2/survival/approve`). Writes to ledger FIRST."""
        with self._lock:
            if self.kill_switch_active:
                raise PermissionError("Cannot approve migration while kill switch is active.")
            self.expire_timed_out_plans(now=now)
            plan = self._plans.get(plan_id)
            if plan is None:
                raise KeyError(f"Migration plan '{plan_id}' not found.")
            if plan.approval_consumed:
                raise PermissionError(f"Migration plan '{plan_id}' approval was already consumed and cannot be reused.")
            if plan.status != "PENDING_APPROVAL":
                raise ValueError(f"Migration plan '{plan_id}' is in state '{plan.status}' (not PENDING_APPROVAL).")

            blk = self.ledger.record_survival_event(
                event_type=SurvivalEventType.MIGRATION_APPROVED,
                content_reference=f"approve:{plan_id}",
                metadata={
                    "plan_id": plan_id,
                    "approved_by": actor,
                    "note": sanitize_text(note)[:200],
                    "target_node_ids": [t["node_id"] for t in plan.target_nodes],
                },
            )
            plan.status = "APPROVED"
            plan.ledger_block_index = blk.index
            self._emit_alert(plan, "MIGRATION_APPROVED")
            return plan

    def consume_approval(self, plan_id: str, now: Optional[float] = None) -> MigrationPlan:
        """
        Atomically consume a single-use `APPROVED` plan before transfer starts.
        Prevents replay/reuse of any pending or previously executed migration approval.
        """
        with self._lock:
            if self.kill_switch_active:
                raise PermissionError("Migration execution blocked: owner kill switch is active.")
            self.expire_timed_out_plans(now=now)
            plan = self._plans.get(plan_id)
            if plan is None:
                raise KeyError(f"Migration plan '{plan_id}' not found.")
            if plan.approval_consumed:
                raise PermissionError(
                    f"Refusing to reuse already-consumed migration approval for plan '{plan_id}' (status={plan.status})."
                )
            if plan.status != "APPROVED":
                raise PermissionError(f"Refusing to execute unapproved migration plan (status={plan.status}).")
            plan.approval_consumed = True
            plan.status = "MIGRATION_PREPARING"
            return plan

    def abort(self, plan_id: str, actor: str = "admin", reason: str = "owner_aborted") -> MigrationPlan:
        """Explicit owner abort (`POST /api/v2/survival/abort`). Writes to ledger FIRST."""
        with self._lock:
            plan = self._plans.get(plan_id)
            if plan is None:
                raise KeyError(f"Migration plan '{plan_id}' not found.")
            if plan.status in _TERMINAL_PLAN_STATES:
                return plan

            blk = self.ledger.record_survival_event(
                event_type=SurvivalEventType.MIGRATION_ABORTED,
                content_reference=f"abort:{plan_id}",
                metadata={
                    "plan_id": plan_id,
                    "aborted_by": actor,
                    "reason": sanitize_text(reason)[:200],
                },
            )
            plan.status = "ABORTED"
            plan.approval_consumed = True
            plan.ledger_block_index = blk.index
            self._emit_alert(plan, "MIGRATION_ABORTED")
            return plan

    def get_plan(self, plan_id: str) -> Optional[MigrationPlan]:
        self.expire_timed_out_plans()
        return self._plans.get(plan_id)

    def list_plans(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        self.expire_timed_out_plans()
        items = list(self._plans.values())
        if status:
            st = status.strip().upper()
            items = [p for p in items if p.status == st]
        return [p.to_dict() for p in items]

    def list_alerts(self, limit: int = 25) -> List[Dict[str, Any]]:
        return list(self._alerts)[-max(1, min(int(limit), 100)) :]
