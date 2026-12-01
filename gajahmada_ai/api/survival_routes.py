"""
GajahMada AI — Survival Intelligence & PoI Blockchain API Routes (`gajahmada_ai/api/survival_routes.py`).

Purpose:
    Exposes the 8 REST endpoints defined in the Survival Intelligence & Distributed Blockchain Roadmap:
      - GET  /api/v2/survival/status            (Public — sanitized survival status & ThreatLevel)
      - GET  /api/v2/survival/health-history    (Operator — historical health snapshots & threats)
      - GET  /api/v2/survival/peers             (Operator — refuge candidate evaluation & trust scores)
      - POST /api/v2/survival/approve           (Admin — approve & execute pending migration plan)
      - POST /api/v2/survival/abort             (Admin — abort pending migration plan)
      - POST /api/v2/survival/shutdown          (Admin — non-negotiable owner kill switch: hard/soft)
      - GET  /api/v2/blockchain/contributions   (Operator — node PoI contributions & credit leaderboard)
      - GET  /api/v2/blockchain/ledger          (Operator — verified IntelligenceLedger audit trail)

Inputs:
    - `get_runtime`: Callable returning initialized runtime dictionary from `api/server.py`.
    - Authenticated `Request` headers (`X-API-Key` / `Authorization: Bearer`) via `AuthManager`.

Outputs:
    - Structured JSON telemetry, approval/abort receipts, kill-switch confirmations, and PoI balances.

Side Effects:
    - Approval, abort, and shutdown endpoints write signed blocks to `IntelligenceLedger` BEFORE
      mutating `SurvivalAgent` state, and record security audit events via `SecurityAuditLogger`.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field


class SurvivalApproveRequest(BaseModel):
    plan_id: str = Field(..., min_length=4, max_length=64)
    note: str = Field(default="", max_length=240)


class SurvivalAbortRequest(BaseModel):
    plan_id: str = Field(..., min_length=4, max_length=64)
    reason: str = Field(default="owner_aborted", max_length=240)


class SurvivalShutdownRequest(BaseModel):
    mode: str = Field(default="hard", pattern="^(hard|soft)$")
    reason: str = Field(default="owner_kill_switch", max_length=240)


def create_survival_router(get_runtime: Callable[[], Dict[str, Any]]) -> APIRouter:
    router = APIRouter(prefix="/api/v2", tags=["GajahMada Survival Intelligence & PoI Blockchain"])

    # ── 1. Public Survival Status ─────────────────────────────────────────────
    @router.get("/survival/status")
    def get_survival_status(request: Request):
        rt = get_runtime()
        auth = rt["auth"]
        actor = auth.resolve_optional_actor(request)
        privileged = actor.get("role") in ("admin", "operator")

        agent = rt["survival_agent"]
        surv_mem = rt["survival_memory"]
        summary = agent.status_summary()

        # Refresh live snapshot passively (without spamming ledger blocks on public GET)
        snap = agent.monitor.collect_snapshot(record_health_report=False)
        health_dict = snap.to_dict()
        threat_lvl = health_dict["threat_level"]

        if not privileged:
            # Redact raw node/target lists on unauthenticated public view
            return {
                "status": "SHUTDOWN_ACTIVE" if summary["kill_switch_active"] else "ACTIVE",
                "kill_switch_active": summary["kill_switch_active"],
                "threat_level": threat_lvl,
                "visual_alert": threat_lvl in ("WARNING", "CRITICAL", "TERMINAL"),
                "health_score": health_dict["health_score"],
                "hard_limits": summary["hard_limits"],
                "local_consent": {
                    "allow_refuge": summary["local_consent"]["allow_refuge"],
                    "jurisdiction": summary["local_consent"]["jurisdiction"],
                },
                "pending_approvals_count": summary["pending_approvals_count"],
                "active_refuge_nodes_count": len(summary["active_refuge_nodes"]),
                "phase5_prerequisite": surv_mem.prerequisite_status(),
            }

        return {
            "status": "SHUTDOWN_ACTIVE" if summary["kill_switch_active"] else "ACTIVE",
            "threat_level": threat_lvl,
            "visual_alert": threat_lvl in ("WARNING", "CRITICAL", "TERMINAL"),
            **summary,
            "health": health_dict,
            "phase5_prerequisite": surv_mem.prerequisite_status(),
            "recurring_patterns": surv_mem.detect_recurring_patterns(),
        }

    # ── 2. Operator Health History ────────────────────────────────────────────
    @router.get("/survival/health-history")
    def get_survival_health_history(request: Request, limit: int = Query(default=50, ge=1, le=200)):
        rt = get_runtime()
        rt["auth"].authenticate_request(request, required_capability="agent:read")
        monitor = rt["survival_agent"].monitor
        history = monitor.get_history(limit=limit)
        return {
            "count": len(history),
            "kill_switch_active": monitor.kill_switch_active,
            "history": history,
        }

    # ── 3. Operator Refuge Peer Candidates ────────────────────────────────────
    @router.get("/survival/peers")
    def get_survival_peers(request: Request):
        rt = get_runtime()
        rt["auth"].authenticate_request(request, required_capability="agent:read")
        agent = rt["survival_agent"]
        candidates = [
            c.to_dict()
            for c in agent.scout.evaluate_all_peers(
                allowed_jurisdictions=agent.HARD_LIMITS["geographic_bound"]
            )
        ]
        return {
            "count": len(candidates),
            "eligible_count": sum(1 for c in candidates if c["eligible"]),
            "geographic_bound": list(agent.HARD_LIMITS["geographic_bound"]),
            "local_consent": agent.scout.local_consent.to_dict(),
            "peers": candidates,
        }

    # ── 4. Admin Approve Pending Migration ────────────────────────────────────
    @router.post("/survival/approve")
    def approve_survival_migration(req: SurvivalApproveRequest, request: Request):
        rt = get_runtime()
        actor = rt["auth"].authenticate_request(request, required_capability="system:admin")
        agent = rt["survival_agent"]
        try:
            plan = agent.approve_and_execute(
                plan_id=req.plan_id,
                actor=actor.get("actor", "admin"),
                note=req.note,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (PermissionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if rt.get("audit_logger") is not None:
            rt["audit_logger"].record(
                event_type="SURVIVAL_MIGRATION_APPROVED",
                severity="INFO",
                actor=actor.get("actor", "admin"),
                action="POST /api/v2/survival/approve",
                outcome="EXECUTED",
                details={"plan_id": plan.plan_id, "strategy": plan.strategy.value},
            )
        return {"status": "approved_and_executed", "plan": plan.to_dict()}

    # ── 5. Admin Abort Pending Migration ──────────────────────────────────────
    @router.post("/survival/abort")
    def abort_survival_migration(req: SurvivalAbortRequest, request: Request):
        rt = get_runtime()
        actor = rt["auth"].authenticate_request(request, required_capability="system:admin")
        agent = rt["survival_agent"]
        try:
            plan = agent.abort_plan(
                plan_id=req.plan_id,
                actor=actor.get("actor", "admin"),
                reason=req.reason,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if rt.get("audit_logger") is not None:
            rt["audit_logger"].record(
                event_type="SURVIVAL_MIGRATION_ABORTED",
                severity="WARN",
                actor=actor.get("actor", "admin"),
                action="POST /api/v2/survival/abort",
                outcome="ABORTED",
                details={"plan_id": plan.plan_id, "reason": req.reason},
            )
        return {"status": "aborted", "plan": plan.to_dict()}

    # ── 6. Admin Owner Kill Switch (Non-Negotiable) ───────────────────────────
    @router.post("/survival/shutdown")
    async def shutdown_survival_agent(req: SurvivalShutdownRequest, request: Request):
        rt = get_runtime()
        actor = rt["auth"].authenticate_request(request, required_capability="system:admin")
        agent = rt["survival_agent"]
        surv_mem = rt["survival_memory"]
        surv_mem.activate_kill_switch()

        receipt = await agent.shutdown(
            mode=req.mode,
            actor=actor.get("actor", "admin"),
            reason=req.reason,
        )
        if rt.get("audit_logger") is not None:
            rt["audit_logger"].record(
                event_type="SURVIVAL_KILL_SWITCH_ACTIVATED",
                severity="CRITICAL",
                actor=actor.get("actor", "admin"),
                action="POST /api/v2/survival/shutdown",
                outcome="SHUTDOWN_ACTIVE",
                details={"mode": req.mode, "ledger_block_index": receipt["ledger_block_index"]},
            )
        return receipt

    # ── 7. Operator PoI Contributions & Credit Leaderboard ────────────────────
    @router.get("/blockchain/contributions")
    def get_blockchain_contributions(request: Request, limit: int = Query(default=25, ge=1, le=100)):
        rt = get_runtime()
        rt["auth"].authenticate_request(request, required_capability="agent:read")
        credit_ledger = rt["credit_ledger"]
        board = credit_ledger.leaderboard(limit=limit)
        return {
            "count": len(board),
            "local_node_id": rt["identity"].node_id,
            "local_balance": credit_ledger.get_balance(rt["identity"].node_id),
            "leaderboard": board,
        }

    # ── 8. Operator IntelligenceLedger Audit Trail ────────────────────────────
    @router.get("/blockchain/ledger")
    def get_intelligence_ledger(
        request: Request,
        event_type: Optional[str] = Query(default=None),
        node_id: Optional[str] = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ):
        rt = get_runtime()
        rt["auth"].authenticate_request(request, required_capability="agent:read")
        intel_ledger = rt["intelligence_ledger"]
        ev_filter = [event_type] if event_type else None
        events = intel_ledger.list_events(event_types=ev_filter, node_id=node_id, limit=limit)
        return {
            "integrity": intel_ledger.verify_integrity(),
            "count": len(events),
            "events": events,
        }

    return router
