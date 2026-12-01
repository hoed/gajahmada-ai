"""
GajahMada AI — Survival Intelligence & PoI Blockchain API Routes (`gajahmada_ai/api/survival_routes.py`).

Purpose:
    Exposes REST endpoints for Survival Intelligence, authenticated GIP/2.0 distributed
    migration control, recovery, and PoI Blockchain observability:
      - GET  /api/v2/survival/status            (Public — truthful runtime_state & ThreatLevel)
      - GET  /api/v2/survival/health-history    (Operator — historical health snapshots & threats)
      - GET  /api/v2/survival/peers             (Operator — refuge candidate evaluation & trust scores)
      - POST /api/v2/survival/peers/profile     (Admin — register peer refuge capability profile)
      - POST /api/v2/survival/assess            (Admin — trigger survival assessment & planning cycle)
      - POST /api/v2/survival/approve           (Admin — approve & execute real GIP/2.0 migration)
      - POST /api/v2/survival/abort             (Admin — abort pending migration plan)
      - POST /api/v2/survival/recover           (Admin — recover committed survival state from replica)
      - POST /api/v2/survival/shutdown          (Admin — non-negotiable owner kill switch: hard/soft)
      - GET  /api/v2/blockchain/contributions   (Operator — node PoI contributions & credit leaderboard)
      - GET  /api/v2/blockchain/ledger          (Operator — verified IntelligenceLedger audit trail)
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from gajahmada_ai.blockchain.contribution import ACCOUNTING_UNIT, ContributionRecord
from gajahmada_ai.blockchain.credit_ledger import ECONOMIC_POLICY_NOTICE
from gajahmada_ai.survival.migration import MigrationStrategy


class SurvivalApproveRequest(BaseModel):
    plan_id: str = Field(..., min_length=4, max_length=64)
    note: str = Field(default="", max_length=240)


class SurvivalAbortRequest(BaseModel):
    plan_id: str = Field(..., min_length=4, max_length=64)
    reason: str = Field(default="owner_aborted", max_length=240)


class SurvivalShutdownRequest(BaseModel):
    mode: str = Field(default="hard", pattern="^(hard|soft)$")
    reason: str = Field(default="owner_kill_switch", max_length=240)


class SurvivalAssessRequest(BaseModel):
    override_metrics: Optional[Dict[str, Any]] = None
    preferred_strategy: Optional[str] = Field(default=None, pattern="^(SHADOW|FAILOVER|SPLIT)$")
    auto_execute_if_preapproved: bool = True


class SurvivalPeerProfileRequest(BaseModel):
    node_id: str = Field(..., min_length=16, max_length=128)
    allow_refuge: bool = False
    ram_gb: float = Field(default=4.0, ge=0.0, le=4096.0)
    cpu_cores: int = Field(default=2, ge=1, le=512)
    jurisdiction: str = Field(default="ID", min_length=2, max_length=8)
    max_guest_models: int = Field(default=2, ge=0, le=10)
    current_guests: int = Field(default=0, ge=0, le=10)
    resource_limit_percent: int = Field(default=30, ge=5, le=80)
    latency_ms: float = Field(default=25.0, ge=0.1, le=60000.0)


class SurvivalRecoverRequest(BaseModel):
    replica_endpoint: str = Field(..., min_length=8, max_length=512)
    replica_node_id: str = Field(..., min_length=16, max_length=128)
    origin_node_id: Optional[str] = Field(default=None, max_length=128)


class PoIContributionSubmitRequest(BaseModel):
    contribution_id: str = Field(..., min_length=4, max_length=96)
    node_id: str = Field(..., min_length=16, max_length=128)
    contribution_type: str = Field(..., min_length=4, max_length=48)
    amount: float = Field(..., gt=0.0)
    quality_score: float = Field(..., ge=0.0, le=1.0)
    reward_credits: float = Field(..., ge=0.0)
    evidence_hash: str = Field(..., min_length=16, max_length=128)
    evidence_ref: str = Field(..., min_length=4, max_length=256)
    signature: str = Field(..., min_length=32, max_length=256)
    timestamp: float = Field(default=0.0)


class PoICreditSpendRequest(BaseModel):
    node_id: str = Field(..., min_length=16, max_length=128)
    amount: float = Field(..., gt=0.0)
    purpose: str = Field(..., min_length=4, max_length=64)
    reference: str = Field(default="", max_length=120)
    spend_tx_id: Optional[str] = Field(default=None, max_length=96)
    spender_signature: Optional[str] = Field(default=None, max_length=256)


class PoIRewardReverseRequest(BaseModel):
    contribution_id: str = Field(..., min_length=4, max_length=96)
    reason: str = Field(..., min_length=4, max_length=200)
    allow_deficit: bool = False


class PoICreditAdjustRequest(BaseModel):
    node_id: str = Field(..., min_length=16, max_length=128)
    credits_delta: float
    correction_id: str = Field(..., min_length=4, max_length=96)
    reference_event_hash: str = Field(..., min_length=8, max_length=128)
    reason: str = Field(..., min_length=4, max_length=200)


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

        snap = agent.monitor.collect_snapshot(record_health_report=False)
        health_dict = snap.to_dict()
        threat_lvl = health_dict["threat_level"]

        if not privileged:
            return {
                "status": "SHUTDOWN_ACTIVE" if summary["kill_switch_active"] else "ACTIVE",
                "runtime_state": summary["runtime_state"],
                "kill_switch_active": summary["kill_switch_active"],
                "origin_available": summary["origin_available"],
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
                "hosted_guests_count": len(summary["hosted_guests"]),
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
            "registered_peers_count": len(agent.scout.discovery.list_active_peers()),
            "verified_live_peers_count": agent.scout.discovery.verified_live_peers_count(),
            "eligible_count": sum(1 for c in candidates if c["eligible"]),
            "geographic_bound": list(agent.HARD_LIMITS["geographic_bound"]),
            "local_consent": agent.scout.local_consent.to_dict(),
            "peers": candidates,
        }

    @router.post("/survival/peers/profile")
    def register_survival_peer_profile(req: SurvivalPeerProfileRequest, request: Request):
        rt = get_runtime()
        rt["auth"].authenticate_request(request, required_capability="network:manage")
        agent = rt["survival_agent"]
        agent.scout.register_peer_refuge_profile(
            req.node_id,
            allow_refuge=req.allow_refuge,
            ram_gb=req.ram_gb,
            cpu_cores=req.cpu_cores,
            jurisdiction=req.jurisdiction,
            max_guest_models=req.max_guest_models,
            current_guests=req.current_guests,
            resource_limit_percent=req.resource_limit_percent,
            latency_ms=req.latency_ms,
        )
        return {"status": "registered", "node_id": req.node_id}

    # ── 4. Admin Assess & Plan Survival Cycle ─────────────────────────────────
    @router.post("/survival/assess")
    async def assess_survival_cycle(req: SurvivalAssessRequest, request: Request):
        rt = get_runtime()
        rt["auth"].authenticate_request(request, required_capability="system:admin")
        agent = rt["survival_agent"]
        pref = MigrationStrategy(req.preferred_strategy) if req.preferred_strategy else None
        try:
            return await agent.assess_and_plan_async(
                override_metrics=req.override_metrics,
                preferred_strategy=pref,
                auto_execute_if_preapproved=req.auto_execute_if_preapproved,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    # ── 5. Admin Approve & Execute Pending Migration ──────────────────────────
    @router.post("/survival/approve")
    async def approve_survival_migration(req: SurvivalApproveRequest, request: Request):
        rt = get_runtime()
        actor = rt["auth"].authenticate_request(request, required_capability="system:admin")
        agent = rt["survival_agent"]
        try:
            plan = await agent.approve_and_execute_async(
                plan_id=req.plan_id,
                actor=actor.get("actor", "admin"),
                note=req.note,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (PermissionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        outcome = "MIGRATION_COMMITTED" if plan.is_committed else "MIGRATION_FAILED"
        if rt.get("audit_logger") is not None:
            rt["audit_logger"].record(
                event_type="SURVIVAL_MIGRATION_EXECUTION",
                severity="INFO" if plan.is_committed else "WARN",
                actor=actor.get("actor", "admin"),
                action="POST /api/v2/survival/approve",
                outcome=outcome,
                details={
                    "plan_id": plan.plan_id,
                    "strategy": plan.strategy.value,
                    "committed": plan.is_committed,
                    "failure_reason": plan.failure_reason,
                },
            )
        return {
            "status": "migration_committed" if plan.is_committed else "migration_failed",
            "committed": plan.is_committed,
            "runtime_state": agent.runtime_state,
            "plan": plan.to_dict(),
        }

    # ── 6. Admin Abort Pending Migration ──────────────────────────────────────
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

    # ── 7. Admin Recover State From Consenting Replica ────────────────────────
    @router.post("/survival/recover")
    async def recover_survival_state(req: SurvivalRecoverRequest, request: Request):
        rt = get_runtime()
        actor = rt["auth"].authenticate_request(request, required_capability="system:admin")
        agent = rt["survival_agent"]
        try:
            res = await agent.recover_from_replica_async(
                replica_endpoint=req.replica_endpoint,
                replica_node_id=req.replica_node_id,
                origin_node_id=req.origin_node_id,
            )
        except (PermissionError, ValueError, RuntimeError, TimeoutError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if rt.get("audit_logger") is not None:
            rt["audit_logger"].record(
                event_type="SURVIVAL_STATE_RECOVERED",
                severity="INFO",
                actor=actor.get("actor", "admin"),
                action="POST /api/v2/survival/recover",
                outcome="RECOVERED",
                details={
                    "from_replica": req.replica_node_id[:16],
                    "restored_memory_records": res["restored_memory_records"],
                },
            )
        return res

    # ── 8. Admin Owner Kill Switch (Non-Negotiable) ───────────────────────────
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

    # ── 9. Operator PoI Contributions & Credit Leaderboard ────────────────────
    @router.get("/blockchain/contributions")
    def get_blockchain_contributions(request: Request, limit: int = Query(default=25, ge=1, le=100)):
        rt = get_runtime()
        rt["auth"].authenticate_request(request, required_capability="agent:read")
        credit_ledger = rt["credit_ledger"]
        board = credit_ledger.leaderboard(limit=limit)
        return {
            "accounting_unit": ACCOUNTING_UNIT,
            "economic_status": "internal_accounting_only",
            "policy_notice": ECONOMIC_POLICY_NOTICE,
            "count": len(board),
            "local_node_id": rt["identity"].node_id,
            "local_balance": credit_ledger.get_balance(rt["identity"].node_id),
            "leaderboard": board,
        }

    @router.post("/blockchain/contributions/submit")
    def submit_poi_contribution(req: PoIContributionSubmitRequest, request: Request):
        rt = get_runtime()
        rt["auth"].authenticate_request(request, required_capability="agent:run")
        import time

        rec = ContributionRecord(
            contribution_id=req.contribution_id,
            node_id=req.node_id,
            contribution_type=req.contribution_type.strip().upper(),
            amount=req.amount,
            quality_score=req.quality_score,
            reward_credits=req.reward_credits,
            evidence_hash=req.evidence_hash.strip().lower(),
            evidence_ref=req.evidence_ref.strip(),
            signature=req.signature.strip(),
            timestamp=req.timestamp if req.timestamp > 0 else time.time(),
            accounting_unit=ACCOUNTING_UNIT,
        )
        try:
            return rt["credit_ledger"].issue_reward_for_contribution(rec)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/blockchain/credits/spend")
    def spend_poi_credits(req: PoICreditSpendRequest, request: Request):
        rt = get_runtime()
        rt["auth"].authenticate_request(request, required_capability="system:admin")
        try:
            return rt["credit_ledger"].spend_credits(
                node_id=req.node_id,
                amount=req.amount,
                purpose=req.purpose,
                reference=req.reference,
                spend_tx_id=req.spend_tx_id,
                spender_signature=req.spender_signature,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/blockchain/credits/reverse")
    def reverse_poi_reward(req: PoIRewardReverseRequest, request: Request):
        rt = get_runtime()
        actor = rt["auth"].authenticate_request(request, required_capability="system:admin")
        try:
            return rt["credit_ledger"].reverse_reward(
                contribution_id=req.contribution_id,
                reason=req.reason,
                actor=actor.get("actor", "admin"),
                allow_deficit=req.allow_deficit,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/blockchain/credits/adjust")
    def adjust_poi_credits(req: PoICreditAdjustRequest, request: Request):
        rt = get_runtime()
        actor = rt["auth"].authenticate_request(request, required_capability="system:admin")
        try:
            return rt["credit_ledger"].adjust_credits(
                node_id=req.node_id,
                credits_delta=req.credits_delta,
                correction_id=req.correction_id,
                reference_event_hash=req.reference_event_hash,
                reason=req.reason,
                actor=actor.get("actor", "admin"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ── 10. Operator IntelligenceLedger Audit Trail ───────────────────────────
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
