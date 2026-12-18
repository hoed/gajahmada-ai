"""
G-IDFAS Admin Security Center & Signed Cloudflare Webhook API Routes.
"""
from __future__ import annotations

import json
import secrets
from typing import Any, Callable, Dict, Optional
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from gajahmada_ai.security.g_idfas.models import utc_now_iso


class IncidentTransitionRequest(BaseModel):
    status: str = Field(..., pattern="^(OPEN|ACKNOWLEDGED|INVESTIGATING|ESCALATED|CLOSED)$")
    reason: str = Field(default="", max_length=240)


class AllowlistRequest(BaseModel):
    ip: str = Field(..., min_length=3, max_length=64)
    allowlisted: bool = True
    reason: str = Field(default="admin_allowlist_update", max_length=200)


class RollbackRequest(BaseModel):
    reason: str = Field(default="admin_rollback", max_length=200)


class RuleUpdateRequest(BaseModel):
    enabled: Optional[bool] = None
    auto_action: Optional[str] = Field(default=None, pattern="^(ALLOW|MONITOR|CHALLENGE|RATE_LIMIT|BLOCK|ESCALATE)$")


def build_g_idfas_router(runtime_ctx_getter: Callable[[], Dict[str, Any]]) -> APIRouter:
    router = APIRouter(tags=["G-IDFAS Security"])

    def _service():
        ctx = runtime_ctx_getter()
        svc = ctx.get("g_idfas")
        if svc is None:
            raise HTTPException(status_code=503, detail="G-IDFAS service not initialized.")
        return svc

    def _require_admin(request: Request) -> str:
        ctx = runtime_ctx_getter()
        auth_mgr = ctx.get("auth") or ctx.get("auth_manager")
        dev_svc = ctx.get("developer_service") or ctx.get("developer")

        # 1. Check Admin API Key (X-API-Key or Bearer)
        api_key = request.headers.get("X-API-Key", "").strip()
        if not api_key:
            auth_hdr = request.headers.get("Authorization", "").strip()
            if auth_hdr.lower().startswith("bearer "):
                api_key = auth_hdr[7:].strip()

        if api_key and auth_mgr is not None:
            expected = getattr(auth_mgr, "admin_api_key", "") or ""
            if expected and secrets.compare_digest(api_key, expected):
                return "admin:api_key"

        # 2. Check Developer Portal Admin Session
        if dev_svc is not None:
            sess_tok = request.headers.get("X-Developer-Session", "").strip() or (
                api_key if api_key.startswith("gm_sess_") else ""
            )
            if sess_tok:
                try:
                    user = dev_svc.auth.authenticate_session(sess_tok)
                    if str(user.get("role", "")).lower() == "admin":
                        return f"admin:{user.get('user_id')}"
                    raise HTTPException(status_code=403, detail="Admin role required for G-IDFAS Security Center.")
                except HTTPException:
                    raise
                except Exception:
                    pass

        raise HTTPException(status_code=401, detail="Admin authentication required for G-IDFAS Security Center.")

    # ── Public Signed Cloudflare Webhook (Fail-Closed HMAC-SHA256) ──────────
    @router.post("/api/v2/security/g-idfas/webhook/cloudflare")
    async def cloudflare_webhook(request: Request):
        svc = _service()
        raw_body = await request.body()
        sig = (
            request.headers.get("X-Cloudflare-Signature")
            or request.headers.get("X-GIDFAS-Signature")
            or request.headers.get("X-Webhook-Signature")
        )
        ts = request.headers.get("X-GIDFAS-Timestamp")
        ok, err = svc.cloudflare.verify_webhook_signature(
            raw_body,
            sig,
            ts,
            replay_checker=lambda key, ttl: svc.storage.check_and_record_webhook_replay(key, ttl_seconds=ttl),
        )
        if not ok:
            raise HTTPException(status_code=401, detail={"error": {"code": err, "message": "Invalid webhook signature."}})

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON webhook payload.") from exc

        events = payload if isinstance(payload, list) else (payload.get("events") if isinstance(payload.get("events"), list) else [payload])
        result = svc.ingest_cloudflare_events(events)
        return {"ok": True, "timestamp": utc_now_iso(), **result}

    # ── Admin Security Center Endpoints ───────────────────────────────────────
    @router.get("/api/v2/admin/security/overview")
    def admin_security_overview(request: Request):
        _require_admin(request)
        svc = _service()
        return svc.get_health_status()

    @router.get("/api/v2/admin/security/events")
    def admin_security_events(request: Request, limit: int = 100, severity: Optional[str] = None):
        _require_admin(request)
        svc = _service()
        return {"events": svc.storage.list_events(limit=max(1, min(limit, 500)), severity=severity)}

    @router.get("/api/v2/admin/security/incidents")
    def admin_security_incidents(request: Request, limit: int = 50, status: Optional[str] = None):
        _require_admin(request)
        svc = _service()
        return {"incidents": svc.storage.list_incidents(limit=max(1, min(limit, 200)), status=status)}

    @router.get("/api/v2/admin/security/incidents/{incident_id}")
    def admin_security_incident_detail(incident_id: str, request: Request):
        _require_admin(request)
        svc = _service()
        detail = svc.storage.get_incident_detail(incident_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Incident not found.")
        return detail

    @router.post("/api/v2/admin/security/incidents/{incident_id}/transition")
    def admin_transition_incident(incident_id: str, req: IncidentTransitionRequest, request: Request):
        actor = _require_admin(request)
        svc = _service()
        updated = svc.storage.transition_incident(
            incident_id,
            new_status=req.status,
            actor_id=actor,
            reason=req.reason,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Incident not found.")
        return {"ok": True, "incident": updated}

    @router.get("/api/v2/admin/security/threats")
    def admin_security_threats(request: Request, limit: int = 50):
        _require_admin(request)
        svc = _service()
        return {"indicators": svc.storage.list_threat_indicators(limit=max(1, min(limit, 200)))}

    @router.post("/api/v2/admin/security/threats/allowlist")
    def admin_set_allowlist(req: AllowlistRequest, request: Request):
        actor = _require_admin(request)
        svc = _service()
        return svc.storage.set_ip_allowlist(req.ip.strip(), allowlisted=req.allowlisted, actor_id=actor, reason=req.reason)

    @router.get("/api/v2/admin/security/firewall")
    def admin_firewall_actions(request: Request, limit: int = 50):
        _require_admin(request)
        svc = _service()
        return {"actions": svc.storage.list_firewall_actions(limit=max(1, min(limit, 200)))}

    @router.post("/api/v2/admin/security/firewall/rollback/{action_id}")
    def admin_firewall_rollback(action_id: str, req: RollbackRequest, request: Request):
        actor = _require_admin(request)
        svc = _service()
        res = svc.rollback_firewall_action(action_id, actor_id=actor, reason=req.reason)
        if not res:
            raise HTTPException(status_code=404, detail="Firewall action not found.")
        return {"ok": True, "action": res}

    @router.post("/api/v2/admin/security/firewall/cleanup-expired")
    def admin_firewall_cleanup_expired(request: Request):
        actor = _require_admin(request)
        svc = _service()
        return {"ok": True, **svc.cleanup_expired_firewall_actions(actor_id=actor)}

    @router.get("/api/v2/admin/security/rules")
    def admin_list_rules(request: Request):
        _require_admin(request)
        svc = _service()
        return {"rules": svc.storage.list_rules()}

    @router.patch("/api/v2/admin/security/rules/{rule_id}")
    def admin_update_rule(rule_id: str, req: RuleUpdateRequest, request: Request):
        actor = _require_admin(request)
        svc = _service()
        updated = svc.storage.update_rule(rule_id, enabled=req.enabled, auto_action=req.auto_action, actor_id=actor)
        if not updated:
            raise HTTPException(status_code=404, detail="Rule not found.")
        return {"ok": True, "rule": updated}

    @router.get("/api/v2/admin/security/audit")
    def admin_security_audit(request: Request, limit: int = 100):
        _require_admin(request)
        svc = _service()
        return {"audit_logs": svc.storage.list_audit_logs(limit=max(1, min(limit, 500)))}

    @router.post("/api/v2/admin/security/cloudflare/sync")
    def admin_sync_cloudflare(request: Request, limit: int = 50):
        actor = _require_admin(request)
        svc = _service()
        res = svc.sync_cloudflare_events(limit=limit)
        svc.storage.record_audit(
            actor_id=actor,
            action="CLOUDFLARE_SYNC",
            reason=f"ok={res.get('ok')}, total={res.get('total', 0)}",
        )
        return res

    return router
