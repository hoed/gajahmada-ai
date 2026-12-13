"""
Role-Based Admin Console API for Developer Portal & Monetization (`/api/v2/admin/developer/*`).

Security guarantees:
- Strict Admin RBAC (accepts ONLY an authenticated `role == "admin"` session OR `AuthManager` Admin Key).
- Admin NEVER sees plaintext user API Key secrets (metadata & masked_key only).
- Every sensitive mutation records an immutable row in `developer_admin_audit_logs`.
"""
from __future__ import annotations

import json
import os
import uuid
from typing import Any, Callable, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from gajahmada_ai.enrollment.storage import utc_now_iso
from gajahmada_ai.developer import (
    BillingError,
    DeveloperAuthError,
    DeveloperKeyError,
    DeveloperPlatformService,
)


class AdminUpdateUserRequest(BaseModel):
    status: Optional[str] = Field(default=None, pattern="^(ACTIVE|SUSPENDED|DISABLED)$")
    role: Optional[str] = Field(default=None, pattern="^(user|developer|admin)$")


class AdminRevokeKeyRequest(BaseModel):
    reason: str = Field(default="revoked_by_admin", max_length=160)


class AdminUpsertPlanRequest(BaseModel):
    plan_code: str = Field(..., min_length=2, max_length=32)
    name: str = Field(..., min_length=1, max_length=80)
    description: str = Field(default="", max_length=300)
    price_minor: int = Field(default=0, ge=0)
    currency: str = Field(default="IDR", max_length=8)
    billing_cycle_days: int = Field(default=30, ge=1, le=365)
    monthly_token_quota: int = Field(default=0, ge=0)
    monthly_request_quota: int = Field(default=0, ge=0)
    rpm_limit: int = Field(default=10, ge=1, le=10000)
    max_api_keys: int = Field(default=3, ge=1, le=1000)
    allowed_models: List[str] = Field(default_factory=lambda: ["gnnm-bumblecore-300m"])
    payg_enabled: bool = False
    payg_input_per_1k_minor: int = Field(default=0, ge=0)
    payg_output_per_1k_minor: int = Field(default=0, ge=0)
    status: str = Field(default="ACTIVE", pattern="^(ACTIVE|INACTIVE|ARCHIVED)$")
    sort_order: int = Field(default=10, ge=0, le=999)


class AdminActivateSubRequest(BaseModel):
    user_id: str = Field(..., min_length=3, max_length=64)
    plan_code: str = Field(..., min_length=2, max_length=32)
    custom_token_quota: Optional[int] = Field(default=None, ge=0)
    custom_request_quota: Optional[int] = Field(default=None, ge=0)
    custom_rpm_limit: Optional[int] = Field(default=None, ge=1, le=10000)
    charge_balance: bool = False


class AdminBalanceAdjustRequest(BaseModel):
    user_id: str = Field(..., min_length=3, max_length=64)
    tx_type: str = Field(..., pattern="^(TOPUP|REFUND|ADMIN_ADJUSTMENT)$")
    amount_minor: int
    reference: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=240)
    idempotency_key: str = Field(..., min_length=3, max_length=120)


class AdminUpsertModelRequest(BaseModel):
    model_id: str = Field(..., min_length=2, max_length=128)
    display_name: str = Field(..., min_length=2, max_length=128)
    family: str = Field(default="GNNM", max_length=64)
    canonical_name: Optional[str] = None
    hf_repo: Optional[str] = None
    context_length: int = Field(default=2048, ge=256, le=131072)
    max_output_tokens: int = Field(default=1024, ge=64, le=32768)
    supports_streaming: bool = True
    status: str = Field(default="ACTIVE", pattern="^(ACTIVE|BETA|DEPRECATED|DISABLED)$")
    input_price_per_1k_minor: int = Field(default=0, ge=0)
    output_price_per_1k_minor: int = Field(default=0, ge=0)
    currency: str = Field(default="IDR", max_length=8)
    min_plan_tier: str = Field(default="FREE", max_length=32)


class AdminUpsertDeploymentRequest(BaseModel):
    model_id: str = Field(..., min_length=2, max_length=128)
    repo_id: Optional[str] = Field(default=None, max_length=200)
    provider: str = Field(
        default="gajahmada_hosted_api",
        pattern="^(hf_published|hf_inference_provider|hf_inference_endpoint|gajahmada_hosted_api|external_node)$",
    )
    endpoint_url: Optional[str] = Field(default=None, max_length=512)
    credential_env_key: Optional[str] = Field(default=None, max_length=64)
    remote_model_id: Optional[str] = Field(default=None, max_length=128)
    is_enabled: bool = True
    timeout_sec: float = Field(default=60.0, ge=5.0, le=300.0)


class AdminHFSyncRequest(BaseModel):
    namespace: Optional[str] = Field(default=None, max_length=64)


class AdminUpdateMidtransSettingsRequest(BaseModel):
    enabled: bool
    is_production: bool
    min_amount_minor: int = Field(ge=1000, le=1_000_000_000)
    max_amount_minor: int = Field(ge=1000, le=1_000_000_000)


def create_developer_admin_router(ctx_getter: Callable[[], Dict[str, Any]]) -> APIRouter:
    router = APIRouter(prefix="/api/v2/admin/developer", tags=["Developer Admin Console"])

    def _require_admin(request: Request) -> tuple[DeveloperPlatformService, Dict[str, str]]:
        ctx = ctx_getter()
        svc: Optional[DeveloperPlatformService] = ctx.get("developer_service")
        if svc is None:
            raise HTTPException(
                status_code=503,
                detail={"error": {"code": "DEVELOPER_SERVICE_UNAVAILABLE", "message": "Developer service belum siap."}},
            )

        # 1. Check authenticated Developer Portal session with role == 'admin'
        sess_hdr = request.headers.get("X-Developer-Session") or request.headers.get("Authorization") or ""
        raw_sess = sess_hdr[7:].strip() if sess_hdr.lower().startswith("bearer ") else sess_hdr.strip()
        if raw_sess.startswith("gm_sess_"):
            try:
                user = svc.auth.authenticate_session(raw_sess)
            except DeveloperAuthError as exc:
                raise HTTPException(
                    status_code=exc.status_code,
                    detail={"error": {"code": exc.code, "message": str(exc)}},
                ) from exc
            if user.get("role") != "admin":
                raise HTTPException(
                    status_code=403,
                    detail={"error": {"code": "ADMIN_ROLE_REQUIRED", "message": "Akses khusus Administrator diperlukan."}},
                )
            return svc, {"actor_id": user["user_id"], "actor_role": "admin"}

        # 2. Check existing AuthManager Admin API Key (`X-API-Key` / `Authorization: Bearer gm-admin-...`)
        auth_mgr = ctx.get("auth") or ctx.get("auth_manager")
        if auth_mgr is not None:
            try:
                info = auth_mgr.resolve_optional_actor(request)
                raw_role = info.get("role", "")
                role_val = str(getattr(raw_role, "value", raw_role)).lower()
                if role_val == "admin":
                    return svc, {"actor_id": str(info.get("actor") or "platform-admin"), "actor_role": "admin"}
            except Exception:
                pass

        raise HTTPException(
            status_code=403,
            detail={"error": {"code": "ADMIN_AUTH_REQUIRED", "message": "Autentikasi Administrator diperlukan."}},
        )

    @router.get("/overview")
    def admin_overview(request: Request):
        svc, _ = _require_admin(request)
        return {
            "analytics": svc.metering.get_admin_analytics(),
            "runtime": svc.catalog.probe_inference_runtime(),
            "storage": svc.storage.storage_info(),
        }

    @router.get("/users")
    def admin_list_users(request: Request, limit: int = 100, offset: int = 0):
        svc, _ = _require_admin(request)
        users = svc.auth.list_accounts(limit=limit, offset=offset)
        for u in users:
            u["subscription"] = svc.billing.get_active_subscription(u["user_id"])
        return {"users": users}

    @router.patch("/users/{user_id}")
    def admin_update_user(user_id: str, req: AdminUpdateUserRequest, request: Request):
        svc, actor = _require_admin(request)
        try:
            updated = svc.auth.update_account_status_or_role(
                user_id=user_id,
                actor_id=actor["actor_id"],
                actor_role=actor["actor_role"],
                status=req.status,
                role=req.role,
            )
            return {"account": updated}
        except DeveloperAuthError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"error": {"code": exc.code, "message": str(exc)}}) from exc

    @router.get("/keys")
    def admin_list_keys(request: Request, user_id: Optional[str] = None, limit: int = 100):
        svc, _ = _require_admin(request)
        return {"keys": svc.keys.list_keys(user_id=user_id, limit=limit)}

    @router.post("/keys/{key_id}/revoke")
    def admin_revoke_key(key_id: str, req: AdminRevokeKeyRequest, request: Request):
        svc, actor = _require_admin(request)
        try:
            key = svc.keys.revoke_key(
                key_id=key_id,
                actor_user_id=actor["actor_id"],
                actor_role="admin",
                reason=req.reason,
            )
            return {"status": "revoked", "key": key}
        except DeveloperKeyError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"error": {"code": exc.code, "message": str(exc)}}) from exc

    @router.get("/plans")
    def admin_list_plans(request: Request):
        svc, _ = _require_admin(request)
        return {"plans": svc.billing.list_plans(include_inactive=True)}

    @router.post("/plans")
    def admin_upsert_plan(req: AdminUpsertPlanRequest, request: Request):
        svc, actor = _require_admin(request)
        try:
            plan = svc.billing.upsert_plan(req.model_dump(), actor_id=actor["actor_id"], actor_role="admin")
            return {"plan": plan}
        except BillingError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"error": {"code": exc.code, "message": str(exc)}}) from exc

    @router.post("/models")
    def admin_upsert_model(req: AdminUpsertModelRequest, request: Request):
        svc, actor = _require_admin(request)
        model = svc.catalog.upsert_model(req.model_dump(), actor_id=actor["actor_id"], actor_role="admin")
        return {"model": model}

    @router.post("/subscriptions/activate")
    def admin_activate_subscription(req: AdminActivateSubRequest, request: Request):
        svc, actor = _require_admin(request)
        try:
            sub = svc.billing.activate_subscription(
                user_id=req.user_id,
                plan_code=req.plan_code,
                actor_id=actor["actor_id"],
                actor_role="admin",
                payment_provider="manual_admin",
                custom_token_quota=req.custom_token_quota,
                custom_request_quota=req.custom_request_quota,
                custom_rpm_limit=req.custom_rpm_limit,
                charge_balance=req.charge_balance,
            )
            return {"subscription": sub}
        except BillingError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"error": {"code": exc.code, "message": str(exc)}}) from exc

    @router.post("/billing/adjust")
    def admin_adjust_balance(req: AdminBalanceAdjustRequest, request: Request):
        svc, actor = _require_admin(request)
        try:
            tx = svc.billing.record_balance_transaction(
                user_id=req.user_id,
                tx_type=req.tx_type,
                amount_minor=req.amount_minor,
                idempotency_key=req.idempotency_key,
                reference=req.reference,
                description=req.description or f"Admin {req.tx_type}",
                actor_id=actor["actor_id"],
                actor_role="admin",
            )
            return {"transaction": tx}
        except BillingError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"error": {"code": exc.code, "message": str(exc)}}) from exc

    @router.get("/transactions")
    def admin_list_transactions(request: Request, limit: int = 100):
        svc, _ = _require_admin(request)
        with svc.storage.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM developer_billing_transactions ORDER BY created_at DESC LIMIT ?",
                (max(1, min(500, int(limit))),),
            ).fetchall()
        return {"transactions": [dict(r) for r in rows]}

    @router.get("/payments/config")
    def admin_payment_config(request: Request):
        svc, _ = _require_admin(request)
        try:
            config = svc.payments.midtrans_config()
        except BillingError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc)}},
            ) from exc
        server_key_configured = bool(os.environ.get("GAJAHMADA_MIDTRANS_SERVER_KEY", "").strip())
        return {
            "provider": "midtrans",
            "enabled": bool(config["enabled"]),
            "configured_enabled": bool(config["configured_enabled"]),
            "server_key_configured": server_key_configured,
            "client_key_configured": bool(config["client_key"]),
            "mode": "production" if config["is_production"] else "sandbox",
            "min_amount_minor": config["min_amount_minor"],
            "max_amount_minor": config["max_amount_minor"],
            "notification_url": "https://gajahmada.vercel.app/api/v2/developer/payments/webhook/midtrans",
            "secret_environment_variables": [
                "GAJAHMADA_MIDTRANS_SERVER_KEY",
                "GAJAHMADA_MIDTRANS_CLIENT_KEY",
            ],
        }

    @router.put("/payments/config")
    def admin_update_payment_config(req: AdminUpdateMidtransSettingsRequest, request: Request):
        svc, actor = _require_admin(request)
        if req.max_amount_minor < req.min_amount_minor:
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "INVALID_MIDTRANS_TOPUP_LIMITS", "message": "Batas maksimum harus sama dengan atau lebih besar dari batas minimum."}},
            )
        now = utc_now_iso()
        settings = req.model_dump()
        with svc.storage.transaction() as conn:
            conn.execute(
                """
                INSERT INTO developer_midtrans_settings (
                    provider, enabled, is_production, min_amount_minor,
                    max_amount_minor, updated_by, updated_at
                ) VALUES ('midtrans', ?, ?, ?, ?, ?, ?)
                ON CONFLICT (provider) DO UPDATE SET
                    enabled = excluded.enabled,
                    is_production = excluded.is_production,
                    min_amount_minor = excluded.min_amount_minor,
                    max_amount_minor = excluded.max_amount_minor,
                    updated_by = excluded.updated_by,
                    updated_at = excluded.updated_at
                """,
                (
                    int(settings["enabled"]),
                    int(settings["is_production"]),
                    settings["min_amount_minor"],
                    settings["max_amount_minor"],
                    actor["actor_id"],
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO developer_admin_audit_logs (
                    audit_id, actor_id, actor_role, action, target_type,
                    target_id, details_json, created_at
                ) VALUES (?, ?, ?, 'UPDATE', 'payment_provider', 'midtrans', ?, ?)
                """,
                (
                    f"aud_{uuid.uuid4().hex[:16]}",
                    actor["actor_id"],
                    actor["actor_role"],
                    json.dumps(settings, sort_keys=True),
                    now,
                ),
            )
        try:
            config = svc.payments.midtrans_config()
        except BillingError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc)}},
            ) from exc
        return {
            "provider": "midtrans",
            "enabled": bool(config["enabled"]),
            "configured_enabled": bool(config["configured_enabled"]),
            "mode": "production" if config["is_production"] else "sandbox",
            "min_amount_minor": config["min_amount_minor"],
            "max_amount_minor": config["max_amount_minor"],
            "updated_at": now,
        }

    @router.get("/payments/orders")
    def admin_list_payment_orders(
        request: Request,
        limit: int = 100,
        offset: int = 0,
        status: Optional[str] = None,
    ):
        svc, _ = _require_admin(request)
        clean_status = status.strip().upper() if status else None
        allowed_statuses = {
            "CREATING", "PENDING", "PAID", "FAILED", "EXPIRED",
            "REVERSED", "REFUNDED", "REVIEW_REQUIRED",
        }
        if clean_status and clean_status not in allowed_statuses:
            raise HTTPException(
                status_code=400,
                detail={"error": {"code": "INVALID_PAYMENT_STATUS", "message": "Filter status pembayaran tidak valid."}},
            )
        page_size = max(1, min(200, int(limit)))
        page_offset = max(0, int(offset))
        where_sql = "WHERE o.provider = 'midtrans'"
        params: List[Any] = []
        if clean_status:
            where_sql += " AND o.status = ?"
            params.append(clean_status)
        with svc.storage.read_conn() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS total FROM developer_payment_orders o {where_sql}",
                tuple(params),
            ).fetchone()
            rows = conn.execute(
                f"""
                SELECT o.order_id, o.user_id, a.email, a.display_name,
                       o.amount_minor, o.currency, o.status,
                       o.provider_transaction_id, o.transaction_status, o.payment_type,
                       o.created_at, o.updated_at
                FROM developer_payment_orders o
                JOIN developer_accounts a ON a.user_id = o.user_id
                {where_sql}
                ORDER BY o.created_at DESC
                LIMIT ? OFFSET ?
                """,
                (*params, page_size, page_offset),
            ).fetchall()
        return {
            "orders": [dict(row) for row in rows],
            "total": int(total_row["total"] if total_row else 0),
            "limit": page_size,
            "offset": page_offset,
            "status": clean_status,
        }

    @router.get("/audit-logs")
    def admin_audit_logs(request: Request, limit: int = 100):
        svc, _ = _require_admin(request)
        with svc.storage.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM developer_admin_audit_logs ORDER BY created_at DESC LIMIT ?",
                (max(1, min(500, int(limit))),),
            ).fetchall()
        return {
            "audit_logs": [
                {**dict(r), "details": json.loads(r["details_json"] or "{}")}
                for r in rows
            ]
        }

    # ── Global Model Intelligence & Independent Execution (Admin Only) ────────
    @router.get("/global-overview")
    def admin_global_overview(request: Request):
        svc, _ = _require_admin(request)
        analytics = svc.metering.get_admin_analytics()
        return {
            "overview": svc.hf_intelligence.get_global_overview(analytics),
            "adoption": svc.hf_intelligence.get_adoption_analytics(),
            "analytics": analytics,
            "runtime": svc.catalog.probe_inference_runtime(),
        }

    @router.get("/hf/models")
    def admin_hf_models(request: Request, search: str = "", visibility: str = "", task: str = ""):
        svc, _ = _require_admin(request)
        return {
            "namespace": svc.hf_intelligence.default_namespace,
            "models": svc.hf_intelligence.list_registry_models(search=search, visibility=visibility, task=task),
            "adoption": svc.hf_intelligence.get_adoption_analytics(),
        }

    @router.get("/hf/models/{repo_id:path}")
    def admin_hf_model_detail(repo_id: str, request: Request):
        svc, _ = _require_admin(request)
        detail = svc.hf_intelligence.get_model_detail(repo_id)
        if not detail:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "HF_MODEL_NOT_FOUND", "message": f"Model '{repo_id}' belum ada di registry."}},
            )
        return {"model": detail}

    @router.post("/hf/sync")
    def admin_hf_sync(request: Request, req: Optional[AdminHFSyncRequest] = None):
        svc, actor = _require_admin(request)
        res = svc.hf_intelligence.sync_namespace(
            namespace=(req.namespace if req else None),
            trigger_type="manual_admin",
            actor_id=actor["actor_id"],
        )
        return {"sync": res}

    @router.get("/hf/sync-logs")
    def admin_hf_sync_logs(request: Request, limit: int = 50):
        svc, _ = _require_admin(request)
        return {"sync_logs": svc.hf_intelligence.list_sync_history(limit=limit)}

    @router.get("/deployments")
    def admin_list_deployments(request: Request):
        svc, _ = _require_admin(request)
        return {"deployments": svc.hf_intelligence.list_deployments()}

    @router.post("/deployments")
    def admin_upsert_deployment(req: AdminUpsertDeploymentRequest, request: Request):
        svc, actor = _require_admin(request)
        try:
            dep = svc.hf_intelligence.upsert_deployment(req.model_dump(), actor_id=actor["actor_id"])
            return {"deployment": dep}
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={"error": {"code": "INVALID_DEPLOYMENT", "message": str(exc)}},
            ) from exc

    @router.post("/deployments/{model_id}/health-check")
    def admin_check_deployment_health(model_id: str, request: Request):
        svc, _ = _require_admin(request)
        try:
            health = svc.hf_intelligence.check_deployment_health(model_id)
            return {"health": health}
        except ValueError as exc:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "DEPLOYMENT_NOT_FOUND", "message": str(exc)}},
            ) from exc

    @router.get("/analytics/global")
    def admin_global_analytics(request: Request):
        svc, _ = _require_admin(request)
        return {
            "analytics": svc.metering.get_admin_analytics(),
            "adoption": svc.hf_intelligence.get_adoption_analytics(),
            "deployments": svc.hf_intelligence.list_deployments(),
        }

    return router
