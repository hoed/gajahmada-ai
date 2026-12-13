"""
Developer Portal Account, API Key, Usage, Billing, Playground & Webhook Routes (`/api/v2/developer/*`).
"""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from gajahmada_ai.developer import (
    BillingError,
    DeveloperAuthError,
    DeveloperKeyError,
    DeveloperPlatformService,
    GatewayError,
)
from gajahmada_ai.developer.auth import verify_google_recaptcha


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=160)
    password: str = Field(..., min_length=8, max_length=128)
    display_name: Optional[str] = Field(default=None, max_length=80)
    wallet_address: Optional[str] = Field(default=None, max_length=128)
    recaptcha_token: Optional[str] = Field(default=None, max_length=4096)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=160)
    password: str = Field(..., min_length=1, max_length=128)
    recaptcha_token: Optional[str] = Field(default=None, max_length=4096)


class SupabaseExchangeRequest(BaseModel):
    access_token: str = Field(..., min_length=10, max_length=8192)


class CreateAPIKeyRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    environment: str = Field(default="live", pattern="^(live|test)$")
    scopes: Optional[List[str]] = None
    allowed_models: Optional[List[str]] = None
    monthly_token_limit: Optional[int] = Field(default=None, ge=1000)
    monthly_request_limit: Optional[int] = Field(default=None, ge=1)
    rpm_limit: Optional[int] = Field(default=None, ge=1, le=600)
    expires_at: Optional[str] = None


class RevokeAPIKeyRequest(BaseModel):
    reason: str = Field(default="revoked_by_owner", max_length=160)


class PlaygroundRequest(BaseModel):
    model: str = Field(default="gnnm-bumblecore-300m", max_length=128)
    messages: List[Dict[str, Any]] = Field(..., min_length=1, max_length=30)
    max_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)


class TopupRequest(BaseModel):
    amount_minor: int = Field(..., strict=True, gt=0)


def _extract_session_token(request: Request) -> Optional[str]:
    # Reject credentials passed in URL query string
    if any(k in request.query_params for k in ("api_key", "key", "token", "session_token")):
        raise HTTPException(
            status_code=400,
            detail={"error": {"code": "QUERY_PARAM_CREDENTIAL_FORBIDDEN", "message": "Kredensial tidak boleh dikirim melalui URL query parameter."}},
        )
    hdr = request.headers.get("X-Developer-Session") or request.headers.get("Authorization") or ""
    if hdr.lower().startswith("bearer "):
        return hdr[7:].strip()
    if hdr.strip():
        return hdr.strip()
    cookie_tok = request.cookies.get("gm_dev_session")
    return cookie_tok.strip() if cookie_tok else None


def _get_dev_service(ctx_getter: Callable[[], Dict[str, Any]]) -> DeveloperPlatformService:
    ctx = ctx_getter()
    svc = ctx.get("developer_service")
    if svc is None:
        init_err = ctx.get("developer_init_error") or ""
        hint = (
            " Pastikan DATABASE_URL di Vercel memakai Supabase IPv4 Session/Transaction Pooler URL (*.pooler.supabase.com)."
            if "POSTGRES_CONNECTION_FAILED" in str(init_err) or "resolve host" in str(init_err)
            else ""
        )
        msg = f"Developer Platform service belum siap.{(' ' + str(init_err)) if init_err else ''}{hint}"
        raise HTTPException(
            status_code=503,
            detail={"error": {"code": "DEVELOPER_SERVICE_UNAVAILABLE", "message": msg}},
        )
    return svc


def create_developer_router(ctx_getter: Callable[[], Dict[str, Any]]) -> APIRouter:
    router = APIRouter(prefix="/api/v2/developer", tags=["Developer Portal"])

    def _require_user(request: Request) -> tuple[DeveloperPlatformService, Dict[str, Any]]:
        svc = _get_dev_service(ctx_getter)
        tok = _extract_session_token(request)
        try:
            user = svc.auth.authenticate_session(tok)
        except DeveloperAuthError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc)}},
            ) from exc
        return svc, user

    @router.get("/auth/config")
    def get_auth_public_config():
        """Public-safe auth configuration (Site Key & OAuth URL only; NEVER exposes secrets)."""
        site_key = os.environ.get("RECAPTCHA_SITE_KEY", "").strip()
        secret_set = bool(os.environ.get("RECAPTCHA_SECRET_KEY", "").strip())
        supa_url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
        return {
            "recaptcha_enabled": bool(site_key and secret_set),
            "recaptcha_site_key": site_key or None,
            "supabase_url": supa_url or None,
            "google_oauth_enabled": bool(supa_url),
        }

    @router.post("/auth/register")
    def register_account(req: RegisterRequest, request: Request):
        svc = _get_dev_service(ctx_getter)
        ip = request.client.host if request.client else None
        try:
            verify_google_recaptcha(req.recaptcha_token, remote_ip=ip)
            return svc.auth.register(
                email=req.email,
                password=req.password,
                display_name=req.display_name or req.email.split("@")[0],
                wallet_address=req.wallet_address,
            )
        except DeveloperAuthError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc)}},
            ) from exc

    @router.post("/auth/login")
    def login_account(req: LoginRequest, request: Request):
        svc = _get_dev_service(ctx_getter)
        ip = request.client.host if request.client else None
        ua = request.headers.get("User-Agent")
        try:
            verify_google_recaptcha(req.recaptcha_token, remote_ip=ip)
            return svc.auth.login_with_supabase_sync(
                email=req.email,
                password=req.password,
                ip_address=ip,
                user_agent=ua,
            )
        except DeveloperAuthError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc)}},
            ) from exc

    @router.post("/auth/supabase-exchange")
    def exchange_supabase_oauth(req: SupabaseExchangeRequest, request: Request):
        """Exchange verified Supabase Auth OAuth access_token (e.g. Google Login) for a GajahMada session."""
        svc = _get_dev_service(ctx_getter)
        ip = request.client.host if request.client else None
        ua = request.headers.get("User-Agent")
        try:
            return svc.auth.exchange_supabase_access_token(
                access_token=req.access_token,
                ip_address=ip,
                user_agent=ua,
            )
        except DeveloperAuthError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc)}},
            ) from exc

    @router.post("/auth/logout")
    def logout_account(request: Request):
        svc = _get_dev_service(ctx_getter)
        tok = _extract_session_token(request)
        revoked = svc.auth.logout(tok or "")
        return {"status": "logged_out", "revoked": revoked}

    @router.get("/auth/me")
    def get_me(request: Request):
        svc, user = _require_user(request)
        sub = svc.billing.get_active_subscription(user["user_id"])
        return {"account": user, "subscription": sub}

    @router.get("/overview")
    def get_overview(request: Request):
        svc, user = _require_user(request)
        return svc.get_user_overview(user["user_id"])

    @router.get("/models")
    def list_public_models():
        svc = _get_dev_service(ctx_getter)
        return {
            "models": svc.catalog.list_models(include_disabled=False),
            "runtime": svc.catalog.probe_inference_runtime(),
        }

    @router.get("/runtime/health")
    def runtime_health():
        svc = _get_dev_service(ctx_getter)
        return svc.bumblecore_adapter.health_report()

    @router.get("/plans")
    def list_public_plans():
        svc = _get_dev_service(ctx_getter)
        return {"plans": svc.billing.list_plans(include_inactive=False)}

    @router.get("/keys")
    def list_my_keys(request: Request):
        svc, user = _require_user(request)
        return {"keys": svc.keys.list_keys(user_id=user["user_id"])}

    @router.post("/keys")
    def create_my_key(req: CreateAPIKeyRequest, request: Request):
        svc, user = _require_user(request)
        try:
            return svc.keys.create_key(
                user_id=user["user_id"],
                name=req.name,
                environment=req.environment,
                scopes=req.scopes,
                allowed_models=req.allowed_models,
                monthly_token_limit=req.monthly_token_limit,
                monthly_request_limit=req.monthly_request_limit,
                rpm_limit=req.rpm_limit,
                expires_at=req.expires_at,
            )
        except DeveloperKeyError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc)}},
            ) from exc

    @router.post("/keys/{key_id}/revoke")
    def revoke_my_key(key_id: str, req: RevokeAPIKeyRequest, request: Request):
        svc, user = _require_user(request)
        try:
            key = svc.keys.revoke_key(
                key_id=key_id,
                actor_user_id=user["user_id"],
                actor_role=user["role"],
                reason=req.reason,
            )
            return {"status": "revoked", "key": key}
        except DeveloperKeyError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc)}},
            ) from exc

    @router.post("/keys/{key_id}/rotate")
    def rotate_my_key(key_id: str, request: Request):
        svc, user = _require_user(request)
        try:
            return svc.keys.rotate_key(key_id=key_id, user_id=user["user_id"])
        except DeveloperKeyError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc)}},
            ) from exc

    @router.get("/usage")
    def get_my_usage(request: Request, limit: int = 50):
        svc, user = _require_user(request)
        return svc.metering.get_user_usage_summary(user["user_id"], limit=limit)

    @router.get("/billing")
    def get_my_billing(request: Request):
        svc, user = _require_user(request)
        return svc.billing.get_billing_summary(user["user_id"])

    @router.get("/payments/config")
    def get_payment_public_config():
        svc = _get_dev_service(ctx_getter)
        return {"midtrans": svc.payments.midtrans_config()}

    @router.post("/payments/topup")
    def create_topup(req: TopupRequest, request: Request):
        svc, user = _require_user(request)
        try:
            return svc.payments.create_midtrans_topup(user=user, amount_minor=req.amount_minor)
        except BillingError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc)}},
            ) from exc

    @router.get("/payments/orders/{order_id}")
    def get_topup_order(order_id: str, request: Request):
        svc, user = _require_user(request)
        try:
            return svc.payments.get_midtrans_topup(user_id=user["user_id"], order_id=order_id)
        except BillingError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc)}},
            ) from exc

    @router.post("/playground/completions")
    def playground_completions(req: PlaygroundRequest, request: Request):
        """Authenticated dashboard playground proxy (uses account session, never puts API key in URL)."""
        svc, user = _require_user(request)
        ip = request.client.host if request.client else None
        try:
            return svc.gateway.chat_completions(
                raw_api_key=None,
                model_id=req.model,
                messages=req.messages,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                stream=False,
                client_ip=ip,
                session_override_user=user,
            )
        except GatewayError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc), "request_id": exc.request_id}},
            ) from exc

    @router.post("/payments/webhook/{provider}")
    async def payment_webhook(provider: str, request: Request):
        svc = _get_dev_service(ctx_getter)
        raw_body = await request.body()
        if provider.strip().lower() == "midtrans":
            try:
                return svc.payments.handle_midtrans_webhook(raw_body=raw_body)
            except BillingError as exc:
                raise HTTPException(
                    status_code=exc.status_code,
                    detail={"error": {"code": exc.code, "message": str(exc)}},
                ) from exc
        sig = (
            request.headers.get("X-GajahMada-Signature")
            or request.headers.get("X-Callback-Signature")
            or request.headers.get("X-Webhook-Signature")
        )
        try:
            return svc.payments.handle_webhook(provider=provider, raw_body=raw_body, signature_header=sig)
        except BillingError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc)}},
            ) from exc

    return router
