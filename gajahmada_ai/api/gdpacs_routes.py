"""
FastAPI Routers for GajahMada Dynamic Pairing & API Credential System (GDPACS).

Mounted at both `/api/v2/gdpacs` (canonical v2 convention) and `/api/v1` (design spec paths).
Enforces:
- Dedicated anti-brute-force rate limiting on enrollment and credential validation.
- Rejection of credentials passed in URL query parameters.
- Strict backend Admin/Operator RBAC via `AuthManager.authenticate_request()` or GDPACS `ADMIN_API_KEY`.
- Zero raw secret leakage in status, list, or audit responses.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from gajahmada_ai.security.gdpacs import (
    CredentialType,
    GDPACSCredentialError,
    GDPACSPairingError,
    IdentityType,
)
from gajahmada_ai.security.rate_limit import SlidingWindowRateLimiter


class NodePairingRequestBody(BaseModel):
    node_id: str
    ed25519_pubkey: str
    requested_scopes: Optional[List[str]] = None
    deployment_id: Optional[str] = None
    wallet_address: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class NodePairingVerifyBody(BaseModel):
    request_id: str
    node_id: str
    pairing_code: str
    challenge_signature: str


class ModelPairingRequestBody(BaseModel):
    model_id: str
    model_family: str = "BUMBLECORE"
    model_version: str = "1.0.0"
    checkpoint_dir: str
    model_license: str = "Apache-2.0"
    release_manifest_sha256: str = ""
    deployment_id: str = "default-deployment"
    deployment_tier: str = "inference"
    requested_scopes: Optional[List[str]] = None
    authorized_nodes: Optional[List[str]] = None
    runtime_endpoint: Optional[str] = None


class ModelPairingVerifyBody(BaseModel):
    request_id: str
    model_id: str
    pairing_code: str
    checkpoint_sha256: str


class CredentialCreateBody(BaseModel):
    credential_type: str
    owner_identity_type: str
    owner_identity_id: str
    bound_resource_id: str
    scopes: List[str]
    ttl_seconds: int = Field(default=86400 * 30, ge=60, le=86400 * 365)
    environment: str = "production"


class CredentialRotateBody(BaseModel):
    credential_id: str
    grace_period_sec: int = Field(default=300, ge=0, le=86400)
    ttl_seconds: int = Field(default=86400 * 30, ge=60, le=86400 * 365)


class CredentialRevokeBody(BaseModel):
    credential_id: str
    reason: str = "OPERATOR_REVOKED"


class AuthValidateBody(BaseModel):
    required_scope: Optional[str] = None
    expected_resource_id: Optional[str] = None
    expected_owner_id: Optional[str] = None


class AdminApproveBody(BaseModel):
    request_id: str


class AdminRejectBody(BaseModel):
    request_id: str
    reason: str = "ADMIN_REJECTED"


class AdminSuspendBody(BaseModel):
    target_id: str
    reason: str = "ADMIN_SUSPENDED"


def create_gdpacs_router(get_runtime: Callable[[], Dict[str, Any]], *, prefix: str = "/api/v2/gdpacs") -> APIRouter:
    router = APIRouter(prefix=prefix, tags=["GDPACS Pairing & Credentials"])
    enroll_limiter = SlidingWindowRateLimiter(max_requests=30, window_seconds=60.0)

    def _check_query_param_leak(request: Request) -> None:
        for bad_q in ("api_key", "apikey", "token", "secret", "key"):
            if bad_q in request.query_params:
                raise HTTPException(
                    status_code=400,
                    detail="QUERY_PARAM_CREDENTIAL_FORBIDDEN: Send credentials via Authorization or X-API-Key header only.",
                )

    def _rate_limit(request: Request, bucket: str) -> None:
        ip = request.client.host if request.client else "unknown"
        allowed, _remaining = enroll_limiter.check(f"{ip}:{bucket}")
        if not allowed:
            raise HTTPException(status_code=429, detail="GDPACS rate limit exceeded; try again later.")

    def _get_gdpacs():
        rt = get_runtime()
        svc = rt.get("gdpacs_service")
        if svc is None:
            raise HTTPException(status_code=503, detail="GDPACS service not initialized.")
        if not svc.enabled:
            raise HTTPException(status_code=503, detail="GDPACS is disabled via GAJAHMADA_GDPACS_ENABLED=false.")
        return svc

    def _extract_header_token(request: Request) -> str:
        _check_query_param_leak(request)
        key = request.headers.get("X-API-Key") or ""
        if not key:
            auth_hdr = request.headers.get("Authorization") or ""
            if auth_hdr.lower().startswith("bearer "):
                key = auth_hdr[7:].strip()
        return key

    def _require_admin_or_operator(request: Request, *, require_admin: bool = False) -> str:
        _check_query_param_leak(request)
        rt = get_runtime()
        auth = rt.get("auth")
        svc = _get_gdpacs()
        raw_tok = _extract_header_token(request)

        # 1. Check GDPACS ADMIN_API_KEY
        if raw_tok.startswith("gm_admin_"):
            v = svc.authz.authorize(raw_token=raw_tok, required_scope="system:admin" if require_admin else None)
            if v.get("authorized"):
                return str(v["owner_identity_id"])

        # 2. Fallback to existing AuthManager (100% backward compatible)
        if auth is not None:
            cap = "system:admin" if require_admin else "learning:propose"
            actor = auth.authenticate_request(request, required_capability=cap)
            if actor is not None:
                return str(actor.get("actor") or actor.get("role") or "operator")

        raise HTTPException(
            status_code=401,
            detail="Admin API key required." if require_admin else "Operator or Admin API key required.",
        )

    # ── Pairing Endpoints ──────────────────────────────────────────────

    @router.post("/pairing/node/request")
    def pairing_node_request(body: NodePairingRequestBody, request: Request):
        _rate_limit(request, "node_enroll")
        svc = _get_gdpacs()
        try:
            return svc.pairing.request_node_pairing(**body.model_dump())
        except GDPACSPairingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/pairing/node/verify")
    def pairing_node_verify(body: NodePairingVerifyBody, request: Request):
        _rate_limit(request, "node_verify")
        svc = _get_gdpacs()
        try:
            return svc.pairing.verify_node_pairing(**body.model_dump())
        except GDPACSPairingError as exc:
            code = 403 if exc.code in ("INVALID_CHALLENGE_SIGNATURE", "INVALID_PAIRING_CODE", "PAIRING_TOKEN_REPLAY") else 400
            raise HTTPException(status_code=code, detail=str(exc)) from exc

    @router.post("/pairing/model/request")
    def pairing_model_request(body: ModelPairingRequestBody, request: Request):
        actor = _require_admin_or_operator(request)
        svc = _get_gdpacs()
        try:
            return svc.pairing.request_model_pairing(**body.model_dump(), requested_by=actor)
        except GDPACSPairingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/pairing/model/verify")
    def pairing_model_verify(body: ModelPairingVerifyBody, request: Request):
        actor = _require_admin_or_operator(request)
        svc = _get_gdpacs()
        try:
            return svc.pairing.verify_model_pairing(
                request_id=body.request_id,
                model_id=body.model_id,
                pairing_code=body.pairing_code,
                checkpoint_sha256=body.checkpoint_sha256,
                verified_by=actor,
            )
        except GDPACSPairingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/pairing/status/{request_id}")
    def pairing_status(request_id: str, request: Request):
        _require_admin_or_operator(request)
        svc = _get_gdpacs()
        st = svc.pairing.get_pairing_status(request_id)
        if st is None:
            raise HTTPException(status_code=404, detail="Pairing request not found.")
        return st

    # ── Credential Management Endpoints ────────────────────────────────

    @router.post("/credentials/create")
    def credentials_create(body: CredentialCreateBody, request: Request):
        actor = _require_admin_or_operator(request, require_admin=True)
        svc = _get_gdpacs()
        try:
            return svc.credentials.create_credential(
                credential_type=CredentialType(body.credential_type),
                owner_identity_type=IdentityType(body.owner_identity_type),
                owner_identity_id=body.owner_identity_id,
                bound_resource_id=body.bound_resource_id,
                scopes=body.scopes,
                issuer_identity=actor,
                ttl_seconds=body.ttl_seconds,
                environment=body.environment,
            )
        except (GDPACSCredentialError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/credentials/rotate")
    def credentials_rotate(body: CredentialRotateBody, request: Request):
        actor = _require_admin_or_operator(request, require_admin=True)
        svc = _get_gdpacs()
        try:
            return svc.credentials.rotate_credential(
                body.credential_id,
                rotated_by=actor,
                grace_period_sec=body.grace_period_sec,
                ttl_seconds=body.ttl_seconds,
            )
        except GDPACSCredentialError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/credentials/revoke")
    def credentials_revoke(body: CredentialRevokeBody, request: Request):
        actor = _require_admin_or_operator(request, require_admin=True)
        svc = _get_gdpacs()
        try:
            return svc.credentials.revoke_credential(body.credential_id, revoked_by=actor, reason=body.reason)
        except GDPACSCredentialError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/credentials/status")
    def credentials_status(request: Request, owner_identity_id: Optional[str] = None):
        _require_admin_or_operator(request)
        svc = _get_gdpacs()
        creds = svc.credentials.list_credentials(owner_identity_id=owner_identity_id)
        return {
            "count": len(creds),
            "credentials": creds,
            "nodes": svc.pairing.list_nodes(),
            "models": svc.pairing.list_models(),
        }

    @router.get("/credentials/audit")
    def credentials_audit(request: Request, limit: int = 100):
        _require_admin_or_operator(request, require_admin=True)
        svc = _get_gdpacs()
        logs = svc.credentials.list_audit_logs(limit=min(limit, 500))
        return {"count": len(logs), "events": logs}

    # ── Unified & Distributed Authorization Endpoints ──────────────────

    @router.post("/auth/validate")
    def auth_validate(body: AuthValidateBody, request: Request):
        _rate_limit(request, "auth_validate")
        raw_tok = _extract_header_token(request)
        svc = _get_gdpacs()
        res = svc.authz.authorize(
            raw_token=raw_tok,
            required_scope=body.required_scope,
            expected_resource_id=body.expected_resource_id,
            expected_owner_id=body.expected_owner_id,
            from_query_param=False,
        )
        if not res.get("authorized"):
            raise HTTPException(status_code=401, detail=res.get("code", "UNAUTHORIZED"))
        return res

    @router.get("/auth/policy")
    @router.post("/auth/sync")
    def auth_policy_sync(request: Request):
        _require_admin_or_operator(request)
        svc = _get_gdpacs()
        return svc.authz.issue_signed_policy()

    # ── Status & Administration Endpoints ──────────────────────────────

    @router.get("/status")
    def gdpacs_status():
        svc = _get_gdpacs()
        return svc.status_summary()

    @router.get("/admin/pairing/requests")
    def admin_pairing_requests(request: Request, state: Optional[str] = None):
        _require_admin_or_operator(request)
        svc = _get_gdpacs()
        with svc.credentials._connect() as conn:
            if state:
                rows = conn.execute(
                    "SELECT request_id, subject_type, subject_id, state, requested_scopes, created_at FROM gdpacs_pairing_requests WHERE state = ? ORDER BY created_at DESC LIMIT 100",
                    (state,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT request_id, subject_type, subject_id, state, requested_scopes, created_at FROM gdpacs_pairing_requests ORDER BY created_at DESC LIMIT 100"
                ).fetchall()
        return {"count": len(rows), "requests": [dict(r) for r in rows]}

    @router.post("/admin/pairing/approve")
    def admin_pairing_approve(body: AdminApproveBody, request: Request):
        admin_id = _require_admin_or_operator(request, require_admin=True)
        svc = _get_gdpacs()
        try:
            return svc.pairing.approve_pairing(body.request_id, admin_id=admin_id)
        except GDPACSPairingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/admin/pairing/reject")
    def admin_pairing_reject(body: AdminRejectBody, request: Request):
        admin_id = _require_admin_or_operator(request, require_admin=True)
        svc = _get_gdpacs()
        try:
            return svc.pairing.reject_pairing(body.request_id, admin_id=admin_id, reason=body.reason)
        except GDPACSPairingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/admin/node/suspend")
    def admin_node_suspend(body: AdminSuspendBody, request: Request):
        admin_id = _require_admin_or_operator(request, require_admin=True)
        svc = _get_gdpacs()
        try:
            return svc.pairing.suspend_node(body.target_id, admin_id=admin_id, reason=body.reason)
        except GDPACSPairingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/admin/model/suspend")
    def admin_model_suspend(body: AdminSuspendBody, request: Request):
        admin_id = _require_admin_or_operator(request, require_admin=True)
        svc = _get_gdpacs()
        try:
            return svc.pairing.suspend_model(body.target_id, admin_id=admin_id, reason=body.reason)
        except GDPACSPairingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
