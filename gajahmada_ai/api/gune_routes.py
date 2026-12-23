"""
GUNE Phase 8 & Section 15 — FastAPI Router for Universal Node Enrollment (`/api/v2/nodes/*`).

Endpoints:
- POST /api/v2/nodes/enroll
- POST /api/v2/nodes/challenge
- POST /api/v2/nodes/verify
- GET  /api/v2/nodes/status
- GET  /api/v2/nodes/status/{node_id}
- GET  /api/v2/nodes/history
- POST /api/v2/nodes/heartbeat
- POST /api/v2/nodes/jobs/ack
- PUT  /api/v2/nodes/capabilities
- POST /api/v2/nodes/credential/renew
- POST /api/v2/nodes/credential/revoke
- POST /api/v2/nodes/suspend
- POST /api/v2/nodes/reactivate
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from gajahmada_ai.enrollment.service import GUNEEnrollmentError, GUNEService
from gajahmada_ai.security.rate_limit import SlidingWindowRateLimiter


class GUNEEnrollRequest(BaseModel):
    node_id: str = Field(..., min_length=32, max_length=128)
    ed25519_pubkey: str = Field(..., min_length=32, max_length=128)
    deployment_id: str = Field(..., min_length=4, max_length=128)
    runtime_environment: str = Field(default="vercel", max_length=32)
    software_version: str = Field(default="2.9.1", max_length=32)
    gip_version: str = Field(default="GIP/2.0", max_length=16)
    gdpacs_version: str = Field(default="1.0", max_length=16)
    node_name: str = Field(default="gajahmada-fork-node", max_length=96)
    operator_id: Optional[str] = Field(default=None, max_length=128)
    repository_url: Optional[str] = Field(default=None, max_length=256)
    upstream_repo: str = Field(default="hoed/gajahmada-ai", max_length=128)
    fork_repo: Optional[str] = Field(default=None, max_length=128)
    git_commit_sha: Optional[str] = Field(default=None, max_length=64)
    git_branch: Optional[str] = Field(default="main", max_length=64)
    build_id: Optional[str] = Field(default=None, max_length=96)
    deployment_url: Optional[str] = Field(default=None, max_length=256)
    key_version: int = Field(default=1, ge=1, le=10000)
    idempotency_key: Optional[str] = Field(default=None, max_length=128)
    rotation_certificate: Optional[Dict[str, Any]] = None
    status: Optional[str] = Field(default=None, max_length=32)  # Rejected if client sends 'ACTIVE'


class GUNEVerifyRequest(BaseModel):
    enrollment_id: str = Field(..., min_length=6, max_length=64)
    challenge_id: str = Field(..., min_length=6, max_length=64)
    node_id: str = Field(..., min_length=32, max_length=128)
    deployment_id: str = Field(..., min_length=4, max_length=128)
    challenge_signature: str = Field(..., min_length=64, max_length=256)
    capability_manifest: Dict[str, Any]
    status: Optional[str] = Field(default=None, max_length=32)


class GUNEHeartbeatRequest(BaseModel):
    node_id: str = Field(..., min_length=32, max_length=128)
    deployment_id: str = Field(..., min_length=4, max_length=128)
    timestamp: float
    signature: str = Field(..., min_length=64, max_length=256)
    health_metrics: Optional[Dict[str, Any]] = None


class GUNEJobAckRequest(BaseModel):
    node_id: str = Field(..., min_length=32, max_length=128)
    job_id: str = Field(..., min_length=4, max_length=64)
    result: Dict[str, Any] = Field(default_factory=dict)
    signature: str = Field(..., min_length=64, max_length=256)


class GUNECapabilityUpdateRequest(BaseModel):
    node_id: str = Field(..., min_length=32, max_length=128)
    capability_manifest: Dict[str, Any]


class GUNERenewCredentialRequest(BaseModel):
    node_id: str = Field(..., min_length=32, max_length=128)
    grace_period_sec: int = Field(default=120, ge=0, le=3600)


class GUNELifecycleActionRequest(BaseModel):
    node_id: str = Field(..., min_length=32, max_length=128)
    reason: str = Field(default="OPERATOR_ACTION", max_length=256)


class GUNEJobEnqueueRequest(BaseModel):
    target_node_id: str = Field(..., min_length=32, max_length=128)
    job_type: str = Field(..., min_length=2, max_length=64)
    payload: Dict[str, Any] = Field(default_factory=dict)
    idempotency_key: Optional[str] = Field(default=None, max_length=128)


class GUNESweepStaleRequest(BaseModel):
    heartbeat_timeout_sec: float = Field(default=180.0, ge=5.0, le=86400.0)


def create_gune_router(get_runtime: Callable[[], Dict[str, Any]]) -> APIRouter:
    router = APIRouter(prefix="/api/v2/nodes", tags=["GUNE Universal Node Enrollment"])
    limiter = SlidingWindowRateLimiter(max_requests=45, window_seconds=60.0)

    def _forbid_query_secrets(request: Request) -> None:
        for bad_q in ("api_key", "apikey", "token", "secret", "key", "private_key"):
            if bad_q in request.query_params:
                raise HTTPException(
                    status_code=400,
                    detail="QUERY_PARAM_CREDENTIAL_FORBIDDEN: Pass credentials via Authorization or X-API-Key header only.",
                )

    def _rate_limit(request: Request, bucket: str) -> None:
        ip = request.client.host if request.client else "unknown"
        allowed, _rem = limiter.check(f"{ip}:{bucket}")
        if not allowed:
            raise HTTPException(status_code=429, detail="GUNE rate limit exceeded; retry later.")

    def _extract_token(request: Request) -> str:
        _forbid_query_secrets(request)
        auth = request.headers.get("authorization", "").strip()
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return request.headers.get("x-api-key", "").strip()

    def _get_gune() -> GUNEService:
        rt = get_runtime()
        svc = rt.get("gune_service")
        if svc is None:
            raise HTTPException(status_code=503, detail="GUNE service not initialized.")
        # Ensure GIP peers stay hydrated across multi-instance calls
        svc.hydrate_gip_peers()
        return svc

    def _resolve_admin_or_self_node(
        request: Request,
        target_node_id: Optional[str] = None,
        *,
        require_admin: bool = False,
        allow_quarantined_self_status: bool = False,
    ) -> Dict[str, str]:
        """Authorize either an Admin/Operator OR the bound node's own active NODE_API_KEY."""
        _forbid_query_secrets(request)
        rt = get_runtime()
        raw_tok = _extract_token(request)

        # 1. Check GDPACS NODE_API_KEY / ADMIN_API_KEY
        gdpacs = rt.get("gdpacs_service")
        if gdpacs is not None and raw_tok:
            if raw_tok.startswith("gm_admin_"):
                dec = gdpacs.authorize(raw_api_key=raw_tok, required_scope="admin:nodes")
                if not dec.allowed:
                    dec = gdpacs.authorize(raw_api_key=raw_tok, required_scope="admin:pairing")
                if dec.allowed:
                    return {"role": "admin", "actor_id": dec.details.get("owner_identity_id", "gdpacs_admin")}
            elif raw_tok.startswith("gm_node_") and not require_admin:
                dec = gdpacs.authorize(
                    raw_api_key=raw_tok,
                    required_scope="node:heartbeat",
                    expected_owner_id=target_node_id,
                )
                if dec.allowed:
                    owner = str(dec.details.get("owner_identity_id") or "")
                    if target_node_id is None or owner == target_node_id:
                        return {"role": "self_node", "actor_id": owner}
                elif allow_quarantined_self_status and dec.reason == "NODE_NOT_ACTIVE:QUARANTINED":
                    # Read-only self-status polling while QUARANTINED (never grants heartbeat/jobs/inference)
                    val = gdpacs.credentials.validate_token(
                        raw_tok,
                        required_scope="node:heartbeat",
                        expected_owner_id=target_node_id,
                    )
                    if val.get("valid"):
                        owner = str(val.get("owner_identity_id") or "")
                        if target_node_id is None or owner == target_node_id:
                            return {"role": "self_node", "actor_id": owner}

        # 2. Legacy AuthManager admin/operator check
        auth_mgr = rt.get("auth")
        if auth_mgr is not None:
            cap = "system:admin" if require_admin else "network:manage"
            ctx = auth_mgr.authenticate_request(request, required_capability=cap)
            return {"role": ctx["role"], "actor_id": ctx.get("actor_id", ctx["role"])}

        raise HTTPException(status_code=401, detail="Authorized Admin/Operator or bound NODE_API_KEY required.")

    def _record_security_event(event_type: str, actor: str, outcome: str, details: Dict[str, Any]) -> None:
        rt = get_runtime()
        aud = rt.get("audit_logger")
        if aud is not None:
            try:
                aud.record(
                    event_type=event_type,
                    severity="MEDIUM" if outcome == "OK" else "HIGH",
                    actor=actor[:32],
                    action=event_type,
                    outcome=outcome,
                    details=details,
                )
            except Exception:
                pass

    @router.post("/enroll")
    @router.post("/challenge")
    def enroll_or_challenge_node(body: GUNEEnrollRequest, request: Request):
        _forbid_query_secrets(request)
        _rate_limit(request, "gune_enroll")
        gune = _get_gune()
        try:
            res = gune.request_enrollment(
                node_id=body.node_id,
                ed25519_pubkey=body.ed25519_pubkey,
                deployment_id=body.deployment_id,
                runtime_environment=body.runtime_environment,
                software_version=body.software_version,
                gip_version=body.gip_version,
                gdpacs_version=body.gdpacs_version,
                node_name=body.node_name,
                operator_id=body.operator_id,
                repository_url=body.repository_url,
                upstream_repo=body.upstream_repo,
                fork_repo=body.fork_repo,
                git_commit_sha=body.git_commit_sha,
                git_branch=body.git_branch,
                build_id=body.build_id,
                deployment_url=body.deployment_url,
                key_version=body.key_version,
                idempotency_key=body.idempotency_key,
                rotation_certificate=body.rotation_certificate,
                client_supplied_status=body.status,
            )
            _record_security_event("GUNE_ENROLL_CHALLENGE", body.node_id, "OK", {"deployment_id": body.deployment_id})
            return res
        except GUNEEnrollmentError as exc:
            _record_security_event("GUNE_ENROLL_CHALLENGE", body.node_id, "REJECTED", {"code": exc.code})
            raise HTTPException(status_code=exc.http_status, detail={"code": exc.code, "message": exc.message}) from exc

    @router.post("/verify")
    def verify_node_enrollment(body: GUNEVerifyRequest, request: Request):
        _forbid_query_secrets(request)
        _rate_limit(request, "gune_verify")
        gune = _get_gune()
        try:
            res = gune.verify_and_activate(
                enrollment_id=body.enrollment_id,
                challenge_id=body.challenge_id,
                node_id=body.node_id,
                deployment_id=body.deployment_id,
                challenge_signature=body.challenge_signature,
                capability_manifest=body.capability_manifest,
                client_supplied_status=body.status,
            )
            _record_security_event("GUNE_NODE_ACTIVATED", body.node_id, "OK", {"enrollment_id": body.enrollment_id})
            return res
        except GUNEEnrollmentError as exc:
            _record_security_event("GUNE_VERIFY_FAILED", body.node_id, "REJECTED", {"code": exc.code})
            raise HTTPException(status_code=exc.http_status, detail={"code": exc.code, "message": exc.message}) from exc

    @router.get("/status")
    def nodes_enrollment_status(request: Request, node_id: Optional[str] = None, limit: int = 100):
        actor = _resolve_admin_or_self_node(request, target_node_id=node_id, allow_quarantined_self_status=True)
        gune = _get_gune()
        if actor["role"] == "self_node":
            st = gune.get_node_status(actor["actor_id"])
            if st is None:
                raise HTTPException(status_code=404, detail="Node status not found.")
            return {"count": 1, "nodes": [st], "durability": gune.store.durability_report()}
        if node_id:
            st = gune.get_node_status(node_id)
            if st is None:
                raise HTTPException(status_code=404, detail="Node status not found.")
            return {"count": 1, "nodes": [st], "durability": gune.store.durability_report()}
        nodes = gune.list_enrolled_nodes(limit=min(limit, 250))
        return {"count": len(nodes), "nodes": nodes, "durability": gune.store.durability_report()}

    @router.get("/status/{node_id}")
    def single_node_enrollment_status(node_id: str, request: Request):
        _resolve_admin_or_self_node(request, target_node_id=node_id, allow_quarantined_self_status=True)
        gune = _get_gune()
        st = gune.get_node_status(node_id)
        if st is None:
            raise HTTPException(status_code=404, detail="Node not found.")
        return st

    @router.get("/history")
    def nodes_enrollment_history(request: Request, node_id: Optional[str] = None, limit: int = 100):
        actor = _resolve_admin_or_self_node(request, target_node_id=node_id)
        gune = _get_gune()
        target = actor["actor_id"] if actor["role"] == "self_node" else node_id
        events = gune.get_enrollment_history(node_id=target, limit=min(limit, 300))
        return {"count": len(events), "history": events}

    @router.post("/heartbeat")
    def node_heartbeat(body: GUNEHeartbeatRequest, request: Request):
        _rate_limit(request, "gune_heartbeat")
        raw_tok = _extract_token(request)
        if not raw_tok:
            raise HTTPException(status_code=401, detail="NODE_API_KEY required in header.")
        gune = _get_gune()
        try:
            return gune.record_heartbeat(
                node_id=body.node_id,
                deployment_id=body.deployment_id,
                raw_api_key=raw_tok,
                timestamp=body.timestamp,
                signature=body.signature,
                health_metrics=body.health_metrics,
            )
        except GUNEEnrollmentError as exc:
            raise HTTPException(status_code=exc.http_status, detail={"code": exc.code, "message": exc.message}) from exc

    @router.post("/jobs/ack")
    def node_job_ack(body: GUNEJobAckRequest, request: Request):
        _rate_limit(request, "gune_job_ack")
        raw_tok = _extract_token(request)
        if not raw_tok:
            raise HTTPException(status_code=401, detail="NODE_API_KEY required in header.")
        gune = _get_gune()
        try:
            return gune.acknowledge_serverless_job(
                node_id=body.node_id,
                raw_api_key=raw_tok,
                job_id=body.job_id,
                result=body.result,
                signature=body.signature,
            )
        except GUNEEnrollmentError as exc:
            raise HTTPException(status_code=exc.http_status, detail={"code": exc.code, "message": exc.message}) from exc

    @router.put("/capabilities")
    def update_node_capabilities(body: GUNECapabilityUpdateRequest, request: Request):
        _rate_limit(request, "gune_capabilities")
        raw_tok = _extract_token(request)
        if not raw_tok:
            raise HTTPException(status_code=401, detail="NODE_API_KEY required in header.")
        gune = _get_gune()
        try:
            return gune.update_capabilities(
                node_id=body.node_id,
                raw_api_key=raw_tok,
                capability_manifest=body.capability_manifest,
            )
        except GUNEEnrollmentError as exc:
            raise HTTPException(status_code=exc.http_status, detail={"code": exc.code, "message": exc.message}) from exc

    @router.post("/credential/renew")
    def renew_node_credential(body: GUNERenewCredentialRequest, request: Request):
        _rate_limit(request, "gune_renew")
        raw_tok = _extract_token(request)
        if not raw_tok:
            raise HTTPException(status_code=401, detail="NODE_API_KEY required in header.")
        gune = _get_gune()
        try:
            res = gune.renew_node_credential(
                node_id=body.node_id,
                raw_api_key=raw_tok,
                grace_period_sec=body.grace_period_sec,
            )
            _record_security_event("GUNE_CREDENTIAL_RENEWED", body.node_id, "OK", {})
            return res
        except GUNEEnrollmentError as exc:
            raise HTTPException(status_code=exc.http_status, detail={"code": exc.code, "message": exc.message}) from exc

    @router.post("/credential/revoke")
    def revoke_node_credential_or_enrollment(body: GUNELifecycleActionRequest, request: Request):
        actor = _resolve_admin_or_self_node(request, target_node_id=body.node_id)
        gune = _get_gune()
        try:
            res = gune.revoke_node(node_id=body.node_id, actor_id=actor["actor_id"], reason=body.reason)
            _record_security_event("GUNE_NODE_REVOKED", actor["actor_id"], "OK", {"target_node_id": body.node_id})
            return res
        except GUNEEnrollmentError as exc:
            raise HTTPException(status_code=exc.http_status, detail={"code": exc.code, "message": exc.message}) from exc

    @router.post("/suspend")
    def suspend_enrolled_node(body: GUNELifecycleActionRequest, request: Request):
        actor = _resolve_admin_or_self_node(request, target_node_id=body.node_id)
        gune = _get_gune()
        try:
            return gune.suspend_node(node_id=body.node_id, actor_id=actor["actor_id"], reason=body.reason)
        except GUNEEnrollmentError as exc:
            raise HTTPException(status_code=exc.http_status, detail={"code": exc.code, "message": exc.message}) from exc

    @router.post("/reactivate")
    def reactivate_enrolled_node(body: GUNELifecycleActionRequest, request: Request):
        actor = _resolve_admin_or_self_node(request, target_node_id=body.node_id, require_admin=True)
        gune = _get_gune()
        try:
            return gune.reactivate_node(node_id=body.node_id, admin_id=actor["actor_id"], reason=body.reason)
        except GUNEEnrollmentError as exc:
            raise HTTPException(status_code=exc.http_status, detail={"code": exc.code, "message": exc.message}) from exc

    @router.post("/approve")
    def approve_quarantined_node(body: GUNELifecycleActionRequest, request: Request):
        actor = _resolve_admin_or_self_node(request, target_node_id=body.node_id, require_admin=True)
        gune = _get_gune()
        try:
            res = gune.approve_node(node_id=body.node_id, admin_id=actor["actor_id"], reason=body.reason)
            _record_security_event("GUNE_NODE_APPROVED", actor["actor_id"], "OK", {"target_node_id": body.node_id})
            return res
        except GUNEEnrollmentError as exc:
            raise HTTPException(status_code=exc.http_status, detail={"code": exc.code, "message": exc.message}) from exc

    @router.post("/jobs")
    def enqueue_node_job(body: GUNEJobEnqueueRequest, request: Request):
        actor = _resolve_admin_or_self_node(request, target_node_id=body.target_node_id, require_admin=True)
        gune = _get_gune()
        st = gune.get_node_status(body.target_node_id)
        if st is None:
            raise HTTPException(status_code=404, detail="Target node not found.")
        if st.get("state") != "ACTIVE":
            raise HTTPException(
                status_code=409,
                detail={"code": "NODE_NOT_ACTIVE", "message": f"Target node is in state '{st.get('state')}', not ACTIVE."},
            )
        try:
            res = gune.enqueue_serverless_job(
                target_node_id=body.target_node_id,
                job_type=body.job_type,
                payload=body.payload,
                idempotency_key=body.idempotency_key,
                strict_allowlist=True,
            )
        except GUNEEnrollmentError as exc:
            raise HTTPException(status_code=exc.http_status, detail={"code": exc.code, "message": exc.message}) from exc
        _record_security_event("GUNE_JOB_ENQUEUED", actor["actor_id"], "OK", {"job_id": res["job_id"], "target_node_id": body.target_node_id})
        return res

    @router.get("/jobs/{job_id}")
    def get_node_job_status(job_id: str, request: Request):
        gune = _get_gune()
        job = gune.get_serverless_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        _resolve_admin_or_self_node(request, target_node_id=job["target_node_id"])
        return job

    @router.post("/maintenance/sweep-stale")
    def sweep_stale_nodes(body: GUNESweepStaleRequest, request: Request):
        actor = _resolve_admin_or_self_node(request, require_admin=True)
        gune = _get_gune()
        res = gune.sweep_stale_nodes_and_leases(heartbeat_timeout_sec=body.heartbeat_timeout_sec)
        _record_security_event("GUNE_STALE_SWEEP", actor["actor_id"], "OK", {"degraded": len(res["degraded_nodes"]), "requeued": len(res["requeued_jobs"])})
        return res

    return router
