"""
FastAPI Router for Automatic Collaborative Training Coordinator (`/api/v2/collaborative/*`, `Phase 4`).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from gajahmada_ai.learning.collaborative import CollaborativeTrainingError

router = APIRouter(prefix="/api/v2/collaborative", tags=["Collaborative Training"])

_CTX_GETTER = None


def configure_collaborative_routes(ctx_getter=None) -> None:
    global _CTX_GETTER
    _CTX_GETTER = ctx_getter


def _get_ctx(request: Request) -> Dict[str, Any]:
    if _CTX_GETTER is not None:
        return _CTX_GETTER()
    return getattr(request.app.state, "runtime_ctx", None) or {}


def _get_collab(request: Request):
    ctx = _get_ctx(request)
    collab = ctx.get("collaborative_coordinator")
    if collab is None:
        raise HTTPException(status_code=503, detail="Collaborative coordinator not initialized.")
    return collab


def _require_admin_or_operator(request: Request):
    ctx = _get_ctx(request)
    auth = ctx.get("auth")
    gdpacs = ctx.get("gdpacs_service")
    api_key = request.headers.get("X-API-Key") or ""
    if not api_key:
        auth_hdr = request.headers.get("Authorization") or ""
        if auth_hdr.lower().startswith("bearer "):
            api_key = auth_hdr[7:].strip()
    if gdpacs is not None and api_key.startswith(("gm_admin_", "gm_node_")):
        v = gdpacs.authz.authorize(raw_token=api_key)
        if v.get("authorized") and (
            v.get("credential_type") == "ADMIN_API_KEY" or "node:admin" in (v.get("scopes") or [])
        ):
            return v
    if auth is None:
        raise HTTPException(status_code=503, detail="AuthManager unavailable.")
    actor = auth.authenticate_request(request, required_capability="learning:propose")
    if actor is None:
        raise HTTPException(status_code=401, detail="Operator or Admin API key required.")
    return actor


class NodeRegisterBody(BaseModel):
    node_id: str
    ed25519_pubkey: str
    capabilities: Dict[str, Any]
    signature: str
    nonce: str
    timestamp_epoch: float


class CreateRoundBody(BaseModel):
    model_name: str
    model_version: str
    base_checkpoint_dir: str
    dataset_id: str
    dataset_manifest_sha256: str
    num_jobs: int = Field(default=2, ge=1, le=64)
    aggregation_strategy: str = "fedavg"
    training_config: Optional[Dict[str, Any]] = None
    requires_gpu: bool = False
    min_ram_mb: int = 512
    job_ttl_sec: int = 3600


class NodeSignedActionBody(BaseModel):
    node_id: str
    signature: str
    nonce: str
    timestamp_epoch: float


class HeartbeatBody(NodeSignedActionBody):
    job_id: str
    status: str = "RUNNING"
    progress: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


@router.post("/nodes/register")
def register_node(body: NodeRegisterBody, request: Request):
    collab = _get_collab(request)
    try:
        return collab.register_node(**body.model_dump())
    except CollaborativeTrainingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/rounds")
def create_round(body: CreateRoundBody, request: Request):
    _require_admin_or_operator(request)
    collab = _get_collab(request)
    try:
        return collab.create_round_and_jobs(**body.model_dump())
    except (CollaborativeTrainingError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/claim")
def claim_job(body: NodeSignedActionBody, request: Request):
    collab = _get_collab(request)
    try:
        job = collab.claim_job(**body.model_dump())
        return {"job": job}
    except CollaborativeTrainingError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.post("/jobs/heartbeat")
def job_heartbeat(body: HeartbeatBody, request: Request):
    collab = _get_collab(request)
    try:
        return collab.report_heartbeat(**body.model_dump())
    except CollaborativeTrainingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/rounds/{round_id}")
def get_round_status(round_id: str, request: Request):
    collab = _get_collab(request)
    try:
        return collab.get_round_status(round_id)
    except CollaborativeTrainingError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/rounds/{round_id}/reap")
def reap_expired_leases(round_id: str, request: Request):
    _require_admin_or_operator(request)
    collab = _get_collab(request)
    return collab.reap_expired_leases()
