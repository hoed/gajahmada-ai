"""
GajahMada AI — Federated Contribution Protocol API Routes (`gajahmada_ai/api/contribution_routes.py`).

Prefix: `/api/v2/model`
Endpoints:
  - POST /api/v2/model/contribute                        (HF write-token auth + optional Ed25519 signature)
  - PUT  /api/v2/model/contribute/{contribution_id}/upload (one-time token staged upload -> triggers pipeline)
  - GET  /api/v2/model/contribute/{contribution_id}/status (public status + rejection_reason)
  - GET  /api/v2/model/contributions                     (operator/admin only, paginated)
"""
from __future__ import annotations

import hmac
import importlib
import logging
import os
import secrets
import time
from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request
from pydantic import BaseModel, Field

from gajahmada_ai.gnnm.contribution.config import ContributionConfig, DEFAULT_REPO_ID
from gajahmada_ai.gnnm.contribution.pipeline import run_contribution_pipeline
from gajahmada_ai.gnnm.contribution.storage import ContributionStatus, ContributionStorage
from gajahmada_ai.gnnm.contribution.verifier import ContributionVerifier, EXPECTED_300M_PARAMS
from gajahmada_ai.security.context import AccessContext
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.rate_limit import SlidingWindowRateLimiter

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2/model", tags=["GajahMada Federated Contribution Protocol"])

# Runtime singletons / test-injectable hooks
_state: Dict[str, Any] = {
    "storage": None,
    "config": None,
    "auth_getter": None,
    "hf_token_verifier": None,
    "hf_uploader": None,
    "hf_stats_fetcher": None,
    "rate_limiter": SlidingWindowRateLimiter(max_requests=30, window_seconds=3600.0),
}


def configure_contribution_routes(
    *,
    storage: Optional[ContributionStorage] = None,
    config: Optional[ContributionConfig] = None,
    auth_getter: Optional[Callable[[], Any]] = None,
    hf_token_verifier: Optional[Callable[[str, str], Dict[str, Any]]] = None,
    hf_uploader: Optional[Callable[..., Dict[str, Any]]] = None,
    hf_stats_fetcher: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> None:
    """Configure runtime dependencies or inject test doubles."""
    if storage is not None:
        _state["storage"] = storage
    if config is not None:
        _state["config"] = config
    if auth_getter is not None:
        _state["auth_getter"] = auth_getter
    if hf_token_verifier is not None:
        _state["hf_token_verifier"] = hf_token_verifier
    if hf_uploader is not None:
        _state["hf_uploader"] = hf_uploader
    if hf_stats_fetcher is not None:
        _state["hf_stats_fetcher"] = hf_stats_fetcher


def _get_config() -> ContributionConfig:
    return _state["config"] or ContributionConfig.from_env()


def _get_storage(cfg: ContributionConfig) -> ContributionStorage:
    if _state["storage"] is not None:
        return _state["storage"]
    st = ContributionStorage(cfg.db_path)
    _state["storage"] = st
    return st


def _verify_hf_write_token(hf_token: str, repo_id: str) -> Dict[str, Any]:
    """Validate contributor's Hugging Face token via HF `whoami-v2` API."""
    if _state["hf_token_verifier"] is not None:
        return _state["hf_token_verifier"](hf_token, repo_id)

    tok = (hf_token or "").strip()
    if not tok:
        raise HTTPException(status_code=401, detail="Missing X-API-Key (Hugging Face write token).")

    httpx = importlib.import_module("httpx")
    try:
        with httpx.Client(timeout=8.0, follow_redirects=True) as client:
            resp = client.get(
                "https://huggingface.co/api/whoami-v2",
                headers={"Authorization": f"Bearer {tok}"},
            )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to validate HF token: {type(exc).__name__}") from exc

    if resp.status_code != 200:
        raise HTTPException(status_code=401, detail="Invalid Hugging Face token.")

    info = resp.json() if resp.content else {}
    auth_info = info.get("auth") or {}
    access_token_role = str((auth_info.get("accessToken") or {}).get("role") or "").lower()
    fine_grained = (auth_info.get("accessToken") or {}).get("fineGrained") or {}
    has_write = access_token_role in ("write", "admin")
    if not has_write and fine_grained:
        for perm in fine_grained.get("scoped") or []:
            entity_name = str((perm.get("entity") or {}).get("name") or "")
            if entity_name == repo_id and "repo.write" in (perm.get("permissions") or []):
                has_write = True
                break
    if access_token_role == "read" and not has_write:
        raise HTTPException(status_code=403, detail="Hugging Face token must have write permission.")

    return {
        "valid": True,
        "username": str(info.get("name") or ""),
        "role": access_token_role or "write",
    }


def _verify_optional_node_signature(request: Request, sha256_model: str, global_step: int) -> tuple[Optional[str], bool]:
    node_id = request.headers.get("x-node-id", "").strip()
    sig = request.headers.get("x-signature", "").strip()
    ts = request.headers.get("x-timestamp", "").strip()
    if not (node_id and sig):
        return (node_id or None), False
    try:
        if ts and abs(time.time() - float(ts)) > 300.0:
            raise HTTPException(status_code=401, detail="Contribution Ed25519 timestamp expired.")
        verifier = NodeIdentity(key_path=None)
        payload = f"gajahmada-contribute-v1|{node_id}|{sha256_model.lower()}|{global_step}|{ts}".encode("utf-8")
        if not verifier.verify_message(payload, sig, node_id):
            raise HTTPException(status_code=401, detail="Invalid Ed25519 contribution signature.")
        return node_id, True
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Ed25519 verification error: {exc}") from exc


def _require_operator(request: Request) -> AccessContext:
    getter = _state["auth_getter"]
    if callable(getter):
        auth = getter()
        if auth is not None:
            actor_dict = auth.authenticate_request(request, required_capability="agent:read")
            return AccessContext.from_actor_dict(actor_dict)

    api_key = request.headers.get("x-api-key", "").strip()
    admin_key = os.environ.get("GAJAHMADA_ADMIN_KEY", "").strip()
    if api_key and admin_key and hmac.compare_digest(api_key, admin_key):
        return AccessContext(actor_id="role:admin", actor_role="admin", access_level="admin")
    raise HTTPException(status_code=401, detail="Operator/Admin authentication required.")


class ContributeRequest(BaseModel):
    global_step: int = Field(..., ge=1)
    val_loss: float = Field(..., gt=0.0)
    tokens_processed: int = Field(..., ge=1)
    sha256_model: str = Field(..., min_length=64, max_length=64, pattern=r"^[0-9a-fA-F]{64}$")
    parameter_count: int = Field(..., ge=1)
    training_config: Dict[str, Any] = Field(default_factory=dict)
    contributor_hf_username: str = Field(..., min_length=1, max_length=128)


@router.post("/contribute")
async def submit_contribution(
    req: ContributeRequest,
    request: Request,
    background_tasks: BackgroundTasks,
):
    cfg = _get_config()
    blocked = cfg.runtime_blocked_reason
    if blocked:
        raise HTTPException(status_code=503, detail=blocked)

    hf_token = request.headers.get("x-api-key", "").strip()
    hf_meta = _verify_hf_write_token(hf_token, cfg.repo_id or DEFAULT_REPO_ID)
    node_id, sig_ok = _verify_optional_node_signature(request, req.sha256_model, req.global_step)

    allowed, _ = _state["rate_limiter"].check(req.contributor_hf_username.lower())
    if not allowed:
        raise HTTPException(status_code=429, detail="Contribution rate limit exceeded for user.")

    if int(req.parameter_count) != EXPECTED_300M_PARAMS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid parameter_count={req.parameter_count}; expected {EXPECTED_300M_PARAMS}.",
        )

    storage = _get_storage(cfg)
    if storage.count_active(req.contributor_hf_username) >= cfg.max_active_per_user:
        raise HTTPException(status_code=429, detail="Too many active contributions pending for this contributor.")

    dup = storage.find_duplicate_sha(req.sha256_model)
    if dup is not None:
        raise HTTPException(status_code=409, detail=f"Checkpoint SHA-256 already queued ({dup['contribution_id']}).")

    upload_token = secrets.token_urlsafe(32)
    rec = storage.create(
        hf_username=hf_meta.get("username") or req.contributor_hf_username,
        global_step=req.global_step,
        val_loss=req.val_loss,
        tokens_processed=req.tokens_processed,
        sha256=req.sha256_model,
        parameter_count=req.parameter_count,
        training_config=req.training_config,
        node_id=node_id,
        signature_verified=sig_ok,
        upload_token=upload_token,
        upload_ttl_sec=cfg.upload_ttl_sec,
    )
    cid = rec["contribution_id"]
    base_url = str(request.base_url).rstrip("/")
    upload_url = f"{base_url}/api/v2/model/contribute/{cid}/upload?token={upload_token}"

    # Pre-create staging directory for this contribution
    os.makedirs(os.path.join(cfg.staging_dir, cid), exist_ok=True)
    logger.info("contribution.submitted id=%s user=%s step=%s", cid, rec["hf_username"], req.global_step)

    return {
        "contribution_id": cid,
        "upload_url": upload_url,
        "status": ContributionStatus.PENDING.value,
    }


@router.put("/contribute/{contribution_id}/upload")
async def upload_contribution_weights(
    contribution_id: str,
    request: Request,
    background_tasks: BackgroundTasks,
    token: str = Query(..., min_length=16),
):
    cfg = _get_config()
    blocked = cfg.runtime_blocked_reason
    if blocked:
        raise HTTPException(status_code=503, detail=blocked)

    storage = _get_storage(cfg)
    if not storage.verify_upload_token(contribution_id, token):
        raise HTTPException(status_code=403, detail="Invalid, expired, or already-used upload token.")

    stage_dir = os.path.join(os.path.abspath(cfg.staging_dir), contribution_id)
    os.makedirs(stage_dir, exist_ok=True)
    dest_path = os.path.join(stage_dir, "model.safetensors")

    total = 0
    with open(dest_path, "wb") as f:
        async for chunk in request.stream():
            if not chunk:
                continue
            total += len(chunk)
            if total > cfg.max_upload_bytes:
                f.close()
                try:
                    os.remove(dest_path)
                except OSError:
                    pass
                raise HTTPException(status_code=413, detail="Uploaded checkpoint exceeds max_upload_bytes.")
            f.write(chunk)

    if total == 0:
        raise HTTPException(status_code=400, detail="Uploaded file cannot be empty.")

    if not storage.set_upload(contribution_id, stage_dir):
        raise HTTPException(status_code=409, detail="Contribution is no longer accepting uploads.")

    verifier = ContributionVerifier(
        storage=storage,
        config=cfg,
        hf_stats_fetcher=_state["hf_stats_fetcher"],
    )
    hf_tok = request.headers.get("x-api-key", "").strip() or None
    background_tasks.add_task(
        run_contribution_pipeline,
        contribution_id,
        storage=storage,
        verifier=verifier,
        config=cfg,
        hf_uploader=_state["hf_uploader"],
        hf_token=hf_tok,
    )
    return {
        "contribution_id": contribution_id,
        "bytes_received": total,
        "status": ContributionStatus.PENDING.value,
    }


@router.get("/contribute/{contribution_id}/status")
def get_contribution_status(contribution_id: str):
    cfg = _get_config()
    storage = _get_storage(cfg)
    rec = storage.get(contribution_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Contribution '{contribution_id}' not found.")
    return ContributionStorage.to_public_dict(rec)


@router.get("/contributions")
def list_contributions(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    _require_operator(request)
    cfg = _get_config()
    storage = _get_storage(cfg)
    items = [ContributionStorage.to_public_dict(r) for r in storage.list_all(limit=limit, offset=offset)]
    return {
        "total": storage.count(),
        "limit": limit,
        "offset": offset,
        "items": items,
    }
