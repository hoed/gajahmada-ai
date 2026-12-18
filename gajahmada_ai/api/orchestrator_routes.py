"""
Multi-Compute Training Orchestrator API Routes (Admin Control Plane & GPU Worker Protocol).
"""
from __future__ import annotations

import secrets
from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from gajahmada_ai.learning.orchestrator import (
    LeaseFencedError,
    OrchestratorError,
    TrainingOrchestratorService,
)
from gajahmada_ai.security.gdpacs.pqc import (
    DowngradeAttackError,
    KeyRevocationError,
    detect_pqc_provider_status,
    verify_artifact_manifest,
)


class RegisterWorkerRequest(BaseModel):
    worker_name: str = Field(..., min_length=2, max_length=120)
    provider_type: str = Field(..., pattern="^(colab|local_windows|local_linux|cloud_gpu|distributed)$")
    node_id: Optional[str] = Field(default=None, max_length=128)
    gpu_name: Optional[str] = Field(default=None, max_length=128)
    vram_gb: float = Field(default=0.0, ge=0.0)
    precision_support: str = Field(default="bf16", max_length=32)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CreateTrainingJobRequest(BaseModel):
    model_profile: str = Field(default="gnnm-opticore-1b", min_length=2, max_length=64)
    target_repo_id: str = Field(default="Hoedhud/GNNM_opticore_1b", min_length=3, max_length=160)
    base_checkpoint_ref: Optional[str] = Field(default="Hoedhud/GNNM_bumblecore_300m", max_length=160)
    dataset_manifest_sha256: Optional[str] = Field(default=None, max_length=128)
    dataset_manifest_sig: Dict[str, Any] = Field(default_factory=dict)
    target_tokens: int = Field(default=50_000_000, ge=1)
    checkpoint_interval: int = Field(default=20, ge=1, le=10000)
    max_steps: int = Field(default=0, ge=0)


class ClaimJobRequest(BaseModel):
    model_profile: Optional[str] = Field(default=None, max_length=64)
    lease_ttl_seconds: int = Field(default=300, ge=30, le=3600)


class HeartbeatRequest(BaseModel):
    job_id: str = Field(..., min_length=4, max_length=64)
    fencing_token: int = Field(..., ge=1)
    lease_ttl_seconds: int = Field(default=300, ge=30, le=3600)
    telemetry: Optional[Dict[str, Any]] = None


class CheckpointReportRequest(BaseModel):
    job_id: str = Field(..., min_length=4, max_length=64)
    fencing_token: int = Field(..., ge=1)
    step: int = Field(..., ge=0)
    tokens_seen: int = Field(..., ge=0)
    train_loss: Optional[float] = None
    val_loss: Optional[float] = None
    lr: Optional[float] = None
    tokens_per_sec: Optional[float] = None
    peak_vram_gb: Optional[float] = None
    checkpoint_ref: Optional[str] = Field(default=None, max_length=256)
    checkpoint_sha256: Optional[str] = Field(default=None, max_length=128)
    checkpoint_manifest: Dict[str, Any] = Field(default_factory=dict)


class FinishSessionRequest(BaseModel):
    job_id: str = Field(..., min_length=4, max_length=64)
    fencing_token: int = Field(..., ge=1)
    outcome: str = Field(default="PAUSED_CHECKPOINTED", pattern="^(PAUSED_CHECKPOINTED|COMPLETED|FAILED)$")


class VerifyManifestRequest(BaseModel):
    signed_manifest: Dict[str, Any]
    min_key_version: int = Field(default=1, ge=1)
    revoked_key_ids: list[str] = Field(default_factory=list)


def build_orchestrator_router(runtime_ctx_getter: Callable[[], Dict[str, Any]]) -> APIRouter:
    router = APIRouter(tags=["Training Orchestrator"])

    def _service() -> TrainingOrchestratorService:
        ctx = runtime_ctx_getter()
        svc = ctx.get("training_orchestrator")
        if svc is None:
            raise HTTPException(status_code=503, detail="Training Orchestrator service not initialized.")
        return svc

    def _require_admin(request: Request) -> str:
        ctx = runtime_ctx_getter()
        auth_mgr = ctx.get("auth") or ctx.get("auth_manager")
        dev_svc = ctx.get("developer_service") or ctx.get("developer")

        api_key = request.headers.get("X-API-Key", "").strip()
        if not api_key:
            auth_hdr = request.headers.get("Authorization", "").strip()
            if auth_hdr.lower().startswith("bearer "):
                api_key = auth_hdr[7:].strip()

        if api_key and auth_mgr is not None:
            expected = getattr(auth_mgr, "admin_api_key", "") or ""
            if expected and secrets.compare_digest(api_key, expected):
                return "admin:api_key"

        if dev_svc is not None:
            sess_tok = request.headers.get("X-Developer-Session", "").strip() or (
                api_key if api_key.startswith("gm_sess_") else ""
            )
            if sess_tok:
                try:
                    user = dev_svc.auth.authenticate_session(sess_tok)
                    if str(user.get("role", "")).lower() == "admin":
                        return f"admin:{user.get('user_id', 'unknown')}"
                except Exception:
                    pass

        raise HTTPException(status_code=403, detail="Admin authentication required for Training Orchestrator.")

    def _require_worker(request: Request, worker_id: str) -> Dict[str, Any]:
        auth_hdr = request.headers.get("Authorization", "").strip()
        raw_token = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
        if not raw_token:
            raw_token = request.headers.get("X-Worker-Token", "").strip()
        try:
            return _service().authenticate_worker(worker_id, raw_token)
        except OrchestratorError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc


    @router.post("/api/v2/admin/training/workers")
    def admin_register_worker(request: Request, body: RegisterWorkerRequest):
        _require_admin(request)
        return _service().register_worker(
            worker_name=body.worker_name,
            provider_type=body.provider_type,
            node_id=body.node_id,
            gpu_name=body.gpu_name,
            vram_gb=body.vram_gb,
            precision_support=body.precision_support,
            metadata=body.metadata,
        )

    @router.post("/api/v2/admin/training/jobs")
    def admin_create_job(request: Request, body: CreateTrainingJobRequest):
        actor = _require_admin(request)
        return _service().create_job(
            model_profile=body.model_profile,
            target_repo_id=body.target_repo_id,
            base_checkpoint_ref=body.base_checkpoint_ref,
            dataset_manifest_sha256=body.dataset_manifest_sha256,
            dataset_manifest_sig=body.dataset_manifest_sig,
            target_tokens=body.target_tokens,
            checkpoint_interval=body.checkpoint_interval,
            max_steps=body.max_steps,
            created_by=actor,
        )

    @router.get("/api/v2/admin/training/overview")
    def admin_training_overview(request: Request):
        _require_admin(request)
        return _service().get_overview()

    @router.get("/api/v2/admin/training/jobs/{job_id}/metrics")
    def admin_job_metrics(request: Request, job_id: str, limit: int = 100):
        _require_admin(request)
        try:
            job = _service().get_job(job_id)
            metrics = _service().list_job_metrics(job_id, limit=min(500, max(1, limit)))
            return {"job": job, "metrics": metrics}
        except OrchestratorError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc


    @router.post("/api/v2/training/workers/{worker_id}/claim")
    def worker_claim_job(request: Request, worker_id: str, body: ClaimJobRequest):
        _require_worker(request, worker_id)
        try:
            claimed = _service().claim_next_job(
                worker_id,
                model_profile=body.model_profile,
                lease_ttl_seconds=body.lease_ttl_seconds,
            )
            return {"claimed": claimed is not None, "assignment": claimed}
        except OrchestratorError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc


    @router.post("/api/v2/training/workers/{worker_id}/heartbeat")
    def worker_heartbeat(request: Request, worker_id: str, body: HeartbeatRequest):
        _require_worker(request, worker_id)
        try:
            return _service().heartbeat(
                worker_id,
                body.job_id,
                fencing_token=body.fencing_token,
                lease_ttl_seconds=body.lease_ttl_seconds,
                telemetry=body.telemetry,
            )
        except LeaseFencedError as exc:
            raise HTTPException(status_code=409, detail={"code": exc.code, "message": str(exc)}) from exc
        except OrchestratorError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc


    @router.post("/api/v2/training/workers/{worker_id}/checkpoint")
    def worker_report_checkpoint(request: Request, worker_id: str, body: CheckpointReportRequest):
        _require_worker(request, worker_id)
        try:
            return _service().record_checkpoint_and_metrics(
                worker_id,
                body.job_id,
                fencing_token=body.fencing_token,
                step=body.step,
                tokens_seen=body.tokens_seen,
                train_loss=body.train_loss,
                val_loss=body.val_loss,
                lr=body.lr,
                tokens_per_sec=body.tokens_per_sec,
                peak_vram_gb=body.peak_vram_gb,
                checkpoint_ref=body.checkpoint_ref,
                checkpoint_sha256=body.checkpoint_sha256,
                checkpoint_manifest=body.checkpoint_manifest,
            )
        except LeaseFencedError as exc:
            raise HTTPException(status_code=409, detail={"code": exc.code, "message": str(exc)}) from exc
        except OrchestratorError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc


    @router.post("/api/v2/training/workers/{worker_id}/finish")
    def worker_finish_session(request: Request, worker_id: str, body: FinishSessionRequest):
        _require_worker(request, worker_id)
        try:
            return _service().finish_worker_session(
                worker_id,
                body.job_id,
                fencing_token=body.fencing_token,
                outcome=body.outcome,
            )
        except LeaseFencedError as exc:
            raise HTTPException(status_code=409, detail={"code": exc.code, "message": str(exc)}) from exc
        except OrchestratorError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc


    @router.get("/api/v2/admin/training/workers/{worker_id}/observability")
    def admin_worker_observability(request: Request, worker_id: str):
        _require_admin(request)
        try:
            return _service().get_worker_observability(worker_id)
        except OrchestratorError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc

    @router.post("/api/v2/admin/training/workers/{worker_id}/revoke")
    def admin_revoke_worker(request: Request, worker_id: str):
        _require_admin(request)
        try:
            return _service().revoke_worker(worker_id)
        except OrchestratorError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc

    @router.post("/api/v2/admin/training/jobs/{job_id}/cancel")
    def admin_cancel_job(request: Request, job_id: str):
        _require_admin(request)
        try:
            return _service().cancel_job(job_id)
        except OrchestratorError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)}) from exc

    @router.post("/api/v2/admin/training/manifests/verify")
    def admin_verify_manifest(request: Request, body: VerifyManifestRequest):
        _require_admin(request)
        pqc_status = detect_pqc_provider_status()
        try:
            ok, reason = verify_artifact_manifest(
                body.signed_manifest,
                min_key_version=body.min_key_version,
                revoked_key_ids=set(body.revoked_key_ids) if body.revoked_key_ids else None,
            )
            return {"verified": ok, "reason": reason, "gqsa_pqc": pqc_status}
        except (DowngradeAttackError, KeyRevocationError) as exc:
            return {"verified": False, "reason": str(exc), "gqsa_pqc": pqc_status}

    return router
