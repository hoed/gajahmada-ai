"""
GajahMada AI — U-UAAE REST API Router (`/api/v2/arbitration/*`).

Endpoints:
  GET  /api/v2/arbitration/status
  GET  /api/v2/arbitration/models
  POST /api/v2/arbitration/arbitrate
  GET  /api/v2/arbitration/feedback/summary        (Admin RBAC)
  POST /api/v2/arbitration/feedback/approve        (Admin RBAC)
"""
from __future__ import annotations

import secrets
from typing import Any, Callable, Dict, List, Optional
from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from gajahmada_ai.arbitration.final_authority import (
    bypass_arbitration,
    enforce_final_answer,
    stream_authorized_answer,
    verify_response_consistency,
)
from gajahmada_ai.arbitration.universal_engine import UniversalArbitrationEngine
from gajahmada_ai.runtime_controls.store import UUAAE_KEY, bump_counter


class ArbitrateRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4096)
    candidates: List[Dict[str, Any]] = Field(default_factory=list, max_length=12)
    evidence: List[Dict[str, Any]] = Field(default_factory=list, max_length=32)
    allow_adaptive_retrieval: bool = True
    max_attempts: int = Field(default=1, ge=0, le=3)


class FeedbackApproveRequest(BaseModel):
    feedback_id: str = Field(..., min_length=6, max_length=64)
    dataset_version: str = Field(default="gkds-v2.8.4", max_length=64)


def create_arbitration_router(get_runtime: Callable[[], Dict[str, Any]]) -> APIRouter:
    router = APIRouter(prefix="/api/v2/arbitration", tags=["arbitration"])

    def _engine() -> UniversalArbitrationEngine:
        rt = get_runtime()
        eng = rt.get("arbitration_engine")
        if eng is None:
            raise HTTPException(status_code=503, detail="U-UAAE arbitration engine not initialized")
        return eng

    def _require_admin(x_api_key: Optional[str]) -> str:
        rt = get_runtime()
        auth = rt.get("auth")
        if auth is None or not x_api_key:
            raise HTTPException(status_code=401, detail="Admin API key required.")
        admin_key = getattr(auth, "admin_api_key", "") or ""
        if not admin_key or not secrets.compare_digest(x_api_key, admin_key):
            raise HTTPException(status_code=403, detail="Admin role required.")
        return "admin"

    def _uuaae_runtime_enabled() -> bool:
        store = get_runtime().get("runtime_control_store")
        if store is None:
            return True
        return store.is_enabled(UUAAE_KEY)

    @router.get("/status")
    def arbitration_status():
        st = _engine().status()
        st["runtime_enabled"] = _uuaae_runtime_enabled()
        return st

    @router.get("/models")
    def arbitration_models():
        eng = _engine()
        return {
            "engine": "U-UAAE/1.0",
            "runtime_enabled": _uuaae_runtime_enabled(),
            "deployment_scenario": eng.registry.deployment_scenario(),
            "models": [s.to_dict() for s in eng.registry.list_specs()],
            "supported_future_families": eng.registry.supported_future_families(),
        }

    @router.post("/arbitrate")
    def arbitrate_answers(req: ArbitrateRequest):
        eng = _engine()
        if not _uuaae_runtime_enabled():
            bump_counter("uuaae_bypassed")
            fb = str((req.candidates[0].get("answer_text") if req.candidates else "") or "").strip() or None
            fin = bypass_arbitration(
                query=req.query,
                fallback_text=fb,
                endpoint="/api/v2/arbitration/arbitrate",
            )
            verify_response_consistency(
                fin,
                delivered_text=fin.final_answer,
                expected_request_id=fin.request_id,
            )
            resp = fin.to_contract_dict()
            resp["final_answer"] = fin.final_answer
            return resp

        bump_counter("uuaae_arbitrated")
        fin = enforce_final_answer(
            query=req.query,
            candidates=req.candidates,
            evidence=req.evidence,
            engine=eng,
            endpoint="/api/v2/arbitration/arbitrate",
            retrieval_context={
                "allow_adaptive_retrieval": req.allow_adaptive_retrieval,
                "max_attempts": req.max_attempts,
            },
        )
        verify_response_consistency(
            fin,
            delivered_text=fin.final_answer,
            expected_request_id=fin.request_id,
        )
        resp = fin.to_contract_dict()
        resp["final_answer"] = fin.final_answer
        return resp

    @router.post("/stream")
    def stream_arbitrated_answer(req: ArbitrateRequest):
        eng = _engine()
        return StreamingResponse(
            stream_authorized_answer(
                query=req.query,
                candidates=req.candidates,
                evidence=req.evidence,
                engine=eng,
                endpoint="/api/v2/arbitration/stream",
                retrieval_context={
                    "allow_adaptive_retrieval": req.allow_adaptive_retrieval,
                    "max_attempts": req.max_attempts,
                },
            ),
            media_type="text/event-stream",
        )

    @router.get("/feedback/summary")
    def feedback_summary(x_api_key: Optional[str] = Header(default=None)):
        _require_admin(x_api_key)
        eng = _engine()
        if eng.feedback_store is None:
            return {"total": 0, "by_review_status": {}}
        return eng.feedback_store.summary()

    @router.post("/feedback/approve")
    def approve_feedback(
        req: FeedbackApproveRequest,
        x_api_key: Optional[str] = Header(default=None),
    ):
        reviewer = _require_admin(x_api_key)
        eng = _engine()
        if eng.feedback_store is None:
            raise HTTPException(status_code=503, detail="Feedback store not configured.")
        ok = eng.feedback_store.approve_for_training(
            req.feedback_id,
            reviewer_id=reviewer,
            dataset_version=req.dataset_version,
        )
        if not ok:
            raise HTTPException(status_code=400, detail="Feedback not found or not eligible (must be verified).")
        return {"feedback_id": req.feedback_id, "review_status": "APPROVED", "dataset_version": req.dataset_version}

    return router
