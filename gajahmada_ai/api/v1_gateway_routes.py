"""
OpenAI-Compatible Hosted BumbleCore API Gateway Routes (`/v1/*`).

Endpoints:
- POST /v1/chat/completions  (scope: model:inference)
- GET  /v1/models            (scope: model:read)
- GET  /v1/usage             (scope: usage:read)
- GET  /v1/account           (scope: billing:read or usage:read)
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from gajahmada_ai.developer import (
    DeveloperKeyError,
    DeveloperPlatformService,
    GatewayError,
)
from gajahmada_ai.enrollment.storage import utc_now_iso


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(system|user|assistant)$")
    content: str = Field(..., min_length=1, max_length=16384)


class V1ChatCompletionRequest(BaseModel):
    model: str = Field(default="gnnm-bumblecore-300m", max_length=128)
    messages: List[ChatMessage] = Field(..., min_length=1, max_length=40)
    max_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)
    top_k: Optional[int] = Field(default=None, ge=1, le=500)
    repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=2.5)
    stop: Optional[Any] = None
    seed: Optional[int] = None
    n: int = Field(default=1)
    stream: bool = Field(default=False)
    # Explicitly capture unsupported OpenAI fields so we reject them honestly rather than silently ignoring
    tools: Optional[Any] = None
    tool_choice: Optional[Any] = None
    functions: Optional[Any] = None
    function_call: Optional[Any] = None
    response_format: Optional[Any] = None
    logprobs: Optional[Any] = None
    presence_penalty: Optional[Any] = None
    frequency_penalty: Optional[Any] = None
    logit_bias: Optional[Any] = None


def _extract_bearer_api_key(request: Request) -> Optional[str]:
    if any(k in request.query_params for k in ("api_key", "key", "token")):
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "code": "QUERY_PARAM_CREDENTIAL_FORBIDDEN",
                    "message": "API Key tidak boleh dikirim melalui URL query parameter. Gunakan header Authorization: Bearer <API_KEY>.",
                    "timestamp": utc_now_iso(),
                }
            },
        )
    auth = request.headers.get("Authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    x_key = request.headers.get("X-API-Key")
    return x_key.strip() if x_key else None


def create_v1_gateway_router(ctx_getter: Callable[[], Dict[str, Any]]) -> APIRouter:
    router = APIRouter(prefix="/v1", tags=["BumbleCore Hosted API v1"])

    def _service() -> DeveloperPlatformService:
        svc = ctx_getter().get("developer_service")
        if svc is None:
            raise HTTPException(
                status_code=503,
                detail={"error": {"code": "GATEWAY_UNAVAILABLE", "message": "Hosted API Gateway belum siap.", "timestamp": utc_now_iso()}},
            )
        return svc

    @router.post("/chat/completions")
    def v1_chat_completions(req: V1ChatCompletionRequest, request: Request):
        svc = _service()
        raw_key = _extract_bearer_api_key(request)
        req_id = request.headers.get("Idempotency-Key") or request.headers.get("X-Request-Id") or None
        ip = request.client.host if request.client else None
        try:
            return svc.gateway.chat_completions(
                raw_api_key=raw_key,
                model_id=req.model,
                messages=[m.model_dump() for m in req.messages],
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                repetition_penalty=req.repetition_penalty,
                stop=req.stop,
                seed=req.seed,
                n=req.n,
                extra_params={
                    "tools": req.tools,
                    "tool_choice": req.tool_choice,
                    "functions": req.functions,
                    "function_call": req.function_call,
                    "response_format": req.response_format,
                    "logprobs": req.logprobs,
                    "presence_penalty": req.presence_penalty,
                    "frequency_penalty": req.frequency_penalty,
                    "logit_bias": req.logit_bias,
                },
                stream=req.stream,
                request_id=req_id,
                client_ip=ip,
            )
        except DeveloperKeyError as exc:
            g_idfas = ctx_getter().get("g_idfas")
            if g_idfas is not None:
                try:
                    from gajahmada_ai.api.http_utils import resolve_client_ip
                    from gajahmada_ai.security.g_idfas import detect_api_auth_abuse

                    g_idfas.process_event(
                        detect_api_auth_abuse(
                            event_type=exc.code or "INVALID_API_KEY",
                            source_ip=resolve_client_ip(request),
                            path=request.url.path,
                            method=request.method,
                        )
                    )
                except Exception:
                    pass
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc), "timestamp": utc_now_iso()}},
            ) from exc
        except GatewayError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={
                    "error": {
                        "code": exc.code,
                        "message": str(exc),
                        "request_id": exc.request_id,
                        "timestamp": utc_now_iso(),
                    }
                },
            ) from exc

    @router.post("/models/gnnm-bumblecore-300m/chat/completions")
    def v1_bumblecore_300m_chat_completions(req: V1ChatCompletionRequest, request: Request):
        req_model = (req.model or "gnnm-bumblecore-300m").strip().lower()
        if req_model not in ("gnnm-bumblecore-300m", "bumblecore-300m"):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "code": "MODEL_ID_MISMATCH",
                        "message": "Endpoint ini khusus untuk model 'gnnm-bumblecore-300m'.",
                        "timestamp": utc_now_iso(),
                    }
                },
            )
        req.model = "gnnm-bumblecore-300m"
        return v1_chat_completions(req, request)

    @router.get("/models/gnnm-bumblecore-300m")
    def v1_get_bumblecore_300m(request: Request):
        svc = _service()
        raw_key = _extract_bearer_api_key(request)
        try:
            svc.keys.authenticate_api_key(raw_key, required_scope="model:read")
        except DeveloperKeyError as exc:
            g_idfas = ctx_getter().get("g_idfas")
            if g_idfas is not None:
                try:
                    from gajahmada_ai.api.http_utils import resolve_client_ip
                    from gajahmada_ai.security.g_idfas import detect_api_auth_abuse

                    g_idfas.process_event(
                        detect_api_auth_abuse(
                            event_type=exc.code or "INVALID_API_KEY",
                            source_ip=resolve_client_ip(request),
                            path=request.url.path,
                            method=request.method,
                        )
                    )
                except Exception:
                    pass
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc), "timestamp": utc_now_iso()}},
            ) from exc
        model = svc.catalog.get_model("gnnm-bumblecore-300m")
        if not model:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "MODEL_NOT_FOUND", "message": "Model 'gnnm-bumblecore-300m' tidak ditemukan.", "timestamp": utc_now_iso()}},
            )
        return model

    @router.post("/models/gnnm-opticore-1b/chat/completions")
    def v1_opticore_1b_chat_completions(req: V1ChatCompletionRequest, request: Request):
        req_model = (req.model or "gnnm-opticore-1b").strip().lower()
        if req_model not in ("gnnm-opticore-1b", "opticore-1b", "gnnm-04-1b"):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "code": "MODEL_ID_MISMATCH",
                        "message": "Endpoint ini khusus untuk model 'gnnm-opticore-1b'.",
                        "timestamp": utc_now_iso(),
                    }
                },
            )
        req.model = "gnnm-opticore-1b"
        return v1_chat_completions(req, request)

    @router.get("/models/gnnm-opticore-1b")
    def v1_get_opticore_1b(request: Request):
        svc = _service()
        raw_key = _extract_bearer_api_key(request)
        try:
            svc.keys.authenticate_api_key(raw_key, required_scope="model:read")
        except DeveloperKeyError as exc:
            g_idfas = ctx_getter().get("g_idfas")
            if g_idfas is not None:
                try:
                    from gajahmada_ai.api.http_utils import resolve_client_ip
                    from gajahmada_ai.security.g_idfas import detect_api_auth_abuse

                    g_idfas.process_event(
                        detect_api_auth_abuse(
                            event_type=exc.code or "INVALID_API_KEY",
                            source_ip=resolve_client_ip(request),
                            path=request.url.path,
                            method=request.method,
                        )
                    )
                except Exception:
                    pass
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc), "timestamp": utc_now_iso()}},
            ) from exc
        model = svc.catalog.get_model("gnnm-opticore-1b")
        if not model:
            raise HTTPException(
                status_code=404,
                detail={"error": {"code": "MODEL_NOT_FOUND", "message": "Model 'gnnm-opticore-1b' tidak ditemukan.", "timestamp": utc_now_iso()}},
            )
        return model

    @router.get("/models")
    def v1_list_models(request: Request):
        svc = _service()
        raw_key = _extract_bearer_api_key(request)
        try:
            svc.keys.authenticate_api_key(raw_key, required_scope="model:read")
        except DeveloperKeyError as exc:
            g_idfas = ctx_getter().get("g_idfas")
            if g_idfas is not None:
                try:
                    from gajahmada_ai.api.http_utils import resolve_client_ip
                    from gajahmada_ai.security.g_idfas import detect_api_auth_abuse

                    g_idfas.process_event(
                        detect_api_auth_abuse(
                            event_type=exc.code or "INVALID_API_KEY",
                            source_ip=resolve_client_ip(request),
                            path=request.url.path,
                            method=request.method,
                        )
                    )
                except Exception:
                    pass
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc), "timestamp": utc_now_iso()}},
            ) from exc
        models = svc.catalog.list_models(include_disabled=False)
        return {"object": "list", "data": models, "timestamp": utc_now_iso()}

    @router.get("/usage")
    def v1_usage(request: Request, limit: int = 50):
        svc = _service()
        raw_key = _extract_bearer_api_key(request)
        try:
            key_info = svc.keys.authenticate_api_key(raw_key, required_scope="usage:read")
        except DeveloperKeyError as exc:
            g_idfas = ctx_getter().get("g_idfas")
            if g_idfas is not None:
                try:
                    from gajahmada_ai.api.http_utils import resolve_client_ip
                    from gajahmada_ai.security.g_idfas import detect_api_auth_abuse

                    g_idfas.process_event(
                        detect_api_auth_abuse(
                            event_type=exc.code or "INVALID_API_KEY",
                            source_ip=resolve_client_ip(request),
                            path=request.url.path,
                            method=request.method,
                        )
                    )
                except Exception:
                    pass
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc), "timestamp": utc_now_iso()}},
            ) from exc
        summary = svc.metering.get_user_usage_summary(key_info["user_id"], limit=limit)
        return {"object": "usage", "user_id": key_info["user_id"], "timestamp": utc_now_iso(), **summary}

    @router.get("/account")
    def v1_account(request: Request):
        svc = _service()
        raw_key = _extract_bearer_api_key(request)
        try:
            key_info = svc.keys.authenticate_api_key(raw_key, required_scope=None)
        except DeveloperKeyError as exc:
            g_idfas = ctx_getter().get("g_idfas")
            if g_idfas is not None:
                try:
                    from gajahmada_ai.api.http_utils import resolve_client_ip
                    from gajahmada_ai.security.g_idfas import detect_api_auth_abuse

                    g_idfas.process_event(
                        detect_api_auth_abuse(
                            event_type=exc.code or "INVALID_API_KEY",
                            source_ip=resolve_client_ip(request),
                            path=request.url.path,
                            method=request.method,
                        )
                    )
                except Exception:
                    pass
            raise HTTPException(
                status_code=exc.status_code,
                detail={"error": {"code": exc.code, "message": str(exc), "timestamp": utc_now_iso()}},
            ) from exc
        if "billing:read" not in key_info["scopes"] and "usage:read" not in key_info["scopes"]:
            raise HTTPException(
                status_code=403,
                detail={"error": {"code": "INSUFFICIENT_SCOPE", "message": "Diperlukan scope 'billing:read' atau 'usage:read'.", "timestamp": utc_now_iso()}},
            )
        acc = svc.auth.get_account(key_info["user_id"])
        sub = svc.billing.get_active_subscription(key_info["user_id"])
        return {
            "object": "account",
            "account": acc,
            "subscription": sub,
            "api_key": {
                "key_id": key_info["key_id"],
                "name": key_info["name"],
                "environment": key_info["environment"],
                "masked_key": key_info["masked_key"],
                "scopes": key_info["scopes"],
                "allowed_models": key_info.get("allowed_models"),
            },
            "timestamp": utc_now_iso(),
        }

    return router
