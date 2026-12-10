"""
GajahMada AI — Dedicated BumbleCore Native Inference API (`inference_server/app.py`, Release 2.6).

Designed to run on Local GPU, Dedicated Server, or Docker Inference Nodes while serving
the lightweight Vercel Control Plane over authenticated HTTPS.

Endpoints:
  - GET  /health               (Model load status, checkpoint SHA-256, CPU/RAM/GPU VRAM telemetry)
  - GET  /v1/models            (Authenticated native model metadata & training provenance)
  - POST /v1/generate          (Authenticated native text generation: JSON & SSE streaming)
  - POST /v1/chat/completions  (Authenticated native chat completions: JSON & SSE streaming)

Security & Privacy Guarantees:
  - Constant-time API key verification (`hmac.compare_digest`) via `Authorization: Bearer`,
    `X-Inference-Key`, or `X-API-Key` against `GAJAHMADA_INFERENCE_KEY` (fail-closed).
  - Sliding-window per-IP rate limiting (`SlidingWindowRateLimiter`).
  - Per-request execution timeout (`InferenceTimeoutError` -> HTTP 504).
  - Uniform structured error responses (`{"error": {"code", "message", "request_id", "node_id"}}`).
  - Privacy-safe request audit ring buffer: logs request_id, hashed client IP, token counts,
    checkpoint hash, and latency — NEVER logs raw prompts, completions, or API keys.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
import socket
import time
import uuid
from typing import Any, Deque, Dict, Iterator, List, Literal, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from gajahmada_ai.api.http_utils import resolve_client_ip
from gajahmada_ai.gnnm.inference import (
    BumbleCoreInferenceError,
    BumbleCoreInferenceRuntime,
    InferenceTimeoutError,
    ModelNotLoadedError,
    discover_bumblecore_checkpoint,
    download_hf_checkpoint,
)
from gajahmada_ai.gnnm.model import HAS_TORCH, torch
from gajahmada_ai.security.logging import sanitize_exception
from gajahmada_ai.security.rate_limit import SlidingWindowRateLimiter


# ─── Service Configuration & State ────────────────────────────────────────────


@dataclass
class InferenceServiceConfig:
    api_key: str = ""
    checkpoint_dir: Optional[str] = None
    hf_model_repo: Optional[str] = None
    hf_model_revision: str = "main"
    hf_cache_dir: str = "/tmp/gajahmada_hf_model"
    extra_hf_models: str = ""
    device: str = "auto"
    precision: str = "auto"
    strict_integrity: bool = True
    node_id: str = ""
    rate_limit_per_minute: int = 120
    default_timeout_sec: float = 30.0
    max_timeout_sec: float = 120.0
    max_concurrent_requests: int = 4
    auto_load_on_startup: bool = True
    grounded_answers_enabled: bool = True
    gdpacs_db_path: Optional[str] = None

    @classmethod
    def from_env(cls) -> "InferenceServiceConfig":
        raw_node = os.environ.get("GAJAHMADA_INFERENCE_NODE_ID", "").strip()
        if not raw_node:
            host_hash = hashlib.sha256(socket.gethostname().encode("utf-8")).hexdigest()[:10]
            raw_node = f"gm-infer-{host_hash}"
        return cls(
            api_key=(
                os.environ.get("GAJAHMADA_INFERENCE_KEY_300M", "").strip()
                or os.environ.get("GAJAHMADA_INFERENCE_KEY_20M", "").strip()
                or os.environ.get("GAJAHMADA_INFERENCE_KEY_12M", "").strip()
                or os.environ.get("GAJAHMADA_INFERENCE_KEY", "").strip()
            ),
            checkpoint_dir=os.environ.get("GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR", "").strip() or None,
            hf_model_repo=os.environ.get("GAJAHMADA_HF_MODEL_REPO", "").strip() or None,
            hf_model_revision=os.environ.get("GAJAHMADA_HF_MODEL_REVISION", "main").strip() or "main",
            hf_cache_dir=os.environ.get("GAJAHMADA_HF_MODEL_CACHE_DIR", "/tmp/gajahmada_hf_model").strip() or "/tmp/gajahmada_hf_model",
            extra_hf_models=os.environ.get("GAJAHMADA_EXTRA_HF_MODELS", "").strip(),
            device=os.environ.get("GAJAHMADA_INFERENCE_DEVICE", "auto").strip(),
            precision=os.environ.get("GAJAHMADA_INFERENCE_PRECISION", "auto").strip(),
            strict_integrity=os.environ.get("GAJAHMADA_STRICT_CHECKPOINT_INTEGRITY", "1").strip() != "0",
            node_id=raw_node,
            rate_limit_per_minute=max(1, int(os.environ.get("GAJAHMADA_INFERENCE_RPM", "120"))),
            default_timeout_sec=float(os.environ.get("GAJAHMADA_INFERENCE_TIMEOUT_SEC", "30.0")),
            max_timeout_sec=float(os.environ.get("GAJAHMADA_INFERENCE_MAX_TIMEOUT_SEC", "120.0")),
            max_concurrent_requests=max(1, int(os.environ.get("GAJAHMADA_INFERENCE_MAX_CONCURRENT", "4"))),
            grounded_answers_enabled=os.environ.get("GAJAHMADA_GROUNDED_ANSWERS", "1").strip() != "0",
            gdpacs_db_path=os.environ.get("GAJAHMADA_GDPACS_DB_PATH", "").strip() or None,
        )


class InferenceServiceState:
    """Manages runtime instance, model load lifecycle, rate limiter, and privacy-safe logs."""

    def __init__(
        self,
        config: InferenceServiceConfig,
        runtime: Optional[BumbleCoreInferenceRuntime] = None,
        gdpacs_service: Optional[Any] = None,
    ):
        self.cfg = config
        self.started_at = time.time()
        self.runtime: Optional[BumbleCoreInferenceRuntime] = runtime
        self.extra_runtimes: Dict[str, BumbleCoreInferenceRuntime] = {}
        self.load_status: str = "LOADED" if (runtime and runtime.is_loaded) else "NOT_LOADED"
        self.load_error: Optional[str] = None
        self.gdpacs_service = gdpacs_service
        if self.gdpacs_service is None and config.gdpacs_db_path:
            try:
                from gajahmada_ai.security.gdpacs import GDPACSService

                self.gdpacs_service = GDPACSService(db_path=config.gdpacs_db_path)
            except Exception:
                self.gdpacs_service = None
        self.rate_limiter = SlidingWindowRateLimiter(
            max_requests=config.rate_limit_per_minute,
            window_seconds=60.0,
        )
        self._grounded_answerer = None  # lazy singleton (GroundedAnswerer)
        self.request_logs: Deque[Dict[str, Any]] = deque(maxlen=250)

        if self.runtime is None and config.auto_load_on_startup:
            self.try_load_model()

    def get_grounded_answerer(self):
        """Lazy GroundedAnswerer singleton; None if unavailable/disabled."""
        if not self.cfg.grounded_answers_enabled:
            return None
        if self._grounded_answerer is None:
            try:
                from gajahmada_ai.knowledge.grounded_answerer import GroundedAnswerer
                self._grounded_answerer = GroundedAnswerer()
            except Exception:
                self._grounded_answerer = None
        return self._grounded_answerer

    def try_load_model(self, checkpoint_dir: Optional[str] = None) -> bool:
        if os.environ.get("VERCEL", "").strip() == "1":
            self.load_status = "BLOCKED_ON_VERCEL"
            self.load_error = "PyTorch inference service cannot load weights inside Vercel Serverless."
            return False

        target = checkpoint_dir or self.cfg.checkpoint_dir
        if not target and self.cfg.hf_model_repo:
            try:
                target = download_hf_checkpoint(
                    self.cfg.hf_model_repo,
                    cache_dir=self.cfg.hf_cache_dir,
                    revision=self.cfg.hf_model_revision,
                    token=os.environ.get("HF_TOKEN", "").strip() or None,
                )
            except Exception as exc:
                self.runtime = None
                self.load_status = "LOAD_ERROR"
                self.load_error = sanitize_exception(exc, max_len=240)
                return False
        if not target:
            target = discover_bumblecore_checkpoint()
        if not target:
            self.load_status = "NOT_LOADED"
            self.load_error = "No BumbleCore checkpoint directory configured or discovered."
            return False

        try:
            self.runtime = BumbleCoreInferenceRuntime(
                checkpoint_dir=target,
                device=self.cfg.device,
                precision=self.cfg.precision,
                strict_integrity=self.cfg.strict_integrity,
                max_concurrent_requests=self.cfg.max_concurrent_requests,
            )
            self.load_status = "LOADED"
            self.load_error = None
            self._try_load_extra_hf_models()
            return True
        except Exception as exc:
            self.runtime = None
            self.load_status = "LOAD_ERROR"
            # Strip absolute directory prefixes and any secret patterns from public error strings
            self.load_error = sanitize_exception(exc, max_len=240)
            return False

    def _try_load_extra_hf_models(self) -> None:
        raw = (self.cfg.extra_hf_models or "").strip()
        if not raw:
            return
        hf_tok = os.environ.get("HF_TOKEN", "").strip() or None
        for item in raw.split(","):
            part = item.strip()
            if not part or "=" not in part:
                continue
            alias, repo_id = [p.strip() for p in part.split("=", 1)]
            if not alias or not repo_id:
                continue
            try:
                ckpt_dir = download_hf_checkpoint(
                    repo_id,
                    cache_dir=self.cfg.hf_cache_dir,
                    revision=self.cfg.hf_model_revision,
                    token=hf_tok,
                )
                extra_rt = BumbleCoreInferenceRuntime(
                    checkpoint_dir=ckpt_dir,
                    device=self.cfg.device,
                    precision=self.cfg.precision,
                    strict_integrity=self.cfg.strict_integrity,
                    max_concurrent_requests=self.cfg.max_concurrent_requests,
                )
                if extra_rt.is_loaded:
                    self.extra_runtimes[alias] = extra_rt
            except Exception:
                # Extra models are best-effort; never fail the primary BumbleCore runtime
                continue

    def resolve_runtime(self, requested_model: Optional[str]) -> Optional[BumbleCoreInferenceRuntime]:
        primary = self.runtime
        if not requested_model:
            return primary
        req_clean = requested_model.strip()
        req_low = req_clean.lower()
        if primary is not None and primary.is_loaded:
            if req_clean in (primary.cfg.name, "bumblecore", "bumblecore-300m", "gajahmada-native", "default") or req_low == primary.cfg.name.lower():
                return primary
        for alias, ert in self.extra_runtimes.items():
            if not ert.is_loaded:
                continue
            if req_low == alias.lower() or req_low == ert.cfg.name.lower():
                return ert
        return None

    def record_privacy_safe_log(
        self,
        request_id: str,
        endpoint: str,
        client_ip: str,
        status_code: int,
        latency_ms: float,
        prompt_chars: int = 0,
        completion_tokens: int = 0,
        error_code: Optional[str] = None,
    ) -> None:
        """Record operational telemetry WITHOUT storing raw prompts, completions, or API keys."""
        ip_hash = hashlib.sha256(client_ip.encode("utf-8")).hexdigest()[:12]
        entry = {
            "timestamp": round(time.time(), 3),
            "request_id": request_id,
            "node_id": self.cfg.node_id,
            "endpoint": endpoint,
            "client_ip_hash": ip_hash,
            "status_code": status_code,
            "latency_ms": round(latency_ms, 2),
            "prompt_chars": int(prompt_chars),
            "completion_tokens": int(completion_tokens),
            "model_id": self.runtime.cfg.name if (self.runtime and self.runtime.is_loaded) else None,
            "checkpoint_sha256_prefix": (
                self.runtime.checkpoint_sha256[:16] if (self.runtime and self.runtime.is_loaded) else None
            ),
            "error_code": error_code,
        }
        self.request_logs.append(entry)

    def host_resources(self) -> Dict[str, Any]:
        if self.runtime is not None and self.runtime.is_loaded:
            m = self.runtime.resource_metrics()
            return {
                "cpu_percent": m["cpu_percent"],
                "system_ram_total_mb": m["system_ram_total_mb"],
                "system_ram_available_mb": m["system_ram_available_mb"],
                "gpu": m["gpu"],
                "pytorch_available": HAS_TORCH,
            }
        cpu_pct = 0.0
        ram_total_mb = 0.0
        ram_avail_mb = 0.0
        try:
            import psutil

            cpu_pct = float(psutil.cpu_percent(interval=None))
            vm = psutil.virtual_memory()
            ram_total_mb = round(vm.total / (1024 * 1024), 1)
            ram_avail_mb = round(vm.available / (1024 * 1024), 1)
        except Exception:
            pass
        cuda_ok = bool(HAS_TORCH and torch is not None and torch.cuda.is_available())
        gpu: Dict[str, Any] = {"cuda_available": cuda_ok}
        if cuda_ok:
            try:
                idx = torch.cuda.current_device()
                props = torch.cuda.get_device_properties(idx)
                gpu.update({
                    "gpu_name": props.name,
                    "vram_total_mb": round(props.total_memory / (1024 * 1024), 1),
                    "vram_allocated_mb": round(torch.cuda.memory_allocated(idx) / (1024 * 1024), 1),
                })
            except Exception:
                pass
        return {
            "cpu_percent": cpu_pct,
            "system_ram_total_mb": ram_total_mb,
            "system_ram_available_mb": ram_avail_mb,
            "gpu": gpu,
            "pytorch_available": HAS_TORCH,
        }


# ─── Request Schemas ──────────────────────────────────────────────────────────


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=32768)
    context: Optional[str] = Field(default=None, max_length=65536)
    model: Optional[str] = Field(default=None, max_length=128)
    max_new_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0, le=1000)
    top_p: float = Field(default=0.92, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.15, ge=1.0, le=2.5)
    stop: Optional[List[str]] = Field(default=None, max_length=8)
    seed: Optional[int] = None
    stream: bool = False
    timeout_sec: Optional[float] = Field(default=None, gt=0.0, le=120.0)


class ChatMessageItem(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=32768)


class ChatCompletionsRequest(BaseModel):
    messages: List[ChatMessageItem] = Field(..., min_length=1, max_length=64)
    model: Optional[str] = Field(default=None, max_length=128)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=2048)
    max_new_tokens: Optional[int] = Field(default=None, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0, le=1000)
    top_p: float = Field(default=0.92, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.15, ge=1.0, le=2.5)
    stop: Optional[List[str]] = Field(default=None, max_length=8)
    seed: Optional[int] = None
    stream: bool = False
    timeout_sec: Optional[float] = Field(default=None, gt=0.0, le=120.0)


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _error_json(
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    node_id: str,
    details: Optional[Any] = None,
    headers: Optional[Dict[str, str]] = None,
) -> JSONResponse:
    payload: Dict[str, Any] = {
        "error": {
            "code": code,
            "message": message,
            "request_id": request_id,
            "node_id": node_id,
        }
    }
    if details is not None:
        payload["error"]["details"] = details
    return JSONResponse(status_code=status_code, content=payload, headers=headers)


def _extract_bearer_or_header_key(request: Request) -> str:
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    for hdr in ("x-inference-key", "x-api-key"):
        val = request.headers.get(hdr, "").strip()
        if val:
            return val
    return ""


# ─── FastAPI Application Factory ──────────────────────────────────────────────


def create_inference_app(
    config: Optional[InferenceServiceConfig] = None,
    runtime: Optional[BumbleCoreInferenceRuntime] = None,
    gdpacs_service: Optional[Any] = None,
) -> FastAPI:
    cfg = config or InferenceServiceConfig.from_env()
    state = InferenceServiceState(config=cfg, runtime=runtime, gdpacs_service=gdpacs_service)

    app = FastAPI(
        title="GajahMada BumbleCore Native Inference API",
        version="2.6.0",
        docs_url="/docs",
    )
    app.state.inference = state

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError):
        req_id = getattr(request.state, "request_id", f"inf-{uuid.uuid4().hex[:12]}")
        state.record_privacy_safe_log(
            request_id=req_id,
            endpoint=request.url.path,
            client_ip=resolve_client_ip(request),
            status_code=422,
            latency_ms=0.0,
            error_code="INVALID_REQUEST",
        )
        # Strip raw input values from validation error details so prompts never leak in error logs
        safe_errors = [
            {"loc": list(err.get("loc", ())), "msg": err.get("msg", ""), "type": err.get("type", "")}
            for err in exc.errors()
        ]
        return _error_json(
            status_code=422,
            code="INVALID_REQUEST",
            message="Request payload validation failed.",
            request_id=req_id,
            node_id=cfg.node_id,
            details=safe_errors,
        )

    def _authenticate_and_rate_limit(request: Request, target_model_id: Optional[str] = None) -> Optional[JSONResponse]:
        req_id = getattr(request.state, "request_id", f"inf-{uuid.uuid4().hex[:12]}")
        client_ip = resolve_client_ip(request)

        # 0. Never allow API keys in query strings (GDPACS security control)
        for forbidden_q in ("api_key", "key", "token", "secret", "inference_key"):
            if forbidden_q in request.query_params:
                state.record_privacy_safe_log(req_id, request.url.path, client_ip, 400, 0.0, error_code="QUERY_PARAM_SECRET_FORBIDDEN")
                return _error_json(
                    status_code=400,
                    code="QUERY_PARAM_SECRET_FORBIDDEN",
                    message="API credentials must be passed via headers, never URL query parameters.",
                    request_id=req_id,
                    node_id=cfg.node_id,
                )

        # 1. Fail-closed server key configuration check (unless GDPACS is attached)
        expected_key = state.cfg.api_key
        has_legacy_key = bool(expected_key and len(expected_key) >= 16)
        if not has_legacy_key and state.gdpacs_service is None:
            state.record_privacy_safe_log(req_id, request.url.path, client_ip, 503, 0.0, error_code="SERVER_KEY_UNCONFIGURED")
            return _error_json(
                status_code=503,
                code="SERVER_KEY_UNCONFIGURED",
                message="GAJAHMADA_INFERENCE_KEY (>= 16 chars) is not configured on this inference node.",
                request_id=req_id,
                node_id=cfg.node_id,
            )

        # 2. Extract header key
        provided_key = _extract_bearer_or_header_key(request)
        if not provided_key:
            state.record_privacy_safe_log(req_id, request.url.path, client_ip, 401, 0.0, error_code="MISSING_API_KEY")
            return _error_json(
                status_code=401,
                code="MISSING_API_KEY",
                message="Authentication required via Authorization: Bearer <key> or X-Inference-Key.",
                request_id=req_id,
                node_id=cfg.node_id,
            )

        # 2a. Additive GDPACS credential-type-aware authorization (never conflating node/model/service/deployment scopes)
        authenticated = False
        if state.gdpacs_service is not None and provided_key.startswith(("gm_model_", "gm_service_", "gm_node_", "gm_deploy_")):
            if provided_key.startswith("gm_deploy_"):
                state.record_privacy_safe_log(req_id, request.url.path, client_ip, 403, 0.0, error_code="GDPACS_AUTH_DENIED")
                return _error_json(
                    status_code=403,
                    code="GDPACS_AUTH_DENIED",
                    message="GDPACS authorization denied: DEPLOYMENT_API_KEY cannot execute inference endpoints.",
                    request_id=req_id,
                    node_id=cfg.node_id,
                )

            model_id_check = target_model_id or request.headers.get("x-model-id", "").strip() or (
                state.runtime.cfg.name if (state.runtime and state.runtime.is_loaded) else None
            )
            path_lower = request.url.path.lower()
            if provided_key.startswith("gm_node_"):
                req_scope = "node:inference"
            elif provided_key.startswith("gm_service_"):
                req_scope = "service:inference"
            else:
                # MODEL_API_KEY: /v1/models accepts model:metadata:read or model:inference
                req_scope = "model:metadata:read" if path_lower.endswith("/models") else "model:inference"

            decision = state.gdpacs_service.authorize(
                raw_api_key=provided_key,
                required_scope=req_scope,
                model_id=model_id_check if provided_key.startswith("gm_model_") else None,
            )
            if (not decision.allowed) and provided_key.startswith("gm_model_") and req_scope == "model:metadata:read":
                decision = state.gdpacs_service.authorize(
                    raw_api_key=provided_key,
                    required_scope="model:inference",
                    model_id=model_id_check,
                )
            if decision.allowed:
                authenticated = True
            else:
                state.record_privacy_safe_log(req_id, request.url.path, client_ip, 403, 0.0, error_code="GDPACS_AUTH_DENIED")
                return _error_json(
                    status_code=403,
                    code="GDPACS_AUTH_DENIED",
                    message=f"GDPACS authorization denied: {decision.reason}",
                    request_id=req_id,
                    node_id=cfg.node_id,
                )

        # 2b. Constant-time legacy inference key fallback
        if not authenticated:
            if not has_legacy_key or not hmac.compare_digest(provided_key, expected_key):
                state.record_privacy_safe_log(req_id, request.url.path, client_ip, 403, 0.0, error_code="INVALID_API_KEY")
                return _error_json(
                    status_code=403,
                    code="INVALID_API_KEY",
                    message="Invalid inference API key.",
                    request_id=req_id,
                    node_id=cfg.node_id,
                )

        # 3. Per-IP sliding-window rate limit
        allowed, _rem = state.rate_limiter.check(f"infer:{client_ip}")
        if not allowed:
            state.record_privacy_safe_log(req_id, request.url.path, client_ip, 429, 0.0, error_code="RATE_LIMIT_EXCEEDED")
            return _error_json(
                status_code=429,
                code="RATE_LIMIT_EXCEEDED",
                message="Inference rate limit exceeded. Retry later.",
                request_id=req_id,
                node_id=cfg.node_id,
                headers={"Retry-After": "60"},
            )
        return None

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        req_id = request.headers.get("x-request-id", "").strip() or f"inf-{uuid.uuid4().hex[:12]}"
        request.state.request_id = req_id
        resp = await call_next(request)
        resp.headers["X-Request-ID"] = req_id
        resp.headers["X-Inference-Node"] = cfg.node_id
        return resp

    # ─── 1. GET /health ───────────────────────────────────────────────────────
    @app.get("/health")
    def health(request: Request):
        t0 = time.perf_counter()
        req_id = request.state.request_id
        rt = state.runtime
        loaded = bool(rt is not None and rt.is_loaded)
        model_summary = None
        if loaded and rt is not None:
            m = rt.resource_metrics()
            model_summary = {
                "id": m["model_id"],
                "exact_parameters": m["exact_parameters"],
                "vocab_size": m["vocab_size"],
                "context_length": m["context_length"],
                "device": m["device"],
                "precision": m["precision"],
                "weights_format": m["weights_format"],
                "checkpoint_sha256": m["checkpoint_sha256"],
                "tokenizer_sha256": m["tokenizer_sha256"],
                "training_status": m["training_status"],
                "requests_served": m["requests_served"],
                "tokens_generated_total": m["tokens_generated_total"],
                "avg_latency_ms": m["avg_latency_ms"],
            }

        auth_configured = bool(state.cfg.api_key and len(state.cfg.api_key) >= 16)
        config_valid = bool(
            loaded
            and model_summary is not None
            and model_summary.get("id")
            and model_summary.get("checkpoint_sha256")
            and int(model_summary.get("vocab_size") or 0) > 0
            and int(model_summary.get("context_length") or 0) > 0
        )

        loaded_models: List[Dict[str, Any]] = []
        if model_summary is not None:
            loaded_models.append(dict(model_summary, alias=model_summary["id"], primary=True))
        for alias, ert in state.extra_runtimes.items():
            if ert.is_loaded:
                em = ert.resource_metrics()
                loaded_models.append({
                    "alias": alias,
                    "id": em["model_id"],
                    "primary": False,
                    "exact_parameters": em["exact_parameters"],
                    "vocab_size": em["vocab_size"],
                    "context_length": em["context_length"],
                    "device": em["device"],
                    "precision": em["precision"],
                    "checkpoint_sha256": em["checkpoint_sha256"],
                    "requests_served": em["requests_served"],
                    "tokens_generated_total": em["tokens_generated_total"],
                    "avg_latency_ms": em["avg_latency_ms"],
                })

        body = {
            "status": "ok" if (loaded and auth_configured and config_valid) else "degraded",
            "release": "2.6",
            "engine": "bumblecore-native",
            "external_providers_used": False,
            "node_id": cfg.node_id,
            "auth_configured": auth_configured,
            "model_loaded": loaded,
            "config_valid": config_valid,
            "load_status": state.load_status,
            "load_error": None if loaded else state.load_error,
            "model": model_summary,
            "loaded_models": loaded_models,
            "resources": state.host_resources(),
            "uptime_sec": round(time.time() - state.started_at, 2),
        }
        state.record_privacy_safe_log(
            req_id, "/health", resolve_client_ip(request), 200, (time.perf_counter() - t0) * 1000
        )
        return body

    # ─── 2. GET /v1/models ────────────────────────────────────────────────────
    @app.get("/v1/models")
    def list_models(request: Request):
        t0 = time.perf_counter()
        err_resp = _authenticate_and_rate_limit(request)
        if err_resp is not None:
            return err_resp

        req_id = request.state.request_id
        rt = state.runtime
        data: List[Dict[str, Any]] = []
        if rt is not None and rt.is_loaded:
            m = rt.resource_metrics()
            data.append({
                "id": m["model_id"],
                "object": "model",
                "owned_by": "gajahmada-ai",
                "engine": "bumblecore-native",
                "release": "2.6",
                "node_id": cfg.node_id,
                "is_loaded": True,
                "exact_parameters": m["exact_parameters"],
                "vocab_size": m["vocab_size"],
                "context_length": m["context_length"],
                "device": m["device"],
                "precision": m["precision"],
                "weights_format": m["weights_format"],
                "checkpoint_sha256": m["checkpoint_sha256"],
                "tokenizer_sha256": m["tokenizer_sha256"],
                "training_status": m["training_status"],
                "provenance": m["provenance"],
            })

        state.record_privacy_safe_log(
            req_id, "/v1/models", resolve_client_ip(request), 200, (time.perf_counter() - t0) * 1000
        )
        return {
            "object": "list",
            "node_id": cfg.node_id,
            "load_status": state.load_status,
            "data": data,
        }

    # ─── 3. POST /v1/generate ─────────────────────────────────────────────────
    @app.post("/v1/generate")
    def generate_endpoint(req: GenerateRequest, request: Request):
        t0 = time.perf_counter()
        err_resp = _authenticate_and_rate_limit(request)
        if err_resp is not None:
            return err_resp

        req_id = request.state.request_id
        client_ip = resolve_client_ip(request)
        rt = state.runtime
        if rt is None or not rt.is_loaded:
            state.record_privacy_safe_log(
                req_id, "/v1/generate", client_ip, 503, (time.perf_counter() - t0) * 1000,
                prompt_chars=len(req.prompt), error_code="MODEL_UNAVAILABLE"
            )
            return _error_json(
                status_code=503,
                code="MODEL_UNAVAILABLE",
                message=state.load_error or "Native BumbleCore checkpoint is not loaded on this node.",
                request_id=req_id,
                node_id=cfg.node_id,
            )

        if req.model:
            resolved_rt = state.resolve_runtime(req.model)
            if resolved_rt is None:
                state.record_privacy_safe_log(
                    req_id, "/v1/generate", client_ip, 404, (time.perf_counter() - t0) * 1000,
                    prompt_chars=len(req.prompt), error_code="MODEL_NOT_FOUND"
                )
                return _error_json(
                    status_code=404,
                    code="MODEL_NOT_FOUND",
                    message=f"Requested model '{req.model}' does not match loaded native models.",
                    request_id=req_id,
                    node_id=cfg.node_id,
                )
            rt = resolved_rt

        eff_timeout = min(
            float(req.timeout_sec) if req.timeout_sec is not None else cfg.default_timeout_sec,
            cfg.max_timeout_sec,
        )
        full_prompt = (
            f"Konteks:\n{req.context.strip()}\n\nPertanyaan: {req.prompt.strip()}\nJawaban:"
            if (req.context and req.context.strip())
            else req.prompt
        )

        if req.stream:
            def _sse_gen() -> Iterator[str]:
                comp_toks = 0
                try:
                    for pkt in rt.generate_stream(
                        prompt_or_ids=full_prompt,
                        max_new_tokens=req.max_new_tokens,
                        temperature=req.temperature,
                        top_k=req.top_k,
                        top_p=req.top_p,
                        repetition_penalty=req.repetition_penalty,
                        stop_sequences=req.stop,
                        seed=req.seed,
                        timeout_sec=eff_timeout,
                    ):
                        pkt_out = dict(pkt, id=req_id, object="text_completion.chunk", node_id=cfg.node_id)
                        if pkt.get("done") and pkt.get("usage"):
                            comp_toks = int(pkt["usage"].get("completion_tokens", 0))
                        yield f"data: {json.dumps(pkt_out, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
                    state.record_privacy_safe_log(
                        req_id, "/v1/generate", client_ip, 200, (time.perf_counter() - t0) * 1000,
                        prompt_chars=len(req.prompt), completion_tokens=comp_toks
                    )
                except InferenceTimeoutError as exc:
                    state.record_privacy_safe_log(
                        req_id, "/v1/generate", client_ip, 504, (time.perf_counter() - t0) * 1000,
                        prompt_chars=len(req.prompt), error_code="INFERENCE_TIMEOUT"
                    )
                    err = {"error": {"code": "INFERENCE_TIMEOUT", "message": str(exc), "request_id": req_id}}
                    yield f"data: {json.dumps(err)}\n\n"
                except BumbleCoreInferenceError as exc:
                    state.record_privacy_safe_log(
                        req_id, "/v1/generate", client_ip, 500, (time.perf_counter() - t0) * 1000,
                        prompt_chars=len(req.prompt), error_code="INFERENCE_ERROR"
                    )
                    err = {"error": {"code": "INFERENCE_ERROR", "message": str(exc), "request_id": req_id}}
                    yield f"data: {json.dumps(err)}\n\n"

            return StreamingResponse(
                _sse_gen(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            out = rt.generate_detailed(
                prompt_or_ids=full_prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
                stop_sequences=req.stop,
                seed=req.seed,
                timeout_sec=eff_timeout,
            )
        except InferenceTimeoutError as exc:
            state.record_privacy_safe_log(
                req_id, "/v1/generate", client_ip, 504, (time.perf_counter() - t0) * 1000,
                prompt_chars=len(req.prompt), error_code="INFERENCE_TIMEOUT"
            )
            return _error_json(504, "INFERENCE_TIMEOUT", str(exc), req_id, cfg.node_id)
        except ModelNotLoadedError as exc:
            state.record_privacy_safe_log(
                req_id, "/v1/generate", client_ip, 503, (time.perf_counter() - t0) * 1000,
                prompt_chars=len(req.prompt), error_code="MODEL_UNAVAILABLE"
            )
            return _error_json(503, "MODEL_UNAVAILABLE", str(exc), req_id, cfg.node_id)
        except BumbleCoreInferenceError as exc:
            state.record_privacy_safe_log(
                req_id, "/v1/generate", client_ip, 500, (time.perf_counter() - t0) * 1000,
                prompt_chars=len(req.prompt), error_code="INFERENCE_ERROR"
            )
            return _error_json(500, "INFERENCE_ERROR", str(exc), req_id, cfg.node_id)

        state.record_privacy_safe_log(
            req_id, "/v1/generate", client_ip, 200, out.latency_ms,
            prompt_chars=len(req.prompt), completion_tokens=out.completion_tokens
        )
        return {
            "id": req_id,
            "object": "text_completion",
            "created": int(time.time()),
            "model": out.model_id,
            "node_id": cfg.node_id,
            "text": out.text,
            "finish_reason": out.finish_reason,
            "usage": {
                "prompt_tokens": out.prompt_tokens,
                "completion_tokens": out.completion_tokens,
                "total_tokens": out.total_tokens,
            },
            "latency_ms": out.latency_ms,
            "tokens_per_sec": out.tokens_per_sec,
            "checkpoint_sha256": out.checkpoint_sha256,
            "tokenizer_sha256": out.tokenizer_sha256,
            "training_status": out.training_status,
            "device": out.device,
            "precision": out.precision,
        }

    # ─── 4. POST /v1/chat/completions ─────────────────────────────────────────
    @app.post("/v1/chat/completions")
    def chat_completions_endpoint(req: ChatCompletionsRequest, request: Request):
        t0 = time.perf_counter()
        err_resp = _authenticate_and_rate_limit(request)
        if err_resp is not None:
            return err_resp

        req_id = request.state.request_id
        client_ip = resolve_client_ip(request)
        msg_dicts = [{"role": m.role, "content": m.content} for m in req.messages]
        total_chars = sum(len(m.content) for m in req.messages)

        rt = state.runtime
        # Production grounded answering (retrieval-first): factual questions are
        # answered from the curated knowledge base — works even if the neural
        # checkpoint is unavailable; neural model handles everything else.
        grounded = None
        ga = state.get_grounded_answerer()
        last_user = next((m for m in reversed(msg_dicts) if (m.get("role") or "").lower() == "user"), None)
        if ga is not None and last_user and last_user.get("content", "").strip():
            grounded = ga.answer(last_user["content"])
        if rt is None or not rt.is_loaded:
            if grounded:
                return {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": "bumblecore",
                    "node_id": cfg.node_id,
                    "choices": [{"index": 0,
                                 "message": {"role": "assistant", "content": grounded["answer"]},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": total_chars // 4,
                              "completion_tokens": max(1, len(grounded["answer"]) // 4),
                              "total_tokens": total_chars // 4 + max(1, len(grounded["answer"]) // 4)},
                    "gajahmada_provenance": {
                        "engine": "grounded-knowledge",
                        "evidence_source": grounded["source"],
                        "evidence_score": grounded["score"],
                        "query_overlap": grounded["overlap"],
                        "checkpoint_sha256": None,
                    },
                }
            if ga is not None and last_user:
                # Honest abstention: knowledge base has no evidence AND neural model
                # is unavailable — production must never fabricate or 503 a chat.
                abstention = (
                    "Maaf, saya tidak memiliki informasi yang cukup dan terverifikasi "
                    "untuk menjawab pertanyaan ini saat ini."
                )
                return {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": "bumblecore",
                    "node_id": cfg.node_id,
                    "choices": [{"index": 0,
                                 "message": {"role": "assistant", "content": abstention},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": total_chars // 4, "completion_tokens": 20, "total_tokens": total_chars // 4 + 20},
                    "gajahmada_provenance": {
                        "engine": "grounded-knowledge-abstention",
                        "evidence_source": None,
                        "checkpoint_sha256": None,
                    },
                }
            state.record_privacy_safe_log(
                req_id, "/v1/chat/completions", client_ip, 503, (time.perf_counter() - t0) * 1000,
                prompt_chars=total_chars, error_code="MODEL_UNAVAILABLE"
            )
            return _error_json(
                status_code=503,
                code="MODEL_UNAVAILABLE",
                message=state.load_error or "Native BumbleCore checkpoint is not loaded on this node.",
                request_id=req_id,
                node_id=cfg.node_id,
            )

        if req.model:
            resolved_rt = state.resolve_runtime(req.model)
            if resolved_rt is None:
                state.record_privacy_safe_log(
                    req_id, "/v1/chat/completions", client_ip, 404, (time.perf_counter() - t0) * 1000,
                    prompt_chars=total_chars, error_code="MODEL_NOT_FOUND"
                )
                return _error_json(
                    status_code=404,
                    code="MODEL_NOT_FOUND",
                    message=f"Requested model '{req.model}' does not match loaded native models.",
                    request_id=req_id,
                    node_id=cfg.node_id,
                )
            rt = resolved_rt

        eff_max_new = req.max_new_tokens or req.max_tokens or 128
        eff_timeout = min(
            float(req.timeout_sec) if req.timeout_sec is not None else cfg.default_timeout_sec,
            cfg.max_timeout_sec,
        )
        created_ts = int(time.time())

        # ── Production grounded answering (retrieval-first): factual questions are
        # answered from the curated knowledge base; neural model handles the rest.
        last_user = next((m for m in reversed(msg_dicts) if (m.get("role") or "").lower() == "user"), None)
        grounded = None
        if last_user and last_user.get("content", "").strip():
            ga = state.get_grounded_answerer()
            if ga is not None:
                grounded = ga.answer(last_user["content"])
        if grounded:
            state.record_privacy_safe_log(
                req_id, "/v1/chat/completions", client_ip, 200, (time.perf_counter() - t0) * 1000,
                prompt_chars=total_chars, completion_tokens=max(1, len(grounded["answer"]) // 4)
            )
            return {
                "id": req_id,
                "object": "chat.completion",
                "created": created_ts,
                "model": (rt.cfg.name if rt else (cfg.checkpoint_dir or "bumblecore")),
                "node_id": cfg.node_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": grounded["answer"]},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": total_chars // 4,
                    "completion_tokens": max(1, len(grounded["answer"]) // 4),
                    "total_tokens": total_chars // 4 + max(1, len(grounded["answer"]) // 4),
                },
                "gajahmada_provenance": {
                    "engine": "grounded-knowledge",
                    "evidence_source": grounded["source"],
                    "evidence_score": grounded["score"],
                    "query_overlap": grounded["overlap"],
                    "checkpoint_sha256": None,
                },
            }

        if req.stream:
            def _chat_sse() -> Iterator[str]:
                comp_toks = 0
                try:
                    # Emit initial assistant role chunk
                    init_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": rt.cfg.name,
                        "node_id": cfg.node_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(init_chunk)}\n\n"

                    for pkt in rt.chat_stream(
                        messages=msg_dicts,
                        max_new_tokens=eff_max_new,
                        temperature=req.temperature,
                        top_k=req.top_k,
                        top_p=req.top_p,
                        repetition_penalty=req.repetition_penalty,
                        stop_sequences=req.stop,
                        seed=req.seed,
                        timeout_sec=eff_timeout,
                    ):
                        if pkt.get("done"):
                            comp_toks = int((pkt.get("usage") or {}).get("completion_tokens", 0))
                            fin_chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": rt.cfg.name,
                                "node_id": cfg.node_id,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": pkt.get("finish_reason", "stop")}],
                                "usage": pkt.get("usage"),
                                "gajahmada_provenance": {
                                    "checkpoint_sha256": pkt.get("checkpoint_sha256"),
                                    "training_status": pkt.get("training_status"),
                                    "latency_ms": pkt.get("latency_ms"),
                                    "tokens_per_sec": pkt.get("tokens_per_sec"),
                                },
                            }
                            yield f"data: {json.dumps(fin_chunk, ensure_ascii=False)}\n\n"
                        elif pkt.get("delta"):
                            d_chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": rt.cfg.name,
                                "node_id": cfg.node_id,
                                "choices": [{"index": 0, "delta": {"content": pkt["delta"]}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(d_chunk, ensure_ascii=False)}\n\n"

                    yield "data: [DONE]\n\n"
                    state.record_privacy_safe_log(
                        req_id, "/v1/chat/completions", client_ip, 200, (time.perf_counter() - t0) * 1000,
                        prompt_chars=total_chars, completion_tokens=comp_toks
                    )
                except InferenceTimeoutError as exc:
                    state.record_privacy_safe_log(
                        req_id, "/v1/chat/completions", client_ip, 504, (time.perf_counter() - t0) * 1000,
                        prompt_chars=total_chars, error_code="INFERENCE_TIMEOUT"
                    )
                    err = {"error": {"code": "INFERENCE_TIMEOUT", "message": str(exc), "request_id": req_id}}
                    yield f"data: {json.dumps(err)}\n\n"
                except BumbleCoreInferenceError as exc:
                    state.record_privacy_safe_log(
                        req_id, "/v1/chat/completions", client_ip, 500, (time.perf_counter() - t0) * 1000,
                        prompt_chars=total_chars, error_code="INFERENCE_ERROR"
                    )
                    err = {"error": {"code": "INFERENCE_ERROR", "message": str(exc), "request_id": req_id}}
                    yield f"data: {json.dumps(err)}\n\n"

            return StreamingResponse(
                _chat_sse(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            out = rt.chat(
                messages=msg_dicts,
                max_new_tokens=eff_max_new,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
                stop_sequences=req.stop,
                seed=req.seed,
                timeout_sec=eff_timeout,
            )
        except InferenceTimeoutError as exc:
            state.record_privacy_safe_log(
                req_id, "/v1/chat/completions", client_ip, 504, (time.perf_counter() - t0) * 1000,
                prompt_chars=total_chars, error_code="INFERENCE_TIMEOUT"
            )
            return _error_json(504, "INFERENCE_TIMEOUT", str(exc), req_id, cfg.node_id)
        except BumbleCoreInferenceError as exc:
            state.record_privacy_safe_log(
                req_id, "/v1/chat/completions", client_ip, 500, (time.perf_counter() - t0) * 1000,
                prompt_chars=total_chars, error_code="INFERENCE_ERROR"
            )
            return _error_json(500, "INFERENCE_ERROR", str(exc), req_id, cfg.node_id)

        state.record_privacy_safe_log(
            req_id, "/v1/chat/completions", client_ip, 200, out.latency_ms,
            prompt_chars=total_chars, completion_tokens=out.completion_tokens
        )
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created_ts,
            "model": out.model_id,
            "node_id": cfg.node_id,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": out.text,
                    },
                    "finish_reason": out.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": out.prompt_tokens,
                "completion_tokens": out.completion_tokens,
                "total_tokens": out.total_tokens,
            },
            "gajahmada_provenance": {
                "engine": "bumblecore-native",
                "checkpoint_sha256": out.checkpoint_sha256,
                "tokenizer_sha256": out.tokenizer_sha256,
                "training_status": out.training_status,
                "device": out.device,
                "precision": out.precision,
                "latency_ms": out.latency_ms,
                "tokens_per_sec": out.tokens_per_sec,
            },
        }

    return app
