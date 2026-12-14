"""
Hosted OpenAI-Compatible BumbleCore API Gateway (`gajahmada_ai/developer/gateway.py`).

Responsibilities:
- Authenticates Developer API Keys (`gm_live_*` / `gm_test_*`) and checks scopes.
- Enforces per-plan & per-key sliding-window RPM rate limits.
- Validates model access and quota BEFORE invoking inference.
- Routes inference through existing `ModelRouter` / `RemoteBumbleCoreGatewayBackend` using
  server-side credentials ONLY (never forwards developer keys or exposes internal node info).
- Implements timeout, bounded retry, and circuit breaker.
- Records idempotent usage & billing via `UsageMeteringService`.
"""
from __future__ import annotations

from collections import deque
import threading
import time
import uuid
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Tuple

from gajahmada_ai.developer.bumblecore_adapter import BumbleCoreAdapterError, BumbleCoreInferenceAdapter
from gajahmada_ai.developer.keys import DeveloperAPIKeyService, DeveloperKeyError
from gajahmada_ai.developer.metering import QuotaError, UsageMeteringService, count_tokens_honest
from gajahmada_ai.developer.models_catalog import ModelCatalogService
from gajahmada_ai.enrollment.storage import utc_now_iso


class GatewayError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "GATEWAY_ERROR",
        status_code: int = 500,
        request_id: Optional[str] = None,
    ):
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.request_id = request_id


class _CircuitBreaker:
    """Simple per-backend circuit breaker preventing cascading failures against offline nodes."""

    def __init__(self, *, failure_threshold: int = 3, open_seconds: float = 30.0):
        self.failure_threshold = failure_threshold
        self.open_seconds = open_seconds
        self._lock = threading.Lock()
        self._failures: Dict[str, int] = {}
        self._opened_until: Dict[str, float] = {}

    def is_open(self, backend_id: str) -> bool:
        with self._lock:
            until = self._opened_until.get(backend_id, 0.0)
            if until > time.time():
                return True
            if until > 0.0:
                self._opened_until.pop(backend_id, None)
                self._failures[backend_id] = 0
            return False

    def record_success(self, backend_id: str) -> None:
        with self._lock:
            self._failures[backend_id] = 0
            self._opened_until.pop(backend_id, None)

    def record_failure(self, backend_id: str) -> None:
        with self._lock:
            cnt = self._failures.get(backend_id, 0) + 1
            self._failures[backend_id] = cnt
            if cnt >= self.failure_threshold:
                self._opened_until[backend_id] = time.time() + self.open_seconds


class DeveloperAPIGateway:
    """Executes authenticated, rate-limited, quota-checked, metered inference requests."""

    def __init__(
        self,
        *,
        keys: DeveloperAPIKeyService,
        catalog: ModelCatalogService,
        metering: UsageMeteringService,
        runtime_ctx_getter: Optional[Callable[[], Dict[str, Any]]] = None,
        bumblecore_adapter: Optional[BumbleCoreInferenceAdapter] = None,
        bumblecore_adapter_12m: Optional[BumbleCoreInferenceAdapter] = None,
        bumblecore_adapter_20m: Optional[BumbleCoreInferenceAdapter] = None,
        hf_intelligence: Optional[Any] = None,
    ):
        self.keys = keys
        self.catalog = catalog
        self.metering = metering
        self._runtime_ctx_getter = runtime_ctx_getter
        self.bumblecore_adapter = bumblecore_adapter
        self.bumblecore_adapter_12m = bumblecore_adapter_12m
        self.bumblecore_adapter_20m = bumblecore_adapter_20m
        self.hf_intelligence = hf_intelligence
        self._rl_lock = threading.Lock()
        self._rpm_buckets: Dict[str, Deque[float]] = {}
        self._breaker = _CircuitBreaker()

    def _check_rpm(self, bucket_key: str, rpm_limit: int) -> None:
        now = time.time()
        cutoff = now - 60.0
        with self._rl_lock:
            q = self._rpm_buckets.setdefault(bucket_key, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= max(1, int(rpm_limit)):
                raise GatewayError(
                    f"Rate limit tercapai ({rpm_limit} request/menit). Silakan coba lagi sebentar lagi.",
                    code="RATE_LIMIT_EXCEEDED",
                    status_code=429,
                )
            q.append(now)

    @staticmethod
    def _format_messages_to_prompt(messages: List[Dict[str, Any]]) -> str:
        lines: List[str] = []
        for m in messages:
            role = str(m.get("role") or "user").strip().lower()
            content = str(m.get("content") or "").strip()
            if not content:
                continue
            if role == "system":
                lines.append(f"System: {content}")
            elif role == "assistant":
                lines.append(f"Assistant: {content}")
            else:
                lines.append(f"User: {content}")
        lines.append("Assistant:")
        return "\n".join(lines)

    def _select_authorized_backend(self, model_id: str) -> Tuple[Optional[str], Optional[Any], Optional[Any]]:
        """Select a healthy, authorized BumbleCore backend without exposing internal endpoints."""
        ctx = self._runtime_ctx_getter() if self._runtime_ctx_getter else {}
        engine = ctx.get("engine")
        router = getattr(engine, "router", None) if engine is not None else None
        if router is None:
            return None, None, None

        # Model-aware routing:
        # - 20M and dynamically added HF models use only their own independent adapter, never proxied.
        # - 12M -> primary node (GAJAHMADA_INFERENCE_URL),
        # - 300M -> dedicated 300M node (GAJAHMADA_INFERENCE_URL_300M).
        clean_mid = (model_id or "").strip().lower()
        if clean_mid == "gnnm-opticore-1b":
            preferred_order = ("opticore-1b-gateway",)
        elif clean_mid not in ("gnnm-bumblecore-300m", "gnnm-bumblecore-12m"):
            return None, None, None
        elif "12m" in clean_mid:
            preferred_order = ("bumblecore-gateway", "bumblecore-300m-gateway", "gajahmada-native")
        else:
            preferred_order = ("bumblecore-300m-gateway", "bumblecore-gateway", "gajahmada-native")
        backends = getattr(router, "backends", {}) or {}
        for bid in preferred_order:
            b = backends.get(bid)
            if b is None or self._breaker.is_open(bid):
                continue
            try:
                if b.is_available():
                    tok = getattr(getattr(b, "runtime", None), "tokenizer", None)
                    return bid, b, tok
            except Exception:
                continue
        return None, None, None

    def chat_completions(
        self,
        *,
        raw_api_key: Optional[str],
        model_id: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        stop: Optional[Any] = None,
        seed: Optional[int] = None,
        n: int = 1,
        extra_params: Optional[Dict[str, Any]] = None,
        stream: bool = False,
        request_id: Optional[str] = None,
        client_ip: Optional[str] = None,
        session_override_user: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req_id = (request_id or f"req_{uuid.uuid4().hex[:16]}").strip()
        ts_now = utc_now_iso()
        clean_model = (model_id or "gnnm-bumblecore-300m").strip().lower()

        if not messages or not isinstance(messages, list):
            raise GatewayError("Field 'messages' wajib berupa daftar pesan non-kosong.", code="INVALID_MESSAGES", status_code=400, request_id=req_id)

        # Strict parameter validation: reject unsupported OpenAI parameters explicitly
        try:
            BumbleCoreInferenceAdapter.validate_parameters(
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                stop=stop,
                n=n,
                extra_params=extra_params,
            )
        except BumbleCoreAdapterError as bae:
            raise GatewayError(str(bae), code=bae.code, status_code=bae.status_code, request_id=req_id) from bae

        # 1. Authenticate caller (Developer API Key OR Playground authenticated session)
        if session_override_user is not None:
            key_info = {
                "key_id": None,
                "user_id": session_override_user["user_id"],
                "email": session_override_user["email"],
                "balance_minor": session_override_user.get("balance_minor", 0),
                "currency": session_override_user.get("currency", "IDR"),
                "scopes": ["model:inference", "model:read", "usage:read"],
                "monthly_token_limit": None,
                "monthly_request_limit": None,
                "rpm_limit": None,
            }
        else:
            key_info = self.keys.authenticate_api_key(raw_api_key, required_scope="model:inference")

        user_id = key_info["user_id"]
        key_id = key_info.get("key_id")

        # 2. Validate model exists in catalog and enforce context/token bounds
        model_meta = self.catalog.get_model(clean_model)
        if not model_meta or model_meta["status"] == "DISABLED":
            raise GatewayError(
                f"Model '{clean_model}' tidak ditemukan atau sedang dinonaktifkan.",
                code="MODEL_NOT_FOUND",
                status_code=404,
                request_id=req_id,
            )
        canonical_model_id = model_meta["model_id"]
        ctx_len = int(model_meta["context_length"])
        max_out = min(int(max_tokens or 256), int(model_meta["max_output_tokens"]), ctx_len)
        if max_out < 1:
            max_out = 1

        prompt_text = self._format_messages_to_prompt(messages)
        pre_tok = count_tokens_honest(prompt_text=prompt_text, completion_text="")
        if pre_tok["input_tokens"] >= ctx_len:
            raise GatewayError(
                f"Panjang input melebihi context length model {canonical_model_id} ({ctx_len} token).",
                code="CONTEXT_LENGTH_EXCEEDED",
                status_code=400,
                request_id=req_id,
            )

        # 3. Validate model access, subscription quota, per-key caps & RPM rate limit
        try:
            quota_ctx = self.metering.check_quota_and_model_access(
                user_id=user_id,
                key_info=key_info,
                model_id=canonical_model_id,
                estimated_input_tokens=pre_tok["input_tokens"],
            )
        except QuotaError as qe:
            lat = (time.perf_counter() - t0) * 1000.0
            self.metering.record_usage_idempotent(
                request_id=req_id,
                user_id=user_id,
                key_id=key_id,
                model_id=canonical_model_id,
                endpoint="/v1/chat/completions",
                status="QUOTA_EXCEEDED",
                http_status=qe.status_code,
                input_tokens=0,
                output_tokens=0,
                metering_mode="none",
                tokenizer_source="none",
                latency_ms=lat,
                error_code=qe.code,
            )
            self.metering.record_request_log(
                request_id=req_id,
                user_id=user_id,
                key_id=key_id,
                model_id=canonical_model_id,
                method="POST",
                path="/v1/chat/completions",
                http_status=qe.status_code,
                latency_ms=lat,
                error_code=qe.code,
                client_ip=client_ip,
            )
            raise GatewayError(str(qe), code=qe.code, status_code=qe.status_code, request_id=req_id) from qe

        try:
            self._check_rpm(f"user:{user_id}:key:{key_id or 'playground'}", quota_ctx["effective_rpm_limit"])
        except GatewayError as ge:
            lat = (time.perf_counter() - t0) * 1000.0
            self.metering.record_usage_idempotent(
                request_id=req_id,
                user_id=user_id,
                key_id=key_id,
                model_id=canonical_model_id,
                endpoint="/v1/chat/completions",
                status="RATE_LIMITED",
                http_status=429,
                input_tokens=0,
                output_tokens=0,
                metering_mode="none",
                tokenizer_source="none",
                latency_ms=lat,
                error_code=ge.code,
            )
            raise GatewayError(str(ge), code=ge.code, status_code=429, request_id=req_id) from ge

        # 4. Direct Native BumbleCore Adapter path (independent per-model routing):
        #    - Check Admin deployment enable/disable control first (independent lifecycle).
        #    - Route to prebuilt model adapter OR dynamic deployment adapter; NEVER silent-fallback.
        _dep_rec = (
            self.hf_intelligence.get_deployment_record(canonical_model_id)
            if self.hf_intelligence is not None
            else None
        )
        if _dep_rec is not None and not _dep_rec.get("is_enabled"):
            lat_dis = round((time.perf_counter() - t0) * 1000.0, 2)
            self.metering.record_usage_idempotent(
                request_id=req_id,
                user_id=user_id,
                key_id=key_id,
                model_id=canonical_model_id,
                endpoint="/v1/chat/completions",
                status="FAILED",
                http_status=503,
                input_tokens=0,
                output_tokens=0,
                metering_mode="none",
                tokenizer_source="none",
                latency_ms=lat_dis,
                error_code="MODEL_DISABLED",
            )
            raise GatewayError(
                f"Model '{canonical_model_id}' sedang dinonaktifkan oleh Administrator.",
                code="MODEL_DISABLED",
                status_code=503,
                request_id=req_id,
            )

        _adapter = None
        if (
            canonical_model_id == "gnnm-bumblecore-300m"
            and self.bumblecore_adapter is not None
            and self.bumblecore_adapter.is_ready()
        ):
            _adapter = self.bumblecore_adapter
        elif (
            canonical_model_id == "gnnm-bumblecore-12m"
            and self.bumblecore_adapter_12m is not None
            and self.bumblecore_adapter_12m.is_ready()
        ):
            _adapter = self.bumblecore_adapter_12m
        elif (
            canonical_model_id == "gnnm-bumblecore-20m"
            and self.bumblecore_adapter_20m is not None
            and self.bumblecore_adapter_20m.is_ready()
        ):
            _adapter = self.bumblecore_adapter_20m
        elif self.hf_intelligence is not None:
            _dyn = self.hf_intelligence.get_adapter_for_model(canonical_model_id)
            if _dyn is not None and _dyn.is_ready():
                _adapter = _dyn
        if _adapter is not None:
            try:
                bc_res = _adapter.generate_chat(
                    messages=messages,
                    max_tokens=max_out,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    stop=stop,
                    seed=seed,
                    stream=stream,
                    n=n,
                    extra_params=extra_params,
                )
            except BumbleCoreAdapterError as bae:
                lat_err = round((time.perf_counter() - t0) * 1000.0, 2)
                self.metering.record_usage_idempotent(
                    request_id=req_id,
                    user_id=user_id,
                    key_id=key_id,
                    model_id=canonical_model_id,
                    endpoint="/v1/chat/completions",
                    status="FAILED",
                    http_status=bae.status_code,
                    input_tokens=0,
                    output_tokens=0,
                    metering_mode="none",
                    tokenizer_source="none",
                    latency_ms=lat_err,
                    error_code=bae.code,
                )
                self.metering.record_request_log(
                    request_id=req_id,
                    user_id=user_id,
                    key_id=key_id,
                    model_id=canonical_model_id,
                    method="POST",
                    path="/v1/chat/completions",
                    http_status=bae.status_code,
                    latency_ms=lat_err,
                    error_code=bae.code,
                    client_ip=client_ip,
                )
                raise GatewayError(str(bae), code=bae.code, status_code=bae.status_code, request_id=req_id) from bae

            usage_rec = self.metering.record_usage_idempotent(
                request_id=req_id,
                user_id=user_id,
                key_id=key_id,
                model_id=canonical_model_id,
                endpoint="/v1/chat/completions",
                status="SUCCEEDED",
                http_status=200,
                input_tokens=bc_res.prompt_tokens,
                output_tokens=bc_res.completion_tokens,
                metering_mode=bc_res.metering_mode,
                tokenizer_source=bc_res.tokenizer_source,
                latency_ms=bc_res.latency_ms,
            )
            self.metering.record_request_log(
                request_id=req_id,
                user_id=user_id,
                key_id=key_id,
                model_id=canonical_model_id,
                method="POST",
                path="/v1/chat/completions",
                http_status=200,
                latency_ms=bc_res.latency_ms,
                client_ip=client_ip,
            )
            return {
                "id": f"chatcmpl-{req_id}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": canonical_model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": bc_res.text},
                        "finish_reason": bc_res.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": bc_res.prompt_tokens,
                    "completion_tokens": bc_res.completion_tokens,
                    "total_tokens": bc_res.total_tokens,
                    "metering_mode": bc_res.metering_mode,
                    "tokenizer_source": bc_res.tokenizer_source,
                },
                "gajahmada": {
                    "request_id": req_id,
                    "timestamp": ts_now,
                    "latency_ms": bc_res.latency_ms,
                    "first_token_latency_ms": bc_res.first_token_latency_ms,
                    "tokens_per_second": bc_res.tokens_per_second,
                    "runtime_mode": bc_res.runtime_mode,
                    "checkpoint_sha256_prefix": bc_res.checkpoint_sha256[:16] if bc_res.checkpoint_sha256 else None,
                    "billing_status": usage_rec["billing_status"],
                    "cost_minor": int(usage_rec["cost_minor"]),
                    "currency": usage_rec["currency"],
                    "idempotent_replay": bool(usage_rec.get("idempotent_replay", False)),
                },
            }

        # 4b. Select authorized inference runtime from ModelRouter (honest 503 if offline — NEVER fake production inference!)
        backend_id, backend, tokenizer = self._select_authorized_backend(canonical_model_id)
        if backend is None or backend_id is None:
            lat = (time.perf_counter() - t0) * 1000.0
            self.metering.record_usage_idempotent(
                request_id=req_id,
                user_id=user_id,
                key_id=key_id,
                model_id=canonical_model_id,
                endpoint="/v1/chat/completions",
                status="FAILED",
                http_status=503,
                input_tokens=0,
                output_tokens=0,
                metering_mode="none",
                tokenizer_source="none",
                latency_ms=lat,
                error_code="MODEL_RUNTIME_UNAVAILABLE",
            )
            self.metering.record_request_log(
                request_id=req_id,
                user_id=user_id,
                key_id=key_id,
                model_id=canonical_model_id,
                method="POST",
                path="/v1/chat/completions",
                http_status=503,
                latency_ms=lat,
                error_code="MODEL_RUNTIME_UNAVAILABLE",
                client_ip=client_ip,
            )
            raise GatewayError(
                f"Inference runtime untuk model '{canonical_model_id}' sedang tidak tersedia. Kuota Anda tidak dipotong.",
                code="MODEL_RUNTIME_UNAVAILABLE",
                status_code=503,
                request_id=req_id,
            )

        if stream and not hasattr(backend, "generate_stream"):
            raise GatewayError(
                "Streaming tidak didukung oleh inference runtime yang sedang aktif.",
                code="STREAMING_NOT_SUPPORTED",
                status_code=400,
                request_id=req_id,
            )

        # 5. Execute inference with 1 bounded retry on transient failure (zero credential/internal leak)
        gen_result: Any = None
        last_err_code = "INFERENCE_FAILED"
        for attempt in range(2):
            try:
                gen_result = backend.generate(
                    prompt=prompt_text,
                    context="",
                    max_tokens=max_out,
                    temperature=max(0.0, min(2.0, float(temperature))),
                    top_p=max(0.05, min(1.0, float(top_p))),
                )
                if getattr(gen_result, "neural_used", False) and str(getattr(gen_result, "text", "") or "").strip():
                    self._breaker.record_success(backend_id)
                    break
                last_err_code = "EMPTY_MODEL_OUTPUT"
            except Exception:
                self._breaker.record_failure(backend_id)
                last_err_code = "UPSTREAM_INFERENCE_ERROR"
                if attempt == 0:
                    time.sleep(0.15)
                    continue

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if gen_result is None or not getattr(gen_result, "neural_used", False) or not str(getattr(gen_result, "text", "") or "").strip():
            self.metering.record_usage_idempotent(
                request_id=req_id,
                user_id=user_id,
                key_id=key_id,
                model_id=canonical_model_id,
                endpoint="/v1/chat/completions",
                status="FAILED",
                http_status=502,
                input_tokens=0,
                output_tokens=0,
                metering_mode="none",
                tokenizer_source="none",
                latency_ms=lat_ms,
                error_code=last_err_code,
            )
            self.metering.record_request_log(
                request_id=req_id,
                user_id=user_id,
                key_id=key_id,
                model_id=canonical_model_id,
                method="POST",
                path="/v1/chat/completions",
                http_status=502,
                latency_ms=lat_ms,
                error_code=last_err_code,
                client_ip=client_ip,
            )
            raise GatewayError(
                "Inference node gagal menghasilkan respons yang valid. Kuota Anda tidak dipotong.",
                code=last_err_code,
                status_code=502,
                request_id=req_id,
            )

        output_text = str(gen_result.text).strip()
        # Extract actual upstream usage if backend returned it
        upstream_usage: Optional[Dict[str, Any]] = None
        meta_dict = getattr(gen_result, "metadata", None) or {}
        if isinstance(meta_dict, dict):
            if isinstance(meta_dict.get("usage"), dict):
                upstream_usage = meta_dict["usage"]
            elif isinstance(meta_dict.get("prompt_tokens"), int) and isinstance(meta_dict.get("completion_tokens"), int):
                upstream_usage = {
                    "prompt_tokens": meta_dict["prompt_tokens"],
                    "completion_tokens": meta_dict["completion_tokens"],
                    "tokenizer_source": meta_dict.get("tokenizer_source", "bumblecore_runtime"),
                }

        tok_info = count_tokens_honest(
            prompt_text=prompt_text,
            completion_text=output_text,
            upstream_usage=upstream_usage,
            tokenizer=tokenizer,
        )

        # 6. Record idempotent usage & billing
        usage_rec = self.metering.record_usage_idempotent(
            request_id=req_id,
            user_id=user_id,
            key_id=key_id,
            model_id=canonical_model_id,
            endpoint="/v1/chat/completions",
            status="SUCCEEDED",
            http_status=200,
            input_tokens=tok_info["input_tokens"],
            output_tokens=tok_info["output_tokens"],
            metering_mode=tok_info["metering_mode"],
            tokenizer_source=tok_info["tokenizer_source"],
            latency_ms=lat_ms,
        )
        self.metering.record_request_log(
            request_id=req_id,
            user_id=user_id,
            key_id=key_id,
            model_id=canonical_model_id,
            method="POST",
            path="/v1/chat/completions",
            http_status=200,
            latency_ms=lat_ms,
            client_ip=client_ip,
        )

        return {
            "id": f"chatcmpl-{req_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": canonical_model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": output_text,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": tok_info["input_tokens"],
                "completion_tokens": tok_info["output_tokens"],
                "total_tokens": tok_info["total_tokens"],
                "metering_mode": tok_info["metering_mode"],
                "tokenizer_source": tok_info["tokenizer_source"],
            },
            "gajahmada": {
                "request_id": req_id,
                "timestamp": ts_now,
                "latency_ms": lat_ms,
                "billing_status": usage_rec["billing_status"],
                "cost_minor": int(usage_rec["cost_minor"]),
                "currency": usage_rec["currency"],
                "idempotent_replay": bool(usage_rec.get("idempotent_replay", False)),
            },
        }
