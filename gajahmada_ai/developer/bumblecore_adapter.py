"""
Direct Native BumbleCore 300M Inference Adapter (`gajahmada_ai/developer/bumblecore_adapter.py`).

Bridges GajahMada Hosted API Gateway (`/v1/chat/completions`) directly to GNNM BumbleCore 300M:
1. Local Native Mode (`BumbleCoreInferenceRuntime`, PyTorch + `model.safetensors`/`model.pt` + `GNNMBPETokenizer`):
   - Loaded ONCE at worker startup, verified via SHA-256 & finite-tensor checks + warmup smoke test.
   - Enforces bounded concurrency + request queue + timeout + graceful shutdown + memory metrics.
   - Uses BumbleCore native chat template (`<|sys|>`, `<|user|>`, `<|assistant|>`, `<|eos|>`).
   - Reports ACTUAL token counts from `GNNMBPETokenizer` and first-token latency (`first_token_latency_ms`).
2. Remote Authorized Node Mode (service-to-service HTTPS to `gajahmada_ai/inference_server/app.py`):
   - Used on serverless control planes (e.g. Vercel `VERCEL=1`) where PyTorch cannot run.
   - Authenticates using server-side `GAJAHMADA_INFERENCE_KEY_300M` / `GAJAHMADA_INFERENCE_KEY` (or GDPACS
     `gm_service_*`), NEVER developer API keys, and NEVER falls back silently to 3rd-party LLMs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import httpx


SUPPORTED_GENERATION_PARAMS = (
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "stop",
    "seed",
    "stream",
)

UNSUPPORTED_OPENAI_PARAMS = (
    "tools",
    "tool_choice",
    "functions",
    "function_call",
    "response_format",
    "logprobs",
    "top_logprobs",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
)


class BumbleCoreAdapterError(RuntimeError):
    def __init__(self, message: str, *, code: str = "BUMBLECORE_ADAPTER_ERROR", status_code: int = 503):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass
class BumbleCoreGenerationResponse:
    text: str
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    metering_mode: str  # "actual" | "estimated"
    tokenizer_source: str
    latency_ms: float
    first_token_latency_ms: float
    tokens_per_second: float
    finish_reason: str = "stop"
    runtime_mode: str = "local_native"
    checkpoint_sha256: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class BumbleCoreInferenceAdapter:
    """
    Production adapter managing BumbleCore 300M lifecycle, warmup readiness,
    concurrency queue, native generation, actual tokenization, and runtime telemetry.
    """

    def __init__(
        self,
        *,
        model_id: str = "gnnm-bumblecore-300m",
        canonical_name: str = "GNNM-BumbleCore-300M",
        default_context_length: int = 2048,
        default_vocab_size: int = 32000,
        checkpoint_dir: Optional[str] = None,
        remote_url: Optional[str] = None,
        remote_api_key: Optional[str] = None,
        remote_model_id: Optional[str] = None,
        allow_default_env_remote: bool = True,
        allow_shared_native_runtime: bool = True,
        device: Optional[str] = None,
        precision: str = "auto",
        max_concurrent: int = 2,
        max_queue_size: int = 16,
        queue_timeout_sec: float = 30.0,
        generation_timeout_sec: float = 60.0,
        strict_integrity: bool = True,
        auto_load_local: bool = False,
        runtime_ctx_getter: Optional[Callable[[], Dict[str, Any]]] = None,
    ):
        self.is_vercel = os.environ.get("VERCEL", "").strip() == "1"
        self._model_id = (model_id or "gnnm-bumblecore-300m").strip()
        self._canonical_name = (canonical_name or "GNNM-BumbleCore-300M").strip()
        self._default_context_length = max(1, int(default_context_length))
        self._default_vocab_size = max(1, int(default_vocab_size))
        self._allow_shared_native_runtime = bool(allow_shared_native_runtime)
        self._checkpoint_dir = (
            checkpoint_dir
            or (
                os.environ.get("GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR", "").strip()
                if allow_default_env_remote
                else ""
            )
            or None
        )
        if allow_default_env_remote:
            self._remote_url = (
                remote_url
                or os.environ.get("GAJAHMADA_INFERENCE_URL_300M", "").strip()
                or os.environ.get("GAJAHMADA_INFERENCE_URL", "").strip()
            ).rstrip("/")
            self._remote_api_key = (
                remote_api_key
                or os.environ.get("GAJAHMADA_INFERENCE_KEY_300M", "").strip()
                or os.environ.get("GAJAHMADA_INFERENCE_KEY", "").strip()
            )
        else:
            self._remote_url = (remote_url or "").strip().rstrip("/")
            self._remote_api_key = (remote_api_key or "").strip()
        self._remote_model_id = (remote_model_id or "").strip() or None
        self._device = device or os.environ.get("GAJAHMADA_INFERENCE_DEVICE", "auto")
        self._precision = precision or os.environ.get("GAJAHMADA_INFERENCE_PRECISION", "auto")
        self._max_concurrent = max(1, int(max_concurrent))
        self._max_queue_size = max(1, int(max_queue_size))
        self._queue_timeout_sec = max(1.0, float(queue_timeout_sec))
        self._generation_timeout_sec = max(5.0, float(generation_timeout_sec))
        self._strict_integrity = bool(strict_integrity)
        self._runtime_ctx_getter = runtime_ctx_getter

        self._exec_semaphore = threading.BoundedSemaphore(self._max_concurrent)
        self._state_lock = threading.RLock()
        self._shutting_down = False
        self._queued_requests = 0
        self._active_requests = 0
        self._total_requests = 0
        self._failed_requests = 0
        self._total_output_tokens = 0
        self._total_latency_ms = 0.0
        self._last_first_token_ms = 0.0
        self._startup_time_ms: Optional[float] = None
        self._readiness_state = "NOT_LOADED"  # NOT_LOADED | LOADING | WARMING_UP | READY | FAILED | SHUTDOWN
        self._readiness_error: Optional[str] = None
        self._runtime: Optional[Any] = None
        self._warmup_verified = False

        if auto_load_local and not self.is_vercel:
            try:
                self.startup_load_local()
            except Exception as exc:
                with self._state_lock:
                    self._readiness_state = "FAILED"
                    self._readiness_error = f"{type(exc).__name__}: {exc}"

    @staticmethod
    def validate_parameters(
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        stop: Optional[Any] = None,
        n: int = 1,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """Validate generation parameters strictly; reject unsupported OpenAI parameters explicitly."""
        if n != 1:
            raise BumbleCoreAdapterError(
                "Parameter 'n' > 1 tidak didukung oleh BumbleCore 300M (hanya n=1).",
                code="UNSUPPORTED_PARAMETER",
                status_code=400,
            )
        if extra_params:
            bad = [k for k in extra_params if k in UNSUPPORTED_OPENAI_PARAMS and extra_params[k] is not None]
            if bad:
                raise BumbleCoreAdapterError(
                    f"Parameter tidak didukung oleh BumbleCore 300M: {', '.join(bad)}.",
                    code="UNSUPPORTED_PARAMETER",
                    status_code=400,
                )
        if max_tokens < 1 or max_tokens > 2048:
            raise BumbleCoreAdapterError("Parameter 'max_tokens' harus berada antara 1 dan 2048.", code="INVALID_PARAMETER", status_code=400)
        if temperature < 0.0 or temperature > 2.0:
            raise BumbleCoreAdapterError("Parameter 'temperature' harus berada antara 0.0 dan 2.0.", code="INVALID_PARAMETER", status_code=400)
        if top_p < 0.05 or top_p > 1.0:
            raise BumbleCoreAdapterError("Parameter 'top_p' harus berada antara 0.05 dan 1.0.", code="INVALID_PARAMETER", status_code=400)
        if top_k is not None and (top_k < 1 or top_k > 500):
            raise BumbleCoreAdapterError("Parameter 'top_k' harus berada antara 1 dan 500.", code="INVALID_PARAMETER", status_code=400)
        if repetition_penalty is not None and (repetition_penalty < 1.0 or repetition_penalty > 2.5):
            raise BumbleCoreAdapterError("Parameter 'repetition_penalty' harus berada antara 1.0 dan 2.5.", code="INVALID_PARAMETER", status_code=400)

        stop_list: List[str] = []
        if stop is not None:
            if isinstance(stop, str):
                if stop:
                    stop_list = [stop]
            elif isinstance(stop, (list, tuple)):
                stop_list = [str(s) for s in stop if str(s)][:4]
            else:
                raise BumbleCoreAdapterError("Parameter 'stop' harus berupa string atau list string.", code="INVALID_PARAMETER", status_code=400)
        return stop_list

    def startup_load_local(self, checkpoint_dir: Optional[str] = None) -> Dict[str, Any]:
        """Load BumbleCore 300M checkpoint ONCE into memory and execute mandatory warmup smoke test."""
        if self.is_vercel:
            raise BumbleCoreAdapterError(
                "PyTorch native inference tidak dapat dijalankan pada Vercel Serverless; gunakan remote inference node.",
                code="VERCEL_LOCAL_INFERENCE_FORBIDDEN",
                status_code=503,
            )

        with self._state_lock:
            if self._readiness_state == "READY" and self._runtime is not None and self._warmup_verified:
                return self.health_report()
            self._readiness_state = "LOADING"
            self._readiness_error = None

        t0 = time.perf_counter()
        try:
            from gajahmada_ai.gnnm.inference import BumbleCoreInferenceRuntime, discover_bumblecore_checkpoint

            target_dir = checkpoint_dir or self._checkpoint_dir
            if not target_dir and self._model_id == "gnnm-bumblecore-300m":
                target_dir = discover_bumblecore_checkpoint()
                if not target_dir:
                    # Also check synced 300M card directory if present locally
                    for candidate in ("./models/bumblecore-300m-card-sync", "./models/bumblecore-300m-export"):
                        if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, "config.json")):
                            target_dir = os.path.abspath(candidate)
                            break
            if not target_dir or not os.path.isdir(target_dir):
                raise BumbleCoreAdapterError(
                    f"Checkpoint {self._canonical_name} tidak ditemukan di disk lokal.",
                    code="CHECKPOINT_NOT_FOUND",
                    status_code=503,
                )

            runtime = BumbleCoreInferenceRuntime(
                checkpoint_dir=target_dir,
                device=self._device,
                precision=self._precision,
                strict_integrity=self._strict_integrity,
                max_concurrent_requests=self._max_concurrent,
            )
            with self._state_lock:
                self._readiness_state = "WARMING_UP"

            # Mandatory warmup verification BEFORE marking READY
            fwd = runtime.forward_pass("Halo GajahMada", top_k_predictions=3)
            if not fwd.get("is_finite"):
                raise BumbleCoreAdapterError("Warmup forward pass menghasilkan logit non-finite.", code="WARMUP_FAILED", status_code=503)
            smoke = runtime.chat(
                [{"role": "user", "content": "Halo"}],
                max_new_tokens=2,
                temperature=0.0,
                timeout_sec=30.0,
            )
            if smoke.completion_tokens < 1:
                raise BumbleCoreAdapterError("Warmup smoke generation tidak menghasilkan token.", code="WARMUP_FAILED", status_code=503)

            startup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            with self._state_lock:
                self._runtime = runtime
                self._startup_time_ms = startup_ms
                self._warmup_verified = True
                self._readiness_state = "READY"
                self._readiness_error = None
            return self.health_report()
        except Exception as exc:
            with self._state_lock:
                self._runtime = None
                self._warmup_verified = False
                self._readiness_state = "FAILED"
                self._readiness_error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, BumbleCoreAdapterError):
                raise
            raise BumbleCoreAdapterError(
                f"Gagal memuat runtime BumbleCore 300M: {type(exc).__name__}",
                code="RUNTIME_LOAD_FAILED",
                status_code=503,
            ) from exc

    def _get_existing_local_runtime(self) -> Optional[Any]:
        if self._runtime is not None and self._warmup_verified and self._readiness_state == "READY":
            return self._runtime
        # Reuse already-loaded PyTorchNativeBackend from ModelRouter if allowed (never double-load!)
        if self._allow_shared_native_runtime and self._runtime_ctx_getter:
            try:
                ctx = self._runtime_ctx_getter()
                engine = ctx.get("engine")
                router = getattr(engine, "router", None) if engine is not None else None
                native_b = (getattr(router, "backends", {}) or {}).get("gajahmada-native")
                rt = getattr(native_b, "runtime", None)
                if rt is not None and getattr(rt, "is_loaded", False):
                    return rt
            except Exception:
                pass
        return None

    def _probe_remote_ready(self) -> Tuple[bool, Optional[Dict[str, Any]]]:
        if not self._remote_url:
            return False, None
        headers: Dict[str, str] = {}
        if self._remote_api_key:
            headers["Authorization"] = f"Bearer {self._remote_api_key}"
        try:
            with httpx.Client(timeout=3.5) as client:
                r = client.get(f"{self._remote_url}/health", headers=headers)
                if r.status_code == 200:
                    data = r.json()
                    ready = bool(data.get("model_loaded") or data.get("status") in ("ok", "ready", "healthy"))
                    return ready, data
        except Exception:
            pass
        return False, None

    def is_ready(self) -> bool:
        if self._shutting_down:
            return False
        if self._get_existing_local_runtime() is not None:
            return True
        if self._remote_url:
            ok, _ = self._probe_remote_ready()
            return ok
        return False

    def shutdown(self) -> None:
        """Gracefully stop accepting new requests and release references."""
        with self._state_lock:
            self._shutting_down = True
            self._readiness_state = "SHUTDOWN"
            self._warmup_verified = False
            self._runtime = None

    def health_report(self) -> Dict[str, Any]:
        """Public-safe runtime readiness & telemetry (never exposes filesystem paths or credentials)."""
        local_rt = self._get_existing_local_runtime()
        remote_ready = False
        if local_rt is None and self._remote_url:
            remote_ready, _ = self._probe_remote_ready()

        ready = (not self._shutting_down) and (local_rt is not None or remote_ready)
        mode = "local_native" if local_rt is not None else ("remote_inference_node" if self._remote_url else "unconfigured")

        res_metrics: Dict[str, Any] = {}
        if local_rt is not None and hasattr(local_rt, "resource_metrics"):
            try:
                raw_m = dict(local_rt.resource_metrics())
                raw_m.pop("checkpoint_dir", None)
                raw_m.pop("weights_path", None)
                res_metrics = raw_m
            except Exception:
                res_metrics = {}

        with self._state_lock:
            avg_lat = round(self._total_latency_ms / self._total_requests, 2) if self._total_requests > 0 else 0.0
            tps = round(self._total_output_tokens / (self._total_latency_ms / 1000.0), 2) if self._total_latency_ms > 0 else 0.0
            return {
                "model_id": self._model_id,
                "canonical_name": self._canonical_name,
                "ready": ready,
                "readiness_state": "READY" if ready else self._readiness_state,
                "warmup_verified": bool(self._warmup_verified or remote_ready),
                "runtime_mode": mode,
                "context_length": int(getattr(getattr(local_rt, "cfg", None), "max_seq_len", self._default_context_length)),
                "vocab_size": int(getattr(getattr(local_rt, "cfg", None), "vocab_size", self._default_vocab_size)),
                "supported_parameters": list(SUPPORTED_GENERATION_PARAMS),
                "startup_time_ms": self._startup_time_ms,
                "active_requests": self._active_requests,
                "queued_requests": self._queued_requests,
                "max_concurrent": self._max_concurrent,
                "max_queue_size": self._max_queue_size,
                "total_requests": self._total_requests,
                "failed_requests": self._failed_requests,
                "avg_latency_ms": avg_lat,
                "last_first_token_latency_ms": self._last_first_token_ms,
                "tokens_per_second": tps,
                "checkpoint_sha256_prefix": str(getattr(local_rt, "checkpoint_sha256", "") or "")[:16] or None,
                "resources": res_metrics,
                "error": self._readiness_error if not ready else None,
            }

    def generate_chat(
        self,
        *,
        messages: Sequence[Dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        stop: Optional[Any] = None,
        seed: Optional[int] = None,
        stream: bool = False,
        n: int = 1,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> BumbleCoreGenerationResponse:
        if self._shutting_down:
            raise BumbleCoreAdapterError("Inference runtime sedang dimatikan (graceful shutdown).", code="RUNTIME_SHUTTING_DOWN", status_code=503)

        stop_list = self.validate_parameters(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            stop=stop,
            n=n,
            extra_params=extra_params,
        )
        if stream:
            raise BumbleCoreAdapterError(
                "Streaming SSE belum diaktifkan pada endpoint non-stream ini; gunakan stream=false.",
                code="STREAMING_NOT_SUPPORTED",
                status_code=400,
            )

        local_rt = self._get_existing_local_runtime()
        if local_rt is not None:
            return self._generate_local_native(
                runtime=local_rt,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                stop_list=stop_list,
                seed=seed,
            )

        if self._remote_url:
            return self._generate_remote_node(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                stop_list=stop_list,
                seed=seed,
            )

        raise BumbleCoreAdapterError(
            "Inference runtime BumbleCore 300M tidak aktif. Tidak ada fallback ke model pihak ketiga.",
            code="MODEL_RUNTIME_UNAVAILABLE",
            status_code=503,
        )

    def _generate_local_native(
        self,
        *,
        runtime: Any,
        messages: Sequence[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: Optional[int],
        repetition_penalty: Optional[float],
        stop_list: List[str],
        seed: Optional[int],
    ) -> BumbleCoreGenerationResponse:
        # Bounded queue admission control
        with self._state_lock:
            if self._queued_requests >= self._max_queue_size:
                self._failed_requests += 1
                raise BumbleCoreAdapterError(
                    "Antrean inference BumbleCore 300M sedang penuh. Silakan coba lagi sebentar lagi.",
                    code="INFERENCE_QUEUE_FULL",
                    status_code=429,
                )
            self._queued_requests += 1

        acquired = False
        try:
            acquired = self._exec_semaphore.acquire(timeout=self._queue_timeout_sec)
            if not acquired:
                with self._state_lock:
                    self._failed_requests += 1
                raise BumbleCoreAdapterError(
                    "Waktu tunggu antrean inference melampaui batas timeout.",
                    code="INFERENCE_QUEUE_TIMEOUT",
                    status_code=504,
                )
            with self._state_lock:
                self._queued_requests = max(0, self._queued_requests - 1)
                self._active_requests += 1

            t0 = time.perf_counter()
            first_tok_ms: Optional[float] = None
            chunks: List[str] = []
            prompt_tokens = 0
            completion_tokens = 0
            finish_reason = "stop"

            # Use native chat_stream to capture exact first-token latency AND exact GNNMBPETokenizer counts
            for ev in runtime.chat_stream(
                messages=messages,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop_sequences=stop_list or None,
                seed=seed,
                timeout_sec=self._generation_timeout_sec,
            ):
                if ev.get("done"):
                    usage = ev.get("usage") or {}
                    prompt_tokens = int(usage.get("prompt_tokens") or ev.get("prompt_tokens") or 0)
                    completion_tokens = int(usage.get("completion_tokens") or ev.get("completion_tokens") or 0)
                    finish_reason = str(ev.get("finish_reason") or "stop")
                else:
                    delta = str(ev.get("delta") or ev.get("text") or "")
                    if delta:
                        if first_tok_ms is None:
                            first_tok_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        chunks.append(delta)

            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ft_ms = first_tok_ms if first_tok_ms is not None else total_ms
            tps = round(completion_tokens / max(0.001, total_ms / 1000.0), 2)
            text = "".join(chunks).strip()

            with self._state_lock:
                self._total_requests += 1
                self._total_output_tokens += completion_tokens
                self._total_latency_ms += total_ms
                self._last_first_token_ms = ft_ms

            return BumbleCoreGenerationResponse(
                text=text,
                model_id=self._model_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                metering_mode="actual",
                tokenizer_source="GNNMBPETokenizer",
                latency_ms=total_ms,
                first_token_latency_ms=ft_ms,
                tokens_per_second=tps,
                finish_reason=finish_reason,
                runtime_mode="local_native",
                checkpoint_sha256=str(getattr(runtime, "checkpoint_sha256", "") or ""),
            )
        except BumbleCoreAdapterError:
            raise
        except Exception as exc:
            with self._state_lock:
                self._failed_requests += 1
            raise BumbleCoreAdapterError(
                "Terjadi kesalahan internal pada runtime BumbleCore 300M.",
                code="NATIVE_INFERENCE_ERROR",
                status_code=502,
            ) from exc
        finally:
            if acquired:
                with self._state_lock:
                    self._active_requests = max(0, self._active_requests - 1)
                self._exec_semaphore.release()
            else:
                with self._state_lock:
                    self._queued_requests = max(0, self._queued_requests - 1)

    def _generate_remote_node(
        self,
        *,
        messages: Sequence[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: Optional[int],
        repetition_penalty: Optional[float],
        stop_list: List[str],
        seed: Optional[int],
    ) -> BumbleCoreGenerationResponse:
        t0 = time.perf_counter()
        headers = {"Content-Type": "application/json"}
        if self._remote_api_key:
            headers["Authorization"] = f"Bearer {self._remote_api_key}"

        payload: Dict[str, Any] = {
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": False,
        }
        # Only pin a model name when explicitly configured. Leaving it unset lets the
        # node resolve its own primary runtime (12M node advertises `GNNM-01-12M`,
        # 300M node `GNNM-BumbleCore-300M`); a mismatched name yields 404 on the node.
        if self._remote_model_id:
            payload["model"] = self._remote_model_id
        if top_k is not None:
            payload["top_k"] = top_k
        if repetition_penalty is not None:
            payload["repetition_penalty"] = repetition_penalty
        if stop_list:
            payload["stop"] = stop_list
        if seed is not None:
            payload["seed"] = seed

        try:
            with httpx.Client(timeout=self._generation_timeout_sec) as client:
                r = client.post(f"{self._remote_url}/v1/chat/completions", headers=headers, json=payload)
        except Exception as exc:
            with self._state_lock:
                self._failed_requests += 1
            raise BumbleCoreAdapterError(
                "Node inference BumbleCore 300M tidak dapat dihubungi.",
                code="REMOTE_INFERENCE_UNREACHABLE",
                status_code=503,
            ) from exc

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if r.status_code != 200:
            with self._state_lock:
                self._failed_requests += 1
            raise BumbleCoreAdapterError(
                f"Node inference BumbleCore mengembalikan status HTTP {r.status_code}.",
                code="REMOTE_INFERENCE_ERROR",
                status_code=503 if r.status_code >= 500 else 502,
            )

        data = r.json()
        choices = data.get("choices") or []
        text = str((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
        finish_reason = str(choices[0].get("finish_reason") or "stop") if choices else "stop"
        usage = data.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        metering_mode = "actual" if (isinstance(usage.get("prompt_tokens"), int) and isinstance(usage.get("completion_tokens"), int)) else "estimated"
        tps = round(c_tok / max(0.001, total_ms / 1000.0), 2)

        with self._state_lock:
            self._total_requests += 1
            self._total_output_tokens += c_tok
            self._total_latency_ms += total_ms

        return BumbleCoreGenerationResponse(
            text=text,
            model_id=str(data.get("model") or self._remote_model_id or self._model_id),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            metering_mode=metering_mode,
            tokenizer_source="GNNMBPETokenizer (remote node)" if metering_mode == "actual" else "utf8_bytes_div4_estimate",
            latency_ms=total_ms,
            first_token_latency_ms=total_ms,
            tokens_per_second=tps,
            finish_reason=finish_reason,
            runtime_mode="remote_inference_node",
            checkpoint_sha256=str((data.get("gajahmada_provenance") or {}).get("checkpoint_sha256") or ""),
        )
