"""
GajahMada AI — Server-Side Remote BumbleCore Inference Gateway (`gateway_backend.py`, Release 2.6).

Used by the lightweight Vercel Free Control Plane (or any API gateway node) to forward
inference requests over authenticated HTTPS to a dedicated BumbleCore Inference Node
(`gajahmada_ai.inference_server`) without bundling PyTorch, CUDA, or model weights.

Security guarantees:
- Reads `GAJAHMADA_INFERENCE_URL` and `GAJAHMADA_INFERENCE_KEY` strictly on the server.
- Validates `GAJAHMADA_INFERENCE_URL` with `validate_peer_url` to block SSRF / cloud metadata.
- NEVER exposes `GAJAHMADA_INFERENCE_KEY` or raw gateway URLs in `health()`, `repr()`,
  `GenerationResult.metadata`, or API error messages.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence
from urllib.parse import urlparse

import httpx

from gajahmada_ai.neural.interfaces import (
    GenerationResult,
    InferenceBackend,
    ModelCapabilityMetadata,
)
from gajahmada_ai.neural.llama_backend import deterministic_hash_embed
from gajahmada_ai.security.ssrf import validate_peer_url


class RemoteBumbleCoreGatewayBackend(InferenceBackend):
    """Server-side HTTPS client connecting Vercel / Control Plane to a remote BumbleCore node."""

    def __init__(
        self,
        inference_url: Optional[str] = None,
        inference_key: Optional[str] = None,
        timeout_sec: float = 30.0,
        retry_cooldown_sec: float = 30.0,
        transport: Optional[httpx.BaseTransport] = None,
        *,
        url_env_var: str = "GAJAHMADA_INFERENCE_URL",
        key_env_var: str = "GAJAHMADA_INFERENCE_KEY",
        fallback_key_env_var: Optional[str] = None,
        backend_name: str = "bumblecore-gateway",
    ):
        self._url_env_var = url_env_var
        self._key_env_var = key_env_var
        self._fallback_key_env_var = fallback_key_env_var
        self._backend_name = backend_name
        self._raw_url = (inference_url if inference_url is not None else os.environ.get(url_env_var, "")).strip()
        raw_key = inference_key if inference_key is not None else os.environ.get(key_env_var, "")
        if not raw_key and fallback_key_env_var:
            raw_key = os.environ.get(fallback_key_env_var, "")
        self._api_key = raw_key.strip()
        self.timeout_sec = max(1.0, float(timeout_sec))
        self.retry_cooldown_sec = max(0.0, float(retry_cooldown_sec))
        self._transport = transport
        self._base_url: Optional[str] = None
        self._load_error: Optional[str] = None
        self._next_retry_at: float = 0.0
        self._remote_health: Dict[str, Any] = {}
        self._active_remote_model: Optional[str] = None
        self.metadata = ModelCapabilityMetadata(
            model_id="GNNM-BumbleCore-Remote",
            backend_type=backend_name,
            model_path="remote-gateway",
            context_window=2048,
            quantization="Remote-Native",
            is_loaded=False,
            is_external_provider=False,  # Own sovereign GajahMada BumbleCore node
        )

    def set_active_remote_model(self, model_alias: Optional[str]) -> None:
        """Select a specific model hosted on the remote gateway (or None for gateway primary)."""
        self._active_remote_model = (model_alias or "").strip() or None

    def __repr__(self) -> str:
        return (
            f"RemoteBumbleCoreGatewayBackend(configured={bool(self._raw_url)}, "
            f"key_set={bool(self._api_key)}, loaded={self.metadata.is_loaded})"
        )

    def _refresh_env_if_unset(self) -> None:
        if not self._raw_url:
            self._raw_url = os.environ.get(self._url_env_var, "").strip()
        if not self._api_key:
            val = os.environ.get(self._key_env_var, "").strip()
            if not val and self._fallback_key_env_var:
                val = os.environ.get(self._fallback_key_env_var, "").strip()
            self._api_key = val

    def _safe_url_label(self) -> Optional[str]:
        if not self._base_url:
            return None
        parsed = urlparse(self._base_url)
        return f"{parsed.scheme}://{parsed.netloc}"

    def _auth_headers(self) -> Dict[str, str]:
        if not self._api_key:
            return {}
        return {"Authorization": f"Bearer {self._api_key}"}

    def _client(self, connect_timeout: float = 3.0) -> httpx.Client:
        return httpx.Client(
            timeout=httpx.Timeout(self.timeout_sec, connect=min(self.timeout_sec, connect_timeout)),
            follow_redirects=False,
            transport=self._transport,
        )

    def _mark_offline(self, reason: str) -> None:
        self.metadata.is_loaded = False
        self._load_error = reason
        self._next_retry_at = time.monotonic() + self.retry_cooldown_sec

    def maybe_reconnect(self) -> bool:
        """Lazily probe the remote node after cooldown so Vercel auto-reconnects when local node returns."""
        if self.metadata.is_loaded:
            return True
        self._refresh_env_if_unset()
        if not self._raw_url or not self._api_key:
            return False
        if time.monotonic() < self._next_retry_at:
            return False
        return self.load_model()

    def load_model(self, model_path: Optional[str] = None, **kwargs) -> bool:
        if model_path:
            self._raw_url = model_path.strip()
        self._refresh_env_if_unset()

        if not self._raw_url:
            self._load_error = "GAJAHMADA_INFERENCE_URL is not configured."
            self.metadata.is_loaded = False
            return False
        if not self._api_key:
            self._load_error = "GAJAHMADA_INFERENCE_KEY is not configured."
            self.metadata.is_loaded = False
            return False

        is_vercel = os.environ.get("VERCEL", "").strip() == "1"
        try:
            ok, clean_or_err = validate_peer_url(
                self._raw_url,
                allow_local=not is_vercel,
                resolve_dns=is_vercel and (self._transport is None),
            )
        except Exception as exc:
            self._base_url = None
            self._mark_offline(f"Inference gateway URL validation error ({type(exc).__name__}).")
            return False
        if not ok:
            self._base_url = None
            self._mark_offline(f"Inference gateway URL rejected by SSRF guard: {clean_or_err}")
            return False

        self._base_url = clean_or_err
        try:
            with self._client() as client:
                r = client.get(f"{self._base_url}/health", headers=self._auth_headers())
                if r.status_code != 200:
                    self._load_error = f"Inference node /health returned HTTP {r.status_code}"
                    self.metadata.is_loaded = False
                    return False
                data = r.json()
                self._remote_health = data if isinstance(data, dict) else {}
                if not self._remote_health.get("model_loaded"):
                    self._load_error = self._remote_health.get("load_error") or "Remote BumbleCore model is not loaded."
                    self.metadata.is_loaded = False
                    return False

                model_info = self._remote_health.get("model") or {}
                self.metadata.model_id = str(model_info.get("id") or "GNNM-BumbleCore-300M")
                self.metadata.context_window = int(model_info.get("context_length") or 2048)
                self.metadata.quantization = str(model_info.get("precision") or "Remote-Native")
                self.metadata.is_loaded = True
                self._load_error = None
                self._next_retry_at = 0.0
                return True
        except Exception as exc:
            self._mark_offline(f"Failed to reach BumbleCore inference node ({type(exc).__name__}).")
            return False

    def generate(
        self,
        prompt: str,
        context: str = "",
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.92,
        repetition_penalty: float = 1.15,
        stop_sequences: Optional[Sequence[str]] = None,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        if not self.metadata.is_loaded or not self._base_url:
            return GenerationResult(
                text="",
                backend_name=self._backend_name,
                model_id=self.metadata.model_id,
                neural_used=False,
                tokens_generated=0,
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                warning=self._load_error or "BumbleCore inference gateway is not connected.",
            )

        payload: Dict[str, Any] = {
            "prompt": prompt,
            "context": context or None,
            "max_new_tokens": max(1, min(int(max_tokens), 2048)),
            "temperature": float(temperature),
            "top_k": int(top_k),
            "top_p": float(top_p),
            "repetition_penalty": float(repetition_penalty),
            "stream": False,
        }
        if self._active_remote_model:
            payload["model"] = self._active_remote_model
        if stop_sequences:
            payload["stop"] = list(stop_sequences)[:8]

        try:
            with self._client() as client:
                r = client.post(
                    f"{self._base_url}/v1/generate",
                    headers=self._auth_headers(),
                    json=payload,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
                if r.status_code != 200:
                    err_code = "GATEWAY_HTTP_ERROR"
                    try:
                        err_code = r.json().get("error", {}).get("code", err_code)
                    except Exception:
                        pass
                    if r.status_code in (502, 503, 504, 530):
                        self._mark_offline(f"Remote inference node offline (HTTP {r.status_code}).")
                    return GenerationResult(
                        text="",
                        backend_name=self._backend_name,
                        model_id=self.metadata.model_id,
                        neural_used=False,
                        tokens_generated=0,
                        latency_ms=elapsed_ms,
                        warning=f"Remote inference error ({r.status_code}: {err_code})",
                    )

                body = r.json()
                usage = body.get("usage") or {}
                return GenerationResult(
                    text=str(body.get("text") or ""),
                    backend_name=self._backend_name,
                    model_id=str(body.get("model") or self.metadata.model_id),
                    neural_used=True,
                    tokens_generated=int(usage.get("completion_tokens") or 0),
                    latency_ms=float(body.get("latency_ms") or elapsed_ms),
                    metadata={
                        "gateway": True,
                        "inference_node": body.get("node_id"),
                        "checkpoint_sha256": body.get("checkpoint_sha256"),
                        "tokenizer_sha256": body.get("tokenizer_sha256"),
                        "training_status": body.get("training_status"),
                        "finish_reason": body.get("finish_reason"),
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                    },
                )
        except Exception as exc:
            self._mark_offline(f"Gateway connection error ({type(exc).__name__}).")
            return GenerationResult(
                text="",
                backend_name=self._backend_name,
                model_id=self.metadata.model_id,
                neural_used=False,
                tokens_generated=0,
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                warning=f"Gateway connection error ({type(exc).__name__}).",
            )

    def generate_stream(
        self,
        prompt: str,
        context: str = "",
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.92,
        repetition_penalty: float = 1.15,
        stop_sequences: Optional[Sequence[str]] = None,
    ) -> Iterator[Dict[str, Any]]:
        if not self.metadata.is_loaded or not self._base_url:
            yield {
                "delta": "",
                "done": True,
                "finish_reason": "error",
                "error": self._load_error or "BumbleCore inference gateway is not connected.",
            }
            return

        payload: Dict[str, Any] = {
            "prompt": prompt,
            "context": context or None,
            "max_new_tokens": max(1, min(int(max_tokens), 2048)),
            "temperature": float(temperature),
            "top_k": int(top_k),
            "top_p": float(top_p),
            "repetition_penalty": float(repetition_penalty),
            "stream": True,
        }
        if stop_sequences:
            payload["stop"] = list(stop_sequences)[:8]

        with self._client() as client:
            with client.stream(
                "POST",
                f"{self._base_url}/v1/generate",
                headers=self._auth_headers(),
                json=payload,
            ) as resp:
                if resp.status_code != 200:
                    yield {
                        "delta": "",
                        "done": True,
                        "finish_reason": "error",
                        "error": f"Remote inference stream failed with HTTP {resp.status_code}",
                    }
                    return
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    raw = line[6:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        yield json.loads(raw)
                    except Exception:
                        continue

    def embed(self, text: str) -> List[float]:
        return deterministic_hash_embed(text, dim=self.metadata.embedding_dimension)

    def health(self) -> Dict[str, Any]:
        model_info = self._remote_health.get("model") or {}
        return {
            "backend": self._backend_name,
            "model_id": self.metadata.model_id,
            "model_path": "remote-gateway",
            "gateway_configured": bool(self._raw_url and self._api_key),
            "neural_inference_active": bool(self.metadata.is_loaded),
            "inference_node": self._remote_health.get("node_id"),
            "checkpoint_sha256": model_info.get("checkpoint_sha256"),
            "training_status": model_info.get("training_status"),
            "loaded_models": self._remote_health.get("loaded_models") or [],
            "reason_unavailable": None if self.metadata.is_loaded else (self._load_error or "Gateway not connected"),
        }

    def unload_model(self) -> bool:
        self._remote_health = {}
        self.metadata.is_loaded = False
        return True
