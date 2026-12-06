"""
U-UAAE Model-Specific Adapters & Intelligent Resource-Aware Router
(`gajahmada_ai/arbitration/model_adapter.py`).

Implements separate adapters for:
- `GNNMTiny01Adapter` (GNNM-Tiny-01: lightweight, low-RAM, max_seq_len=256)
- `BumbleCore12MAdapter` (BumbleCore-12M: Indonesian/general, max_seq_len=512)
- `BumbleCore300MAdapter` (BumbleCore-300M: primary synthesis, max_seq_len=2048)
- `FutureModelAdapter` (OPTICORE / TITANFORGE / NEUROX / CODESTRIKE)

And `IntelligentModelRouter` supporting single-model, multi-model, parallel
execution with timeouts, lazy loading, idle unloading, and graceful fallback
when 0, 1, 2, or 3 models are installed.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from gajahmada_ai.arbitration.model_registry import ModelSpec, UniversalModelRegistry
from gajahmada_ai.arbitration.schemas import QueryAnalysis, QueryComplexity


class UniversalModelAdapter:
    """Base adapter for any GNNM native model (lazy-loading, checkpoint-safe)."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        generator_fn: Optional[Callable[[str, str, int, float], str]] = None,
        inference_timeout_s: float = 12.0,
    ):
        self.spec = spec
        self._generator_fn = generator_fn
        self.inference_timeout_s = max(1.0, float(inference_timeout_s))
        self._lock = threading.RLock()
        self._runtime: Any = None
        self._load_error: Optional[str] = None

    @property
    def model_id(self) -> str:
        return self.spec.model_id

    @property
    def is_available(self) -> bool:
        return bool(self.spec.available or self._generator_fn is not None)

    def load(self) -> bool:
        """Lazy-load model weights without modifying checkpoints."""
        with self._lock:
            if self._generator_fn is not None:
                self.spec.loaded = True
                self.spec.last_used_ts = time.time()
                return True
            if self._runtime is not None:
                self.spec.loaded = True
                self.spec.last_used_ts = time.time()
                return True
            if not self.spec.available or not self.spec.checkpoint_dir:
                self._load_error = self.spec.unavailable_reason or "MODEL_UNAVAILABLE"
                return False
            try:
                from gajahmada_ai.gnnm.inference import BumbleCoreInferenceRuntime

                ckpt = self.spec.checkpoint_dir
                self._runtime = BumbleCoreInferenceRuntime(checkpoint_dir=ckpt)
                self.spec.loaded = True
                self.spec.last_used_ts = time.time()
                self._load_error = None
                return True
            except Exception as exc:
                self._load_error = f"LOAD_FAILED:{type(exc).__name__}"
                self.spec.loaded = False
                return False

    def unload(self) -> None:
        with self._lock:
            self._runtime = None
            self.spec.loaded = False

    def _effective_limits(self, max_tokens: int) -> Tuple[int, int]:
        """Respect each model's actual max_seq_len and lightweight inference budget."""
        safe_max_tokens = min(max(16, int(max_tokens)), max(32, self.spec.max_seq_len // 2))
        context_char_budget = max(256, self.spec.max_seq_len * 3)
        return safe_max_tokens, context_char_budget

    def generate_raw(
        self,
        prompt: str,
        *,
        context: str = "",
        max_tokens: int = 128,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Execute inference and return raw output + latency/token metadata."""
        t0 = time.perf_counter()
        eff_max_tokens, ctx_budget = self._effective_limits(max_tokens)
        trimmed_ctx = (context or "")[:ctx_budget]

        if not self.load():
            return {
                "ok": False,
                "model_id": self.spec.model_id,
                "model_version": self.spec.model_version,
                "checkpoint_hash": self.spec.checkpoint_hash,
                "text": "",
                "error": self._load_error or "MODEL_LOAD_FAILED",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "generation_metadata": {
                    "tier": self.spec.tier,
                    "max_seq_len": self.spec.max_seq_len,
                    "estimated_parameters": self.spec.estimated_parameters,
                },
            }

        try:
            if self._generator_fn is not None:
                text = self._generator_fn(prompt, trimmed_ctx, eff_max_tokens, temperature)
            else:
                full_prompt = f"{trimmed_ctx}\n\nPertanyaan: {prompt}\nJawaban:" if trimmed_ctx else prompt
                gen_out = self._runtime.generate(
                    full_prompt,
                    max_new_tokens=eff_max_tokens,
                    temperature=temperature,
                )
                text = gen_out.get("text", "") if isinstance(gen_out, dict) else str(gen_out)

            self.spec.last_used_ts = time.time()
            prompt_toks = max(1, len((prompt + " " + trimmed_ctx).split()))
            comp_toks = len((text or "").split())
            return {
                "ok": True,
                "model_id": self.spec.model_id,
                "model_version": self.spec.model_version,
                "checkpoint_hash": self.spec.checkpoint_hash,
                "text": (text or "").strip(),
                "error": None,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "token_usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks,
                },
                "generation_metadata": {
                    "tier": self.spec.tier,
                    "max_seq_len": self.spec.max_seq_len,
                    "max_tokens_applied": eff_max_tokens,
                    "temperature": temperature,
                    "estimated_parameters": self.spec.estimated_parameters,
                    "estimated_ram_mb": self.spec.estimated_ram_mb,
                },
            }
        except Exception as exc:
            return {
                "ok": False,
                "model_id": self.spec.model_id,
                "model_version": self.spec.model_version,
                "checkpoint_hash": self.spec.checkpoint_hash,
                "text": "",
                "error": f"INFERENCE_ERROR:{type(exc).__name__}",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "generation_metadata": {"tier": self.spec.tier},
            }


class GNNMTiny01Adapter(UniversalModelAdapter):
    """Adapter for GNNM-Tiny-01 (low-RAM, fast preliminary candidate, max 64 completion tokens)."""

    def _effective_limits(self, max_tokens: int) -> Tuple[int, int]:
        return min(max(16, int(max_tokens)), 64), 512


class BumbleCore12MAdapter(UniversalModelAdapter):
    """Adapter for GNNM-BumbleCore-12M (lightweight Indonesian/general, max 128 completion tokens)."""

    def _effective_limits(self, max_tokens: int) -> Tuple[int, int]:
        return min(max(16, int(max_tokens)), 128), 1200


class BumbleCore300MAdapter(UniversalModelAdapter):
    """Adapter for GNNM-BumbleCore-300M (primary synthesis, max 512 completion tokens; NO automatic factual priority)."""

    def _effective_limits(self, max_tokens: int) -> Tuple[int, int]:
        return min(max(16, int(max_tokens)), 512), 4096


class FutureModelAdapter(UniversalModelAdapter):
    """Extensible adapter for future families (OPTICORE, TITANFORGE, NEUROX, CODESTRIKE)."""


def build_default_adapters(registry: UniversalModelRegistry) -> Dict[str, UniversalModelAdapter]:
    """Attach canonical adapters for all discovered specs in the registry."""
    adapters: Dict[str, UniversalModelAdapter] = {}
    for spec in registry.list_specs():
        existing = registry.get_adapter(spec.model_id)
        if existing is not None:
            adapters[spec.model_id] = existing
            continue
        if spec.model_id == "gnnm-01-tiny":
            adapter: UniversalModelAdapter = GNNMTiny01Adapter(spec)
        elif spec.model_id == "gnnm-01-12m":
            adapter = BumbleCore12MAdapter(spec)
        elif spec.model_id == "bumblecore-300m":
            adapter = BumbleCore300MAdapter(spec)
        else:
            adapter = FutureModelAdapter(spec)
        registry.register_adapter(spec.model_id, adapter)
        adapters[spec.model_id] = adapter
    return adapters


class IntelligentModelRouter:
    """
    Resource-aware router choosing 1..N available models by query complexity,
    intent, context length, hardware budget, latency budget, and availability.
    """

    def __init__(
        self,
        registry: UniversalModelRegistry,
        *,
        max_parallel_workers: int = 3,
        max_ram_budget_mb: int = 2048,
        enable_parallel: bool = True,
    ):
        self.registry = registry
        self.max_parallel_workers = max(1, int(max_parallel_workers))
        self.max_ram_budget_mb = max(64, int(max_ram_budget_mb))
        self.enable_parallel = bool(enable_parallel)
        build_default_adapters(self.registry)

    def select_models(
        self,
        analysis: QueryAnalysis,
        *,
        requested_model: Optional[str] = None,
        multi_model: bool = False,
        latency_budget_ms: Optional[float] = None,
        ram_budget_mb: Optional[int] = None,
    ) -> List[str]:
        """Select available models respecting hardware/latency budgets and graceful fallback."""
        budget_mb = ram_budget_mb if ram_budget_mb is not None else self.max_ram_budget_mb
        avail_specs = [
            s for s in self.registry.list_specs()
            if (s.available or (self.registry.get_adapter(s.model_id) is not None and self.registry.get_adapter(s.model_id).is_available))
            and s.estimated_ram_mb <= budget_mb
        ]
        avail_ids = [s.model_id for s in avail_specs]
        if not avail_ids:
            return []

        if requested_model and requested_model not in ("auto", "symbolic-rules"):
            if requested_model in avail_ids:
                return [requested_model]
            # Fallback to closest available model when requested model is unavailable
            return [avail_ids[-1]]

        # Tight latency budget -> prefer lightest available model
        if latency_budget_ms is not None and latency_budget_ms <= 250.0:
            if "gnnm-01-tiny" in avail_ids:
                return ["gnnm-01-tiny"]
            return [avail_ids[0]]

        # Preference order by query complexity (never requiring all 3 models!)
        if analysis.complexity == QueryComplexity.SIMPLE:
            pref = ["gnnm-01-tiny", "gnnm-01-12m", "bumblecore-300m"]
        elif analysis.complexity in (QueryComplexity.MODERATE, QueryComplexity.CURRENT_EVENT):
            pref = ["gnnm-01-12m", "bumblecore-300m", "gnnm-01-tiny"]
        else:
            pref = ["bumblecore-300m", "gnnm-01-12m", "gnnm-01-tiny"]

        ordered = [m for m in pref if m in avail_ids] + [m for m in avail_ids if m not in pref]
        if multi_model and len(ordered) > 1:
            return ordered[: self.max_parallel_workers]
        return [ordered[0]]

    def generate_candidates_raw(
        self,
        prompt: str,
        analysis: QueryAnalysis,
        *,
        context: str = "",
        requested_model: Optional[str] = None,
        multi_model: bool = False,
        max_tokens: int = 128,
        temperature: float = 0.2,
        timeout_s: float = 10.0,
        latency_budget_ms: Optional[float] = None,
        ram_budget_mb: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Execute selected model adapter(s) with timeout isolation & parallel support."""
        selected = self.select_models(
            analysis,
            requested_model=requested_model,
            multi_model=multi_model,
            latency_budget_ms=latency_budget_ms,
            ram_budget_mb=ram_budget_mb,
        )
        if not selected:
            return []

        def _run_one(mid: str) -> Dict[str, Any]:
            adapter = self.registry.get_adapter(mid)
            if adapter is None:
                return {"ok": False, "model_id": mid, "text": "", "error": "ADAPTER_NOT_REGISTERED"}
            return adapter.generate_raw(
                prompt,
                context=context,
                max_tokens=max_tokens,
                temperature=temperature,
            )

        if len(selected) == 1 or not self.enable_parallel:
            return [_run_one(mid) for mid in selected]

        results: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=min(len(selected), self.max_parallel_workers)) as pool:
            futures = {pool.submit(_run_one, mid): mid for mid in selected}
            for fut, mid in futures.items():
                try:
                    results.append(fut.result(timeout=timeout_s))
                except FuturesTimeoutError:
                    results.append({
                        "ok": False,
                        "model_id": mid,
                        "model_version": "unknown",
                        "checkpoint_hash": "timeout",
                        "text": "",
                        "error": "INFERENCE_TIMEOUT",
                        "latency_ms": round(timeout_s * 1000.0, 2),
                        "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        "generation_metadata": {},
                    })
                except Exception as exc:
                    results.append({
                        "ok": False,
                        "model_id": mid,
                        "model_version": "unknown",
                        "checkpoint_hash": "error",
                        "text": "",
                        "error": f"EXECUTION_ERROR:{type(exc).__name__}",
                        "latency_ms": 0.0,
                        "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        "generation_metadata": {},
                    })
        return results
