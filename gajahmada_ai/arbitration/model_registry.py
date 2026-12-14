"""
U-UAAE Universal Model Registry (`gajahmada_ai/arbitration/model_registry.py`).

Discovers and manages all native GNNM models:
- GNNM-Tiny-01 (`gnnm-01-tiny`, ~984K params, max_seq_len=256)
- GNNM-BumbleCore-12M (`gnnm-01-12m`, ~11.24M params, max_seq_len=512)
- GNNM-BumbleCore-300M (`bumblecore-300m`, ~303.35M params, max_seq_len=2048)
And supports future models (OPTICORE, TITANFORGE, NEUROX, CODESTRIKE)
without requiring architectural redesign.

Supports resource-aware execution:
- Scenario A: Only GNNM-Tiny-01 available
- Scenario B: GNNM-Tiny-01 + BumbleCore-12M available
- Scenario C: All three models available
- Scenario D: No native model available (knowledge retrieval services remain operational)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.util
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

from gajahmada_ai.arbitration.provenance import compute_checkpoint_hash


@dataclass
class ModelSpec:
    model_id: str
    canonical_name: str
    family: str
    tier: str  # TINY | SMALL | PRIMARY | FUTURE
    model_version: str
    checkpoint_dir: Optional[str] = None
    checkpoint_hash: str = "unavailable-checkpoint"
    estimated_parameters: int = 0
    max_seq_len: int = 256
    vocab_size: int = 1024
    estimated_ram_mb: int = 64
    supports_cpu: bool = True
    supports_gpu: bool = True
    available: bool = False
    loaded: bool = False
    last_used_ts: float = 0.0
    unavailable_reason: Optional[str] = None
    capabilities: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Canonical directory discovery mapping (actual repository paths verified in Phase 1)
_CANONICAL_MODEL_CANDIDATES: List[Dict[str, Any]] = [
    {
        "model_id": "gnnm-01-tiny",
        "canonical_name": "GNNM-Tiny-01",
        "family": "GNNM",
        "tier": "TINY",
        "dir_names": ("gnnm-01-tiny", "gnnm-tiny-01"),
        "default_params": 984_192,
        "default_seq_len": 256,
        "default_ram_mb": 48,
        "capabilities": ["classification", "intent", "simple_qa", "fast_candidate"],
    },
    {
        "model_id": "gnnm-01-12m",
        "canonical_name": "GNNM-BumbleCore-12M",
        "family": "BUMBLECORE",
        "tier": "SMALL",
        "dir_names": ("gnnm-01-12m", "bumblecore-12m"),
        "default_params": 11_243_520,
        "default_seq_len": 512,
        "default_ram_mb": 180,
        "capabilities": ["indonesian_basic", "general_qa", "instruction", "basic_reasoning"],
    },
    {
        "model_id": "bumblecore-300m",
        "canonical_name": "GNNM-BumbleCore-300M",
        "family": "BUMBLECORE",
        "tier": "PRIMARY",
        "dir_names": ("bumblecore-300m", "bumblecore-300m-card-sync", "gnnm-bumblecore-300m"),
        "default_params": 303_350_784,
        "default_seq_len": 2048,
        "default_ram_mb": 1400,
        "capabilities": ["multi_step_reasoning", "context_synthesis", "structured_answer", "knowledge_integration"],
    },
    {
        "model_id": "opticore-1b",
        "canonical_name": "GNNM-OptiCore-1B",
        "family": "OPTICORE",
        "tier": "PRIMARY",
        "dir_names": ("opticore-1b", "opticore-1b-init", "gnnm-opticore-1b"),
        "default_params": 1_057_581_056,
        "default_seq_len": 4096,
        "default_ram_mb": 2200,
        "capabilities": ["multi_step_reasoning", "context_synthesis", "structured_answer", "knowledge_integration", "rust_runtime"],
    },
]

_FUTURE_MODEL_FAMILIES = ("OPTICORE", "TITANFORGE", "NEUROX", "CODESTRIKE")


class UniversalModelRegistry:
    """Thread-safe registry for all GNNM native models & extensible future architectures."""

    def __init__(
        self,
        models_dir: str = "./models",
        *,
        idle_unload_seconds: float = 300.0,
        auto_discover: bool = True,
    ):
        self.models_dir = os.path.abspath(models_dir)
        self.idle_unload_seconds = max(30.0, float(idle_unload_seconds))
        self._lock = threading.RLock()
        self._specs: Dict[str, ModelSpec] = {}
        self._adapters: Dict[str, Any] = {}
        if auto_discover:
            self.discover_local_models()

    @staticmethod
    def _is_vercel() -> bool:
        return os.environ.get("VERCEL", "").strip() == "1"

    @staticmethod
    def _torch_available() -> bool:
        return importlib.util.find_spec("torch") is not None

    def discover_local_models(self) -> Dict[str, ModelSpec]:
        """Inspect `models_dir` and register actual checkpoint specs without modifying weights."""
        is_vercel = self._is_vercel()
        with self._lock:
            for meta in _CANONICAL_MODEL_CANDIDATES:
                found_dir: Optional[str] = None
                for dname in meta["dir_names"]:
                    cand = os.path.join(self.models_dir, dname)
                    if os.path.isdir(cand) and (
                        os.path.isfile(os.path.join(cand, "model.pt"))
                        or os.path.isfile(os.path.join(cand, "model.safetensors"))
                    ):
                        found_dir = cand
                        break

                cfg_data: Dict[str, Any] = {}
                if found_dir and os.path.isfile(os.path.join(found_dir, "config.json")):
                    try:
                        with open(os.path.join(found_dir, "config.json"), "r", encoding="utf-8") as f:
                            cfg_data = json.load(f)
                    except Exception:
                        cfg_data = {}

                if found_dir and not is_vercel:
                    avail = True
                    reason = None
                    ckpt_hash = compute_checkpoint_hash(found_dir)
                elif is_vercel:
                    avail = False
                    reason = "LOCAL_INFERENCE_DISABLED_ON_VERCEL_FREE"
                    ckpt_hash = "vercel-control-plane"
                else:
                    avail = False
                    reason = "CHECKPOINT_NOT_INSTALLED"
                    ckpt_hash = "unavailable-checkpoint"

                spec = ModelSpec(
                    model_id=meta["model_id"],
                    canonical_name=str(cfg_data.get("name") or meta["canonical_name"]),
                    family=str(cfg_data.get("family") or meta["family"]),
                    tier=meta["tier"],
                    model_version=str(cfg_data.get("lifecycle_status") or "2.8.4"),
                    checkpoint_dir=found_dir,
                    checkpoint_hash=ckpt_hash,
                    estimated_parameters=int(cfg_data.get("estimated_parameters") or meta["default_params"]),
                    max_seq_len=int(cfg_data.get("max_seq_len") or meta["default_seq_len"]),
                    vocab_size=int(cfg_data.get("vocab_size") or 1024),
                    estimated_ram_mb=meta["default_ram_mb"],
                    available=avail,
                    unavailable_reason=reason,
                    capabilities=list(meta["capabilities"]),
                )
                self._specs[spec.model_id] = spec
            return dict(self._specs)

    def register_model(self, spec: ModelSpec, adapter: Optional[Any] = None) -> None:
        with self._lock:
            self._specs[spec.model_id] = spec
            if adapter is not None:
                self._adapters[spec.model_id] = adapter

    def register_adapter(self, model_id: str, adapter: Any) -> None:
        with self._lock:
            self._adapters[model_id] = adapter

    def get_spec(self, model_id: str) -> Optional[ModelSpec]:
        with self._lock:
            return self._specs.get(model_id)

    def get_adapter(self, model_id: str) -> Optional[Any]:
        with self._lock:
            return self._adapters.get(model_id)

    def list_specs(self, *, available_only: bool = False) -> List[ModelSpec]:
        with self._lock:
            specs = list(self._specs.values())
            if available_only:
                return [s for s in specs if s.available]
            return specs

    def deployment_scenario(self) -> str:
        """Report honest active deployment scenario (A / B / C / D)."""
        avail_ids = {s.model_id for s in self.list_specs(available_only=True)}
        if {"gnnm-01-tiny", "gnnm-01-12m", "bumblecore-300m"}.issubset(avail_ids):
            return "SCENARIO_C_ALL_THREE_MODELS"
        if {"gnnm-01-tiny", "gnnm-01-12m"}.issubset(avail_ids):
            return "SCENARIO_B_TINY_AND_12M"
        if "gnnm-01-tiny" in avail_ids:
            return "SCENARIO_A_TINY_ONLY"
        if avail_ids:
            return f"SCENARIO_PARTIAL_{'_'.join(sorted(avail_ids)).upper()}"
        return "SCENARIO_D_RETRIEVAL_ONLY_NO_NATIVE_MODEL"

    def unload_idle_models(self, now: Optional[float] = None) -> List[str]:
        """Unload idle adapters to conserve RAM/VRAM."""
        ts = now if now is not None else time.time()
        unloaded: List[str] = []
        with self._lock:
            for mid, spec in self._specs.items():
                if spec.loaded and spec.last_used_ts and (ts - spec.last_used_ts) >= self.idle_unload_seconds:
                    adapter = self._adapters.get(mid)
                    if adapter is not None and hasattr(adapter, "unload"):
                        adapter.unload()
                    spec.loaded = False
                    unloaded.append(mid)
        return unloaded

    def supported_future_families(self) -> List[str]:
        return list(_FUTURE_MODEL_FAMILIES)
