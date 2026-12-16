"""
Dynamic Model Catalog & Honest Runtime Availability Probe for GajahMada Developer Platform.

Never claims a model is available for inference unless an authorized runtime (remote BumbleCore
gateway, authorized GUNE inference node, or local native runtime outside Vercel) is actually ready.
"""
from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Optional

from gajahmada_ai.developer.storage import DeveloperStorage
from gajahmada_ai.enrollment.storage import utc_now_iso


class ModelCatalogService:
    """Manages API-accessible GNNM models and checks live inference runtime readiness."""

    _MODEL_ALIASES: Dict[str, str] = {
        "gnnm-bumblecore-300m": "gnnm-bumblecore-300m",
        "bumblecore-300m": "gnnm-bumblecore-300m",
        "gnnm-bumblecore-12m": "gnnm-bumblecore-12m",
        "bumblecore-12m": "gnnm-bumblecore-12m",
        "bumblecore-12m-gk-v1.1": "gnnm-bumblecore-12m",
        "gnnm-01-12m": "gnnm-bumblecore-12m",
        "gnnm-bumblecore-20m": "gnnm-bumblecore-20m",
        "gnnm-tiny-01-gk-v1.0-20m": "gnnm-bumblecore-20m",
        "gnnm-tiny-01-gk-v1.0": "gnnm-bumblecore-20m",
        "gnnm-01-tiny": "gnnm-bumblecore-20m",
        "gnnm-tiny-01": "gnnm-bumblecore-20m",
        "bumblecore-20m": "gnnm-bumblecore-20m",
        "gnnm-opticore-1b": "gnnm-opticore-1b",
        "opticore-1b": "gnnm-opticore-1b",
        "gnnm-04-1b": "gnnm-opticore-1b",
    }

    def __init__(
        self,
        storage: DeveloperStorage,
        *,
        runtime_ctx_getter: Optional[Callable[[], Dict[str, Any]]] = None,
        bumblecore_adapter: Optional[Any] = None,
        bumblecore_adapter_12m: Optional[Any] = None,
        bumblecore_adapter_20m: Optional[Any] = None,
        hf_intelligence: Optional[Any] = None,
    ):
        self.storage = storage
        self._runtime_ctx_getter = runtime_ctx_getter
        self._bumblecore_adapter = bumblecore_adapter
        self._bumblecore_adapter_12m = bumblecore_adapter_12m
        self._bumblecore_adapter_20m = bumblecore_adapter_20m
        self._hf_intelligence = hf_intelligence

    def probe_inference_runtime(self) -> Dict[str, Any]:
        """Inspect actual BumbleCore inference backends without exposing secrets or internal URLs."""
        ctx = self._runtime_ctx_getter() if self._runtime_ctx_getter else {}
        engine = ctx.get("engine")
        gune = ctx.get("gune_service")
        is_vercel = os.environ.get("VERCEL", "").strip() == "1"

        active_backends: List[Dict[str, Any]] = []
        primary_ready = False
        streaming_supported = False
        tokenizer_available = False
        adapter_health: Optional[Dict[str, Any]] = None
        adapters_health: Dict[str, Optional[Dict[str, Any]]] = {}

        def _probe_adapter(label: str, adapter_obj: Optional[Any]) -> Optional[Dict[str, Any]]:
            nonlocal primary_ready, streaming_supported, tokenizer_available
            if adapter_obj is None:
                return None
            try:
                h = adapter_obj.health_report()
                adapters_health[label] = h
                if h.get("ready"):
                    primary_ready = True
                    if h.get("runtime_mode") == "local_native":
                        tokenizer_available = True
                        streaming_supported = True
                return h
            except Exception:
                return None

        adapter_health = _probe_adapter("gnnm-bumblecore-300m", self._bumblecore_adapter)
        _probe_adapter("gnnm-bumblecore-12m", self._bumblecore_adapter_12m)
        _probe_adapter("gnnm-bumblecore-20m", self._bumblecore_adapter_20m)

        backend_avail_map: Dict[str, bool] = {}
        router = getattr(engine, "router", None) if engine is not None else None
        if router is not None:
            for name, backend in getattr(router, "backends", {}).items():
                if name not in ("gajahmada-native", "bumblecore-gateway", "bumblecore-300m-gateway", "opticore-1b-gateway"):
                    continue
                try:
                    available = bool(backend.is_available())
                except Exception:
                    available = False
                backend_avail_map[name] = available
                if available:
                    primary_ready = True
                    if hasattr(backend, "generate_stream"):
                        streaming_supported = True
                    if name == "gajahmada-native" and getattr(backend, "runtime", None) is not None:
                        tokenizer_available = True
                active_backends.append({
                    "backend_id": name,
                    "kind": "remote_gateway" if "gateway" in name else "local_native",
                    "available": available,
                })

        ready_300m = bool(
            (adapter_health and adapter_health.get("ready"))
            or backend_avail_map.get("bumblecore-300m-gateway")
            or backend_avail_map.get("gajahmada-native")
        )
        h12 = adapters_health.get("gnnm-bumblecore-12m")
        ready_12m = bool(
            (h12 and h12.get("ready"))
            or backend_avail_map.get("bumblecore-gateway")
            or (self._bumblecore_adapter_12m is None and backend_avail_map.get("gajahmada-native"))
        )
        h20 = adapters_health.get("gnnm-bumblecore-20m")
        ready_20m = bool(h20 and h20.get("ready"))
        ready_opticore_1b = bool(backend_avail_map.get("opticore-1b-gateway"))
        per_model_ready = {
            "gnnm-bumblecore-300m": ready_300m,
            "gnnm-bumblecore-12m": ready_12m,
            "gnnm-bumblecore-20m": ready_20m,
            "gnnm-opticore-1b": ready_opticore_1b,
        }

        # Check authorized GUNE nodes with verified inference capability
        authorized_inference_nodes = 0
        if gune is not None:
            try:
                nodes = gune.list_enrollments(state="ACTIVE")
                for n in nodes:
                    caps = n.get("authorized_capabilities") or {}
                    if isinstance(caps, dict) and caps.get("inference"):
                        authorized_inference_nodes += 1
            except Exception:
                pass

        return {
            "inference_ready": primary_ready,
            "runtime_mode": "vercel_control_plane" if is_vercel else "hybrid_control_plane",
            "streaming_supported": streaming_supported,
            "tokenizer_available": tokenizer_available,
            "backends": active_backends,
            "authorized_inference_nodes": authorized_inference_nodes,
            "bumblecore_adapter": adapter_health,
            "adapters": adapters_health,
            "per_model_ready": per_model_ready,
        }

    def list_models(self, *, include_disabled: bool = False) -> List[Dict[str, Any]]:
        probe = self.probe_inference_runtime()
        per_model = probe.get("per_model_ready") or {}
        with self.storage.read_conn() as conn:
            if include_disabled:
                rows = conn.execute(
                    "SELECT * FROM developer_catalog_models ORDER BY created_at ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM developer_catalog_models WHERE status != 'DISABLED' ORDER BY created_at ASC"
                ).fetchall()

        models: List[Dict[str, Any]] = []
        for r in rows:
            rd = dict(r)
            mid = str(rd["model_id"]).lower()
            dep = self._hf_intelligence.get_deployment_record(mid) if self._hf_intelligence is not None else None
            if dep is not None and not dep.get("is_enabled"):
                model_ready = False
            elif mid in per_model:
                model_ready = per_model[mid]
                if not model_ready and dep is not None and dep.get("endpoint_url") and self._hf_intelligence is not None:
                    dyn = self._hf_intelligence.get_adapter_for_model(mid)
                    model_ready = bool(dyn is not None and dyn.is_ready())
            else:
                # Newly registered models from HF Registry must NEVER inherit 300M/global readiness;
                # they become ready ONLY via their own independent deployment record.
                if dep is not None and dep.get("endpoint_url") and self._hf_intelligence is not None:
                    dyn = self._hf_intelligence.get_adapter_for_model(mid)
                    model_ready = bool(dyn is not None and dyn.is_ready())
                else:
                    model_ready = False
            runtime_available = bool(model_ready and rd["status"] in ("ACTIVE", "BETA"))
            meta_dict = json.loads(rd.get("metadata_json") or "{}")
            lifecycle_state = "Online" if runtime_available else ("Offline" if rd["status"] in ("ACTIVE", "BETA") else "Registered")
            models.append({
                "id": rd["model_id"],
                "model_id": rd["model_id"],
                "object": "model",
                "display_name": rd["display_name"],
                "family": rd["family"],
                "canonical_name": rd["canonical_name"],
                "hf_repo": rd.get("hf_repo"),
                "owned_by": "gajahmada-ai",
                "context_length": int(rd["context_length"]),
                "max_output_tokens": int(rd["max_output_tokens"]),
                "supports_streaming": bool(rd["supports_streaming"] and probe["streaming_supported"]),
                "input_modalities": json.loads(rd.get("input_modalities_json") or '["text"]'),
                "output_modalities": json.loads(rd.get("output_modalities_json") or '["text"]'),
                "status": rd["status"],
                "lifecycle_state": lifecycle_state,
                "production_approved": bool(meta_dict.get("production_approved", False)),
                "api_available": runtime_available,
                "availability_status": "AVAILABLE" if runtime_available else "RUNTIME_OFFLINE",
                "pricing": {
                    "input_per_1k_tokens_minor": int(rd["input_price_per_1k_minor"]),
                    "output_per_1k_tokens_minor": int(rd["output_price_per_1k_minor"]),
                    "currency": rd["currency"],
                },
                "min_plan_tier": rd["min_plan_tier"],
                "documentation_url": rd.get("documentation_url") or "/documentation",
                "metadata": meta_dict,
                "created_at": rd["created_at"],
                "updated_at": rd["updated_at"],
            })
        return models

    def get_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        clean = (model_id or "").strip().lower()
        alias_target = self._MODEL_ALIASES.get(clean, clean)
        for m in self.list_models(include_disabled=True):
            mid = m["model_id"].lower()
            cname = m["canonical_name"].lower()
            if mid in (clean, alias_target) or cname in (clean, alias_target):
                return m
        return None

    def upsert_model(self, payload: Dict[str, Any], *, actor_id: str, actor_role: str = "admin") -> Dict[str, Any]:
        model_id = str(payload.get("model_id") or "").strip().lower()
        if not model_id:
            raise ValueError("model_id wajib diisi.")
        now = utc_now_iso()
        with self.storage.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM developer_catalog_models WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            if existing:
                old = dict(existing)
                conn.execute(
                    """
                    UPDATE developer_catalog_models
                    SET display_name = ?, context_length = ?, max_output_tokens = ?,
                        supports_streaming = ?, status = ?, input_price_per_1k_minor = ?,
                        output_price_per_1k_minor = ?, currency = ?, min_plan_tier = ?,
                        updated_at = ?
                    WHERE model_id = ?
                    """,
                    (
                        str(payload.get("display_name") or old["display_name"]),
                        int(payload.get("context_length", old["context_length"])),
                        int(payload.get("max_output_tokens", old["max_output_tokens"])),
                        1 if payload.get("supports_streaming", bool(old["supports_streaming"])) else 0,
                        str(payload.get("status") or old["status"]).upper(),
                        int(payload.get("input_price_per_1k_minor", old["input_price_per_1k_minor"])),
                        int(payload.get("output_price_per_1k_minor", old["output_price_per_1k_minor"])),
                        str(payload.get("currency") or old["currency"]).upper(),
                        str(payload.get("min_plan_tier") or old["min_plan_tier"]).upper(),
                        now,
                        model_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO developer_catalog_models (
                        model_id, display_name, family, canonical_name, hf_repo,
                        context_length, max_output_tokens, supports_streaming,
                        input_modalities_json, output_modalities_json, status,
                        input_price_per_1k_minor, output_price_per_1k_minor, currency,
                        min_plan_tier, documentation_url, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        model_id,
                        str(payload.get("display_name") or model_id),
                        str(payload.get("family") or "GNNM").upper(),
                        str(payload.get("canonical_name") or model_id),
                        payload.get("hf_repo"),
                        int(payload.get("context_length") or 2048),
                        int(payload.get("max_output_tokens") or 1024),
                        1 if payload.get("supports_streaming", True) else 0,
                        json.dumps(list(payload.get("input_modalities") or ["text"])),
                        json.dumps(list(payload.get("output_modalities") or ["text"])),
                        str(payload.get("status") or "ACTIVE").upper(),
                        int(payload.get("input_price_per_1k_minor") or 0),
                        int(payload.get("output_price_per_1k_minor") or 0),
                        str(payload.get("currency") or "IDR").upper(),
                        str(payload.get("min_plan_tier") or "FREE").upper(),
                        str(payload.get("documentation_url") or "/documentation"),
                        json.dumps(dict(payload.get("metadata") or {})),
                        now,
                        now,
                    ),
                )
            conn.execute(
                """
                INSERT INTO developer_admin_audit_logs (
                    audit_id, actor_id, actor_role, action, target_type, target_id, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"aud_{os.urandom(8).hex()}",
                    actor_id,
                    actor_role,
                    "model.upsert",
                    "catalog_model",
                    model_id,
                    json.dumps(payload),
                    now,
                ),
            )
        return self.get_model(model_id) or {}
