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

    def __init__(
        self,
        storage: DeveloperStorage,
        *,
        runtime_ctx_getter: Optional[Callable[[], Dict[str, Any]]] = None,
        bumblecore_adapter: Optional[Any] = None,
    ):
        self.storage = storage
        self._runtime_ctx_getter = runtime_ctx_getter
        self._bumblecore_adapter = bumblecore_adapter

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

        if self._bumblecore_adapter is not None:
            try:
                adapter_health = self._bumblecore_adapter.health_report()
                if adapter_health.get("ready"):
                    primary_ready = True
                    if adapter_health.get("runtime_mode") == "local_native":
                        tokenizer_available = True
                        streaming_supported = True
            except Exception:
                adapter_health = None

        router = getattr(engine, "router", None) if engine is not None else None
        if router is not None:
            for name, backend in getattr(router, "backends", {}).items():
                if name not in ("gajahmada-native", "bumblecore-gateway", "bumblecore-300m-gateway"):
                    continue
                try:
                    available = bool(backend.is_available())
                except Exception:
                    available = False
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
        }

    def list_models(self, *, include_disabled: bool = False) -> List[Dict[str, Any]]:
        probe = self.probe_inference_runtime()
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
            runtime_available = bool(probe["inference_ready"] and rd["status"] in ("ACTIVE", "BETA"))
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
                "api_available": runtime_available,
                "availability_status": "AVAILABLE" if runtime_available else "RUNTIME_OFFLINE",
                "pricing": {
                    "input_per_1k_tokens_minor": int(rd["input_price_per_1k_minor"]),
                    "output_per_1k_tokens_minor": int(rd["output_price_per_1k_minor"]),
                    "currency": rd["currency"],
                },
                "min_plan_tier": rd["min_plan_tier"],
                "documentation_url": rd.get("documentation_url") or "/documentation",
                "metadata": json.loads(rd.get("metadata_json") or "{}"),
                "created_at": rd["created_at"],
                "updated_at": rd["updated_at"],
            })
        return models

    def get_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        clean = (model_id or "").strip().lower()
        for m in self.list_models(include_disabled=True):
            if m["model_id"].lower() == clean or m["canonical_name"].lower() == clean:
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
