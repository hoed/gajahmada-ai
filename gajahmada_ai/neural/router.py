import os
from typing import Any, Dict, List, Optional

from gajahmada_ai.neural.gateway_backend import RemoteBumbleCoreGatewayBackend
from gajahmada_ai.neural.interfaces import GenerationResult, InferenceBackend
from gajahmada_ai.neural.llama_backend import LlamaCppBackend
from gajahmada_ai.neural.model_registry import ModelRegistry
from gajahmada_ai.neural.onnx_backend import OnnxBackend
from gajahmada_ai.neural.pytorch_backend import PyTorchNativeBackend


class ModelRouter:
    """
    Task-based neural model router and honest capability reporter.
    Prioritizes native BumbleCore locally and the 300M gateway on Vercel ahead of
    optional legacy backends (`llama.cpp`, `onnx`).
    When no neural weights or gateway are active, explicitly reports `neural_inference_active: False`.
    """

    def __init__(
        self,
        gguf_model_path: str = "./models/llama-2-7b-chat.Q4_K_M.gguf",
        onnx_model_path: str = "./models/gajahmada.onnx",
        native_model_path: str = "./models/gajahmada_native.gmweights.json",
        context_window: int = 2048,
        inference_gateway_url: Optional[str] = None,
        inference_gateway_key: Optional[str] = None,
        gateway_transport: Optional[Any] = None,
    ):
        self.registry = ModelRegistry()
        self.native_backend = PyTorchNativeBackend(model_path=native_model_path, context_window=context_window)
        self.gateway_backend = RemoteBumbleCoreGatewayBackend(
            inference_url=inference_gateway_url,
            inference_key=inference_gateway_key,
            transport=gateway_transport,
        )
        self.gateway_300m_backend = RemoteBumbleCoreGatewayBackend(
            timeout_sec=45.0,
            transport=gateway_transport,
            url_env_var="GAJAHMADA_INFERENCE_URL_300M",
            key_env_var="GAJAHMADA_INFERENCE_KEY_300M",
            fallback_key_env_var="GAJAHMADA_INFERENCE_KEY",
            backend_name="bumblecore-300m-gateway",
        )
        self.gateway_opticore_1b_backend = RemoteBumbleCoreGatewayBackend(
            timeout_sec=60.0,
            transport=gateway_transport,
            url_env_var="GAJAHMADA_INFERENCE_URL_OPTICORE_1B",
            key_env_var="GAJAHMADA_INFERENCE_KEY_OPTICORE_1B",
            fallback_key_env_var="GAJAHMADA_INFERENCE_KEY",
            backend_name="opticore-1b-gateway",
        )
        self.llama_backend = LlamaCppBackend(model_path=gguf_model_path, context_window=context_window)
        self.onnx_backend = OnnxBackend(model_path=onnx_model_path, context_window=context_window)

        self.registry.register_backend("gajahmada-native", self.native_backend, set_active=True)
        self.registry.register_backend("bumblecore-gateway", self.gateway_backend)
        self.registry.register_backend("bumblecore-300m-gateway", self.gateway_300m_backend)
        self.registry.register_backend("opticore-1b-gateway", self.gateway_opticore_1b_backend)
        self.registry.register_backend("llama.cpp", self.llama_backend)
        self.registry.register_backend("onnx", self.onnx_backend)

    def _allow_external_or_gguf(self) -> bool:
        mode = os.environ.get("GAJAHMADA_INFERENCE_MODE", "").strip().upper()
        disabled_flag = os.environ.get("GAJAHMADA_EXTERNAL_PROVIDER_DISABLED", "").strip() == "1"
        if disabled_flag or mode in ("NATIVE_ONLY", "EXTERNAL_PROVIDER_DISABLED"):
            return False
        return True

    def load_available_models(self) -> Dict[str, bool]:
        is_vercel = os.environ.get("VERCEL", "").strip() == "1"
        results: Dict[str, bool] = {
            "bumblecore-gateway": self.gateway_backend.load_model(),
            "bumblecore-300m-gateway": self.gateway_300m_backend.load_model() if os.environ.get("GAJAHMADA_INFERENCE_URL_300M", "").strip() else False,
            "opticore-1b-gateway": self.gateway_opticore_1b_backend.load_model() if os.environ.get("GAJAHMADA_INFERENCE_URL_OPTICORE_1B", "").strip() else False,
            "gajahmada-native": False if is_vercel else self.native_backend.load_model(),
            "llama.cpp": False,
            "onnx": False,
        }
        if not is_vercel and self._allow_external_or_gguf():
            results["llama.cpp"] = self.llama_backend.load_model()
            results["onnx"] = self.onnx_backend.load_model()

        # Prefer the 300M gateway on Vercel, with the 12M gateway as fallback.
        priority = (
            ("bumblecore-300m-gateway", "bumblecore-gateway")
            if is_vercel
            else ("gajahmada-native", "bumblecore-gateway", "bumblecore-300m-gateway", "onnx", "llama.cpp")
        )
        for name in priority:
            if results.get(name):
                self.registry.set_active_backend(name)
                break
        return results

    def get_active_neural_backend(self, preferred_backend: Optional[str] = None) -> Optional[InferenceBackend]:
        is_vercel = os.environ.get("VERCEL", "").strip() == "1"
        allow_legacy = self._allow_external_or_gguf()
        allowed_names = (
            ("bumblecore-300m-gateway", "bumblecore-gateway", "opticore-1b-gateway")
            if is_vercel
            else (("gajahmada-native", "bumblecore-gateway", "bumblecore-300m-gateway", "opticore-1b-gateway", "onnx", "llama.cpp") if allow_legacy else ("gajahmada-native", "bumblecore-gateway", "bumblecore-300m-gateway", "opticore-1b-gateway"))
        )
        if preferred_backend and preferred_backend in allowed_names:
            pref = self.registry.get_backend(preferred_backend)
            if pref:
                if preferred_backend in ("bumblecore-gateway", "bumblecore-300m-gateway", "opticore-1b-gateway") and not pref.health().get("neural_inference_active"):
                    maybe_reconnect = getattr(pref, "maybe_reconnect", None)
                    if callable(maybe_reconnect):
                        maybe_reconnect()
                if pref.health().get("neural_inference_active"):
                    return pref
        primary = self.registry.get_backend()
        if primary and primary.metadata.backend_type in allowed_names and primary.health().get("neural_inference_active"):
            return primary
        for name in allowed_names:
            b = self.registry.get_backend(name)
            if not b:
                continue
            if name in ("bumblecore-gateway", "bumblecore-300m-gateway", "opticore-1b-gateway") and not b.health().get("neural_inference_active"):
                maybe_reconnect = getattr(b, "maybe_reconnect", None)
                if callable(maybe_reconnect):
                    maybe_reconnect()
            if b.health().get("neural_inference_active"):
                return b
        return None

    def route_generation(
        self,
        prompt: str,
        context: str = "",
        task_type: str = "general",
        max_tokens: int = 256,
        temperature: float = 0.7,
        preferred_backend: Optional[str] = None,
    ) -> GenerationResult:
        backend = self.get_active_neural_backend(preferred_backend=preferred_backend)
        if backend is not None:
            return backend.generate(
                prompt=prompt,
                context=context,
                max_tokens=max_tokens,
                temperature=temperature,
            )

        primary = (self.registry.get_backend(preferred_backend) if preferred_backend else None) or self.registry.get_backend() or self.native_backend
        return primary.generate(
            prompt=prompt,
            context=context,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def _discover_selectable_artifacts(self, models_dir: str = "./models") -> Dict[str, Dict[str, Any]]:
        """Discover local GNNM checkpoint directories and GGUF files safely inside `models_dir`."""
        discovered: Dict[str, Dict[str, Any]] = {}
        root_real = os.path.realpath(os.path.abspath(models_dir))
        if not os.path.isdir(root_real):
            return discovered
        for entry in sorted(os.listdir(root_real)):
            full = os.path.realpath(os.path.join(root_real, entry))
            if not full.startswith(root_real + os.sep):
                continue
            if os.path.isdir(full):
                has_weights = (
                    os.path.isfile(os.path.join(full, "model.pt"))
                    or os.path.isfile(os.path.join(full, "model.safetensors"))
                )
                if has_weights:
                    discovered[entry] = {
                        "id": entry,
                        "kind": "gnnm_checkpoint",
                        "backend": "gajahmada-native",
                        "path": full,
                    }
            elif os.path.isfile(full) and entry.lower().endswith(".gguf"):
                discovered[entry] = {
                    "id": entry,
                    "kind": "gguf",
                    "backend": "llama.cpp",
                    "path": full,
                }
        return discovered

    def list_selectable_models(self, models_dir: str = "./models") -> Dict[str, Any]:
        """Return honest list of selectable models/modes for Command Interface."""
        is_vercel = os.environ.get("VERCEL", "").strip() == "1"
        allow_legacy = self._allow_external_or_gguf()
        torch_ready = getattr(self.native_backend, "_torch", None) is not None
        llama_ready = getattr(self.llama_backend, "_llama_cpp", None) is not None
        gw_health = self.gateway_backend.health()
        if (not gw_health.get("neural_inference_active")) or (not gw_health.get("loaded_models")):
            if not gw_health.get("neural_inference_active"):
                maybe_reconnect = getattr(self.gateway_backend, "maybe_reconnect", None)
                if callable(maybe_reconnect):
                    maybe_reconnect()
            else:
                self.gateway_backend.load_model()
            gw_health = self.gateway_backend.health()
        gw_active = bool(gw_health.get("neural_inference_active"))
        remote_model_id = str(
            gw_health.get("model_id")
            or getattr(self.gateway_backend.metadata, "model_id", "")
            or ""
        ).strip()

        def _canonical_model_label(raw_id: str, *, is_remote: bool = False) -> str:
            key = (raw_id or "").strip().lower()
            mapping = {
                "gnnm-01-tiny": "GNNM-Tiny-01 (984K)",
                "gnnm-tiny-01": "GNNM-Tiny-01 (984K)",
                "gnnm-tiny-01-gk-v1.0": "GNNM-Tiny-01-GK-v1.0-20M (984K)",
                "gnnm-01-12m": "BumbleCore-12M-GK-v1.1 (11.24M)" if is_remote else "GNNM-BumbleCore-12M (11.24M)",
                "bumblecore-12m": "BumbleCore-12M-GK-v1.1 (11.24M)" if is_remote else "GNNM-BumbleCore-12M (11.24M)",
                "bumblecore-12m-gk-v1.1": "BumbleCore-12M-GK-v1.1 (11.24M)",
                "gnnm-bumblecore-12m": "BumbleCore-12M-GK-v1.1 (11.24M)" if is_remote else "GNNM-BumbleCore-12M (11.24M)",
                "bumblecore-300m": "GNNM-BumbleCore-300M (303M)",
                "bumblecore-300m-card-sync": "GNNM-BumbleCore-300M (303M)",
                "bumblecore-300m-export": "GNNM-BumbleCore-300M (303M)",
                "gnnm-bumblecore-300m": "GNNM-BumbleCore-300M (303M)",
            }
            return mapping.get(key, raw_id.upper() if raw_id else "BumbleCore Gateway")

        gw_label = (
            f"{_canonical_model_label(remote_model_id, is_remote=True)} · Remote Gateway"
            if (gw_active and remote_model_id)
            else "BumbleCore Gateway (Remote)"
        )

        models: List[Dict[str, Any]] = [
            {
                "id": "auto",
                "label": "GajahMada Hybrid Auto",
                "family": "HYBRID",
                "backend": "auto",
                "available": True,
                "status": "ACTIVE",
                "description": "Auto-router: Neural aktif + 384-d RAG + Symbolic + Web Lookup",
            },
            {
                "id": "symbolic-rules",
                "label": "Sovereign Rules + RAG",
                "family": "SYMBOLIC",
                "backend": "symbolic-rules",
                "available": True,
                "status": "READY",
                "description": "Deterministik cepat tanpa inferensi neural: Symbolic + 384-d RAG + Web Lookup",
            },
            {
                "id": "bumblecore-gateway",
                "label": gw_label,
                "family": "BUMBLECORE",
                "backend": "bumblecore-gateway",
                "remote_model_id": remote_model_id or None,
                "available": gw_active,
                "status": "ACTIVE" if gw_active else "UNAVAILABLE",
                "description": (
                    f"Model aktif: {_canonical_model_label(remote_model_id, is_remote=True)} via Remote Gateway"
                    if (gw_active and remote_model_id)
                    else "Node inferensi neural jarak jauh via GAJAHMADA_INFERENCE_URL"
                ),
                "reason": None if gw_active else "GAJAHMADA_INFERENCE_URL belum terhubung",
            },
        ]

        if gw_active:
            for extra_m in (gw_health.get("loaded_models") or []):
                if not isinstance(extra_m, dict) or extra_m.get("primary"):
                    continue
                alias = str(extra_m.get("alias") or extra_m.get("id") or "").strip()
                if not alias:
                    continue
                models.append({
                    "id": f"gateway:{alias}",
                    "label": f"{_canonical_model_label(alias, is_remote=True)} · Remote Gateway",
                    "family": "GNNM",
                    "backend": "bumblecore-gateway",
                    "remote_model_id": alias,
                    "available": True,
                    "status": "ACTIVE",
                    "description": f"Model aktif: {_canonical_model_label(alias, is_remote=True)} via Remote Gateway",
                    "reason": None,
                })

        gw300_url = os.environ.get("GAJAHMADA_INFERENCE_URL_300M", "").strip()
        if gw300_url:
            gw300_health = self.gateway_300m_backend.health()
            if not gw300_health.get("neural_inference_active"):
                maybe_300 = getattr(self.gateway_300m_backend, "maybe_reconnect", None)
                if callable(maybe_300):
                    maybe_300()
                    gw300_health = self.gateway_300m_backend.health()
            gw300_active = bool(gw300_health.get("neural_inference_active"))
            models.append({
                "id": "bumblecore-300m-gateway",
                "label": "GNNM-BumbleCore-300M (303M) · Remote Gateway",
                "family": "BUMBLECORE",
                "backend": "bumblecore-300m-gateway",
                "remote_model_id": gw300_health.get("model_id") or "GNNM-BumbleCore-300M",
                "available": gw300_active,
                "status": "ACTIVE" if gw300_active else "UNAVAILABLE",
                "description": "Node inferensi GNNM-BumbleCore-300M via GAJAHMADA_INFERENCE_URL_300M",
                "reason": None if gw300_active else (gw300_health.get("reason_unavailable") or "Gateway 300M belum terhubung"),
            })

        for mid, info in self._discover_selectable_artifacts(models_dir).items():
            if info["kind"] == "gnnm_checkpoint":
                avail = (not is_vercel) and torch_ready
                reason = (
                    "Unavailable on Vercel Free"
                    if is_vercel
                    else ("PyTorch tidak terpasang" if not torch_ready else None)
                )
                models.append({
                    "id": mid,
                    "label": f"{_canonical_model_label(mid)} (Native PyTorch)",
                    "family": "GNNM",
                    "backend": "gajahmada-native",
                    "available": avail,
                    "status": "READY" if avail else "UNAVAILABLE",
                    "description": f"Checkpoint lokal {_canonical_model_label(mid)}",
                    "reason": reason,
                })
            elif info["kind"] == "gguf":
                avail = (not is_vercel) and allow_legacy and llama_ready
                if is_vercel:
                    reason = "Unavailable on Vercel Free"
                elif not allow_legacy:
                    reason = "Dinonaktifkan oleh GAJAHMADA_INFERENCE_MODE"
                elif not llama_ready:
                    reason = "llama-cpp-python tidak terpasang"
                else:
                    reason = None
                models.append({
                    "id": mid,
                    "label": f"{mid} (GGUF)",
                    "family": "LLAMA.CPP",
                    "backend": "llama.cpp",
                    "available": avail,
                    "status": "READY" if avail else "UNAVAILABLE",
                    "description": "Model GGUF lokal via llama.cpp",
                    "reason": reason,
                })

        for m in models:
            m["awi_enabled"] = True

        cap = self.capability_report()
        return {
            "default_model": "auto",
            "active_model_id": cap.get("active_model_id"),
            "active_neural_backend": cap.get("active_neural_backend"),
            "neural_inference_active": bool(cap.get("neural_inference_active")),
            "awi_enabled": True,
            "runtime": "VERCEL_FREE" if is_vercel else "LOCAL",
            "models": models,
        }

    def resolve_requested_model(
        self,
        requested_model: Optional[str],
        models_dir: str = "./models",
    ) -> Dict[str, Any]:
        """Activate/route a user-selected model ID honestly, falling back safely if unavailable."""
        req = (requested_model or "").strip()
        if not req or req == "auto":
            if hasattr(self.gateway_backend, "set_active_remote_model"):
                self.gateway_backend.set_active_remote_model(None)
            return {
                "requested_model": "auto",
                "effective_model": "auto",
                "preferred_backend": None,
                "use_neural": True,
                "available": True,
                "warning": None,
            }
        if req == "symbolic-rules":
            return {
                "requested_model": "symbolic-rules",
                "effective_model": "symbolic-rules",
                "preferred_backend": None,
                "use_neural": False,
                "available": True,
                "warning": None,
            }

        is_vercel = os.environ.get("VERCEL", "").strip() == "1"
        if req == "bumblecore-300m-gateway":
            b300 = self.get_active_neural_backend(preferred_backend="bumblecore-300m-gateway")
            if b300 is not None and b300.metadata.backend_type == "bumblecore-300m-gateway":
                return {
                    "requested_model": req,
                    "effective_model": b300.metadata.model_id or "GNNM-BumbleCore-300M",
                    "preferred_backend": "bumblecore-300m-gateway",
                    "use_neural": True,
                    "available": True,
                    "warning": None,
                }
            return {
                "requested_model": req,
                "effective_model": "auto",
                "preferred_backend": None,
                "use_neural": True,
                "available": False,
                "warning": "BumbleCore-300M Gateway belum terhubung; fallback ke Hybrid Auto.",
            }

        if req == "bumblecore-gateway" or req.startswith("gateway:"):
            target_alias = req.split(":", 1)[1].strip() if req.startswith("gateway:") else None
            b = self.get_active_neural_backend(preferred_backend="bumblecore-gateway")
            if b is not None and b.metadata.backend_type == "bumblecore-gateway":
                if hasattr(self.gateway_backend, "set_active_remote_model"):
                    self.gateway_backend.set_active_remote_model(target_alias)
                self.registry.set_active_backend("bumblecore-gateway")
                return {
                    "requested_model": req,
                    "effective_model": target_alias or b.metadata.model_id or req,
                    "preferred_backend": "bumblecore-gateway",
                    "use_neural": True,
                    "available": True,
                    "warning": None,
                }
            return {
                "requested_model": req,
                "effective_model": "auto",
                "preferred_backend": None,
                "use_neural": True,
                "available": False,
                "warning": "BumbleCore Gateway belum terhubung; fallback ke Hybrid Auto.",
            }

        artifacts = self._discover_selectable_artifacts(models_dir)
        info = artifacts.get(req)
        if info and info["kind"] == "gnnm_checkpoint":
            if is_vercel or getattr(self.native_backend, "_torch", None) is None:
                return {
                    "requested_model": req,
                    "effective_model": "auto",
                    "preferred_backend": None,
                    "use_neural": True,
                    "available": False,
                    "warning": "Runtime ini tidak mendukung PyTorch lokal; fallback ke Hybrid Auto.",
                }
            cur_real = os.path.realpath(os.path.abspath(self.native_backend.model_path))
            if (not self.native_backend.metadata.is_loaded) or cur_real != info["path"]:
                ok = self.native_backend.load_model(model_path=info["path"])
                if not ok:
                    return {
                        "requested_model": req,
                        "effective_model": "auto",
                        "preferred_backend": None,
                        "use_neural": True,
                        "available": False,
                        "warning": getattr(self.native_backend, "_load_error", None)
                        or f"Gagal memuat checkpoint '{req}'; fallback ke Hybrid Auto.",
                    }
            self.registry.set_active_backend("gajahmada-native")
            return {
                "requested_model": req,
                "effective_model": req,
                "preferred_backend": "gajahmada-native",
                "use_neural": True,
                "available": True,
                "warning": None,
            }

        if info and info["kind"] == "gguf":
            if is_vercel or not self._allow_external_or_gguf() or getattr(self.llama_backend, "_llama_cpp", None) is None:
                return {
                    "requested_model": req,
                    "effective_model": "auto",
                    "preferred_backend": None,
                    "use_neural": True,
                    "available": False,
                    "warning": f"Backend llama.cpp untuk '{req}' tidak tersedia di runtime ini; fallback ke Hybrid Auto.",
                }
            cur_real = os.path.realpath(os.path.abspath(self.llama_backend.model_path))
            if (not self.llama_backend.metadata.is_loaded) or cur_real != info["path"]:
                ok = self.llama_backend.load_model(model_path=info["path"])
                if not ok:
                    return {
                        "requested_model": req,
                        "effective_model": "auto",
                        "preferred_backend": None,
                        "use_neural": True,
                        "available": False,
                        "warning": getattr(self.llama_backend, "_load_error", None)
                        or f"Gagal memuat GGUF '{req}'; fallback ke Hybrid Auto.",
                    }
            self.registry.set_active_backend("llama.cpp")
            return {
                "requested_model": req,
                "effective_model": req,
                "preferred_backend": "llama.cpp",
                "use_neural": True,
                "available": True,
                "warning": None,
            }

        return {
            "requested_model": req,
            "effective_model": "auto",
            "preferred_backend": None,
            "use_neural": True,
            "available": False,
            "warning": f"Model '{req}' tidak ditemukan; fallback ke Hybrid Auto.",
        }

    def embed(self, text: str) -> List[float]:
        backend = self.get_active_neural_backend() or self.native_backend
        return backend.embed(text)

    def capability_report(self) -> Dict[str, Any]:
        active_neural = self.get_active_neural_backend()
        active_health = active_neural.health() if active_neural else None
        return {
            "neural_inference_active": active_neural is not None,
            "active_neural_backend": active_health["backend"] if active_health else None,
            "active_model_id": active_health["model_id"] if active_health else None,
            "checkpoint_sha256": active_health.get("checkpoint_sha256") if active_health else None,
            "inference_node": active_health.get("inference_node") if active_health else None,
            "symbolic_reasoning_active": True,
            "evidence_reasoning_active": True,
            "metacognitive_critic_active": True,
            "embedding_dimension": 384,
            "embedding_backend": active_health.get("embedding_mode", "deterministic-hash-384d") if active_health else "deterministic-hash-384d",
            "external_ai_providers_enabled": False,
            "registered_backends": self.registry.list_models(),
        }
