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
    Prioritizes native BumbleCore (`gajahmada-native` locally or `bumblecore-gateway`
    for Vercel/control-plane nodes) ahead of optional legacy backends (`llama.cpp`, `onnx`).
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
        self.llama_backend = LlamaCppBackend(model_path=gguf_model_path, context_window=context_window)
        self.onnx_backend = OnnxBackend(model_path=onnx_model_path, context_window=context_window)

        self.registry.register_backend("gajahmada-native", self.native_backend, set_active=True)
        self.registry.register_backend("bumblecore-gateway", self.gateway_backend)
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
            "gajahmada-native": False if is_vercel else self.native_backend.load_model(),
            "llama.cpp": False,
            "onnx": False,
        }
        if not is_vercel and self._allow_external_or_gguf():
            results["llama.cpp"] = self.llama_backend.load_model()
            results["onnx"] = self.onnx_backend.load_model()

        # Priority: local native BumbleCore -> remote BumbleCore gateway -> optional ONNX/GGUF
        priority = (
            ("bumblecore-gateway",)
            if is_vercel
            else ("gajahmada-native", "bumblecore-gateway", "onnx", "llama.cpp")
        )
        for name in priority:
            if results.get(name):
                self.registry.set_active_backend(name)
                break
        return results

    def get_active_neural_backend(self) -> Optional[InferenceBackend]:
        is_vercel = os.environ.get("VERCEL", "").strip() == "1"
        allow_legacy = self._allow_external_or_gguf()
        allowed_names = (
            ("bumblecore-gateway",)
            if is_vercel
            else (("gajahmada-native", "bumblecore-gateway", "onnx", "llama.cpp") if allow_legacy else ("gajahmada-native", "bumblecore-gateway"))
        )
        primary = self.registry.get_backend()
        if primary and primary.metadata.backend_type in allowed_names and primary.health().get("neural_inference_active"):
            return primary
        for name in allowed_names:
            b = self.registry.get_backend(name)
            if not b:
                continue
            if name == "bumblecore-gateway" and not b.health().get("neural_inference_active"):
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
    ) -> GenerationResult:
        backend = self.get_active_neural_backend()
        if backend is not None:
            return backend.generate(
                prompt=prompt,
                context=context,
                max_tokens=max_tokens,
                temperature=temperature,
            )

        primary = self.registry.get_backend() or self.native_backend
        return primary.generate(
            prompt=prompt,
            context=context,
            max_tokens=max_tokens,
            temperature=temperature,
        )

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
