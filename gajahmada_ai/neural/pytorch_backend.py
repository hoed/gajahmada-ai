import importlib
import json
import math
import os
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence

from gajahmada_ai.neural.interfaces import (
    GenerationResult,
    InferenceBackend,
    ModelCapabilityMetadata,
)
from gajahmada_ai.neural.llama_backend import deterministic_hash_embed


def _try_import(name: str) -> Optional[Any]:
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


class PyTorchNativeBackend(InferenceBackend):
    """
    GajahMada Native Neural Inference Backend (`gajahmada-native`).
    Primary local runtime for verified BumbleCore / GNNM Transformer checkpoints
    (`model.safetensors` or `model.pt` + `config.json` + `tokenizer.json`), with
    legacy `.gmweights.json` research compatibility preserved.
    """

    def __init__(
        self,
        model_path: str = "./models/gajahmada_native.gmweights.json",
        context_window: int = 2048,
        strict_integrity: bool = True,
    ):
        self.model_path = model_path
        self.context_window = context_window
        self.strict_integrity = strict_integrity
        self._torch = _try_import("torch")
        self._np = _try_import("numpy")
        self._weights: Optional[Dict[str, Any]] = None
        self._gnnm_engine: Optional[Any] = None
        self._load_error: Optional[str] = None
        self.metadata = ModelCapabilityMetadata(
            model_id=os.path.basename(model_path),
            backend_type="gajahmada-native",
            model_path=model_path,
            context_window=context_window,
            quantization="Native",
            is_loaded=False,
        )

    def load_model(self, model_path: Optional[str] = None, **kwargs) -> bool:
        if model_path:
            self.model_path = model_path
            self.metadata.model_path = model_path
            self.metadata.model_id = os.path.basename(model_path)

        is_default_placeholder = os.path.normpath(self.model_path) == os.path.normpath(
            "./models/gajahmada_native.gmweights.json"
        )
        if not os.path.exists(self.model_path) and is_default_placeholder:
            from gajahmada_ai.gnnm.inference import discover_bumblecore_checkpoint

            discovered = discover_bumblecore_checkpoint()
            if discovered:
                self.model_path = discovered
                self.metadata.model_path = discovered
                self.metadata.model_id = os.path.basename(discovered)

        if not os.path.exists(self.model_path):
            self._load_error = f"Native neural weight file not found at '{self.model_path}'"
            self.metadata.is_loaded = False
            return False

        try:
            has_native_ckpt = os.path.isdir(self.model_path) and (
                os.path.isfile(os.path.join(self.model_path, "model.safetensors"))
                or os.path.isfile(os.path.join(self.model_path, "model.pt"))
            )
            if has_native_ckpt:
                if self._torch is None:
                    self._load_error = "PyTorch package is not installed for BumbleCore/GNNM checkpoint loading"
                    self.metadata.is_loaded = False
                    return False
                from gajahmada_ai.gnnm.inference import BumbleCoreInferenceRuntime

                self._gnnm_engine = BumbleCoreInferenceRuntime(
                    checkpoint_dir=self.model_path,
                    device=kwargs.get("device"),
                    precision=kwargs.get("precision", "auto"),
                    strict_integrity=kwargs.get("strict_integrity", self.strict_integrity),
                )
                self._weights = {
                    "type": "gnnm_transformer",
                    "name": self._gnnm_engine.cfg.name,
                    "checkpoint_sha256": self._gnnm_engine.checkpoint_sha256,
                }
                self.metadata.model_id = self._gnnm_engine.cfg.name
                self.metadata.context_window = self._gnnm_engine.cfg.max_seq_len
                self.metadata.quantization = f"{self._gnnm_engine.precision.upper()}-{self._gnnm_engine.weights_format}"
                self.metadata.is_loaded = True
                self._load_error = None
                return True

            if self.model_path.endswith(".json"):
                with open(self.model_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if "weights" not in data:
                    raise ValueError("Missing 'weights' matrix in native model file")
                self._weights = data
                self.metadata.version = data.get("version", "1.0.0")
                self.metadata.is_loaded = True
                self._load_error = None
                return True
            elif self._torch is not None:
                self._weights = {"torch_state": self._torch.load(self.model_path, map_location="cpu", weights_only=True)}
                self.metadata.is_loaded = True
                self._load_error = None
                return True
            else:
                self._load_error = "PyTorch package is not installed for .pt/.pth checkpoint loading"
                self.metadata.is_loaded = False
                return False
        except Exception as e:
            self._load_error = f"Failed to load native neural weights: {e}"
            self.metadata.is_loaded = False
            return False

    def _build_grounded_prompt(self, prompt: str, context: str, gen_budget: int) -> str:
        assert self._gnnm_engine is not None
        max_seq = int(self._gnnm_engine.cfg.max_seq_len)
        tok = self._gnnm_engine.tokenizer
        prompt_ids = tok.encode(prompt, add_bos=False, add_eos=False)
        if context:
            ctx_budget = max(0, max_seq - gen_budget - len(prompt_ids) - 16)
            ctx_ids = tok.encode(context, add_bos=False, add_eos=False)
            if len(ctx_ids) > ctx_budget:
                ctx_ids = ctx_ids[:ctx_budget]
            bounded_ctx = tok.decode(ctx_ids, skip_special_tokens=True).strip() if ctx_ids else ""
            if bounded_ctx:
                return f"Konteks:\n{bounded_ctx}\n\nPertanyaan: {prompt}\nJawaban:"
        return prompt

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
        timeout_sec: Optional[float] = None,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        if not self.metadata.is_loaded or self._weights is None:
            return GenerationResult(
                text="",
                backend_name="gajahmada-native",
                model_id=self.metadata.model_id,
                neural_used=False,
                tokens_generated=0,
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                warning=self._load_error or "Native neural weights not loaded.",
            )

        if self._gnnm_engine is not None:
            max_seq = int(self._gnnm_engine.cfg.max_seq_len)
            gen_budget = min(max(1, int(max_tokens)), max(16, max_seq // 2))
            full_prompt = self._build_grounded_prompt(prompt, context, gen_budget)

            out = self._gnnm_engine.generate_detailed(
                prompt_or_ids=full_prompt,
                max_new_tokens=gen_budget,
                temperature=float(temperature),
                top_k=int(top_k),
                top_p=float(top_p),
                repetition_penalty=float(repetition_penalty),
                stop_sequences=stop_sequences,
                timeout_sec=timeout_sec,
            )
            return GenerationResult(
                text=out.text,
                backend_name="gajahmada-native",
                model_id=out.model_id,
                neural_used=True,
                tokens_generated=out.completion_tokens,
                latency_ms=out.latency_ms,
                metadata={
                    "architecture": "GNNM-DecoderOnly-Transformer",
                    "checkpoint_sha256": out.checkpoint_sha256,
                    "tokenizer_sha256": out.tokenizer_sha256,
                    "training_status": out.training_status,
                    "device": out.device,
                    "precision": out.precision,
                    "finish_reason": out.finish_reason,
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                    "tokens_per_sec": out.tokens_per_sec,
                },
            )

        # Legacy projection research fallback (.gmweights.json)
        emb = self.embed(prompt)
        bias = float(self._weights.get("bias", 0.0))
        w_vec = self._weights.get("weights", [0.01] * len(emb))
        activation = math.tanh(sum(e * w for e, w in zip(emb, w_vec)) + bias)
        templates = self._weights.get("responses", {})
        text = templates.get(
            "default",
            f"[GajahMada Native Neural Model v{self.metadata.version}] Activation={activation:.4f} | Objective: {prompt[:160]}",
        )
        if context:
            text += f"\nGrounded Context: {context[:300]}"

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
        return GenerationResult(
            text=text,
            backend_name="gajahmada-native",
            model_id=self.metadata.model_id,
            neural_used=True,
            tokens_generated=len(text.split()),
            latency_ms=elapsed_ms,
            metadata={"activation": round(activation, 5), "version": self.metadata.version},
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
        timeout_sec: Optional[float] = None,
    ) -> Iterator[Dict[str, Any]]:
        if self._gnnm_engine is None:
            res = self.generate(prompt=prompt, context=context, max_tokens=max_tokens, temperature=temperature)
            if res.text:
                yield {"delta": res.text, "done": False, "finish_reason": None}
            yield {"delta": "", "done": True, "finish_reason": "stop", "model_id": res.model_id}
            return

        max_seq = int(self._gnnm_engine.cfg.max_seq_len)
        gen_budget = min(max(1, int(max_tokens)), max(16, max_seq // 2))
        full_prompt = self._build_grounded_prompt(prompt, context, gen_budget)
        yield from self._gnnm_engine.generate_stream(
            prompt_or_ids=full_prompt,
            max_new_tokens=gen_budget,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_sequences=stop_sequences,
            timeout_sec=timeout_sec,
        )

    def embed(self, text: str) -> List[float]:
        base = deterministic_hash_embed(text, dim=self.metadata.embedding_dimension)
        if self.metadata.is_loaded and self._weights and "embed_scale" in self._weights:
            scale = float(self._weights["embed_scale"])
            normed = [v * scale for v in base]
            n = math.sqrt(sum(x * x for x in normed)) or 1.0
            return [round(x / n, 6) for x in normed]
        return base

    def health(self) -> Dict[str, Any]:
        base = {
            "backend": "gajahmada-native",
            "model_id": self.metadata.model_id,
            "model_path": self.model_path,
            "pytorch_installed": self._torch is not None,
            "numpy_installed": self._np is not None,
            "model_file_exists": os.path.exists(self.model_path),
            "neural_inference_active": bool(self.metadata.is_loaded and self._weights is not None),
            "version": self.metadata.version,
            "reason_unavailable": None if self.metadata.is_loaded else (self._load_error or "Model not loaded"),
        }
        if self._gnnm_engine is not None:
            metrics = self._gnnm_engine.resource_metrics()
            base.update({
                "checkpoint_sha256": metrics["checkpoint_sha256"],
                "tokenizer_sha256": metrics["tokenizer_sha256"],
                "training_status": metrics["training_status"],
                "device": metrics["device"],
                "precision": metrics["precision"],
                "weights_format": metrics["weights_format"],
                "exact_parameters": metrics["exact_parameters"],
            })
        return base

    def unload_model(self) -> bool:
        if self._gnnm_engine is not None:
            self._gnnm_engine.unload()
            self._gnnm_engine = None
        self._weights = None
        self.metadata.is_loaded = False
        return True
