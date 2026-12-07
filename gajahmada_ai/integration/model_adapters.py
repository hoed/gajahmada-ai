"""
Model Training Adapter Registry (`Phase 4`).

Provides a unified adapter interface for GNNM / BumbleCore models:
- `GNNM-Tiny-01`
- `BumbleCore-12M`
- `BumbleCore-300M`
while allowing future model families/variants to register dynamically without
modifying `UnifiedTrainingSurvivalCore`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import os
from typing import Any, Dict, List, Optional, Tuple

from gajahmada_ai.gnnm.config import GNNMConfig
from gajahmada_ai.gnnm.evaluation.engine import IndependentModelEvaluator
from gajahmada_ai.gnnm.model import HAS_TORCH, torch
from gajahmada_ai.gnnm.recovery import (
    AtomicCheckpointManager,
    load_safetensors_state_dict,
    save_safetensors_state_dict,
    sha256_file,
)
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.gnnm.trainer import GNNMTrainer


class BaseModelTrainingAdapter(ABC):
    model_id: str
    family: str
    expected_parameters: Optional[int] = None

    @abstractmethod
    def validate_architecture_and_tokenizer(self, checkpoint_dir: str) -> Dict[str, Any]: ...

    @abstractmethod
    def load_checkpoint(self, checkpoint_dir: str, device: str = "cpu") -> Tuple[GNNMConfig, GNNMBPETokenizer, Dict[str, Any], str]: ...

    @abstractmethod
    def restore_training_state(
        self,
        checkpoint_dir: str,
        *,
        mode: str = "EXACT_RESUME",
        device: str = "cpu",
        lr: float = 3e-4,
        stream_source: Optional[Any] = None,
        fallback_to_previous: bool = True,
    ) -> Tuple[GNNMTrainer, Dict[str, Any]]: ...

    @abstractmethod
    def train_local(
        self,
        trainer: GNNMTrainer,
        token_pairs: Any,
        *,
        steps: int = 2,
        batch_size: int = 2,
        lr: Optional[float] = None,
    ) -> Dict[str, Any]: ...

    @abstractmethod
    def save_checkpoint(self, trainer: GNNMTrainer, output_dir: str, *, export_safetensors: bool = True, stream_source: Optional[Any] = None) -> Dict[str, Any]: ...

    @abstractmethod
    def evaluate(self, checkpoint_dir: str, *, tier: str = "holdout", items: Optional[List[Any]] = None, max_new_tokens: int = 8) -> Dict[str, Any]: ...


class GNNMModelTrainingAdapter(BaseModelTrainingAdapter):
    """Concrete adapter for GNNM / BumbleCore checkpoints (`Tiny-01`, `12M`, `300M`, and future variants)."""

    def __init__(
        self,
        *,
        model_id: str,
        family: str = "BUMBLECORE",
        default_checkpoint_dir: Optional[str] = None,
        expected_parameters: Optional[int] = None,
    ):
        self.model_id = model_id
        self.family = family
        self.default_checkpoint_dir = default_checkpoint_dir
        self.expected_parameters = expected_parameters

    def validate_architecture_and_tokenizer(self, checkpoint_dir: str) -> Dict[str, Any]:
        cfg_path = os.path.join(checkpoint_dir, "config.json")
        tok_path = os.path.join(checkpoint_dir, "tokenizer.json")
        if not os.path.isfile(cfg_path) or not os.path.isfile(tok_path):
            raise FileNotFoundError(f"Missing config.json or tokenizer.json in {checkpoint_dir}")
        cfg = GNNMConfig.load(cfg_path)
        tok = GNNMBPETokenizer.load(tok_path)
        est_params = int(cfg.estimate_parameters())
        if tok.vocab_size > cfg.vocab_size:
            raise ValueError(f"Tokenizer vocab_size ({tok.vocab_size}) > config vocab_size ({cfg.vocab_size})")
        if self.expected_parameters is not None and est_params != self.expected_parameters:
            raise ValueError(f"Parameter count mismatch for {self.model_id}: {est_params} != {self.expected_parameters}")
        return {
            "model_id": self.model_id,
            "config_name": cfg.name,
            "estimated_parameters": est_params,
            "vocab_size": tok.vocab_size,
            "max_seq_len": cfg.max_seq_len,
            "valid": True,
        }

    def load_checkpoint(self, checkpoint_dir: str, device: str = "cpu") -> Tuple[GNNMConfig, GNNMBPETokenizer, Dict[str, Any], str]:
        if not HAS_TORCH:
            raise ImportError("PyTorch (`torch`) is required to load checkpoint tensors.")
        self.validate_architecture_and_tokenizer(checkpoint_dir)
        cfg = GNNMConfig.load(os.path.join(checkpoint_dir, "config.json"))
        tok = GNNMBPETokenizer.load(os.path.join(checkpoint_dir, "tokenizer.json"))
        st_path = os.path.join(checkpoint_dir, "model.safetensors")
        pt_path = os.path.join(checkpoint_dir, "model.pt")
        if os.path.isfile(st_path):
            sd = load_safetensors_state_dict(st_path, device=device)
            ckpt_sha = sha256_file(st_path)
        elif os.path.isfile(pt_path):
            sd = torch.load(pt_path, map_location=device, weights_only=True)
            ckpt_sha = sha256_file(pt_path)
        else:
            raise FileNotFoundError(f"No model.safetensors or model.pt found in {checkpoint_dir}")
        return cfg, tok, sd, ckpt_sha

    def restore_training_state(
        self,
        checkpoint_dir: str,
        *,
        mode: str = "EXACT_RESUME",
        device: str = "cpu",
        lr: float = 3e-4,
        stream_source: Optional[Any] = None,
        fallback_to_previous: bool = True,
    ) -> Tuple[GNNMTrainer, Dict[str, Any]]:
        if not HAS_TORCH:
            raise ImportError("PyTorch (`torch`) is required to restore training state.")
        self.validate_architecture_and_tokenizer(checkpoint_dir)
        cfg = GNNMConfig.load(os.path.join(checkpoint_dir, "config.json"))
        tok = GNNMBPETokenizer.load(os.path.join(checkpoint_dir, "tokenizer.json"))
        trainer = GNNMTrainer(cfg=cfg, tokenizer=tok, lr=lr, device=device, precision="fp32")

        canonical_mode = {
            "EXACT_RESUME": "exact_resume",
            "BEST_EFFORT_RESUME": "best_effort_resume",
            "WEIGHTS_ONLY_RESUME": "weights_only_resume",
            "exact_resume": "exact_resume",
            "best_effort_resume": "best_effort_resume",
            "weights_only_resume": "weights_only_resume",
        }.get(mode)
        if canonical_mode is None:
            raise ValueError(f"Unsupported recovery mode '{mode}'.")

        res = trainer.resume_from_checkpoint(
            checkpoint_dir,
            mode=canonical_mode,
            stream_source=stream_source,
            fallback_to_previous=fallback_to_previous,
            allow_resume_mismatch=(canonical_mode != "exact_resume"),
        )
        return trainer, res

    def train_local(
        self,
        trainer: GNNMTrainer,
        token_pairs: Any,
        *,
        steps: int = 2,
        batch_size: int = 2,
        lr: Optional[float] = None,
    ) -> Dict[str, Any]:
        if lr is not None:
            trainer.lr = float(lr)
        return trainer.train_steps(token_pairs, steps=steps, batch_size=batch_size, total_schedule_steps=max(steps, trainer.global_step + steps))

    def save_checkpoint(
        self,
        trainer: GNNMTrainer,
        output_dir: str,
        *,
        export_safetensors: bool = True,
        stream_source: Optional[Any] = None,
    ) -> Dict[str, Any]:
        trainer.save_resumable_checkpoint(output_dir, stream_source=stream_source, export_safetensors=export_safetensors)
        st_path = os.path.join(output_dir, "model.safetensors")
        pt_path = os.path.join(output_dir, "model.pt")
        sha = sha256_file(st_path) if os.path.isfile(st_path) else sha256_file(pt_path)
        return {
            "output_dir": os.path.abspath(output_dir),
            "checkpoint_sha256": sha,
            "global_step": trainer.global_step,
            "tokens_consumed": trainer.tokens_consumed,
            "safetensors_exported": os.path.isfile(st_path),
        }

    def evaluate(
        self,
        checkpoint_dir: str,
        *,
        tier: str = "holdout",
        items: Optional[List[Any]] = None,
        max_new_tokens: int = 8,
    ) -> Dict[str, Any]:
        evaluator = IndependentModelEvaluator()
        return evaluator.evaluate_checkpoint(
            checkpoint_dir,
            tier=tier,
            items=items,
            max_new_tokens=max_new_tokens,
        )


class ModelTrainingAdapterRegistry:
    """Extensible registry mapping model IDs to training/recovery/eval adapters."""

    def __init__(self):
        self._adapters: Dict[str, BaseModelTrainingAdapter] = {}

    def register_adapter(self, adapter: BaseModelTrainingAdapter) -> None:
        self._adapters[adapter.model_id] = adapter

    def get_adapter(self, model_id: str) -> BaseModelTrainingAdapter:
        if model_id not in self._adapters:
            raise KeyError(f"Model adapter '{model_id}' is not registered. Available: {sorted(self._adapters)}")
        return self._adapters[model_id]

    def list_adapters(self) -> List[Dict[str, Any]]:
        out = []
        for mid, ad in sorted(self._adapters.items()):
            ckpt_dir = getattr(ad, "default_checkpoint_dir", None)
            out.append(
                {
                    "model_id": mid,
                    "family": ad.family,
                    "expected_parameters": ad.expected_parameters,
                    "default_checkpoint_dir": ckpt_dir,
                    "checkpoint_present": bool(ckpt_dir and os.path.isdir(ckpt_dir)),
                }
            )
        return out


def build_default_model_adapter_registry(models_root: str = "./models") -> ModelTrainingAdapterRegistry:
    reg = ModelTrainingAdapterRegistry()
    reg.register_adapter(
        GNNMModelTrainingAdapter(
            model_id="GNNM-Tiny-01",
            family="GNNM",
            default_checkpoint_dir=os.path.join(models_root, "gnnm-01-tiny"),
            expected_parameters=None,
        )
    )
    reg.register_adapter(
        GNNMModelTrainingAdapter(
            model_id="BumbleCore-12M",
            family="BUMBLECORE",
            default_checkpoint_dir=os.path.join(models_root, "gnnm-01-12m"),
            expected_parameters=None,
        )
    )
    reg.register_adapter(
        GNNMModelTrainingAdapter(
            model_id="BumbleCore-300M",
            family="BUMBLECORE",
            default_checkpoint_dir=os.path.join(models_root, "bumblecore-300m-card-sync"),
            expected_parameters=303_350_784,
        )
    )
    return reg
