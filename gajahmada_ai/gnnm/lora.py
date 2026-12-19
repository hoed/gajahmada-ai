"""
GajahMada Native Neural Model (GNNM) — Native LoRA Implementation (`lora.py`).

Pure-PyTorch Low-Rank Adaptation tailored to `GNNMTransformer`:
  W' = W + (alpha / r) * (B @ A)

Design guarantees:
- Base weights remain strictly frozen (`requires_grad=False`).
- Targets verified `GNNMTransformer` linear projections (`w_q`, `w_k`, `w_v`, `w_o`,
  `w_gate`, `w_up`, `w_down`) while protecting weight-tied `lm_head` / `token_emb`.
- Supports atomic `adapter_model.safetensors` + `adapter_config.json` persistence,
  adapter enable/disable toggling (Base vs Base+LoRA comparison), adapter switching,
  and explicit copy-only merging (`merge_lora_to_new_checkpoint`) that never mutates
  the base checkpoint.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from gajahmada_ai.gnnm.model import HAS_TORCH, nn, torch

DEFAULT_GNNM_LORA_TARGETS: Tuple[str, ...] = (
    "w_q",
    "w_k",
    "w_v",
    "w_o",
    "w_gate",
    "w_up",
    "w_down",
)
DEFAULT_GNNM_LORA_EXCLUDES: Tuple[str, ...] = ("lm_head", "token_emb")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class LoRAConfig:
    """Serializable configuration for native GNNM LoRA adapters."""

    adapter_name: str = "general_instruct"
    adapter_format: str = "gnnm-lora-v1"
    base_model_name: str = "BumbleCore-300M"
    base_model_sha256: str = ""
    tokenizer_sha256: str = ""
    target_modules: Tuple[str, ...] = DEFAULT_GNNM_LORA_TARGETS
    exclude_modules: Tuple[str, ...] = DEFAULT_GNNM_LORA_EXCLUDES
    r: int = 16
    alpha: float = 32.0
    dropout: float = 0.05
    bias: str = "none"

    def __post_init__(self) -> None:
        self.target_modules = tuple(str(m).strip() for m in self.target_modules if str(m).strip())
        self.exclude_modules = tuple(str(m).strip() for m in self.exclude_modules if str(m).strip())
        if int(self.r) < 1:
            raise ValueError(f"LoRA rank r must be >= 1, got {self.r}")
        if float(self.alpha) <= 0.0:
            raise ValueError(f"LoRA alpha must be > 0, got {self.alpha}")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"LoRA dropout must be in [0, 1), got {self.dropout}")
        if self.bias not in ("none",):
            raise ValueError(f"Unsupported LoRA bias mode '{self.bias}' (only 'none' supported for bias-free GNNM).")
        if not self.target_modules:
            raise ValueError("target_modules must be non-empty.")
        overlap = set(self.target_modules) & set(self.exclude_modules)
        if overlap:
            raise ValueError(f"Protected modules cannot be targeted by LoRA: {sorted(overlap)}")

    @property
    def scaling(self) -> float:
        return float(self.alpha) / float(self.r)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["target_modules"] = list(self.target_modules)
        d["exclude_modules"] = list(self.exclude_modules)
        d["scaling"] = self.scaling
        return d

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "LoRAConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data.pop("scaling", None)
        valid = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid}
        if "target_modules" in filtered:
            filtered["target_modules"] = tuple(filtered["target_modules"])
        if "exclude_modules" in filtered:
            filtered["exclude_modules"] = tuple(filtered["exclude_modules"])
        return cls(**filtered)


if HAS_TORCH:

    class LoRALinear(nn.Module):
        """Drop-in wrapper around a frozen `nn.Linear` adding trainable low-rank delta `(alpha/r) * B(A(x))`."""

        def __init__(
            self,
            base_layer: "nn.Linear",
            *,
            r: int = 16,
            alpha: float = 32.0,
            dropout: float = 0.05,
        ):
            super().__init__()
            if not isinstance(base_layer, nn.Linear):
                raise TypeError(f"LoRALinear requires nn.Linear, got {type(base_layer).__name__}")
            self.base_layer = base_layer
            self.in_features = int(base_layer.in_features)
            self.out_features = int(base_layer.out_features)
            self.r = int(r)
            self.alpha = float(alpha)
            self.scaling = self.alpha / float(self.r)
            self.enabled: bool = True

            # Freeze base layer weights & optional bias
            for p in self.base_layer.parameters():
                p.requires_grad = False

            device = base_layer.weight.device
            self.lora_dropout = nn.Dropout(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()
            # Keep LoRA weights in FP32 master precision for numerical stability under AMP
            self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=device, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=device, dtype=torch.float32))
            self.reset_lora_parameters()

        def reset_lora_parameters(self) -> None:
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

        @property
        def weight(self) -> "torch.Tensor":
            return self.base_layer.weight

        @property
        def bias(self) -> Optional["torch.Tensor"]:
            return self.base_layer.bias

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            base_out = self.base_layer(x)
            if not self.enabled:
                return base_out
            x_drop = self.lora_dropout(x)
            a_w = self.lora_A.to(device=x_drop.device, dtype=x_drop.dtype)
            b_w = self.lora_B.to(device=x_drop.device, dtype=x_drop.dtype)
            delta = torch.nn.functional.linear(torch.nn.functional.linear(x_drop, a_w), b_w)
            return base_out + delta.to(dtype=base_out.dtype) * self.scaling

        @torch.no_grad()
        def merged_weight(self) -> "torch.Tensor":
            """Return W' = W + (alpha / r) * (B @ A) as a new tensor without mutating base_layer."""
            base_w = self.base_layer.weight.detach()
            delta = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
            return (base_w.float() + delta.to(device=base_w.device)).to(dtype=base_w.dtype)

else:

    class LoRALinear:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any):
            raise ImportError("PyTorch (`torch`) is required for LoRALinear.")


def _require_torch() -> None:
    if not HAS_TORCH:
        raise ImportError("PyTorch (`torch`) is required for native GNNM LoRA operations.")


def freeze_base_model(model: Any) -> None:
    """Freeze all non-LoRA parameters while keeping `lora_A` and `lora_B` trainable."""
    _require_torch()
    for name, param in model.named_parameters():
        is_lora = name.endswith(".lora_A") or name.endswith(".lora_B") or name in ("lora_A", "lora_B")
        param.requires_grad = bool(is_lora)


def count_parameters(model: Any) -> Dict[str, Any]:
    """Return exact total, trainable, frozen, and trainable percentage parameter counts."""
    _require_torch()
    total = 0
    trainable = 0
    frozen = 0
    seen_ids = set()
    for p in model.parameters():
        pid = id(p)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        n = int(p.numel())
        total += n
        if p.requires_grad:
            trainable += n
        else:
            frozen += n
    pct = round((100.0 * trainable) / max(1, total), 4)
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": frozen,
        "trainable_percent": pct,
    }


def verify_only_lora_trainable(model: Any) -> Dict[str, Any]:
    """Assert that every trainable parameter belongs strictly to LoRA (`lora_A` / `lora_B`)."""
    _require_torch()
    bad_trainable: List[str] = []
    lora_trainable: List[str] = []
    for name, param in model.named_parameters():
        is_lora = name.endswith(".lora_A") or name.endswith(".lora_B") or name in ("lora_A", "lora_B")
        if param.requires_grad:
            if is_lora:
                lora_trainable.append(name)
            else:
                bad_trainable.append(name)
    if bad_trainable:
        raise RuntimeError(f"Non-LoRA base parameters are unexpectedly trainable: {bad_trainable[:8]}")
    if not lora_trainable:
        raise RuntimeError("No trainable LoRA parameters found in model.")
    tied_ok = True
    if hasattr(model, "cfg") and getattr(model.cfg, "tie_embeddings", False):
        if hasattr(model, "lm_head") and hasattr(model, "token_emb"):
            tied_ok = model.lm_head.weight is model.token_emb.weight
            if not tied_ok:
                raise RuntimeError("Weight tying broken between token_emb.weight and lm_head.weight.")
    stats = count_parameters(model)
    stats["lora_tensor_count"] = len(lora_trainable)
    stats["tied_embeddings_intact"] = tied_ok
    return stats


def inject_lora(model: Any, cfg: LoRAConfig) -> Dict[str, Any]:
    """Inject `LoRALinear` into verified `nn.Linear` target modules of `GNNMTransformer` and freeze base weights."""
    _require_torch()
    targets = set(cfg.target_modules)
    excludes = set(cfg.exclude_modules)
    replaced: List[str] = []

    def _walk(parent: Any, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if child_name in excludes or full_name in excludes:
                continue
            if isinstance(child, LoRALinear):
                replaced.append(full_name)
                continue
            if isinstance(child, nn.Linear) and (child_name in targets or full_name in targets):
                wrapper = LoRALinear(child, r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout)
                setattr(parent, child_name, wrapper)
                replaced.append(full_name)
            else:
                _walk(child, full_name)

    _walk(model)
    if not replaced:
        raise ValueError(
            f"No nn.Linear modules matched target_modules={list(cfg.target_modules)}. "
            "Verify exact GNNMTransformer module names (w_q, w_k, w_v, w_o, w_gate, w_up, w_down)."
        )
    freeze_base_model(model)
    setattr(model, "_gnnm_lora_config", cfg)
    stats = verify_only_lora_trainable(model)
    stats["injected_modules"] = replaced
    stats["injected_count"] = len(replaced)
    return stats


def set_lora_enabled(model: Any, enabled: bool) -> int:
    """Toggle all `LoRALinear` modules on or off (enables Base vs Base+LoRA evaluation on the same model)."""
    _require_torch()
    count = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.enabled = bool(enabled)
            count += 1
    return count


def get_lora_parameters(model: Any) -> List[Any]:
    """Return only trainable LoRA parameters for the optimizer."""
    _require_torch()
    return [p for name, p in model.named_parameters() if p.requires_grad and (name.endswith(".lora_A") or name.endswith(".lora_B"))]


def extract_lora_state_dict(model: Any) -> Dict[str, Any]:
    """Extract only `lora_A` and `lora_B` tensors on CPU (zero base weights included)."""
    _require_torch()
    out: Dict[str, Any] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            out[f"{name}.lora_A"] = module.lora_A.detach().cpu().contiguous()
            out[f"{name}.lora_B"] = module.lora_B.detach().cpu().contiguous()
    if not out:
        raise RuntimeError("No LoRALinear modules found when extracting adapter state_dict.")
    return out


def save_lora_adapter(
    model: Any,
    cfg: LoRAConfig,
    output_dir: str | Path,
) -> Dict[str, Any]:
    """Atomically write `adapter_model.safetensors` and `adapter_config.json` to `output_dir`."""
    _require_torch()
    sf_torch = importlib.import_module("safetensors.torch")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = extract_lora_state_dict(model)

    with tempfile.TemporaryDirectory(dir=str(out_dir.parent)) as tmp:
        tmp_dir = Path(tmp)
        weights_tmp = tmp_dir / "adapter_model.safetensors"
        cfg_tmp = tmp_dir / "adapter_config.json"
        sf_torch.save_file(state, str(weights_tmp))
        cfg.save(cfg_tmp)

        weights_dst = out_dir / "adapter_model.safetensors"
        cfg_dst = out_dir / "adapter_config.json"
        os.replace(str(weights_tmp), str(weights_dst))
        os.replace(str(cfg_tmp), str(cfg_dst))

    weights_sha = _sha256_file(out_dir / "adapter_model.safetensors")
    cfg_sha = _sha256_file(out_dir / "adapter_config.json")
    return {
        "adapter_dir": str(out_dir),
        "adapter_model_sha256": weights_sha,
        "adapter_config_sha256": cfg_sha,
        "tensor_count": len(state),
        "adapter_parameters": sum(int(t.numel()) for t in state.values()),
    }


def load_lora_adapter(
    model: Any,
    adapter_dir: str | Path,
    *,
    strict_base_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Inject (if needed) and load LoRA adapter weights from `adapter_dir` into `model` without touching base weights."""
    _require_torch()
    sf_torch = importlib.import_module("safetensors.torch")
    ad = Path(adapter_dir)
    cfg_path = ad / "adapter_config.json"
    weights_path = ad / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Incomplete LoRA adapter directory (need adapter_config.json + adapter_model.safetensors): {ad}")

    cfg = LoRAConfig.load(cfg_path)
    if strict_base_sha256 and cfg.base_model_sha256 and cfg.base_model_sha256 != strict_base_sha256:
        raise RuntimeError(
            f"Adapter base_model_sha256 mismatch: adapter expects {cfg.base_model_sha256}, "
            f"loaded base is {strict_base_sha256}"
        )

    has_lora = any(isinstance(m, LoRALinear) for m in model.modules())
    if not has_lora:
        inject_lora(model, cfg)
    else:
        # Ensure existing LoRALinear ranks match cfg before loading
        for name, mod in model.named_modules():
            if isinstance(mod, LoRALinear) and mod.r != cfg.r:
                raise RuntimeError(
                    f"Loaded adapter rank r={cfg.r} does not match injected module '{name}' rank r={mod.r}. "
                    "Use a fresh base model or matching rank for adapter switching."
                )
            if isinstance(mod, LoRALinear):
                mod.alpha = cfg.alpha
                mod.scaling = cfg.scaling
                mod.enabled = True
        setattr(model, "_gnnm_lora_config", cfg)

    loaded = sf_torch.load_file(str(weights_path), device="cpu")
    loaded_count = 0
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            k_a = f"{name}.lora_A"
            k_b = f"{name}.lora_B"
            if k_a not in loaded or k_b not in loaded:
                raise KeyError(f"Missing adapter tensors for module '{name}' in {weights_path}")
            if tuple(loaded[k_a].shape) != tuple(module.lora_A.shape) or tuple(loaded[k_b].shape) != tuple(module.lora_B.shape):
                raise ValueError(
                    f"Shape mismatch for '{name}': expected A={tuple(module.lora_A.shape)} B={tuple(module.lora_B.shape)}, "
                    f"got A={tuple(loaded[k_a].shape)} B={tuple(loaded[k_b].shape)}"
                )
            with torch.no_grad():
                module.lora_A.copy_(loaded[k_a].to(device=module.lora_A.device, dtype=module.lora_A.dtype))
                module.lora_B.copy_(loaded[k_b].to(device=module.lora_B.device, dtype=module.lora_B.dtype))
            loaded_count += 2

    freeze_base_model(model)
    return {
        "adapter_dir": str(ad),
        "adapter_name": cfg.adapter_name,
        "r": cfg.r,
        "alpha": cfg.alpha,
        "loaded_tensors": loaded_count,
        "adapter_model_sha256": _sha256_file(weights_path),
    }


def swap_lora_adapter(
    model: Any,
    adapter_dir: str | Path,
    *,
    strict_base_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Switch active adapter weights on a model that already has LoRA injected (supports different ranks)."""
    _require_torch()
    ad = Path(adapter_dir)
    cfg = LoRAConfig.load(ad / "adapter_config.json")
    # Unwrap any existing LoRALinear back to frozen base_layer if rank/targets differ
    current_cfg: Optional[LoRAConfig] = getattr(model, "_gnnm_lora_config", None)
    if current_cfg is None or current_cfg.r != cfg.r or current_cfg.target_modules != cfg.target_modules:
        def _unwrap(parent: Any) -> None:
            for child_name, child in list(parent.named_children()):
                if isinstance(child, LoRALinear):
                    setattr(parent, child_name, child.base_layer)
                else:
                    _unwrap(child)
        _unwrap(model)
    return load_lora_adapter(model, adapter_dir, strict_base_sha256=strict_base_sha256)


def merge_lora_to_new_checkpoint(
    base_checkpoint_dir: str | Path,
    adapter_dir: str | Path,
    output_dir: str | Path,
) -> Dict[str, Any]:
    """Explicit copy-only merge of base weights + LoRA adapter into a NEW directory. Never modifies base_checkpoint_dir."""
    _require_torch()
    sf_torch = importlib.import_module("safetensors.torch")
    from gajahmada_ai.gnnm.config import GNNMConfig
    from gajahmada_ai.gnnm.model import GNNMTransformer

    base_dir = Path(base_checkpoint_dir).resolve()
    out_dir = Path(output_dir).resolve()
    if base_dir == out_dir:
        raise ValueError("output_dir must be a NEW directory; refusing to overwrite base_checkpoint_dir.")

    cfg = GNNMConfig.load(str(base_dir / "config.json"))
    model = GNNMTransformer(cfg)
    st_path = base_dir / "model.safetensors"
    pt_path = base_dir / "model.pt"
    if st_path.is_file():
        sd = sf_torch.load_file(str(st_path), device="cpu")
        base_sha = _sha256_file(st_path)
    elif pt_path.is_file():
        sd = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        base_sha = _sha256_file(pt_path)
    else:
        raise FileNotFoundError(f"Base weights not found in {base_dir}")

    model.load_state_dict(sd, strict=False)
    if cfg.tie_embeddings:
        model.lm_head.weight = model.token_emb.weight

    load_lora_adapter(model, adapter_dir, strict_base_sha256=base_sha)

    merged_sd: Dict[str, Any] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            merged_sd[f"{name}.weight"] = module.merged_weight().cpu().contiguous()
            if module.bias is not None:
                merged_sd[f"{name}.bias"] = module.bias.detach().cpu().contiguous()
    for k, v in model.state_dict().items():
        if ".lora_A" in k or ".lora_B" in k or ".base_layer." in k:
            continue
        if cfg.tie_embeddings and k == "lm_head.weight":
            continue
        if k not in merged_sd:
            merged_sd[k] = v.detach().cpu().contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    sf_torch.save_file(merged_sd, str(out_dir / "model.safetensors"))
    cfg.save(str(out_dir / "config.json"))
    if (base_dir / "tokenizer.json").is_file():
        shutil.copy2(str(base_dir / "tokenizer.json"), str(out_dir / "tokenizer.json"))
    merged_sha = _sha256_file(out_dir / "model.safetensors")
    meta = {
        "merged_from_base": str(base_dir),
        "base_model_sha256": base_sha,
        "merged_from_adapter": str(Path(adapter_dir).resolve()),
        "merged_model_sha256": merged_sha,
    }
    (out_dir / "merge_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


__all__ = [
    "DEFAULT_GNNM_LORA_EXCLUDES",
    "DEFAULT_GNNM_LORA_TARGETS",
    "LoRAConfig",
    "LoRALinear",
    "count_parameters",
    "extract_lora_state_dict",
    "freeze_base_model",
    "get_lora_parameters",
    "inject_lora",
    "load_lora_adapter",
    "merge_lora_to_new_checkpoint",
    "save_lora_adapter",
    "set_lora_enabled",
    "swap_lora_adapter",
    "verify_only_lora_trainable",
]
