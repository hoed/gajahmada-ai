"""
Binary Safetensors Verification, Sharding, Compression & Aggregation (`Phase 4`).

Replaces unscalable JSON float arrays with binary `.safetensors` tensor transport,
supporting zlib compression, tensor sharding, structural/NaN/Inf/magnitude verification,
and 5 collaborative aggregation strategies:
- `fedavg`: sample-weighted Federated Averaging
- `fedprox`: sample-weighted FedAvg with proximal regularization metadata (`mu`)
- `coordinate_median`: coordinate-wise median across node updates
- `trimmed_mean`: coordinate-wise trimmed mean with configurable `trim_ratio`
- `validation_weighted`: weighted by sample_count * independent validation score
"""
from __future__ import annotations

import gzip
import hashlib
import math
import os
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

from gajahmada_ai.gnnm.model import HAS_TORCH, torch
from gajahmada_ai.gnnm.recovery import (
    inspect_safetensors_header,
    load_safetensors_state_dict,
    save_safetensors_state_dict,
    sha256_file,
)

AGGREGATION_STRATEGIES: Tuple[str, ...] = (
    "fedavg",
    "fedprox",
    "coordinate_median",
    "trimmed_mean",
    "validation_weighted",
)


class SafetensorsUpdateError(ValueError):
    """Raised when a collaborative Safetensors update fails verification."""

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


def compute_safetensors_delta(
    base_checkpoint_dir: str,
    updated_state_dict: Dict[str, Any],
    output_delta_path: str,
    *,
    compress_gzip: bool = False,
    metadata: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Compute `updated - base` tensor deltas and save as binary `.safetensors` (optionally `.gz`)."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to compute Safetensors weight deltas.")
    base_sd = load_checkpoint_weights_any(base_checkpoint_dir, device="cpu")
    delta_sd: Dict[str, Any] = {}
    l2_sq = 0.0
    max_abs = 0.0
    param_count = 0

    for name, base_t in base_sd.items():
        if name not in updated_state_dict:
            raise SafetensorsUpdateError("MISSING_TENSOR", f"Updated state_dict missing tensor '{name}'.")
        upd_t = updated_state_dict[name].detach().cpu()
        if list(upd_t.shape) != list(base_t.shape):
            raise SafetensorsUpdateError(
                "SHAPE_MISMATCH", f"Tensor '{name}' shape {list(upd_t.shape)} != base {list(base_t.shape)}."
            )
        diff = upd_t.to(torch.float32) - base_t.detach().cpu().to(torch.float32)
        if not bool(torch.isfinite(diff).all()):
            raise SafetensorsUpdateError("NON_FINITE_DELTA", f"Delta tensor '{name}' contains NaN or Inf.")
        l2_sq += float(torch.sum(diff * diff).item())
        if diff.numel() > 0:
            max_abs = max(max_abs, float(diff.abs().max().item()))
        param_count += int(diff.numel())
        delta_sd[name] = diff.to(base_t.dtype if base_t.is_floating_point() else torch.float32)

    st_sha = save_safetensors_state_dict(delta_sd, output_delta_path, metadata=metadata)
    final_path = output_delta_path
    final_sha = st_sha
    if compress_gzip:
        gz_path = output_delta_path + ".gz"
        with open(output_delta_path, "rb") as src, gzip.open(gz_path, "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
        final_path = gz_path
        final_sha = sha256_file(gz_path)

    return {
        "safetensors_path": output_delta_path,
        "safetensors_sha256": st_sha,
        "transport_path": final_path,
        "transport_sha256": final_sha,
        "compressed": compress_gzip,
        "parameter_count": param_count,
        "l2_norm": round(math.sqrt(l2_sq), 6),
        "max_abs_delta": round(max_abs, 6),
    }


def decompress_if_gzip(input_path: str, output_safetensors_path: str) -> str:
    if input_path.endswith(".gz"):
        os.makedirs(os.path.dirname(os.path.abspath(output_safetensors_path)), exist_ok=True)
        with gzip.open(input_path, "rb") as src, open(output_safetensors_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
        return output_safetensors_path
    return input_path


def load_checkpoint_weights_any(checkpoint_dir: str, device: str = "cpu") -> Dict[str, Any]:
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to load checkpoint weights.")
    st_path = os.path.join(checkpoint_dir, "model.safetensors")
    pt_path = os.path.join(checkpoint_dir, "model.pt")
    if os.path.isfile(st_path):
        return load_safetensors_state_dict(st_path, device=device)
    if os.path.isfile(pt_path):
        return torch.load(pt_path, map_location=device, weights_only=True)
    raise FileNotFoundError(f"No model.safetensors or model.pt found in {checkpoint_dir}")


def verify_safetensors_delta_against_base(
    delta_path: str,
    base_checkpoint_dir: str,
    *,
    max_l2_norm: float = 100.0,
    max_abs_element: float = 10.0,
) -> Dict[str, Any]:
    """
    Strictly verify a binary `.safetensors` update against the round's base checkpoint:
    - Safetensors binary header integrity
    - Exact tensor names, shapes, and parameter count
    - Finite values (no NaN / Inf)
    - L2 norm and max-abs anomaly bounds
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required to verify Safetensors deltas.")
    header_info = inspect_safetensors_header(delta_path)
    base_sd = load_checkpoint_weights_any(base_checkpoint_dir, device="cpu")
    delta_sd = load_safetensors_state_dict(delta_path, device="cpu")

    if set(delta_sd.keys()) != set(base_sd.keys()):
        missing = sorted(set(base_sd.keys()) - set(delta_sd.keys()))
        extra = sorted(set(delta_sd.keys()) - set(base_sd.keys()))
        raise SafetensorsUpdateError(
            "ARCHITECTURE_KEY_MISMATCH",
            f"Tensor keys differ from base checkpoint (missing={missing[:4]}, extra={extra[:4]}).",
        )

    l2_sq = 0.0
    max_abs = 0.0
    total_params = 0
    for k, base_t in base_sd.items():
        d_t = delta_sd[k]
        if list(d_t.shape) != list(base_t.shape):
            raise SafetensorsUpdateError(
                "TENSOR_SHAPE_MISMATCH",
                f"Tensor '{k}' shape {list(d_t.shape)} != base {list(base_t.shape)}.",
            )
        if d_t.is_floating_point() and not bool(torch.isfinite(d_t).all()):
            raise SafetensorsUpdateError("NAN_OR_INF_DETECTED", f"Tensor '{k}' contains NaN or Inf.")
        d_f = d_t.to(torch.float32)
        l2_sq += float(torch.sum(d_f * d_f).item())
        if d_f.numel() > 0:
            max_abs = max(max_abs, float(d_f.abs().max().item()))
        total_params += int(d_f.numel())

    l2_norm = math.sqrt(l2_sq)
    if not math.isfinite(l2_norm) or l2_norm > max_l2_norm:
        raise SafetensorsUpdateError(
            "ANOMALY_L2_NORM",
            f"Update L2 norm {l2_norm:.4f} exceeds max allowed {max_l2_norm:.4f}.",
        )
    if max_abs > max_abs_element:
        raise SafetensorsUpdateError(
            "ANOMALY_MAX_ELEMENT",
            f"Update max abs element {max_abs:.4f} exceeds max allowed {max_abs_element:.4f}.",
        )

    return {
        "verified": True,
        "tensor_count": len(delta_sd),
        "parameter_count": total_params,
        "l2_norm": round(l2_norm, 6),
        "max_abs_element": round(max_abs, 6),
        "delta_sha256": sha256_file(delta_path),
        "header_bytes": header_info["header_len"],
    }


def aggregate_safetensors_deltas(
    *,
    base_checkpoint_dir: str,
    delta_entries: Sequence[Dict[str, Any]],
    output_checkpoint_dir: str,
    strategy: str = "fedavg",
    trim_ratio: float = 0.2,
    fedprox_mu: float = 0.01,
) -> Dict[str, Any]:
    """
    Aggregate verified `.safetensors` deltas onto `base_checkpoint_dir` and write the
    aggregated candidate checkpoint (`model.safetensors` + `model.pt` + `config.json` + `tokenizer.json`).

    Each entry in `delta_entries` requires:
      `{"delta_path": str, "sample_count": int, "node_id": str, "val_score": Optional[float]}`
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for Safetensors aggregation.")
    if strategy not in AGGREGATION_STRATEGIES:
        raise SafetensorsUpdateError("UNKNOWN_STRATEGY", f"Unsupported strategy '{strategy}'.")
    if not delta_entries:
        raise SafetensorsUpdateError("NO_DELTAS", "Cannot aggregate 0 verified updates.")

    base_sd = load_checkpoint_weights_any(base_checkpoint_dir, device="cpu")
    loaded_deltas = [load_safetensors_state_dict(e["delta_path"], device="cpu") for e in delta_entries]

    # Compute normalized aggregation weights
    raw_weights: List[float] = []
    for e in delta_entries:
        samples = max(1.0, float(e.get("sample_count", 1)))
        if strategy == "validation_weighted":
            val_sc = max(0.05, float(e.get("val_score") if e.get("val_score") is not None else 1.0))
            raw_weights.append(samples * val_sc)
        else:
            raw_weights.append(samples)
    w_sum = sum(raw_weights) or 1.0
    norm_weights = [w / w_sum for w in raw_weights]

    aggregated_sd: Dict[str, Any] = {}
    for k, base_t in base_sd.items():
        if not base_t.is_floating_point():
            aggregated_sd[k] = base_t.clone()
            continue
        stacked = torch.stack([d[k].to(torch.float32) for d in loaded_deltas], dim=0)
        if strategy in ("fedavg", "fedprox", "validation_weighted"):
            w_tensor = torch.tensor(norm_weights, dtype=torch.float32).view(-1, *([1] * (stacked.ndim - 1)))
            agg_delta = torch.sum(stacked * w_tensor, dim=0)
        elif strategy == "coordinate_median":
            agg_delta = torch.median(stacked, dim=0).values
        elif strategy == "trimmed_mean":
            n = stacked.shape[0]
            k_trim = int(math.floor(n * max(0.0, min(0.45, trim_ratio))))
            if n - 2 * k_trim >= 1 and k_trim > 0:
                sorted_t, _ = torch.sort(stacked, dim=0)
                agg_delta = torch.mean(sorted_t[k_trim : n - k_trim], dim=0)
            else:
                agg_delta = torch.mean(stacked, dim=0)
        else:
            agg_delta = torch.mean(stacked, dim=0)

        new_t = (base_t.to(torch.float32) + agg_delta).to(base_t.dtype)
        if not bool(torch.isfinite(new_t).all()):
            raise SafetensorsUpdateError("AGGREGATION_NON_FINITE", f"Aggregated tensor '{k}' became non-finite.")
        aggregated_sd[k] = new_t

    os.makedirs(output_checkpoint_dir, exist_ok=True)
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab_metadata.json"):
        src = os.path.join(base_checkpoint_dir, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(output_checkpoint_dir, fname))

    st_out = os.path.join(output_checkpoint_dir, "model.safetensors")
    st_sha = save_safetensors_state_dict(
        aggregated_sd,
        st_out,
        metadata={"aggregation_strategy": strategy, "contributor_count": str(len(delta_entries))},
    )
    pt_out = os.path.join(output_checkpoint_dir, "model.pt")
    torch.save(aggregated_sd, pt_out)
    pt_sha = sha256_file(pt_out)

    return {
        "strategy": strategy,
        "fedprox_mu": fedprox_mu if strategy == "fedprox" else None,
        "contributor_count": len(delta_entries),
        "contributors": [e.get("node_id") for e in delta_entries],
        "weights": [round(w, 6) for w in norm_weights],
        "output_checkpoint_dir": os.path.abspath(output_checkpoint_dir),
        "safetensors_sha256": st_sha,
        "model_pt_sha256": pt_sha,
    }
