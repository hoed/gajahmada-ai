#!/usr/bin/env python3
"""
Function-preserving Weight Upcycling: GNNM-BumbleCore-300M -> GNNM-OptiCore-1B.

Transfers learned representations from an existing BumbleCore-300M checkpoint
(`model.safetensors` or `model.pt` + `tokenizer.json`) into the 1.06B-parameter
`OPTICORE-1B` architecture (`vocab_size=32000, d_model=2048, n_layers=22,
n_heads=16, n_kv_heads=4, d_ff=5632, max_seq_len=4096`) while preserving
compatibility with the GajahMada Rust `opticore-engine` (`safetensors` +
`tokenizer.json` + `config.json`).

Usage:
    python scripts/upcycle_bumblecore_to_opticore_1b.py \
        --source-dir ./models/bumblecore-300m-export \
        --output-dir ./models/opticore-1b-init
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gajahmada_ai.gnnm.config import GNNM_PRESETS, GNNMConfig


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_source_state_dict(source_dir: Path, torch: Any) -> Dict[str, Any]:
    sf_path = source_dir / "model.safetensors"
    pt_path = source_dir / "model.pt"
    if sf_path.is_file():
        sf_torch = importlib.import_module("safetensors.torch")
        return dict(sf_torch.load_file(str(sf_path), device="cpu"))
    if pt_path.is_file():
        payload = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and "model_state_dict" in payload:
            return dict(payload["model_state_dict"])
        if isinstance(payload, dict):
            return dict(payload)
    raise FileNotFoundError(f"No model.safetensors or model.pt found in {source_dir}")


def _expand_1d(src: Any, target_len: int, torch: Any) -> Any:
    """Tile/scale 1D RMSNorm vector cleanly to target_len."""
    src_f = src.detach().float()
    if src_f.numel() == target_len:
        return src_f.clone()
    out = torch.ones(target_len, dtype=torch.float32)
    copy_len = min(src_f.numel(), target_len)
    out[:copy_len] = src_f[:copy_len]
    if target_len > copy_len:
        # Mirror remaining norm weights from the source vector so scale stays matched
        reps = (target_len - copy_len + copy_len - 1) // copy_len
        extra = src_f.repeat(reps)[: target_len - copy_len]
        out[copy_len:] = extra
    return out


def _expand_linear_weight(
    src: Any,
    target_shape: Tuple[int, int],
    torch: Any,
    *,
    noise_std: float = 1e-4,
    generator: Any = None,
) -> Any:
    """
    Expand a 2D weight matrix `[out_dim, in_dim]` from 300M to 1B dimensions.
    Preserves the top-left 300M subspace and initializes the expanded width
    with variance-scaled replication + tiny symmetry-breaking noise.
    """
    src_f = src.detach().float()
    out_t, in_t = target_shape
    out_s, in_s = src_f.shape
    if (out_t, in_t) == (out_s, in_s):
        return src_f.clone()

    # Preserve function in the shared subspace while scaling inputs for doubled width
    scale = (in_s / max(1, in_t)) ** 0.5
    dst = torch.zeros((out_t, in_t), dtype=torch.float32)
    rows = min(out_t, out_s)
    cols = min(in_t, in_s)
    dst[:rows, :cols] = src_f[:rows, :cols] * scale

    if out_t > rows:
        # Tile source rows into expanded output channels with small noise
        extra_rows = out_t - rows
        tiled = src_f[:rows, :cols].repeat((extra_rows + rows - 1) // rows, 1)[:extra_rows]
        dst[rows:, :cols] = tiled * scale
    if in_t > cols:
        extra_cols = in_t - cols
        tiled_cols = dst[:, :cols].repeat(1, (extra_cols + cols - 1) // cols)[:, :extra_cols]
        dst[:, cols:] = tiled_cols

    if noise_std > 0:
        noise = torch.randn(dst.shape, dtype=torch.float32, generator=generator) * noise_std
        # Keep top-left core exact, perturb only newly expanded regions to break symmetry
        noise[:rows, :cols] = 0.0
        dst = dst + noise
    return dst


def _expand_embedding(
    src: Any,
    target_shape: Tuple[int, int],
    torch: Any,
    *,
    noise_std: float = 1e-4,
    generator: Any = None,
) -> Any:
    src_f = src.detach().float()
    v_t, d_t = target_shape
    v_s, d_s = src_f.shape
    dst = torch.zeros((v_t, d_t), dtype=torch.float32)
    v_copy = min(v_t, v_s)
    d_copy = min(d_t, d_s)
    dst[:v_copy, :d_copy] = src_f[:v_copy, :d_copy]
    if d_t > d_copy:
        reps = (d_t - d_copy + d_copy - 1) // d_copy
        dst[:v_copy, d_copy:] = src_f[:v_copy, :d_copy].repeat(1, reps)[:, : d_t - d_copy]
        if noise_std > 0:
            dst[:v_copy, d_copy:] += torch.randn((v_copy, d_t - d_copy), generator=generator) * noise_std
    if v_t > v_copy:
        dst[v_copy:, :] = torch.randn((v_t - v_copy, d_t), generator=generator) * 0.02
    return dst


def upcycle_300m_to_opticore_1b(
    source_dir: Path,
    output_dir: Path,
    *,
    precision: str = "bf16",
    seed: int = 42,
    noise_std: float = 1e-4,
    smoke: bool = False,
) -> Dict[str, Any]:
    torch = importlib.import_module("torch")
    sf_torch = importlib.import_module("safetensors.torch")
    from gajahmada_ai.gnnm.model import GNNMTransformer

    if smoke:
        src_cfg = GNNMConfig(
            name="GNNM-BumbleCore-Smoke",
            family="BUMBLECORE",
            vocab_size=512,
            d_model=128,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            d_ff=384,
            max_seq_len=128,
            precision="fp32",
        )
        dst_cfg = GNNMConfig(
            name="GNNM-OptiCore-1B-Smoke",
            family="OPTICORE",
            vocab_size=512,
            d_model=256,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            d_ff=768,
            max_seq_len=256,
            precision=precision,
        )
    else:
        src_cfg_path = source_dir / "config.json"
        if src_cfg_path.is_file():
            src_cfg = GNNMConfig.load(str(src_cfg_path))
        else:
            src_cfg = GNNM_PRESETS["BUMBLECORE-300M"]
        dst_cfg = GNNM_PRESETS["OPTICORE-1B"]

    src_sd = _load_source_state_dict(source_dir, torch)
    target_model = GNNMTransformer(dst_cfg)
    target_sd = target_model.state_dict()
    gen = torch.Generator().manual_seed(seed)

    adapted: Dict[str, Any] = {}
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]

    for key, tgt_tensor in target_sd.items():
        if key == "lm_head.weight" and dst_cfg.tie_embeddings:
            continue
        if key in src_sd:
            s_tensor = src_sd[key]
        else:
            # Map layer index safely if target n_layers != source n_layers
            s_tensor = None
            if key.startswith("layers."):
                parts = key.split(".")
                layer_idx = int(parts[1])
                mapped_idx = min(layer_idx, max(0, src_cfg.n_layers - 1))
                mapped_key = ".".join(["layers", str(mapped_idx)] + parts[2:])
                s_tensor = src_sd.get(mapped_key)

        if s_tensor is None:
            adapted[key] = tgt_tensor.detach().to(dtype=dtype)
            continue

        if key == "token_emb.weight":
            expanded = _expand_embedding(
                s_tensor, tuple(tgt_tensor.shape), torch, noise_std=noise_std, generator=gen
            )
        elif s_tensor.ndim == 1:
            expanded = _expand_1d(s_tensor, tgt_tensor.numel(), torch)
        elif s_tensor.ndim == 2:
            expanded = _expand_linear_weight(
                s_tensor, tuple(tgt_tensor.shape), torch, noise_std=noise_std, generator=gen
            )
        else:
            expanded = tgt_tensor.detach().float()
        adapted[key] = expanded.to(dtype=dtype).contiguous()

    output_dir.mkdir(parents=True, exist_ok=True)
    sf_out = output_dir / "model.safetensors"
    sf_torch.save_file(adapted, str(sf_out), metadata={"format": "pt", "model": dst_cfg.name})

    cfg_dict = dst_cfg.to_dict()
    cfg_dict["precision"] = precision
    cfg_dict["adapted_from"] = src_cfg.name
    cfg_dict["runtime_target"] = "opticore-rust-engine"
    cfg_path = output_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

    tok_src = source_dir / "tokenizer.json"
    tok_dst = output_dir / "tokenizer.json"
    if tok_src.is_file():
        shutil.copy2(tok_src, tok_dst)

    meta = {
        "model_name": dst_cfg.name,
        "model_id": "gnnm-opticore-1b",
        "family": dst_cfg.family,
        "adapted_from": src_cfg.name,
        "source_dir": str(source_dir),
        "exact_parameters": dst_cfg.estimate_parameters(),
        "precision": precision,
        "model_sha256": _sha256_file(sf_out),
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (output_dir / "release_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Upcycle BumbleCore-300M checkpoint into OptiCore-1B.")
    parser.add_argument("--source-dir", default="./models/bumblecore-300m-export", help="Source 300M export directory")
    parser.add_argument("--output-dir", default="./models/opticore-1b-init", help="Target OptiCore-1B directory")
    parser.add_argument("--precision", default="bf16", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-std", type=float, default=1e-4)
    parser.add_argument("--smoke", action="store_true", help="Run tiny smoke-sized expansion for testing")
    args = parser.parse_args()

    meta = upcycle_300m_to_opticore_1b(
        Path(args.source_dir),
        Path(args.output_dir),
        precision=args.precision,
        seed=args.seed,
        noise_std=args.noise_std,
        smoke=args.smoke,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
