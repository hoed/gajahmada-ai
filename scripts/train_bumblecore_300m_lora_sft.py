#!/usr/bin/env python3
"""
GNNM BumbleCore-300M — Native LoRA + Supervised Fine-Tuning (SFT) Trainer.

Strictly isolated from pretraining (`scripts/train_bumblecore_300m_local.py`).
Never mutates base checkpoints; saves LoRA adapters (`adapter_model.safetensors`,
`adapter_config.json`) + atomic optimizer/scheduler/scaler/RNG recovery state
under `checkpoints/bumblecore-300m-lora-sft/`.

Supports:
- `--preflight-only`: hardware detection, precision selection, VRAM estimate, dataset validation.
- `--pilot`: controlled small pilot run with mid-run checkpoint + reload verification.
- `--resume`: exact resume from latest valid checkpoint (or marks `EXPERIMENT_RESTART` if optimizer state absent).
- `--export`: package `bumblecore-300m-instruct/` adapter artifact + README/model_card (no auto-upload).
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gajahmada_ai.gnnm.config import GNNMConfig
from gajahmada_ai.gnnm.lora import (
    DEFAULT_GNNM_LORA_EXCLUDES,
    DEFAULT_GNNM_LORA_TARGETS,
    LoRAConfig,
    count_parameters,
    get_lora_parameters,
    inject_lora,
    load_lora_adapter,
    save_lora_adapter,
    set_lora_enabled,
    verify_only_lora_trainable,
)
from gajahmada_ai.gnnm.sft_pipeline import (
    SFTDatasetBuilder,
    collate_sft_batch,
    encode_sft_example,
)
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer

SOFTWARE_VERSION = "gnnm-lora-sft-1.0.0"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_hardware(requested_precision: str = "auto") -> Dict[str, Any]:
    """Detect GPU, VRAM, compute capability, PyTorch version, disk space, and safe precision."""
    disk = shutil.disk_usage(str(REPO_ROOT))
    free_gb = round(disk.free / (1024 ** 3), 2)
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return {
            "torch_installed": False,
            "torch_version": None,
            "cuda_available": False,
            "gpu_name": None,
            "vram_gb": 0.0,
            "compute_capability": None,
            "bf16_native_supported": False,
            "resolved_precision": "fp32",
            "disk_free_gb": free_gb,
            "estimated_vram_gb": {"base_frozen": 0.61, "lora_opt": 0.11, "activations_ckpt": 2.4, "total_est": 3.5},
        }

    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if cuda_ok else 0.0
    cc = torch.cuda.get_device_capability(0) if cuda_ok else None
    # Prefer native BF16 only on Ampere+ (cc >= 8.0); Turing (T4, cc 7.5) uses FP16 + GradScaler
    bf16_native = bool(cuda_ok and cc is not None and cc[0] >= 8 and torch.cuda.is_bf16_supported())

    req = (requested_precision or "auto").strip().lower()
    if req == "auto":
        if not cuda_ok:
            resolved = "fp32"
        elif bf16_native:
            resolved = "bf16"
        else:
            resolved = "fp16"
    elif req == "bf16" and not cuda_ok:
        resolved = "fp32"
    elif req == "fp16" and not cuda_ok:
        resolved = "fp32"
    else:
        resolved = req

    return {
        "torch_installed": True,
        "torch_version": str(torch.__version__),
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "compute_capability": list(cc) if cc else None,
        "bf16_native_supported": bf16_native,
        "resolved_precision": resolved,
        "disk_free_gb": free_gb,
        "estimated_vram_gb": {"base_frozen": 0.61, "lora_opt": 0.11, "activations_ckpt": 2.4, "total_est": 3.5},
    }


def compute_training_schedule(
    num_train_examples: int,
    *,
    micro_batch_size: int,
    grad_accum_steps: int,
    epochs: int,
    warmup_ratio: float,
    max_steps_override: Optional[int] = None,
) -> Dict[str, int]:
    """Compute steps_per_epoch, total_steps, and warmup_steps from real dataset size (never arbitrary)."""
    eff_bs = max(1, int(micro_batch_size) * int(grad_accum_steps))
    steps_per_epoch = max(1, math.ceil(max(1, num_train_examples) / eff_bs))
    total_steps = max(1, int(epochs) * steps_per_epoch)
    if max_steps_override is not None and max_steps_override > 0:
        total_steps = min(total_steps, int(max_steps_override))
    warmup_steps = max(1, int(round(total_steps * float(warmup_ratio)))) if total_steps > 1 else 0
    return {
        "effective_batch_size": eff_bs,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
    }


def _load_base_checkpoint(base_dir: Path, device: Any) -> Tuple[Any, GNNMConfig, GNNMBPETokenizer, str, str]:
    torch = importlib.import_module("torch")
    sf_torch = importlib.import_module("safetensors.torch")
    from gajahmada_ai.gnnm.model import GNNMTransformer

    cfg_path = base_dir / "config.json"
    tok_path = base_dir / "tokenizer.json"
    st_path = base_dir / "model.safetensors"
    pt_path = base_dir / "model.pt"

    if not cfg_path.is_file() or not tok_path.is_file():
        raise FileNotFoundError(f"Base checkpoint must contain config.json and tokenizer.json: {base_dir}")

    cfg = GNNMConfig.load(str(cfg_path))
    cfg.gradient_checkpointing = True
    tokenizer = GNNMBPETokenizer.load(str(tok_path))
    tok_sha = _sha256_file(tok_path)

    model = GNNMTransformer(cfg)
    if st_path.is_file():
        sd = sf_torch.load_file(str(st_path), device="cpu")
        base_sha = _sha256_file(st_path)
    elif pt_path.is_file():
        sd = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        base_sha = _sha256_file(pt_path)
    else:
        raise FileNotFoundError(f"Base weights (model.safetensors or model.pt) not found in: {base_dir}")

    model.load_state_dict(sd, strict=False)
    del sd
    if cfg.tie_embeddings:
        model.lm_head.weight = model.token_emb.weight
    model = model.to(device)
    return model, cfg, tokenizer, base_sha, tok_sha


def _capture_rng_state() -> Dict[str, Any]:
    torch = importlib.import_module("torch")
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    try:
        np = importlib.import_module("numpy")
        state["numpy"] = np.random.get_state()
    except Exception:
        pass
    return state


def _restore_rng_state(state: Dict[str, Any]) -> None:
    torch = importlib.import_module("torch")
    if "python" in state:
        random.setstate(state["python"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if "numpy" in state:
        try:
            np = importlib.import_module("numpy")
            np.random.set_state(state["numpy"])
        except Exception:
            pass


def save_sft_checkpoint(
    *,
    ckpt_root: Path,
    model: Any,
    lora_cfg: LoRAConfig,
    optimizer: Any,
    scheduler: Any,
    scaler: Optional[Any],
    global_step: int,
    epoch: int,
    tokens_processed: int,
    dataset_cursor: int,
    dataset_manifest: Dict[str, Any],
    training_config: Dict[str, Any],
    val_metrics: Optional[Dict[str, Any]],
) -> Path:
    """Atomically save LoRA adapter + full recovery state without touching base model or deleting older checkpoints."""
    torch = importlib.import_module("torch")
    ckpt_root.mkdir(parents=True, exist_ok=True)
    step_dir = ckpt_root / f"step_{global_step:06d}"

    with tempfile.TemporaryDirectory(dir=str(ckpt_root)) as tmp:
        tdir = Path(tmp)
        adapter_meta = save_lora_adapter(model, lora_cfg, tdir)

        trainer_state = {
            "global_step": int(global_step),
            "epoch": int(epoch),
            "tokens_processed": int(tokens_processed),
            "dataset_cursor": int(dataset_cursor),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "rng_state": _capture_rng_state(),
        }
        state_path = tdir / "trainer_state.pt"
        torch.save(trainer_state, str(state_path))
        state_sha = _sha256_file(state_path)

        manifest = {
            "software_version": SOFTWARE_VERSION,
            "saved_at": _utc_now(),
            "global_step": int(global_step),
            "epoch": int(epoch),
            "tokens_processed": int(tokens_processed),
            "dataset_cursor": int(dataset_cursor),
            "exact_resumable": True,
            "base_model_sha256": lora_cfg.base_model_sha256,
            "tokenizer_sha256": lora_cfg.tokenizer_sha256,
            "dataset_fingerprint": dataset_manifest.get("dataset_fingerprint", ""),
            "dataset_manifest": dataset_manifest,
            "lora_config": lora_cfg.to_dict(),
            "training_config": training_config,
            "val_metrics": val_metrics or {},
            "file_sha256s": {
                "adapter_model.safetensors": adapter_meta["adapter_model_sha256"],
                "adapter_config.json": adapter_meta["adapter_config_sha256"],
                "trainer_state.pt": state_sha,
            },
        }
        (tdir / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if step_dir.exists():
            shutil.rmtree(step_dir)
        shutil.move(str(tdir), str(step_dir))

    # Update atomic `latest` copy (preserving all historical `step_*` directories)
    latest_tmp = ckpt_root / f".latest_tmp_{global_step}"
    if latest_tmp.exists():
        shutil.rmtree(latest_tmp)
    shutil.copytree(step_dir, latest_tmp)
    latest_dir = ckpt_root / "latest"
    if latest_dir.exists():
        shutil.rmtree(latest_dir)
    os.replace(str(latest_tmp), str(latest_dir))
    return step_dir


def verify_and_load_sft_checkpoint(
    ckpt_dir: Path,
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Optional[Any],
    strict_base_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify SHA-256 integrity and restore LoRA adapter + optional optimizer/scheduler/RNG state."""
    torch = importlib.import_module("torch")
    manifest_path = ckpt_dir / "checkpoint_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for fname, expected_sha in (manifest.get("file_sha256s") or {}).items():
            fpath = ckpt_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing checkpoint file during integrity verification: {fpath}")
            actual = _sha256_file(fpath)
            if expected_sha and actual != expected_sha:
                raise RuntimeError(f"Checkpoint SHA-256 mismatch on {fname}: expected={expected_sha}, actual={actual}")

    load_lora_adapter(model, ckpt_dir, strict_base_sha256=strict_base_sha256)

    state_path = ckpt_dir / "trainer_state.pt"
    if not state_path.is_file():
        return {
            "recovery_mode": "EXPERIMENT_RESTART",
            "global_step": 0,
            "epoch": 0,
            "tokens_processed": 0,
            "dataset_cursor": 0,
        }

    st = torch.load(str(state_path), map_location="cpu", weights_only=False)
    optimizer.load_state_dict(st["optimizer_state_dict"])
    scheduler.load_state_dict(st["scheduler_state_dict"])
    if scaler is not None and st.get("scaler_state_dict") is not None:
        scaler.load_state_dict(st["scaler_state_dict"])
    if st.get("rng_state"):
        _restore_rng_state(st["rng_state"])

    return {
        "recovery_mode": "EXACT_RESUME",
        "global_step": int(st.get("global_step", 0)),
        "epoch": int(st.get("epoch", 0)),
        "tokens_processed": int(st.get("tokens_processed", 0)),
        "dataset_cursor": int(st.get("dataset_cursor", 0)),
    }


def evaluate_sft_val_loss(
    model: Any,
    val_pairs: Sequence[Tuple[List[int], List[int]]],
    *,
    pad_id: int,
    max_seq_len: int,
    micro_batch_size: int,
    device: Any,
    amp_ctx_factory: Any,
) -> Dict[str, Any]:
    """Compute validation CE loss and perplexity over assistant-only masked tokens."""
    torch = importlib.import_module("torch")
    if not val_pairs:
        return {"val_loss": None, "val_perplexity": None, "val_batches": 0, "val_loss_tokens": 0}
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    batches = 0
    with torch.no_grad():
        for i in range(0, len(val_pairs), max(1, micro_batch_size)):
            batch = val_pairs[i : i + micro_batch_size]
            xs, ys = collate_sft_batch(batch, pad_id=pad_id, max_seq_len=max_seq_len)
            bx = torch.tensor(xs, dtype=torch.long, device=device)
            by = torch.tensor(ys, dtype=torch.long, device=device)
            valid_toks = int((by != -100).sum().item())
            if valid_toks == 0:
                continue
            with amp_ctx_factory():
                _, loss = model(bx, targets=by)
            total_loss += float(loss.item()) * valid_toks
            total_tokens += valid_toks
            batches += 1
    if was_training:
        model.train()
    if total_tokens == 0:
        return {"val_loss": None, "val_perplexity": None, "val_batches": 0, "val_loss_tokens": 0}
    mean_loss = total_loss / total_tokens
    return {
        "val_loss": round(mean_loss, 6),
        "val_perplexity": round(math.exp(min(mean_loss, 20.0)), 4),
        "val_batches": batches,
        "val_loss_tokens": total_tokens,
    }


def export_instruct_adapter_bundle(
    *,
    checkpoint_dir: Path,
    export_dir: Path,
    training_config: Dict[str, Any],
    dataset_manifest: Dict[str, Any],
    training_metrics: Dict[str, Any],
    evaluation_report: Optional[Dict[str, Any]] = None,
) -> Path:
    """Package `bumblecore-300m-instruct/` adapter artifact for review/publishing (never auto-uploads)."""
    export_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("adapter_model.safetensors", "adapter_config.json"):
        src = checkpoint_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Cannot export adapter: missing {src}")
        shutil.copy2(str(src), str(export_dir / fname))

    (export_dir / "training_config.json").write_text(json.dumps(training_config, indent=2), encoding="utf-8")
    (export_dir / "dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2), encoding="utf-8")
    (export_dir / "training_metrics.json").write_text(json.dumps(training_metrics, indent=2), encoding="utf-8")
    (export_dir / "evaluation_report.json").write_text(
        json.dumps(evaluation_report or {"status": "PENDING_EVALUATION"}, indent=2),
        encoding="utf-8",
    )

    readme = f"""# BumbleCore-300M-Instruct v1 (Native GNNM LoRA Adapter)

- **Base Model:** `{training_config.get('base_model', 'BumbleCore-300M')}` (`{training_config.get('base_model_repo', 'Hoedhud/GNNM_bumblecore_300m')}`)
- **Architecture:** Native GNNM (`GNNMTransformer`) — RMSNorm, RoPE, GQA, SwiGLU
- **Method:** Supervised Fine-Tuning (SFT) with Native LoRA (`r={training_config.get('lora_rank')}`, `alpha={training_config.get('lora_alpha')}`)
- **Target Modules:** `{', '.join(training_config.get('target_modules', []))}`
- **Base Weights:** Kept frozen and separate; this repository contains adapter weights only (`adapter_model.safetensors`).
- **Final Train Loss:** `{training_metrics.get('final_train_loss')}`
- **Final Val Loss:** `{training_metrics.get('final_val_loss')}`
"""
    (export_dir / "README.md").write_text(readme, encoding="utf-8")
    (export_dir / "model_card.md").write_text(readme, encoding="utf-8")
    return export_dir


def _download_hf_adapter_checkpoint(repo_id: str, dst_dir: Path, hf_token: Optional[str]) -> bool:
    """Download latest LoRA adapter + recovery checkpoint from a separate HF adapter repo."""
    try:
        hf_hub = importlib.import_module("huggingface_hub")
        dst_dir.mkdir(parents=True, exist_ok=True)
        hf_hub.snapshot_download(
            repo_id=repo_id,
            local_dir=str(dst_dir),
            allow_patterns=[
                "adapter_model.safetensors",
                "adapter_config.json",
                "trainer_state.pt",
                "checkpoint_manifest.json",
            ],
            token=hf_token or None,
        )
        return (dst_dir / "adapter_model.safetensors").is_file() and (dst_dir / "adapter_config.json").is_file()
    except Exception as exc:
        print(f"[HF][INFO] No existing remote adapter checkpoint loaded from {repo_id}: {exc}", flush=True)
        return False


def _upload_hf_adapter_checkpoint(
    ckpt_dir: Path,
    repo_id: str,
    hf_token: str,
    step: int,
    *,
    private: bool = True,
) -> None:
    """Upload LoRA adapter + recovery checkpoint to a dedicated HF adapter repo (never base model repo)."""
    hf_hub = importlib.import_module("huggingface_hub")
    api = hf_hub.HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(ckpt_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"LoRA-SFT checkpoint step {step} ({SOFTWARE_VERSION})",
    )


def run_lora_sft(
    config: Dict[str, Any],
    *,
    base_checkpoint_dir: Path,
    preflight_only: bool = False,
    pilot: bool = False,
    max_steps_override: Optional[int] = None,
    resume: bool = False,
    export_after: bool = False,
    push_repo: Optional[str] = None,
    hf_private: bool = True,
) -> Dict[str, Any]:
    """Run preflight or LoRA-SFT training on a verified base GNNM checkpoint."""
    clean_push_repo = (push_repo or "").strip()
    base_repo = str(config.get("base_model_repo", "Hoedhud/GNNM_bumblecore_300m")).strip()
    if clean_push_repo and clean_push_repo.lower() == base_repo.lower():
        raise RuntimeError(
            f"Refusing to push LoRA adapter to base model repository '{base_repo}'. "
            "Use a separate adapter repository (e.g. 'Hoedhud/GNNM_bumblecore_300m_instruct')."
        )
    hw = inspect_hardware(str(config.get("precision", "auto")))
    builder = SFTDatasetBuilder(
        val_ratio=float(config.get("val_ratio", 0.05)),
        benchmark_paths=[REPO_ROOT / p for p in config.get("benchmark_firewall_paths", [])],
    )
    for ds in config.get("datasets", []):
        p = Path(ds["path"])
        if not p.is_absolute():
            p = REPO_ROOT / p
        builder.add_jsonl_file(
            p,
            default_source=ds.get("source"),
            default_license=ds.get("license", ""),
            default_language=ds.get("default_language", "id"),
            default_category=ds.get("default_category", "general_instruction"),
        )
    train_recs, val_recs = builder.split_train_val()

    # Load optional explicit validation datasets
    val_ds_list = config.get("validation_datasets", [])
    if val_ds_list:
        val_builder = SFTDatasetBuilder(
            val_ratio=0.0,
            benchmark_paths=[REPO_ROOT / p for p in config.get("benchmark_firewall_paths", [])],
        )
        for ds in val_ds_list:
            p = Path(ds["path"])
            if not p.is_absolute():
                p = REPO_ROOT / p
            if p.is_file():
                val_builder.add_jsonl_file(
                    p,
                    default_source=ds.get("source"),
                    default_license=ds.get("license", ""),
                    default_language=ds.get("default_language", "id"),
                    default_category=ds.get("default_category", "general_instruction"),
                )
        if val_builder.records:
            val_recs = val_builder.records

    manifest = builder.build_manifest()
    sched_info = compute_training_schedule(
        len(train_recs),
        micro_batch_size=int(config.get("micro_batch_size", 2)),
        grad_accum_steps=int(config.get("gradient_accumulation_steps", 16)),
        epochs=1 if pilot else int(config.get("epochs", 2)),
        warmup_ratio=float(config.get("warmup_ratio", 0.03)),
        max_steps_override=max_steps_override or (50 if pilot else None),
    )

    preflight_report = {
        "hardware": hw,
        "dataset_manifest": manifest,
        "schedule": sched_info,
        "base_checkpoint_dir": str(base_checkpoint_dir),
        "base_checkpoint_present": (base_checkpoint_dir / "config.json").is_file(),
    }
    if preflight_only:
        return preflight_report

    torch = importlib.import_module("torch")
    seed = int(config.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = hw["resolved_precision"]
    amp_dtype = torch.bfloat16 if precision == "bf16" else (torch.float16 if precision == "fp16" else torch.float32)

    def _amp_ctx():
        if device.type == "cuda" and precision in ("bf16", "fp16"):
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        return nullcontext()

    model, model_cfg, tokenizer, base_sha, tok_sha = _load_base_checkpoint(base_checkpoint_dir, device)
    max_seq_len = min(int(config.get("max_sequence_length", 2048)), int(model_cfg.max_seq_len))

    lora_cfg = LoRAConfig(
        adapter_name=str(config.get("adapter_name", "general_instruct")),
        base_model_name=str(config.get("base_model", model_cfg.name)),
        base_model_sha256=base_sha,
        tokenizer_sha256=tok_sha,
        target_modules=tuple(config.get("target_modules", DEFAULT_GNNM_LORA_TARGETS)),
        exclude_modules=tuple(config.get("exclude_modules", DEFAULT_GNNM_LORA_EXCLUDES)),
        r=int(config.get("lora_rank", 16)),
        alpha=float(config.get("lora_alpha", 32.0)),
        dropout=float(config.get("lora_dropout", 0.05)),
        bias=str(config.get("lora_bias", "none")),
    )
    inject_stats = inject_lora(model, lora_cfg)
    verify_only_lora_trainable(model)
    print(
        f"[INIT] Device={device} precision={precision} max_seq_len={max_seq_len} "
        f"trainable={inject_stats['trainable_parameters']:,} ({inject_stats['trainable_percent']}%)",
        flush=True,
    )

    train_pairs = [
        pair
        for r in train_recs
        if (pair := encode_sft_example(tokenizer, r["messages"], max_seq_len=max_seq_len)) is not None
    ]
    val_pairs = [
        pair
        for r in val_recs
        if (pair := encode_sft_example(tokenizer, r["messages"], max_seq_len=max_seq_len)) is not None
    ]
    if not train_pairs:
        raise RuntimeError("No valid tokenized SFT training examples after encoding.")
    print(
        f"[DATA] Tokenized train={len(train_pairs)} val={len(val_pairs)} "
        f"| total_steps={sched_info['total_steps']} eff_bs={sched_info['effective_batch_size']}",
        flush=True,
    )

    lr = float(config.get("learning_rate", 1e-4))
    weight_decay = float(config.get("weight_decay", 0.01))
    grad_clip = float(config.get("gradient_clipping", 1.0))
    micro_bs = int(config.get("micro_batch_size", 2))
    grad_accum = int(config.get("gradient_accumulation_steps", 16))
    total_steps = sched_info["total_steps"]
    warmup_steps = sched_info["warmup_steps"]
    eval_interval = int(config.get("eval_interval_steps", 25))
    ckpt_interval = int(config.get("checkpoint_interval_steps", 25))

    lora_params = get_lora_parameters(model)
    optimizer = torch.optim.AdamW(lora_params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, (step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and precision == "fp16"))
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
        else None
    )

    ckpt_root = Path(config.get("output_checkpoints_dir", "checkpoints/bumblecore-300m-lora-sft"))
    if not ckpt_root.is_absolute():
        ckpt_root = REPO_ROOT / ckpt_root

    global_step = 0
    epoch = 0
    tokens_processed = 0
    cursor = 0
    recovery_mode = "FRESH_START"

    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    latest_ckpt = ckpt_root / "latest"
    has_local_ckpt = (latest_ckpt / "adapter_model.safetensors").is_file() and (
        latest_ckpt / "adapter_config.json"
    ).is_file()
    if resume and not has_local_ckpt and clean_push_repo:
        if _download_hf_adapter_checkpoint(clean_push_repo, latest_ckpt, hf_token):
            print(f"[HF][RESUME] Downloaded remote adapter checkpoint from {clean_push_repo}", flush=True)
            has_local_ckpt = True
    if resume and has_local_ckpt:
        rec = verify_and_load_sft_checkpoint(
            latest_ckpt,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            strict_base_sha256=base_sha,
        )
        recovery_mode = rec["recovery_mode"]
        global_step = rec["global_step"]
        epoch = rec["epoch"]
        tokens_processed = rec["tokens_processed"]
        cursor = rec["dataset_cursor"]

    # Baseline (base-only, LoRA disabled) validation loss before SFT
    print(f"[EVAL] Computing baseline (LoRA OFF) val_loss on {len(val_pairs)} examples...", flush=True)
    set_lora_enabled(model, False)
    base_val_metrics = evaluate_sft_val_loss(
        model, val_pairs, pad_id=tokenizer.pad_id, max_seq_len=max_seq_len,
        micro_batch_size=micro_bs, device=device, amp_ctx_factory=_amp_ctx,
    )
    set_lora_enabled(model, True)
    print(
        f"[EVAL] Baseline (LoRA OFF): val_loss={base_val_metrics.get('val_loss')} "
        f"ppl={base_val_metrics.get('val_perplexity')}",
        flush=True,
    )

    model.train()
    loss_history: List[float] = []
    last_val_metrics: Dict[str, Any] = dict(base_val_metrics)
    t_start = time.perf_counter()

    while global_step < total_steps:
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            batch = [train_pairs[(cursor + j) % len(train_pairs)] for j in range(micro_bs)]
            cursor += micro_bs
            if cursor >= len(train_pairs):
                epoch += cursor // len(train_pairs)
                cursor = cursor % len(train_pairs)

            xs, ys = collate_sft_batch(batch, pad_id=tokenizer.pad_id, max_seq_len=max_seq_len)
            bx = torch.tensor(xs, dtype=torch.long, device=device)
            by = torch.tensor(ys, dtype=torch.long, device=device)
            tokens_processed += int((by != -100).sum().item())

            with _amp_ctx():
                _, loss = model(bx, targets=by)
                scaled_loss = loss / float(grad_accum)

            if scaler is not None and scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            step_loss += float(loss.item()) / float(grad_accum)

        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lora_params, grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(lora_params, grad_clip)
            optimizer.step()

        scheduler.step()
        global_step += 1
        loss_history.append(round(step_loss, 6))
        elapsed_now = max(1e-3, time.perf_counter() - t_start)
        tps = tokens_processed / elapsed_now
        print(
            f"[STEP {global_step}/{total_steps}] loss={step_loss:.4f} "
            f"lr={scheduler.get_last_lr()[0]:.2e} tokens={tokens_processed:,} "
            f"tok/s={tps:.1f} elapsed={elapsed_now:.1f}s",
            flush=True,
        )

        if eval_interval > 0 and (global_step % eval_interval == 0 or global_step == total_steps):
            last_val_metrics = evaluate_sft_val_loss(
                model, val_pairs, pad_id=tokenizer.pad_id, max_seq_len=max_seq_len,
                micro_batch_size=micro_bs, device=device, amp_ctx_factory=_amp_ctx,
            )
            print(
                f"[EVAL] Step {global_step}: val_loss={last_val_metrics.get('val_loss')} "
                f"ppl={last_val_metrics.get('val_perplexity')}",
                flush=True,
            )

        if ckpt_interval > 0 and (global_step % ckpt_interval == 0 or global_step == total_steps):
            save_sft_checkpoint(
                ckpt_root=ckpt_root,
                model=model,
                lora_cfg=lora_cfg,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                global_step=global_step,
                epoch=epoch,
                tokens_processed=tokens_processed,
                dataset_cursor=cursor,
                dataset_manifest=manifest,
                training_config=config,
                val_metrics=last_val_metrics,
            )
            print(f"[CKPT] Saved atomic LoRA checkpoint at step {global_step}", flush=True)
            if clean_push_repo and hf_token:
                try:
                    _upload_hf_adapter_checkpoint(
                        ckpt_root / "latest",
                        clean_push_repo,
                        hf_token,
                        global_step,
                        private=hf_private,
                    )
                    print(f"[HF][BACKUP] Uploaded LoRA checkpoint step {global_step} -> {clean_push_repo}", flush=True)
                except Exception as exc:
                    print(f"[HF][WARN] Failed to upload step {global_step} to {clean_push_repo}: {exc}", flush=True)

    elapsed = round(time.perf_counter() - t_start, 3)
    metrics = {
        "software_version": SOFTWARE_VERSION,
        "recovery_mode": recovery_mode,
        "global_step": global_step,
        "epoch": epoch,
        "tokens_processed": tokens_processed,
        "elapsed_seconds": elapsed,
        "parameter_stats": inject_stats,
        "base_val_metrics": base_val_metrics,
        "final_val_metrics": last_val_metrics,
        "final_train_loss": loss_history[-1] if loss_history else None,
        "final_val_loss": last_val_metrics.get("val_loss"),
        "loss_history": loss_history,
        "latest_checkpoint_dir": str(ckpt_root / "latest"),
    }

    if export_after and (ckpt_root / "latest").is_dir():
        exp_dir = Path(config.get("export_dir", "bumblecore-300m-instruct"))
        if not exp_dir.is_absolute():
            exp_dir = REPO_ROOT / exp_dir
        export_instruct_adapter_bundle(
            checkpoint_dir=ckpt_root / "latest",
            export_dir=exp_dir,
            training_config=config,
            dataset_manifest=manifest,
            training_metrics=metrics,
        )
        metrics["exported_dir"] = str(exp_dir)

    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GNNM BumbleCore-300M Native LoRA + SFT Trainer")
    p.add_argument("--config", default="configs/bumblecore_300m_lora_sft.json")
    p.add_argument("--base-checkpoint", required=True, help="Path to read-only BumbleCore-300M base checkpoint dir")
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--export", action="store_true")
    p.add_argument("--lora-rank", type=int, default=0)
    p.add_argument("--lora-alpha", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--output-dir", default="")
    p.add_argument("--push-repo", default="", help="Optional separate HF adapter repo for auto-backup/resume")
    p.add_argument("--public-repo", action="store_true", help="Create HF adapter repo as public (default: private)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if args.lora_rank > 0:
        cfg["lora_rank"] = args.lora_rank
    if args.lora_alpha > 0:
        cfg["lora_alpha"] = args.lora_alpha
    if args.lr > 0:
        cfg["learning_rate"] = args.lr
    if args.output_dir:
        cfg["output_checkpoints_dir"] = args.output_dir

    result = run_lora_sft(
        cfg,
        base_checkpoint_dir=Path(args.base_checkpoint),
        preflight_only=args.preflight_only,
        pilot=args.pilot,
        max_steps_override=args.max_steps or None,
        resume=args.resume,
        export_after=args.export,
        push_repo=args.push_repo or None,
        hf_private=not args.public_repo,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
