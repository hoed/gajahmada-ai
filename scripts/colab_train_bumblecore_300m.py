#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.4.0",
#   "safetensors>=0.4.3",
#   "huggingface_hub>=0.25.0",
#   "datasets>=3.0.0",
#   "httpx>=0.27.0",
# ]
# ///
"""
GajahMada GNNM-BumbleCore-300M — Google Colab Continuation Training (unified 30-stream mixture).

Training policy (owner, 2026-12-11): local training runs ONLY on Windows
(scripts/train_bumblecore_300m_local.py); ALL other training runs ONLY on
Google Colab via this script. No other machines are permitted.

This script runs the SAME data pipeline as the Windows local trainer:
DATASET_STREAMS (30 streams) filtered through governance
(filter_approved_stream_keys), packed by CategoryTokenPacker, validated on the
strictly disjoint held-out corpus, then exported with parity checks and pushed
back to Hoedhud/GNNM_bumblecore_300m.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import importlib
import json
import os
import subprocess
import sys
from typing import Any, Dict, List

# Pinned commit so Colab always trains against a known code version.
PINNED_COMMIT = "bb7975e2561aa1f5eea8ff3d5b2c7c33d6867a06"  # unified 30-stream mixture training


def assert_colab_host() -> None:
    """Refuse to run anywhere except Google Colab (owner training policy 2026-12-11)."""
    import platform

    in_colab = (
        "google.colab" in sys.modules
        or bool(os.environ.get("COLAB_GPU"))
        or os.path.isdir("/content")
    )
    if not in_colab:
        raise RuntimeError(
            "TRAINING_HOST_FORBIDDEN: this training script may only run on Google Colab "
            f"(detected {platform.system()}). Windows hosts must use "
            "scripts/train_bumblecore_300m_local.py instead."
        )


def ensure_repo_on_path(repo_dir: str = "/content/gajahmada-ai") -> None:
    """Ensure gajahmada_ai + scripts packages are importable inside Colab (clone at the pinned commit if absent)."""
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if os.path.isdir(os.path.join(here, "gajahmada_ai")):
        if here not in sys.path:
            sys.path.insert(0, here)
        return
    if not os.path.isdir(os.path.join(repo_dir, "gajahmada_ai")):
        print(f"[SETUP] Cloning gajahmada-ai at {PINNED_COMMIT} into {repo_dir} ...", flush=True)
        subprocess.run(
            ["git", "clone", "https://github.com/hoed/gajahmada-ai.git", repo_dir],
            check=True,
        )
        subprocess.run(
            ["git", "-C", repo_dir, "checkout", "--detach", PINNED_COMMIT],
            check=True,
        )
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)


def load_training_pipeline():
    """Import the single source of truth for the data pipeline (scripts/train_bumblecore_300m_local.py)."""
    import importlib.util

    here = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    local_script = os.path.join(here, "scripts", "train_bumblecore_300m_local.py")
    if not os.path.isfile(local_script):
        local_script = os.path.join("/tmp/gajahmada-ai", "scripts", "train_bumblecore_300m_local.py")
    spec = importlib.util.spec_from_file_location("bumblecore_training_local", local_script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def export_and_push_checkpoint(
    *,
    model: Any,
    cfg: Any,
    tokenizer: Any,
    repo_id: str,
    work_dir: str,
    global_step: int,
    session_steps: int,
    total_tokens_processed: int,
    val_loss: float,
    val_split_sha256: str,
    source_tokens: Dict[str, int],
    doc_counts: Dict[str, int],
    approved_streams: List[str],
    push: bool = True,
) -> Dict[str, Any]:
    torch = importlib.import_module("torch")
    HfApi = importlib.import_module("huggingface_hub").HfApi
    from gajahmada_ai.gnnm.bumblecore.export import (
        export_inference_artifact,
        verify_export_import_parity,
    )

    ckpt_dir = os.path.join(work_dir, "checkpoint_latest")
    export_dir = os.path.join(work_dir, "export_latest")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(export_dir, exist_ok=True)

    cfg.save(os.path.join(ckpt_dir, "config.json"))
    tokenizer.save(os.path.join(ckpt_dir, "tokenizer.json"))

    cpu_sd = {k: v.detach().to("cpu") for k, v in model.state_dict().items()}
    torch.save(cpu_sd, os.path.join(ckpt_dir, "model.pt"))
    del cpu_sd
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    run_meta = {
        "stage": "pretraining",
        "smoke_mode": False,
        "global_step": int(global_step),
        "actual_steps": int(session_steps),
        "actual_tokens_processed": int(total_tokens_processed),
        "val_loss": float(val_loss),
        "validation_metrics": {
            "val_loss": float(val_loss),
            "validation_split": "disjoint held-out corpus (datasets/gkds + datasets/benchmarks)",
            "validation_split_sha256": val_split_sha256,
        },
        "dataset_mix_unified": {
            "pipeline": "scripts/train_bumblecore_300m_local.py DATASET_STREAMS (governance-filtered)",
            "approved_streams": approved_streams,
            "source_tokens": source_tokens,
            "source_documents": doc_counts,
        },
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(os.path.join(ckpt_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    manifest = export_inference_artifact(
        source_checkpoint_dir=ckpt_dir,
        export_dir=export_dir,
        repo_id=repo_id,
        training_metadata=run_meta,
        require_trained=True,
    )
    parity = verify_export_import_parity(ckpt_dir, export_dir)
    if not parity.get("parity_verified"):
        raise RuntimeError(f"Export parity verification failed: {parity}")

    if push:
        token = os.environ.get("HF_TOKEN")
        api = HfApi(token=token)
        msg = (
            f"Continue pretraining BumbleCore-300M on the unified governance-approved mixture "
            f"(step {global_step:,}, {total_tokens_processed:,} tokens, val_loss={val_loss:.5f})"
        )
        print(f"[HUB] Uploading verified bundle to {repo_id}: {msg}", flush=True)
        api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=export_dir,
            commit_message=msg,
            ignore_patterns=["README.md"],
        )
        print(f"[HUB] Upload completed to {repo_id}!", flush=True)

    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HF Jobs BumbleCore-300M Unified Mixture Training")
    p.add_argument("--repo-id", default="Hoedhud/GNNM_bumblecore_300m")
    p.add_argument("--target-tokens", type=int, default=50_000_000)
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--min-lr", type=float, default=3.0e-5)
    p.add_argument("--warmup-steps", type=int, default=40)
    p.add_argument("--val-seqs", type=int, default=48)
    p.add_argument("--push-every-steps", type=int, default=250)
    p.add_argument("--log-every-steps", type=int, default=10)
    p.add_argument("--work-dir", default="/content/bumblecore_unified_run")
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--dry-run-check", action="store_true", help="Verify imports & stream plan only, no GPU training (allowed outside GPU check).")
    return p.parse_args()


def resolve_hf_token() -> str:
    """HF token from env, else from Colab Secrets (userdata)."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from google.colab import userdata

        os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    except Exception as exc:
        raise RuntimeError(
            "HF_TOKEN not found: set it in Colab Secrets (sidebar > Secrets > HF_TOKEN) "
            "or via os.environ before training."
        ) from exc
    return os.environ["HF_TOKEN"]


def main() -> int:
    assert_colab_host()
    args = parse_args()
    ensure_repo_on_path()

    torch = importlib.import_module("torch")
    snapshot_download = importlib.import_module("huggingface_hub").snapshot_download
    from gajahmada_ai.gnnm.config import GNNMConfig
    from gajahmada_ai.gnnm.model import GNNMTransformer
    from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
    from gajahmada_ai.gnnm.governance import filter_approved_stream_keys

    tl = load_training_pipeline()

    all_streams = list(tl.DATASET_STREAMS.keys())
    approved_streams = filter_approved_stream_keys(all_streams)
    print(f"[DATA] {len(all_streams)} streams configured, {len(approved_streams)} governance-approved:", flush=True)
    for k in approved_streams:
        print(f"       {k} [{tl.DATASET_STREAMS[k]['category']}] weight={tl.DATASET_STREAMS[k]['weight']}", flush=True)

    if args.dry_run_check:
        print("[DRY-RUN] Imports, stream plan & governance filter OK.", flush=True)
        return 0

    resolve_hf_token()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for BumbleCore-300M training.")

    device = torch.device("cuda")
    use_bf16 = bool(torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    print(
        f"[GPU] {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB | "
        f"PyTorch: {torch.__version__} | Precision: {'bf16' if use_bf16 else 'fp16+GradScaler'}",
        flush=True,
    )

    os.makedirs(args.work_dir, exist_ok=True)
    src_dir = os.path.join(args.work_dir, "hf_source")
    print(f"[INIT] Downloading base checkpoint from {args.repo_id} ...", flush=True)
    snapshot_download(
        repo_id=args.repo_id,
        local_dir=src_dir,
        token=os.environ.get("HF_TOKEN"),
        allow_patterns=["config.json", "tokenizer.json", "model.pt", "model.safetensors", "artifact_manifest.json"],
    )

    cfg = GNNMConfig.load(os.path.join(src_dir, "config.json"))
    cfg.gradient_checkpointing = True
    if args.seq_len > int(cfg.max_seq_len):
        raise ValueError(f"--seq-len ({args.seq_len}) exceeds model max_seq_len ({cfg.max_seq_len})")
    tokenizer = GNNMBPETokenizer.load(os.path.join(src_dir, "tokenizer.json"))

    prev_global_step = 0
    prev_tokens = 0
    manifest_path = os.path.join(src_dir, "artifact_manifest.json")
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as mf:
            prev_man = json.load(mf)
        prov = prev_man.get("training_provenance") or {}
        prev_global_step = int(prov.get("global_step") or 0)
        prev_tokens = int(prov.get("actual_tokens_processed") or 0)

    print(
        f"[INIT] Loaded config ({cfg.name}, {cfg.estimate_parameters():,} params) | "
        f"Resuming from step={prev_global_step:,}, tokens={prev_tokens:,}",
        flush=True,
    )

    model = GNNMTransformer(cfg)
    pt_path = os.path.join(src_dir, "model.pt")
    st_path = os.path.join(src_dir, "model.safetensors")
    if os.path.isfile(pt_path):
        state_dict = torch.load(pt_path, map_location="cpu", weights_only=True)
    else:
        from gajahmada_ai.gnnm.recovery import load_safetensors_state_dict

        state_dict = load_safetensors_state_dict(st_path, device="cpu")
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    gc.collect()
    model = model.to(device)
    model.train()
    print("[INIT] Base checkpoint loaded (strict).", flush=True)

    mixer = tl.MultiCategoryStreamingMixer(
        seed=42,
        only_sources=approved_streams,
    )
    packer = tl.CategoryTokenPacker(mixer, tokenizer, seq_len=args.seq_len)

    val_seqs, forbidden_val_hashes, val_manifest_sha256 = tl.build_disjoint_validation_sequences(
        tokenizer, seq_len=args.seq_len, val_seqs_count=args.val_seqs, val_jsonl_path=None
    )
    print(f"[DATA] Disjoint validation set: {len(val_seqs)} seqs, split sha256={val_manifest_sha256}", flush=True)

    tokens_per_step = args.micro_batch_size * args.grad_accum * args.seq_len
    total_steps = max(1, -(-args.target_tokens // tokens_per_step))
    total_horizon_steps = prev_global_step + total_steps
    print(f"[PLAN] Target={args.target_tokens:,} tok | Tokens/step={tokens_per_step:,} | Steps={total_steps} (global {prev_global_step:,} -> {total_horizon_steps:,})", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    def lr_for_step(step_idx: int) -> float:
        import math

        if step_idx < args.warmup_steps:
            return args.lr * float(step_idx + 1) / float(max(1, args.warmup_steps))
        progress = float(step_idx - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))

    import time

    t0 = time.time()
    session_tokens = 0

    init_val_loss = tl.evaluate_val_loss(model, val_seqs, device, micro_batch=args.micro_batch_size, amp_dtype=amp_dtype)
    print(f"[EVAL] Baseline validation loss (disjoint corpus, step {prev_global_step:,}): {init_val_loss:.5f}", flush=True)

    latest_val_loss = init_val_loss
    for step in range(1, total_steps + 1):
        lr = lr_for_step(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(args.grad_accum):
            seqs = [packer.next_sequence() for _ in range(args.micro_batch_size)]
            batch_t = torch.tensor(seqs, dtype=torch.long, device=device)
            x = batch_t[:, :-1]
            y = batch_t[:, 1:]

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, loss = model(x, targets=y)
                scaled_loss = loss / args.grad_accum

            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            accum_loss += float(loss.item()) / args.grad_accum

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        session_tokens += tokens_per_step
        global_step = prev_global_step + step
        cum_tokens = prev_tokens + session_tokens

        if step == 1 or step % args.log_every_steps == 0 or step == total_steps:
            elapsed = max(time.time() - t0, 1e-6)
            tps = session_tokens / elapsed
            print(
                f"[TRAIN] step {global_step:,} | lr={lr:.2e} | loss={accum_loss:.4f} | "
                f"{session_tokens:,} tok | {tps:,.0f} tok/s",
                flush=True,
            )

        if step % args.push_every_steps == 0 or step == total_steps:
            latest_val_loss = tl.evaluate_val_loss(
                model, val_seqs, device, micro_batch=args.micro_batch_size, amp_dtype=amp_dtype
            )
            print(f"[EVAL] val_loss (disjoint corpus) at step {global_step:,}: {latest_val_loss:.5f}", flush=True)
            export_and_push_checkpoint(
                model=model,
                cfg=cfg,
                tokenizer=tokenizer,
                repo_id=args.repo_id,
                work_dir=args.work_dir,
                global_step=global_step,
                session_steps=step,
                total_tokens_processed=cum_tokens,
                val_loss=latest_val_loss,
                val_split_sha256=val_manifest_sha256,
                source_tokens=dict(packer.source_tokens),
                doc_counts=dict(mixer.doc_counts),
                approved_streams=approved_streams,
                push=not args.no_push,
            )

    print(
        f"[DONE] session steps={total_steps:,} | global step={prev_global_step + total_steps:,} | "
        f"session tokens={session_tokens:,} | cum tokens={prev_tokens + session_tokens:,} | final val_loss={latest_val_loss:.5f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
