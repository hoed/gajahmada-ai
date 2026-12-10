#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch>=2.4.0",
#   "safetensors>=0.4.3",
#   "huggingface_hub>=0.25.0",
#   "datasets>=3.0.0",
#   "pyyaml>=6.0",
#   "httpx>=0.27.0",
# ]
# ///
"""
GajahMada GNNM-BumbleCore-300M — Hugging Face Jobs 5-Dataset Indonesian Continuation Training.

Resumes from Hoedhud/GNNM_bumblecore_300m (exact 303,350,784 params, gnnm-bpe-v1 32k vocab)
and trains on a balanced streaming mixture of 5 Indonesian datasets:
  1. mc4/id         -> allenai/c4 (id)                        [25%]
  2. cc100/id       -> https://data.statmt.org/cc-100/id.txt.xz [25%]
  3. id_newspapers  -> community-datasets/id_newspapers_2018  [20%]
  4. Opus/id        -> Helsinki-NLP/opus-100 (en-id)          [15%]
  5. Wiki id        -> wikimedia/wikipedia (20231101.id)      [15%]

Exports verified model.safetensors + model.pt + config.json + tokenizer.json +
artifact_manifest.json + README.md and pushes directly to Hoedhud/GNNM_bumblecore_300m.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import json
import lzma
import math
import os
import random
import subprocess
import sys
import time
import unicodedata
from typing import Any, Dict, Iterator, List, Optional, Tuple

# Pinned commit so training jobs always run against a known code version.
PINNED_COMMIT = "fa99a366dcf394fed71971af762805a44b4e601d"


def ensure_repo_on_path(repo_dir: str = "/tmp/gajahmada-ai") -> None:
    """Ensure gajahmada_ai package is importable (local workspace, git clone, or GitHub tarball)."""
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if os.path.isdir(os.path.join(here, "gajahmada_ai")):
        if here not in sys.path:
            sys.path.insert(0, here)
        return
    if not os.path.isdir(os.path.join(repo_dir, "gajahmada_ai")):
        try:
            print(f"[SETUP] Cloning gajahmada-ai into {repo_dir} ...", flush=True)
            subprocess.run(
                ["git", "clone", "https://github.com/hoed/gajahmada-ai.git", repo_dir],
                check=True,
            )
            subprocess.run(
                ["git", "-C", repo_dir, "checkout", "--detach", PINNED_COMMIT],
                check=True,
            )
        except Exception as git_exc:
            print(f"[SETUP] git clone unavailable ({git_exc}); downloading GitHub tarball ...", flush=True)
            import io
            import tarfile
            import httpx

            resp = httpx.get(
                f"https://github.com/hoed/gajahmada-ai/archive/{PINNED_COMMIT}.tar.gz",
                timeout=60.0,
                follow_redirects=True,
            )
            resp.raise_for_status()
            os.makedirs(repo_dir, exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tf:
                tf.extractall("/tmp")
            extracted = f"/tmp/gajahmada-ai-{PINNED_COMMIT[:12]}"
            if os.path.isdir(os.path.join(extracted, "gajahmada_ai")):
                repo_dir = extracted
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").strip()
    return text


def stream_mc4_id() -> Iterator[str]:
    load_dataset = importlib.import_module("datasets").load_dataset

    ds = load_dataset("allenai/c4", "id", split="train", streaming=True)
    for row in ds:
        txt = clean_text(str(row.get("text") or ""))
        if len(txt) >= 80:
            yield txt


def stream_cc100_id() -> Iterator[str]:
    import httpx

    url = "https://data.statmt.org/cc-100/id.txt.xz"
    decompressor = lzma.LZMADecompressor()
    buf = ""
    doc_lines: List[str] = []
    with httpx.stream("GET", url, timeout=httpx.Timeout(30.0, read=120.0), follow_redirects=True) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_bytes(chunk_size=65536):
            if not chunk:
                continue
            try:
                raw = decompressor.decompress(chunk)
            except lzma.LZMAError:
                break
            if not raw:
                continue
            buf += raw.decode("utf-8", errors="ignore")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                stripped = line.strip()
                if not stripped:
                    if doc_lines:
                        doc = clean_text("\n".join(doc_lines))
                        doc_lines.clear()
                        if len(doc) >= 80:
                            yield doc
                else:
                    doc_lines.append(stripped)
                    if sum(len(x) for x in doc_lines) >= 2400:
                        doc = clean_text("\n".join(doc_lines))
                        doc_lines.clear()
                        if len(doc) >= 80:
                            yield doc


def stream_id_newspapers() -> Iterator[str]:
    load_dataset = importlib.import_module("datasets").load_dataset

    ds = load_dataset("community-datasets/id_newspapers_2018", split="train", streaming=True)
    for row in ds:
        txt = clean_text(str(row.get("content") or row.get("text") or ""))
        if len(txt) >= 80:
            yield txt


def stream_opus_id() -> Iterator[str]:
    load_dataset = importlib.import_module("datasets").load_dataset

    ds = load_dataset("Helsinki-NLP/opus-100", "en-id", split="train", streaming=True)
    block: List[str] = []
    flip = False
    for row in ds:
        tr = row.get("translation") or {}
        en = clean_text(str(tr.get("en") or ""))
        id_txt = clean_text(str(tr.get("id") or ""))
        if len(en) < 12 or len(id_txt) < 12:
            continue
        flip = not flip
        if flip:
            block.append(f"Terjemahan Inggris ke Indonesia:\nEN: {en}\nID: {id_txt}")
        else:
            block.append(f"Terjemahan Indonesia ke Inggris:\nID: {id_txt}\nEN: {en}")
        if len(block) >= 6:
            yield "\n\n".join(block)
            block.clear()


def stream_wiki_id() -> Iterator[str]:
    load_dataset = importlib.import_module("datasets").load_dataset

    ds = load_dataset("wikimedia/wikipedia", "20231101.id", split="train", streaming=True)
    for row in ds:
        title = clean_text(str(row.get("title") or ""))
        txt = clean_text(str(row.get("text") or ""))
        full = f"{title}\n\n{txt}".strip() if title else txt
        if len(full) >= 80:
            yield full


class FiveDatasetIndonesianMixer:
    """Weighted fault-tolerant streaming mixer over the 5 Indonesian corpora."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.factories = {
            "mc4_id": stream_mc4_id,
            "cc100_id": stream_cc100_id,
            "id_newspapers": stream_id_newspapers,
            "opus_id": stream_opus_id,
            "wiki_id": stream_wiki_id,
        }
        self.weights = {
            "mc4_id": 0.25,
            "cc100_id": 0.25,
            "id_newspapers": 0.20,
            "opus_id": 0.15,
            "wiki_id": 0.15,
        }
        self.iters: Dict[str, Optional[Iterator[str]]] = {k: None for k in self.factories}
        self.doc_counts: Dict[str, int] = {k: 0 for k in self.factories}
        self.error_counts: Dict[str, int] = {k: 0 for k in self.factories}
        self.seen_hashes: set[str] = set()

    def _next_from(self, name: str) -> Optional[str]:
        for _ in range(3):
            try:
                if self.iters[name] is None:
                    print(f"[DATA] Opening stream: {name}", flush=True)
                    self.iters[name] = iter(self.factories[name]())
                txt = next(self.iters[name])  # type: ignore[arg-type]
                return txt
            except StopIteration:
                print(f"[DATA] Stream exhausted, restarting: {name}", flush=True)
                self.iters[name] = None
            except Exception as exc:
                self.error_counts[name] += 1
                print(f"[DATA][WARN] Stream {name} error #{self.error_counts[name]}: {exc}", flush=True)
                self.iters[name] = None
                if self.error_counts[name] >= 5:
                    return None
        return None

    def next_document(self) -> Tuple[str, str]:
        names = list(self.factories.keys())
        while True:
            active = [n for n in names if self.error_counts[n] < 5]
            if not active:
                raise RuntimeError("All 5 dataset streams failed.")
            w = [self.weights[n] for n in active]
            chosen = self.rng.choices(active, weights=w, k=1)[0]
            txt = self._next_from(chosen)
            if not txt:
                continue
            h = hashlib.sha256(txt[:1024].encode("utf-8", errors="ignore")).hexdigest()[:16]
            if h in self.seen_hashes:
                continue
            if len(self.seen_hashes) > 400_000:
                self.seen_hashes.clear()
            self.seen_hashes.add(h)
            self.doc_counts[chosen] += 1
            return chosen, txt


class TokenSequencePacker:
    """Packs variable-length documents into exact (seq_len + 1) token blocks."""

    def __init__(self, mixer: FiveDatasetIndonesianMixer, tokenizer: Any, seq_len: int):
        self.mixer = mixer
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.eos_id = int(tokenizer.eos_id)
        self.buf: List[int] = []
        self.source_tokens: Dict[str, int] = {k: 0 for k in mixer.factories}

    def next_sequence(self) -> List[int]:
        need = self.seq_len + 1
        while len(self.buf) < need:
            src, doc = self.mixer.next_document()
            ids = self.tokenizer.encode(doc, add_bos=False, add_eos=False)
            if not ids:
                continue
            ids.append(self.eos_id)
            self.buf.extend(ids)
            self.source_tokens[src] += len(ids)
        seq = self.buf[:need]
        self.buf = self.buf[need:]
        return seq


def evaluate_val_loss(
    model: Any,
    val_seqs: List[List[int]],
    device: Any,
    micro_batch: int = 2,
    amp_dtype: Any = None,
) -> float:
    torch = importlib.import_module("torch")

    if amp_dtype is None:
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    model.eval()
    total_loss = 0.0
    total_batches = 0
    with torch.no_grad():
        for i in range(0, len(val_seqs), micro_batch):
            batch = val_seqs[i : i + micro_batch]
            if not batch:
                continue
            t = torch.tensor(batch, dtype=torch.long, device=device)
            x = t[:, :-1]
            y = t[:, 1:]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, loss = model(x, targets=y)
            total_loss += float(loss.item())
            total_batches += 1
    model.train()
    return round(total_loss / max(total_batches, 1), 5)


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
    source_tokens: Dict[str, int],
    doc_counts: Dict[str, int],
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
        "validation_metrics": {"val_loss": float(val_loss)},
        "dataset_mix_id5": {
            "sources": ["mc4/id", "cc100/id", "id_newspapers_2018", "opus-100/en-id", "wikipedia/20231101.id"],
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
            f"Continue pretraining BumbleCore-300M on 5 Indonesian datasets "
            f"(step {global_step:,}, {total_tokens_processed:,} tokens, val_loss={val_loss:.5f})"
        )
        print(f"[HUB] Uploading verified bundle to {repo_id}: {msg}", flush=True)
        # Preserve the full rich Model Card on Hugging Face Hub (never overwrite with the minimal export stub)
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
    p = argparse.ArgumentParser(description="HF Jobs BumbleCore-300M 5-Dataset Indonesian Training")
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
    p.add_argument("--work-dir", default="/tmp/bumblecore_id5_run")
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--dry-run-check", action="store_true", help="Verify imports & config only, no GPU training.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ensure_repo_on_path()

    torch = importlib.import_module("torch")
    snapshot_download = importlib.import_module("huggingface_hub").snapshot_download
    from gajahmada_ai.gnnm.config import GNNMConfig
    from gajahmada_ai.gnnm.model import GNNMTransformer
    from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer

    if args.dry_run_check:
        print("[DRY-RUN] All core imports succeeded cleanly.", flush=True)
        return 0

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
    if os.path.isfile(pt_path):
        sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    else:
        load_file = importlib.import_module("safetensors.torch").load_file
        sd = load_file(os.path.join(src_dir, "model.safetensors"))
    model.load_state_dict(sd, strict=True)
    del sd
    gc.collect()
    model.to(device)
    model.train()

    tokens_per_step = args.micro_batch_size * args.grad_accum * args.seq_len
    total_steps = max(1, math.ceil(args.target_tokens / tokens_per_step))
    print(
        f"[PLAN] Target new tokens: {args.target_tokens:,} | Tokens/step: {tokens_per_step:,} | "
        f"Planned steps: {total_steps:,} (global {prev_global_step} -> {prev_global_step + total_steps})",
        flush=True,
    )

    mixer = FiveDatasetIndonesianMixer(seed=42 + prev_global_step)
    packer = TokenSequencePacker(mixer, tokenizer, seq_len=args.seq_len)

    print(f"[DATA] Building held-out validation set ({args.val_seqs} sequences) from all 5 datasets ...", flush=True)
    val_seqs = [packer.next_sequence() for _ in range(args.val_seqs)]
    init_val_loss = evaluate_val_loss(model, val_seqs, device, micro_batch=args.micro_batch_size, amp_dtype=amp_dtype)
    print(f"[EVAL] Baseline validation loss (step {prev_global_step}): {init_val_loss:.5f}", flush=True)
    print(f"[DATA] Baseline doc mix: {mixer.doc_counts}", flush=True)

    try:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=0.01,
            fused=(device.type == "cuda"),
        )
    except Exception:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            betas=(0.9, 0.95),
            weight_decay=0.01,
        )

    def lr_for_step(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return args.lr * float(step_idx + 1) / float(max(1, args.warmup_steps))
        progress = float(step_idx - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))

    t0 = time.time()
    session_tokens = 0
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
            eta_min = (total_steps - step) * (elapsed / step) / 60.0
            print(
                f"[STEP {step:>4}/{total_steps} | global={global_step}] "
                f"loss={accum_loss:.4f} | lr={lr:.2e} | tok/s={tps:,.0f} | "
                f"session_tok={session_tokens:,} | eta={eta_min:.1f}m | docs={mixer.doc_counts}",
                flush=True,
            )

        if step % args.push_every_steps == 0 and step < total_steps:
            latest_val_loss = evaluate_val_loss(model, val_seqs, device, micro_batch=args.micro_batch_size, amp_dtype=amp_dtype)
            print(f"[EVAL] Checkpoint validation loss (global step {global_step}): {latest_val_loss:.5f}", flush=True)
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
                source_tokens=dict(packer.source_tokens),
                doc_counts=dict(mixer.doc_counts),
                push=not args.no_push,
            )

    # Final evaluation and push
    latest_val_loss = evaluate_val_loss(model, val_seqs, device, micro_batch=args.micro_batch_size, amp_dtype=amp_dtype)
    final_global_step = prev_global_step + total_steps
    final_cum_tokens = prev_tokens + session_tokens
    print(
        f"[DONE] Training finished! global_step={final_global_step:,} | "
        f"session_tokens={session_tokens:,} | cumulative_tokens={final_cum_tokens:,} | "
        f"val_loss: {init_val_loss:.5f} -> {latest_val_loss:.5f}",
        flush=True,
    )
    print(f"[DATA] Final 5-dataset token breakdown: {packer.source_tokens}", flush=True)
    print(f"[DATA] Final 5-dataset document counts: {mixer.doc_counts}", flush=True)

    export_and_push_checkpoint(
        model=model,
        cfg=cfg,
        tokenizer=tokenizer,
        repo_id=args.repo_id,
        work_dir=args.work_dir,
        global_step=final_global_step,
        session_steps=total_steps,
        total_tokens_processed=final_cum_tokens,
        val_loss=latest_val_loss,
        source_tokens=dict(packer.source_tokens),
        doc_counts=dict(mixer.doc_counts),
        push=not args.no_push,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
