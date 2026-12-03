#!/usr/bin/env python3
"""
GNNM-Tiny-01 Full 20,000,000-Token Shared Knowledge Streaming Trainer
(`scripts/train_tiny01_20m_streaming.py`).

Reaches the Chinchilla 20M-token foundation target (~20x 984K params) on local CPU:
- Reads `./models/gnnm-01-tiny/` READ-ONLY (592,384 prior tokens; never overwritten).
- Streams license-clean Wikipedia ID (65%, CC-BY-SA-4.0) + Wikipedia EN (20%, CC-BY-SA-4.0)
  + GNNM General Knowledge Corpus v1.0 & GKDS curated corpus (15%, Apache-2.0).
- Runs CPT to 20,000,000 cumulative tokens, followed by 200-step SFT on Shared Knowledge v1.0.
- Atomic checkpoint writes + best validation-loss tracking on held-out GK v1.0 validation split.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import random
import shutil
import sys
import time
from typing import Any, Dict, Iterator, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gajahmada_ai.gnnm.config import GNNMConfig
from gajahmada_ai.gnnm.model import GNNMTransformer
from gajahmada_ai.gnnm.shared_knowledge.hardware import inspect_training_hardware
from gajahmada_ai.gnnm.shared_knowledge.pipeline import format_sample_for_curriculum
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.isfile(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def _wiki_text_stream(config_name: str) -> Iterator[str]:
    import httpx

    offset = 0
    page_size = 100
    consecutive_errors = 0
    with httpx.Client(timeout=20.0) as client:
        while True:
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=wikimedia%2Fwikipedia&config={config_name}&split=train&offset={offset}&length={page_size}"
            )
            try:
                resp = client.get(url)
                if resp.status_code == 200:
                    rows = resp.json().get("rows") or []
                    if not rows:
                        offset = 0
                        continue
                    consecutive_errors = 0
                    offset += len(rows)
                    for item in rows:
                        txt = ((item.get("row") or {}).get("text") or "").strip()
                        if len(txt) >= 120:
                            yield txt
                else:
                    consecutive_errors += 1
                    if consecutive_errors >= 5:
                        raise RuntimeError(f"HF Datasets Server HTTP {resp.status_code}")
                    time.sleep(1.0)
            except Exception as exc:
                consecutive_errors += 1
                if consecutive_errors >= 5:
                    raise RuntimeError(f"HF Wikipedia stream failed: {exc}") from exc
                time.sleep(1.0)


def _local_gk_stream(train_rows: List[Dict[str, Any]], gkds_rows: List[Dict[str, Any]], rng: random.Random) -> Iterator[str]:
    pool: List[str] = []
    for r in train_rows:
        pool.append(format_sample_for_curriculum(r, model_profile="gnnm-01-tiny", stage="cpt"))
    for r in gkds_rows:
        t = str(r.get("text") or r.get("content") or "").strip()
        if len(t) >= 40:
            pool.append(t)
    if not pool:
        pool = ["Indonesia adalah negara kepulauan di Asia Tenggara dengan ibu kota Jakarta."]
    while True:
        rng.shuffle(pool)
        for t in pool:
            yield t


def _token_chunk_stream(
    tokenizer: GNNMBPETokenizer,
    train_rows: List[Dict[str, Any]],
    gkds_rows: List[Dict[str, Any]],
    seq_len: int,
    seed: int = 42,
) -> Iterator[List[int]]:
    rng = random.Random(seed)
    id_stream = _wiki_text_stream("20231101.id")
    en_stream = _wiki_text_stream("20231101.en")
    loc_stream = _local_gk_stream(train_rows, gkds_rows, rng)

    buf: List[int] = []
    need = seq_len + 1
    while True:
        r = rng.random()
        try:
            if r < 0.65:
                text = next(id_stream)
            elif r < 0.85:
                text = next(en_stream)
            else:
                text = next(loc_stream)
        except Exception:
            text = next(loc_stream)

        ids = tokenizer.encode(text[:4000], add_bos=True, add_eos=True)
        buf.extend(ids)
        while len(buf) >= need:
            yield buf[:need]
            buf = buf[need:]


def _eval_val(model: Any, val_seqs: List[List[int]], pad_id: int, device: str) -> float:
    torch = importlib.import_module("torch")
    F = importlib.import_module("torch.nn.functional")
    model.eval()
    total = 0.0
    cnt = 0
    with torch.no_grad():
        for ids in val_seqs:
            if len(ids) < 2:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=pad_id)
            total += float(loss.item())
            cnt += 1
    model.train()
    return round(total / max(1, cnt), 5)


def main() -> int:
    torch = importlib.import_module("torch")
    F = importlib.import_module("torch.nn.functional")

    base_dir = os.path.realpath("./models/gnnm-01-tiny")
    out_dir = os.path.realpath("./models/gnnm-tiny-01-gk-v1.0")
    corpus_root = os.path.realpath("./datasets/gnnm_general_knowledge")
    os.makedirs(out_dir, exist_ok=True)

    hw = inspect_training_hardware(out_dir)
    if not hw["training_allowed"]:
        raise RuntimeError(f"Training not allowed on this environment: {hw}")

    device = "cuda" if hw["cuda_available"] else "cpu"
    torch.manual_seed(42)
    torch.set_num_threads(max(1, hw["cpu_cores"]))

    cfg = GNNMConfig.load(os.path.join(base_dir, "config.json"))
    tok_path = os.path.join(base_dir, "tokenizer.json")
    tok = GNNMBPETokenizer.load(tok_path)
    pad_id = getattr(tok, "pad_id", 0)

    model = GNNMTransformer(cfg).to(device)
    raw = torch.load(os.path.join(base_dir, "model.pt"), map_location=device, weights_only=True)
    sd = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
    model.load_state_dict(sd, strict=True)
    n_params = sum(p.numel() for p in model.parameters())

    prior_tokens = 592_384
    target_total_tokens = 20_000_000
    remaining_cpt_tokens = max(0, target_total_tokens - prior_tokens)
    batch_size = 16
    seq_len = 128
    tokens_per_step = batch_size * seq_len  # 2,048 tokens/step
    cpt_steps = math.ceil(remaining_cpt_tokens / tokens_per_step)  # ~9,477 steps
    sft_steps = 200

    train_rows = _load_jsonl(os.path.join(corpus_root, "train", "train.jsonl"))
    val_rows = _load_jsonl(os.path.join(corpus_root, "validation", "validation.jsonl"))
    gkds_rows = _load_jsonl("./datasets/gkds/gkds_curated_corpus.jsonl")

    val_seqs = []
    for r in val_rows:
        txt = format_sample_for_curriculum(r, model_profile="gnnm-01-tiny", stage="sft")
        ids = tok.encode(txt, add_bos=True, add_eos=True)[:seq_len]
        if len(ids) >= 4:
            val_seqs.append(ids)

    baseline_val = _eval_val(model, val_seqs, pad_id, device)
    best_val = baseline_val
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print(
        f"[START] GNNM-Tiny-01-GK-v1.0 | params={n_params:,} | device={device} | "
        f"prior={prior_tokens:,} | target={target_total_tokens:,} | cpt_steps={cpt_steps:,} | "
        f"baseline_val_loss={baseline_val}",
        flush=True,
    )

    shutil.copy2(os.path.join(base_dir, "config.json"), os.path.join(out_dir, "config.json"))
    shutil.copy2(tok_path, os.path.join(out_dir, "tokenizer.json"))

    def _save_atomic(step_num: int, tok_total: int, b_val: float, state_dict: Dict[str, Any]) -> None:
        tmp_m = os.path.join(out_dir, ".model.pt.tmp")
        torch.save(state_dict, tmp_m)
        os.replace(tmp_m, os.path.join(out_dir, "model.pt"))
        tmp_s = os.path.join(out_dir, ".trainer_state.pt.tmp")
        torch.save({"global_step": step_num, "cumulative_tokens": tok_total, "best_val_loss": b_val}, tmp_s)
        os.replace(tmp_s, os.path.join(out_dir, "trainer_state.pt"))

    # ── Stage 1: Streaming Continued Pretraining (CPT) to 20,000,000 tokens ──
    lr_max = 1.0e-3
    warmup_steps = max(50, int(0.03 * cpt_steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.01)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, cpt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    chunk_iter = _token_chunk_stream(tok, train_rows, gkds_rows, seq_len=seq_len, seed=42)

    t0 = time.perf_counter()
    new_tokens = 0
    global_step = 0
    last_loss = 0.0
    cpt_init_loss = None

    model.train()
    for step in range(1, cpt_steps + 1):
        batch = [next(chunk_iter) for _ in range(batch_size)]
        arr = torch.tensor(batch, dtype=torch.long, device=device)
        x, y = arr[:, :-1], arr[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        logits = out[0] if isinstance(out, tuple) else out
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        global_step += 1
        new_tokens += tokens_per_step
        last_loss = float(loss.item())
        if cpt_init_loss is None:
            cpt_init_loss = last_loss

        if step % 500 == 0 or step == cpt_steps:
            val_loss = _eval_val(model, val_seqs, pad_id, device)
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                _save_atomic(global_step, prior_tokens + new_tokens, best_val, best_state)
            elapsed = time.perf_counter() - t0
            tps = new_tokens / max(0.001, elapsed)
            rem_min = ((cpt_steps - step) * tokens_per_step / max(1.0, tps)) / 60.0
            cum_tok = prior_tokens + new_tokens
            print(
                f"[CPT {step:5d}/{cpt_steps}] cum_tokens={cum_tok:,} ({100.0*cum_tok/target_total_tokens:5.1f}%) | "
                f"loss={last_loss:.4f} | val_loss={val_loss:.4f} (best={best_val:.4f}) | "
                f"lr={scheduler.get_last_lr()[0]:.6f} | {tps:,.0f} tok/s | ETA={rem_min:.1f}m",
                flush=True,
            )

    cpt_val = _eval_val(model, val_seqs, pad_id, device)
    if cpt_val < best_val:
        best_val = cpt_val
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # ── Stage 2: SFT Polish on Shared Knowledge Corpus v1.0 ──
    sft_seqs = []
    for r in train_rows:
        txt = format_sample_for_curriculum(r, model_profile="gnnm-01-tiny", stage="sft")
        ids = tok.encode(txt, add_bos=True, add_eos=True)[:seq_len]
        if len(ids) >= 4:
            sft_seqs.append(ids)

    sft_opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=0.01)
    sft_sched = torch.optim.lr_scheduler.CosineAnnealingLR(sft_opt, T_max=sft_steps, eta_min=2.5e-5)
    sft_bsz = 8
    sft_init_loss = None
    sft_last_loss = 0.0
    model.train()
    for s in range(1, sft_steps + 1):
        b = [sft_seqs[(s * sft_bsz + i) % len(sft_seqs)] for i in range(sft_bsz)]
        max_l = max(len(x) for x in b)
        x_m = torch.full((sft_bsz, max_l - 1), pad_id, dtype=torch.long, device=device)
        y_m = torch.full((sft_bsz, max_l - 1), pad_id, dtype=torch.long, device=device)
        for ri, ids in enumerate(b):
            L = len(ids) - 1
            x_m[ri, :L] = torch.tensor(ids[:-1], dtype=torch.long, device=device)
            y_m[ri, :L] = torch.tensor(ids[1:], dtype=torch.long, device=device)
            new_tokens += L
        sft_opt.zero_grad(set_to_none=True)
        out = model(x_m)
        logits = out[0] if isinstance(out, tuple) else out
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y_m.view(-1), ignore_index=pad_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        sft_opt.step()
        sft_sched.step()
        global_step += 1
        sft_last_loss = float(loss.item())
        if sft_init_loss is None:
            sft_init_loss = sft_last_loss

    sft_val = _eval_val(model, val_seqs, pad_id, device)
    if sft_val <= best_val:
        best_val = sft_val
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Final atomic save of best weights
    cum_tokens = prior_tokens + new_tokens
    _save_atomic(global_step, cum_tokens, best_val, best_state)
    total_sec = round(time.perf_counter() - t0, 2)

    manifest_path = os.path.join(corpus_root, "manifests", "v1.0.json")
    meta = {
        "release_version": "GNNM-Tiny-01-GK-v1.0-20M",
        "model_profile": "gnnm-01-tiny",
        "parameter_count": n_params,
        "base_checkpoint_dir": "./models/gnnm-01-tiny",
        "rollback_checkpoint_dir": "./models/gnnm-01-tiny",
        "output_dir": "./models/gnnm-tiny-01-gk-v1.0",
        "model_sha256": _sha256_file(os.path.join(out_dir, "model.pt")),
        "tokenizer_sha256": _sha256_file(tok_path),
        "dataset_manifest_sha256": _sha256_file(manifest_path),
        "sources": [
            "wikimedia/wikipedia:20231101.id (65%, CC-BY-SA-4.0)",
            "wikimedia/wikipedia:20231101.en (20%, CC-BY-SA-4.0)",
            "GNNM General Knowledge Corpus v1.0 + GKDS curated (15%, Apache-2.0)",
        ],
        "prior_tokens": prior_tokens,
        "new_tokens_trained": new_tokens,
        "cumulative_tokens": cum_tokens,
        "target_tokens": target_total_tokens,
        "target_reached": cum_tokens >= target_total_tokens,
        "global_step": global_step,
        "baseline_val_loss": baseline_val,
        "cpt_val_loss": cpt_val,
        "sft_val_loss": sft_val,
        "best_val_loss": best_val,
        "best_val_perplexity": round(math.exp(min(20.0, best_val)), 3),
        "duration_sec": total_sec,
        "throughput_tokens_per_sec": round(new_tokens / max(0.001, total_sec), 1),
        "release_date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join(out_dir, "release_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[DONE] {json.dumps(meta, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
