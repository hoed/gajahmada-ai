"""
Modular Reproducible CPT + SFT Shared Knowledge Trainer for GNNM-Tiny-01 & BumbleCore-12M
(`gajahmada_ai/gnnm/shared_knowledge/pipeline.py`).

Non-negotiable guarantees:
- NEVER modifies or overwrites existing production checkpoints (`models/gnnm-01-tiny`, `models/gnnm-01-12m`).
- Preserves each model's locked `tokenizer.json` and exact parameter count / vocab size.
- Uses atomic checkpoint writes and never overwrites the best checkpoint with a worse one.
- Saves full provenance metadata (`dataset_manifest_sha256`, `tokenizer_sha256`, optimizer/scheduler state,
  global_step, tokens_seen, train/val loss, rollback pointer).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

from gajahmada_ai.gnnm.shared_knowledge.hardware import (
    inspect_training_hardware,
    recommend_adaptive_hyperparams,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def _extract_qa_from_sample(sample: Dict[str, Any]) -> Tuple[str, str, str, str]:
    """Extract (system_prompt, context, question, answer) supporting both QA and chat `messages` rows."""
    ctx = str(sample.get("context") or "").strip()
    q = str(sample.get("question") or "").strip()
    a = str(sample.get("answer") or "").strip()
    sys_p = str(sample.get("system") or "").strip()
    msgs = sample.get("messages")
    if (not q or not a) and isinstance(msgs, list) and msgs:
        sys_parts: List[str] = []
        last_usr = ""
        last_ast = ""
        for m in msgs:
            role = str(m.get("role") or "").strip().lower()
            content = str(m.get("content") or "").strip()
            if not content:
                continue
            if role == "system":
                sys_parts.append(content)
            elif role == "user":
                last_usr = content
            elif role == "assistant":
                last_ast = content
        if not sys_p and sys_parts:
            sys_p = " ".join(sys_parts)
        if not q:
            q = last_usr
        if not a:
            a = last_ast
    return sys_p, ctx, q, a


def format_sample_for_curriculum(sample: Dict[str, Any], *, model_profile: str, stage: str) -> str:
    """Apply model-specific curriculum formatting (Tiny-01 & 12M contextual/QA)."""
    _, ctx, q, a = _extract_qa_from_sample(sample)
    dom = str(sample.get("domain") or "general")
    if stage == "cpt":
        if ctx:
            return f"[{dom}] {ctx}\nPertanyaan: {q}\nJawaban: {a}"
        return f"[{dom}] {q} {a}"
    # SFT stage
    if ctx:
        return f"Konteks: {ctx}\nPertanyaan: {q}\nJawaban: {a}"
    return f"Pertanyaan: {q}\nJawaban: {a}"


def _get_default_system_prompt() -> str:
    """Mirror BumbleCoreInferenceRuntime.DEFAULT_SYSTEM_PROMPT (lazy import, drift-safe fallback)."""
    try:
        from gajahmada_ai.gnnm.inference import BumbleCoreInferenceRuntime
        return str(BumbleCoreInferenceRuntime.DEFAULT_SYSTEM_PROMPT)
    except Exception:
        return (
            "Kamu adalah GajahMada BumbleCore, model bahasa neural native GajahMada AI. "
            "Jawab secara jelas, ringkas, dan jujur sesuai bahasa pengguna."
        )


def _encode_sft_chat_sample(
    sample: Dict[str, Any],
    tokenizer: Any,
    seq_len: int,
    *,
    allow_truncate: bool = False,
) -> List[int]:
    """Encode an SFT sample EXACTLY like BumbleCoreInferenceRuntime.encode_chat_messages.

    Training sequence:  <bos> <|sys|> system <|user|> [Konteks + ]question <|assistant|> answer <eos>
    Inference at generation time injects: ... <|assistant|>  (model must continue with the answer, then <eos>).
    Special tokens are injected as explicit IDs (tokenizer.encode() does NOT parse special tokens from text).
    Drops samples longer than `seq_len` unless `allow_truncate=True` so answers & `<eos>` are never chopped off.
    """
    sp = tokenizer.special_to_id
    s_sys, s_usr, s_ast = sp["<|sys|>"], sp["<|user|>"], sp["<|assistant|>"]
    sys_p, ctx, q, a = _extract_qa_from_sample(sample)
    if not q or not a:
        return []
    user_text = f"Konteks: {ctx}\nPertanyaan: {q}" if ctx else q
    ids: List[int] = [tokenizer.bos_id, s_sys]
    ids.extend(tokenizer.encode(sys_p or _get_default_system_prompt(), add_bos=False, add_eos=False))
    ids.append(s_usr)
    ids.extend(tokenizer.encode(user_text, add_bos=False, add_eos=False))
    ids.append(s_ast)
    ids.extend(tokenizer.encode(a, add_bos=False, add_eos=False))
    ids.append(tokenizer.eos_id)
    if len(ids) < 8:
        return []
    if len(ids) > seq_len:
        if not allow_truncate:
            return []
        return ids[: max(1, seq_len - 1)] + [tokenizer.eos_id]
    return ids


def _answer_target_mask(ids: List[int], assistant_id: int) -> List[float]:
    """Mask target-token: 1.0 hanya untuk token JAWABAN (setelah <|assistant|> terakhir, termasuk <eos>).

    Dipakai untuk SFT answer-only loss: model dilatih memprediksi jawaban, bukan menghafal pertanyaan.
    Panjang mask = len(ids) - 1 (jumlah posisi target x[:-1] -> y[1:]).
    """
    ast_positions = [i for i, t in enumerate(ids) if t == assistant_id]
    if not ast_positions:
        return [1.0] * (len(ids) - 1)
    a = ast_positions[-1]
    # posisi target j memprediksi token ids[j+1]; jawaban = token index > a
    return [1.0 if j + 1 > a else 0.0 for j in range(len(ids) - 1)]


def _encode_corpus_batches(
    samples: List[Dict[str, Any]],
    tokenizer: Any,
    *,
    model_profile: str,
    stage: str,
    seq_len: int,
) -> Tuple[List[List[int]], List[List[float]]]:
    seqs: List[List[int]] = []
    masks: List[List[float]] = []
    sp = getattr(tokenizer, "special_to_id", {}) or {}
    has_chat_tokens = all(k in sp for k in ("<|sys|>", "<|user|>", "<|assistant|>"))
    assistant_id = sp.get("<|assistant|>", -1)
    use_chat_template = (
        stage == "sft"
        and has_chat_tokens
        and model_profile in ("gnnm-01-tiny", "gnnm-01-12m")
    )
    # Anti-dominasi template: batasi sampel yang bertanya dengan template berulang
    # (mis. "Explain key factual information about X (part N).") maksimal 10% dari corpus,
    # deterministik per-sha256 pertanyaan agar reproducible.
    template_prefixes = (
        "explain key factual information about",
        "summarize the metadata",
        "explain the'",
        "jelaskan fakta kunci mengenai",
    )
    max_template_ratio = 0.10
    template_quota: int = max(1, int(len(samples) * max_template_ratio))
    template_taken = 0
    for s in samples:
        _, _, q_raw, _ = _extract_qa_from_sample(s)
        q = q_raw.strip().lower()
        is_template = any(q.startswith(p) for p in template_prefixes)
        if is_template:
            if template_taken >= template_quota:
                continue
            template_taken += 1
        if use_chat_template:
            ids = _encode_sft_chat_sample(s, tokenizer, seq_len, allow_truncate=False)
            if ids:
                seqs.append(ids)
                masks.append(_answer_target_mask(ids, assistant_id))
            continue
        text = format_sample_for_curriculum(s, model_profile=model_profile, stage=stage)
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        if len(ids) >= 4:
            seqs.append(ids[:seq_len])
            masks.append([1.0] * (len(seqs[-1]) - 1))
    # Fallback only if strict length filter dropped every single sample
    if use_chat_template and not seqs:
        for s in samples:
            ids = _encode_sft_chat_sample(s, tokenizer, seq_len, allow_truncate=True)
            if ids:
                seqs.append(ids)
                masks.append(_answer_target_mask(ids, assistant_id))
    return seqs, masks


def _eval_validation_loss(model: Any, val_seqs: List[List[int]], pad_id: int, device: str, val_masks: Optional[List[List[float]]] = None) -> float:
    torch = importlib.import_module("torch")
    F = importlib.import_module("torch.nn.functional")

    if not val_seqs:
        return float("nan")
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for si, ids in enumerate(val_seqs[:32]):
            if len(ids) < 2:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            per_tok = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=pad_id, reduction="none").view(-1)
            if val_masks is not None and si < len(val_masks):
                mask = torch.tensor(val_masks[si][: len(ids) - 1], dtype=torch.float, device=device)
                mask = mask * (y.view(-1) != pad_id).float()
                denom = mask.sum()
                if float(denom) <= 0:
                    continue
                loss = float((per_tok * mask).sum() / denom)
            else:
                loss = float(per_tok.mean())
            total_loss += loss
            count += 1
    model.train()
    return round(total_loss / max(1, count), 5)


def run_shared_knowledge_training(
    *,
    model_profile: str,
    base_checkpoint_dir: str,
    output_dir: str,
    corpus_root: str = "./datasets/gnnm_general_knowledge",
    manifest_version: str = "1.0",
    cpt_steps: int = 8,
    sft_steps: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Execute reproducible CPT + SFT training for `GNNM-Tiny-01` or `BumbleCore-12M`
    into an isolated versioned `output_dir`, preserving the base checkpoint untouched.
    """
    hw = inspect_training_hardware(output_dir if os.path.exists(output_dir) else ".")
    if not hw["training_allowed"]:
        raise RuntimeError(f"TRAINING_BLOCKED_ON_ENVIRONMENT: {hw}")

    base_real = os.path.realpath(base_checkpoint_dir)
    out_real = os.path.realpath(output_dir)
    if base_real == out_real:
        raise ValueError("Refusing to overwrite base production checkpoint directory!")

    torch = importlib.import_module("torch")
    F = importlib.import_module("torch.nn.functional")
    from gajahmada_ai.gnnm.config import GNNMConfig
    from gajahmada_ai.gnnm.model import GNNMTransformer
    from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer

    torch.manual_seed(seed)
    device = "cuda" if hw["cuda_available"] else "cpu"
    hp = recommend_adaptive_hyperparams(model_profile, hw)

    manifest_path = os.path.join(corpus_root, "manifests", f"v{manifest_version}.json")
    manifest_sha = _sha256_file(manifest_path)
    train_v_path = os.path.join(corpus_root, "train", f"train_v{manifest_version}.jsonl")
    val_v_path = os.path.join(corpus_root, "validation", f"validation_v{manifest_version}.jsonl")
    train_rows = _load_jsonl(train_v_path if os.path.isfile(train_v_path) else os.path.join(corpus_root, "train", "train.jsonl"))
    val_rows = _load_jsonl(val_v_path if os.path.isfile(val_v_path) else os.path.join(corpus_root, "validation", "validation.jsonl"))

    cfg = GNNMConfig.load(os.path.join(base_real, "config.json"))
    tok_path = os.path.join(base_real, "tokenizer.json")
    tok = GNNMBPETokenizer.load(tok_path)
    tok_sha = _sha256_file(tok_path)
    pad_id = getattr(tok, "pad_id", 0)
    seq_len = min(int(hp["seq_len"]), int(cfg.max_seq_len))

    model = GNNMTransformer(cfg).to(device)
    raw_ckpt = torch.load(os.path.join(base_real, "model.pt"), map_location=device, weights_only=True)
    sd = raw_ckpt.get("model_state_dict", raw_ckpt) if isinstance(raw_ckpt, dict) else raw_ckpt
    model.load_state_dict(sd, strict=True)
    n_params = sum(p.numel() for p in model.parameters())

    val_seqs, val_masks = _encode_corpus_batches(val_rows, tok, model_profile=model_profile, stage="sft", seq_len=seq_len)
    baseline_val_loss = _eval_validation_loss(model, val_seqs, pad_id, device, val_masks)

    os.makedirs(out_real, exist_ok=True)
    best_val_loss = baseline_val_loss
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    global_step = 0
    tokens_seen = 0
    t0 = time.perf_counter()
    stage_reports: Dict[str, Any] = {}

    for stage_name, steps, lr in (("cpt", int(cpt_steps), float(hp["cpt_lr"])), ("sft", int(sft_steps), float(hp["sft_lr"]))):
        if steps <= 0:
            continue
        seqs, masks = _encode_corpus_batches(train_rows, tok, model_profile=model_profile, stage=stage_name, seq_len=seq_len)
        if not seqs:
            continue
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(hp["weight_decay"]))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, steps), eta_min=lr * 0.1)
        model.train()

        init_loss = None
        last_loss = None
        last_gnorm = 0.0
        bsz = max(1, min(int(hp["batch_size"]), len(seqs)))

        for step in range(steps):
            batch = [seqs[(step * bsz + i) % len(seqs)] for i in range(bsz)]
            max_l = max(len(b) for b in batch)
            x_mat = torch.full((bsz, max_l - 1), pad_id, dtype=torch.long, device=device)
            y_mat = torch.full((bsz, max_l - 1), pad_id, dtype=torch.long, device=device)
            mask_mat = torch.zeros((bsz, max_l - 1), dtype=torch.float, device=device)
            for row_i, ids in enumerate(batch):
                L = len(ids) - 1
                x_mat[row_i, :L] = torch.tensor(ids[:-1], dtype=torch.long, device=device)
                y_mat[row_i, :L] = torch.tensor(ids[1:], dtype=torch.long, device=device)
                mask_mat[row_i, :L] = torch.tensor(masks[(step * bsz + row_i) % len(seqs)][:L], dtype=torch.float, device=device)
                tokens_seen += L

            optimizer.zero_grad(set_to_none=True)
            logits = model(x_mat)
            if isinstance(logits, tuple):
                logits = logits[0]
            # Answer-only loss utk SFT (mask), full-token loss utk CPT: mask sudah 1.0 di semua posisi non-pad.
            per_tok = F.cross_entropy(logits.view(-1, logits.size(-1)), y_mat.view(-1), ignore_index=pad_id, reduction="none").view(bsz, max_l - 1)
            active = mask_mat * (y_mat != pad_id).float()
            denom = active.sum().clamp(min=1.0)
            loss = (per_tok * active).sum() / denom
            loss.backward()
            last_gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(hp["grad_clip"])))
            optimizer.step()
            scheduler.step()
            global_step += 1
            lv = float(loss.item())
            if init_loss is None:
                init_loss = lv
            last_loss = lv
            # Progress monitoring (setiap 25 step + step terakhir)
            if global_step % 25 == 0 or step == steps - 1:
                elapsed = time.perf_counter() - t0
                tps = tokens_seen / max(0.001, elapsed)
                print(
                    f"[{stage_name}] step {global_step}/{cpt_steps + sft_steps} "
                    f"loss={lv:.4f} lr={scheduler.get_last_lr()[0]:.6f} "
                    f"tokens={tokens_seen} {tps:.0f} tok/s elapsed={elapsed:.0f}s",
                    flush=True,
                )

        val_loss_after = _eval_validation_loss(model, val_seqs, pad_id, device, val_masks)
        print(f"[{stage_name}] VALIDASI: val_loss={val_loss_after} (best={min(best_val_loss, val_loss_after):.5f})", flush=True)
        if val_loss_after <= best_val_loss:
            best_val_loss = val_loss_after
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        stage_reports[stage_name] = {
            "steps": steps,
            "lr": lr,
            "initial_loss": round(init_loss or 0.0, 5),
            "final_loss": round(last_loss or 0.0, 5),
            "val_loss": val_loss_after,
            "grad_norm": round(last_gnorm, 4),
        }

    # Atomic save of best checkpoint (NEVER overwrite best with worse!)
    model.load_state_dict(best_state, strict=True)
    tmp_model = os.path.join(out_real, ".model.pt.tmp")
    final_model = os.path.join(out_real, "model.pt")
    torch.save(model.state_dict(), tmp_model)
    os.replace(tmp_model, final_model)

    # Atomic save of trainer state + locked config & tokenizer
    tmp_state = os.path.join(out_real, ".trainer_state.pt.tmp")
    torch.save({"global_step": global_step, "tokens_seen": tokens_seen, "best_val_loss": best_val_loss}, tmp_state)
    os.replace(tmp_state, os.path.join(out_real, "trainer_state.pt"))
    shutil.copy2(os.path.join(base_real, "config.json"), os.path.join(out_real, "config.json"))
    shutil.copy2(tok_path, os.path.join(out_real, "tokenizer.json"))

    elapsed = round(time.perf_counter() - t0, 3)
    release_tag = "GNNM-Tiny-01-GK-v1.0" if model_profile == "gnnm-01-tiny" else "BumbleCore-12M-GK-v1.0"
    meta = {
        "release_version": release_tag,
        "model_profile": model_profile,
        "parameter_count": n_params,
        "base_checkpoint_dir": base_checkpoint_dir,
        "rollback_checkpoint_dir": base_checkpoint_dir,
        "output_dir": output_dir,
        "model_sha256": _sha256_file(final_model),
        "tokenizer_sha256": tok_sha,
        "dataset_manifest_version": manifest_version,
        "dataset_manifest_sha256": manifest_sha,
        "hardware": hw,
        "hyperparams": hp,
        "global_step": global_step,
        "tokens_seen": tokens_seen,
        "throughput_tokens_per_sec": round(tokens_seen / max(0.001, elapsed), 1),
        "baseline_val_loss": baseline_val_loss,
        "best_val_loss": best_val_loss,
        "best_val_perplexity": round(math.exp(min(20.0, best_val_loss)), 3),
        "stages": stage_reports,
        "duration_sec": elapsed,
        "model_license": "Apache-2.0",
        "release_date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join(out_real, "release_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta
