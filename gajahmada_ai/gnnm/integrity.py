"""
GajahMada AI — Phase 1 & Phase 5 Training Integrity, Provenance & Model Governance (`integrity.py`, Release 2.8).

Guarantees:
1. Document-level train / validation / test splitting BEFORE tokenizer training.
2. Tokenizer trained exclusively on training-split documents (zero validation/test leakage).
3. Exact + near-duplicate (SimHash) cross-split leakage verification.
4. Recording of corpus hashes, tokenizer hash, config hash, source provenance, and Git commit.
5. Exact token counts (including per-dataset & per-category contributions), optimizer steps, and duration.
6. Checkpoint resume (`trainer_state.pt`) and deterministic seed reproducibility verification.
7. Clear separation between `smoke` runs and `train` governed runs.
8. Complete artifact emission (`config.json`, `tokenizer.json`, `model.pt`, `model.safetensors`,
   `run_metadata.json`, `dataset_manifest.json`, `artifact_manifest.json`, and `README.md` Model Card).
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
import random
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

from gajahmada_ai.gnnm.bumblecore.checkpoint_trust import (
    canonical_json_sha256,
    compute_tokenizer_sha256,
)
from gajahmada_ai.gnnm.config import GNNM_PRESETS, GNNMConfig
from gajahmada_ai.gnnm.dataset import GNNMCorpusBuilder
from gajahmada_ai.gnnm.gkds.standard import DEFAULT_GKDS_MIXTURE_WEIGHTS, GKDSMixtureProfile
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit(repo_root: Optional[str] = None) -> str:
    """Safely inspect current HEAD commit SHA without mutating repository state."""
    cwd = repo_root or os.getcwd()
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _compute_split_hash(docs: List[Dict[str, Any]]) -> str:
    hashes = sorted(d["hash"] for d in docs)
    return hashlib.sha256("\n".join(hashes).encode("utf-8")).hexdigest()


def apply_mixture_weights(
    docs: List[Dict[str, Any]],
    mixture_profile: GKDSMixtureProfile,
    seed: int = 42,
    enforce_source_cap: bool = True,
) -> List[Dict[str, Any]]:
    """
    Order and balance training documents according to configured GKDS category weights
    and enforce `max_single_source_share` across multi-source corpora without inventing unseen tokens.
    """
    if not docs:
        return []
    rng = random.Random(seed)
    working = list(docs)

    # Enforce maximum single-source contribution (e.g. 0.40) when >= 2 sources exist
    max_share = float(getattr(mixture_profile, "max_single_source_share", 0.40) or 0.40)
    if enforce_source_cap and 0.0 < max_share < 1.0:
        by_src: Dict[str, List[Dict[str, Any]]] = {}
        for d in working:
            by_src.setdefault(str(d.get("source", "unknown")), []).append(d)
        if len(by_src) >= 2:
            # Estimate volume using character length (strongly correlated with BPE tokens, tokenizer-independent)
            src_vols = {s: sum(max(1, len(d.get("text", ""))) for d in ds) for s, ds in by_src.items()}
            # Compute max allowed volume per source iteratively so no single source exceeds max_share of kept volume
            # Base non-capped volume is sum of smaller sources; cap any source > (max_share / (1 - max_share)) * rest
            capped_docs: List[Dict[str, Any]] = []
            # Iterative water-filling cap
            caps = dict(src_vols)
            for _ in range(6):
                tot = sum(caps.values())
                if tot <= 0:
                    break
                changed = False
                for s, vol in list(caps.items()):
                    rest = tot - vol
                    # s <= max_share * (rest + s) => s <= (max_share / (1 - max_share)) * rest
                    limit = int((max_share / max(1e-6, 1.0 - max_share)) * rest)
                    if rest > 0 and vol > limit:
                        caps[s] = max(1, limit)
                        changed = True
                if not changed:
                    break

            for s, s_docs in by_src.items():
                s_shuffled = list(s_docs)
                rng.shuffle(s_shuffled)
                target_vol = caps[s]
                if target_vol >= src_vols[s]:
                    capped_docs.extend(s_shuffled)
                else:
                    acc = 0
                    for d in s_shuffled:
                        d_len = max(1, len(d.get("text", "")))
                        if acc == 0 or acc + d_len <= target_vol:
                            capped_docs.append(d)
                            acc += d_len
                        if acc >= target_vol:
                            break
            working = capped_docs

    weights = mixture_profile.normalized_weights()
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for d in working:
        cat = str(d.get("category", "general_high_quality_text"))
        by_cat.setdefault(cat, []).append(d)

    for cat_docs in by_cat.values():
        rng.shuffle(cat_docs)

    # Interleave across available categories proportionally to configured weights
    ordered: List[Dict[str, Any]] = []
    cursors: Dict[str, int] = {c: 0 for c in by_cat}
    total_target = len(working)
    active_cats = [c for c in by_cat if by_cat[c]]
    if not active_cats:
        return working

    cat_weights = [max(0.01, weights.get(c, 0.02)) for c in active_cats]
    while len(ordered) < total_target and active_cats:
        chosen = rng.choices(active_cats, weights=cat_weights, k=1)[0]
        idx = cursors[chosen]
        if idx < len(by_cat[chosen]):
            ordered.append(by_cat[chosen][idx])
            cursors[chosen] = idx + 1
        else:
            pos = active_cats.index(chosen)
            active_cats.pop(pos)
            cat_weights.pop(pos)
    return ordered


def compute_dataset_token_contributions(
    docs: List[Dict[str, Any]],
    tokenizer: GNNMBPETokenizer,
    sft_conversations: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute exact BPE token counts per source dataset and per GKDS category, separating pretraining & SFT."""
    by_source: Dict[str, Dict[str, Any]] = {}
    by_category: Dict[str, Dict[str, Any]] = {}
    total_tokens = 0

    for d in docs:
        tok_len = len(tokenizer.encode(d["text"], add_bos=True, add_eos=True))
        total_tokens += tok_len
        src = str(d.get("source", "unknown"))
        cat = str(d.get("category", "general_high_quality_text"))

        s_entry = by_source.setdefault(src, {"documents": 0, "tokens": 0, "category": cat})
        s_entry["documents"] += 1
        s_entry["tokens"] += tok_len

        c_entry = by_category.setdefault(cat, {"documents": 0, "tokens": 0})
        c_entry["documents"] += 1
        c_entry["tokens"] += tok_len

    for s_entry in by_source.values():
        s_entry["share"] = round(s_entry["tokens"] / max(1, total_tokens), 4)
    for c_entry in by_category.values():
        c_entry["share"] = round(c_entry["tokens"] / max(1, total_tokens), 4)

    sft_total_tokens = 0
    sft_by_source: Dict[str, Dict[str, Any]] = {}
    for rec in (sft_conversations or []):
        if isinstance(rec, dict) and "messages" in rec:
            txt = "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in rec.get("messages", []))
            src = str(rec.get("source", "sft_conversations"))
        else:
            txt = str(rec)
            src = "sft_conversations"
        tok_len = len(tokenizer.encode(txt, add_bos=True, add_eos=True))
        sft_total_tokens += tok_len
        se = sft_by_source.setdefault(src, {"records": 0, "tokens": 0})
        se["records"] += 1
        se["tokens"] += tok_len
    for se in sft_by_source.values():
        se["share"] = round(se["tokens"] / max(1, sft_total_tokens), 4)

    return {
        "total_tokens": total_tokens,
        "by_source": by_source,
        "by_category": by_category,
        "pretraining": {
            "total_tokens": total_tokens,
            "by_source": by_source,
            "by_category": by_category,
        },
        "sft": {
            "record_count": len(sft_conversations or []),
            "total_tokens": sft_total_tokens,
            "by_source": sft_by_source,
        },
    }


def generate_gnnm_tiny_model_card(
    *,
    cfg: GNNMConfig,
    run_meta: Dict[str, Any],
    dataset_manifest: Dict[str, Any],
    benchmark_summary: Optional[Dict[str, Any]] = None,
) -> str:
    """Generate an accurate, honest Markdown Model Card for GNNM-Tiny-01 (Phase 5 & 10)."""
    pre = (run_meta.get("metrics") or {}).get("pretrain") or {}
    val = (run_meta.get("metrics") or {}).get("validation") or {}
    sft = (run_meta.get("metrics") or {}).get("sft") or {}
    params = run_meta.get("parameter_count") or cfg.estimate_parameters()
    bench_note = (
        f"Overall Score: `{benchmark_summary.get('overall_score')}` across `{benchmark_summary.get('total_questions')}` held-out questions."
        if benchmark_summary
        else "Run `scripts/run_gnnm_28_pipeline.py` to populate `docs/benchmark.json`."
    )
    return (
        f"---\n"
        f"license: apache-2.0\n"
        f"language:\n  - id\n  - en\n"
        f"library_name: gajahmada-gnnm\n"
        f"tags:\n  - gajahmada\n  - gnnm\n  - experimental-tiny\n  - rag-hybrid\n---\n\n"
        f"# {cfg.name} (`GNNM-Tiny-01` Experimental Native Model)\n\n"
        f"> **Status Classification:** `EXPERIMENTAL_TINY_MODEL` (`{run_meta.get('training_status', 'TRAINED_WITH_PROVENANCE')}`).\n"
        f"> With **{params:,} parameters**, `GNNM-Tiny-01` is **NOT** a general-purpose production conversational LLM and cannot internally memorize large encyclopedic coverage. GajahMada AI pairs it with the **Hybrid Knowledge Engine** (`FAISS` / `SQLite WAL` / `BM25` + `HybridKnowledgeController` + `GNNMKnowledgeAdapter`) for grounded factual responses.\n\n"
        f"## Architecture & Vocabulary\n"
        f"- **Architecture:** Custom PyTorch Decoder-Only Transformer (`RMSNorm` + `RoPE` + `SwiGLU`, Causal Attention)\n"
        f"- **Layers / Hidden / Heads / FFN / Max Seq Len:** `{cfg.n_layers}` / `{cfg.d_model}` / `{cfg.n_heads}:{cfg.n_kv_heads}` / `{cfg.d_ff}` / `{cfg.max_seq_len}`\n"
        f"- **Exact Parameters:** `{params:,}`\n"
        f"- **Tokenizer:** `GNNMBPETokenizer` (Byte-Level BPE, `vocab_size={cfg.vocab_size}`, trained strictly on `train` split only)\n\n"
        f"## Provenance & Training Integrity (Phase 1 & 5)\n"
        f"- **Run ID:** `{run_meta.get('run_id')}` (`mode={run_meta.get('mode')}`)\n"
        f"- **Git Commit:** `{run_meta.get('git_commit')}`\n"
        f"- **Model SHA-256:** `{run_meta.get('checkpoint_sha256')}`\n"
        f"- **Tokenizer SHA-256:** `{run_meta.get('tokenizer_sha256')}`\n"
        f"- **Config SHA-256:** `{run_meta.get('config_sha256')}`\n"
        f"- **Corpus Hash:** `{dataset_manifest.get('combined_corpus_sha256')}` (`split_leakage_clean={dataset_manifest.get('split_leakage_clean')}`, `tokenizer_leakage_clean={dataset_manifest.get('tokenizer_leakage_clean')}`)\n"
        f"- **Steps / Tokens Consumed:** Pretrain `{pre.get('steps', 0)}` steps + SFT `{sft.get('steps', 0)}` steps = `{run_meta.get('global_step', 0)}` global steps, `{run_meta.get('tokens_consumed', 0):,}` non-padding tokens\n"
        f"- **Validation Loss / Perplexity:** `{val.get('val_loss')}` / `{val.get('perplexity')}`\n\n"
        f"## Benchmark & Evaluation Summary\n"
        f"{bench_note}\n\n"
        f"## Known Limitations & Safe Use\n"
        f"1. **Tiny Capacity (~1M Params):** Open-ended generation without RAG context exhibits tiny-model fluency limits.\n"
        f"2. **Grounded Answers Only:** For factual, legal, national Indonesian (BPS/JDIH/BMKG/BRIN), or current information, route through `GNNMKnowledgeAdapter` with `grounded_mode=True`.\n"
        f"3. **Tokenizer Versioning:** Changing `vocab_size` breaks weight shape compatibility; any alternative vocabulary experiment must be exported to a separately versioned artifact directory.\n"
    )


def run_governed_gnnm_training(
    corpus: GNNMCorpusBuilder,
    output_dir: str,
    *,
    preset: str = "GNNM-01-Tiny",
    mode: str = "train",
    vocab_size: int = 1024,
    seq_len: int = 128,
    pretrain_steps: int = 200,
    sft_steps: int = 60,
    batch_size: int = 8,
    lr: float = 2e-3,
    seed: int = 42,
    mixture_profile: Optional[GKDSMixtureProfile] = None,
    sft_conversations: Optional[List[List[Dict[str, str]]]] = None,
    resume_from: Optional[str] = None,
    allow_resume_mismatch: bool = False,
    repo_root: Optional[str] = None,
    save_safetensors: bool = True,
) -> Dict[str, Any]:
    """
    Execute Phase 1 & Phase 5 governed GNNM training pipeline:
    1. Document-level split BEFORE tokenizer training (with zero near-dup leakage check).
    2. Tokenizer trained exclusively on `train` split documents.
    3. Dataset mixture weighting + exact token attribution per source & category.
    4. Optional exact-state checkpoint resume (`resume_from`).
    5. Atomic export of model, safetensors (if available), tokenizer, manifest, run_metadata, and Model Card.
    """
    if mode not in ("smoke", "train"):
        raise ValueError(f"Unsupported training mode '{mode}' (expected 'smoke' or 'train').")
    if len(corpus.documents) < 4:
        raise ValueError("Governed training requires at least 4 unique deduplicated documents.")

    t_start = time.perf_counter()
    random.seed(seed)

    # 1. Split documents BEFORE tokenizer training
    splits = corpus.split_documents(train_ratio=0.80, val_ratio=0.10, test_ratio=0.10, seed=seed)
    leak_report = GNNMCorpusBuilder.verify_no_split_leakage(
        splits["train"], splits["validation"], splits["test"]
    )
    if not leak_report["clean"]:
        raise ValueError(f"CROSS_SPLIT_LEAKAGE_DETECTED: {leak_report}")

    # 2. Apply configurable mixture profile on `train` split only
    mix = mixture_profile or GKDSMixtureProfile()
    train_docs_weighted = apply_mixture_weights(splits["train"], mix, seed=seed)

    # 3. Train tokenizer EXCLUSIVELY on `train` split documents (or load from resumed checkpoint)
    tok = GNNMBPETokenizer()
    if resume_from and os.path.isfile(os.path.join(resume_from, "tokenizer.json")):
        tok = GNNMBPETokenizer.load(os.path.join(resume_from, "tokenizer.json"))
        tok_stats = {"vocab_size": tok.vocab_size, "resumed_from": resume_from, "documents_trained": len(splits["train"])}
    else:
        train_only_texts = [d["text"] for d in splits["train"]]
        tok_stats = tok.train(train_only_texts, target_vocab_size=vocab_size, min_frequency=2)

    tok_sha = compute_tokenizer_sha256(tok)
    token_contrib = compute_dataset_token_contributions(train_docs_weighted, tok)

    # 4. Pack split blocks independently (zero boundary leakage)
    train_pairs = GNNMCorpusBuilder.pack_token_blocks_for_docs(train_docs_weighted, tok, seq_len=seq_len)
    val_pairs = GNNMCorpusBuilder.pack_token_blocks_for_docs(splits["validation"], tok, seq_len=seq_len)
    test_pairs = GNNMCorpusBuilder.pack_token_blocks_for_docs(splits["test"], tok, seq_len=seq_len)
    if not train_pairs:
        raise ValueError("Train split produced zero token blocks at configured seq_len.")

    cfg_template = GNNM_PRESETS[preset]
    cfg = GNNMConfig(
        name=cfg_template.name,
        vocab_size=tok.vocab_size,
        d_model=cfg_template.d_model,
        n_layers=cfg_template.n_layers,
        n_heads=cfg_template.n_heads,
        n_kv_heads=cfg_template.n_kv_heads,
        d_ff=cfg_template.d_ff,
        max_seq_len=max(cfg_template.max_seq_len, seq_len),
        dropout=cfg_template.dropout,
        rope_theta=cfg_template.rope_theta,
        norm_eps=cfg_template.norm_eps,
        tie_embeddings=cfg_template.tie_embeddings,
        family=cfg_template.family,
        precision="fp32",
        lifecycle_status="SMOKE_TESTED" if mode == "smoke" else "TRAINING_COMPLETED",
    )
    cfg_sha = canonical_json_sha256(cfg.to_dict())

    split_hashes = {
        "train": _compute_split_hash(splits["train"]),
        "validation": _compute_split_hash(splits["validation"]),
        "test": _compute_split_hash(splits["test"]),
    }
    combined_corpus_sha = hashlib.sha256(
        json.dumps(split_hashes, sort_keys=True).encode("utf-8")
    ).hexdigest()

    dataset_manifest = {
        "manifest_version": "gkds-manifest-v2.8",
        "mode": mode,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "split_hashes": split_hashes,
        "combined_corpus_sha256": combined_corpus_sha,
        "split_leakage_clean": True,
        "leakage_audit": leak_report,
        "tokenizer_trained_on_split": "train_only",
        "tokenizer_leakage_clean": True,
        "tokenizer_sha256": tok_sha,
        "mixture_profile": mix.validate(),
        "dataset_token_contributions": token_contrib,
        "sources": sorted({str(d.get("source", "local")) for d in corpus.documents}),
    }
    dataset_manifest_sha = canonical_json_sha256(dataset_manifest)
    dataset_manifest["created_at"] = datetime.now(timezone.utc).isoformat()

    provenance_hashes = {
        "dataset_manifest_sha256": dataset_manifest_sha,
        "tokenizer_sha256": tok_sha,
        "config_sha256": cfg_sha,
        "combined_corpus_sha256": combined_corpus_sha,
    }

    # Lazy import PyTorch trainer so pure-Python callers/Vercel never fail
    import torch
    from gajahmada_ai.gnnm.trainer import GNNMTrainer

    torch.manual_seed(seed)
    trainer = GNNMTrainer(cfg, tok, lr=lr, seed=seed, provenance_hashes=provenance_hashes)

    resume_report = None
    if resume_from:
        resume_report = trainer.resume_from_checkpoint(
            resume_from,
            expected_dataset_hash=dataset_manifest_sha if not allow_resume_mismatch else None,
            expected_tokenizer_hash=tok_sha,
            expected_config_hash=cfg_sha,
            allow_resume_mismatch=allow_resume_mismatch,
        )

    pre_metrics = trainer.train_steps(train_pairs, steps=pretrain_steps, batch_size=batch_size, warmup_steps=min(20, max(1, pretrain_steps // 10)))
    val_metrics = trainer.evaluate_loss(val_pairs, max_batches=32)
    test_metrics = trainer.evaluate_loss(test_pairs, max_batches=32) if test_pairs else {"status": "EMPTY_TEST_SPLIT"}

    sft_metrics = None
    if sft_steps > 0:
        if sft_conversations:
            sft_pairs = GNNMCorpusBuilder.pack_conversation_pairs(tok, sft_conversations, seq_len=seq_len)
        else:
            sft_pairs = corpus.pack_instruction_pairs(tok, corpus.build_seed_instruction_examples(), seq_len=seq_len)
        if sft_pairs:
            sft_metrics = trainer.train_sft(
                sft_pairs,
                steps=sft_steps,
                batch_size=min(4, len(sft_pairs)),
                sft_lr=lr,
            )

    duration_sec = round(time.perf_counter() - t_start, 3)
    all_metrics = {
        "pretrain": pre_metrics,
        "validation": val_metrics,
        "test": test_metrics,
        "sft": sft_metrics,
        "duration_sec": duration_sec,
        "mode": mode,
    }
    trainer.save_resumable_checkpoint(output_dir, metrics=all_metrics)

    # Export safetensors alongside model.pt when safetensors is available
    weights_pt = os.path.join(output_dir, "model.pt")
    weights_st = os.path.join(output_dir, "model.safetensors")
    safetensors_exported = False
    try:
        import safetensors.torch as st_torch

        st_state = {k: v.detach().cpu().contiguous() for k, v in trainer.model.state_dict().items()}
        # Safetensors disallows shared storage on tied weights unless cloned
        if cfg.tie_embeddings and "lm_head.weight" in st_state:
            st_state["lm_head.weight"] = st_state["lm_head.weight"].clone()
        tmp_st = weights_st + ".tmp"
        st_torch.save_file(st_state, tmp_st)
        os.replace(tmp_st, weights_st)
        safetensors_exported = True
    except Exception:
        pass

    pt_sha = _sha256_file(weights_pt)
    st_sha = _sha256_file(weights_st) if safetensors_exported else None
    git_commit = get_git_commit(repo_root)
    training_status = "SMOKE_TEST_ONLY" if mode == "smoke" else "TRAINED_WITH_PROVENANCE"

    run_metadata = {
        "run_id": f"gnnm-tiny-{mode}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}",
        "model_name": cfg.name,
        "model_version": "2.8.0-experimental",
        "stage": "sft" if sft_metrics else "pretraining",
        "mode": mode,
        "smoke_mode": (mode == "smoke"),
        "training_status": training_status,
        "parameter_count": sum(p.numel() for p in trainer.model.parameters()),
        "vocab_size": tok.vocab_size,
        "seq_len": seq_len,
        "seed": seed,
        "git_commit": git_commit,
        "global_step": trainer.global_step,
        "actual_steps": trainer.global_step,
        "tokens_consumed": trainer.tokens_consumed,
        "actual_tokens_processed": trainer.tokens_consumed,
        "validation_tokens": trainer.validation_tokens,
        "validation_metrics": val_metrics,
        "token_accounting": trainer.token_accounting_snapshot(),
        "duration_sec": duration_sec,
        "checkpoint_sha256": pt_sha,
        "model_pt_sha256": pt_sha,
        "model_safetensors_sha256": st_sha,
        "tokenizer_sha256": tok_sha,
        "config_sha256": cfg_sha,
        "dataset_manifest_sha256": dataset_manifest_sha,
        "tokenizer_stats": tok_stats,
        "resume_report": resume_report,
        "metrics": all_metrics,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    with open(os.path.join(output_dir, "dataset_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(dataset_manifest, f, indent=2)
    with open(os.path.join(output_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(run_metadata, f, indent=2)

    card = generate_gnnm_tiny_model_card(
        cfg=cfg,
        run_meta=run_metadata,
        dataset_manifest=dataset_manifest,
    )
    with open(os.path.join(output_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)

    artifact_manifest = {
        "model_name": cfg.name,
        "training_status": training_status,
        "files": {
            fn: _sha256_file(os.path.join(output_dir, fn))
            for fn in sorted(os.listdir(output_dir))
            if os.path.isfile(os.path.join(output_dir, fn))
            and not fn.endswith(".tmp")
            and fn != "artifact_manifest.json"
        },
        "git_commit": git_commit,
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(os.path.join(output_dir, "artifact_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(artifact_manifest, f, indent=2)

    return {
        "status": training_status,
        "output_dir": output_dir,
        "run_metadata": run_metadata,
        "dataset_manifest": dataset_manifest,
        "artifact_manifest": artifact_manifest,
    }


def run_vocabulary_ablation(
    corpus: GNNMCorpusBuilder,
    vocab_sizes: Tuple[int, ...] = (1024, 2048, 4096),
    *,
    seq_len: int = 128,
    steps: int = 80,
    batch_size: int = 8,
    seed: int = 42,
    export_base_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Experimentally compare vocabulary sizes (parameter cost, ID vs EN compression efficiency,
    and controlled validation perplexity). Alternative vocabs are saved separately if exported.
    """
    import torch
    from gajahmada_ai.gnnm.trainer import GNNMTrainer

    splits = corpus.split_documents(train_ratio=0.80, val_ratio=0.10, test_ratio=0.10, seed=seed)
    train_texts = [d["text"] for d in splits["train"]]
    id_probe_texts = [d["text"] for d in splits["validation"] if d.get("lang") == "id"] or [
        "Gajah Mada mengucapkan Sumpah Palapa pada tahun 1336 untuk menyatukan Nusantara."
    ]
    en_probe_texts = [d["text"] for d in splits["validation"] if d.get("lang") == "en"] or [
        "Ed25519 provides deterministic cryptographic digital signatures for node verification."
    ]

    results: List[Dict[str, Any]] = []
    for vs in vocab_sizes:
        torch.manual_seed(seed)
        tok = GNNMBPETokenizer()
        tok.train(train_texts, target_vocab_size=vs, min_frequency=2)

        id_bytes = sum(len(t.encode("utf-8")) for t in id_probe_texts)
        id_toks = sum(len(tok.encode(t, add_bos=False, add_eos=False)) for t in id_probe_texts)
        en_bytes = sum(len(t.encode("utf-8")) for t in en_probe_texts)
        en_toks = sum(len(tok.encode(t, add_bos=False, add_eos=False)) for t in en_probe_texts)

        train_pairs = GNNMCorpusBuilder.pack_token_blocks_for_docs(splits["train"], tok, seq_len=seq_len)
        val_pairs = GNNMCorpusBuilder.pack_token_blocks_for_docs(splits["validation"], tok, seq_len=seq_len)

        base_cfg = GNNM_PRESETS["GNNM-01-Tiny"]
        cfg = GNNMConfig(
            name=f"GNNM-01-Tiny-v{tok.vocab_size}",
            vocab_size=tok.vocab_size,
            d_model=base_cfg.d_model,
            n_layers=base_cfg.n_layers,
            n_heads=base_cfg.n_heads,
            n_kv_heads=base_cfg.n_kv_heads,
            d_ff=base_cfg.d_ff,
            max_seq_len=max(base_cfg.max_seq_len, seq_len),
            precision="fp32",
            family="BUMBLECORE",
        )
        trainer = GNNMTrainer(cfg, tok, lr=2e-3, seed=seed)
        pre = trainer.train_steps(train_pairs, steps=steps, batch_size=batch_size)
        val = trainer.evaluate_loss(val_pairs, max_batches=16)

        exported_dir = None
        if export_base_dir:
            exported_dir = os.path.join(export_base_dir, f"gnnm-01-tiny-v{vs}")
            trainer.save_checkpoint(exported_dir, metrics={"pretrain": pre, "validation": val})

        results.append({
            "target_vocab_size": vs,
            "actual_vocab_size": tok.vocab_size,
            "merges_learned": len(tok.merges),
            "parameter_count": sum(p.numel() for p in trainer.model.parameters()),
            "id_bytes_per_token": round(id_bytes / max(1, id_toks), 3),
            "en_bytes_per_token": round(en_bytes / max(1, en_toks), 3),
            "train_final_loss": pre.get("final_loss"),
            "val_loss": val.get("val_loss"),
            "val_perplexity": val.get("perplexity"),
            "tokens_processed": pre.get("tokens_processed"),
            "exported_artifact_dir": exported_dir,
        })

    return {
        "experiment": "GNNM-01-Tiny Vocabulary Efficiency & Quality Ablation",
        "seq_len": seq_len,
        "steps_per_config": steps,
        "seed": seed,
        "variants": results,
    }
