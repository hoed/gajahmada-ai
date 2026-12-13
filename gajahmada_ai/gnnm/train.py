"""
GajahMada GNNM BumbleCore — Hardened Pretraining & SFT CLI (Release 2.6).

Enforces:
- Strict dataset governance: seed corpus allowed ONLY with `--smoke`; full pretraining and
  full SFT strictly reject missing/unapproved external datasets & manifests.
- Tokenizer lock BEFORE model instantiation (verifies vocab size & 303M tolerance).
- True token accounting & stopping at `target_tokens`.
- Exact configured SFT learning rate (no hidden upward override).
- Verifiable run metadata & provenance hashes (`config_sha256`, `dataset_manifest_sha256`, `tokenizer_sha256`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from typing import Any, Dict, List, Optional

import yaml

from gajahmada_ai.gnnm.bumblecore.architecture import (
    BumbleCoreConfig,
    build_bumblecore_300m_config,
    build_bumblecore_smoke_config,
)
from gajahmada_ai.gnnm.bumblecore.data_pipeline import (
    BumbleCoreDataPipeline,
    pack_multiturn_sft_pairs,
)
from gajahmada_ai.gnnm.bumblecore.dataset_governance import (
    sha256_file,
    validate_dataset_and_manifest,
    validate_sft_dataset,
)
from gajahmada_ai.gnnm.bumblecore.preflight import run_bumblecore_preflight
from gajahmada_ai.gnnm.dataset import GNNMCorpusBuilder
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.gnnm.trainer import GNNMTrainer


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def load_yaml_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_config_from_yaml(raw: Dict[str, Any], smoke: bool = False, vocab_override: Optional[int] = None) -> BumbleCoreConfig:
    if smoke:
        return build_bumblecore_smoke_config(vocab_size=vocab_override or 512, max_seq_len=64)
    m = dict(raw.get("model", {}))
    if vocab_override is not None:
        m["vocab_size"] = vocab_override
    valid = BumbleCoreConfig.__dataclass_fields__.keys()
    return build_bumblecore_300m_config(**{k: v for k, v in m.items() if k in valid})


def _build_seed_multiturn_sft() -> List[List[Dict[str, str]]]:
    """Seed SFT conversations permitted ONLY for `--smoke` validation."""
    sys_msg = "Kamu adalah GajahMada BumbleCore, model bahasa asli Indonesia. Jawab akurat, jujur, dan ringkas."
    return [
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": "Siapa Mahapatih Gajah Mada?"},
            {"role": "assistant", "content": "Gajah Mada adalah Mahapatih Majapahit yang mengucapkan Sumpah Palapa pada tahun 1336."},
            {"role": "user", "content": "Apa tujuan sumpah itu?"},
            {"role": "assistant", "content": "Tujuannya adalah menyatukan seluruh wilayah Nusantara di bawah Majapahit."},
        ],
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": "What is RMSNorm in a Transformer?"},
            {"role": "assistant", "content": "RMSNorm normalizes activations using their root mean square without mean centering."},
        ],
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": "Jika kamu tidak tahu jawabannya, apa yang harus dilakukan?"},
            {"role": "assistant", "content": "Saya harus menyatakan dengan jujur bahwa informasi belum tersedia dan tidak mengarang jawaban."},
        ],
    ]


def _load_jsonl_texts(path: str) -> List[str]:
    texts: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if isinstance(obj, dict) and obj.get("text"):
                texts.append(str(obj["text"]))
    return texts


def _load_sft_conversations(path: str) -> List[List[Dict[str, str]]]:
    convs: List[List[Dict[str, str]]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if isinstance(obj, dict) and isinstance(obj.get("messages"), list):
                convs.append(obj["messages"])
    return convs


def execute_training_run(
    config_path: str,
    stage: str = "pretraining",
    preflight_only: bool = False,
    resume: str = "none",
    smoke: bool = False,
    dataset_path: Optional[str] = None,
    tokenizer_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    steps_override: Optional[int] = None,
    target_tokens_override: Optional[int] = None,
    allow_resume_mismatch: bool = False,
    save_every: Optional[int] = None,
    init_from: Optional[str] = None,
    registry_db_path: Optional[str] = None,
    hf_repo: Optional[str] = None,
    hf_upload_every: int = 0,
    training_lease: Optional[Any] = None,
) -> Dict[str, Any]:
    raw_cfg = load_yaml_config(config_path)
    cfg = build_config_from_yaml(raw_cfg, smoke=smoke)
    tr_cfg = raw_cfg.get("sft" if stage == "sft" else "training", {})
    out_dir = output_dir or (
        os.path.join(raw_cfg.get("output", {}).get("checkpoint_dir", "./models/bumblecore-300m"), stage)
        if not smoke
        else os.path.join("./models/bumblecore-smoke", stage)
    )

    # Auto-detect cross-stage `pretraining -> sft` initialization when `--resume <pretrain_dir>` is passed
    if stage == "sft" and init_from is None and resume not in ("none", "auto") and os.path.isdir(resume):
        pre_meta_path = os.path.join(resume, "run_metadata.json")
        is_pretrain_src = os.path.basename(os.path.normpath(resume)) == "pretraining"
        if os.path.isfile(pre_meta_path):
            try:
                with open(pre_meta_path, "r", encoding="utf-8") as pmf:
                    is_pretrain_src = json.load(pmf).get("stage") == "pretraining"
            except Exception:
                pass
        if is_pretrain_src:
            init_from = resume
            resume = "none"

    # ── 1. Strict Dataset Governance (NO seed fallback for full pretraining or full SFT) ──
    dataset_validation: Optional[Dict[str, Any]] = None
    if not smoke:
        if not dataset_path:
            if not preflight_only:
                return {
                    "mode": "blocked",
                    "stage": stage,
                    "status": "DATASET_GOVERNANCE_FAILED",
                    "error": (
                        f"Full {stage} strictly requires an approved external dataset directory with dataset_manifest.json "
                        "(--dataset <dir>). Seed corpus is permitted ONLY with --smoke."
                    ),
                }
        else:
            if stage == "sft":
                min_sft = int(raw_cfg.get("sft", {}).get("min_sft_examples", 100))
                dataset_validation = validate_sft_dataset(dataset_path, min_examples=min_sft, require_approved=True)
            else:
                dataset_validation = validate_dataset_and_manifest(dataset_path, require_approved=True, min_documents=1)
            if not dataset_validation["valid"]:
                return {
                    "mode": "blocked",
                    "stage": stage,
                    "status": "DATASET_GOVERNANCE_FAILED",
                    "dataset_errors": dataset_validation["errors"],
                    "error": "External dataset manifest/license/integrity validation failed; training refused.",
                }
            ds_manifest_obj = dataset_validation["manifest"] or {}
            if ds_manifest_obj.get("source") == "huggingface":
                from gajahmada_ai.gnnm.data.huggingface.dataset_manifest import verify_hf_dataset_manifest

                hf_ver = verify_hf_dataset_manifest(dataset_path)
                if not hf_ver["valid"]:
                    return {
                        "mode": "blocked",
                        "stage": stage,
                        "status": "DATASET_GOVERNANCE_FAILED",
                        "dataset_errors": hf_ver["errors"],
                        "error": "Hugging Face dataset manifest provenance/approval verification failed.",
                    }
            if registry_db_path:
                from gajahmada_ai.gnnm.data.huggingface.dataset_registry import HuggingFaceDatasetRegistry

                hf_reg = HuggingFaceDatasetRegistry(db_path=registry_db_path)
                try:
                    hf_reg.assert_ready_for_training(str(ds_manifest_obj.get("dataset_id", "")))
                except (KeyError, PermissionError) as exc:
                    return {
                        "mode": "blocked",
                        "stage": stage,
                        "status": "DATASET_NOT_READY_FOR_TRAINING",
                        "error": str(exc),
                    }

    preflight = run_bumblecore_preflight(
        cfg=cfg,
        micro_batch_size=int(tr_cfg.get("micro_batch_size", 2)),
        grad_accum_steps=int(tr_cfg.get("gradient_accumulation_steps", 1 if smoke else 16)),
        target_tokens=target_tokens_override or raw_cfg.get("training", {}).get("target_tokens"),
        dataset_path=dataset_path,
        checkpoint_dir=out_dir,
    )
    if preflight_only:
        return {"mode": "preflight", "stage": stage, "preflight": preflight, "dataset_validation": dataset_validation}

    if not preflight["preflight_passed"]:
        return {
            "mode": "blocked",
            "stage": stage,
            "status": "PREFLIGHT_BLOCKED",
            "preflight": preflight,
            "error": "Preflight failed; training refused to start without required hardware/resources.",
        }

    run_id = f"bc-{stage}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
    started_at = datetime.now(timezone.utc).isoformat()

    # ── 2. Load dataset handles (bounded streaming for external datasets; seed ONLY for --smoke) ──
    tr_file: Optional[str] = None
    va_file: Optional[str] = None
    if smoke:
        pipe = BumbleCoreDataPipeline(
            dataset_id="smoke-seed-validation",
            dataset_version="smoke-1.0",
            train_ratio=0.80,
            val_ratio=0.10,
            test_ratio=0.10,
        )
        seed_builder = GNNMCorpusBuilder()
        seed_builder.load_seed_multilingual_corpus()
        for doc in seed_builder.documents:
            pipe.ingest_record(text=doc["text"], source_name=doc["source"], license_name="MIT", language=doc["lang"])
        manifest = pipe.manifest()
        dataset_manifest_sha256 = manifest["manifest_sha256"]
        train_texts = [r["text"] for r in (pipe.get_split("train") or pipe.records)]
        val_texts = [r["text"] for r in (pipe.get_split("validation") or pipe.records[-2:])]
        sft_convs = _build_seed_multiturn_sft()
        sft_val_convs = sft_convs[-1:]
    else:
        assert dataset_validation is not None and dataset_path is not None
        manifest = dataset_validation["manifest"]
        dataset_manifest_sha256 = sha256_file(os.path.join(dataset_path, "dataset_manifest.json"))
        tr_file = os.path.join(dataset_path, manifest.get("train_split", "train.jsonl"))
        va_file = os.path.join(dataset_path, manifest.get("validation_split", "validation.jsonl"))
        train_texts = []
        val_texts = []
        sft_convs = []
        sft_val_convs = []

    # ── 3. Tokenizer Lock BEFORE Model Instantiation (Phase 3 & Section 12 SFT Inheritance) ──
    tok_candidates = [
        tokenizer_path,
        os.path.join(init_from, "tokenizer.json") if init_from else None,
        os.path.join(out_dir, "tokenizer.json") if resume != "none" else None,
        os.path.join(resume, "tokenizer.json") if (resume not in ("none", "auto") and os.path.isdir(resume)) else None,
    ]
    resolved_tok_path = next((p for p in tok_candidates if p and os.path.isfile(p)), None)
    if resolved_tok_path:
        tokenizer = GNNMBPETokenizer.load(resolved_tok_path)
    elif stage == "sft" and not smoke:
        return {
            "mode": "blocked",
            "stage": "sft",
            "status": "SFT_TOKENIZER_MISSING",
            "error": "Full SFT must inherit the locked tokenizer from a pretrained checkpoint (--init-from <dir> or --tokenizer <path>).",
        }
    else:
        tokenizer = GNNMBPETokenizer()
        if train_texts:
            tokenizer.train(train_texts, target_vocab_size=cfg.vocab_size)
        elif tr_file and os.path.isfile(tr_file) and stage == "pretraining":
            # Bounded sample of up to 2,000 documents for fast incremental BPE training
            sample_texts: List[str] = []
            with open(tr_file, "r", encoding="utf-8") as tf:
                for line in tf:
                    if len(sample_texts) >= 2000:
                        break
                    raw = line.strip()
                    if not raw:
                        continue
                    obj = json.loads(raw)
                    if isinstance(obj, dict) and obj.get("text"):
                        sample_texts.append(str(obj["text"]))
            if sample_texts:
                print(f"[BumbleCore] Training BPE tokenizer on {len(sample_texts)} docs (target_vocab={cfg.vocab_size})...", flush=True)
                t0_tok = time.time()
                tokenizer.train(sample_texts, target_vocab_size=cfg.vocab_size)
                print(f"[BumbleCore] Tokenizer ready: vocab_size={tokenizer.vocab_size} ({time.time() - t0_tok:.1f}s)", flush=True)

    # Rebuild & re-validate config against locked tokenizer vocab_size BEFORE model instantiation
    cfg = build_config_from_yaml(raw_cfg, smoke=smoke, vocab_override=tokenizer.vocab_size)
    tokenizer_sha256 = _sha256_json({"format": "gnnm-bpe-v1", "vocab_size": tokenizer.vocab_size, "merges": tokenizer.merges})
    if not smoke and manifest.get("tokenizer_hash") and not allow_resume_mismatch:
        if manifest["tokenizer_hash"] != tokenizer_sha256:
            return {
                "mode": "blocked",
                "stage": stage,
                "status": "DATASET_GOVERNANCE_FAILED",
                "dataset_errors": ["TOKENIZER_HASH_MISMATCH"],
                "error": "Dataset manifest tokenizer_hash does not match the active BumbleCore tokenizer.",
            }
    config_sha256 = _sha256_json(cfg.to_dict())
    if not smoke:
        os.makedirs(out_dir, exist_ok=True)
        cfg.save(os.path.join(out_dir, "config.json"))
        tokenizer.save(os.path.join(out_dir, "tokenizer.json"))
        with open(os.path.join(out_dir, "dataset_manifest.json"), "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)

    # ── 4. Build Streaming / Packed Data Sources ──
    from gajahmada_ai.gnnm.bumblecore.streaming_loader import StreamingPretrainDataset, StreamingSFTDataset

    seq_len = min(cfg.max_seq_len, 64 if smoke else cfg.max_seq_len)
    seed_val = int(raw_cfg.get("training", {}).get("seed", 42))
    if smoke:
        if stage == "sft":
            train_pairs: Any = pack_multiturn_sft_pairs(tokenizer, sft_convs, seq_len=seq_len)
            val_pairs: Any = pack_multiturn_sft_pairs(tokenizer, sft_val_convs, seq_len=seq_len)
        else:
            cb_tr = GNNMCorpusBuilder()
            cb_tr.documents = [{"text": t} for t in train_texts]
            cb_va = GNNMCorpusBuilder()
            cb_va.documents = [{"text": t} for t in val_texts]
            train_pairs = cb_tr.pack_token_blocks(tokenizer, seq_len=seq_len)
            val_pairs = cb_va.pack_token_blocks(tokenizer, seq_len=seq_len)
            if not val_pairs and len(train_pairs) >= 2:
                val_pairs = train_pairs[-2:]
    else:
        assert tr_file is not None
        if stage == "sft":
            train_pairs = StreamingSFTDataset(tr_file, tokenizer, seq_len=seq_len, seed=seed_val, cycle=True)
            val_pairs = StreamingSFTDataset(va_file, tokenizer, seq_len=seq_len, shuffle_buffer_size=1, seed=seed_val, cycle=False) if (va_file and os.path.isfile(va_file)) else []
        else:
            train_pairs = StreamingPretrainDataset(tr_file, tokenizer, seq_len=seq_len, seed=seed_val, cycle=True)
            val_pairs = StreamingPretrainDataset(va_file, tokenizer, seq_len=seq_len, shuffle_buffer_size=1, seed=seed_val, cycle=False) if (va_file and os.path.isfile(va_file)) else []

    # ── 5. Initialize Trainer with Exact Configured LR & Provenance Hashes ──
    from gajahmada_ai.gnnm.recovery import atomic_write_json

    configured_lr = float(tr_cfg.get("lr", 5e-5 if stage == "sft" else 3e-4))
    steps = steps_override if steps_override is not None else (4 if smoke else int(tr_cfg.get("max_steps", 100)))
    batch_size = 2 if smoke else int(tr_cfg.get("micro_batch_size", 2))
    grad_accum = 1 if smoke else int(tr_cfg.get("gradient_accumulation_steps", 16))
    warmup = 1 if smoke else int(tr_cfg.get("warmup_steps", 500))
    target_toks = target_tokens_override if target_tokens_override is not None else (
        None if smoke else tr_cfg.get("target_tokens")
    )
    ckpt_every = save_every if save_every is not None else (0 if smoke else int(tr_cfg.get("save_every", 10)))

    trainer = GNNMTrainer(
        cfg=cfg,
        tokenizer=tokenizer,
        lr=configured_lr,
        min_lr_ratio=float(tr_cfg.get("min_lr_ratio", 0.1)),
        weight_decay=float(raw_cfg.get("training", {}).get("weight_decay", 0.01)),
        grad_clip=float(raw_cfg.get("training", {}).get("grad_clip", 1.0)),
        seed=int(raw_cfg.get("training", {}).get("seed", 42)),
        precision=cfg.precision,
        provenance_hashes={
            "config_sha256": config_sha256,
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "tokenizer_sha256": tokenizer_sha256,
        },
        stage=stage,
        smoke_mode=smoke,
    )

    initialized_info = None
    if init_from:
        initialized_info = trainer.initialize_weights_from_checkpoint(init_from)
        print(
            f"[BumbleCore] Initialized {stage} weights from pretrained checkpoint ({os.path.abspath(init_from)}) "
            "with fresh optimizer & step=0.",
            flush=True,
        )

    resumed_info = None
    has_auto_ckpt = os.path.isfile(os.path.join(out_dir, "model.pt")) or os.path.isdir(os.path.join(out_dir, "_snapshots"))
    if resume == "auto" and has_auto_ckpt:
        resumed_info = trainer.resume_from_checkpoint(
            out_dir,
            expected_dataset_hash=dataset_manifest_sha256,
            expected_tokenizer_hash=tokenizer_sha256,
            expected_config_hash=config_sha256,
            expected_target_tokens=int(target_toks) if target_toks is not None else None,
            allow_resume_mismatch=allow_resume_mismatch,
            stream_source=train_pairs,
        )
    elif resume not in ("none", "auto") and os.path.isdir(resume):
        resumed_info = trainer.resume_from_checkpoint(
            resume,
            expected_dataset_hash=dataset_manifest_sha256,
            expected_tokenizer_hash=tokenizer_sha256,
            expected_config_hash=config_sha256,
            expected_target_tokens=int(target_toks) if target_toks is not None else None,
            allow_resume_mismatch=allow_resume_mismatch,
            stream_source=train_pairs,
        )

    if resumed_info:
        print(
            f"[BumbleCore] RESUMED checkpoint ({resumed_info.get('recovery_mode')}) -> global_step={trainer.global_step}, "
            f"tokens_consumed={trainer.tokens_consumed:,} ({os.path.abspath(out_dir)})",
            flush=True,
        )
        if not resumed_info.get("stream_restored") and hasattr(train_pairs, "skip_sequences"):
            train_pairs.skip_sequences = trainer.dataset_cursor
    else:
        print(
            f"[BumbleCore] No existing model.pt at {os.path.abspath(out_dir)} — starting fresh from step 0.",
            flush=True,
        )

    def _flush_checkpoint_and_metadata(current_train_metrics: Dict[str, Any], quick_val: bool = False) -> Dict[str, Any]:
        v_metrics = trainer.evaluate_loss(val_pairs, max_batches=4 if quick_val else 16)
        trainer.model.train()
        os.makedirs(out_dir, exist_ok=True)
        atomic_write_json(os.path.join(out_dir, "dataset_manifest.json"), manifest)
        trainer.save_resumable_checkpoint(
            out_dir,
            metrics={"train": current_train_metrics, "validation": v_metrics},
            stream_source=train_pairs,
        )
        c_sha = sha256_file(os.path.join(out_dir, "model.pt"))
        meta = {
            "release": "bumblecore-2.6",
            "run_id": run_id,
            "stage": stage,
            "smoke_mode": smoke,
            "git_commit": _git_commit(),
            "config_sha256": config_sha256,
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "tokenizer_sha256": tokenizer_sha256,
            "checkpoint_sha256": c_sha,
            "exact_trainable_parameters": sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
            "seed": trainer.seed,
            "python_version": platform.python_version(),
            "hardware": preflight["hardware_measured"],
            "started_at": started_at,
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "initialized_from_pretraining": initialized_info,
            "resumed_from": resumed_info,
            "configured_lr": configured_lr,
            "actual_steps": current_train_metrics["steps"],
            "global_step": current_train_metrics["global_step"],
            "actual_tokens_processed": current_train_metrics["tokens_processed"],
            "token_accounting": current_train_metrics["token_accounting"],
            "train_metrics": current_train_metrics,
            "validation_metrics": v_metrics,
            "checkpoint_dir": out_dir,
        }
        try:
            from gajahmada_ai.gnnm.bumblecore.checkpoint_trust import sign_training_manifest
            from gajahmada_ai.security.crypto import NodeIdentity

            if os.path.isfile("node_key.pem"):
                meta = sign_training_manifest(meta, NodeIdentity(key_path="node_key.pem"))
        except Exception:
            pass
        atomic_write_json(os.path.join(out_dir, "run_metadata.json"), meta)
        return meta

    def _upload_checkpoint_to_hf(step_label: Any) -> Optional[str]:
        if not hf_repo or smoke:
            return None
        try:
            from huggingface_hub import HfApi, get_token

            token = os.environ.get("HF_TOKEN", "").strip() or get_token()
            if not token:
                print("[BumbleCore][HF-UPLOAD] Dilewati: HF_TOKEN / login hf belum tersedia.", flush=True)
                return None
            api = HfApi(token=token)
            api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True)
            allow = [
                "config.json",
                "tokenizer.json",
                "model.pt",
                "model.safetensors",
                "trainer_state.pt",
                "run_metadata.json",
                "dataset_manifest.json",
            ]
            res_up = api.upload_folder(
                folder_path=out_dir,
                repo_id=hf_repo,
                repo_type="model",
                allow_patterns=allow,
                commit_message=f"SFT checkpoint step {step_label}",
            )
            url = str(getattr(res_up, "commit_url", "") or f"https://huggingface.co/{hf_repo}")
            print(f"[BumbleCore][HF-UPLOAD] Step {step_label} -> {url}", flush=True)
            return url
        except Exception as exc:
            print(f"[BumbleCore][HF-UPLOAD] Peringatan gagal upload step {step_label}: {exc}", flush=True)
            return None

    def _periodic_on_step(entry: Dict[str, Any]) -> None:
        if training_lease is not None:
            training_lease.assert_owned()
        if ckpt_every <= 0:
            return
        g_step = int(entry.get("global_step") or 0)
        if g_step == 1 or (g_step % ckpt_every == 0):
            snap = {
                "steps": g_step,
                "global_step": g_step,
                "tokens_processed": trainer.tokens_consumed,
                "token_accounting": trainer.token_accounting_snapshot(),
                "final_loss": entry.get("train_loss"),
            }
            _flush_checkpoint_and_metadata(snap, quick_val=True)
            print(f"[BumbleCore] Auto-saved verified checkpoint @ step {g_step} -> {out_dir}", flush=True)
            if hf_repo and hf_upload_every > 0 and (g_step % hf_upload_every == 0):
                _upload_checkpoint_to_hf(g_step)

    if stage == "sft":
        train_metrics = trainer.train_sft(
            train_pairs,
            steps=steps,
            batch_size=batch_size,
            sft_lr=configured_lr,
            grad_accum_steps=grad_accum,
            warmup_steps=warmup,
            target_tokens=target_toks,
            val_pairs=val_pairs,
            eval_interval=max(1, steps // 2),
            on_step=_periodic_on_step if ckpt_every > 0 or training_lease is not None else None,
        )
    else:
        train_metrics = trainer.train_steps(
            train_pairs,
            steps=steps,
            batch_size=batch_size,
            grad_accum_steps=grad_accum,
            warmup_steps=warmup,
            target_tokens=target_toks,
            val_pairs=val_pairs,
            eval_interval=max(1, steps // 2),
            on_step=_periodic_on_step if ckpt_every > 0 or training_lease is not None else None,
        )

    final_meta = _flush_checkpoint_and_metadata(train_metrics, quick_val=False)
    if hf_repo and not smoke:
        hf_url = _upload_checkpoint_to_hf(final_meta.get("global_step", "final"))
        if hf_url:
            final_meta["hf_upload_url"] = hf_url
    if not smoke and registry_db_path and manifest.get("dataset_id"):
        from gajahmada_ai.gnnm.data.huggingface.dataset_registry import HuggingFaceDatasetRegistry

        HuggingFaceDatasetRegistry(db_path=registry_db_path).record_actual_training_consumption(
            str(manifest["dataset_id"]),
            int(train_metrics.get("tokens_processed") or 0),
        )
    return final_meta


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="GajahMada GNNM BumbleCore Training CLI (Release 2.6)")
    parser.add_argument("--config", default="configs/bumblecore_300m.yaml", help="Path to YAML config")
    parser.add_argument("--stage", choices=["pretraining", "sft"], default="pretraining")
    parser.add_argument("--preflight", action="store_true", help="Run hardware/resource preflight only")
    parser.add_argument("--resume", default="none", help="'none', 'auto', or checkpoint dir path")
    parser.add_argument("--smoke", action="store_true", help="Run small CPU smoke validation (seed data allowed ONLY here)")
    parser.add_argument("--dataset", default=None, help="Approved external dataset directory with dataset_manifest.json")
    parser.add_argument("--tokenizer", default=None, help="Frozen tokenizer.json path")
    parser.add_argument("--output-dir", default=None, help="Checkpoint output directory")
    parser.add_argument("--steps", type=int, default=None, help="Override training step count")
    parser.add_argument("--target-tokens", type=int, default=None, help="Override target consumed token budget")
    parser.add_argument("--allow-resume-mismatch", action="store_true", help="Explicitly override dataset/tokenizer hash mismatch on resume")
    parser.add_argument("--save-every", type=int, default=None, help="Periodic checkpoint interval in steps (default: 10 for full runs)")
    parser.add_argument("--init-from", default=None, help="Pretrained checkpoint directory to initialize SFT weights & tokenizer from")
    parser.add_argument("--registry-db", default=None, help="Optional HuggingFaceDatasetRegistry SQLite path for READY_FOR_TRAINING enforcement & token consumption tracking")
    parser.add_argument("--hf-repo", default=None, help="Optional Hugging Face model repo ID for periodic & final auto-upload (e.g. Hoedhud/GNNM_bumblecore_300m)")
    parser.add_argument("--hf-upload-every", type=int, default=0, help="Auto-upload checkpoint to --hf-repo every N steps (requires --save-every aligned)")
    args = parser.parse_args(argv)

    training_lease = None
    if args.hf_repo and not args.smoke:
        import atexit

        from huggingface_hub import get_token
        from scripts.hf_training_lease import HuggingFaceTrainingLease

        token = os.environ.get("HF_TOKEN", "").strip() or get_token()
        if not token:
            raise RuntimeError(
                "HF_TOKEN or a cached Hugging Face write token is required when --hf-repo is set."
            )
        training_lease = HuggingFaceTrainingLease.acquire(args.hf_repo, token)
        atexit.register(training_lease.release)
        print(
            f"[TRAINING-LEASE] Exclusive checkpoint writer lease acquired for {args.hf_repo}.",
            flush=True,
        )

    result = execute_training_run(
        config_path=args.config,
        stage=args.stage,
        preflight_only=args.preflight,
        resume=args.resume,
        smoke=args.smoke,
        dataset_path=args.dataset,
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        steps_override=args.steps,
        target_tokens_override=args.target_tokens,
        allow_resume_mismatch=args.allow_resume_mismatch,
        save_every=args.save_every,
        init_from=args.init_from,
        registry_db_path=args.registry_db,
        hf_repo=args.hf_repo,
        hf_upload_every=args.hf_upload_every,
        training_lease=training_lease,
    )
    print(json.dumps(result, indent=2, default=str))
    if result.get("status") in ("PREFLIGHT_BLOCKED", "DATASET_GOVERNANCE_FAILED"):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
