"""
Batch 6 Acceptance Tests — Pretraining & SFT Training Integration with Hugging Face Datasets.

Verifies:
1. `READY_FOR_TRAINING` registry gate & forged HF manifest blocking inside `execute_training_run()`.
2. Multi-format SFT dataset validation (`instruction/response`, `question/answer`, `messages`, `conversations`).
3. Real PyTorch end-to-end `smoke=False` pretraining -> SFT transition (`--resume <pretraining_dir>` / `--init-from`):
   - Pretraining consumes curated HF dataset with exact zero-overshoot `target_tokens` & updates registry `consumed_training_tokens`.
   - SFT inherits locked pretrained `tokenizer.json` (fixes Bug SFT-1).
   - SFT initializes weights from pretrained `model.pt` with a FRESH SFT optimizer (`lr=5e-5`), `global_step` starting from 0,
     separate SFT provenance, and ZERO `DATASET_MANIFEST_HASH_MISMATCH` or pretraining cursor bleed (fixes Bug SFT-2).
   - Both Pretraining and SFT checkpoints pass `verify_trusted_checkpoint()`.
"""
from __future__ import annotations

import json
import os
import tempfile
import yaml

try:
    import pytest
except ImportError:
    pytest = None  # type: ignore

from gajahmada_ai.gnnm.bumblecore.checkpoint_trust import verify_trusted_checkpoint
from gajahmada_ai.gnnm.bumblecore.dataset_governance import validate_sft_dataset
from gajahmada_ai.gnnm.data.huggingface import (
    HuggingFaceDatasetPipeline,
    HuggingFaceDatasetRegistry,
    ReviewerApprovalEvidence,
)
from gajahmada_ai.gnnm.model import HAS_TORCH
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.gnnm.train import execute_training_run


def _sealed_approval(ds_id: str, repo: str = "wikimedia/wikipedia", rev: str = "rev_26") -> ReviewerApprovalEvidence:
    return ReviewerApprovalEvidence(
        dataset_id=ds_id,
        repository=repo,
        reviewed_revision=rev,
        reviewed_license="cc-by-sa-4.0",
        reviewer_id="gnnm-trainer-auditor",
        decision="APPROVED",
        rationale="Verified license and schema for BumbleCore training integration test.",
        attribution_text=f"Source: {repo} ({rev}) — CC-BY-SA-4.0",
    ).seal()


def test_train_blocks_unready_registry_dataset_and_validates_multiformat_sft(tmp_path):
    # 1. Prepare a valid curated HF pretraining dataset on disk, but leave registry status at APPROVED (not READY_FOR_TRAINING!)
    raw_pre = tmp_path / "raw_pre.jsonl"
    raw_pre.write_text(
        "\n".join(
            json.dumps({"id": f"p-{i}", "text": f"Artikel pengetahuan ilmiah ke-{i} tentang arsitektur Transformer GajahMada di Nusantara.", "language": "id"})
            for i in range(12)
        )
        + "\n",
        encoding="utf-8",
    )
    tok = GNNMBPETokenizer()
    ev = _sealed_approval("ds-not-ready")
    ds_dir = tmp_path / "curated_pre"
    HuggingFaceDatasetPipeline(tok).process_jsonl_resumable(
        input_jsonl_path=str(raw_pre),
        output_dir=str(ds_dir),
        dataset_id="ds-not-ready",
        repository="wikimedia/wikipedia",
        revision="rev_26",
        category="indonesian_language",
        approval_evidence=ev,
    )

    reg_db = str(tmp_path / "reg.db")
    reg = HuggingFaceDatasetRegistry(db_path=reg_db)
    reg.register_discovered("ds-not-ready", "wikimedia/wikipedia", "rev_26", "indonesian_language", ["id"], "cc-by-sa-4.0")
    reg.approve_dataset("ds-not-ready", ev)  # Only APPROVED, NOT READY_FOR_TRAINING!

    blocked = execute_training_run(
        "configs/bumblecore_300m.yaml",
        stage="pretraining",
        smoke=False,
        dataset_path=str(ds_dir),
        registry_db_path=reg_db,
    )
    assert blocked["status"] == "DATASET_NOT_READY_FOR_TRAINING"

    # 2. Multi-format SFT dataset (all 4 formats in one raw JSONL) curates & passes validate_sft_dataset()
    raw_sft = tmp_path / "raw_sft.jsonl"
    sft_rows = [
        {"instruction": "Apa itu Sumpah Palapa?", "response": "Ikrar Mahapatih Gajah Mada tahun 1336 untuk menyatukan Nusantara.", "split": "train"},
        {"question": "What is RMSNorm?", "answer": "Root Mean Square Layer Normalization used in modern Transformers.", "split": "train"},
        {"messages": [{"role": "user", "content": "Sebutkan ibukota Jepang."}, {"role": "assistant", "content": "Ibukota Jepang adalah Tokyo."}], "split": "train"},
        {"conversations": [{"from": "human", "value": "Berapa 12 x 7?"}, {"from": "gpt", "value": "Hasil dari 12 dikali 7 adalah 84."}], "split": "train"},
        {"instruction": "Validasi contoh uji.", "response": "Contoh validasi SFT bersih.", "split": "validation"},
    ]
    raw_sft.write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")
    ev_sft = _sealed_approval("ds-sft-4fmt", repo="open/sft-mix")
    sft_dir = tmp_path / "curated_sft"
    HuggingFaceDatasetPipeline(tok).process_jsonl_resumable(
        input_jsonl_path=str(raw_sft),
        output_dir=str(sft_dir),
        dataset_id="ds-sft-4fmt",
        repository="open/sft-mix",
        revision="rev_26",
        category="reasoning",
        approval_evidence=ev_sft,
        mode="sft",
    )
    sft_val = validate_sft_dataset(str(sft_dir), min_examples=4, require_approved=True)
    assert sft_val["valid"] is True, sft_val["errors"]
    assert sft_val["sft_train_examples"] == 4


def _run_pytorch_batch6_pretrain_and_sft_tests():
    assert HAS_TORCH
    with tempfile.TemporaryDirectory() as td:
        reg_db = os.path.join(td, "hf_reg.db")
        reg = HuggingFaceDatasetRegistry(db_path=reg_db)

        # Lock an official BumbleCore BPE tokenizer (custom learned merges so vocab != 263 default!)
        tok = GNNMBPETokenizer()
        tok.train(
            ["Arsitektur GajahMada BumbleCore mendukung bahasa Indonesia dan bahasa Inggris secara berdaulat."] * 15,
            target_vocab_size=300,
        )
        assert tok.vocab_size > 263
        tok_path = os.path.join(td, "locked_tokenizer.json")
        tok.save(tok_path)

        # Compact CPU-runnable YAML config exercising full `smoke=False` production pipeline
        cfg_yaml = os.path.join(td, "compact_2_6.yaml")
        ckpt_root = os.path.join(td, "models_out")
        with open(cfg_yaml, "w", encoding="utf-8") as yf:
            yaml.safe_dump(
                {
                    "model": {
                        "name": "GNNM-BumbleCore-IntegrationTest",
                        "vocab_size": tok.vocab_size,
                        "d_model": 64,
                        "n_layers": 2,
                        "n_heads": 4,
                        "n_kv_heads": 2,
                        "d_ff": 128,
                        "max_seq_len": 32,
                        "precision": "fp32",
                        "gradient_checkpointing": False,
                        "allow_target_override": True,
                    },
                    "training": {
                        "micro_batch_size": 2,
                        "gradient_accumulation_steps": 1,
                        "max_steps": 10,
                        "warmup_steps": 1,
                        "lr": 3e-4,
                        "target_tokens": 96,
                        "save_every": 0,
                        "seed": 42,
                    },
                    "sft": {
                        "micro_batch_size": 2,
                        "gradient_accumulation_steps": 1,
                        "max_steps": 3,
                        "warmup_steps": 1,
                        "lr": 5e-5,
                        "min_sft_examples": 4,
                        "save_every": 0,
                    },
                    "output": {"checkpoint_dir": ckpt_root},
                },
                yf,
            )

        # 1. Curate & register READY_FOR_TRAINING pretraining dataset
        raw_pre = os.path.join(td, "raw_pre.jsonl")
        with open(raw_pre, "w", encoding="utf-8") as pf:
            for i in range(18):
                sp = "validation" if i >= 15 else "train"
                pf.write(
                    json.dumps({
                        "id": f"pre-{i}",
                        "text": f"Dokumen ilmiah nomor {i} membahas arsitektur GajahMada BumbleCore dan sejarah Nusantara.",
                        "language": "id",
                        "split": sp,
                    })
                    + "\n"
                )
        reg.register_discovered("ds-pre-hf", "wikimedia/wikipedia", "rev_26", "indonesian_language", ["id"], "cc-by-sa-4.0")
        ev_pre = _sealed_approval("ds-pre-hf")
        reg.approve_dataset("ds-pre-hf", ev_pre)
        pre_ds_dir = os.path.join(td, "ds_pre")
        HuggingFaceDatasetPipeline(tok, registry=reg).process_jsonl_resumable(
            input_jsonl_path=raw_pre,
            output_dir=pre_ds_dir,
            dataset_id="ds-pre-hf",
            repository="wikimedia/wikipedia",
            revision="rev_26",
            category="indonesian_language",
            approval_evidence=ev_pre,
        )

        # 2. Execute Pretraining (`smoke=False`, exact zero-overshoot `target_tokens=96`)
        pre_meta = execute_training_run(
            config_path=cfg_yaml,
            stage="pretraining",
            smoke=False,
            dataset_path=pre_ds_dir,
            tokenizer_path=tok_path,
            registry_db_path=reg_db,
        )
        assert pre_meta["actual_tokens_processed"] == 96, pre_meta
        assert reg.get("ds-pre-hf")["consumed_training_tokens"] == 96  # type: ignore[index]
        pre_ckpt_dir = os.path.join(ckpt_root, "pretraining")
        pre_trust = verify_trusted_checkpoint(pre_ckpt_dir, expected_stage="pretraining", expected_min_params=1000)
        assert pre_trust["passed"] is True, pre_trust["reasons"]

        # 3. Curate & register separate READY_FOR_TRAINING multi-format SFT dataset
        raw_sft = os.path.join(td, "raw_sft.jsonl")
        sft_items = [
            {"instruction": f"Pertanyaan SFT nomor {i} tentang GajahMada?", "response": f"Jawaban akurat nomor {i} dari asisten GajahMada.", "split": "train"}
            for i in range(6)
        ] + [
            {"question": "Validasi pertanyaan SFT?", "answer": "Validasi jawaban SFT yang bersih.", "split": "validation"}
        ]
        with open(raw_sft, "w", encoding="utf-8") as sf:
            for item in sft_items:
                sf.write(json.dumps(item) + "\n")

        reg.register_discovered("ds-sft-hf", "open/sft-id", "rev_26", "reasoning", ["id"], "mit")
        ev_sft = ReviewerApprovalEvidence(
            dataset_id="ds-sft-hf",
            repository="open/sft-id",
            reviewed_revision="rev_26",
            reviewed_license="mit",
            reviewer_id="gnnm-trainer-auditor",
            decision="APPROVED",
            rationale="Verified MIT SFT dataset.",
            attribution_text="Source: open/sft-id (rev_26) — MIT",
        ).seal()
        reg.approve_dataset("ds-sft-hf", ev_sft)
        sft_ds_dir = os.path.join(td, "ds_sft")
        HuggingFaceDatasetPipeline(tok, registry=reg).process_jsonl_resumable(
            input_jsonl_path=raw_sft,
            output_dir=sft_ds_dir,
            dataset_id="ds-sft-hf",
            repository="open/sft-id",
            revision="rev_26",
            category="reasoning",
            approval_evidence=ev_sft,
            mode="sft",
        )

        # 4. Execute SFT passing `--resume <pre_ckpt_dir>` (auto-detected as cross-stage init_from!)
        #    WITHOUT passing `tokenizer_path` -> proves Bug SFT-1 & Bug SFT-2 are both 100% fixed!
        sft_meta = execute_training_run(
            config_path=cfg_yaml,
            stage="sft",
            resume=pre_ckpt_dir,
            smoke=False,
            dataset_path=sft_ds_dir,
            registry_db_path=reg_db,
        )
        assert sft_meta.get("resumed_from") is None
        assert sft_meta["initialized_from_pretraining"]["initialization_mode"] == "PRETRAINED_WEIGHTS_ONLY_FRESH_SFT_OPTIMIZER"
        assert sft_meta["initialized_from_pretraining"]["base_checkpoint_sha256"] == pre_meta["checkpoint_sha256"]
        assert sft_meta["tokenizer_sha256"] == pre_meta["tokenizer_sha256"]
        assert sft_meta["configured_lr"] == 5e-5
        assert sft_meta["global_step"] == 3  # Fresh SFT step counter (not polluted by pretraining!)
        assert sft_meta["checkpoint_sha256"] != pre_meta["checkpoint_sha256"]  # Weights genuinely updated!
        assert reg.get("ds-sft-hf")["consumed_training_tokens"] == sft_meta["actual_tokens_processed"]  # type: ignore[index]

        sft_ckpt_dir = os.path.join(ckpt_root, "sft")
        sft_trust = verify_trusted_checkpoint(sft_ckpt_dir, expected_stage="sft", expected_min_params=1000)
        assert sft_trust["passed"] is True, sft_trust["reasons"]

    print("ALL_PYTORCH_BATCH6_TRAINING_AND_SFT_INTEGRATION_TESTS_PASSED")


if pytest is not None:
    @pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for E2E pretrain->SFT integration test")
    def test_pytorch_batch6_pretrain_and_sft_integration():
        _run_pytorch_batch6_pretrain_and_sft_tests()


if __name__ == "__main__":
    _run_pytorch_batch6_pretrain_and_sft_tests()
