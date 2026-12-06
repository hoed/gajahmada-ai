"""
Phase 2 Tests — Independent Model Evaluation, Leakage Prevention & Real Checkpoint Inference.
"""
from __future__ import annotations

import json

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

from gajahmada_ai.gnnm.bumblecore.architecture import build_bumblecore_smoke_config
from gajahmada_ai.gnnm.evaluation import (
    BENCHMARK_SUITES,
    IndependentModelEvaluator,
    build_balanced_benchmark_items,
    build_immutable_eval_manifest,
    split_and_decontaminate_records,
    verify_split_disjointness,
)
from gajahmada_ai.gnnm.evaluation.engine import _check_code_pass_at_1
from gajahmada_ai.gnnm.model import HAS_TORCH
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.gnnm.trainer import GNNMTrainer


def _skipif_no_torch(fn):
    return pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")(fn) if pytest else fn


def test_split_decontamination_and_leakage_detection():
    topics = [
        "Algoritma gradient descent mengoptimalkan bobot jaringan saraf melalui propagasi balik.",
        "Protokol Ed25519 menghasilkan tanda tangan kriptografi kurva eliptik yang cepat dan aman.",
        "Danau Toba merupakan kaldera vulkanik terbesar di Sumatra Utara Indonesia.",
        "Fotosintesis di kloroplas mengubah energi cahaya matahari menjadi glukosa dan oksigen.",
        "Basis data SQLite dalam mode WAL mendukung pembacaan konkuren tanpa memblokir penulis.",
        "Format biner Safetensors mencegah eksekusi kode arbitrer saat memuat tensor bobot.",
        "Proklamasi kemerdekaan Indonesia dibacakan oleh Soekarno Hatta pada 17 Agustus 1945.",
        "Transformator menggunakan mekanisme self attention untuk memodelkan konteks jarak jauh.",
        "Energi surya fotovoltaik menghasilkan listrik bersih tanpa emisi karbon langsung.",
        "Pemrograman Python menyediakan modul ast untuk memverifikasi sintaks kode secara statis.",
    ]
    records = [{"text": t} for t in topics]
    # Add an exact duplicate and a near-duplicate of record 0
    records.append({"text": topics[0]})
    records.append({"text": topics[1] + " verifikasi."})

    train_r, val_r, test_r, manifest = split_and_decontaminate_records(records, val_ratio=0.15, test_ratio=0.15, seed=42)
    assert len(train_r) > 0 and len(val_r) > 0 and len(test_r) > 0
    report = verify_split_disjointness(train_r, val_r, test_r)
    assert report["clean"] is True
    assert manifest.sha256

    # Injecting a test record into train must fail disjointness check
    contaminated = verify_split_disjointness(train_r + [test_r[0]], val_r, test_r)
    assert contaminated["clean"] is False
    assert contaminated["exact_overlap"]["train_test"] >= 1


def test_suites_a_to_g_balanced_and_pass_at_1_sandbox():
    holdout = build_balanced_benchmark_items(tier="holdout")
    dev = build_balanced_benchmark_items(tier="dev")
    assert {it.suite for it in holdout + dev} == set(BENCHMARK_SUITES)
    # No duplicate sample IDs or prompts between dev and holdout
    assert not ({it.sample_id for it in dev} & {it.sample_id for it in holdout})
    assert not ({it.prompt for it in dev} & {it.prompt for it in holdout})

    manifest = build_immutable_eval_manifest(tier="holdout")
    assert len(manifest.sample_ids) == len(holdout)

    ok_pass, err_ok = _check_code_pass_at_1("def add(a, b):\n    return a + b", "assert add(2, 3) == 5")
    assert ok_pass is True and err_ok is None

    bad_pass, err_bad = _check_code_pass_at_1("def add(a, b):\n    return a - b", "assert add(2, 3) == 5")
    assert bad_pass is False and "ASSERTION_OR_RUNTIME_ERROR" in str(err_bad)


@_skipif_no_torch
def test_independent_evaluator_real_checkpoint_and_history(tmp_path):
    tok = GNNMBPETokenizer()
    cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size, max_seq_len=64)
    pairs = [([12 + i] * 24, [13 + i] * 24) for i in range(10)]
    ckpt_dir = tmp_path / "eval_ckpt"
    trainer = GNNMTrainer(cfg, tok, lr=3e-4, seed=42, precision="fp32")
    trainer.train_steps(pairs, steps=2, batch_size=2, total_schedule_steps=2)
    trainer.save_resumable_checkpoint(str(ckpt_dir), export_safetensors=True)

    hist_db = tmp_path / "eval_hist.db"
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"

    evaluator = IndependentModelEvaluator(history_db_path=str(hist_db))
    subset = build_balanced_benchmark_items(tier="holdout")[:7]
    rep = evaluator.evaluate_checkpoint(
        str(ckpt_dir),
        tier="holdout",
        items=subset,
        val_sequences=pairs[:2],
        max_new_tokens=6,
        output_json_path=str(out_json),
        output_md_path=str(out_md),
    )

    assert rep["status"] == "COMPLETED"
    assert rep["sample_accounting"]["total_samples"] == 7
    assert rep["sample_accounting"]["executed_samples"] == 7
    assert rep["sample_accounting"]["valid_outputs"] == 7
    assert rep["metrics"]["perplexity"]["denominator"] == 7
    assert rep["metrics"]["val_loss"]["value"] is not None
    assert out_json.is_file() and out_md.is_file()
    assert len(evaluator.list_history()) == 1
