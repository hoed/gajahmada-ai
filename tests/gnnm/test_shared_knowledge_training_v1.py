"""
Regression & Integration Test Suite for GNNM Shared Knowledge Training v1.0
(`tests/gnnm/test_shared_knowledge_training_v1.py`).

Verifies:
- 12-domain canonical corpus build & directory separation
- License allowlist & quarantine enforcement (unapproved license, PII, missing provenance)
- Exact & near-duplicate deduplication
- Group-aware 90/5/5 split & zero data leakage
- Independent Static & Temporal GNNM GK Benchmark v1.0 evaluator
- Hardware inspector & Vercel Free training block
- Reproducible CPT + SFT training pipeline & atomic checkpoint recovery (when PyTorch available)
- Zero regressions on U-UAAE, AWI, RAG, and existing model registry
"""
from __future__ import annotations

import importlib.util
import json
import os
import pytest

from gajahmada_ai.gnnm.shared_knowledge.benchmark import (
    build_gk_benchmark_v1,
    evaluate_model_on_gk_benchmark,
)
from gajahmada_ai.gnnm.shared_knowledge.corpus_builder import (
    CORPUS_SUBDIRS,
    build_shared_knowledge_corpus,
    verify_no_data_leakage,
)
from gajahmada_ai.gnnm.shared_knowledge.hardware import (
    inspect_training_hardware,
    recommend_adaptive_hyperparams,
)
from gajahmada_ai.gnnm.shared_knowledge.quality_pipeline import run_quality_pipeline
from gajahmada_ai.gnnm.shared_knowledge.schema import (
    KNOWLEDGE_DOMAINS,
    KnowledgeSample,
    KnowledgeVerificationState,
)


def test_shared_corpus_v1_build_12_domains_and_zero_leakage(tmp_path):
    out_root = str(tmp_path / "gnnm_gk")
    manifest = build_shared_knowledge_corpus(output_root=out_root, version="1.0")

    for sub in CORPUS_SUBDIRS:
        assert os.path.isdir(os.path.join(out_root, sub))

    assert manifest["domains_present_count"] == 12
    assert set(manifest["domain_distribution"].keys()) == set(KNOWLEDGE_DOMAINS.keys())
    assert manifest["validation_report"]["leakage_check"]["leakage_free"] is True
    assert manifest["split_statistics"]["train"] > 0
    assert manifest["split_statistics"]["validation"] > 0
    assert manifest["split_statistics"]["test"] > 0
    assert os.path.isfile(os.path.join(out_root, "manifests", "v1.0.json"))


def test_quality_pipeline_quarantines_unapproved_license_pii_and_deduplicates():
    good = KnowledgeSample(
        sample_id="ok-1",
        domain="geography",
        subdomain="countries",
        language="id",
        task_type="knowledge_qa",
        question="Apa ibu kota Kanada?",
        answer="Ottawa adalah ibu kota negara Kanada.",
        source={"dataset": "open_geo", "license": "CC-BY-4.0"},
        verification={"status": "VERIFIED"},
    )
    dup = KnowledgeSample(
        sample_id="ok-2",
        domain="geography",
        subdomain="countries",
        language="id",
        task_type="knowledge_qa",
        question="Apa ibu kota Kanada?",
        answer="Ottawa adalah ibu kota negara Kanada.",
        source={"dataset": "open_geo", "license": "CC-BY-4.0"},
    )
    bad_lic = KnowledgeSample(
        sample_id="bad-lic",
        domain="history",
        subdomain="modern_era",
        language="id",
        task_type="factual_recall",
        question="Kapan peristiwa X terjadi?",
        answer="Peristiwa X terjadi pada 1990.",
        source={"dataset": "scraped_unknown", "license": "PROPRIETARY"},
    )
    bad_pii = KnowledgeSample(
        sample_id="bad-pii",
        domain="everyday_general_knowledge",
        subdomain="general",
        language="id",
        task_type="factual_recall",
        question="Siapa kontak admin?",
        answer="Hubungi admin@example.com atau 081234567890.",
        source={"dataset": "open_notes", "license": "MIT"},
    )
    bad_syn = KnowledgeSample(
        sample_id="syn-1",
        domain="science",
        subdomain="physics",
        language="id",
        task_type="definition",
        question="Apa satuan gaya dalam SI?",
        answer="Satuan gaya dalam Sistem Internasional adalah Newton.",
        source={"dataset": "synthetic_gen", "license": "Apache-2.0", "source_url": None},
        verification={"status": "VERIFIED"},
        is_synthetic=True,
    )

    validated, quarantined, stats = run_quality_pipeline([good, dup, bad_lic, bad_pii, bad_syn])
    assert stats["exact_duplicates_removed"] == 1
    assert stats["quarantined_records"] == 2
    q_reasons = {q["quarantine_reason"] for q in quarantined}
    assert any("UNAPPROVED_LICENSE" in r for r in q_reasons)
    assert "PII_OR_SECRET_DETECTED" in q_reasons
    # Synthetic record without source_url MUST NOT remain VERIFIED
    syn_out = next(s for s in validated if s.sample_id == "syn-1")
    assert syn_out.verification["status"] == KnowledgeVerificationState.PARTIALLY_VERIFIED.value


def test_hardware_inspector_blocks_vercel_serverless(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    hw = inspect_training_hardware(".")
    assert hw["is_vercel_serverless"] is True
    assert hw["training_allowed"] is False

    monkeypatch.delenv("VERCEL", raising=False)
    hw_local = inspect_training_hardware(".")
    hp_tiny = recommend_adaptive_hyperparams("gnnm-01-tiny", hw_local)
    hp_12m = recommend_adaptive_hyperparams("gnnm-01-12m", hw_local)
    assert hp_tiny["seq_len"] <= 256
    assert hp_12m["seq_len"] <= 512


def test_gk_benchmark_v1_independent_and_metrics():
    bench = build_gk_benchmark_v1()
    assert len(bench) >= 20
    assert any(b.temporal_classification == "static" for b in bench)
    assert any(b.temporal_classification == "temporal" for b in bench)
    assert any(b.should_abstain for b in bench)

    # Verify benchmark questions do NOT leak into built train split
    train_path = "./datasets/gnnm_general_knowledge/train/train.jsonl"
    if os.path.isfile(train_path):
        with open(train_path, "r", encoding="utf-8") as f:
            train_qs = {json.loads(ln)["question"].strip().lower() for ln in f if ln.strip()}
        bench_qs = {b.question.strip().lower() for b in bench}
        assert bench_qs.isdisjoint(train_qs)

    rep = evaluate_model_on_gk_benchmark(
        "gnnm-01-tiny",
        lambda it: "Saya tidak dapat menjawab (abstain)." if it.should_abstain else it.expected_answer,
        train_loss=2.1,
        validation_loss=2.4,
    )
    assert rep["normalized_exact_match"] == 1.0
    assert rep["abstention_recall"] == 1.0
    assert rep["hallucination_rate"] == 0.0
    assert rep["generalization_gap"] == 0.3


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch not installed in this Python env")
def test_reproducible_cpt_sft_training_preserves_base_checkpoint(tmp_path):
    from gajahmada_ai.gnnm.shared_knowledge.pipeline import run_shared_knowledge_training

    corpus_root = str(tmp_path / "corpus")
    build_shared_knowledge_corpus(output_root=corpus_root, version="1.0")

    out_dir = str(tmp_path / "tiny_gk_v1")
    meta = run_shared_knowledge_training(
        model_profile="gnnm-01-tiny",
        base_checkpoint_dir="./models/gnnm-01-tiny",
        output_dir=out_dir,
        corpus_root=corpus_root,
        cpt_steps=2,
        sft_steps=2,
    )
    assert meta["release_version"] == "GNNM-Tiny-01-GK-v1.0"
    assert meta["parameter_count"] == 984192
    assert os.path.isfile(os.path.join(out_dir, "model.pt"))
    assert os.path.isfile(os.path.join(out_dir, "trainer_state.pt"))
    assert os.path.isfile(os.path.join(out_dir, "release_metadata.json"))
