"""
Phase 5 Tests — 12-Point Model Quality Gate, 11-Stage Lifecycle, Regression & Rollback.
"""
from __future__ import annotations

import os

from gajahmada_ai.arbitration.model_adapter import UniversalModelAdapter
from gajahmada_ai.arbitration.model_registry import ModelSpec
from gajahmada_ai.gnnm.bumblecore.architecture import build_bumblecore_smoke_config
from gajahmada_ai.gnnm.governance import DatasetGovernanceRegistry, DatasetSourceRecord
from gajahmada_ai.gnnm.model import HAS_TORCH
from gajahmada_ai.gnnm.quality import (
    ModelReleaseLifecycleManager,
    QualityLifecycleError,
    QualityThresholds,
    compare_checkpoint_regression,
    evaluate_12_point_quality_gate,
)
from gajahmada_ai.gnnm.recovery import sha256_file
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.gnnm.trainer import GNNMTrainer


def _mock_passing_eval_report(ckpt_sha: str, acc: float = 0.80, hal: float = 0.05) -> dict:
    return {
        "status": "COMPLETED",
        "checkpoint_sha256": ckpt_sha,
        "sample_accounting": {"total_samples": 20, "executed_samples": 20, "valid_outputs": 20},
        "metrics": {
            "val_loss": {"value": 1.2},
            "perplexity": {"value": 3.32},
            "accuracy": {"value": acc},
            "hallucination_rate": {"value": hal},
            "false_premise_correction_accuracy": {"value": 0.90},
            "abstention_recall": {"value": 0.85},
            "latency_ms_avg": {"value": 45.0},
            "tokens_per_second": {"value": 120.0},
            "peak_ram_mb": {"value": 512.0},
            "peak_vram_mb": {"value": 0.0},
            "failure_rate": {"value": 0.0},
        },
        "suites": {
            "A_indonesian_language": {"accuracy": 0.80},
            "B_english_multilingual": {"accuracy": 0.80},
            "C_general_knowledge": {"accuracy": 0.80},
            "D_reasoning": {"accuracy": 0.80},
            "F_programming": {"accuracy": 0.80},
        },
    }


def test_universal_model_adapter_import_fixed():
    spec = ModelSpec(
        model_id="gnnm-01-tiny",
        canonical_name="GNNM-01-Tiny",
        family="GNNM",
        tier="TINY",
        model_version="1.0.0",
        checkpoint_dir="/nonexistent",
        available=False,
    )
    adapter = UniversalModelAdapter(spec)
    assert adapter.load() is False
    # Ensures BumbleCoreInferenceRuntime import path is valid (not ImportError)
    from gajahmada_ai.gnnm.inference import BumbleCoreInferenceRuntime

    assert BumbleCoreInferenceRuntime is not None


def test_12_point_quality_gate_regression_and_11_stage_lifecycle(tmp_path):
    # Create a real minimal checkpoint on disk (or via GNNMTrainer if torch available)
    ckpt_dir = tmp_path / "ckpt_v1"
    tok = GNNMBPETokenizer()
    cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size, max_seq_len=32)
    if HAS_TORCH:
        t = GNNMTrainer(cfg, tok, lr=3e-4, seed=42, precision="fp32")
        t.train_steps([([12] * 16, [13] * 16)] * 4, steps=1, batch_size=2, total_schedule_steps=1)
        t.save_resumable_checkpoint(str(ckpt_dir), export_safetensors=True)
        ckpt_sha = sha256_file(os.path.join(str(ckpt_dir), "model.safetensors"))
    else:
        ckpt_dir.mkdir(parents=True)
        cfg.save(str(ckpt_dir / "config.json"))
        tok.save(str(ckpt_dir / "tokenizer.json"))
        (ckpt_dir / "model.pt").write_bytes(b"pt-placeholder")
        ckpt_sha = sha256_file(str(ckpt_dir / "model.pt"))

    gov = DatasetGovernanceRegistry(db_path=str(tmp_path / "gov.db"))
    gov.register_source(
        DatasetSourceRecord(
            dataset_id="ds-prod-1",
            dataset_name="Approved Corpus",
            source_url="https://example.org/ds",
            publisher_owner="gajahmada",
            version="1.0.0",
            download_timestamp="2026-12-06T00:00:00Z",
            license_identifier="Apache-2.0",
            license_url="https://www.apache.org/licenses/LICENSE-2.0",
            copyright_info="GajahMada",
            terms_of_use="Apache-2.0",
            attribution_requirements="NOTICE",
            commercial_use_permission="ALLOWED",
            redistribution_permission="ALLOWED",
            derivative_work_permission="ALLOWED",
            data_processing_method="dedup",
            language="id",
            domain_category="general",
            dataset_hash="a" * 64,
            dataset_size_bytes=1024,
            record_count=100,
            approval_status="APPROVED_FOR_COMMERCIAL_USE",
            technical_status="TECHNICAL_VALIDATED",
            reviewer="op-1",
            review_timestamp="2026-12-06T00:00:00Z",
        )
    )
    lineage = gov.record_checkpoint_lineage(
        checkpoint_sha256=ckpt_sha,
        model_name=cfg.name,
        dataset_ids=["ds-prod-1"],
        training_manifest_sha256="b" * 64,
        preprocessing_version="2.9.0",
        training_config={"lr": 3e-4},
        node_contributors=["local"],
        global_step=1,
        tokens_processed=32,
    )

    eval_rep = _mock_passing_eval_report(ckpt_sha, acc=0.80, hal=0.05)
    gate_res = evaluate_12_point_quality_gate(
        checkpoint_dir=str(ckpt_dir),
        eval_report=eval_rep,
        lineage_record=lineage,
        expected_arch_params=cfg.estimate_parameters(),
    )
    assert gate_res["all_passed"] is True, gate_res["failed_gates"]

    # Regression check blocks accuracy drop
    reg_bad = compare_checkpoint_regression(
        _mock_passing_eval_report(ckpt_sha, acc=0.60, hal=0.15),
        eval_rep,
    )
    assert reg_bad["critical_regression"] is True
    assert any("ACCURACY_REGRESSION" in r for r in reg_bad["regressions"])

    # 11-Stage Lifecycle: block TRAINING_COMPLETE -> PRODUCTION shortcut
    mgr = ModelReleaseLifecycleManager(db_path=str(tmp_path / "rel.db"))
    rel1 = mgr.register_release(
        model_name=cfg.name,
        version="1.0.0",
        checkpoint_dir=str(ckpt_dir),
        checkpoint_sha256=ckpt_sha,
        initial_stage="TRAINING_COMPLETE",
    )
    try:
        mgr.transition(rel1["release_id"], "PRODUCTION")
        raise AssertionError("Expected FORBIDDEN_TRANSITION")
    except QualityLifecycleError as exc:
        assert exc.code == "FORBIDDEN_TRANSITION"

    # Full valid progression with operator approval
    mgr.transition(rel1["release_id"], "EVALUATION_PENDING")
    mgr.transition(rel1["release_id"], "EVALUATION_PASSED", quality_gate_result=gate_res, eval_report=eval_rep)
    mgr.transition(rel1["release_id"], "RELEASE_CANDIDATE")
    mgr.transition(rel1["release_id"], "STAGING")

    # Cannot reach PRODUCTION_APPROVED without operator approval
    try:
        mgr.transition(rel1["release_id"], "PRODUCTION_APPROVED")
        raise AssertionError("Expected OPERATOR_APPROVAL_REQUIRED")
    except QualityLifecycleError as exc:
        assert exc.code == "OPERATOR_APPROVAL_REQUIRED"

    mgr.transition(
        rel1["release_id"],
        "PRODUCTION_APPROVED",
        actor="lead-operator",
        operator_approval={"approved": True, "approved_by": "lead-operator"},
    )
    prod1 = mgr.transition(rel1["release_id"], "PRODUCTION", actor="lead-operator")
    assert prod1["stage"] == "PRODUCTION"

    # Deploy v2 and rollback to v1
    rel2 = mgr.register_release(
        model_name=cfg.name,
        version="2.0.0",
        checkpoint_dir=str(ckpt_dir),
        checkpoint_sha256=ckpt_sha,
        initial_stage="TRAINING_COMPLETE",
    )
    for st, kw in [
        ("EVALUATION_PENDING", {}),
        ("EVALUATION_PASSED", {"quality_gate_result": gate_res, "eval_report": eval_rep}),
        ("RELEASE_CANDIDATE", {}),
        ("STAGING", {}),
        ("PRODUCTION_APPROVED", {"actor": "lead-operator", "operator_approval": {"approved": True, "approved_by": "lead-operator"}}),
        ("PRODUCTION", {"actor": "lead-operator"}),
    ]:
        mgr.transition(rel2["release_id"], st, **kw)

    assert mgr.get_release(rel1["release_id"])["stage"] == "DEPRECATED"
    rb = mgr.rollback_to_previous(rel2["release_id"], actor="lead-operator", reason="canary latency spike")
    assert rb["restored_production_release"] == rel1["release_id"]
    assert mgr.get_active_production(cfg.name)["release_id"] == rel1["release_id"]
