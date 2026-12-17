"""
Batch 8 Acceptance Tests — Hugging Face Export Hardening.

Verifies:
1. Model card validation (frontmatter, license, required sections, rejects false transformers/pretrained claims).
2. Untrained / random-init / smoke checkpoint labeling protection & `require_trained=True` guard.
3. Config <-> Tokenizer <-> generation_config consistency verification.
4. Recursive export bundle validation & live upload rejection for untrained/tampered bundles.
5. PyTorch export/import parity (shapes, dtypes, numerical values, deterministic logits, Safetensors if installed).
"""
from __future__ import annotations

import json
import os
import tempfile

try:
    import pytest
except ImportError:
    pytest = None  # type: ignore

from gajahmada_ai.gnnm.bumblecore.architecture import build_bumblecore_smoke_config
from gajahmada_ai.gnnm.bumblecore.export import (
    classify_training_status,
    export_inference_artifact,
    generate_hf_model_card,
    prepare_hf_upload,
    validate_export_bundle,
    validate_hf_model_card,
    verify_export_import_parity,
)
from gajahmada_ai.gnnm.governance import DatasetGovernanceRegistry, DatasetSourceRecord
from gajahmada_ai.gnnm.model import HAS_TORCH, torch
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from scripts.train_bumblecore_300m_local import DATASET_STREAMS, get_approved_training_datasets


def _approved_stream_registry(tmp_path, stream_keys):
    registry = DatasetGovernanceRegistry(db_path=str(tmp_path / "training-gov.db"))
    for index, key in enumerate(stream_keys):
        stream = DATASET_STREAMS[key]
        dataset_id = stream["dataset_id"]
        source_url = (
            dataset_id
            if dataset_id.startswith("https://")
            else f"https://huggingface.co/datasets/{dataset_id}"
        )
        registry.register_source(
            DatasetSourceRecord(
                dataset_id=dataset_id,
                dataset_name=key,
                source_url=source_url,
                publisher_owner="example-org",
                version="1.0",
                download_timestamp="2026-12-06T00:00:00Z",
                license_identifier="MIT",
                license_url="https://opensource.org/licenses/MIT",
                copyright_info="Example source",
                terms_of_use="Open license",
                attribution_requirements="Retain attribution",
                commercial_use_permission="ALLOWED",
                redistribution_permission="ALLOWED",
                derivative_work_permission="ALLOWED",
                data_processing_method="normalized",
                language="id",
                domain_category=stream["category"],
                dataset_hash=f"{index + 1:064x}",
                dataset_size_bytes=1000,
                record_count=100,
            )
        )
        registry.run_approval_pipeline(dataset_id)
        registry.human_approve(
            dataset_id,
            reviewer="test-reviewer",
            target_status="APPROVED_FOR_TRAINING",
        )
    return registry


def test_model_card_validation_and_honest_untrained_labeling():
    cfg = build_bumblecore_smoke_config(vocab_size=260)

    # Random-init / untrained -> MUST NOT claim pretrained
    assert classify_training_status(None) == "UNTRAINED_OR_RANDOM_INIT"
    assert classify_training_status({"actual_steps": 0, "actual_tokens_processed": 0}) == "UNTRAINED_OR_RANDOM_INIT"
    assert classify_training_status({"smoke_mode": True, "actual_steps": 5, "actual_tokens_processed": 100}) == "SMOKE_TEST_ONLY"
    assert classify_training_status({"smoke_mode": False, "actual_steps": 100, "actual_tokens_processed": 50000}) == "TRAINED_WITH_PROVENANCE"

    card_untrained = generate_hf_model_card(cfg, training_metadata=None)
    assert "UNTRAINED_OR_RANDOM_INIT" in card_untrained
    assert "NOT pretrained" in card_untrained
    res_ok = validate_hf_model_card(card_untrained, expected_license="apache-2.0", expected_training_status="UNTRAINED_OR_RANDOM_INIT")
    assert res_ok["valid"] is True, res_ok["issues"]

    # Wrong license MUST fail
    res_bad_lic = validate_hf_model_card(card_untrained, expected_license="mit")
    assert res_bad_lic["valid"] is False
    assert any("MODEL_CARD_LICENSE_MISMATCH" in i for i in res_bad_lic["issues"])

    # Forged pretrained claim on an untrained bundle MUST fail
    forged_card = card_untrained.replace("UNTRAINED_OR_RANDOM_INIT", "TRAINED_WITH_PROVENANCE")
    res_forged = validate_hf_model_card(forged_card, expected_training_status="UNTRAINED_OR_RANDOM_INIT")
    assert res_forged["valid"] is False
    assert "MODEL_CARD_FALSE_PRETRAINED_CLAIM" in res_forged["issues"]


def test_model_card_manifest_uses_registry_and_includes_non_hf_sources(tmp_path):
    cfg = build_bumblecore_smoke_config(vocab_size=260)
    stream_keys = ["fineweb2_id", "cc100_id"]
    registry = _approved_stream_registry(tmp_path, stream_keys)
    datasets = get_approved_training_datasets(stream_keys, registry)
    stream_names = {item["stream"] for item in datasets}

    assert stream_names == set(stream_keys)
    assert all(stream.get("dataset_id") for stream in DATASET_STREAMS.values())

    card = generate_hf_model_card(
        cfg,
        training_metadata={
            "actual_steps": 1,
            "actual_tokens_processed": 100,
            "training_datasets": get_approved_training_datasets(
                stream_keys,
                registry,
                {"fineweb2_id": 100, "cc100_id": 10},
            ),
        },
    )
    assert "### Training Datasets Used" in card
    assert "datasets:\n- HuggingFaceFW/fineweb-2\n" in card
    assert "[`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)" in card
    assert "https://data.statmt.org/cc-100/id.txt.xz" in card
    assert "### Candidate Datasets Under Governance Review" in card
    assert "not sources used for the published checkpoint" in card
    assert "| **Total configured weight** | **1.30** | **100%** |" in card
    assert "100" in card
    assert "offsec_cve" not in card
    result = validate_hf_model_card(
        card,
        expected_license="apache-2.0",
        expected_training_status="TRAINED_WITH_PROVENANCE",
    )
    assert result["valid"] is True, result["issues"]


def test_curated_topic_sources_are_pinned_and_fit_the_raw_weight_budget():
    candidates = [
        stream for stream in DATASET_STREAMS.values()
        if stream.get("hf_repo_id") in {
            "Hoedhud/datasets-tourism",
            "Hoedhud/datasets-cybersecurity",
            "Hoedhud/bitcoin-bips",
        }
    ]
    assert len(candidates) == 18
    assert abs(sum(float(stream["weight"]) for stream in candidates) - 0.15) < 1e-12
    for repo_id in {
        "Hoedhud/datasets-tourism",
        "Hoedhud/datasets-cybersecurity",
        "Hoedhud/bitcoin-bips",
    }:
        repo_streams = [stream for stream in candidates if stream["hf_repo_id"] == repo_id]
        assert len(repo_streams) > 0
        assert abs(sum(float(stream["weight"]) for stream in repo_streams) - 0.05) < 1e-12
        assert all(len(stream["revision"]) == 40 for stream in repo_streams)
        assert all(stream["file_path"] == "data/chunks_train.jsonl" for stream in repo_streams)
        assert all(stream["license_filter"] for stream in repo_streams)
    assert abs(sum(float(stream["weight"]) for stream in DATASET_STREAMS.values()) - 1.41) < 1e-12


def test_curated_candidate_manifest_enforces_registry_snapshot_and_license(tmp_path):
    stream_key = "datasets_tourism_cc_by_4_0"
    stream = DATASET_STREAMS[stream_key]
    registry = DatasetGovernanceRegistry(db_path=str(tmp_path / "curated-gov.db"))
    registry.register_source(
        DatasetSourceRecord(
            dataset_id=stream["dataset_id"],
            dataset_name="Tourism CC-BY candidate",
            source_url=stream["source_url"],
            publisher_owner="Hoedhud",
            version=stream["revision"],
            download_timestamp="2026-12-11T00:00:00Z",
            license_identifier=stream["expected_license_identifier"],
            license_url="https://creativecommons.org/licenses/by/4.0/",
            copyright_info="Upstream attribution verification pending",
            terms_of_use="Pending review",
            attribution_requirements="Attribution review pending",
            commercial_use_permission="UNKNOWN",
            redistribution_permission="UNKNOWN",
            derivative_work_permission="UNKNOWN",
            data_processing_method="Exact row-level license filter",
            language="id",
            domain_category="tourism",
            dataset_hash="f" * 64,
            dataset_size_bytes=4772,
            record_count=5,
        )
    )
    registry.run_approval_pipeline(stream["dataset_id"])
    registry.human_approve(
        stream["dataset_id"],
        reviewer="test-reviewer",
        target_status="APPROVED_FOR_TRAINING",
    )

    manifest = get_approved_training_datasets([stream_key], registry)[0]
    assert manifest["hf_repo_id"] == "Hoedhud/datasets-tourism"
    assert manifest["file_path"] == "data/chunks_train.jsonl"
    assert manifest["license_filter"] == "CC-BY-4.0"
    assert manifest["source_record_count"] == 5

    with registry._connect() as conn:
        conn.execute(
            "UPDATE dataset_sources SET version = ? WHERE dataset_id = ?",
            ("different-revision", stream["dataset_id"]),
        )
    try:
        get_approved_training_datasets([stream_key], registry)
        raise AssertionError("Expected mismatched registry snapshot to fail closed")
    except ValueError as exc:
        assert "TRAINING_MANIFEST_SOURCE_SNAPSHOT_MISMATCH" in str(exc)


def test_dry_run_reports_empty_registry_without_starting_training(monkeypatch, capsys):
    import gajahmada_ai.gnnm.governance as governance
    import scripts.train_bumblecore_300m_local as trainer
    from types import SimpleNamespace

    monkeypatch.setattr(trainer, "assert_windows_host", lambda: None)
    monkeypatch.setattr(
        trainer,
        "parse_args",
        lambda: SimpleNamespace(probe_streams=False, dry_run_check=True),
    )
    monkeypatch.setattr(
        governance,
        "DatasetGovernanceRegistry",
        lambda **_kwargs: object(),
    )
    monkeypatch.setattr(governance, "filter_approved_stream_keys", lambda *_args: [])

    assert trainer.main() == 0
    output = capsys.readouterr().out
    assert "[DRY-RUN] PostgreSQL registry approved 0/" in output
    assert "[DRY-RUN] Training ready: NO" in output
    assert "did not start training" in output


def test_validate_export_bundle_catches_tampering_and_vocab_mismatch(tmp_path):
    tok = GNNMBPETokenizer()
    cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size)
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    cfg.save(str(exp_dir / "config.json"))
    tok.save(str(exp_dir / "tokenizer.json"))
    (exp_dir / "generation_config.json").write_text(
        json.dumps({"bos_token_id": tok.bos_id, "eos_token_id": tok.eos_id, "pad_token_id": tok.pad_id}),
        encoding="utf-8",
    )
    (exp_dir / "model.pt").write_bytes(b"placeholder")
    (exp_dir / "README.md").write_text(generate_hf_model_card(cfg, training_metadata=None), encoding="utf-8")

    from gajahmada_ai.gnnm.bumblecore.dataset_governance import sha256_file
    manifest = {
        "excludes_optimizer_state": True,
        "training_status": "UNTRAINED_OR_RANDOM_INIT",
        "files_sha256": {
            fn: sha256_file(str(exp_dir / fn))
            for fn in ("config.json", "tokenizer.json", "generation_config.json", "model.pt", "README.md")
        },
    }
    (exp_dir / "artifact_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    ok = validate_export_bundle(str(exp_dir))
    assert ok["valid"] is True, ok["issues"]

    # Live upload MUST refuse untrained bundle even with confirm_upload=True & dry_run=False
    with pytest.raises(ValueError, match="untrained/smoke"):
        prepare_hf_upload(str(exp_dir), dry_run=False, confirm_upload=True)

    # Tampering config.json vocab_size MUST trigger both hash mismatch & vocab mismatch
    cfg_bad = build_bumblecore_smoke_config(vocab_size=tok.vocab_size + 10)
    cfg_bad.save(str(exp_dir / "config.json"))
    bad = validate_export_bundle(str(exp_dir))
    assert bad["valid"] is False
    assert any("CONFIG_TOKENIZER_VOCAB_MISMATCH" in i for i in bad["issues"])
    assert any("MANIFEST_FILE_HASH_MISMATCH" in i for i in bad["issues"])


def _run_pytorch_export_parity_tests():
    from gajahmada_ai.gnnm.bumblecore.architecture import BumbleCoreModel
    assert HAS_TORCH and torch is not None

    with tempfile.TemporaryDirectory() as td:
        src_dir = os.path.join(td, "src")
        exp_dir = os.path.join(td, "exp")
        os.makedirs(src_dir)

        tok = GNNMBPETokenizer()
        cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size)
        model = BumbleCoreModel(cfg)
        cfg.save(os.path.join(src_dir, "config.json"))
        tok.save(os.path.join(src_dir, "tokenizer.json"))
        torch.save(model.state_dict(), os.path.join(src_dir, "model.pt"))

        # 1. require_trained=True MUST reject untrained checkpoint
        rejected = False
        try:
            export_inference_artifact(src_dir, exp_dir, require_trained=True)
        except ValueError as exc:
            rejected = "REFUSING_EXPORT_UNTRAINED_OR_SMOKE_CHECKPOINT" in str(exc)
        assert rejected, "Expected require_trained=True to reject untrained checkpoint"

        # 2. Export with provenance metadata succeeds & passes full parity + bundle validation
        meta = {"smoke_mode": False, "actual_steps": 10, "actual_tokens_processed": 2048}
        manifest = export_inference_artifact(src_dir, exp_dir, training_metadata=meta, require_trained=True)
        assert manifest["training_status"] == "TRAINED_WITH_PROVENANCE"
        assert manifest["config_tokenizer_consistent"] is True

        parity = verify_export_import_parity(src_dir, exp_dir)
        assert parity["parity_verified"] is True, parity
        assert parity["shapes_match"] is True
        assert parity["dtypes_match"] is True
        assert parity["values_match"] is True
        assert parity["deterministic_outputs_match"] is True
        assert parity["max_logit_diff"] <= 1e-6

        bundle = validate_export_bundle(exp_dir)
        assert bundle["valid"] is True, bundle["issues"]

        # 3. NaN weight in source checkpoint MUST be rejected before export
        bad_sd = model.state_dict()
        first_key = next(iter(bad_sd.keys()))
        bad_sd[first_key] = bad_sd[first_key].clone()
        bad_sd[first_key].view(-1)[0] = float("nan")
        torch.save(bad_sd, os.path.join(src_dir, "model.pt"))
        nan_rejected = False
        try:
            export_inference_artifact(src_dir, os.path.join(td, "exp_nan"), training_metadata=meta)
        except ValueError as exc:
            nan_rejected = "NON_FINITE_TENSOR_IN_EXPORT_SOURCE" in str(exc)
        assert nan_rejected, "Expected NaN weights to be rejected during export"

    print("ALL_PYTORCH_HF_EXPORT_HARDENING_TESTS_PASSED")


if pytest is not None:
    @pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for export parity test")
    def test_pytorch_export_parity_and_guards():
        _run_pytorch_export_parity_tests()


if __name__ == "__main__":
    _run_pytorch_export_parity_tests()
