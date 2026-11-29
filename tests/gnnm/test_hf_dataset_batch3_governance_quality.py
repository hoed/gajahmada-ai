"""
Batch 3 Acceptance Tests — License Governance, 9-State Dataset Registry, Quality Engine,
Multi-Format SFT Normalizer, Language Classifier & Within/Cross-Dataset Deduplicator.
"""
from __future__ import annotations

import pytest

from gajahmada_ai.gnnm.data.huggingface import (
    DataQualityEngine,
    DatasetLicenseValidator,
    DatasetStatus,
    HuggingFaceDatasetRegistry,
    LanguageClassifier,
    LicenseCategory,
    QualityFilterConfig,
    ReviewerApprovalEvidence,
    SQLiteStreamingDeduplicator,
)
from gajahmada_ai.security.crypto import NodeIdentity


def test_license_validator_six_tiers_commercial_guard_and_signed_reviewer_approval(tmp_path):
    val = DatasetLicenseValidator()

    assert val.classify_license("mit")["license_category"] == LicenseCategory.PERMISSIVE.value
    assert val.classify_license("cc-by-sa-4.0")["license_category"] == LicenseCategory.ATTRIBUTION_REQUIRED.value
    assert val.classify_license("cc-by-nc-4.0")["license_category"] == LicenseCategory.NON_COMMERCIAL.value
    assert val.classify_license("research-only")["license_category"] == LicenseCategory.RESEARCH_ONLY.value
    assert val.classify_license("cc-by-nd-4.0")["license_category"] == LicenseCategory.RESTRICTED.value
    assert val.classify_license(None)["initial_governance_status"] == "REQUIRES_REVIEW"
    assert val.classify_license("other")["initial_governance_status"] == "REQUIRES_REVIEW"

    # Non-commercial MUST be blocked from commercial production corpus
    nc_comm = val.evaluate_for_corpus("org/nc-ds", "rev1", "cc-by-nc-4.0", commercial_production=True)
    assert nc_comm["eligible_for_approval"] is False
    assert "NON_COMMERCIAL_FORBIDDEN_IN_COMMERCIAL_CORPUS" in nc_comm["errors"]

    # Non-commercial allowed when commercial_production=False
    nc_res = val.evaluate_for_corpus("org/nc-ds", "rev1", "cc-by-nc-4.0", commercial_production=False)
    assert nc_res["eligible_for_approval"] is True

    # Signed ReviewerApprovalEvidence verification & anti-tamper checks
    ident = NodeIdentity(key_path=str(tmp_path / "rev_key.pem"))
    ev = ReviewerApprovalEvidence(
        dataset_id="ds-wiki-id",
        repository="wikimedia/wikipedia",
        reviewed_revision="sha_123",
        reviewed_license="cc-by-sa-4.0",
        reviewer_id="hoed-auditor",
        decision="APPROVED",
        rationale="Verified CC-BY-SA-4.0 license and Indonesian encyclopedia card.",
        attribution_text="Source: wikimedia/wikipedia (rev sha_123) — CC-BY-SA-4.0",
    ).seal(identity=ident)

    ok = val.verify_approval_evidence(
        ev,
        expected_dataset_id="ds-wiki-id",
        expected_repository="wikimedia/wikipedia",
        expected_revision="sha_123",
        require_signature=True,
    )
    assert ok["valid"] is True, ok["errors"]

    # Revision drift after approval MUST fail
    rev_drift = val.verify_approval_evidence(
        ev,
        expected_dataset_id="ds-wiki-id",
        expected_repository="wikimedia/wikipedia",
        expected_revision="sha_NEW_UNREVIEWED",
    )
    assert rev_drift["valid"] is False
    assert any("REVISION_CHANGED_SINCE_APPROVAL" in e for e in rev_drift["errors"])

    # Stripping attribution MUST fail
    bad_attr = ev.to_dict()
    bad_attr["attribution_text"] = ""
    bad_res = val.verify_approval_evidence(
        bad_attr,
        expected_dataset_id="ds-wiki-id",
        expected_repository="wikimedia/wikipedia",
        expected_revision="sha_123",
    )
    assert bad_res["valid"] is False
    assert "SOURCE_ATTRIBUTION_MISSING_OR_STRIPPED" in bad_res["errors"]


def test_dataset_registry_nine_state_lifecycle_and_honest_consumed_separation(tmp_path):
    reg = HuggingFaceDatasetRegistry(db_path=str(tmp_path / "reg.db"))

    # Restricted dataset auto-lands in REJECTED
    r_bad = reg.register_discovered("ds-prop", "corp/secret", "r1", "knowledge", ["en"], "proprietary")
    assert r_bad["status"] == DatasetStatus.REJECTED.value

    # Permissive/attribution dataset starts at DISCOVERED
    r_ok = reg.register_discovered("ds-id", "wikimedia/wikipedia", "rev_01", "indonesian_language", ["id"], "cc-by-sa-4.0")
    assert r_ok["status"] == DatasetStatus.DISCOVERED.value

    # Cannot jump directly to READY_FOR_TRAINING or enter training while DISCOVERED
    with pytest.raises(ValueError):
        reg.mark_ready_for_training("ds-id")
    with pytest.raises(PermissionError, match="DATASET_NOT_READY_FOR_TRAINING"):
        reg.assert_ready_for_training("ds-id")

    # Approve with verified ReviewerApprovalEvidence
    reg.submit_for_review("ds-id")
    ev = ReviewerApprovalEvidence(
        dataset_id="ds-id",
        repository="wikimedia/wikipedia",
        reviewed_revision="rev_01",
        reviewed_license="cc-by-sa-4.0",
        reviewer_id="reviewer-01",
        decision="APPROVED",
        rationale="Verified CC-BY-SA-4.0 attribution terms.",
        attribution_text="Source: wikimedia/wikipedia (rev_01)",
    ).seal()
    reg.approve_dataset("ds-id", ev)
    assert reg.get("ds-id")["status"] == DatasetStatus.APPROVED.value  # type: ignore[index]

    reg.update_processing_progress("ds-id", DatasetStatus.DOWNLOADING, download_progress=0.5)
    reg.update_processing_progress("ds-id", DatasetStatus.PROCESSING, download_progress=1.0, filtering_progress=0.8)
    reg.update_processing_progress(
        "ds-id",
        DatasetStatus.VALIDATED,
        filtering_progress=1.0,
        raw_records=100,
        accepted_records=92,
        rejected_records=8,
        training_tokens=45000,
        validation_tokens=2500,
        quality_score=0.88,
        manifest_path=str(tmp_path / "dataset_manifest.json"),
        content_hash="abc123hash",
        tokenizer_hash="tok123hash",
    )
    ready = reg.mark_ready_for_training("ds-id")
    assert ready["status"] == DatasetStatus.READY_FOR_TRAINING.value
    assert len(reg.get_training_ready_datasets()) == 1

    # Observatory summary MUST report consumed_training_tokens == 0 until actually consumed by trainer!
    tel_before = reg.summary_telemetry()
    assert tel_before["tokens"]["ready_training_tokens"] == 45000
    assert tel_before["tokens"]["actually_consumed_in_training_tokens"] == 0

    reg.record_actual_training_consumption("ds-id", 12000)
    tel_after = reg.summary_telemetry()
    assert tel_after["tokens"]["actually_consumed_in_training_tokens"] == 12000


def test_language_classifier_regional_nusantara_and_programming_languages():
    clf = LanguageClassifier()

    assert clf.classify("Mahapatih Gajah Mada mengucapkan Sumpah Palapa untuk menyatukan Nusantara yang luas.")["language"] == "id"
    assert clf.classify("The Transformer architecture relies on causal self-attention and rotary embeddings.")["language"] == "en"
    assert clf.classify("Kerajaan Malaysia telah menetapkan dasar pendidikan kerana ia amat boleh membantu mereka.")["language"] == "ms"
    assert clf.classify("Punika serat ingkang saking keraton wonten ing tanah Jawi sampun menika.")["language"] == "jv"
    assert clf.classify("Kumaha damang anjeun pikeun urang sareng abdi tina basa Sunda ieu.")["language"] == "su"

    py = clf.classify("from typing import List\ndef compute_sum(xs: List[int]) -> int:\n    return sum(xs)\n")
    assert py["is_code"] is True and py["programming_language"] == "python"

    ts = clf.classify("interface ModelConfig { readonly vocabSize: number; readonly name: string; }")
    assert ts["is_code"] is True and ts["programming_language"] == "typescript"

    sql = clf.classify("SELECT dataset_id, training_tokens FROM hf_datasets WHERE status = 'READY_FOR_TRAINING';")
    assert sql["is_code"] is True and sql["programming_language"] == "sql"


def test_quality_engine_filters_noise_html_encoding_pii_and_four_sft_formats():
    eng = DataQualityEngine(QualityFilterConfig(allowed_languages={"id", "en", "mixed"}))

    assert eng.evaluate_text("")["reason"] == "EMPTY_TEXT"
    assert eng.evaluate_text("Rusak encoding \ufffd\ufffd teks korup panjang sekali untuk diuji")["reason"] == "BROKEN_ENCODING"
    assert eng.evaluate_text("Spam huruf berulang aaaaaaaaaaaaaaaaaaaaaaaa di dalam dokumen uji ini")["reason"] == "REPEATED_CHAR_SEQUENCE"
    assert eng.evaluate_text("Promo casino bonus slot gacor klik sekarang juga untuk menang besar!")["reason"] == "SPAM_DETECTED"
    assert eng.evaluate_text("Kumaha damang anjeun pikeun urang sareng abdi tina basa Sunda ieu anu sae.")["reason"] == "LANGUAGE_MISMATCH"

    # Clean HTML-wrapped article with PII is stripped, redacted, and accepted
    good = eng.evaluate_text(
        "<div><p>Arsitektur GajahMada BumbleCore 300M dirancang untuk pemrosesan bahasa Indonesia dan Inggris. "
        "Hubungi admin@example.com atau kunci sk-abcdefghijklmnop123456 untuk uji redaksi.</p></div>"
    )
    assert good["accepted"] is True
    assert "<div>" not in good["text"]
    assert "[REDACTED_EMAIL]" in good["text"]
    assert "[REDACTED_SECRET]" in good["text"]
    assert good["pii_redactions"] == 2

    # All 4 SFT formats normalize cleanly; malformed SFT is rejected
    assert eng.evaluate_sft_record({"instruction": "Jelaskan RoPE.", "response": "RoPE memutar vektor query dan key untuk posisi token."})["accepted"] is True
    assert eng.evaluate_sft_record({"question": "What is RMSNorm?", "answer": "Root Mean Square Layer Normalization stabilizes activations."})["accepted"] is True
    assert eng.evaluate_sft_record({"messages": [{"role": "user", "content": "Halo"}, {"role": "assistant", "content": "Halo! Ada yang bisa dibantu?"}]})["accepted"] is True
    assert eng.evaluate_sft_record({"conversations": [{"from": "human", "value": "2+2?"}, {"from": "gpt", "value": "Hasilnya adalah 4."}]})["accepted"] is True

    # Malformed SFT: consecutive user turns / missing assistant
    bad_sft = eng.evaluate_sft_record({"messages": [{"role": "user", "content": "Satu"}, {"role": "user", "content": "Dua"}]})
    assert bad_sft["accepted"] is False

    snap = eng.stats.snapshot()
    assert snap["raw_records"] == 11
    assert snap["accepted_records"] == 5
    assert snap["rejected_records"] == 6


def test_sqlite_deduplicator_within_cross_dataset_and_split_leakage(tmp_path):
    with SQLiteStreamingDeduplicator(str(tmp_path / "dedup.db")) as dedup:
        doc_a = "GajahMada Native Neural Model BumbleCore 300M mendukung penalaran hibrida berdaulat."
        r1 = dedup.check_and_register(doc_a, dataset_id="ds-1", source_doc_id="src-100", requested_split="train")
        assert r1["accepted"] is True and r1["split"] == "train"

        # Within-dataset exact duplicate
        r2 = dedup.check_and_register(doc_a, dataset_id="ds-1")
        assert r2["accepted"] is False and r2["reason"] == "WITHIN_DATASET_EXACT_DUPLICATE"

        # Cross-dataset exact duplicate
        r3 = dedup.check_and_register(doc_a, dataset_id="ds-2")
        assert r3["accepted"] is False and r3["reason"] == "CROSS_DATASET_EXACT_DUPLICATE"

        # Cross-split exact leakage attempt (train -> validation)
        r4 = dedup.check_and_register(doc_a, dataset_id="ds-2", requested_split="validation")
        assert r4["accepted"] is False and r4["reason"] == "SPLIT_LEAKAGE_EXACT_DUPLICATE"

        # Source-level split pinning prevents another chunk from src-100 entering test split
        doc_b = "Paragraf kedua yang sangat berbeda dari dokumen sumber yang sama tentang astronomi galaksi."
        r5 = dedup.check_and_register(doc_b, dataset_id="ds-1", source_doc_id="src-100", requested_split="test")
        assert r5["accepted"] is False and r5["reason"] == "SPLIT_LEAKAGE_SOURCE_CONFLICT"

        assert dedup.stats["split_leakage_blocked"] == 2
