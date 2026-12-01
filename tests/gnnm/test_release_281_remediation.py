"""Release 2.8.1 Phase 7 regression tests covering GKDS governance, mixture, independent benchmarks, and distributed registry."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import tempfile
import pytest

from gajahmada_ai.gnnm.gkds.expansion import (
    filter_sft_records_strict,
    register_expansion_catalog,
    verify_expansion_source_license,
)
from gajahmada_ai.gnnm.gkds.independent_benchmark import (
    build_independent_benchmark_report,
    evaluate_claims_and_citations,
    run_native_model_benchmark,
    run_retrieval_benchmark,
)
from gajahmada_ai.gnnm.gkds.registry import GKDSRegistry
from gajahmada_ai.gnnm.gkds.standard import (
    GKDSDatasetMetadata,
    GKDSDatasetState,
    GKDSMixtureProfile,
)
from gajahmada_ai.gnnm.integrity import (
    apply_mixture_weights,
    compute_dataset_token_contributions,
)
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.neural.distributed_registry import (
    DistributedModelDescriptor,
    DistributedModelRegistry,
)
from gajahmada_ai.security.crypto import NodeIdentity


def test_governance_bypass_invalid_license_and_direct_ready_rejected(tmp_path):
    reg = GKDSRegistry(db_path=str(tmp_path / "gkds.db"))

    # Direct APPROVED / TRAINING_READY / RAG_READY with unverified license must fail
    for st in (GKDSDatasetState.APPROVED, GKDSDatasetState.TRAINING_READY, GKDSDatasetState.RAG_READY):
        bad = GKDSDatasetMetadata(
            dataset_name=f"bypass-{st.value}",
            publisher="Unknown",
            original_url="https://example.org/x",
            license="MIT",
            license_verification_status="UNREVIEWED",
            language="id",
            domain_category="indonesian_language_knowledge",
            document_count=10,
            token_count=100,
            content_hash="abcd1234efgh",
            quality_score=0.8,
            state=st,
            intended_roles=["pretraining", "rag"],
        )
        with pytest.raises(PermissionError):
            reg.register_dataset(bad)

    # Invalid/non-commercial license rejected at review
    nc = GKDSDatasetMetadata(
        dataset_name="nc-only",
        publisher="Lab",
        original_url="https://example.org/nc",
        license="CC-BY-NC-4.0",
        license_verification_status="UNREVIEWED",
        language="en",
        domain_category="general_high_quality_text",
    )
    reg.register_dataset(nc)
    rev = reg.verify_license_and_provenance("nc-only", reviewer_id="sec-auditor")
    assert rev["state"] == GKDSDatasetState.REJECTED.value


def test_version_history_preserved_on_upsert_and_concurrent_updates(tmp_path):
    reg = GKDSRegistry(db_path=str(tmp_path / "gkds_conc.db"))
    base = GKDSDatasetMetadata(
        dataset_name="ver-ds",
        publisher="Wikimedia",
        original_url="https://dumps.wikimedia.org/idwiki/",
        license="MIT",
        license_verification_status="UNREVIEWED",
        language="id",
        domain_category="indonesian_language_knowledge",
        dataset_version="1.0.0",
        content_hash="hash00001",
    )
    reg.register_dataset(base)
    reg.verify_license_and_provenance("ver-ds", reviewer_id="auditor-1")
    # Second UPSERT must preserve previous versions_json snapshots
    v2 = GKDSDatasetMetadata(
        dataset_name="ver-ds",
        publisher="Wikimedia",
        original_url="https://dumps.wikimedia.org/idwiki/",
        license="MIT",
        license_verification_status="VERIFIED",
        language="id",
        domain_category="indonesian_language_knowledge",
        dataset_version="2.0.0",
        content_hash="hash00002",
        state=GKDSDatasetState.LICENSE_REVIEWED,
    )
    updated = reg.register_dataset(v2)
    assert len(updated["versions"]) >= 3
    assert any(s["version"] == "1.0.0" for s in updated["versions"])

    # Concurrent incremental document writes must not crash or lose data
    def _worker(i: int) -> bool:
        return reg.record_incremental_document("ver-ds", f"doc-hash-{i % 10}", "2.0.0", "train")

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_worker, range(40)))
    assert sum(1 for r in results if r) == 10
    assert len(reg.get_audit_log("ver-ds")) >= 2


def test_revoked_dataset_isolation_and_propagation(tmp_path):
    reg = GKDSRegistry(db_path=str(tmp_path / "gkds_rev.db"))
    propagated = []
    reg.register_revocation_hook(lambda name, reason: propagated.append((name, reason)))

    ds = GKDSDatasetMetadata(
        dataset_name="rev-target",
        publisher="Wikimedia",
        original_url="https://dumps.wikimedia.org/idwiki/",
        license="MIT",
        license_verification_status="UNREVIEWED",
        language="id",
        domain_category="indonesian_language_knowledge",
        content_hash="hash_rev_1",
        intended_roles=["pretraining", "rag"],
    )
    reg.register_dataset(ds)
    reg.verify_license_and_provenance("rev-target", reviewer_id="auditor")
    reg.transition_state("rev-target", GKDSDatasetState.APPROVED)
    reg.transition_state("rev-target", GKDSDatasetState.INGESTED)
    reg.transition_state("rev-target", GKDSDatasetState.VALIDATED, document_count=5, token_count=50, quality_score=0.8)
    reg.transition_state("rev-target", GKDSDatasetState.TRAINING_READY, training_eligible=True, rag_eligible=True)
    reg.record_incremental_document("rev-target", "doc-abc-123", "1.0.0", "train")

    reg.revoke_dataset("rev-target", reason="Copyright takedown", actor_id="sec-lead")
    assert propagated == [("rev-target", "Copyright takedown")]
    assert reg.is_document_revoked("doc-abc-123") is True
    with pytest.raises(PermissionError):
        reg.assert_training_eligible("rev-target")
    with pytest.raises(PermissionError):
        reg.assert_rag_eligible("rev-target")
    with pytest.raises(PermissionError):
        reg.rollback_dataset("rev-target", "1.0.0", reason="Attempt bypass")
    with pytest.raises(PermissionError):
        reg.register_dataset(ds)
    # Summary report must NOT count revoked docs as verified
    assert reg.summary_report()["total_verified_documents"] == 0


def test_mixture_source_cap_and_pretraining_vs_sft_tokens():
    docs = [
        {"text": f"Dominant HF doc number {i} " * 8, "source": "hf_dominant", "category": "general_high_quality_text"}
        for i in range(40)
    ] + [
        {"text": f"Dokumen Bahasa Indonesia Nusantara ke-{i} " * 6, "source": "id_wiki", "category": "indonesian_language_knowledge"}
        for i in range(8)
    ] + [
        {"text": f"Science physics chemistry fact {i} " * 6, "source": "sci_core", "category": "science_education"}
        for i in range(6)
    ]
    profile = GKDSMixtureProfile(max_single_source_share=0.40)
    balanced = apply_mixture_weights(docs, profile, seed=42, enforce_source_cap=True)

    tok = GNNMBPETokenizer()
    tok.train([d["text"] for d in balanced], target_vocab_size=300)
    sft = [{"messages": [{"role": "user", "content": "Apa itu fotosintesis?"}, {"role": "assistant", "content": "Proses tumbuhan mengubah cahaya matahari."}]}]
    contrib = compute_dataset_token_contributions(balanced, tok, sft_conversations=sft)

    assert contrib["by_source"]["hf_dominant"]["share"] <= 0.42  # capped near 40% (instead of ~80%)
    assert contrib["pretraining"]["total_tokens"] > 0
    assert contrib["sft"]["total_tokens"] > 0

    comp = profile.evaluate_token_compliance(contrib, sft_contributions=contrib["sft"])
    assert "pretraining_tokens" in comp and "sft_tokens" in comp
    assert "failing_domains" in comp


def test_phase3_expansion_and_prompt_only_sft_rejection(tmp_path):
    reg = GKDSRegistry(db_path=str(tmp_path / "gkds_exp.db"))
    cat_res = register_expansion_catalog(reg)
    assert cat_res["catalog_size"] >= 15
    assert verify_expansion_source_license({"dataset_name": "bps", "license": "GOI_OPEN_DATA_PUBLIC_DOMAIN", "intended_roles": ["rag"]})["rag_eligible"] is True

    filtered = filter_sft_records_strict([
        {"messages": [{"role": "user", "content": "Prompt only without assistant"}]},
        {"messages": [{"role": "user", "content": "Jelaskan Sumpah Palapa"}, {"role": "assistant", "content": "Sumpah Palapa diucapkan oleh Gajah Mada pada 1336 M."}]},
    ])
    assert filtered["accepted_count"] == 1
    assert filtered["rejected_count"] == 1


def test_independent_retrieval_native_and_citation_separation(tmp_path):
    ret = run_retrieval_benchmark()
    assert ret["measured"] is True
    assert ret["recall_at_k"] >= 0.7
    assert "mrr" in ret and "ndcg_at_k" in ret

    # Native benchmark on nonexistent checkpoint must honestly report UNAVAILABLE
    nat = run_native_model_benchmark(checkpoint_dir=str(tmp_path / "missing_ckpt"))
    assert nat["measured"] is False and nat["status"] == "UNAVAILABLE"

    # Separate unsupported claims vs fabricated citations
    claims = evaluate_claims_and_citations(
        "Ibu kota adalah Jakarta [1]. Alien mendarat di Mars kemarin pagi [99].",
        [{"content": "Ibu kota negara tersebut adalah Jakarta.", "source_url": "https://example.org/jkt"}],
    )
    assert claims["fabricated_citations"] >= 1
    assert claims["unsupported_claims"] >= 1

    rep = build_independent_benchmark_report(checkpoint_dir=str(tmp_path / "missing_ckpt"))
    assert rep["integrity_guarantees"]["native_and_rag_reported_separately"] is True
    assert rep["integrity_guarantees"]["never_claims_zero_hallucination_from_sanitization"] is True


def test_distributed_registry_tampering_signature_and_owner_authorization(tmp_path):
    reg = DistributedModelRegistry(storage_path=str(tmp_path / "dreg.json"))
    signer = NodeIdentity(key_path=str(tmp_path / "node.pem"))
    signer.load_or_create()

    desc = DistributedModelDescriptor(
        model_id="gnnm-test",
        model_name="GNNM Test",
        version="1.0.0",
        architecture="GNNM",
        parameter_count=984000,
        tokenizer_hash="a" * 32,
        model_weight_hash="b" * 32,
        supported_languages=["id", "en"],
        supported_capabilities=["chat"],
        context_length=256,
        inference_endpoint="http://127.0.0.1:8000",
        hardware_requirements={"min_ram_gb": 0.1, "min_cpu_cores": 1},
        node_identity=signer.node_id,
        readiness_status="EXPERIMENTAL_TINY",
    )
    reg.advertise_model(desc, signer_identity=signer)

    # Forged signature MUST fail even when verifier_identity is None
    forged = DistributedModelDescriptor(**{**desc.to_dict(), "signature": "AAAAforgedSignature"})
    with pytest.raises(PermissionError, match="INVALID_MODEL_ADVERTISEMENT_SIGNATURE"):
        reg.advertise_model(forged, verifier_identity=None)

    # Tampered artifact detected before load
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "tokenizer.json").write_text(json.dumps({"vocab": {"a": 0}, "merges": []}), encoding="utf-8")
    (ckpt / "model.pt").write_bytes(b"tampered-weights")
    art = reg.validate_artifact_before_load(str(ckpt), desc)
    assert art["valid"] is False

    # Discovery != provisioning: requires owner_approved=True
    plan_unapproved = reg.create_installation_plan(desc, str(ckpt), owner_approved=False)
    assert plan_unapproved["can_execute"] is False
    with pytest.raises(PermissionError, match="OWNER_AUTHORIZATION_REQUIRED"):
        reg.orchestrate_load_and_health_check(str(ckpt), desc, owner_approved=False)
