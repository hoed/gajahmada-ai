import json
import os
import tempfile
import unittest

from gajahmada_ai.gnnm.dataset import GNNMCorpusBuilder
from gajahmada_ai.gnnm.gkds import (
    GKDSDatasetMetadata,
    GKDSDatasetState,
    GKDSFactualQARecord,
    GKDSIndonesianNationalRecord,
    GKDSMixtureProfile,
    GKDSQualityGate,
    GKDSRegistry,
)


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


class TestGKDSGovernanceAndIntegrity(unittest.TestCase):
    def test_license_provenance_states_rollback_and_revocation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = GKDSRegistry(db_path=os.path.join(tmp, "gkds.db"))

            # Unknown / restricted dataset cannot be APPROVED
            bad = GKDSDatasetMetadata(
                dataset_name="bad-unreviewed",
                publisher="Anonymous",
                original_url="https://twitter.com/randompost",
                license="UNKNOWN",
                license_verification_status="UNREVIEWED",
                language="id",
                domain_category="indonesian_language_knowledge",
            )
            reg.register_dataset(bad)
            with self.assertRaises(ValueError):
                reg.transition_state("bad-unreviewed", GKDSDatasetState.APPROVED)
            unverified_lic = GKDSDatasetMetadata(
                dataset_name="unverified-rev",
                publisher="Anonymous",
                original_url="https://example.org/data",
                license="UNKNOWN",
                license_verification_status="UNREVIEWED",
                language="id",
                domain_category="indonesian_language_knowledge",
                state=GKDSDatasetState.LICENSE_REVIEWED,
            )
            reg.register_dataset(unverified_lic)
            with self.assertRaises(PermissionError):
                reg.transition_state("unverified-rev", GKDSDatasetState.APPROVED)

            checked = reg.verify_license_and_provenance("bad-unreviewed", reviewer_id="rev-1")
            self.assertEqual(checked["state"], GKDSDatasetState.REJECTED.value)

            # Valid dataset passes 9-state lifecycle, versioning, rollback, and revocation
            good = GKDSDatasetMetadata(
                dataset_name="good-id-corpus",
                publisher="Open Wikimedia",
                original_url="https://dumps.wikimedia.org/idwiki/",
                license="CC-BY-SA-4.0",
                license_verification_status="UNREVIEWED",
                language="id",
                domain_category="indonesian_language_knowledge",
                dataset_version="1.0.0",
                content_hash="abc123",
            )
            reg.register_dataset(good)
            reg.verify_license_and_provenance("good-id-corpus", reviewer_id="rev-1")
            reg.transition_state("good-id-corpus", GKDSDatasetState.APPROVED)
            reg.transition_state("good-id-corpus", GKDSDatasetState.INGESTED)
            reg.transition_state("good-id-corpus", GKDSDatasetState.VALIDATED, dataset_version="1.1.0", document_count=25)
            reg.transition_state("good-id-corpus", GKDSDatasetState.TRAINING_READY, training_eligible=True, rag_eligible=True)
            self.assertTrue(reg.assert_training_eligible("good-id-corpus")["training_eligible"])

            # Rollback to v1.0.0
            rolled = reg.rollback_dataset("good-id-corpus", "1.0.0", reason="Regression check")
            self.assertEqual(rolled["dataset_version"], "1.0.0")

            # Revoke dataset -> clears eligibility permanently
            revoked = reg.revoke_dataset("good-id-corpus", reason="Upstream license withdrawal")
            self.assertEqual(revoked["state"], GKDSDatasetState.REVOKED.value)
            self.assertFalse(revoked["training_eligible"])
            self.assertFalse(revoked["rag_eligible"])
            with self.assertRaises(PermissionError):
                reg.assert_training_eligible("good-id-corpus")

    def test_incremental_ingestion_prevents_silent_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = GKDSRegistry(db_path=os.path.join(tmp, "gkds.db"))
            first = reg.record_incremental_document("ds1", "hash_aaa", "1.0.0", "train")
            second = reg.record_incremental_document("ds1", "hash_aaa", "1.0.0", "train")
            self.assertTrue(first)
            self.assertFalse(second)

    def test_quality_gate_schemas_dedup_secrets_math_and_sft_separation(self) -> None:
        gate = GKDSQualityGate()

        # Secret rejection
        sec = gate.screen_document("token = 'sk-1234567890abcdef1234567890abcdef' # DO NOT LEAK", is_code=True)
        self.assertFalse(sec["accepted"])
        self.assertEqual(sec["reason"], "SECRET_OR_CREDENTIAL_DETECTED")

        # Exact & near-duplicate detection
        ok1 = gate.screen_document(
            "Bahasa Indonesia merupakan bahasa persatuan resmi Republik Indonesia sejak Sumpah Pemuda 1928.",
            declared_language="id",
        )
        self.assertTrue(ok1["accepted"])
        dup_exact = gate.screen_document(
            "Bahasa Indonesia merupakan bahasa persatuan resmi Republik Indonesia sejak Sumpah Pemuda 1928.",
            declared_language="id",
        )
        self.assertFalse(dup_exact["accepted"])
        dup_near = gate.screen_document(
            "Bahasa Indonesia merupakan bahasa persatuan resmi Republik Indonesia sejak Sumpah Pemuda tahun 1928.",
            declared_language="id",
        )
        self.assertFalse(dup_near["accepted"])

        # Reject prompt-only record & separate single vs multi-turn
        prompt_only = gate.screen_instruction_record({"prompt": "Jelaskan Pancasila."})
        self.assertFalse(prompt_only["accepted"])

        single = gate.screen_instruction_record({
            "instruction": "Apa ibu kota Indonesia secara administratif?",
            "response": "Ibu kota administratif Indonesia adalah Jakarta.",
        })
        self.assertTrue(single["accepted"])
        self.assertEqual(single["turn_type"], "single_turn")

        multi = gate.screen_instruction_record({
            "messages": [
                {"role": "user", "content": "Apa itu BMKG?"},
                {"role": "assistant", "content": "BMKG adalah lembaga meteorologi dan geofisika Indonesia."},
                {"role": "user", "content": "Bagaimana dengan BRIN?"},
                {"role": "assistant", "content": "BRIN adalah Badan Riset dan Inovasi Nasional."},
            ]
        })
        self.assertTrue(multi["accepted"])
        self.assertEqual(multi["turn_type"], "multi_turn")

        # Math trace validation
        self.assertTrue(gate.validate_math_reasoning("3x = 21", "x = 21 / 3 = 7", "7")["valid"])
        self.assertFalse(gate.validate_math_reasoning("3x = 21", "x = 5", "7")["valid"])

        # Factual QA schema + anti-fabricated URL
        qa_good = GKDSFactualQARecord(
            id="qa-1", language="id", question="Apa dasar negara RI?",
            context="Pancasila adalah dasar negara.", answer="Pancasila",
            source="gkds_seed", source_url="https://data.go.id/", license="MIT", quality_score=0.9,
        )
        self.assertTrue(qa_good.validate()[0])

        qa_fake = GKDSFactualQARecord(
            id="qa-2", language="id", question="Apa dasar negara RI?",
            context="Pancasila.", answer="Pancasila",
            source="unknown", source_url="https://example.com/fake", license="UNKNOWN", quality_score=0.9,
        )
        self.assertFalse(qa_fake.validate()[0])

        # Indonesian national record rejects social media URLs
        nat_bad = GKDSIndonesianNationalRecord(
            record_id="nat-1", topic="indonesian_economy_statistics", title="Statistik",
            content="Data inflasi resmi nasional Indonesia bulan Januari.",
            original_publisher="Anon", original_url="https://x.com/post/123",
            publication_date="2025-01-01", retrieval_date="2025-01-02",
            document_version="v1", license_or_legal_basis="Open",
        )
        self.assertFalse(nat_bad.validate()[0])

    def test_document_split_before_tokenizer_and_leakage_detection(self) -> None:
        corpus = GNNMCorpusBuilder()
        for i in range(20):
            corpus.add_document(
                f"Dokumen pengetahuan unik nomor {i} membahas arsitektur komputer terdistribusi dan pemrosesan bahasa alami seri alpha-{i}.",
                lang="id",
                source=f"src_{i % 3}",
            )
        splits = corpus.split_documents(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
        self.assertGreater(len(splits["train"]), 0)
        self.assertGreater(len(splits["validation"]), 0)
        self.assertGreater(len(splits["test"]), 0)

        clean_rep = GNNMCorpusBuilder.verify_no_split_leakage(splits["train"], splits["validation"], splits["test"])
        self.assertTrue(clean_rep["clean"])

        # Inject duplicate across train & val -> leakage detector catches it
        leaked_val = list(splits["validation"]) + [dict(splits["train"][0])]
        dirty_rep = GNNMCorpusBuilder.verify_no_split_leakage(splits["train"], leaked_val, splits["test"])
        self.assertFalse(dirty_rep["clean"])
        self.assertGreater(dirty_rep["exact_overlaps"], 0)

    def test_mixture_profile_sums_cleanly(self) -> None:
        mix = GKDSMixtureProfile().validate()
        self.assertAlmostEqual(mix["sum"], 1.0, places=5)
        self.assertTrue(mix["separate_rag_corpus"])


@unittest.skipUnless(_has_torch(), "PyTorch is required for Phase 1 & 5 training/reproducibility/roundtrip tests")
class TestGovernedTrainingReproducibilityAndRoundTrip(unittest.TestCase):
    def test_governed_training_split_reproducibility_resume_and_reload(self) -> None:
        from gajahmada_ai.gnnm.inference import BumbleCoreInferenceRuntime
        from gajahmada_ai.gnnm.integrity import run_governed_gnnm_training, run_vocabulary_ablation

        corpus = GNNMCorpusBuilder()
        corpus.load_seed_multilingual_corpus()
        for i in range(12):
            corpus.add_document(
                f"Technical sovereign distributed node document {i} explaining Ed25519 signatures and RAG citation integrity with code ZETA-{i}.",
                lang="en",
                source="unit_test_ext",
                category="english_language_knowledge",
            )

        with tempfile.TemporaryDirectory() as tmp:
            out_a = os.path.join(tmp, "run_a")
            out_b = os.path.join(tmp, "run_b")
            res_a = run_governed_gnnm_training(
                corpus, out_a, mode="smoke", vocab_size=512, seq_len=64,
                pretrain_steps=8, sft_steps=4, batch_size=4, seed=123,
            )
            res_b = run_governed_gnnm_training(
                corpus, out_b, mode="smoke", vocab_size=512, seq_len=64,
                pretrain_steps=8, sft_steps=4, batch_size=4, seed=123,
            )
            # Reproducibility with identical seed & corpus
            self.assertEqual(
                res_a["run_metadata"]["metrics"]["pretrain"]["initial_loss"],
                res_b["run_metadata"]["metrics"]["pretrain"]["initial_loss"],
            )
            self.assertEqual(
                res_a["run_metadata"]["metrics"]["pretrain"]["final_loss"],
                res_b["run_metadata"]["metrics"]["pretrain"]["final_loss"],
            )
            self.assertTrue(res_a["dataset_manifest"]["split_leakage_clean"])
            self.assertTrue(res_a["dataset_manifest"]["tokenizer_leakage_clean"])
            self.assertEqual(res_a["dataset_manifest"]["tokenizer_trained_on_split"], "train_only")
            self.assertEqual(res_a["run_metadata"]["training_status"], "SMOKE_TEST_ONLY")

            # Strict reload check
            rt = BumbleCoreInferenceRuntime(out_a, strict_integrity=True)
            self.assertTrue(rt.is_loaded)

            # Mode mismatch guard blocks silent smoke -> train resume without allow_resume_mismatch
            out_resumed = os.path.join(tmp, "run_resumed")
            with self.assertRaises(ValueError):
                run_governed_gnnm_training(
                    corpus, out_resumed, mode="train", vocab_size=512, seq_len=64,
                    pretrain_steps=4, sft_steps=2, batch_size=4, seed=123, resume_from=out_a,
                )

            # Matching mode resume advances global_step cleanly
            out_train_1 = os.path.join(tmp, "train_1")
            out_train_2 = os.path.join(tmp, "train_2")
            res_t1 = run_governed_gnnm_training(
                corpus, out_train_1, mode="train", vocab_size=512, seq_len=64,
                pretrain_steps=6, sft_steps=2, batch_size=4, seed=123,
            )
            res_r = run_governed_gnnm_training(
                corpus, out_train_2, mode="train", vocab_size=512, seq_len=64,
                pretrain_steps=4, sft_steps=2, batch_size=4, seed=123, resume_from=out_train_1,
            )
            self.assertGreater(res_r["run_metadata"]["global_step"], res_t1["run_metadata"]["global_step"])
            self.assertEqual(res_r["run_metadata"]["training_status"], "TRAINED_WITH_PROVENANCE")

            # Vocabulary ablation separately versioned check
            ab = run_vocabulary_ablation(corpus, vocab_sizes=(512, 768), seq_len=64, steps=4, batch_size=4, export_base_dir=tmp)
            self.assertEqual(len(ab["variants"]), 2)
            self.assertTrue(os.path.isdir(os.path.join(tmp, "gnnm-01-tiny-v768")))
