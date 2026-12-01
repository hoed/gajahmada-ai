import time
import unittest

from gajahmada_ai.knowledge.controller import (
    GNNMKnowledgeAdapter,
    HybridKnowledgeController,
    verify_citations_against_evidence,
)
from gajahmada_ai.knowledge.interfaces import (
    HybridKnowledgeConfig,
    KnowledgeAccessContext,
    KnowledgeRecord,
    KnowledgeSource,
    VisibilityPolicy,
)
from gajahmada_ai.knowledge.retriever import HybridKnowledgeRetriever
from gajahmada_ai.knowledge.source_registry import SourceRegistry
from gajahmada_ai.neural.interfaces import GenerationResult, InferenceBackend, ModelCapabilityMetadata
from gajahmada_ai.neural.router import ModelRouter


class _MockEchoRAGBackend(InferenceBackend):
    def __init__(self, output_text: str):
        self.output_text = output_text
        self.metadata = ModelCapabilityMetadata(
            model_id="GNNM-01-Tiny-Mock",
            backend_type="gajahmada-native",
            model_path="./models/gnnm-01-tiny",
            is_loaded=True,
        )

    def load_model(self, model_path=None, **kwargs) -> bool:
        return True

    def generate(self, prompt: str, context: str = "", max_tokens: int = 256, temperature: float = 0.7) -> GenerationResult:
        return GenerationResult(
            text=self.output_text,
            backend_name="gajahmada-native",
            model_id="GNNM-01-Tiny-Mock",
            neural_used=True,
            tokens_generated=12,
            latency_ms=1.5,
        )

    def embed(self, text: str):
        return [0.0] * 128

    def health(self):
        return {"neural_inference_active": True}

    def unload_model(self) -> None:
        pass


class TestNativeRAGGrounding(unittest.TestCase):
    def _setup_adapter(self, backend_text: str, records: list[KnowledgeRecord], config=None):
        src_reg = SourceRegistry()
        for r in records:
            src_reg.register(KnowledgeSource(
                source_id=r.source_id,
                verification_status=r.verification_status,
                license="MIT",
            ))
        ret = HybridKnowledgeRetriever(config=config, source_registry=src_reg)
        for r in records:
            ret.index_record(r)
        ctrl = HybridKnowledgeController(retriever=ret, source_registry=src_reg, config=config)
        router = ModelRouter()
        router.registry.register_backend("gajahmada-native", _MockEchoRAGBackend(backend_text), set_active=True)
        return GNNMKnowledgeAdapter(model_router=router, knowledge_controller=ctrl)

    def test_grounded_mode_preserves_provenance_and_blocks_fabricated_citations(self) -> None:
        rec = KnowledgeRecord(
            record_id="rec-1",
            source_id="bps-stat-01",
            verification_status="VERIFIED",
            visibility_policy=VisibilityPolicy.PUBLIC.value,
            content="Laporan BPS mencatat pertumbuhan ekonomi tahunan Indonesia sebesar 5.05 persen.",
            provenance={"source_url": "https://www.bps.go.id/"},
        )
        adapter = self._setup_adapter(
            "Pertumbuhan ekonomi tercatat 5.05 persen [1] dan merujuk ke [FAKE-DOC-999] serta https://fake.invalid/doc",
            [rec],
        )
        ctx = KnowledgeAccessContext(actor_id="u1", actor_role="reader")
        out = adapter.generate(
            "Berapa pertumbuhan ekonomi Indonesia menurut BPS?",
            actor_context=ctx,
            options={"grounded_mode": True},
        )
        self.assertEqual(out["verification_status"], "VERIFIED")
        self.assertFalse(out["insufficient_evidence"])
        self.assertTrue(out["retrieval_quality"]["all_have_content_hash"])
        self.assertIn("[FAKE-DOC-999]", out["citation_verification"]["fabricated_citations"])
        self.assertNotIn("[FAKE-DOC-999]", out["text"])
        self.assertNotIn("https://fake.invalid/doc", out["text"])
        self.assertIn("[1]", out["text"])

    def test_insufficient_evidence_on_unknown_or_weakly_overlapping_query(self) -> None:
        rec = KnowledgeRecord(
            record_id="rec-hist",
            source_id="hist-01",
            verification_status="VERIFIED",
            visibility_policy=VisibilityPolicy.PUBLIC.value,
            content="Konferensi Asia-Afrika diselenggarakan di Bandung pada tahun 1955.",
        )
        adapter = self._setup_adapter("Jawaban tebakan tanpa bukti.", [rec])
        ctx = KnowledgeAccessContext(actor_id="u1", actor_role="reader")
        out = adapter.generate(
            "Berapa hasil undian rahasia Xylar-Zeta tahun 2099?",
            actor_context=ctx,
            options={"grounded_mode": True},
        )
        self.assertTrue(out["insufficient_evidence"])
        self.assertEqual(out["verification_status"], "INSUFFICIENT_EVIDENCE")
        self.assertTrue(out["citation_verification"]["clean"])

    def test_access_control_isolates_private_records(self) -> None:
        priv = KnowledgeRecord(
            record_id="rec-priv",
            source_id="internal-sec",
            verification_status="VERIFIED",
            visibility_policy=VisibilityPolicy.PRIVATE.value,
            owner_node_id="node-alpha",
            owner_agent_id="agent-secret",
            content="Kode internal proyek rahasia GARUDA-X berada di arsip aman.",
        )
        adapter = self._setup_adapter("Kode GARUDA-X [1].", [priv])
        # Unauthorized public user must NOT retrieve private record
        public_ctx = KnowledgeAccessContext(actor_id="guest", actor_role="public", allowed_visibilities=["PUBLIC"])
        res = adapter.generate("Kode internal GARUDA-X?", actor_context=public_ctx, options={"grounded_mode": True})
        self.assertEqual(res["retrieval_quality"]["retrieved_count"], 0)
        self.assertTrue(res["insufficient_evidence"])

    def test_contradictory_multi_document_detection(self) -> None:
        r1 = KnowledgeRecord(
            record_id="rec-a",
            source_id="src-a",
            verification_status="VERIFIED",
            visibility_policy=VisibilityPolicy.PUBLIC.value,
            content="Populasi satelit eksperimental stasiun orbit Alpha adalah 12 unit.",
        )
        r2 = KnowledgeRecord(
            record_id="rec-b",
            source_id="src-b",
            verification_status="VERIFIED",
            visibility_policy=VisibilityPolicy.PUBLIC.value,
            content="Populasi satelit eksperimental stasiun orbit Alpha bukan 12 melainkan 24 unit.",
        )
        adapter = self._setup_adapter("Stasiun orbit Alpha memiliki 12 atau 24 satelit [1] [2].", [r1, r2])
        ctx = KnowledgeAccessContext(actor_id="op", actor_role="operator")
        res = adapter.generate("Berapa satelit stasiun orbit Alpha?", actor_context=ctx, options={"grounded_mode": True})
        self.assertGreaterEqual(len(res["conflicts"]), 1)
        self.assertEqual(res["verification_status"], "CONTRADICTED")
        self.assertFalse(res["generation_quality"]["grounded_ok"])

    def test_stale_document_detection_and_rejection_as_fresh_fact(self) -> None:
        two_years_ago = time.time() - (730 * 86400)
        stale_rec = KnowledgeRecord(
            record_id="rec-old",
            source_id="stat-2023",
            verification_status="VERIFIED",
            visibility_policy=VisibilityPolicy.PUBLIC.value,
            timestamp=two_years_ago,
            content="Tarif pajak layanan digital eksperimental tahun 2023 adalah 8 persen.",
        )
        cfg = HybridKnowledgeConfig(stale_after_days=30.0, enable_temporal_freshness=True)
        adapter = self._setup_adapter("Tarif pajak 8 persen [1].", [stale_rec], config=cfg)
        ctx = KnowledgeAccessContext(actor_id="op", actor_role="operator")
        res = adapter.generate("Berapa tarif pajak layanan digital eksperimental?", actor_context=ctx, options={"grounded_mode": True})
        self.assertGreaterEqual(res["retrieval_quality"]["stale_count"], 1)
        self.assertTrue(res["stale_warnings"])
        self.assertTrue(res["insufficient_evidence"])
        self.assertEqual(res["verification_status"], "INSUFFICIENT_EVIDENCE")

    def test_verify_citations_helper_directly(self) -> None:
        chk = verify_citations_against_evidence(
            "Data [1] terkonfirmasi, bukan [BOGUS-404].",
            [{"index": 1, "record_id": "r1", "source_id": "s1"}],
        )
        self.assertFalse(chk["clean"])
        self.assertEqual(chk["fabricated_citations"], ["[BOGUS-404]"])
        self.assertEqual(chk["valid_citations"], ["[1]"])
