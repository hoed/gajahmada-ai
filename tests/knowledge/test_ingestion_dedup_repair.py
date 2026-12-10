"""
Regression tests: ingestion deduplication must not permanently poison a document hash.

A source is registered *before* its chunks are embedded and indexed. If indexing fails (or the
chunk store is later lost), the SHA-256 hash stays in the source registry while no chunk exists.
Deduplication used to match on the hash alone, so every later ingest of the same content was
answered with `DUPLICATE_SKIPPED` and the document could never be indexed again.
"""
from __future__ import annotations

import hashlib

from gajahmada_ai.knowledge.embedding import NativeSemanticEmbeddingProvider
from gajahmada_ai.knowledge.ingestion import KnowledgeIngestionPipeline
from gajahmada_ai.knowledge.interfaces import HybridKnowledgeConfig, KnowledgeSource
from gajahmada_ai.knowledge.retriever import HybridKnowledgeRetriever
from gajahmada_ai.knowledge.source_registry import SourceRegistry
from gajahmada_ai.memory.models import VerificationStatus, VisibilityPolicy

CONTENT = "Pulau Komodo terletak di Nusa Tenggara Timur dan menjadi habitat komodo."


def _build_pipeline(tmp_path):
    retriever = HybridKnowledgeRetriever(
        embedding_provider=NativeSemanticEmbeddingProvider(),
        config=HybridKnowledgeConfig(semantic_embedding=True, enable_bm25=True, enable_vector_search=True),
        storage_path=str(tmp_path / "external.db"),
    )
    registry = SourceRegistry(storage_path=str(tmp_path / "sources.json"))
    return KnowledgeIngestionPipeline(retriever=retriever, source_registry=registry), retriever, registry


def _normalized_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def test_fresh_ingest_then_duplicate_skip(tmp_path):
    pipeline, _, _ = _build_pipeline(tmp_path)

    first = pipeline.ingest_text(
        CONTENT,
        source_type="txt",
        title="Geografi NTT",
        visibility_policy=VisibilityPolicy.COLLECTIVE.value,
        verification_status=VerificationStatus.VERIFIED.value,
    )
    assert first["status"] == "INGESTED"
    assert first["chunks_indexed"] >= 1

    second = pipeline.ingest_text(CONTENT, source_type="txt", title="Geografi NTT")
    assert second["status"] == "DUPLICATE_SKIPPED"


def test_ingest_repairs_registry_entry_that_never_indexed_chunks(tmp_path):
    pipeline, retriever, registry = _build_pipeline(tmp_path)

    # Simulate a previous ingest that registered the source but failed before indexing chunks.
    orphan = KnowledgeSource(
        source_type="txt",
        location="api_upload",
        title="Geografi NTT (failed run)",
        document_hash=_normalized_hash(CONTENT),
    )
    registry.register(orphan)
    assert registry.find_by_hash(_normalized_hash(CONTENT)) is not None
    assert [r for r in retriever.list_external_records() if r.source_id == orphan.source_id] == []

    repaired = pipeline.ingest_text(
        CONTENT,
        source_type="txt",
        title="Geografi NTT",
        visibility_policy=VisibilityPolicy.COLLECTIVE.value,
        verification_status=VerificationStatus.VERIFIED.value,
    )
    assert repaired["status"] == "INGESTED", repaired
    assert repaired["chunks_indexed"] >= 1
    indexed = [r for r in retriever.list_external_records() if r.content.strip()]
    assert any("Komodo" in r.content for r in indexed)
