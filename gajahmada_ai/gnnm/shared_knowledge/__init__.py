"""
GNNM Shared Knowledge Training v1.0 Package (`gajahmada_ai/gnnm/shared_knowledge/`).
"""
from gajahmada_ai.gnnm.shared_knowledge.connectors import (
    build_curated_12_domain_samples,
    load_records_from_file,
)
from gajahmada_ai.gnnm.shared_knowledge.corpus_builder import (
    build_shared_knowledge_corpus,
    group_aware_split,
    verify_no_data_leakage,
)
from gajahmada_ai.gnnm.shared_knowledge.quality_pipeline import (
    is_license_approved,
    normalize_text,
    run_quality_pipeline,
)
from gajahmada_ai.gnnm.shared_knowledge.schema import (
    APPROVED_LICENSES,
    KNOWLEDGE_DOMAINS,
    KnowledgeSample,
    KnowledgeVerificationState,
    TASK_TYPES,
)

__all__ = [
    "APPROVED_LICENSES",
    "KNOWLEDGE_DOMAINS",
    "KnowledgeSample",
    "KnowledgeVerificationState",
    "TASK_TYPES",
    "build_curated_12_domain_samples",
    "build_shared_knowledge_corpus",
    "group_aware_split",
    "is_license_approved",
    "load_records_from_file",
    "normalize_text",
    "run_quality_pipeline",
    "verify_no_data_leakage",
]
