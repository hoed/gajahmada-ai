"""
Canonical Schema for GNNM General Knowledge Corpus v1.0
(`gajahmada_ai/gnnm/shared_knowledge/schema.py`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


KNOWLEDGE_DOMAINS: Dict[str, List[str]] = {
    "language_and_linguistics": ["indonesian_standard", "english_basic", "grammar", "vocabulary"],
    "geography": ["countries", "indonesian_provinces", "physical_geography", "world_capitals"],
    "history": ["indonesian_history", "world_history", "kingdoms", "modern_era"],
    "science": ["physics", "chemistry", "biology", "astronomy"],
    "mathematics": ["arithmetic", "algebra", "geometry", "statistics"],
    "technology_and_computing": ["algorithms", "networking", "cryptography", "programming"],
    "economics": ["macroeconomics", "microeconomics", "finance", "trade"],
    "society_and_culture": ["indonesian_culture", "sociology", "heritage", "ethics"],
    "government_and_civics": ["constitution", "institutions", "civic_law", "public_policy"],
    "general_health_education": ["nutrition", "anatomy", "preventive_health", "first_aid"],
    "everyday_general_knowledge": ["measurements", "calendar", "practical_facts", "safety"],
    "logical_and_analytical_reasoning": ["deduction", "comparison", "multi_step", "uncertainty"],
}

TASK_TYPES = (
    "knowledge_qa",
    "factual_recall",
    "explanation",
    "comparison",
    "classification",
    "definition",
    "summarization",
    "reasoning",
    "unanswerable_question",
    "uncertainty_handling",
)


class KnowledgeVerificationState(str, Enum):
    VERIFIED = "VERIFIED"
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"
    UNVERIFIED = "UNVERIFIED"
    DISPUTED = "DISPUTED"
    QUARANTINED = "QUARANTINED"


APPROVED_LICENSES = {
    "CC0-1.0",
    "PUBLIC-DOMAIN",
    "MIT",
    "APACHE-2.0",
    "BSD-2-CLAUSE",
    "BSD-3-CLAUSE",
    "CC-BY-4.0",
    "CC-BY-3.0",
    "CC-BY-SA-4.0",
    "CC-BY-SA-3.0",
    "ODBL-1.0",
    "OPEN-GOVERNMENT-ID",
}


@dataclass
class KnowledgeSample:
    sample_id: str
    domain: str
    subdomain: str
    language: str
    task_type: str
    question: str
    answer: str
    context: str = ""
    facts: List[Dict[str, str]] = field(default_factory=list)
    source: Dict[str, Any] = field(default_factory=lambda: {
        "dataset": "unknown",
        "version": "1.0",
        "source_url": None,
        "license": "REVIEW_REQUIRED",
        "retrieved_at": None,
        "published_at": None,
        "usage_policy": "internal_training_only",
    })
    verification: Dict[str, Any] = field(default_factory=lambda: {
        "status": KnowledgeVerificationState.UNVERIFIED.value,
        "method": None,
        "reviewed_at": None,
    })
    temporal_type: str = "stable"  # stable | dynamic
    valid_from: Optional[str] = None
    valid_until: Optional[str] = None
    is_synthetic: bool = False
    quality_score: Optional[float] = None
    split: Optional[str] = None
    group_key: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "KnowledgeSample":
        return cls(
            sample_id=str(d.get("sample_id") or ""),
            domain=str(d.get("domain") or ""),
            subdomain=str(d.get("subdomain") or "general"),
            language=str(d.get("language") or "id"),
            task_type=str(d.get("task_type") or "knowledge_qa"),
            question=str(d.get("question") or ""),
            answer=str(d.get("answer") or ""),
            context=str(d.get("context") or ""),
            facts=list(d.get("facts") or []),
            source=dict(d.get("source") or {}),
            verification=dict(d.get("verification") or {}),
            temporal_type=str(d.get("temporal_type") or "stable"),
            valid_from=d.get("valid_from"),
            valid_until=d.get("valid_until"),
            is_synthetic=bool(d.get("is_synthetic", False)),
            quality_score=d.get("quality_score"),
            split=d.get("split"),
            group_key=d.get("group_key"),
        )
