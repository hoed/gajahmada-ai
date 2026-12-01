"""
GajahMada AI — GNNM Knowledge Dataset Standard (GKDS, Release 2.8).

Defines the governed dataset taxonomy, explicit 9-state lifecycle, factual QA & Indonesian
national knowledge schemas, evaluated source catalog, and configurable experimental mixture
profiles separating general language modeling, instruction tuning, and external RAG corpora.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse


class GKDSDatasetState(str, Enum):
    DISCOVERED = "DISCOVERED"
    LICENSE_REVIEWED = "LICENSE_REVIEWED"
    APPROVED = "APPROVED"
    INGESTED = "INGESTED"
    VALIDATED = "VALIDATED"
    TRAINING_READY = "TRAINING_READY"
    RAG_READY = "RAG_READY"
    REJECTED = "REJECTED"
    REVOKED = "REVOKED"


GKDS_ALLOWED_TRANSITIONS: Dict[GKDSDatasetState, set[GKDSDatasetState]] = {
    GKDSDatasetState.DISCOVERED: {
        GKDSDatasetState.LICENSE_REVIEWED,
        GKDSDatasetState.REJECTED,
        GKDSDatasetState.REVOKED,
    },
    GKDSDatasetState.LICENSE_REVIEWED: {
        GKDSDatasetState.APPROVED,
        GKDSDatasetState.REJECTED,
        GKDSDatasetState.REVOKED,
    },
    GKDSDatasetState.APPROVED: {
        GKDSDatasetState.INGESTED,
        GKDSDatasetState.REJECTED,
        GKDSDatasetState.REVOKED,
    },
    GKDSDatasetState.INGESTED: {
        GKDSDatasetState.VALIDATED,
        GKDSDatasetState.REJECTED,
        GKDSDatasetState.REVOKED,
    },
    GKDSDatasetState.VALIDATED: {
        GKDSDatasetState.TRAINING_READY,
        GKDSDatasetState.RAG_READY,
        GKDSDatasetState.REJECTED,
        GKDSDatasetState.REVOKED,
    },
    GKDSDatasetState.TRAINING_READY: {
        GKDSDatasetState.RAG_READY,
        GKDSDatasetState.VALIDATED,
        GKDSDatasetState.REVOKED,
    },
    GKDSDatasetState.RAG_READY: {
        GKDSDatasetState.TRAINING_READY,
        GKDSDatasetState.VALIDATED,
        GKDSDatasetState.REVOKED,
    },
    GKDSDatasetState.REJECTED: {
        GKDSDatasetState.LICENSE_REVIEWED,
        GKDSDatasetState.REVOKED,
    },
    GKDSDatasetState.REVOKED: set(),
}


class GKDSDatasetCategory(str, Enum):
    GENERAL_HIGH_QUALITY_TEXT = "general_high_quality_text"
    INDONESIAN_LANGUAGE_KNOWLEDGE = "indonesian_language_knowledge"
    ENGLISH_LANGUAGE_KNOWLEDGE = "english_language_knowledge"
    INSTRUCTION_CONVERSATION = "instruction_conversation"
    SCIENCE_EDUCATION = "science_education"
    MATHEMATICS_REASONING = "mathematics_reasoning"
    PROGRAMMING_TECHNICAL = "programming_technical"
    MULTILINGUAL_OTHER = "multilingual_other"


DEFAULT_GKDS_MIXTURE_WEIGHTS: Dict[str, float] = {
    GKDSDatasetCategory.GENERAL_HIGH_QUALITY_TEXT.value: 0.30,
    GKDSDatasetCategory.INDONESIAN_LANGUAGE_KNOWLEDGE.value: 0.20,
    GKDSDatasetCategory.ENGLISH_LANGUAGE_KNOWLEDGE.value: 0.15,
    GKDSDatasetCategory.INSTRUCTION_CONVERSATION.value: 0.15,
    GKDSDatasetCategory.SCIENCE_EDUCATION.value: 0.08,
    GKDSDatasetCategory.MATHEMATICS_REASONING.value: 0.05,
    GKDSDatasetCategory.PROGRAMMING_TECHNICAL.value: 0.05,
    GKDSDatasetCategory.MULTILINGUAL_OTHER.value: 0.02,
}

INDONESIAN_NATIONAL_TOPICS: Tuple[str, ...] = (
    "indonesian_geography_regions",
    "indonesian_history",
    "indonesian_government_institutions",
    "indonesian_laws_regulations",
    "indonesian_economy_statistics",
    "indonesian_education",
    "indonesian_science_technology",
    "indonesian_culture_languages",
    "indonesian_tourism_destinations",
    "indonesian_infrastructure_public_services",
)

UNATTRIBUTED_OR_SOCIAL_DOMAINS: set[str] = {
    "twitter.com",
    "x.com",
    "tiktok.com",
    "facebook.com",
    "fb.com",
    "instagram.com",
    "threads.net",
    "reddit.com",
}

FABRICATED_URL_MARKERS: Tuple[str, ...] = (
    "example.com",
    "example.org",
    "placeholder",
    "localhost",
    "todo",
    "fabricated",
)


def _is_valid_public_url(url: str) -> bool:
    if not url or not isinstance(url, str):
        return False
    low = url.strip().lower()
    if any(m in low for m in FABRICATED_URL_MARKERS):
        return False
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    host = parsed.netloc.split(":")[0].lower()
    if any(host == dom or host.endswith(f".{dom}") for dom in UNATTRIBUTED_OR_SOCIAL_DOMAINS):
        return False
    return True


@dataclass
class GKDSFactualQARecord:
    """Standardized GKDS Phase 2.3 schema for factual QA & reading comprehension."""

    id: str
    language: str
    question: str
    context: str
    answer: str
    source: str
    source_url: str
    license: str
    split: str = "train"
    quality_score: float = 0.0

    def validate(self) -> Tuple[bool, List[str]]:
        errors: List[str] = []
        if not self.id.strip():
            errors.append("MISSING_ID")
        if self.language not in ("id", "en", "multi", "jv", "su", "ms"):
            errors.append(f"UNSUPPORTED_LANGUAGE:{self.language}")
        if len(self.question.strip()) < 5:
            errors.append("EMPTY_OR_SHORT_QUESTION")
        if not self.answer.strip():
            errors.append("EMPTY_ANSWER")
        if not self.source.strip() or self.source.strip().lower() in ("unknown", "synthetic-unattributed"):
            errors.append("MISSING_SOURCE_PROVENANCE")
        if not _is_valid_public_url(self.source_url):
            errors.append("INVALID_OR_UNVERIFIED_SOURCE_URL")
        if not self.license.strip() or self.license.strip().upper() in ("UNKNOWN", "UNSPECIFIED"):
            errors.append("UNVERIFIED_LICENSE")
        if self.split not in ("train", "validation", "test"):
            errors.append(f"INVALID_SPLIT:{self.split}")
        if not (0.0 <= float(self.quality_score) <= 1.0):
            errors.append("INVALID_QUALITY_SCORE")
        return len(errors) == 0, errors

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GKDSIndonesianNationalRecord:
    """Verified GKDS Phase 2.7 Indonesian national knowledge record with full institutional provenance."""

    record_id: str
    topic: str
    title: str
    content: str
    original_publisher: str
    original_url: str
    publication_date: str
    retrieval_date: str
    document_version: str
    license_or_legal_basis: str
    content_hash: str = ""
    geographic_scope: str = "Indonesia"
    language: str = "id"

    def __post_init__(self) -> None:
        if not self.content_hash and self.content:
            self.content_hash = hashlib.sha256(self.content.strip().encode("utf-8")).hexdigest()

    def validate(self) -> Tuple[bool, List[str]]:
        errors: List[str] = []
        if self.topic not in INDONESIAN_NATIONAL_TOPICS:
            errors.append(f"INVALID_TOPIC:{self.topic}")
        if not self.original_publisher.strip():
            errors.append("MISSING_PUBLISHER")
        if not _is_valid_public_url(self.original_url):
            errors.append("INVALID_OR_SOCIAL_MEDIA_URL")
        if not self.publication_date.strip() or not self.retrieval_date.strip():
            errors.append("MISSING_DATES")
        if not self.document_version.strip():
            errors.append("MISSING_DOCUMENT_VERSION")
        if not self.license_or_legal_basis.strip():
            errors.append("MISSING_LICENSE_OR_LEGAL_BASIS")
        if len(self.content.strip()) < 24:
            errors.append("CONTENT_TOO_SHORT")
        expected_hash = hashlib.sha256(self.content.strip().encode("utf-8")).hexdigest()
        if self.content_hash != expected_hash:
            errors.append("CONTENT_HASH_MISMATCH")
        return len(errors) == 0, errors

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GKDSDatasetMetadata:
    """Full 15-field metadata contract for GKDS Phase 3 dataset governance."""

    dataset_name: str
    publisher: str
    original_url: str
    license: str
    license_verification_status: str  # UNREVIEWED | VERIFIED | RESTRICTED | REJECTED
    language: str
    domain_category: str
    document_count: int = 0
    token_count: int = 0
    content_hash: str = ""
    download_date: str = ""
    processing_version: str = "gkds-v2.8"
    training_eligible: bool = False
    rag_eligible: bool = False
    quality_score: float = 0.0
    state: GKDSDatasetState = GKDSDatasetState.DISCOVERED
    dataset_version: str = "1.0.0"
    intended_roles: List[str] = field(default_factory=lambda: ["rag"])
    provenance_notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["state"] = self.state.value if isinstance(self.state, GKDSDatasetState) else str(self.state)
        return d


DEFAULT_MIN_DOMAIN_THRESHOLDS: Dict[str, float] = {
    "indonesian": 0.15,
    "english": 0.10,
    "instruction": 0.05,
    "mathematics": 0.05,
    "science": 0.05,
    "programming": 0.05,
}


@dataclass
class GKDSMixtureProfile:
    """Configurable token-share profile across the 8 GKDS categories."""

    profile_name: str = "gkds-experimental-v2.8.1"
    weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_GKDS_MIXTURE_WEIGHTS))
    separate_rag_corpus: bool = True
    max_single_source_share: float = 0.40
    min_domain_thresholds: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_MIN_DOMAIN_THRESHOLDS))
    min_docs_per_domain: int = 5

    @classmethod
    def from_yaml(cls, path: str) -> "GKDSMixtureProfile":
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls(
            profile_name=str(raw.get("profile_name", "gkds-experimental-v2.8.1")),
            weights=dict(raw.get("weights") or DEFAULT_GKDS_MIXTURE_WEIGHTS),
            separate_rag_corpus=bool(raw.get("separate_rag_corpus", True)),
            max_single_source_share=float(raw.get("max_single_source_share", 0.40)),
            min_domain_thresholds=dict(raw.get("min_domain_thresholds") or DEFAULT_MIN_DOMAIN_THRESHOLDS),
            min_docs_per_domain=int(raw.get("min_docs_per_domain", 5)),
        )

    def normalized_weights(self) -> Dict[str, float]:
        pos = {k: float(v) for k, v in self.weights.items() if float(v) > 0.0}
        total = sum(pos.values())
        if total <= 0.0:
            raise ValueError("GKDSMixtureProfile weights must have positive sum.")
        return {k: round(v / total, 6) for k, v in pos.items()}

    def validate(self) -> Dict[str, Any]:
        if not (0.0 < float(self.max_single_source_share) <= 1.0):
            raise ValueError(f"max_single_source_share must be in (0, 1], got {self.max_single_source_share}")
        norm = self.normalized_weights()
        return {
            "profile_name": self.profile_name,
            "normalized_weights": norm,
            "sum": round(sum(norm.values()), 6),
            "separate_rag_corpus": self.separate_rag_corpus,
            "max_single_source_share": self.max_single_source_share,
            "min_domain_thresholds": dict(self.min_domain_thresholds),
            "min_docs_per_domain": self.min_docs_per_domain,
        }

    def evaluate_token_compliance(
        self,
        contributions: Dict[str, Any],
        sft_contributions: Optional[Dict[str, Any]] = None,
        *,
        tolerance: float = 0.12,
    ) -> Dict[str, Any]:
        """Verify actual BPE token shares against max_single_source_share, target weights, and domain thresholds."""
        by_source = contributions.get("by_source", {}) or {}
        by_cat = contributions.get("by_category", {}) or {}
        pretrain_tokens = int(contributions.get("total_tokens", 0))
        sft_tokens = int((sft_contributions or {}).get("total_tokens", 0))

        violating_sources = {
            src: info["share"]
            for src, info in by_source.items()
            if len(by_source) > 1 and float(info.get("share", 0.0)) > float(self.max_single_source_share) + 1e-6
        }

        domain_map = {
            "indonesian": "indonesian_language_knowledge",
            "english": "english_language_knowledge",
            "instruction": "instruction_conversation",
            "mathematics": "mathematics_reasoning",
            "science": "science_education",
            "programming": "programming_software_engineering",
        }
        domain_coverage: Dict[str, Dict[str, Any]] = {}
        failing_domains: List[str] = []
        for dom_key, cat_key in domain_map.items():
            c_info = by_cat.get(cat_key, {"documents": 0, "tokens": 0, "share": 0.0})
            if dom_key == "instruction" and sft_contributions:
                # Instruction coverage may come from dedicated SFT split rather than pretraining
                sft_share = round(sft_tokens / max(1, pretrain_tokens + sft_tokens), 4)
                sft_docs = int(sft_contributions.get("record_count", 0))
                actual_share = max(float(c_info.get("share", 0.0)), sft_share)
                actual_docs = max(int(c_info.get("documents", 0)), sft_docs)
            else:
                actual_share = float(c_info.get("share", 0.0))
                actual_docs = int(c_info.get("documents", 0))
            min_req = float(self.min_domain_thresholds.get(dom_key, 0.0))
            adequate = (actual_share >= min_req) and (actual_docs >= self.min_docs_per_domain)
            if not adequate:
                failing_domains.append(dom_key)
            domain_coverage[dom_key] = {
                "category": cat_key,
                "documents": actual_docs,
                "actual_share": actual_share,
                "min_required_share": min_req,
                "min_docs_required": self.min_docs_per_domain,
                "adequate": adequate,
            }

        norm = self.normalized_weights()
        target_deviations = {
            cat: round(float(by_cat.get(cat, {}).get("share", 0.0)) - target, 4)
            for cat, target in norm.items()
        }
        meets_targets = all(abs(dev) <= tolerance for cat, dev in target_deviations.items() if cat != "instruction_conversation")

        return {
            "compliant": (len(violating_sources) == 0 and len(failing_domains) == 0),
            "single_source_cap_respected": len(violating_sources) == 0,
            "max_single_source_share": self.max_single_source_share,
            "violating_sources": violating_sources,
            "pretraining_tokens": pretrain_tokens,
            "sft_tokens": sft_tokens,
            "domain_coverage": domain_coverage,
            "failing_domains": failing_domains,
            "target_deviations": target_deviations,
            "meets_target_mixture_within_tolerance": meets_targets,
        }


# Curated Phase 2 Source Catalog: tracks evaluated external candidates strictly at
# DISCOVERED / LICENSE_REVIEWED until verified local download & ingestion occur.
GKDS_EVALUATED_SOURCE_CATALOG: List[Dict[str, Any]] = [
    # 2.1 General Language & Encyclopedic / Web / Indonesian
    {"name": "wikipedia_en", "publisher": "Wikimedia Foundation", "original_url": "https://dumps.wikimedia.org/enwiki/", "license": "CC-BY-SA-4.0", "language": "en", "domain_category": "english_language_knowledge", "intended_roles": ["pretraining", "rag"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "Attribution + ShareAlike required"},
    {"name": "wikipedia_id", "publisher": "Wikimedia Foundation", "original_url": "https://dumps.wikimedia.org/idwiki/", "license": "CC-BY-SA-4.0", "language": "id", "domain_category": "indonesian_language_knowledge", "intended_roles": ["pretraining", "rag"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "Attribution + ShareAlike required"},
    {"name": "wikidata", "publisher": "Wikimedia Foundation", "original_url": "https://dumps.wikimedia.org/wikidatawiki/", "license": "CC0-1.0", "language": "multi", "domain_category": "general_high_quality_text", "intended_roles": ["rag", "factual_qa"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "Public domain CC0"},
    {"name": "wikibooks_wikisource_wikivoyage", "publisher": "Wikimedia Foundation", "original_url": "https://dumps.wikimedia.org/", "license": "CC-BY-SA-4.0", "language": "multi", "domain_category": "science_education", "intended_roles": ["pretraining", "rag"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "Attribution + ShareAlike required"},
    {"name": "fineweb_edu", "publisher": "HuggingFaceFW", "original_url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu", "license": "ODC-By-1.0", "language": "en", "domain_category": "general_high_quality_text", "intended_roles": ["pretraining"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "Must filter spam/PII/toxicity; attribution ODC-By-1.0"},
    {"name": "fineweb", "publisher": "HuggingFaceFW", "original_url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb", "license": "ODC-By-1.0", "language": "en", "domain_category": "general_high_quality_text", "intended_roles": ["pretraining"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "Requires strict quality & safety filtering"},
    {"name": "culturax_id_en", "publisher": "uonlp", "original_url": "https://huggingface.co/datasets/uonlp/CulturaX", "license": "MIXED_NEEDS_SUBSET_REVIEW", "language": "multi", "domain_category": "indonesian_language_knowledge", "intended_roles": ["pretraining"], "initial_state": "DISCOVERED", "commercial_note": "Upstream CommonCrawl/mC4 terms require manual review before APPROVED"},
    {"name": "oscar_mc4_id", "publisher": "OSCAR / AllenAI", "original_url": "https://huggingface.co/datasets/allenai/c4", "license": "ODC-By-1.0", "language": "id", "domain_category": "indonesian_language_knowledge", "intended_roles": ["pretraining"], "initial_state": "DISCOVERED", "commercial_note": "Must inspect per-subset license & aggressive spam filtering"},
    {"name": "indo4b", "publisher": "IndoNLP", "original_url": "https://huggingface.co/datasets/indolem/indo4b", "license": "REQUIRES_TERMS_VERIFICATION", "language": "id", "domain_category": "indonesian_language_knowledge", "intended_roles": ["pretraining"], "initial_state": "DISCOVERED", "commercial_note": "Subject to verified access and license review"},
    {"name": "nusax", "publisher": "IndoNLP", "original_url": "https://huggingface.co/datasets/indonesian-nlp/nusax-mt", "license": "CC-BY-SA-4.0", "language": "multi", "domain_category": "multilingual_other", "intended_roles": ["pretraining", "evaluation"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "Indonesian & regional Nusantara languages"},
    # 2.2 Instruction & Conversational
    {"name": "flan_collection", "publisher": "Google Research", "original_url": "https://github.com/google-research/FLAN", "license": "Apache-2.0", "language": "en", "domain_category": "instruction_conversation", "intended_roles": ["sft"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "Upstream task subsets carry varied licenses"},
    {"name": "openassistant_oasst", "publisher": "LAION", "original_url": "https://huggingface.co/datasets/OpenAssistant/oasst1", "license": "Apache-2.0", "language": "multi", "domain_category": "instruction_conversation", "intended_roles": ["sft"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "Verify multi-turn role sequence & filter low quality"},
    {"name": "databricks_dolly_15k", "publisher": "Databricks", "original_url": "https://huggingface.co/datasets/databricks/databricks-dolly-15k", "license": "CC-BY-SA-3.0", "language": "en", "domain_category": "instruction_conversation", "intended_roles": ["sft"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "CC-BY-SA-3.0"},
    {"name": "aya_collection", "publisher": "CohereForAI", "original_url": "https://huggingface.co/datasets/CohereForAI/aya_collection", "license": "Apache-2.0", "language": "multi", "domain_category": "instruction_conversation", "intended_roles": ["sft"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "Multilingual including Indonesian; inspect per-subset terms"},
    {"name": "openhermes_ultrachat", "publisher": "Teknium / HuggingFaceH4", "original_url": "https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k", "license": "MIT", "language": "en", "domain_category": "instruction_conversation", "intended_roles": ["sft"], "initial_state": "DISCOVERED", "commercial_note": "Screen synthetic outputs & upstream model terms"},
    # 2.3 Factual QA
    {"name": "tydiqa_xquad_mkqa_belebele", "publisher": "Google / Facebook / Apple", "original_url": "https://huggingface.co/datasets/google-research-datasets/tydiqa", "license": "Apache-2.0", "language": "multi", "domain_category": "indonesian_language_knowledge", "intended_roles": ["sft", "rag", "evaluation"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "Includes Indonesian reading comprehension; normalize to GKDS QA schema"},
    {"name": "nq_triviaqa_squad", "publisher": "Google / UW / Stanford", "original_url": "https://huggingface.co/datasets/rajpurkar/squad_v2", "license": "CC-BY-SA-4.0", "language": "en", "domain_category": "english_language_knowledge", "intended_roles": ["sft", "rag", "evaluation"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "Includes unanswerable negative examples (SQuAD v2)"},
    # 2.4 Mathematics & Reasoning
    {"name": "gsm8k_math_numinamath", "publisher": "OpenAI / Hendrycks / AI-MO", "original_url": "https://huggingface.co/datasets/openai/gsm8k", "license": "MIT", "language": "en", "domain_category": "mathematics_reasoning", "intended_roles": ["sft", "evaluation"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "Keep test splits strictly excluded from training"},
    # 2.5 Science & Education
    {"name": "nasa_pubmed_oer", "publisher": "NASA / NCBI PMC OA / OER", "original_url": "https://data.nasa.gov/", "license": "CC0-1.0", "language": "en", "domain_category": "science_education", "intended_roles": ["pretraining", "rag"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "Medical content educational-only with attribution"},
    # 2.6 CS & Programming
    {"name": "codesearchnet_stackexchange_stackv2", "publisher": "GitHub / StackExchange / BigCode", "original_url": "https://huggingface.co/datasets/code-search-net/code_search_net", "license": "MIT", "language": "multi", "domain_category": "programming_technical", "intended_roles": ["pretraining", "rag"], "initial_state": "DISCOVERED", "commercial_note": "Enforce secret/malware scrubbing & per-repo license tracking"},
    # 2.7 Indonesian National Knowledge
    {"name": "bps_datagoid_jdih_brin_bmkg_big_kemdikbud", "publisher": "BPS / Satu Data Indonesia / JDIH / BRIN / BMKG / BIG / Kemdikbud", "original_url": "https://data.go.id/", "license": "GOI_OPEN_DATA_PUBLIC_DOMAIN", "language": "id", "domain_category": "indonesian_language_knowledge", "intended_roles": ["rag", "sft"], "initial_state": "LICENSE_REVIEWED", "commercial_note": "Official government open-data & regulatory portals; keep volatile stats in RAG"},
]
