"""
U-UAAE Canonical Schemas & Enums (`gajahmada_ai/arbitration/schemas.py`).

Defines the universal data structures shared by all GNNM models
(GNNM-Tiny-01, BumbleCore-12M, BumbleCore-300M, and future models)
and every knowledge/retrieval source.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ClaimVerificationState(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNSUPPORTED = "UNSUPPORTED"
    UNVERIFIABLE = "UNVERIFIABLE"


class ArbitrationOutcome(str, Enum):
    ACCEPT = "ACCEPT"
    REVISE = "REVISE"
    RETRIEVE_MORE = "RETRIEVE_MORE"
    ABSTAIN = "ABSTAIN"


class QueryComplexity(str, Enum):
    SIMPLE = "SIMPLE"
    MODERATE = "MODERATE"
    COMPLEX = "COMPLEX"
    CURRENT_EVENT = "CURRENT_EVENT"
    TECHNICAL_RAG = "TECHNICAL_RAG"
    UNANSWERABLE = "UNANSWERABLE"


class SourceTier(str, Enum):
    PRIMARY_OFFICIAL = "PRIMARY_OFFICIAL"
    ACADEMIC = "ACADEMIC"
    TRUSTED_DATASET = "TRUSTED_DATASET"
    REPUTABLE_REPORTING = "REPUTABLE_REPORTING"
    VERIFIED_INTERNAL = "VERIFIED_INTERNAL"
    COMMUNITY_UNVERIFIED = "COMMUNITY_UNVERIFIED"


SOURCE_TIER_PRIORITY: Dict[SourceTier, float] = {
    SourceTier.PRIMARY_OFFICIAL: 1.00,
    SourceTier.ACADEMIC: 0.92,
    SourceTier.TRUSTED_DATASET: 0.88,
    SourceTier.REPUTABLE_REPORTING: 0.80,
    SourceTier.VERIFIED_INTERNAL: 0.78,
    SourceTier.COMMUNITY_UNVERIFIED: 0.45,
}


@dataclass
class QueryAnalysis:
    query: str
    complexity: QueryComplexity
    intent: str
    focus_terms: List[str] = field(default_factory=list)
    requires_current_info: bool = False
    requires_retrieval: bool = False
    should_abstain_unanswerable: bool = False
    is_multi_part: bool = False
    is_ambiguous: bool = False
    estimated_context_tokens: int = 32
    recommended_model_tier: str = "gnnm-01-12m"
    sub_queries: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    answer_type: str = "GENERAL"
    entities: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["complexity"] = self.complexity.value
        return d


@dataclass
class EvidenceItem:
    evidence_id: str
    content: str
    source_name: str
    source_tier: SourceTier = SourceTier.VERIFIED_INTERNAL
    source_url: Optional[str] = None
    published_at: Optional[str] = None
    retrieved_at: Optional[str] = None
    freshness_score: float = 0.85
    reliability_score: float = 0.80
    verification_status: str = "VERIFIED"
    prompt_injection_flagged: bool = False
    content_hash: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["source_tier"] = self.source_tier.value
        return d


@dataclass
class NormalizedCandidate:
    request_id: str
    candidate_id: str
    model_id: str
    model_version: str
    checkpoint_hash: str
    answer_text: str
    extracted_claims: List[str] = field(default_factory=list)
    evidence_references: List[str] = field(default_factory=list)
    generation_metadata: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    token_usage: Dict[str, int] = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    provenance: Dict[str, Any] = field(default_factory=dict)
    raw_output: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ClaimAssessment:
    claim_id: str
    claim_text: str
    candidate_id: str
    model_id: str
    state: ClaimVerificationState
    support_score: float
    supporting_evidence_ids: List[str] = field(default_factory=list)
    contradicting_evidence_ids: List[str] = field(default_factory=list)
    overclaiming: bool = False
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["state"] = self.state.value
        return d


@dataclass
class ContradictionRecord:
    contradiction_id: str
    kind: str  # EVIDENCE_VS_EVIDENCE | CANDIDATE_VS_CANDIDATE | CLAIM_VS_EVIDENCE
    subject: str
    item_a_id: str
    item_b_id: str
    text_a: str
    text_b: str
    severity: str = "HIGH"
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConfidenceDimensions:
    relevance: float
    factual_support: float
    evidence_quality: float
    source_reliability: float
    completeness: float
    freshness: float

    def composite(self) -> float:
        return round(
            0.24 * self.relevance
            + 0.28 * self.factual_support
            + 0.16 * self.evidence_quality
            + 0.14 * self.source_reliability
            + 0.10 * self.completeness
            + 0.08 * self.freshness,
            4,
        )

    def to_dict(self) -> Dict[str, float]:
        d = asdict(self)
        d["composite"] = self.composite()
        return d


@dataclass
class CandidateEvaluation:
    candidate_id: str
    model_id: str
    relevance_score: float
    claim_assessments: List[ClaimAssessment]
    confidence: ConfidenceDimensions
    supported_claims: int
    partially_supported_claims: int
    contradicted_claims: int
    unsupported_claims: int
    unverifiable_claims: int
    calibrated_score: float
    disqualified: bool = False
    disqualification_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "model_id": self.model_id,
            "relevance_score": round(self.relevance_score, 4),
            "supported_claims": self.supported_claims,
            "partially_supported_claims": self.partially_supported_claims,
            "contradicted_claims": self.contradicted_claims,
            "unsupported_claims": self.unsupported_claims,
            "unverifiable_claims": self.unverifiable_claims,
            "calibrated_score": round(self.calibrated_score, 4),
            "disqualified": self.disqualified,
            "disqualification_reason": self.disqualification_reason,
            "confidence": self.confidence.to_dict(),
            "claim_assessments": [c.to_dict() for c in self.claim_assessments],
        }


@dataclass
class FinalArbitratedResponse:
    request_id: str
    query: str
    outcome: ArbitrationOutcome
    final_answer: str
    authorized_by: str = "U-UAAE/1.0"
    selected_candidate_id: Optional[str] = None
    selected_model_id: Optional[str] = None
    contributing_models: List[str] = field(default_factory=list)
    confidence: ConfidenceDimensions = field(
        default_factory=lambda: ConfidenceDimensions(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    )
    verification_status: str = "UNVERIFIED"
    evidence_used: List[EvidenceItem] = field(default_factory=list)
    contradictions: List[ContradictionRecord] = field(default_factory=list)
    candidate_evaluations: List[CandidateEvaluation] = field(default_factory=list)
    retrieval_triggered: bool = False
    retrieval_attempts: int = 0
    abstained: bool = False
    disagreement_detected: bool = False
    provenance: Dict[str, Any] = field(default_factory=dict)
    audit_notes: List[str] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "query": self.query,
            "outcome": self.outcome.value,
            "final_answer": self.final_answer,
            "authorized_by": self.authorized_by,
            "selected_candidate_id": self.selected_candidate_id,
            "selected_model_id": self.selected_model_id,
            "contributing_models": list(self.contributing_models),
            "confidence": self.confidence.to_dict(),
            "verification_status": self.verification_status,
            "evidence_count": len(self.evidence_used),
            "evidence_used": [e.to_dict() for e in self.evidence_used],
            "contradictions": [c.to_dict() for c in self.contradictions],
            "candidate_evaluations": [ce.to_dict() for ce in self.candidate_evaluations],
            "retrieval_triggered": self.retrieval_triggered,
            "retrieval_attempts": self.retrieval_attempts,
            "abstained": self.abstained,
            "disagreement_detected": self.disagreement_detected,
            "provenance": dict(self.provenance),
            "audit_notes": list(self.audit_notes),
            "latency_ms": round(self.latency_ms, 2),
        }
