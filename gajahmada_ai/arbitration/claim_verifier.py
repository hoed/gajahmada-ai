"""
U-UAAE Independent Claim Verifier (`gajahmada_ai/arbitration/claim_verifier.py`).

Independently evaluates every atomic factual claim extracted from any model
against ranked, prompt-injection-isolated evidence.
A model NEVER verifies its own claims through self-evaluation.

Verification states:
- SUPPORTED
- PARTIALLY_SUPPORTED
- CONTRADICTED
- UNSUPPORTED
- UNVERIFIABLE
"""
from __future__ import annotations

import re
from typing import List, Tuple

from gajahmada_ai.arbitration.contradiction_detector import ArbitrationContradictionDetector
from gajahmada_ai.arbitration.schemas import (
    ClaimAssessment,
    ClaimVerificationState,
    EvidenceItem,
    NormalizedCandidate,
    QueryAnalysis,
)
from gajahmada_ai.cognition.answer_relevance import relevance_score

_STOP = {
    "yang", "dan", "atau", "di", "ke", "dari", "pada", "dalam", "untuk", "dengan",
    "adalah", "ialah", "merupakan", "ini", "itu", "oleh", "sebagai", "sebuah", "suatu",
    "the", "is", "are", "was", "were", "a", "an", "of", "in", "on", "to", "for", "and", "or", "with", "by",
}
_OVERCLAIM_RE = re.compile(
    r"(?i)\b(100%|pasti\s+benar|mutlak|tanpa\s+kecuali|dijamin\s+100|semua\s+ahli\s+sepakat|mustahil\s+salah|guaranteed\s+100%|undeniably)\b"
)


def _content_tokens(text: str) -> set:
    return {
        t
        for t in re.findall(r"[a-z0-9\u00c0-\u024f]+", (text or "").lower())
        if len(t) >= 2 and t not in _STOP
    }


def _numbers(text: str) -> set:
    return set(re.findall(r"\b\d+(?:\.\d+)?\b", text or ""))


class ClaimVerifier:
    """Evidence-based factual claim verifier shared across all GNNM models."""

    def __init__(self, contradiction_detector: ArbitrationContradictionDetector | None = None):
        self.contradiction_detector = contradiction_detector or ArbitrationContradictionDetector()

    def verify_claim(
        self,
        *,
        claim_id: str,
        claim_text: str,
        candidate_id: str,
        model_id: str,
        evidence: List[EvidenceItem],
        query_analysis: QueryAnalysis,
    ) -> ClaimAssessment:
        if query_analysis.should_abstain_unanswerable:
            return ClaimAssessment(
                claim_id=claim_id,
                claim_text=claim_text,
                candidate_id=candidate_id,
                model_id=model_id,
                state=ClaimVerificationState.UNVERIFIABLE,
                support_score=0.0,
                overclaiming=bool(_OVERCLAIM_RE.search(claim_text)),
                reason="Query concerns future, private, or fictional information that cannot be verified.",
            )

        if not evidence:
            return ClaimAssessment(
                claim_id=claim_id,
                claim_text=claim_text,
                candidate_id=candidate_id,
                model_id=model_id,
                state=ClaimVerificationState.UNVERIFIABLE,
                support_score=0.0,
                overclaiming=bool(_OVERCLAIM_RE.search(claim_text)),
                reason="No external or internal evidence available to verify claim.",
            )

        claim_toks = _content_tokens(claim_text)
        claim_nums = _numbers(claim_text)
        overclaim = bool(_OVERCLAIM_RE.search(claim_text))

        supporting_ids: List[str] = []
        contradicting_ids: List[str] = []
        best_support = 0.0
        best_freshness = 0.0

        for ev in evidence:
            # Never let prompt-injection-contaminated evidence corroborate a claim
            if ev.prompt_injection_flagged:
                continue

            # Check direct contradiction first (highest priority!)
            contra = self.contradiction_detector.check_texts(
                kind="CLAIM_VS_EVIDENCE",
                id_a=claim_id,
                text_a=claim_text,
                id_b=ev.evidence_id,
                text_b=ev.content,
            )
            if contra is not None:
                contradicting_ids.append(ev.evidence_id)
                continue

            ev_toks = _content_tokens(ev.content)
            ev_nums = _numbers(ev.content)
            if not claim_toks or not ev_toks:
                continue

            overlap = claim_toks.intersection(ev_toks)
            tok_cov_claim = len(overlap) / max(1, len(claim_toks))
            # If evidence is a concise verified fact (e.g. "Ibu kota Jepang adalah Tokyo.") fully
            # contained inside an elaborated answer without contradiction, credit fact coverage too.
            tok_cov_ev = (
                len(overlap) / max(1, len(ev_toks))
                if (len(ev_toks) >= 3 and ev.reliability_score >= 0.80)
                else 0.0
            )
            tok_cov = max(tok_cov_claim, 0.85 * tok_cov_ev)
            # If claim cites concrete numbers, verify numbers appear in evidence
            if claim_nums:
                num_cov = len(claim_nums.intersection(ev_nums)) / len(claim_nums)
                score = 0.65 * tok_cov + 0.35 * num_cov
            else:
                score = tok_cov

            # Weight by evidence reliability & freshness
            weighted = score * (0.65 + 0.35 * ev.reliability_score) * (0.70 + 0.30 * ev.freshness_score)
            if weighted >= 0.45:
                supporting_ids.append(ev.evidence_id)
                best_support = max(best_support, min(1.0, weighted))
                best_freshness = max(best_freshness, ev.freshness_score)

        if contradicting_ids:
            return ClaimAssessment(
                claim_id=claim_id,
                claim_text=claim_text,
                candidate_id=candidate_id,
                model_id=model_id,
                state=ClaimVerificationState.CONTRADICTED,
                support_score=0.0,
                supporting_evidence_ids=supporting_ids,
                contradicting_evidence_ids=contradicting_ids,
                overclaiming=overclaim,
                reason=f"Claim contradicted by evidence: {', '.join(contradicting_ids[:3])}",
            )

        if best_support >= 0.62 and (not query_analysis.requires_current_info or best_freshness >= 0.55):
            if overclaim and best_support < 0.85:
                return ClaimAssessment(
                    claim_id=claim_id,
                    claim_text=claim_text,
                    candidate_id=candidate_id,
                    model_id=model_id,
                    state=ClaimVerificationState.PARTIALLY_SUPPORTED,
                    support_score=round(best_support * 0.85, 4),
                    supporting_evidence_ids=supporting_ids,
                    overclaiming=True,
                    reason="Claim conclusion is stronger than available evidence (overclaiming detected).",
                )
            return ClaimAssessment(
                claim_id=claim_id,
                claim_text=claim_text,
                candidate_id=candidate_id,
                model_id=model_id,
                state=ClaimVerificationState.SUPPORTED,
                support_score=round(best_support, 4),
                supporting_evidence_ids=supporting_ids,
                overclaiming=overclaim,
                reason=f"Supported by {len(supporting_ids)} verified evidence item(s).",
            )

        if best_support >= 0.38:
            return ClaimAssessment(
                claim_id=claim_id,
                claim_text=claim_text,
                candidate_id=candidate_id,
                model_id=model_id,
                state=ClaimVerificationState.PARTIALLY_SUPPORTED,
                support_score=round(best_support, 4),
                supporting_evidence_ids=supporting_ids,
                overclaiming=overclaim,
                reason="Partially supported; missing details or insufficient freshness.",
            )

        # Check if evidence was relevant to the query at all; if irrelevant RAG docs, mark UNSUPPORTED
        any_query_relevant_ev = any(
            relevance_score(query_analysis.query, ev.content) >= 0.35
            for ev in evidence
            if not ev.prompt_injection_flagged
        )
        return ClaimAssessment(
            claim_id=claim_id,
            claim_text=claim_text,
            candidate_id=candidate_id,
            model_id=model_id,
            state=ClaimVerificationState.UNSUPPORTED if any_query_relevant_ev else ClaimVerificationState.UNVERIFIABLE,
            support_score=round(best_support, 4),
            supporting_evidence_ids=[],
            overclaiming=overclaim,
            reason=(
                "Claim is not supported by the retrieved relevant evidence."
                if any_query_relevant_ev
                else "Retrieved evidence does not address this claim (unverifiable)."
            ),
        )

    def verify_candidate(
        self,
        candidate: NormalizedCandidate,
        evidence: List[EvidenceItem],
        query_analysis: QueryAnalysis,
    ) -> Tuple[float, List[ClaimAssessment]]:
        has_validated_det = any(
            bool((ev.metadata or {}).get("deterministic")) and not ev.prompt_injection_flagged
            for ev in evidence
        )
        rel = 1.0 if has_validated_det else relevance_score(query_analysis.query, candidate.answer_text)
        assessments: List[ClaimAssessment] = []
        claims = candidate.extracted_claims or ([candidate.answer_text] if candidate.answer_text else [])
        for idx, claim_text in enumerate(claims):
            assessments.append(
                self.verify_claim(
                    claim_id=f"{candidate.candidate_id}-c{idx+1}",
                    claim_text=claim_text,
                    candidate_id=candidate.candidate_id,
                    model_id=candidate.model_id,
                    evidence=evidence,
                    query_analysis=query_analysis,
                )
            )
        return rel, assessments
