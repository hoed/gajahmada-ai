"""
U-UAAE Final Response Builder (`gajahmada_ai/arbitration/final_response.py`).

Constructs the authorized `FinalArbitratedResponse` for ACCEPT, REVISE,
RETRIEVE_MORE, and ABSTAIN outcomes with redaction and transparent disagreement
or abstention phrasing (never fabricating consensus).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from gajahmada_ai.arbitration.arbitration_policy import PolicyDecision
from gajahmada_ai.arbitration.provenance import redact_sensitive_output, sha256_text
from gajahmada_ai.arbitration.schemas import (
    ArbitrationOutcome,
    CandidateEvaluation,
    ConfidenceDimensions,
    ContradictionRecord,
    EvidenceItem,
    FinalArbitratedResponse,
    QueryAnalysis,
)


def build_final_response(
    *,
    request_id: str,
    query_analysis: QueryAnalysis,
    decision: PolicyDecision,
    evaluations: List[CandidateEvaluation],
    evidence: List[EvidenceItem],
    contradictions: List[ContradictionRecord],
    retrieval_triggered: bool,
    retrieval_attempts: int,
    audit_notes: List[str],
    latency_ms: float,
    model_context: Optional[Dict[str, Any]] = None,
) -> FinalArbitratedResponse:
    outcome = decision.outcome
    abstained = outcome == ArbitrationOutcome.ABSTAIN
    selected_cand = decision.selected_candidate
    selected_eval = decision.selected_evaluation

    if outcome == ArbitrationOutcome.ACCEPT and selected_cand is not None:
        final_text = redact_sensitive_output(selected_cand.answer_text)
        conf = selected_eval.confidence if selected_eval else ConfidenceDimensions(0.8, 0.8, 0.8, 0.8, 0.8, 0.8)
    elif outcome == ArbitrationOutcome.REVISE:
        if decision.disagreement_detected and contradictions:
            top_c = contradictions[0]
            final_text = redact_sensitive_output(
                f"Terdapat perbedaan informasi antar sumber mengenai topik '{top_c.subject}': "
                f"(1) {top_c.text_a}; sedangkan (2) {top_c.text_b}. "
                "U-UAAE tidak membuat konsensus buatan dan menyarankan verifikasi pada sumber primer resmi."
            )
            conf = ConfidenceDimensions(
                relevance=0.75,
                factual_support=0.45,
                evidence_quality=0.60,
                source_reliability=0.60,
                completeness=0.65,
                freshness=0.70,
            )
        elif decision.synthesized_claims:
            final_text = redact_sensitive_output(" ".join(decision.synthesized_claims))
            conf = (
                selected_eval.confidence
                if selected_eval is not None
                else ConfidenceDimensions(
                    relevance=0.75,
                    factual_support=0.70,
                    evidence_quality=0.72,
                    source_reliability=0.75,
                    completeness=0.70,
                    freshness=0.75,
                )
            )
        else:
            abstained = True
            outcome = ArbitrationOutcome.ABSTAIN
            final_text = (
                "Bukti terverifikasi yang tersedia belum cukup untuk memberikan jawaban yang akurat "
                "atas pertanyaan ini tanpa berspekulasi."
            )
            conf = ConfidenceDimensions(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    else:
        abstained = True
        q_preview = redact_sensitive_output((query_analysis.query or "").strip())[:140]
        if query_analysis.should_abstain_unanswerable:
            final_text = (
                f"Saya belum menemukan bukti objektif karena pertanyaan mengenai '{q_preview}' "
                "menyangkut informasi masa depan, privat, atau tidak dapat diverifikasi, "
                "sehingga U-UAAE memilih abstain daripada berspekulasi."
            )
        elif decision.verification_status == "STALE_EVIDENCE":
            final_text = (
                f"Saya belum menemukan informasi terkini dari sumber mutakhir yang terverifikasi untuk '{q_preview}'; "
                "bukti yang ditemukan sudah usang sehingga U-UAAE memilih abstain."
            )
        else:
            final_text = (
                f"Saya belum menemukan bukti terverifikasi yang cukup untuk menjawab pertanyaan mengenai '{q_preview}' "
                "secara akurat, sehingga U-UAAE memilih abstain."
            )
        conf = (
            selected_eval.confidence
            if selected_eval is not None
            else ConfidenceDimensions(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        )

    clean_ev = [e for e in evidence if not e.prompt_injection_flagged]
    provenance: Dict[str, Any] = {
        "request_id": request_id,
        "authority": "U-UAAE/1.0",
        "policy_bypass_permitted": False,
        "answer_sha256": sha256_text(final_text),
        "selected_model_id": selected_cand.model_id if selected_cand else None,
        "selected_checkpoint_hash": selected_cand.checkpoint_hash if selected_cand else None,
        "contributing_models": list(decision.contributing_models),
        "evidence_ids": [e.evidence_id for e in clean_ev[:10]],
        "query_complexity": query_analysis.complexity.value,
        "decision_reasons": list(decision.reasons),
    }
    if model_context:
        provenance["deployment_scenario"] = model_context.get("deployment_scenario")

    return FinalArbitratedResponse(
        request_id=request_id,
        query=query_analysis.query,
        outcome=outcome,
        final_answer=final_text,
        authorized_by="U-UAAE/1.0",
        selected_candidate_id=selected_cand.candidate_id if selected_cand else None,
        selected_model_id=selected_cand.model_id if selected_cand else None,
        contributing_models=list(decision.contributing_models),
        confidence=conf,
        verification_status=decision.verification_status,
        evidence_used=clean_ev[:10],
        contradictions=contradictions,
        candidate_evaluations=evaluations,
        retrieval_triggered=retrieval_triggered,
        retrieval_attempts=retrieval_attempts,
        abstained=abstained,
        disagreement_detected=decision.disagreement_detected,
        provenance=provenance,
        audit_notes=list(audit_notes),
        latency_ms=latency_ms,
    )
