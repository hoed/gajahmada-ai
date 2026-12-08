"""
Universal Unified Answer Arbitration Engine (U-UAAE)
(`gajahmada_ai/arbitration/universal_engine.py`).

Fundamental Principle:
ALL MODELS CAN GENERATE ANSWERS, BUT ONLY U-UAAE CAN AUTHORIZE THE FINAL ANSWER.
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

from gajahmada_ai.arbitration.arbitration_policy import UniversalArbitrationPolicy
from gajahmada_ai.arbitration.candidate_normalizer import CandidateNormalizer
from gajahmada_ai.arbitration.claim_verifier import ClaimVerifier
from gajahmada_ai.arbitration.confidence_calibrator import UniversalConfidenceCalibrator
from gajahmada_ai.arbitration.contradiction_detector import ArbitrationContradictionDetector
from gajahmada_ai.arbitration.evidence_manager import EvidenceManager
from gajahmada_ai.arbitration.feedback import ArbitrationFeedbackStore
from gajahmada_ai.arbitration.final_response import build_final_response
from gajahmada_ai.arbitration.model_adapter import IntelligentModelRouter
from gajahmada_ai.arbitration.model_registry import UniversalModelRegistry
from gajahmada_ai.arbitration.query_analyzer import QueryAnalyzer
from gajahmada_ai.arbitration.retrieval_controller import AdaptiveRetrievalController
from gajahmada_ai.arbitration.schemas import (
    ArbitrationOutcome,
    CandidateEvaluation,
    ClaimVerificationState,
    FinalArbitratedResponse,
    NormalizedCandidate,
)


class UniversalArbitrationEngine:
    """Central answer verification and final decision authority for ALL GNNM models."""

    def __init__(
        self,
        *,
        models_dir: str = "./models",
        registry: Optional[UniversalModelRegistry] = None,
        router: Optional[IntelligentModelRouter] = None,
        retrieval_controller: Optional[AdaptiveRetrievalController] = None,
        policy: Optional[UniversalArbitrationPolicy] = None,
        calibrator: Optional[UniversalConfidenceCalibrator] = None,
        feedback_store: Optional[ArbitrationFeedbackStore] = None,
        record_feedback: bool = False,
    ):
        self.registry = registry or UniversalModelRegistry(models_dir=models_dir)
        self.router = router or IntelligentModelRouter(self.registry)
        self.query_analyzer = QueryAnalyzer()
        self.normalizer = CandidateNormalizer()
        self.evidence_manager = EvidenceManager()
        self.contradiction_detector = ArbitrationContradictionDetector()
        self.claim_verifier = ClaimVerifier(self.contradiction_detector)
        self.calibrator = calibrator or UniversalConfidenceCalibrator()
        self.policy = policy or UniversalArbitrationPolicy()
        self.retrieval_controller = retrieval_controller or AdaptiveRetrievalController(
            evidence_manager=self.evidence_manager
        )
        self.feedback_store = feedback_store
        self.record_feedback = bool(record_feedback)

    def _evaluate_candidates(
        self,
        candidates: List[NormalizedCandidate],
        evidence: List[Any],
        query_analysis: Any,
    ) -> List[CandidateEvaluation]:
        from gajahmada_ai.cognition.answer_relevance import answer_type_match_score

        evals: List[CandidateEvaluation] = []
        at = getattr(query_analysis, "answer_type", None)
        for cand in candidates:
            rel, assessments = self.claim_verifier.verify_candidate(cand, evidence, query_analysis)
            at_score = answer_type_match_score(query_analysis.query, cand.answer_text, answer_type=at)
            # P0-G: Relevance validation must consider answer type, not just keyword overlap
            eff_rel = round(rel * (0.55 + 0.45 * at_score), 4)
            dims, cal_score = self.calibrator.calibrate(
                model_id=cand.model_id,
                relevance=eff_rel,
                assessments=assessments,
                evidence=evidence,
                query_analysis=query_analysis,
            )
            sup = sum(1 for a in assessments if a.state == ClaimVerificationState.SUPPORTED)
            part = sum(1 for a in assessments if a.state == ClaimVerificationState.PARTIALLY_SUPPORTED)
            contra = sum(1 for a in assessments if a.state == ClaimVerificationState.CONTRADICTED)
            unsup = sum(1 for a in assessments if a.state == ClaimVerificationState.UNSUPPORTED)
            unver = sum(1 for a in assessments if a.state == ClaimVerificationState.UNVERIFIABLE)
            disq = contra > 0
            disq_reason = "CONTRADICTED_BY_VERIFIED_EVIDENCE" if disq else None
            evals.append(
                CandidateEvaluation(
                    candidate_id=cand.candidate_id,
                    model_id=cand.model_id,
                    relevance_score=eff_rel,
                    claim_assessments=assessments,
                    confidence=dims,
                    supported_claims=sup,
                    partially_supported_claims=part,
                    contradicted_claims=contra,
                    unsupported_claims=unsup,
                    unverifiable_claims=unver,
                    calibrated_score=cal_score,
                    disqualified=disq,
                    disqualification_reason=disq_reason,
                )
            )
        return evals

    def arbitrate(
        self,
        query: str,
        candidates: List[Any],
        evidence: List[Any],
        model_context: Optional[Dict[str, Any]] = None,
        retrieval_context: Optional[Dict[str, Any]] = None,
    ) -> FinalArbitratedResponse:
        """
        Canonical U-UAAE arbitration entry point.
        Every model, RAG, or AWI response MUST pass through this method.
        """
        t0 = time.perf_counter()
        request_id = (model_context or {}).get("request_id") or f"uaae-{uuid.uuid4().hex[:12]}"
        analysis = self.query_analyzer.analyze(query)
        norm_cands = self.normalizer.normalize_many(request_id=request_id, raw_candidates=candidates)
        norm_ev, audit_notes = self.evidence_manager.normalize_evidence(
            evidence,
            query_analysis=analysis,
            candidate_texts=[c.answer_text for c in norm_cands],
        )

        ret_ctx = dict(retrieval_context or {})
        allow_adaptive_retrieval = bool(ret_ctx.get("allow_adaptive_retrieval", True))
        max_ret_attempts = int(ret_ctx.get("max_attempts", self.retrieval_controller.max_attempts))
        retrieval_triggered = False
        retrieval_attempts = 0

        # Initial evaluation & decision
        ev_contras = self.contradiction_detector.detect_evidence_contradictions(norm_ev)
        cand_disagrees = self.contradiction_detector.detect_candidate_disagreements(norm_cands)
        evaluations = self._evaluate_candidates(norm_cands, norm_ev, analysis)

        decision = self.policy.decide(
            query_analysis=analysis,
            candidates=norm_cands,
            evaluations=evaluations,
            evidence=norm_ev,
            evidence_contradictions=ev_contras,
            candidate_disagreements=cand_disagrees,
            retrieval_exhausted=(not allow_adaptive_retrieval or max_ret_attempts <= 0),
        )

        # Adaptive retrieval loop ONLY when policy requests RETRIEVE_MORE
        while (
            decision.outcome == ArbitrationOutcome.RETRIEVE_MORE
            and allow_adaptive_retrieval
            and retrieval_attempts < max_ret_attempts
        ):
            retrieval_triggered = True
            retrieval_attempts += 1
            norm_ev, ret_notes = self.retrieval_controller.retrieve_more(
                analysis,
                norm_ev,
                attempt=retrieval_attempts,
            )
            audit_notes.extend(ret_notes)
            ev_contras = self.contradiction_detector.detect_evidence_contradictions(norm_ev)
            evaluations = self._evaluate_candidates(norm_cands, norm_ev, analysis)
            decision = self.policy.decide(
                query_analysis=analysis,
                candidates=norm_cands,
                evaluations=evaluations,
                evidence=norm_ev,
                evidence_contradictions=ev_contras,
                candidate_disagreements=cand_disagrees,
                retrieval_exhausted=(retrieval_attempts >= max_ret_attempts),
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ctx = dict(model_context or {})
        ctx.setdefault("deployment_scenario", self.registry.deployment_scenario())

        final_resp = build_final_response(
            request_id=request_id,
            query_analysis=analysis,
            decision=decision,
            evaluations=evaluations,
            evidence=norm_ev,
            contradictions=ev_contras + cand_disagrees,
            retrieval_triggered=retrieval_triggered,
            retrieval_attempts=retrieval_attempts,
            audit_notes=audit_notes,
            latency_ms=elapsed_ms,
            model_context=ctx,
        )

        if self.record_feedback and self.feedback_store is not None:
            try:
                fb_id = self.feedback_store.record_arbitration(final_resp)
                final_resp.provenance["feedback_id"] = fb_id
            except Exception as exc:
                final_resp.audit_notes.append(f"FEEDBACK_STORE_WARN:{type(exc).__name__}")

        return final_resp

    def process_query(
        self,
        query: str,
        *,
        evidence: Optional[List[Any]] = None,
        requested_model: Optional[str] = None,
        multi_model: bool = False,
        max_tokens: int = 128,
        temperature: float = 0.2,
        latency_budget_ms: Optional[float] = None,
        ram_budget_mb: Optional[int] = None,
        allow_adaptive_retrieval: bool = True,
    ) -> FinalArbitratedResponse:
        """Full end-to-end flow: Query Analysis -> Model Routing -> Normalization -> U-UAAE."""
        analysis = self.query_analyzer.analyze(query)
        init_ev = list(evidence or [])
        ev_text = "\n".join(
            (e.get("content", "") if isinstance(e, dict) else getattr(e, "content", str(e)))
            for e in init_ev[:5]
        )
        raw_cands = self.router.generate_candidates_raw(
            query,
            analysis,
            context=ev_text,
            requested_model=requested_model,
            multi_model=multi_model,
            max_tokens=max_tokens,
            temperature=temperature,
            latency_budget_ms=latency_budget_ms,
            ram_budget_mb=ram_budget_mb,
        )
        return self.arbitrate(
            query=query,
            candidates=raw_cands,
            evidence=init_ev,
            model_context={
                "requested_model": requested_model or "auto",
                "multi_model": multi_model,
                "deployment_scenario": self.registry.deployment_scenario(),
            },
            retrieval_context={"allow_adaptive_retrieval": allow_adaptive_retrieval},
        )

    def status(self) -> Dict[str, Any]:
        return {
            "engine": "U-UAAE/1.0",
            "policy_bypass_permitted": False,
            "deployment_scenario": self.registry.deployment_scenario(),
            "models": [s.to_dict() for s in self.registry.list_specs()],
            "supported_future_families": self.registry.supported_future_families(),
            "feedback": self.feedback_store.summary() if self.feedback_store else None,
        }
