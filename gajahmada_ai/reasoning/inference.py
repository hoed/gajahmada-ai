from typing import Any, Dict, Optional

from gajahmada_ai.conversation.quality import assess_generation_quality
from gajahmada_ai.neural.interfaces import GenerationResult
from gajahmada_ai.reasoning.evidence import EvidenceEvaluationResult
from gajahmada_ai.reasoning.symbolic import SymbolicDeductionResult


class HybridInferenceCombiner:
    """
    Fuses results from:
    1. Symbolic Reasoner (deterministic math & logical deduction)
    2. Evidence Reasoner (retrieved knowledge records with provenance & contradiction tracking)
    3. Neural Inference Backend (when a real local model is loaded and active)
    """

    def fuse(
        self,
        objective: str,
        symbolic_res: SymbolicDeductionResult,
        evidence_res: EvidenceEvaluationResult,
        neural_res: Optional[GenerationResult],
        fallback_synthesizer: Optional[Any] = None,
        inference_mode: str = "NATIVE_WITH_KNOWLEDGE",
    ) -> Dict[str, Any]:
        if inference_mode == "NATIVE_ONLY":
            if neural_res and neural_res.neural_used:
                out_text = neural_res.text or "[EOS]"
                return {
                    "conclusion": out_text,
                    "confidence": 0.72,
                    "uncertainty": 0.28,
                    "verification_status": "UNVERIFIED",
                    "native_status": "EXECUTED",
                    "answer_origin": "native_bumblecore",
                    "native_output_accepted": True,
                    "verified_facts": [],
                    "unverified_claims": [
                        f"Native BumbleCore generation ({neural_res.model_id}): {out_text[:240]}"
                    ],
                    "inferences": [f"Generated exclusively by native model {neural_res.model_id}."],
                    "unknown_information": [],
                }
            reason = (neural_res.warning if neural_res and neural_res.warning else "Native BumbleCore weights not loaded.")
            return {
                "conclusion": (
                    f"NATIVE_MODEL_UNAVAILABLE: BumbleCore native inference is unavailable in NATIVE_ONLY mode "
                    f"({reason}). External LLM fallback is disabled."
                ),
                "confidence": 0.0,
                "uncertainty": 1.0,
                "verification_status": "UNVERIFIED",
                "native_status": "NATIVE_MODEL_UNAVAILABLE",
                "answer_origin": "unavailable",
                "native_output_accepted": None,
                "verified_facts": [],
                "unverified_claims": [],
                "inferences": [],
                "unknown_information": [f"Native BumbleCore unavailable: {reason}"],
            }

        answer_origin = "unavailable"
        verified_facts = []
        unverified_claims = []
        inferences = []
        unknowns = []

        if symbolic_res.applicable and symbolic_res.conclusion:
            verified_facts.append(symbolic_res.conclusion)
            for d in symbolic_res.derived_facts:
                inferences.append(f"Symbolic deduction: {d}")

        for ev in evidence_res.evidence_items:
            snippet = ev.content[:280] + ("..." if len(ev.content) > 280 else "")
            if ev.verification_status == "VERIFIED":
                verified_facts.append(f"[{ev.evidence_id} | src:{ev.source}] {snippet}")
            else:
                unverified_claims.append(f"[{ev.evidence_id} | unverified] {snippet}")

        # Native output is accepted as the user-facing answer only if it passes the quality gate
        # and does not emit fabricated citations absent from retrieved evidence.
        native_usable = False
        native_quality = None
        citation_audit: Optional[Dict[str, Any]] = None
        sanitized_native_text = neural_res.text if neural_res else ""
        if neural_res and neural_res.neural_used and neural_res.text:
            from gajahmada_ai.knowledge.controller import verify_citations_against_evidence

            allowed_srcs = [
                {"index": i + 1, "record_id": e.evidence_id, "source_id": e.source}
                for i, e in enumerate(evidence_res.evidence_items)
            ]
            citation_audit = verify_citations_against_evidence(neural_res.text, allowed_srcs)
            sanitized_native_text = citation_audit["sanitized_text"] if not citation_audit["clean"] else neural_res.text
            evidence_text = "\n".join(e.content for e in evidence_res.evidence_items[:3])
            native_quality = assess_generation_quality(sanitized_native_text, objective, evidence_text)
            native_usable = native_quality.usable and bool(sanitized_native_text.strip())

        if native_usable:
            # Rule: Never treat LLM-generated statements as verified facts automatically!
            if evidence_res.verification_status == "VERIFIED":
                inferences.append(f"Neural synthesis grounded on verified evidence ({neural_res.model_id}): {sanitized_native_text[:240]}")
            else:
                unverified_claims.append(f"Unverified neural generation ({neural_res.model_id}): {sanitized_native_text[:240]}")

        if not verified_facts and not symbolic_res.applicable:
            unknowns.append(f"No verified primary evidence or symbolic proof found for: '{objective[:100]}'")

        # Construct primary conclusion
        parts = []
        if symbolic_res.applicable and symbolic_res.conclusion:
            parts.append(symbolic_res.conclusion)

        deterministic_done = symbolic_res.applicable and symbolic_res.math_value is not None
        if deterministic_done:
            answer_origin = "symbolic_engine"  # exact symbolic result is the complete answer; no neural elaboration needed
        elif native_usable:
            parts.append(sanitized_native_text)
            answer_origin = "native_bumblecore"
        elif fallback_synthesizer is not None:
            context_text = "\n".join(e.content for e in evidence_res.evidence_items[:3])
            synthesized = fallback_synthesizer(objective, context=context_text)
            if synthesized:
                parts.append(synthesized)
            answer_origin = "rule_based_fallback"
        elif evidence_res.evidence_items:
            parts.append(evidence_res.evidence_items[0].content)
            answer_origin = "knowledge_evidence"
        elif not parts and fallback_synthesizer is not None:
            pass  # rule fallback intentionally returned nothing; composer reports "unavailable" honestly
        elif not parts:
            parts.append(
                f"Insufficient verified evidence in local memory to establish a verified conclusion for '{objective}'."
            )

        if evidence_res.contradictions:
            c_notes = "; ".join(
                f"Conflict between {c.record_a_id} and {c.record_b_id}: {c.reason}"
                for c in evidence_res.contradictions
            )
            parts.append(f"\n[Contradiction Alert] {c_notes}")

        # Calibrate combined confidence
        if symbolic_res.applicable and not evidence_res.contradictions:
            confidence = max(0.95, evidence_res.aggregate_confidence)
            ver_status = "VERIFIED"
        else:
            confidence = evidence_res.aggregate_confidence
            ver_status = evidence_res.verification_status

        return {
            "conclusion": "\n\n".join(parts),
            "confidence": round(confidence, 4),
            "uncertainty": round(1.0 - confidence, 4),
            "verification_status": ver_status,
            "verified_facts": verified_facts,
            "unverified_claims": unverified_claims,
            "inferences": inferences,
            "unknown_information": unknowns,
            "answer_origin": answer_origin,
            "native_output_accepted": (native_usable if native_quality is not None else None),
            "native_quality": native_quality.to_dict() if native_quality is not None else None,
        }
