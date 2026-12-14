"""
U-UAAE Universal Confidence Calibrator (`gajahmada_ai/arbitration/confidence_calibrator.py`).

Maintains 6 separate confidence dimensions:
1. Relevance confidence
2. Factual support confidence
3. Evidence quality
4. Source reliability
5. Completeness confidence
6. Freshness confidence

CRITICAL RULE:
- Never treats model-generated confidence, fluency, or parameter count as verified truth.
- Maintains model-specific calibration profiles (Tiny-01, 12M, 300M) calibrated on
  empirical support/error rates, while enforcing ONE universal arbitration threshold.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from gajahmada_ai.arbitration.schemas import (
    ClaimAssessment,
    ClaimVerificationState,
    ConfidenceDimensions,
    EvidenceItem,
    QueryAnalysis,
)


@dataclass(frozen=True)
class ModelCalibrationProfile:
    model_id: str
    # Slight empirical conservatism multiplier for unverified fluency; NEVER > 1.0
    # so a larger model can NEVER receive an artificial bonus over evidence!
    overclaim_penalty: float = 0.15
    unsupported_penalty: float = 0.25
    contradiction_penalty: float = 0.70


# Equal maximum ceiling (1.0) across ALL models: larger models NEVER get automatic priority!
DEFAULT_CALIBRATION_PROFILES: Dict[str, ModelCalibrationProfile] = {
    "gnnm-01-tiny": ModelCalibrationProfile("gnnm-01-tiny", overclaim_penalty=0.14, unsupported_penalty=0.25, contradiction_penalty=0.70),
    "gnnm-01-12m": ModelCalibrationProfile("gnnm-01-12m", overclaim_penalty=0.15, unsupported_penalty=0.25, contradiction_penalty=0.70),
    "bumblecore-300m": ModelCalibrationProfile("bumblecore-300m", overclaim_penalty=0.18, unsupported_penalty=0.26, contradiction_penalty=0.72),
    "opticore-1b": ModelCalibrationProfile("opticore-1b", overclaim_penalty=0.18, unsupported_penalty=0.26, contradiction_penalty=0.72),
}


class UniversalConfidenceCalibrator:
    """Computes independent 6-dimensional confidence scores for any candidate."""

    def __init__(self, profiles: Dict[str, ModelCalibrationProfile] | None = None):
        self.profiles = dict(DEFAULT_CALIBRATION_PROFILES)
        if profiles:
            self.profiles.update(profiles)

    def get_profile(self, model_id: str) -> ModelCalibrationProfile:
        return self.profiles.get(model_id, ModelCalibrationProfile(model_id=model_id))

    def calibrate(
        self,
        *,
        model_id: str,
        relevance: float,
        assessments: List[ClaimAssessment],
        evidence: List[EvidenceItem],
        query_analysis: QueryAnalysis,
    ) -> tuple[ConfidenceDimensions, float]:
        prof = self.get_profile(model_id)
        total = max(1, len(assessments))
        supported = sum(1 for a in assessments if a.state == ClaimVerificationState.SUPPORTED)
        partial = sum(1 for a in assessments if a.state == ClaimVerificationState.PARTIALLY_SUPPORTED)
        contradicted = sum(1 for a in assessments if a.state == ClaimVerificationState.CONTRADICTED)
        unsupported = sum(1 for a in assessments if a.state == ClaimVerificationState.UNSUPPORTED)
        overclaimed = sum(1 for a in assessments if a.overclaiming)

        # 1. Factual support derived strictly from independent claim assessments
        if assessments:
            raw_support = sum(a.support_score for a in assessments) / total
            # Explicit ratio check
            support_ratio = (supported + 0.55 * partial) / total
            factual_support = max(0.0, min(1.0, 0.5 * raw_support + 0.5 * support_ratio))
        else:
            factual_support = 0.0

        # Apply penalties for contradictions, unsupported claims, and overclaiming
        if contradicted > 0:
            factual_support = max(0.0, factual_support - prof.contradiction_penalty * (contradicted / total))
        if unsupported > 0:
            factual_support = max(0.0, factual_support - prof.unsupported_penalty * (unsupported / total))
        if overclaimed > 0:
            factual_support = max(0.0, factual_support - prof.overclaim_penalty * (overclaimed / total))

        # 2. Evidence quality & source reliability from supporting evidence only
        used_ev_ids = {eid for a in assessments for eid in a.supporting_evidence_ids}
        used_ev = [e for e in evidence if e.evidence_id in used_ev_ids and not e.prompt_injection_flagged]
        clean_ev = [e for e in evidence if not e.prompt_injection_flagged]
        ev_pool = used_ev if used_ev else clean_ev[:3]

        if ev_pool:
            source_reliability = sum(e.reliability_score for e in ev_pool) / len(ev_pool)
            freshness = sum(e.freshness_score for e in ev_pool) / len(ev_pool)
            evidence_quality = min(1.0, 0.65 * source_reliability + 0.35 * (min(len(used_ev), 3) / 3.0))
        else:
            source_reliability = 0.0
            freshness = 0.0 if query_analysis.requires_current_info else 0.3
            evidence_quality = 0.0

        # 3. Completeness (multi-part queries require multiple supported claims or high relevance)
        if query_analysis.is_multi_part:
            expected_parts = max(2, len(query_analysis.sub_queries))
            completeness = min(1.0, (supported + 0.5 * partial) / expected_parts) * max(0.4, relevance)
        else:
            completeness = min(1.0, 0.6 * relevance + 0.4 * ((supported + 0.5 * partial) / total))

        dims = ConfidenceDimensions(
            relevance=round(max(0.0, min(1.0, relevance)), 4),
            factual_support=round(max(0.0, min(1.0, factual_support)), 4),
            evidence_quality=round(max(0.0, min(1.0, evidence_quality)), 4),
            source_reliability=round(max(0.0, min(1.0, source_reliability)), 4),
            completeness=round(max(0.0, min(1.0, completeness)), 4),
            freshness=round(max(0.0, min(1.0, freshness)), 4),
        )
        calibrated = dims.composite()
        if contradicted > 0:
            calibrated = min(calibrated, 0.25)
        if query_analysis.requires_current_info and freshness < 0.50:
            calibrated = min(calibrated, 0.45)
        return dims, round(calibrated, 4)
