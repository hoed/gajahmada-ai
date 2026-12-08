"""
U-UAAE Evidence Manager (`gajahmada_ai/arbitration/evidence_manager.py`).

Normalizes, deduplicates, ranks, validates freshness/provenance, and isolates
untrusted web/RAG evidence against prompt injection.
Prioritizes: Primary/Official > Academic > Trusted Dataset > Reputable Reporting
> Verified Internal > Community/Unverified.
"""
from __future__ import annotations

import datetime
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from gajahmada_ai.arbitration.provenance import (
    detect_and_strip_prompt_injection,
    redact_sensitive_output,
    sha256_text,
)
from gajahmada_ai.arbitration.schemas import (
    EvidenceItem,
    QueryAnalysis,
    SOURCE_TIER_PRIORITY,
    SourceTier,
)
from gajahmada_ai.cognition.answer_relevance import relevance_score

_OFFICIAL_DOMAINS = (".go.id", ".gov", ".gov.uk", ".mil", "bi.go.id", "bps.go.id", "ojk.go.id", "kemenkeu.go.id", "who.int", "un.org")
_ACADEMIC_DOMAINS = (".ac.id", ".edu", "arxiv.org", "doi.org", "nature.com", "sciencedirect.com", "ieee.org", "acm.org")
_REPUTABLE_NEWS_DOMAINS = (
    "reuters.com", "apnews.com", "bbc.com", "kompas.com", "tempo.co", "antaranews.com",
    "cnbcindonesia.com", "wikipedia.org", "britannica.com",
)
_SELF_GENERATED_SOURCE_TYPES = frozenset({
    "generated_answer",
    "model_output",
    "rule_based_fallback",
    "rule_knowledge",
    "cognitive_pipeline",
    "candidate_self",
})


def classify_source_tier(
    source_name: str = "",
    source_url: Optional[str] = None,
    source_type: str = "",
    verification_status: str = "",
) -> SourceTier:
    st_low = (source_type or "").lower()
    sn_low = (source_name or "").lower()
    host = ""
    if source_url:
        try:
            host = (urlparse(source_url).hostname or "").lower()
        except Exception:
            host = ""

    if st_low in _SELF_GENERATED_SOURCE_TYPES:
        return SourceTier.COMMUNITY_UNVERIFIED
    if any(host.endswith(d) or d in host for d in _OFFICIAL_DOMAINS) or st_low in ("official", "government", "primary", "primary_official"):
        return SourceTier.PRIMARY_OFFICIAL
    if any(host.endswith(d) or d in host for d in _ACADEMIC_DOMAINS) or st_low in ("academic", "journal", "paper"):
        return SourceTier.ACADEMIC
    if st_low in ("trusted_dataset", "dataset", "gkds", "world_facts"):
        return SourceTier.TRUSTED_DATASET
    if any(d in host for d in _REPUTABLE_NEWS_DOMAINS) or st_low in ("news", "reputable_reporting"):
        return SourceTier.REPUTABLE_REPORTING
    if st_low in ("internal", "verified_internal", "sovereign_core_corpus", "rag", "knowledge_graph", "memory"):
        return SourceTier.VERIFIED_INTERNAL
    return SourceTier.COMMUNITY_UNVERIFIED


def compute_freshness_score(
    published_at: Optional[str],
    *,
    requires_current_info: bool,
    current_year: Optional[int] = None,
) -> float:
    """Score temporal freshness (0..1); outdated sources are heavily penalized for current-event queries."""
    cy = current_year or datetime.datetime.now(datetime.timezone.utc).year
    if not published_at:
        return 0.45 if requires_current_info else 0.85
    m = re.search(r"\b(19\d{2}|20\d{2})\b", str(published_at))
    if not m:
        return 0.50 if requires_current_info else 0.85
    yr = int(m.group(1))
    age_years = max(0, cy - yr)
    if not requires_current_info:
        return max(0.70, 1.0 - 0.02 * age_years)
    # Current-event query: strongly penalize stale sources (>1 year old)
    if age_years == 0:
        return 1.0
    if age_years == 1:
        return 0.65
    if age_years == 2:
        return 0.35
    return 0.15


_SELF_GENERATED_SOURCE_TYPES = frozenset({
    "generated_answer",
    "model_output",
    "rule_based_fallback",
    "rule_knowledge",
    "cognitive_pipeline",
    "candidate_self",
})


_INDEPENDENT_PROVENANCE_TYPES = frozenset({
    "official", "government", "primary", "primary_official", "academic", "journal", "paper",
    "trusted_dataset", "dataset", "gkds", "world_facts", "news", "reputable_reporting",
    "sovereign_core_corpus", "rag", "knowledge_graph", "verified_internal",
})


class EvidenceManager:
    """Normalizes, deduplicates, isolates, and ranks evidence from all internal & external sources."""

    def normalize_evidence(
        self,
        raw_evidence: List[Any],
        *,
        query_analysis: Optional[QueryAnalysis] = None,
        candidate_texts: Optional[List[str]] = None,
    ) -> Tuple[List[EvidenceItem], List[str]]:
        """
        Convert raw evidence dicts / `EvidenceItem` objects into deduplicated,
        prompt-injection-isolated, tier-ranked `EvidenceItem` records.
        Strictly rejects generated answers attempting self-verification (P0-C).
        """
        requires_current = bool(query_analysis.requires_current_info) if query_analysis else False
        query_text = query_analysis.query if query_analysis else ""
        cand_hashes = {
            sha256_text(re.sub(r"\s+", " ", str(ct).strip().lower()))
            for ct in (candidate_texts or [])
            if ct and str(ct).strip()
        }
        items: List[EvidenceItem] = []
        seen_hashes = set()
        notes: List[str] = []

        for idx, raw in enumerate(raw_evidence or []):
            if isinstance(raw, dict):
                raw_st = str(raw.get("source_type") or "").strip().lower()
                if raw.get("is_generated_answer") is True or raw_st in _SELF_GENERATED_SOURCE_TYPES:
                    notes.append(f"SELF_VERIFICATION_REJECTED:ev-{idx}")
                    continue
                raw_txt = str(raw.get("content") or raw.get("excerpt") or raw.get("snippet") or "").strip()
                raw_url = str(raw.get("source_url") or raw.get("url") or "").strip()
                has_independent_prov = bool(raw_url) or raw_st in _INDEPENDENT_PROVENANCE_TYPES or bool(raw.get("corpus_id"))
                if cand_hashes and raw_txt and not has_independent_prov:
                    if sha256_text(re.sub(r"\s+", " ", raw_txt.lower())) in cand_hashes:
                        notes.append(f"SELF_VERIFICATION_CONTENT_MATCH_REJECTED:ev-{idx}")
                        continue
            elif isinstance(raw, EvidenceItem):
                raw_st = str(getattr(raw, "source_type", "") or "").strip().lower()
                if raw_st in _SELF_GENERATED_SOURCE_TYPES:
                    notes.append(f"SELF_VERIFICATION_REJECTED:{raw.evidence_id}")
                    continue
            if isinstance(raw, EvidenceItem):
                cleaned_content, inj = detect_and_strip_prompt_injection(redact_sensitive_output(raw.content))
                if inj:
                    notes.append(f"PROMPT_INJECTION_ISOLATED:{raw.evidence_id}")
                chash = raw.content_hash or sha256_text(cleaned_content)
                if not cleaned_content or chash in seen_hashes:
                    continue
                seen_hashes.add(chash)
                fresh = compute_freshness_score(raw.published_at, requires_current_info=requires_current)
                rel = SOURCE_TIER_PRIORITY.get(raw.source_tier, 0.5)
                items.append(
                    EvidenceItem(
                        evidence_id=raw.evidence_id,
                        content=cleaned_content,
                        source_name=raw.source_name,
                        source_tier=raw.source_tier,
                        source_url=raw.source_url,
                        published_at=raw.published_at,
                        retrieved_at=raw.retrieved_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        freshness_score=min(raw.freshness_score, fresh) if raw.published_at else fresh,
                        reliability_score=rel,
                        verification_status=raw.verification_status,
                        prompt_injection_flagged=raw.prompt_injection_flagged or inj,
                        content_hash=chash,
                        metadata=dict(raw.metadata),
                    )
                )
                continue

            if isinstance(raw, dict):
                text = str(raw.get("content") or raw.get("text") or raw.get("snippet") or raw.get("extract") or "").strip()
                if not text:
                    continue
                cleaned_content, inj = detect_and_strip_prompt_injection(redact_sensitive_output(text))
                if not cleaned_content:
                    continue
                chash = sha256_text(cleaned_content)
                if chash in seen_hashes:
                    continue
                seen_hashes.add(chash)
                ev_id = str(raw.get("evidence_id") or raw.get("id") or f"ev-{idx+1}-{chash[:8]}")
                if inj:
                    notes.append(f"PROMPT_INJECTION_ISOLATED:{ev_id}")

                src_name = str(raw.get("source_name") or raw.get("source") or raw.get("title") or raw.get("domain") or "internal")
                src_url = raw.get("source_url") or raw.get("canonical_url") or raw.get("url")
                pub_at = raw.get("published_at") or raw.get("publication_date") or raw.get("timestamp")
                v_status = str(raw.get("verification_status") or "UNVERIFIED")
                tier = classify_source_tier(
                    source_name=src_name,
                    source_url=str(src_url) if src_url else None,
                    source_type=str(raw.get("source_type") or raw.get("kind") or ""),
                    verification_status=v_status,
                )
                fresh = compute_freshness_score(pub_at, requires_current_info=requires_current)
                rel = SOURCE_TIER_PRIORITY.get(tier, 0.5)
                if inj:
                    # Heavily downgrade reliability of prompt-injection-contaminated pages
                    rel = min(rel, 0.25)

                merged_meta = {k: v for k, v in raw.items() if k not in ("content", "text", "snippet", "extract", "metadata")}
                if isinstance(raw.get("metadata"), dict):
                    merged_meta.update(raw["metadata"])
                items.append(
                    EvidenceItem(
                        evidence_id=ev_id,
                        content=cleaned_content,
                        source_name=src_name,
                        source_tier=tier,
                        source_url=str(src_url) if src_url else None,
                        published_at=str(pub_at) if pub_at else None,
                        retrieved_at=str(raw.get("retrieved_at") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                        freshness_score=fresh,
                        reliability_score=rel,
                        verification_status=v_status,
                        prompt_injection_flagged=inj,
                        content_hash=chash,
                        metadata=merged_meta,
                    )
                )
            elif isinstance(raw, str) and raw.strip():
                cleaned_content, inj = detect_and_strip_prompt_injection(redact_sensitive_output(raw.strip()))
                chash = sha256_text(cleaned_content)
                if not cleaned_content or chash in seen_hashes:
                    continue
                seen_hashes.add(chash)
                items.append(
                    EvidenceItem(
                        evidence_id=f"ev-{idx+1}-{chash[:8]}",
                        content=cleaned_content,
                        source_name="internal_passage",
                        source_tier=SourceTier.VERIFIED_INTERNAL,
                        freshness_score=0.45 if requires_current else 0.85,
                        reliability_score=0.25 if inj else SOURCE_TIER_PRIORITY[SourceTier.VERIFIED_INTERNAL],
                        verification_status="VERIFIED" if not inj else "DISPUTED",
                        prompt_injection_flagged=inj,
                        content_hash=chash,
                    )
                )

        # Rank evidence by (query relevance, source tier reliability, freshness)
        def _rank_key(ev: EvidenceItem) -> float:
            q_rel = relevance_score(query_text, ev.content) if query_text else 0.5
            inj_pen = 0.5 if ev.prompt_injection_flagged else 1.0
            return (0.45 * q_rel + 0.35 * ev.reliability_score + 0.20 * ev.freshness_score) * inj_pen

        items.sort(key=_rank_key, reverse=True)
        return items, notes
