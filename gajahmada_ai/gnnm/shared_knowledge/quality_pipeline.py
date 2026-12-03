"""
Deterministic Data Quality, License Allowlist, Deduplication, PII & Contradiction
Pipeline for GNNM General Knowledge Corpus v1.0
(`gajahmada_ai/gnnm/shared_knowledge/quality_pipeline.py`).
"""
from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from typing import Any, Dict, List, Tuple

from gajahmada_ai.arbitration.contradiction_detector import ArbitrationContradictionDetector
from gajahmada_ai.gnnm.shared_knowledge.schema import (
    APPROVED_LICENSES,
    KNOWLEDGE_DOMAINS,
    KnowledgeSample,
    KnowledgeVerificationState,
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_PII_PATTERNS = [
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),  # email
    re.compile(r"\b(?:\+62|08)\d{8,12}\b"),  # ID phone
    re.compile(r"\b\d{16}\b"),  # 16-digit NIK / card
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b|\bghp_[A-Za-z0-9]{20,}\b"),  # tokens
]
_ID_MARKERS = {"yang", "dan", "adalah", "di", "ke", "dari", "untuk", "dengan", "pada", "apa", "siapa", "kapan", "mengapa", "bagaimana"}
_EN_MARKERS = {"the", "is", "are", "was", "were", "what", "who", "when", "why", "how", "which", "with", "from"}


def normalize_text(text: str) -> str:
    if not text:
        return ""
    s = html.unescape(str(text))
    s = _HTML_TAG_RE.sub(" ", s)
    s = unicodedata.normalize("NFKC", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def detect_language(text: str, fallback: str = "id") -> str:
    toks = set(re.findall(r"[a-z]+", (text or "").lower()))
    id_hits = len(toks.intersection(_ID_MARKERS))
    en_hits = len(toks.intersection(_EN_MARKERS))
    if en_hits > id_hits and en_hits >= 2:
        return "en"
    if id_hits > en_hits and id_hits >= 1:
        return "id"
    return fallback


def contains_pii(text: str) -> bool:
    return any(rx.search(text or "") for rx in _PII_PATTERNS)


def is_license_approved(license_str: str) -> bool:
    norm = (license_str or "").strip().upper().replace(" ", "-")
    return norm in APPROVED_LICENSES


def _content_shingles(text: str) -> set:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(toks) < 3:
        return set(toks)
    return {" ".join(toks[i : i + 3]) for i in range(len(toks) - 2)}


def jaccard_similarity(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a.intersection(b)) / max(1, len(a.union(b)))


def run_quality_pipeline(
    raw_samples: List[KnowledgeSample],
    *,
    near_dup_threshold: float = 0.88,
) -> Tuple[List[KnowledgeSample], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Deterministic cleaning, license validation, PII rejection, exact + near-duplicate
    deduplication, contradiction scan, and quality scoring.

    Returns: `(validated_samples, quarantined_records, report)`.
    """
    validated: List[KnowledgeSample] = []
    quarantined: List[Dict[str, Any]] = []
    seen_exact: set = set()
    seen_shingles: List[Tuple[str, set]] = []
    contra_det = ArbitrationContradictionDetector()

    stats = {
        "input_records": len(raw_samples),
        "accepted_records": 0,
        "quarantined_records": 0,
        "rejected_reasons": {},
        "exact_duplicates_removed": 0,
        "near_duplicates_removed": 0,
        "contradictions_flagged": 0,
    }

    def _quarantine(sample: KnowledgeSample, reason: str):
        sample.verification["status"] = KnowledgeVerificationState.QUARANTINED.value
        rec = sample.to_dict()
        rec["quarantine_reason"] = reason
        quarantined.append(rec)
        stats["quarantined_records"] += 1
        stats["rejected_reasons"][reason] = stats["rejected_reasons"].get(reason, 0) + 1

    for s in raw_samples:
        # 1. Text normalization & HTML/Unicode cleanup
        s.question = normalize_text(s.question)
        s.answer = normalize_text(s.answer)
        s.context = normalize_text(s.context)
        combined = f"{s.question} {s.answer}".strip()

        # 2. Empty / malformed / low-quality check
        if not s.sample_id or len(s.question) < 6 or len(s.answer) < 4:
            _quarantine(s, "EMPTY_OR_MALFORMED_RECORD")
            continue

        # 3. Domain validation
        if s.domain not in KNOWLEDGE_DOMAINS:
            _quarantine(s, f"INVALID_DOMAIN:{s.domain}")
            continue

        # 4. License allowlist & provenance validation
        lic = str((s.source or {}).get("license") or "REVIEW_REQUIRED")
        if not is_license_approved(lic):
            _quarantine(s, f"UNAPPROVED_LICENSE:{lic}")
            continue
        if not (s.source or {}).get("dataset"):
            _quarantine(s, "MISSING_SOURCE_PROVENANCE")
            continue

        # 5. PII filtering
        if contains_pii(combined) or contains_pii(s.context):
            _quarantine(s, "PII_OR_SECRET_DETECTED")
            continue

        # 6. Temporal metadata validation for dynamic facts
        if s.temporal_type == "dynamic" and not (s.valid_from or (s.source or {}).get("published_at") or (s.source or {}).get("retrieved_at")):
            _quarantine(s, "MISSING_TEMPORAL_METADATA")
            continue

        # 7. Synthetic data honesty guard: NEVER auto-mark synthetic as VERIFIED without supporting source
        if s.is_synthetic and s.verification.get("status") == KnowledgeVerificationState.VERIFIED.value:
            if not (s.source or {}).get("source_url"):
                s.verification["status"] = KnowledgeVerificationState.PARTIALLY_VERIFIED.value

        # 8. Language detection
        s.language = detect_language(combined, fallback=s.language or "id")

        # 9. Exact deduplication (normalized question + answer hash)
        exact_key = hashlib.sha256(f"{s.question.lower()}||{s.answer.lower()}".encode("utf-8")).hexdigest()
        if exact_key in seen_exact:
            stats["exact_duplicates_removed"] += 1
            continue
        seen_exact.add(exact_key)

        # 10. Near-duplicate detection (3-gram Jaccard)
        sh = _content_shingles(combined)
        is_near_dup = False
        for _, prev_sh in seen_shingles:
            if len(sh) >= 4 and jaccard_similarity(sh, prev_sh) >= near_dup_threshold:
                is_near_dup = True
                break
        if is_near_dup:
            stats["near_duplicates_removed"] += 1
            continue
        seen_shingles.append((s.sample_id, sh))

        # 11. Quality score computation (deterministic 0..1)
        q_score = 0.55
        if len(s.answer) >= 20:
            q_score += 0.15
        if s.context:
            q_score += 0.10
        if s.facts:
            q_score += 0.10
        if s.verification.get("status") == KnowledgeVerificationState.VERIFIED.value:
            q_score += 0.10
        s.quality_score = round(min(1.0, q_score), 4)
        validated.append(s)

    # 12. Intra-corpus contradiction scan (preserves distinct temporal validity windows;
    #     excludes genuinely DISPUTED records from validated/train splits per P0 #5!)
    by_domain: Dict[str, List[KnowledgeSample]] = {}
    for s in validated:
        by_domain.setdefault(s.domain, []).append(s)
    disputed_ids = set()
    for dom_samples in by_domain.values():
        for i in range(len(dom_samples)):
            for j in range(i + 1, min(i + 15, len(dom_samples))):
                a, b = dom_samples[i], dom_samples[j]
                # Preserve facts with different temporal windows rather than deleting
                if a.valid_from and b.valid_from and a.valid_from != b.valid_from:
                    continue
                hit = contra_det.check_texts(
                    kind="CORPUS_CONFLICT",
                    id_a=a.sample_id,
                    text_a=a.answer,
                    id_b=b.sample_id,
                    text_b=b.answer,
                )
                if hit is not None:
                    a.verification["status"] = KnowledgeVerificationState.DISPUTED.value
                    b.verification["status"] = KnowledgeVerificationState.DISPUTED.value
                    disputed_ids.add(a.sample_id)
                    disputed_ids.add(b.sample_id)
                    stats["contradictions_flagged"] += 1

    if disputed_ids:
        clean_validated: List[KnowledgeSample] = []
        for s in validated:
            if s.sample_id in disputed_ids:
                rec = s.to_dict()
                rec["quarantine_reason"] = "CONTRADICTION_DISPUTED"
                quarantined.append(rec)
                stats["quarantined_records"] += 1
                stats["rejected_reasons"]["CONTRADICTION_DISPUTED"] = (
                    stats["rejected_reasons"].get("CONTRADICTION_DISPUTED", 0) + 1
                )
            else:
                clean_validated.append(s)
        validated = clean_validated

    stats["accepted_records"] = len(validated)
    return validated, quarantined, stats
