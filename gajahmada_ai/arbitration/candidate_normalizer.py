"""
U-UAAE Candidate Normalizer (`gajahmada_ai/arbitration/candidate_normalizer.py`).

Normalizes raw responses from any GNNM model (Tiny-01, 12M, 300M, future models),
RAG, Symbolic Reasoner, or AWI into `NormalizedCandidate` with atomic claim extraction,
provenance, and original raw output preserved for auditing.
"""
from __future__ import annotations

import re
import uuid
from typing import Any, Dict, List, Optional

from gajahmada_ai.arbitration.provenance import (
    build_provenance_record,
    redact_sensitive_output,
    sha256_text,
)
from gajahmada_ai.arbitration.schemas import NormalizedCandidate

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_BOILERPLATE_PREFIXES = (
    "berdasarkan",
    "menurut",
    "catatan:",
    "referensi:",
    "sumber:",
    "---",
    "📚",
)


def extract_atomic_claims(text: str, max_claims: int = 12) -> List[str]:
    """Deterministically split an answer into verifiable atomic factual claims."""
    if not text or not text.strip():
        return []
    # Strip reference / provenance footers before claim extraction so citation metadata is not treated as unsupported factual claims
    body = re.split(
        r"\n?---\s*\n?📚|\n\nSumber:\s*\n|\n\nDiperiksa pada:\s*|\n\nCatatan perbedaan sumber:\s*",
        text,
        maxsplit=1,
    )[0]
    from gajahmada_ai.cognition.answer_relevance import split_clean_sentences

    raw_parts: List[str] = []
    for line in body.strip().splitlines():
        if line.strip():
            # Protect numbered list markers like "3. B.J. Habibie" from splitting after "3."
            protected = re.sub(r"^(\s*\d+)\.\s+", lambda m: m.group(1) + "\x01 ", line.strip())
            for seg in split_clean_sentences(protected):
                raw_parts.append(seg.replace("\x01", "."))
    claims: List[str] = []
    seen = set()
    for part in raw_parts:
        clean = re.sub(r"^[\-\*\u2022\d.)\s]+", "", part).strip()
        clean = re.sub(r"[*_`#]", "", clean).strip()
        if len(clean) < 12:
            continue
        low = clean.lower()
        if any(
            low.startswith(p)
            for p in (
                "---",
                "📚",
                "referensi:",
                "sumber:",
                "diperiksa pada:",
                "catatan perbedaan sumber:",
            )
        ):
            continue
        # Skip pure markdown link citation lines like "[Title](https://...) (domain · Tier)"
        if re.match(r"^\[[^\]]+\]\(https?://[^\s)]+\)", clean):
            continue
        if low.startswith("konteks internal:"):
            clean = clean[len("konteks internal:") :].strip()
            low = clean.lower()
            if len(clean) < 12:
                continue
        if clean.endswith("?"):
            continue
        if low in seen:
            continue
        seen.add(low)
        claims.append(clean)
        if len(claims) >= max_claims:
            break
    if not claims and len(body.strip()) >= 4:
        claims.append(re.sub(r"[*_`#]", "", body.strip()))
    return claims


class CandidateNormalizer:
    """Normalizes heterogeneous candidate dicts/outputs into `NormalizedCandidate`."""

    def normalize(
        self,
        *,
        request_id: str,
        model_id: str,
        answer_text: str,
        model_version: str = "2.8.4",
        checkpoint_hash: str = "no-checkpoint",
        evidence_references: Optional[List[str]] = None,
        generation_metadata: Optional[Dict[str, Any]] = None,
        latency_ms: float = 0.0,
        token_usage: Optional[Dict[str, int]] = None,
        source_type: str = "native_model",
        candidate_id: Optional[str] = None,
    ) -> NormalizedCandidate:
        raw_output = str(answer_text or "")
        safe_text = redact_sensitive_output(raw_output).strip()
        claims = extract_atomic_claims(safe_text)
        cid = candidate_id or f"cand-{uuid.uuid4().hex[:10]}"
        toks = token_usage or {
            "prompt_tokens": 0,
            "completion_tokens": len(safe_text.split()),
            "total_tokens": len(safe_text.split()),
        }
        prov = build_provenance_record(
            request_id=request_id,
            model_id=model_id,
            model_version=model_version,
            checkpoint_hash=checkpoint_hash,
            source_type=source_type,
            extra={"answer_sha256": sha256_text(safe_text)},
        )
        return NormalizedCandidate(
            request_id=request_id,
            candidate_id=cid,
            model_id=model_id,
            model_version=model_version,
            checkpoint_hash=checkpoint_hash,
            answer_text=safe_text,
            extracted_claims=claims,
            evidence_references=list(evidence_references or []),
            generation_metadata=dict(generation_metadata or {}),
            latency_ms=float(latency_ms or 0.0),
            token_usage=dict(toks),
            provenance=prov,
            raw_output=raw_output,
        )

    def normalize_many(
        self,
        *,
        request_id: str,
        raw_candidates: List[Any],
    ) -> List[NormalizedCandidate]:
        out: List[NormalizedCandidate] = []
        for item in raw_candidates or []:
            if isinstance(item, NormalizedCandidate):
                out.append(item)
                continue
            if isinstance(item, dict):
                if item.get("ok") is False and not (item.get("text") or item.get("answer_text")):
                    continue
                txt = item.get("answer_text") if item.get("answer_text") is not None else item.get("text", "")
                if not str(txt).strip():
                    continue
                out.append(
                    self.normalize(
                        request_id=request_id,
                        model_id=str(item.get("model_id") or "unknown-model"),
                        answer_text=str(txt),
                        model_version=str(item.get("model_version") or "2.8.4"),
                        checkpoint_hash=str(item.get("checkpoint_hash") or "no-checkpoint"),
                        evidence_references=list(item.get("evidence_references") or []),
                        generation_metadata=dict(item.get("generation_metadata") or {}),
                        latency_ms=float(item.get("latency_ms") or 0.0),
                        token_usage=item.get("token_usage"),
                        source_type=str(item.get("source_type") or "native_model"),
                        candidate_id=item.get("candidate_id"),
                    )
                )
        return out
