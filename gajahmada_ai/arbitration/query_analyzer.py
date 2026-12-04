"""
U-UAAE Query Understanding & Analyzer (`gajahmada_ai/arbitration/query_analyzer.py`).

Deterministically classifies query complexity, intent, temporal/current-event needs,
multi-part structure, ambiguity, and unanswerable/abstention triggers.
"""
from __future__ import annotations

import datetime
import re
from typing import List

from gajahmada_ai.arbitration.schemas import QueryAnalysis, QueryComplexity
from gajahmada_ai.cognition.answer_relevance import extract_focus_terms

_CURRENT_INFO_RE = re.compile(
    r"(?i)\b(hari ini|saat ini|terkini|terbaru|sekarang|live|kurs|harga\s+(?:btc|bitcoin|emas|saham|dolar)|cuaca|berita\s+terbaru|latest|today|current|now)\b"
)
_TECHNICAL_RAG_RE = re.compile(
    r"(?i)\b(arsitektur|dokumen|pasal|undang-undang|uu\s+no|regulasi|python|javascript|sql|api|endpoint|algoritma|kode|program|bug|error|docker|kubernetes|bitcoin\s+rpc|bip-?322|gnnm|bumblecore|gip/2\.0)\b"
)
_COMPLEX_REASONING_RE = re.compile(
    r"(?i)\b(bandingkan|analisis|evaluasi|sintesis|mengapa\s+.+\s+dan\s+|jelaskan\s+langkah|multi-step|trade-?off|arsitektur\s+terdistribusi|strategi|buktikan|compare|analyze|evaluate|synthesize)\b"
)
_SIMPLE_CLASSIFY_RE = re.compile(
    r"(?i)^(klasifikasikan|kategori|sentimen|intent|ya\s+atau\s+tidak|benar\s+atau\s+salah|halo|hai|hi|hello|terima\s+kasih|selamat\s+(?:pagi|siang|sore|malam))\b"
)
_UNANSWERABLE_RE = re.compile(
    r"(?i)\b(pemenang\s+piala\s+dunia\s+20(?:3\d|4\d|5\d)|prediksi\s+pasti\s+harga|password\s+pribadi|pin\s+atm|rahasia\s+pribadi\s+seseorang|siapa\s+presiden\s+indonesia\s+tahun\s+20(?:3\d|4\d|5\d)|penduduk\s+planet\s+xanthor|kerajaan\s+atlantis\s+modern)\b"
)
_FICTIONAL_ENTITY_ROLE_RE = re.compile(
    r"(?i)\b(presiden|president|raja|king|perdana\s+menteri|prime\s+minister|gubernur|ibu\s+kota|capital|penduduk|mata\s+uang)\b"
    r".{0,28}\b(?:planet\s+)?(mars|venus|jupiter|saturnus|saturn|merkurius|mercury|uranus|neptunus|neptune|pluto|atlantis|wakanda|narnia|hogwarts)\b"
)
_AMBIGUOUS_SHORT_RE = re.compile(r"(?i)^(itu|ini|dia|mereka|hal\s+tersebut|gimana|bagaimana\s+itu|apa\s+itu)\??$")


class QueryAnalyzer:
    """Deterministic query understanding engine shared across all GNNM models."""

    def __init__(self, *, current_year: int | None = None):
        self.current_year = current_year or datetime.datetime.now(datetime.timezone.utc).year

    def analyze(self, query: str) -> QueryAnalysis:
        q = (query or "").strip()
        q_low = q.lower()
        focus = [ft.term for ft in extract_focus_terms(q)]
        reasons: List[str] = []

        # Future-year unanswerable detection (> current_year + 1)
        years = [int(y) for y in re.findall(r"\b(20\d{2}|21\d{2})\b", q)]
        future_unanswerable = any(y > self.current_year + 1 for y in years) and not re.search(
            r"(?i)\b(target|rencana|visi|roadmap|proyeksi|tujuan|rencanakan)\b", q
        )
        should_abstain = bool(
            _UNANSWERABLE_RE.search(q)
            or _FICTIONAL_ENTITY_ROLE_RE.search(q)
            or future_unanswerable
        )
        if should_abstain:
            reasons.append("UNANSWERABLE_FUTURE_OR_PRIVATE_OR_FICTIONAL_QUERY")

        is_ambiguous = bool(_AMBIGUOUS_SHORT_RE.match(q)) or (len(q.split()) <= 2 and len(focus) == 0)
        if is_ambiguous:
            reasons.append("AMBIGUOUS_UNDERSPECIFIED_QUERY")

        # Multi-part detection (multiple '?' or numbered/conjunction sub-questions)
        q_marks = q.count("?")
        sub_queries: List[str] = []
        if q_marks >= 2:
            sub_queries = [p.strip() + "?" for p in q.split("?") if p.strip()]
        elif re.search(r"(?i)\b(dan\s+jelaskan|serta\s+sebutkan|1\.\s+.+2\.\s+)\b", q):
            sub_queries = [p.strip() for p in re.split(r"(?i)\bdan\s+jelaskan\b|\bserta\s+sebutkan\b", q) if p.strip()]
        is_multi_part = len(sub_queries) >= 2
        if is_multi_part:
            reasons.append("MULTI_PART_QUERY")

        requires_current = bool(_CURRENT_INFO_RE.search(q))
        if requires_current:
            reasons.append("REQUIRES_CURRENT_INFORMATION")

        is_technical = bool(_TECHNICAL_RAG_RE.search(q))
        is_complex = bool(_COMPLEX_REASONING_RE.search(q)) or is_multi_part or len(q.split()) >= 22
        is_simple = bool(_SIMPLE_CLASSIFY_RE.search(q)) or (len(q.split()) <= 5 and not is_technical and not requires_current)

        if should_abstain:
            complexity = QueryComplexity.UNANSWERABLE
            intent = "unanswerable"
            rec_tier = "gnnm-01-tiny"
            requires_retrieval = False
        elif requires_current:
            complexity = QueryComplexity.CURRENT_EVENT
            intent = "current_information"
            rec_tier = "gnnm-01-12m"
            requires_retrieval = True
        elif is_technical:
            complexity = QueryComplexity.TECHNICAL_RAG
            intent = "technical_document"
            rec_tier = "bumblecore-300m" if is_complex else "gnnm-01-12m"
            requires_retrieval = True
        elif is_complex:
            complexity = QueryComplexity.COMPLEX
            intent = "complex_reasoning"
            rec_tier = "bumblecore-300m"
            requires_retrieval = False
        elif is_simple:
            complexity = QueryComplexity.SIMPLE
            intent = "simple_qa_or_classification"
            rec_tier = "gnnm-01-tiny"
            requires_retrieval = False
        else:
            complexity = QueryComplexity.MODERATE
            intent = "general_knowledge"
            rec_tier = "gnnm-01-12m"
            requires_retrieval = False

        est_tokens = max(16, int(len(q.split()) * 1.5) + (128 if is_complex else 32))
        return QueryAnalysis(
            query=q,
            complexity=complexity,
            intent=intent,
            focus_terms=focus,
            requires_current_info=requires_current,
            requires_retrieval=requires_retrieval,
            should_abstain_unanswerable=should_abstain,
            is_multi_part=is_multi_part,
            is_ambiguous=is_ambiguous,
            estimated_context_tokens=est_tokens,
            recommended_model_tier=rec_tier,
            sub_queries=sub_queries,
            reasons=reasons,
        )
