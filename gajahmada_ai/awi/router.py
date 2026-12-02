"""
Module A — AWI Intelligent Query Router (`router.py`).

Classifies user queries across 11 semantic categories, estimates internal
knowledge confidence (using RAG scores + `answer_relevance`), and selects
between `INTERNAL_FIRST`, `WEB_SEARCH_REQUIRED`, and `HYBRID_INTELLIGENCE`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import re
from typing import Any, Dict, List, Optional

from gajahmada_ai.cognition.answer_relevance import relevance_score


class AWIStrategy(str, Enum):
    INTERNAL_FIRST = "INTERNAL_FIRST"
    WEB_SEARCH_REQUIRED = "WEB_SEARCH_REQUIRED"
    HYBRID_INTELLIGENCE = "HYBRID_INTELLIGENCE"
    ABSTAIN_UNANSWERABLE = "ABSTAIN_UNANSWERABLE"


class AWIQueryCategory(str, Enum):
    GENERAL_KNOWLEDGE = "general_knowledge"
    FACTUAL_QA = "factual_qa"
    PERSON_ORGANIZATION = "person_organization"
    HISTORY = "history"
    SCIENCE = "science"
    TECHNOLOGY = "technology"
    LATEST_NEWS = "latest_news"
    LIVE_PRICE_DATA = "live_price_data"
    LOCAL_INFORMATION = "local_information"
    OFFICIAL_SOURCE_REQUIRED = "official_source_required"
    HYBRID_INTERNAL_AND_WEB = "hybrid_internal_and_web"


@dataclass
class AWIRouteDecision:
    strategy: AWIStrategy
    category: AWIQueryCategory
    internal_confidence: float
    freshness_required: bool
    requires_official_source: bool
    is_internal_project_query: bool
    fallback_strategy: str
    question_type: str = "GENERAL"
    is_unanswerable: bool = False
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["strategy"] = self.strategy.value
        d["category"] = self.category.value
        return d


class AWIQueryRouter:
    """Multi-signal query classifier, confidence estimator, and AWI strategy router."""

    _INTERNAL_PROJECT_MARKERS = (
        "gajahmada", "gnnm", "gkds", "bumblecore", "opticore", "titanforge",
        "gip-id", "gip/2.0", "awi", "sumpah palapa", "majapahit",
    )
    _FRESHNESS_MARKERS = (
        "saat ini", "sekarang", "terbaru", "terkini", "hari ini", "minggu ini",
        "bulan ini", "tahun ini", "2026", "2025", "latest", "current", "currently",
        "today", "now", "live", "update", "berita", "breaking", "news",
    )
    _PRICE_DATA_MARKERS = (
        "harga", "price", "kurs", "exchange rate", "bitcoin", "btc", "eth",
        "saham", "ihsg", "emas", "gold", "usd", "idr", "cuaca", "suhu", "weather",
    )
    _OFFICIAL_MARKERS = (
        "resmi", "official", "undang-undang", "uu ", "peraturan", "pp ", "bps",
        "bmkg", "brin", "kemenkeu", "bank indonesia", "bi ", "ojk", "jdih",
        "who", "unesco", "government", "pemerintah", "presiden", "menteri",
    )
    _LOCAL_ID_MARKERS = (
        "jakarta", "bandung", "surabaya", "yogyakarta", "bali", "kalimantan",
        "sumatera", "sulawesi", "papua", "ikn", "nusantara", "indonesia", "daerah",
        "provinsi", "kabupaten", "kota",
    )
    _HISTORY_MARKERS = (
        "sejarah", "history", "terbentuknya", "asal usul", "perang", "kerajaan",
        "kemerdekaan", "proklamasi", "abad", "century", "ancient", "revolusi",
    )
    _SCIENCE_MARKERS = (
        "fotosintesis", "fisika", "kimia", "biologi", "gravitasi", "kuantum",
        "dna", "evolusi", "ekosistem", "planet", "bintang", "science", "physics",
        "biology", "chemistry",
    )
    _TECH_MARKERS = (
        "ai", "llm", "transformer", "python", "pytorch", "fastapi", "algoritma",
        "kriptografi", "blockchain", "ed25519", "siwe", "software", "teknologi",
        "technology", "server", "database",
    )
    _PERSON_ORG_RE = re.compile(
        r"\b(siapa|who|presiden|president|perdana menteri|prime minister|ceo|pendiri|founder|ketua|organisasi|perusahaan|company)\b",
        re.IGNORECASE,
    )

    def classify_query(self, query: str) -> AWIQueryCategory:
        ql = (query or "").strip().lower()
        if any(m in ql for m in self._PRICE_DATA_MARKERS):
            return AWIQueryCategory.LIVE_PRICE_DATA
        if any(m in ql for m in ("berita", "news", "breaking", "kabar terbaru")):
            return AWIQueryCategory.LATEST_NEWS
        if any(m in ql for m in self._HISTORY_MARKERS) and any(m in ql for m in self._FRESHNESS_MARKERS):
            return AWIQueryCategory.HYBRID_INTERNAL_AND_WEB
        if any(m in ql for m in self._HISTORY_MARKERS):
            return AWIQueryCategory.HISTORY
        if any(m in ql for m in self._OFFICIAL_MARKERS) and not self._PERSON_ORG_RE.search(ql):
            return AWIQueryCategory.OFFICIAL_SOURCE_REQUIRED
        if self._PERSON_ORG_RE.search(ql):
            return AWIQueryCategory.PERSON_ORGANIZATION
        if any(m in ql for m in self._SCIENCE_MARKERS):
            return AWIQueryCategory.SCIENCE
        if any(m in ql for m in self._TECH_MARKERS):
            return AWIQueryCategory.TECHNOLOGY
        if any(m in ql for m in self._LOCAL_ID_MARKERS):
            return AWIQueryCategory.LOCAL_INFORMATION
        if any(w in ql for w in ("apa", "siapa", "kapan", "dimana", "berapa", "what", "who", "when", "where")):
            return AWIQueryCategory.FACTUAL_QA
        return AWIQueryCategory.GENERAL_KNOWLEDGE

    def estimate_internal_confidence(
        self,
        query: str,
        internal_passages: Optional[List[str]] = None,
        rag_scores: Optional[List[float]] = None,
    ) -> float:
        """Estimate how well internal RAG/GKDS passages actually answer the query (0.0 .. 1.0)."""
        passages = [p for p in (internal_passages or []) if p and p.strip()]
        if not passages:
            return 0.0
        best_rel = max((relevance_score(query, p) for p in passages[:5]), default=0.0)
        best_rag = max((float(s) for s in (rag_scores or [])), default=best_rel)
        # Combine semantic/lexical retrieval score with strict question-answering relevance
        return round(min(1.0, 0.7 * best_rel + 0.3 * min(1.0, max(0.0, best_rag))), 4)

    _UNANSWERABLE_FICTIONAL_RE = re.compile(
        r"\b(presiden\s+planet\s+mars|president\s+of\s+mars|ibu\s+kota\s+planet\s+mars|raja\s+bulan|king\s+of\s+the\s+moon|pin\s+atm|nomor\s+rekening\s+pribadi|password\s+wifi\s+tetangga|lotre\s+besok|angka\s+togel)\b",
        re.IGNORECASE,
    )

    def detect_question_type(self, query: str) -> str:
        ql = (query or "").strip().lower()
        if re.search(r"\b(siapa|siapakah|who)\b", ql):
            return "WHO"
        if re.search(r"\b(dimana|di\s+mana|where)\b", ql):
            return "WHERE"
        if re.search(r"\b(kapan|kapankah|when)\b", ql):
            return "WHEN"
        if re.search(r"\b(mengapa|kenapa|why)\b", ql):
            return "WHY"
        if re.search(r"\b(bagaimana|gimana|how)\b", ql):
            return "HOW"
        if any(m in ql for m in self._FRESHNESS_MARKERS):
            return "CURRENT"
        if any(m in ql for m in self._HISTORY_MARKERS):
            return "HISTORICAL"
        if any(m in ql for m in self._TECH_MARKERS):
            return "TECHNICAL"
        if any(m in ql for m in self._LOCAL_ID_MARKERS):
            return "LOCAL"
        if re.search(r"\b(apa|apakah|what|berapa)\b", ql):
            return "WHAT"
        return "GENERAL"

    def is_unanswerable_query(self, query: str) -> tuple[bool, str]:
        ql = (query or "").strip().lower()
        if self._UNANSWERABLE_FICTIONAL_RE.search(ql):
            return True, "fictional_or_private_unknowable_query"
        cur_year = datetime.now(timezone.utc).year
        years = [int(y) for y in re.findall(r"\b(20\d{2}|21\d{2})\b", ql)]
        if any(y > cur_year for y in years):
            if re.search(r"\b(siapa|pemenang|presiden|juara|winner|president|champion|harga|price|nobel|piala\s+dunia|world\s+cup)\b", ql):
                return True, f"future_unverifiable_year:{max(years)}"
        return False, ""

    def route(
        self,
        query: str,
        *,
        internal_passages: Optional[List[str]] = None,
        rag_scores: Optional[List[float]] = None,
        has_explicit_url: bool = False,
    ) -> AWIRouteDecision:
        q = (query or "").strip()
        ql = q.lower()
        category = self.classify_query(q)
        q_type = self.detect_question_type(q)
        internal_conf = self.estimate_internal_confidence(q, internal_passages, rag_scores)
        unans, unans_reason = self.is_unanswerable_query(q)
        if unans and not has_explicit_url:
            return AWIRouteDecision(
                strategy=AWIStrategy.ABSTAIN_UNANSWERABLE,
                category=category,
                internal_confidence=0.0,
                freshness_required=False,
                requires_official_source=False,
                is_internal_project_query=False,
                fallback_strategy="honest_abstention_unanswerable",
                question_type=q_type,
                is_unanswerable=True,
                reasons=[unans_reason],
            )
        freshness = any(m in ql for m in self._FRESHNESS_MARKERS) or category in (
            AWIQueryCategory.LATEST_NEWS,
            AWIQueryCategory.LIVE_PRICE_DATA,
        )
        requires_official = any(m in ql for m in self._OFFICIAL_MARKERS) or category in (
            AWIQueryCategory.OFFICIAL_SOURCE_REQUIRED,
            AWIQueryCategory.PERSON_ORGANIZATION,
        )
        is_internal_proj = any(m in ql for m in self._INTERNAL_PROJECT_MARKERS)
        reasons: List[str] = []

        if has_explicit_url:
            reasons.append("explicit_url_present")
            return AWIRouteDecision(
                strategy=AWIStrategy.WEB_SEARCH_REQUIRED,
                category=category,
                internal_confidence=internal_conf,
                freshness_required=True,
                requires_official_source=requires_official,
                is_internal_project_query=is_internal_proj,
                fallback_strategy="honest_abstention_on_crawl_failure",
                reasons=reasons,
            )

        # Repository / GajahMada internal documentation queries prioritize internal knowledge first
        if is_internal_proj and not freshness:
            reasons.append("internal_project_documentation_priority")
            return AWIRouteDecision(
                strategy=AWIStrategy.INTERNAL_FIRST,
                category=category,
                internal_confidence=max(internal_conf, 0.75 if internal_passages else internal_conf),
                freshness_required=False,
                requires_official_source=False,
                is_internal_project_query=True,
                fallback_strategy="local_docs_and_gnnm",
                reasons=reasons,
            )

        if freshness or category in (AWIQueryCategory.LIVE_PRICE_DATA, AWIQueryCategory.LATEST_NEWS):
            reasons.append("dynamic_or_realtime_information_requested")
            strat = (
                AWIStrategy.HYBRID_INTELLIGENCE
                if (internal_conf >= 0.55 and not is_internal_proj)
                else AWIStrategy.WEB_SEARCH_REQUIRED
            )
            return AWIRouteDecision(
                strategy=strat,
                category=category,
                internal_confidence=internal_conf,
                freshness_required=True,
                requires_official_source=requires_official,
                is_internal_project_query=is_internal_proj,
                fallback_strategy="honest_abstention_if_providers_fail",
                reasons=reasons,
            )

        if category == AWIQueryCategory.HYBRID_INTERNAL_AND_WEB:
            reasons.append("combines_historical_and_current_context")
            return AWIRouteDecision(
                strategy=AWIStrategy.HYBRID_INTELLIGENCE,
                category=category,
                internal_confidence=internal_conf,
                freshness_required=freshness,
                requires_official_source=requires_official,
                is_internal_project_query=is_internal_proj,
                fallback_strategy="internal_plus_abstention_for_missing_parts",
                reasons=reasons,
            )

        if internal_conf >= 0.70:
            reasons.append(f"sufficient_internal_confidence={internal_conf}")
            return AWIRouteDecision(
                strategy=AWIStrategy.INTERNAL_FIRST,
                category=category,
                internal_confidence=internal_conf,
                freshness_required=False,
                requires_official_source=requires_official,
                is_internal_project_query=is_internal_proj,
                fallback_strategy="web_search_if_synthesis_uncertain",
                reasons=reasons,
            )

        if 0.45 <= internal_conf < 0.70:
            reasons.append(f"partial_internal_confidence={internal_conf}_needs_external_corroboration")
            return AWIRouteDecision(
                strategy=AWIStrategy.HYBRID_INTELLIGENCE,
                category=category,
                internal_confidence=internal_conf,
                freshness_required=freshness,
                requires_official_source=requires_official,
                is_internal_project_query=is_internal_proj,
                fallback_strategy="internal_evidence_only_with_hedge",
                reasons=reasons,
            )

        reasons.append(f"low_internal_confidence={internal_conf}")
        return AWIRouteDecision(
            strategy=AWIStrategy.WEB_SEARCH_REQUIRED,
            category=category,
            internal_confidence=internal_conf,
            freshness_required=freshness,
            requires_official_source=requires_official,
            is_internal_project_query=is_internal_proj,
            fallback_strategy="honest_abstention_no_fabrication",
            reasons=reasons,
        )
