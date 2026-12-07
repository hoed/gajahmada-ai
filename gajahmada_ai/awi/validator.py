"""
Module E — AWI Source Validation & Multi-Source Corroboration (`validator.py`).

Classifies sources (Official, Academic, Government, Established News, Community, Unknown),
assigns credibility & relevance scores, detects cross-source conflicts, and distinguishes
VERIFIED_FACT, SINGLE_SOURCE_CLAIM, CONFLICTING_EVIDENCE, and UNVERIFIED.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from gajahmada_ai.cognition.answer_relevance import detect_query_language, relevance_score


class SourceTier:
    OFFICIAL = "Official"
    ACADEMIC = "Academic"
    GOVERNMENT = "Government"
    ESTABLISHED_NEWS = "Established News"
    COMMUNITY = "Community"
    UNKNOWN = "Unknown"


_GOV_SUFFIXES = (".go.id", ".gov", ".gov.uk", ".gov.au", ".mil", ".europa.eu")
_ACADEMIC_SUFFIXES = (".edu", ".ac.id", ".ac.uk", "arxiv.org", "scholar.google.com", "nature.com", "ieee.org", "acm.org")
_OFFICIAL_DOMAINS = ("who.int", "un.org", "worldbank.org", "imf.org", "kremlin.ru", "whitehouse.gov", "indonesia.go.id", "bps.go.id", "bmkg.go.id", "brin.go.id", "bi.go.id", "python.org", "pytorch.org")
_ESTABLISHED_NEWS = ("reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "kompas.com", "antaranews.com", "tempo.co", "cnnindonesia.com", "cnbc.com", "bloomberg.com", "nytimes.com")
_COMMUNITY_DOMAINS = ("wikipedia.org", "wikidata.org", "stackoverflow.com", "github.com", "reddit.com", "medium.com", "quora.com")


@dataclass
class ValidatedSource:
    source_url: str
    canonical_url: str
    domain: str
    title: str
    publisher: str
    publication_date: Optional[str]
    retrieved_at: str
    language: str
    content_hash: str
    source_type: str
    relevance_score: float
    credibility_score: float
    verification_status: str
    excerpt: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def classify_source_tier(domain: str) -> tuple[str, float]:
    d = (domain or "").strip().lower()
    if any(d == od or d.endswith("." + od) for od in _OFFICIAL_DOMAINS):
        return SourceTier.OFFICIAL, 0.92
    if any(d.endswith(suf) for suf in _GOV_SUFFIXES):
        return SourceTier.GOVERNMENT, 0.90
    if any(d == suf or d.endswith(suf) for suf in _ACADEMIC_SUFFIXES):
        return SourceTier.ACADEMIC, 0.88
    if any(d == nd or d.endswith("." + nd) for nd in _ESTABLISHED_NEWS):
        return SourceTier.ESTABLISHED_NEWS, 0.80
    if any(d == cd or d.endswith("." + cd) for cd in _COMMUNITY_DOMAINS):
        return SourceTier.COMMUNITY, 0.65
    return SourceTier.UNKNOWN, 0.40


class AWISourceValidator:
    """Validates crawled/search sources, scores relevance & credibility, and checks corroboration."""

    def validate_source(self, query: str, raw: Dict[str, Any]) -> ValidatedSource:
        src_url = str(raw.get("source_url") or raw.get("url") or "").strip()
        final_url = str(raw.get("final_url") or src_url).strip()
        canonical_url = str(raw.get("canonical_url") or final_url).strip()
        domain = str(raw.get("domain") or (urlparse(final_url).hostname or "")).lower()
        title = str(raw.get("title") or domain).strip()
        content = str(raw.get("content") or raw.get("snippet") or "").strip()
        publisher = str(raw.get("publisher") or "").strip() or None
        pub_date = raw.get("publication_date") or raw.get("published_at") or None
        retrieved_at = str(raw.get("retrieved_at") or datetime.now(timezone.utc).isoformat())
        language = str(raw.get("language") or "unknown")
        c_hash = str(raw.get("content_hash") or hashlib.sha256(content.encode("utf-8")).hexdigest())

        tier, cred = classify_source_tier(domain)
        rel = round(relevance_score(query, f"{title}\n{content}"), 4) if content else 0.0

        if rel >= 0.50 and cred >= 0.60:
            v_status = "VALIDATED_SOURCE"
        elif rel >= 0.45 and cred >= 0.40:
            v_status = "LOW_AUTHORITY_SOURCE"
        else:
            v_status = "REJECTED_LOW_RELEVANCE"

        return ValidatedSource(
            source_url=src_url,
            canonical_url=canonical_url,
            domain=domain,
            title=title,
            publisher=publisher or domain or "Unknown",
            publication_date=str(pub_date) if pub_date else None,
            retrieved_at=retrieved_at,
            language=language,
            content_hash=c_hash,
            source_type=tier,
            relevance_score=rel,
            credibility_score=cred,
            verification_status=v_status,
            excerpt=content[:600],
        )

    _QUANTITATIVE_QUERY_RE = re.compile(
        r"(?i)\b(?:"
        r"berapa|harga|kurs|jumlah|kapasitas|luas|tinggi|berat|massa|jarak|populasi|penduduk|"
        r"suhu|temperatur|persen|persentase|biaya|tarif|gaji|umur|usia|kapan|tahun\s+berapa|tanggal\s+berapa|"
        r"how\s+many|how\s+much|price|capacity|population|distance|height|area|temperature|when|what\s+year"
        r")\b"
    )
    _ID_TEXT_RE = re.compile(
        r"(?i)\b(?:adalah|merupakan|ialah|yang|dan|dari|seorang|sebuah|untuk|dengan|pada|lahir|asal)\b"
    )

    @classmethod
    def _detect_numeric_or_polarity_conflict(
        cls,
        sources: List[ValidatedSource],
        query: str = "",
    ) -> Optional[str]:
        if len(sources) < 2:
            return None

        # 1. Check genuine semantic / attribute / numeric contradiction across independent domains
        try:
            from gajahmada_ai.arbitration.contradiction_detector import ArbitrationContradictionDetector

            det = ArbitrationContradictionDetector()
            seen_pairs: set[tuple[str, str]] = set()
            for i in range(len(sources)):
                for j in range(i + 1, len(sources)):
                    da, db = sources[i].domain, sources[j].domain
                    if not da or not db or da == db:
                        continue
                    pair = (min(da, db), max(da, db))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    hit = det.check_texts(
                        kind="EVIDENCE_VS_EVIDENCE",
                        id_a=da,
                        text_a=sources[i].excerpt,
                        id_b=db,
                        text_b=sources[j].excerpt,
                    )
                    if hit is not None:
                        return f"Sumber {da} berbeda klaim faktual dengan {db} ({hit.reason})."
        except Exception:
            pass

        # 2. Raw cross-domain number-set comparison ONLY when the question itself asks a quantitative/date fact.
        # Non-numeric overview/biography queries ("siapa messi", "apa itu fotosintesis") naturally mention
        # complementary numbers across sources (e.g. birth year 1987 on Wikipedia vs 8 Ballon d'Or or Q615 on Wikidata).
        if query and not cls._QUANTITATIVE_QUERY_RE.search(query):
            return None

        domain_nums: Dict[str, set[str]] = {}
        for s in sources:
            cleaned = re.sub(r"https?://\S+|\bQ\d+\b", " ", s.excerpt)
            nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", cleaned))
            if nums:
                domain_nums.setdefault(s.domain, set()).update(nums)
        if len(domain_nums) >= 2:
            doms = list(domain_nums.keys())
            s0, s1 = domain_nums[doms[0]], domain_nums[doms[1]]
            # If both report numbers for the same quantitative query and share zero numbers, flag conflict
            if s0 and s1 and not (s0 & s1):
                return f"Sumber {doms[0]} ({', '.join(sorted(s0)[:3])}) berbeda dengan {doms[1]} ({', '.join(sorted(s1)[:3])})."
        return None

    @classmethod
    def _language_affinity_bonus(cls, query_lang: str, src: ValidatedSource) -> float:
        if query_lang == "id":
            if src.domain.startswith("id.") or src.domain.endswith(".id") or src.language == "id":
                return 0.05
            if len(cls._ID_TEXT_RE.findall(src.excerpt)) >= 2:
                return 0.04
        elif query_lang == "en":
            if src.domain.startswith("en.") or src.language == "en":
                return 0.04
        return 0.0

    def assess_evidence_set(
        self,
        query: str,
        raw_items: List[Dict[str, Any]],
        *,
        min_relevance: float = 0.45,
    ) -> Dict[str, Any]:
        q_lang = detect_query_language(query)
        validated = [self.validate_source(query, it) for it in raw_items]
        accepted = [
            s for s in validated
            if s.relevance_score >= min_relevance and s.verification_status != "REJECTED_LOW_RELEVANCE"
        ]
        accepted.sort(
            key=lambda s: (
                s.relevance_score * 0.6 + s.credibility_score * 0.4 + self._language_affinity_bonus(q_lang, s)
            ),
            reverse=True,
        )

        unique_domains = {s.domain for s in accepted if s.domain}
        conflict_note = self._detect_numeric_or_polarity_conflict(accepted[:4], query=query)

        if not accepted:
            evidence_status = "UNVERIFIED"
        elif conflict_note:
            evidence_status = "CONFLICTING_EVIDENCE"
        elif len(unique_domains) >= 2 and any(s.credibility_score >= 0.65 for s in accepted):
            evidence_status = "VERIFIED_FACT"
        else:
            evidence_status = "SINGLE_SOURCE_CLAIM"

        verification_axes = {
            "identity_verified": False,
            "signature_verified": False,
            "data_integrity_verified": all(bool(s.content_hash) for s in accepted) if accepted else False,
            "source_validated": bool(accepted),
            "fact_corroborated": evidence_status == "VERIFIED_FACT",
        }

        return {
            "evidence_status": evidence_status,
            "verification_axes": verification_axes,
            "conflict_note": conflict_note,
            "accepted_sources": [s.to_dict() for s in accepted],
            "rejected_count": len(validated) - len(accepted),
            "independent_domains": sorted(unique_domains),
        }
