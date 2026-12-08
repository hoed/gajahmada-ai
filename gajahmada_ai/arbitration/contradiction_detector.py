"""
U-UAAE Contradiction Detector (`gajahmada_ai/arbitration/contradiction_detector.py`).

Reuses `gajahmada_ai.reasoning.contradictions.ContradictionDetector` and extends it
with entity-attribute value conflicts (e.g., "Ibu kota Indonesia adalah Surabaya"
vs "Ibu kota Indonesia adalah Jakarta") across:
1. Evidence vs Evidence (source disagreement — never fabricate consensus!)
2. Candidate vs Candidate (multi-model disagreement)
3. Claim vs Evidence (factual falsehood detection)
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

from gajahmada_ai.arbitration.schemas import (
    ContradictionRecord,
    EvidenceItem,
    NormalizedCandidate,
)
from gajahmada_ai.reasoning.contradictions import ContradictionDetector as BaseContradictionDetector

# Matches "<subject> adalah/ialah/merupakan/is/was <value>"
_COPULA_FACT_RE = re.compile(
    r"(?i)^(.{4,90}?)\s+(?:adalah|ialah|merupakan|berada\s+di|terletak\s+di|didirikan\s+(?:pada\s+)?(?:tahun\s+)?|ditemukan\s+oleh|is|was|are)\s+(.{2,80}?)(?:[.!?,;]|$)"
)
_COPULA_STOP = {"yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "the", "a", "an", "of", "in", "on", "adalah", "ialah", "merupakan"}
_QUALIFIER_TOKENS = {
    "pertama", "kedua", "ketiga", "keempat", "kelima", "keenam", "ketujuh", "kedelapan", "kesembilan", "kesepuluh",
    "first", "second", "third", "fourth", "fifth", "saat", "sekarang", "terkini", "current", "now", "terakhir", "terbaru",
    "ke-1", "ke-2", "ke-3", "ke-4", "ke-5", "ke-6", "ke-7", "ke-8", "ke-9", "ke-10", "1", "2", "3", "4", "5", "6", "7", "8",
}
_GENERIC_ATTRIBUTE_NOUNS = {
    "ibu", "kota", "mata", "uang", "resmi", "negara", "provinsi", "rumus", "kimia", "bahasa",
    "lagu", "kebangsaan", "presiden", "ibukota", "capital", "city", "currency", "official", "country",
    "planet", "gunung", "sungai", "benua", "samudra", "unsur", "satuan", "simbol", "hukum",
}
_MEASUREMENT_ATTRS = {
    "jarak", "diameter", "radius", "massa", "berat", "suhu", "temperatur", "luas", "tinggi",
    "kedalaman", "kecepatan", "volume", "populasi", "umur", "usia", "panjang", "lebar",
    "distance", "mass", "weight", "temperature", "area", "height", "speed", "population",
}


def _norm_tokens(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9\u00c0-\u024f]+", (text or "").lower()) if len(t) >= 2 and t not in _COPULA_STOP]


_TITLE_ABBR_RE = re.compile(r"\b(Ir|Dr|Drs|Prof|Purn|Hj|St|Jl|No|Tn|Ny|K\.H|B\.J|R\.A|H\.O\.S|W\.R)\.", re.IGNORECASE)


def _extract_copula_fact(text: str) -> Optional[Tuple[set, set, str]]:
    safe = _TITLE_ABBR_RE.sub(r"\1", (text or "").strip())
    m = _COPULA_FACT_RE.search(safe)
    if not m:
        return None
    subj_toks = set(_norm_tokens(m.group(1)))
    obj_toks = set(_norm_tokens(m.group(2)))
    if not subj_toks or not obj_toks:
        return None
    return subj_toks, obj_toks, m.group(2).strip()


class ArbitrationContradictionDetector:
    """Unified contradiction detector across evidence sources, models, and claims."""

    def __init__(self):
        self._base = BaseContradictionDetector()

    def check_texts(
        self,
        *,
        kind: str,
        id_a: str,
        text_a: str,
        id_b: str,
        text_b: str,
    ) -> Optional[ContradictionRecord]:
        # A sentence contained verbatim inside a passage never contradicts that passage
        a_low = (text_a or "").strip().lower()
        b_low = (text_b or "").strip().lower()
        if not a_low or not b_low or a_low in b_low or b_low in a_low:
            return None

        # 1. Reuse existing deterministic negation / antonym / numeric detector
        base_hit = self._base.check_pair(id_a, text_a, id_b, text_b)
        if base_hit is not None:
            if "Conflicting numerical value" in (base_hit.reason or ""):
                ma = set(_norm_tokens(text_a)).intersection(_MEASUREMENT_ATTRS)
                mb = set(_norm_tokens(text_b)).intersection(_MEASUREMENT_ATTRS)
                if ma and mb and ma.isdisjoint(mb):
                    base_hit = None
                else:
                    # Complementary detail check: if every number in the shorter statement also appears
                    # in the longer narrative, OR both multi-number historical passages share a key
                    # number/year (e.g., 1945 in Soekarno's biography vs Soekarno's proclamation role),
                    # it is complementary context rather than a numerical contradiction.
                    nums_a = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", text_a or ""))
                    nums_b = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", text_b or ""))
                    if nums_a and nums_b and (
                        nums_a.issubset(nums_b)
                        or nums_b.issubset(nums_a)
                        or (bool(nums_a & nums_b) and (len(nums_a) >= 2 or len(nums_b) >= 2))
                    ):
                        base_hit = None
        if base_hit is not None:
            return ContradictionRecord(
                contradiction_id=base_hit.contradiction_id,
                kind=kind,
                subject=base_hit.subject,
                item_a_id=id_a,
                item_b_id=id_b,
                text_a=text_a,
                text_b=text_b,
                severity=base_hit.severity,
                reason=base_hit.reason,
            )

        # 2. Copula / entity-attribute value conflict (e.g., capital city / founder / formula target)
        fact_a = _extract_copula_fact(text_a)
        fact_b = _extract_copula_fact(text_b)
        if fact_a and fact_b:
            subj_a, obj_a, raw_obj_a = fact_a
            subj_b, obj_b, raw_obj_b = fact_b
            # Distinct ordinal/temporal qualifiers ("pertama" vs "saat ini", "ke-3" vs "ke-8") refer to different slots
            qual_a = subj_a.intersection(_QUALIFIER_TOKENS)
            qual_b = subj_b.intersection(_QUALIFIER_TOKENS)
            if qual_a != qual_b:
                fact_a = None
        if fact_a and fact_b:
            subj_a, obj_a, raw_obj_a = fact_a
            subj_b, obj_b, raw_obj_b = fact_b
            shared_subj = subj_a.intersection(subj_b)
            # Require identical entity identity: do NOT flag different entities that only share
            # generic attribute nouns (e.g. "Ibu kota Prancis" vs "Ibu kota Jepang").
            non_generic_shared = shared_subj - _GENERIC_ATTRIBUTE_NOUNS
            diff_entities_a = (subj_a - subj_b) - _GENERIC_ATTRIBUTE_NOUNS
            diff_entities_b = (subj_b - subj_a) - _GENERIC_ATTRIBUTE_NOUNS
            sym_overlap = len(shared_subj) / max(1, len(subj_a.union(subj_b)))
            same_entity = (
                len(shared_subj) >= 2
                and len(non_generic_shared) >= 1
                and not (diff_entities_a and diff_entities_b)
                and sym_overlap >= 0.70
            )
            if same_entity:
                # Disjoint factual object values on the exact same subject-predicate
                if not obj_a.intersection(obj_b):
                    subj_lbl = " ".join(sorted(shared_subj)[:4])
                    return ContradictionRecord(
                        contradiction_id=f"contra-attr-{id_a}-{id_b}",
                        kind=kind,
                        subject=subj_lbl,
                        item_a_id=id_a,
                        item_b_id=id_b,
                        text_a=text_a,
                        text_b=text_b,
                        severity="HIGH",
                        reason=f"Conflicting attribute value ('{raw_obj_a}' vs '{raw_obj_b}') for subject ({subj_lbl})",
                    )

        # 3. Year mismatch on shared subject (e.g., "1945" vs "1950" on identical slot/qualifier)
        years_a = set(re.findall(r"\b(?:1[0-9]{3}|20[0-9]{2})\b", text_a or ""))
        years_b = set(re.findall(r"\b(?:1[0-9]{3}|20[0-9]{2})\b", text_b or ""))
        if years_a and years_b and years_a.isdisjoint(years_b):
            toks_a = set(_norm_tokens(text_a)) - years_a
            toks_b = set(_norm_tokens(text_b)) - years_b
            qual_a = toks_a.intersection(_QUALIFIER_TOKENS)
            qual_b = toks_b.intersection(_QUALIFIER_TOKENS)
            shared = toks_a.intersection(toks_b)
            if (
                qual_a == qual_b
                and len(shared) >= 3
                and (len(shared) / max(1, min(len(toks_a), len(toks_b)))) >= 0.65
            ):
                subj_lbl = " ".join(sorted(shared)[:4])
                return ContradictionRecord(
                    contradiction_id=f"contra-yr-{id_a}-{id_b}",
                    kind=kind,
                    subject=subj_lbl,
                    item_a_id=id_a,
                    item_b_id=id_b,
                    text_a=text_a,
                    text_b=text_b,
                    severity="HIGH",
                    reason=f"Conflicting year ({sorted(years_a)} vs {sorted(years_b)}) on subject ({subj_lbl})",
                )
        return None

    def detect_evidence_contradictions(self, evidence: List[EvidenceItem]) -> List[ContradictionRecord]:
        out: List[ContradictionRecord] = []
        for i in range(len(evidence)):
            for j in range(i + 1, len(evidence)):
                hit = self.check_texts(
                    kind="EVIDENCE_VS_EVIDENCE",
                    id_a=evidence[i].evidence_id,
                    text_a=evidence[i].content,
                    id_b=evidence[j].evidence_id,
                    text_b=evidence[j].content,
                )
                if hit is not None:
                    out.append(hit)
        return out

    def detect_candidate_disagreements(self, candidates: List[NormalizedCandidate]) -> List[ContradictionRecord]:
        out: List[ContradictionRecord] = []
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                hit = self.check_texts(
                    kind="CANDIDATE_VS_CANDIDATE",
                    id_a=candidates[i].candidate_id,
                    text_a=candidates[i].answer_text,
                    id_b=candidates[j].candidate_id,
                    text_b=candidates[j].answer_text,
                )
                if hit is not None:
                    out.append(hit)
        return out
