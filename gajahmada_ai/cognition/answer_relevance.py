"""
Question–answer relevance gate (local, deterministic, no external AI dependency).

Problem it solves: topic keyword rules / retrieval can return a passage that is *about the same
topic* but does not answer what was actually asked (e.g. "ibu kota Indonesia" -> a history
summary, "presiden pertama" -> the current president). This module:

1. Extracts the *focus terms* of a question (content words + qualifiers such as ordinals,
   "saat ini", years), ignoring question words and stopwords.
2. Scores how well a candidate answer covers those focus terms (`relevance_score`).
3. Extracts the best-matching sentence/line window from candidate passages
   (`select_best_passage`) so the system can answer from the part of the evidence that
   actually addresses the question.
"""
from __future__ import annotations

import re
from typing import Iterable, List, Optional, Sequence, Tuple

_STOPWORDS = {
    # Indonesian
    "apa", "apakah", "siapa", "siapakah", "kapan", "dimana", "di", "mana", "kemana", "dari", "mengapa",
    "kenapa", "bagaimana", "berapa", "yang", "itu", "ini", "adalah", "ialah", "merupakan", "dan", "atau",
    "dengan", "untuk", "pada", "dalam", "ke", "oleh", "saya", "aku", "kamu", "anda", "tolong", "mohon",
    "jelaskan", "sebutkan", "ceritakan", "terangkan", "tentang", "mengenai", "soal", "cara", "kerja",
    "bisa", "dapat", "akan", "sudah", "telah", "ada", "para", "sebuah", "suatu", "itu", "dong", "ya",
    "kah", "lah", "nya", "sih", "gimana", "tahu", "tau", "arti", "makna", "definisi", "pengertian",
    "nama", "name",
    # English
    "what", "who", "whom", "when", "where", "why", "how", "which", "is", "are", "was", "were", "the", "a",
    "an", "of", "in", "on", "to", "for", "and", "or", "with", "about", "tell", "me", "explain", "please",
    "do", "does", "did", "can", "could", "you", "your", "it", "its", "be", "by", "at",
}

_ORDINALS = {
    "pertama": 1, "kedua": 2, "ketiga": 3, "keempat": 4, "kelima": 5, "keenam": 6, "ketujuh": 7,
    "kedelapan": 8, "kesembilan": 9, "kesepuluh": 10, "first": 1, "second": 2, "third": 3,
}
_CURRENT_WORDS = {"sekarang", "terkini", "terbaru", "kini", "current", "now", "latest"}
_CURRENT_ANSWER_HINTS = ("saat ini", "sekarang", "terkini", "kini", "menjabat sejak", "current", "now")
_COMPOUND_TERMS = ("ibu kota", "kota besar", "mata uang", "lagu kebangsaan", "bahasa resmi")
_ABBR_PROTECT_RE = re.compile(r"\b([A-Z]|Ir|Dr|Drs|Prof|Hj|Ing|Mr|Mrs|Ms|St|No|Jl|Tn|Ny|dll|dsb|dst|vs|dkk)\.")
_OVERVIEW_START_RE = re.compile(
    r"^\s*(?:"
    r"siapa(?:kah)?|who\s+(?:is|was|are|were)|who\b|"
    r"apa(?:kah)?\s+(?:itu|yang\s+dimaksud(?:\s+dengan)?|arti|makna|definisi|pengertian)\b|"
    r"what\s+(?:is|are|was|were|does)\b|"
    r"jelaskan|terangkan|ceritakan|deskripsikan|uraikan|sebutkan|explain|describe|tell\s+me\s+about|list\b"
    r")\b",
    re.IGNORECASE,
)
_NARROW_ROLE_OR_SLOT_RE = re.compile(
    r"\b(?:"
    r"presiden|wakil\s+presiden|perdana\s+menteri|menteri|gubernur|bupati|wali\s*kota|raja|ratu|kaisar|sultan|"
    r"ketua|kepala|direktur|ceo|pendiri|penemu|pencipta|penulis|pelatih|kapten|pemenang|juara|"
    r"ibu\s*kota|ibukota|mata\s+uang|lagu\s+kebangsaan|bahasa\s+resmi|rumus|simbol|lambang|"
    r"president|prime\s+minister|king|queen|founder|inventor|author|creator|winner|capital|currency"
    r")\b",
    re.IGNORECASE,
)
_DEFINITIONAL_PREDICATE_RE = re.compile(
    r"\b(?:"
    r"adalah|merupakan|ialah|terdiri\s+(?:atas|dari)|dikenal\s+sebagai|berarti|mengacu\s+pada|"
    r"is\s+an?|are\s+|was\s+an?|were\s+|consists?\s+of|refers\s+to|known\s+as"
    r")\b",
    re.IGNORECASE,
)
_ID_QUERY_CUE_RE = re.compile(
    r"\b(?:siapa|siapakah|apa|apakah|bagaimana|mengapa|kenapa|kapan|dimana|berapa|jelaskan|terangkan|ceritakan|pengertian|definisi|arti|adalah|yang|dari|untuk|dengan|saat\s+ini|ibu\s+kota)\b",
    re.IGNORECASE,
)
_EN_QUERY_CUE_RE = re.compile(
    r"\b(?:who|what|where|when|why|how|explain|describe|tell\s+me|which|is|are|was|were)\b",
    re.IGNORECASE,
)
_ID_PROSE_CUE_RE = re.compile(
    r"\b(?:adalah|merupakan|ialah|yang|dan|dari|seorang|sebuah|untuk|dengan|pada|lahir|asal|dalam|sebagai)\b",
    re.IGNORECASE,
)
_EN_PROSE_CUE_RE = re.compile(
    r"\b(?:is\s+an?|was\s+an?|who\s+|born\s+|from\s+|with\s+|for\s+|the\s+|and\s+|known\s+as)\b",
    re.IGNORECASE,
)

_TOKEN_RE = re.compile(r"[a-z0-9\u00c0-\u024f]+(?:-[a-z0-9]+)*", re.IGNORECASE)


def split_clean_sentences(text: str) -> List[str]:
    """Split prose into sentences without breaking academic/honorific abbreviations like 'Ir.' or 'B.J.'."""
    raw = (text or "").strip()
    if not raw:
        return []
    protected = _ABBR_PROTECT_RE.sub(lambda m: m.group(1) + "\x00", raw)
    parts = re.split(r"(?<=[.!?])\s+", protected)
    return [p.replace("\x00", ".").strip() for p in parts if p and p.strip()]


def detect_query_language(question: str) -> str:
    q = (question or "").strip()
    id_hits = len(_ID_QUERY_CUE_RE.findall(q))
    en_hits = len(_EN_QUERY_CUE_RE.findall(q))
    if en_hits > id_hits:
        return "en"
    if id_hits > 0:
        return "id"
    return "unknown"


def is_overview_or_definition_query(question: str) -> bool:
    """True when the user asks who an entity is or what a concept means (unqualified overview),
    as opposed to a narrow slot/ordinal/date/count factoid."""
    q = (question or "").strip()
    if not q or not _OVERVIEW_START_RE.search(q):
        return False
    terms = extract_focus_terms(q)
    if any(t.kind in ("ordinal", "current", "date", "number", "year", "compound") for t in terms):
        return False
    # Differentiate "Siapa Messi?" (entity biography) from "Siapa presiden Indonesia?" (role lookup)
    ql = q.lower()
    if re.match(r"^\s*(?:siapa(?:kah)?|who)\b", ql) and _NARROW_ROLE_OR_SLOT_RE.search(ql):
        return False
    return True


def definitional_lead_quality(question: str, unit: str, unit_index: int = 0) -> float:
    """Tie-breaker quality score (never inflates `relevance_score`) preferring true biographical
    or conceptual definitions in the user's language over random short trivia sentences."""
    txt = (unit or "").strip()
    if not txt:
        return -1.0
    bonus = 0.0
    if _DEFINITIONAL_PREDICATE_RE.search(txt):
        bonus += 0.50
    elif len(txt.split()) <= 6 and ":" in txt:
        # Terse verbless Wikidata-style label ("Lionel Messi: pemain sepak bola Argentina")
        bonus -= 0.25
    if unit_index == 0:
        bonus += 0.30
    elif unit_index == 1:
        bonus += 0.10
    if txt[-1] in ".!?":
        bonus += 0.08

    q_lang = detect_query_language(question)
    id_cues = len(_ID_PROSE_CUE_RE.findall(txt))
    en_cues = len(_EN_PROSE_CUE_RE.findall(txt))
    if q_lang == "id":
        if id_cues > en_cues:
            bonus += 0.25
        elif en_cues > id_cues + 1:
            bonus -= 0.25
    elif q_lang == "en":
        if en_cues > id_cues:
            bonus += 0.25
        elif id_cues > en_cues + 1:
            bonus -= 0.25
    return round(bonus, 4)


def _tokens(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def _strip_markup(text: str) -> str:
    text = re.sub(r"---\s*\n?📚.*", "", text or "", flags=re.DOTALL)  # drop reference footer
    return re.sub(r"[*_`#>]", "", text)


class FocusTerm:
    __slots__ = ("term", "weight", "kind", "ordinal")

    def __init__(self, term: str, weight: float = 1.0, kind: str = "word", ordinal: Optional[int] = None):
        self.term, self.weight, self.kind, self.ordinal = term, weight, kind, ordinal

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"FocusTerm({self.term!r}, w={self.weight}, {self.kind})"


def extract_focus_terms(question: str) -> List[FocusTerm]:
    q = (question or "").lower()
    terms: List[FocusTerm] = []
    consumed: set = set()

    for comp in _COMPOUND_TERMS:
        if comp in q:
            terms.append(FocusTerm(comp, 2.0, "compound"))
            consumed.update(comp.split())

    for m in re.finditer(r"\bke[-\s]?(\d{1,2})\b", q):
        terms.append(FocusTerm(m.group(0), 3.0, "ordinal", int(m.group(1))))
        consumed.add(m.group(0))

    for tok in _tokens(q):
        if tok in consumed or tok in _STOPWORDS or len(tok) < 2:
            continue
        if tok in _ORDINALS:
            terms.append(FocusTerm(tok, 3.0, "ordinal", _ORDINALS[tok]))
        elif tok in _CURRENT_WORDS:
            terms.append(FocusTerm(tok, 3.0, "current"))
        elif re.fullmatch(r"\d{3,4}", tok):
            terms.append(FocusTerm(tok, 2.0, "year"))
        elif re.fullmatch(r"\d+", tok):
            continue
        else:
            terms.append(FocusTerm(tok, 1.0, "word"))

    if re.search(r"\bsaat ini\b", q):
        terms.append(FocusTerm("saat ini", 3.0, "current"))
    # Answer-type expectations: "kapan/when" needs a date/year, "berapa/how many" needs a number.
    if re.search(r"\b(kapan|when)\b|tahun berapa|tanggal berapa", q):
        terms.append(FocusTerm("<date>", 2.0, "date"))
    if re.search(r"\b(berapa|how many|how much)\b", q) and not re.search(r"tahun berapa|tanggal berapa|jam berapa", q):
        terms.append(FocusTerm("<number>", 2.0, "number"))
    return terms


def _term_present(term: FocusTerm, text_lower: str, text_tokens: Sequence[str]) -> bool:
    if term.kind == "ordinal":
        n = term.ordinal
        if term.term in text_lower:
            return True
        return bool(
            re.search(rf"(?:^|\n)\s*[•\-*]?\s*{n}[.)]\s", text_lower)
            or re.search(rf"\({n}\)\s", text_lower)
            or re.search(rf"\bke[-\s]?{n}\b", text_lower)
            or any(w for w, v in _ORDINALS.items() if v == n and w in text_lower)
        )
    if term.kind == "date":
        return bool(re.search(r"\b(?:1[0-9]{3}|20[0-9]{2})\b", text_lower)) or any(
            m in text_lower for m in ("januari", "februari", "maret", "april", "mei ", "juni", "juli", "agustus", "september", "oktober", "november", "desember")
        )
    if term.kind == "number":
        return bool(re.search(r"\d", text_lower))
    if term.kind == "current":
        return term.term in text_lower or any(h in text_lower for h in _CURRENT_ANSWER_HINTS)
    if " " in term.term:
        if term.term in text_lower:
            return True
    else:
        if re.search(rf"\b{re.escape(term.term)}\b", text_lower):
            return True
        # Head-of-state / head-of-government semantic equivalence (e.g. "presiden kanada" -> "perdana menteri kanada")
        if term.term in ("presiden", "president") and any(
            alt in text_lower for alt in ("perdana menteri", "prime minister", "kanselir", "chancellor", "raja", "monarch")
        ):
            return True
    # partial/compound match, e.g. question "blockchain" vs answer token "chain"
    # Avoid false adjective/system suffix matches like "presiden" matching "presidensial"
    return any(
        len(t) >= 5
        and not t.endswith(("sial", "tial", "ism", "isme"))
        and (t in term.term or term.term in t)
        and min(len(t), len(term.term)) >= 5
        for t in text_tokens
    )


def relevance_score(question: str, answer: str, context_title: str = "") -> float:
    """Weighted coverage (0..1) of the question's focus terms by `answer`."""
    terms = extract_focus_terms(question)
    if not terms:
        return 1.0  # nothing discriminative to check (e.g. very short / purely conversational)
    body = f"{context_title}\n{answer}"
    text = _strip_markup(body).lower()
    toks = _tokens(text)
    total = sum(t.weight for t in terms)
    hit = sum(t.weight for t in terms if _term_present(t, text, toks))
    return hit / total if total else 1.0


def _split_units_with_groups(passage: str) -> Tuple[str, List[Tuple[int, str]]]:
    clean = _strip_markup(passage).strip()
    lines = [ln.strip() for ln in clean.split("\n") if ln.strip()]
    # Only an explicit header line ending with ':' in a multi-line passage may lend context to
    # the lines under it; independent sentences joined by newlines (e.g. RAG chunks) must NEVER
    # credit each other with the first sentence's terms or merge across newline chunk boundaries.
    title = lines[0] if len(lines) > 1 and len(lines[0]) <= 120 and lines[0].rstrip().endswith(":") else ""
    grouped_units: List[Tuple[int, str]] = []
    for line_idx, ln in enumerate(lines):
        # "Heading: body" -> score the body only; a heading must not make unrelated body text look relevant.
        m = re.match(r"^([^:]{3,100}):\s+(.{40,})$", ln)
        if m:
            ln = m.group(2)
        # Split inline numbered enumerations "(1) ... (2) ... (3) ..." into distinct group IDs so an ordinal
        # query selects only the requested item rather than the entire multi-item list.
        if re.search(r"\(1\)\s+.+\(2\)\s+", ln):
            parts = [p.strip(" ,;") for p in re.split(r"(?=\(\d{1,2}\)\s+)", ln) if p.strip(" ,;")]
            lead = ""
            if parts and not re.match(r"^\(\d{1,2}\)\s+", parts[0]):
                raw_lead = parts[0].rstrip(": ")
                # Use the last sentence of the lead-in (e.g. "Urutan Presiden Republik Indonesia...")
                lead_sents = split_clean_sentences(raw_lead)
                lead = lead_sents[-1].rstrip(": ") if lead_sents else raw_lead
                parts = parts[1:]
                if len(raw_lead) >= 40:
                    grouped_units.append((line_idx * 1000, raw_lead))
            for sub_i, part in enumerate(parts, start=1):
                unit_txt = f"{lead}: {part}" if lead and len(lead) <= 180 else part
                grouped_units.append((line_idx * 1000 + sub_i, unit_txt))
        elif len(ln) > 260:
            for s in split_clean_sentences(ln):
                grouped_units.append((line_idx, s))
        else:
            grouped_units.append((line_idx, ln))
    return title, grouped_units


def _split_units(passage: str) -> Tuple[str, List[str]]:
    title, grouped = _split_units_with_groups(passage)
    return title, [u for _, u in grouped]


_WHEN_CUE_RE = re.compile(
    r"(?i)\b(?:\d{4}|januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember|"
    r"january|february|march|may|june|july|august|october|december|abad|tahun|tanggal|sejak|periode|era)\b"
)
_WHERE_CUE_RE = re.compile(
    r"(?i)\b(?:di\s+[a-z0-9]|jl\.|jalan|jakarta|surabaya|bandung|yogyakarta|pegangsaan|kota|provinsi|"
    r"pulau|negara|benua|samudra|terletak|berada|lokasi|in\s+[a-z]|at\s+[a-z]|located)\b"
)
_HOW_MANY_CUE_RE = re.compile(
    r"(?i)\b(?:\d+(?:[.,]\d+)?|satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh|seratus|seribu|juta|miliar|billion|million)\b"
)
_WHY_CUE_RE = re.compile(r"(?i)\b(?:karena|sebab|akibat|bertujuan|untuk|agar|because|due\s+to|since|reason)\b")
_HOW_CUE_RE = re.compile(r"(?i)\b(?:melalui|dengan\s+cara|proses|tahap|langkah|mengubah|bekerja|by\s+|through|process)\b")
_CONTRIBUTION_Q_RE = re.compile(r"(?i)\b(?:peran|kontribusi|jasa|kiprah|role|contribution)\b")
_CONTRIBUTION_A_RE = re.compile(
    r"(?i)\b(?:memproklamasikan|memimpin|merumuskan|berperan|kontribusi|proklamator|pendiri|menggagas|"
    r"mencetuskan|memperjuangkan|menandatangani|menyampaikan\s+pidato|proclaimed|led|founded|drafted)\b"
)
_WHO_IDENTITY_CUE_RE = re.compile(
    r"(?i)\b(?:adalah|merupakan|ialah|presiden|wakil\s+presiden|proklamator|pahlawan|panglima|tokoh|"
    r"pemain|ilmuwan|penemu|pendiri|penulis|penyair|raja|sultan|mahapatih|perdana\s+menteri|"
    r"is\s+an?|was\s+an?|known\s+as|president|founder|scientist|footballer|hero)\b"
)


def answer_type_match_score(question: str, answer: str, answer_type: Optional[str] = None) -> float:
    """
    Score (0..1) how well `answer` actually satisfies the requested answer type (P0-D),
    preventing keyword-only matches (e.g., a BPUPKI history sentence for 'Siapa Soekarno?').
    """
    ans = _strip_markup(answer or "").strip()
    if not ans:
        return 0.0
    q = (question or "").strip()
    at = (answer_type or "").upper()
    if not at:
        ql = q.lower()
        if re.match(r"^(?:siapa|who)\b", ql):
            at = "WHO"
        elif re.match(r"^(?:kapan|tanggal\s+berapa|tahun\s+berapa|when|what\s+(?:year|date))\b", ql):
            at = "WHEN"
        elif re.match(r"^(?:di\s*mana|dimana|where)\b", ql) or re.search(r"\b(?:lokasi|letak)\b", ql):
            at = "WHERE"
        elif re.match(r"^(?:berapa|how\s+(?:many|much|old|tall|far|long))\b", ql):
            at = "HOW_MANY"
        elif re.match(r"^(?:mengapa|kenapa|why)\b", ql):
            at = "WHY"
        elif re.match(r"^(?:bagaimana|how)\b", ql):
            at = "HOW"
        elif re.match(r"^(?:apa|jelaskan|sebutkan|ceritakan|what|explain|describe|list)\b", ql):
            at = "WHAT"
        else:
            at = "GENERAL"

    if at == "WHO":
        terms = [t.term for t in extract_focus_terms(q) if not t.term.startswith("<")]
        head = ans[:110].lower()
        has_def = bool(_DEFINITIONAL_PREDICATE_RE.search(ans))
        has_id_cue = bool(_WHO_IDENTITY_CUE_RE.search(ans))
        # Check if the asked entity is the subject near the start of the sentence
        entity_at_front = any(t in head for t in terms) if terms else True
        if has_def and has_id_cue and entity_at_front:
            return 1.0
        if has_id_cue and entity_at_front:
            return 0.85
        if has_def and has_id_cue:
            return 0.65
        # Merely mentioning the person's name inside an unrelated event sentence
        return 0.25

    if at == "WHEN":
        return 1.0 if _WHEN_CUE_RE.search(ans) else 0.20

    if at == "WHERE":
        return 1.0 if _WHERE_CUE_RE.search(ans) else 0.20

    if at == "HOW_MANY":
        return 1.0 if _HOW_MANY_CUE_RE.search(ans) else 0.25

    if at == "WHY":
        return 1.0 if _WHY_CUE_RE.search(ans) else 0.45

    if at == "HOW":
        return 1.0 if _HOW_CUE_RE.search(ans) else 0.45

    if at == "WHAT":
        if _CONTRIBUTION_Q_RE.search(q):
            return 1.0 if _CONTRIBUTION_A_RE.search(ans) else 0.40
        return 1.0 if _DEFINITIONAL_PREDICATE_RE.search(ans) else 0.70

    return 0.80


def select_best_passage(
    question: str,
    passages: Iterable[str],
    min_score: float = 0.6,
) -> Optional[Tuple[str, float]]:
    """Return (best text window, score) from `passages` that addresses the question, else None."""
    is_overview = is_overview_or_definition_query(question)
    clip_limit = 480 if is_overview else 420
    best: Optional[Tuple[str, float]] = None
    best_rank: Optional[Tuple[float, ...]] = None
    for passage_idx, passage in enumerate(passages):
        if not passage or not passage.strip():
            continue
        title, grouped_units = _split_units_with_groups(passage)
        for i, (grp_id, unit) in enumerate(grouped_units):
            window = unit
            ctx_t = title if title != unit else ""
            score = relevance_score(question, unit, context_title=ctx_t)
            # Only merge consecutive sentences from the SAME paragraph/chunk (never across independent RAG lines)
            if i + 1 < len(grouped_units) and grouped_units[i + 1][0] == grp_id:
                next_unit = grouped_units[i + 1][1]
                w2 = f"{unit} {next_unit}"
                s2 = relevance_score(question, w2, context_title=ctx_t)
                if s2 > score + 0.15:
                    window, score = w2, s2
                elif (
                    is_overview
                    and score >= min_score
                    and _DEFINITIONAL_PREDICATE_RE.search(unit)
                    and len(next_unit) >= 24
                    and not re.match(r"^\s*(?:[•\-\*]|\d+[.)])\s", next_unit)
                    and len(w2) <= clip_limit
                ):
                    window = w2
                    score = max(score, s2)
            if score < min_score:
                continue
            shown = window if window == title or not title.endswith(":") else f"{title} {window}"
            shown = _clip(shown.strip(), limit=clip_limit)
            at_score = answer_type_match_score(question, shown)
            if is_overview:
                def_q = definitional_lead_quality(question, unit, unit_index=i)
                rank = (round(score, 2), round(at_score, 2), round(def_q, 2), float(-i), float(-passage_idx), float(-abs(len(shown) - 240)))
            else:
                rank = (round(score, 2), round(at_score, 2), float(-len(shown)))
            if best is None or best_rank is None or rank > best_rank:
                best = (shown, score)
                best_rank = rank
    return best


def _clip(text: str, limit: int = 420) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(",;: ") + "…"
