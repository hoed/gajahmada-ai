"""
Conversational intent classification (Release 2.6, additive).

Complements `gajahmada_ai.cognition.intent.IntentClassifier` (which routes *reasoning capability*:
math / logic / meta-cognitive / factual) with a *response strategy* intent. The legacy classifier
labels almost every free-text message `factual_inquiry`, which is why every message was routed
through the same retrieval -> encyclopedia template path.

Deterministic, dependency-free, Indonesian + English.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import List


class ConversationIntent(str, Enum):
    CASUAL_CONVERSATION = "CASUAL_CONVERSATION"
    FACTUAL_QA = "FACTUAL_QA"
    EXPLANATION = "EXPLANATION"
    FOLLOW_UP = "FOLLOW_UP"
    REASONING = "REASONING"
    CREATIVE_WRITING = "CREATIVE_WRITING"
    SUMMARIZATION = "SUMMARIZATION"
    TRANSLATION = "TRANSLATION"
    TECHNICAL_ASSISTANCE = "TECHNICAL_ASSISTANCE"
    KNOWLEDGE_SEARCH = "KNOWLEDGE_SEARCH"


@dataclass(frozen=True)
class IntentStrategy:
    """What the pipeline is allowed / expected to do for an intent."""

    use_knowledge: bool          # run Knowledge Engine retrieval (evidence) for this turn
    use_rule_fallback: bool      # allow deterministic rule synthesizer when native output unusable
    style: str                   # short | direct | explain | structured | creative | extractive
    max_sentences: int           # default answer length budget (detailed requests may exceed)


STRATEGIES = {
    ConversationIntent.CASUAL_CONVERSATION: IntentStrategy(False, True, "short", 2),
    ConversationIntent.FACTUAL_QA: IntentStrategy(True, True, "direct", 3),
    ConversationIntent.EXPLANATION: IntentStrategy(True, True, "explain", 6),
    ConversationIntent.FOLLOW_UP: IntentStrategy(True, True, "direct", 3),
    ConversationIntent.REASONING: IntentStrategy(False, True, "direct", 4),
    ConversationIntent.CREATIVE_WRITING: IntentStrategy(False, False, "creative", 12),
    ConversationIntent.SUMMARIZATION: IntentStrategy(False, False, "extractive", 4),
    ConversationIntent.TRANSLATION: IntentStrategy(False, False, "short", 6),
    ConversationIntent.TECHNICAL_ASSISTANCE: IntentStrategy(False, False, "structured", 12),
    ConversationIntent.KNOWLEDGE_SEARCH: IntentStrategy(True, True, "structured", 6),
}


@dataclass
class IntentResult:
    intent: ConversationIntent
    language: str                 # "id" | "en"
    confidence: float
    signals: List[str]
    wants_detail: bool = False
    wants_structure: bool = False

    @property
    def strategy(self) -> IntentStrategy:
        return STRATEGIES[self.intent]


_ID_MARKERS = {
    "apa", "siapa", "kapan", "dimana", "di mana", "bagaimana", "mengapa", "kenapa", "jelaskan", "yang", "dan",
    "untuk", "dengan", "tolong", "buatkan", "saya", "aku", "kamu", "anda", "ini", "itu", "tidak", "bisa", "dong",
    "nih", "gak", "nggak", "apakah", "sebutkan", "ceritakan", "halo", "terima", "kasih",
}
_EN_MARKERS = {
    "what", "who", "when", "where", "how", "why", "explain", "the", "is", "are", "you", "please", "write",
    "can", "could", "would", "tell", "about", "hello", "thanks", "and", "with", "for",
}

_FOLLOWUP_PRONOUNS = (
    r"\bdia\b", r"\bia\b", r"\bmereka\b", r"\bitu\b", r"\bini\b", r"\b\w{3,}nya\b", r"\byang tadi\b",
    r"\btadi\b", r"\bdemikian\b", r"\bbegitu\b", r"\bhe\b", r"\bshe\b", r"\bthey\b", r"\bit\b", r"\bthat\b",
    r"\bthis\b", r"\bthem\b", r"\bhis\b", r"\bher\b", r"\btheir\b", r"\bthose\b", r"\bthese\b",
)
_FOLLOWUP_STARTERS = (
    "lalu", "terus", "kemudian", "kalau", "bagaimana dengan", "gimana dengan", "dan ", "tapi", "tetapi",
    "kenapa begitu", "mengapa demikian", "why is that", "why so", "what about", "how about", "and ", "then ",
    "so ", "but ", "also ",
)
_FOLLOWUP_PHRASES = (
    "mengapa demikian", "kenapa begitu", "kenapa bisa begitu", "yang tadi", "lebih lanjut", "lanjutkan",
    "sebelumnya", "why is that", "tell me more", "more detail", "elaborate", "go on", "as you said",
)

_RE_TRANSLATE = re.compile(
    r"\b(terjemahkan|terjemahan|translate|translation|alihkan ke bahasa|dalam bahasa (inggris|indonesia|jawa|sunda|arab|jepang|mandarin|prancis|jerman)|"
    r"in (english|indonesian|japanese|french|german|spanish|arabic)|to (english|indonesian|japanese|french|german|spanish|arabic)|ke bahasa)\b",
    re.I,
)
_RE_SUMMARIZE = re.compile(
    r"\b(ringkas|ringkasan|rangkum|rangkuman|intisari|simpulkan|summari[sz]e|summary|tl;?dr|sarikan|singkat(kan)? teks)\b", re.I
)
_CREATIVE_OBJECTS = (
    r"puisi|pantun|cerita|cerpen|dongeng|lagu|lirik|slogan|caption|tagline|poem|story|essay|esai|lyrics|song|email|surat|"
    r"draf|draft|pidato|speech|haiku|joke|lelucon|novel|karangan|naskah|jingle|monolog|dialog"
)
_RE_CREATIVE = re.compile(
    rf"(\b(buat(kan|in)?|tulis(kan)?|karang(kan)?|susun(kan)?|write|compose|create|draft|generate|make)\b(\W+\w+){{0,3}}?\W+({_CREATIVE_OBJECTS})\b)"
    r"|\b(puisi|pantun|haiku|brainstorm(ing)?|slogan|tagline|beri(kan)? ide|ide (untuk|nama|judul)|ide-ide)\b",
    re.I,
)
_RE_TECH = re.compile(
    r"(```|\b(python|javascript|typescript|java|golang|rust|c\+\+|php|sql|html|css|bash|shell|docker|git|regex|api|json|yaml|"
    r"error|exception|traceback|bug|debug|fungsi|function|class|compile|deploy|server|script|kode|code|coding|program|algoritma|algorithm|"
    r"stack ?trace|npm|pip|linux|kubernetes|database|query)\b)",
    re.I,
)
_RE_REASONING = re.compile(
    r"(\d+\s*[\+\-\*\/\%\^×÷x]\s*\d+|\b(hitung|berapa hasil|kalkulasi|calculate|solve|selesaikan|logika|logic|puzzle|teka-teki|"
    r"jika .+ maka|if .+ then|semua .+ adalah|buktikan|prove|deduksi|kesimpulan dari|mana yang lebih|which is (bigger|larger|greater|more)|"
    r"lebih (besar|kecil|banyak|sedikit) (dari|daripada))\b)",
    re.I,
)
_RE_EXPLAIN = re.compile(
    r"\b(jelaskan|terangkan|uraikan|sebutkan|ceritakan|explain|describe|mengapa|kenapa|why|bagaimana (cara|proses|bisa|kerja|sih)|cara kerja|how (does|do|can|to)|"
    r"apa (itu|yang dimaksud|arti|makna|perbedaan|bedanya)|what (is|are|does)|difference between|perbedaan|bandingkan|compare|contoh|example of|"
    r"apa (saja )?(manfaat|fungsi|dampak|penyebab|akibat|kelebihan|kekurangan))\b",
    re.I,
)
_RE_SEARCH = re.compile(
    r"\b(cari(kan)?|carikan|temukan|search( for)?|find (me )?(info|information|sources?|articles?)|referensi|sumber (tentang|untuk|dari)|"
    r"daftar (sumber|referensi)|literatur|informasi (tentang|mengenai)|info (tentang|mengenai)|berita (tentang|mengenai))\b",
    re.I,
)
_RE_FACT = re.compile(
    r"\b(siapa|kapan|di ?mana|dimana|berapa|yang mana|apa (nama|ibu kota|mata uang|bahasa|ukuran)|who|when|where|which|how (many|much|old|tall|far|long)|"
    r"what (year|date|time)|apakah|is it true|benarkah)\b",
    re.I,
)
_RE_GREETING = re.compile(
    r"^\s*(halo|hai|hi|hello|hey|hei|p|ping|tes|test|selamat (pagi|siang|sore|malam)|assalamu'?alaikum|apa kabar|how are you|"
    r"what'?s up|sup|terima kasih|makasih|thanks|thank you|thx|oke|ok|okay|sip|mantap|keren|bagus|good|nice|bye|dadah|sampai jumpa|"
    r"see you|selamat tinggal|siapa kamu|kamu siapa|who are you|kamu bisa apa|bisa apa|what can you do|lagi apa|gimana kabarmu|"
    r"kabar(mu| kamu)?)\b",
    re.I,
)
_RE_DETAIL = re.compile(
    r"\b(detail|detil|rinci|lengkap|panjang|mendalam|secara mendalam|selengkap|lebih lanjut|in detail|in depth|comprehensive|thorough|step by step|"
    r"langkah demi langkah|jelasin sedetail|elaborate)\b",
    re.I,
)
_RE_STRUCT = re.compile(
    r"\b(daftar|list|poin|point|bullet|tabel|table|langkah|steps?|outline|kerangka|format)\b", re.I
)
_RE_INTERROGATIVE = re.compile(
    r"^\s*(apa|siapa|kapan|di ?mana|bagaimana|mengapa|kenapa|berapa|apakah|bisakah|bolehkah|what|who|when|where|how|why|which|is|are|do|does|did|can|could|"
    r"will|would|should)\b",
    re.I,
)


def detect_language(text: str) -> str:
    words = re.findall(r"[a-zA-Z']+", (text or "").lower())
    id_hits = sum(1 for w in words if w in _ID_MARKERS)
    en_hits = sum(1 for w in words if w in _EN_MARKERS)
    return "en" if en_hits > id_hits else "id"


def _looks_like_followup(text: str, ql: str, n_words: int) -> bool:
    if any(p in ql for p in _FOLLOWUP_PHRASES):
        return True
    if any(ql.startswith(s) for s in _FOLLOWUP_STARTERS) and n_words <= 12:
        return True
    if n_words <= 9 and any(re.search(p, ql) for p in _FOLLOWUP_PRONOUNS):
        return True
    return False


class ConversationIntentClassifier:
    """Rule-based response-strategy classifier. `has_history` enables FOLLOW_UP detection."""

    def classify(self, text: str, has_history: bool = False) -> IntentResult:
        raw = (text or "").strip()
        ql = raw.lower()
        words = re.findall(r"\w+", ql)
        n = len(words)
        lang = detect_language(raw)
        signals: List[str] = []
        wants_detail = bool(_RE_DETAIL.search(ql))
        wants_struct = bool(_RE_STRUCT.search(ql))

        def done(intent: ConversationIntent, conf: float) -> IntentResult:
            return IntentResult(intent, lang, conf, signals, wants_detail, wants_struct)

        # Explicit task verbs win first (they are never "search queries").
        if _RE_TRANSLATE.search(ql):
            signals.append("translate")
            return done(ConversationIntent.TRANSLATION, 0.9)
        if _RE_SUMMARIZE.search(ql):
            signals.append("summarize")
            return done(ConversationIntent.SUMMARIZATION, 0.9)
        if "```" in raw or (_RE_TECH.search(ql) and not _RE_FACT.search(ql) and n >= 3):
            signals.append("technical")
            return done(ConversationIntent.TECHNICAL_ASSISTANCE, 0.8)
        if _RE_CREATIVE.search(ql) and not _RE_EXPLAIN.search(ql):
            signals.append("creative")
            return done(ConversationIntent.CREATIVE_WRITING, 0.8)

        # Greetings / small talk (short only; a greeting word inside a long question is not small talk).
        if _RE_GREETING.match(ql) and n <= 6:
            signals.append("greeting_or_smalltalk")
            return done(ConversationIntent.CASUAL_CONVERSATION, 0.9)

        if has_history and _looks_like_followup(raw, ql, n):
            signals.append("followup_reference")
            return done(ConversationIntent.FOLLOW_UP, 0.75)

        if _RE_REASONING.search(ql):
            signals.append("reasoning")
            return done(ConversationIntent.REASONING, 0.8)
        if _RE_SEARCH.search(ql):
            signals.append("search")
            return done(ConversationIntent.KNOWLEDGE_SEARCH, 0.8)
        if _RE_EXPLAIN.search(ql):
            signals.append("explain")
            # "apa itu X" / "what is X" is a short definition request, still EXPLANATION (concise by style).
            return done(ConversationIntent.EXPLANATION, 0.75)
        if _RE_FACT.search(ql):
            signals.append("factual")
            return done(ConversationIntent.FACTUAL_QA, 0.8)
        if _RE_INTERROGATIVE.match(ql) or raw.endswith("?"):
            signals.append("question_default")
            return done(ConversationIntent.FACTUAL_QA, 0.55)

        signals.append("statement_default")
        return done(ConversationIntent.CASUAL_CONVERSATION, 0.5)
