"""
Response Composer (Release 2.6, additive).

Takes the *output of the existing reasoning pipeline* (fused conclusion, evidence, capability report)
and turns it into a conversational, intent-appropriate answer. It never invents content:
- facts come only from the pipeline (native generation that passed the quality gate, symbolic result,
  rule-based knowledge synthesizer, or retrieved evidence),
- sources come only from the pipeline's references / evidence URLs,
- the answer's origin is always reported (`native_bumblecore` vs fallback origins).

Dialogue acts (greeting / thanks / farewell) are the only generated-by-template turns; they carry no facts.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from gajahmada_ai.conversation.intents import ConversationIntent, IntentResult

try:  # relevance helpers are deterministic and dependency-free
    from gajahmada_ai.cognition.answer_relevance import relevance_score
except Exception:  # pragma: no cover
    def relevance_score(q: str, a: str, context_title: str = "") -> float:  # type: ignore
        return 0.0

ORIGIN_NATIVE = "native_bumblecore"
ORIGIN_SYMBOLIC = "symbolic_engine"
ORIGIN_RULES = "rule_based_fallback"
ORIGIN_EVIDENCE = "knowledge_evidence"
ORIGIN_DIALOGUE = "dialogue_act"
ORIGIN_EXTRACTIVE = "extractive_summary"
ORIGIN_UNAVAILABLE = "unavailable"

FOOTER_SPLIT = re.compile(r"\n+\s*---\s*\n\s*📚\s*\*\*Sumber:?\*\*:?\s*\n?", re.I)
_FOOTER_LINE = re.compile(r"^\s*\d+\.\s*\*\*(?P<title>.+?)\*\*\s*(?:[—\-–]\s*(?P<url>\S+)|\((?P<ref>[^)]+)\))?\s*$")
_URL = re.compile(r"https?://[^\s)\]>\"']+")
_OPENERS = re.compile(
    r"^\s*(?:tentu(?: saja)?|baik(?:lah)?|oke(?:y)?|certainly|sure|of course|absolutely|great question)[,!.:]\s*", re.I
)
_BULLET = re.compile(r"^\s*(?:[•\-\*]|\d+[.)])\s+(.*\S)\s*$")
_HEADING_ONLY = re.compile(r"^\s*(?:#{1,6}\s+.+|\*\*[^*\n]{2,90}\*\*:?\s*)$")


@dataclass
class ComposedResponse:
    text: str
    sources: List[Dict[str, str]] = field(default_factory=list)
    origin: str = ORIGIN_RULES
    intent: str = ConversationIntent.FACTUAL_QA.value
    native_bumblecore_generated: bool = False
    native_inference_ran: bool = False
    native_output_accepted: Optional[bool] = None
    notes: List[str] = field(default_factory=list)
    language: str = "id"

    def diagnostic(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "answer_origin": self.origin,
            "native_bumblecore_generated": self.native_bumblecore_generated,
            "native_inference_ran": self.native_inference_ran,
            "native_output_accepted": self.native_output_accepted,
            "language": self.language,
            "notes": list(self.notes),
        }


# ── helpers ────────────────────────────────────────────────────────────────
def split_sources(text: str) -> tuple[str, List[Dict[str, str]]]:
    """Separate the legacy 📚 Sumber footer from the body. Returns (body, sources)."""
    parts = FOOTER_SPLIT.split(text or "", maxsplit=1)
    body = parts[0].strip()
    sources: List[Dict[str, str]] = []
    if len(parts) > 1:
        for line in parts[1].splitlines():
            m = _FOOTER_LINE.match(line)
            if not m:
                continue
            title = (m.group("title") or "Sumber").strip()
            url = (m.group("url") or m.group("ref") or "").strip()
            sources.append({"title": title, "url": url, "kind": "web" if url.startswith("http") else "local"})
    return body, sources


def sources_from_evidence(evidence: List[Any]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for ev in evidence or []:
        src = str(getattr(ev, "source", "") or (ev.get("source") if isinstance(ev, dict) else "") or "")
        excerpt = str(getattr(ev, "excerpt", "") or (ev.get("content") if isinstance(ev, dict) else "") or "")
        url = src if src.startswith("http") else ""
        if not url:
            m = _URL.search(excerpt)
            url = m.group(0) if m else ""
        if url:  # only real URLs; never invent citations
            out.append({"title": url.split("/")[2] if url.count("/") >= 2 else "Sumber", "url": url, "kind": "web"})
    return out


def _dedupe_sources(srcs: List[Dict[str, str]], limit: int = 5) -> List[Dict[str, str]]:
    seen, out = set(), []
    for s in srcs:
        key = (s.get("url") or s.get("title") or "").lower()
        if key and key not in seen:
            seen.add(key)
            out.append(s)
        if len(out) >= limit:
            break
    return out


_ABBR = re.compile(r"\b([A-Z]|Ir|Dr|Drs|Prof|Hj|Mr|Mrs|Ms|St|No|Jl|Tn|Ny|dll|dsb|dst|vs|dkk|tsb|sbb)\.")


def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s*\n+\s*", " \n ", text.strip())
    text = _ABBR.sub(lambda m: m.group(1) + "\x00", text)  # protect initials/titles ("Ir. Soekarno", "B.J. Habibie")
    parts = re.split(r"(?<=[.!?…])\s+(?=[A-Z0-9\"“(\[])|\s\n\s", text)
    return [p.replace("\x00", ".").strip() for p in parts if p and p.strip()]


def _jaccard(a: str, b: str) -> float:
    ta, tb = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def _strip_inline_markup(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.S)
    text = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)\*(?![\w*])", r"\1", text)
    return text


def _pick(options: List[str], seed: str) -> str:
    return options[int(hashlib.md5(seed.encode()).hexdigest(), 16) % len(options)]


def _ensure_period(s: str) -> str:
    s = s.strip()
    return s if not s or s[-1] in ".!?…:" else s + "."


def naturalize(
    text: str, question: str, intent: IntentResult, max_sentences: Optional[int] = None, keep_structure: bool = False
) -> str:
    """Flatten encyclopedia scaffolding (headings, bullets, bold labels, echoed question) into prose."""
    t = (text or "").strip()
    if not t:
        return t
    t = _OPENERS.sub("", t)
    lines = [ln.rstrip() for ln in t.splitlines()]

    if keep_structure:
        kept = [ln for ln in lines if not _HEADING_ONLY.match(ln)] if len(lines) > 1 else lines
        return "\n".join(kept).strip()

    prose: List[str] = []
    for ln in lines:
        if not ln.strip():
            continue
        if _HEADING_ONLY.match(ln) and len(lines) > 1:
            continue
        m = _BULLET.match(ln)
        item = m.group(1) if m else ln.strip()
        item = re.sub(r"^\*\*([^*]+?):\*\*\s*", r"\1: ", item)  # "**Label:** x" -> "Label: x"
        prose.append(_ensure_period(_strip_inline_markup(item)))
    t = " ".join(prose)

    sents = split_sentences(t)
    # Do not echo the question back.
    if len(sents) > 1 and _jaccard(sents[0], question) > 0.8:
        sents = sents[1:]

    budget = max_sentences or intent.strategy.max_sentences
    if intent.wants_detail:
        budget = int(budget * 2.5) + 1

    # Direct answer first: lift the most responsive sentence to the front for question-style intents.
    if intent.intent in (ConversationIntent.FACTUAL_QA, ConversationIntent.FOLLOW_UP) and len(sents) > 1:
        scores = [relevance_score(question, s) for s in sents]
        best = max(range(len(sents)), key=lambda i: (scores[i], -i))
        if scores[best] > scores[0]:
            sents.insert(0, sents.pop(best))

    out = " ".join(sents[:budget]).strip()
    return re.sub(r"[ \t]{2,}", " ", out)


# ── dialogue acts (fact-free) ─────────────────────────────────────────────
_ACTS = [
    ("greeting", re.compile(r"^\s*(halo|hai|hi|hello|hey|hei|selamat (pagi|siang|sore|malam)|assalamu'?alaikum|p|ping|tes|test)\b", re.I)),
    ("how_are_you", re.compile(r"\b(apa kabar|how are you|gimana kabar|kabar(mu| kamu)?|what'?s up|lagi apa)\b", re.I)),
    ("thanks", re.compile(r"\b(terima kasih|makasih|thanks|thank you|thx|mantap|keren|bagus|good|nice)\b", re.I)),
    ("ack", re.compile(r"^\s*(oke|ok|okay|sip|siap|baik)\s*[.!]*\s*$", re.I)),
    ("farewell", re.compile(r"\b(bye|dadah|sampai jumpa|see you|selamat tinggal)\b", re.I)),
    ("identity", re.compile(r"\b(siapa kamu|kamu siapa|siapa anda|who are you|what are you|kamu itu apa)\b", re.I)),
    ("capabilities", re.compile(r"\b(kamu bisa apa|bisa apa saja|what can you do|bantuan|help)\b", re.I)),
]

_ACT_TEXT = {
    "id": {
        "greeting": ["Halo! Ada yang bisa saya bantu?", "Hai, senang bertemu. Mau bahas apa hari ini?", "Halo! Silakan, apa yang ingin Anda tanyakan?"],
        "how_are_you": ["Baik, terima kasih sudah bertanya! Kamu sendiri bagaimana? Ada yang ingin dibahas?", "Saya baik-baik saja. Ada yang bisa saya bantu hari ini?"],
        "thanks": ["Sama-sama! Kalau ada yang lain, tanyakan saja.", "Senang bisa membantu. Ada lagi?"],
        "ack": ["Siap. Ada lagi yang ingin ditanyakan?", "Oke! Lanjut kapan pun kamu mau."],
        "farewell": ["Sampai jumpa! Kembali lagi kapan saja.", "Dadah, sampai nanti!"],
        "identity": ["Saya GajahMada, asisten AI dengan mesin inferensi BumbleCore dan basis pengetahuan yang bisa ditelusuri sumbernya. Saya bisa menjawab pertanyaan, menjelaskan konsep, dan mencari referensi."],
        "capabilities": ["Saya bisa menjawab pertanyaan faktual dengan sumber, menjelaskan konsep, menghitung, merangkum teks yang Anda tempelkan, dan menelusuri pengetahuan. Untuk tugas kreatif atau terjemahan, kemampuan generatif saya masih terbatas."],
    },
    "en": {
        "greeting": ["Hello! How can I help?", "Hi there. What would you like to talk about?", "Hey! What can I do for you?"],
        "how_are_you": ["Doing well, thanks for asking! How about you? Anything you'd like to discuss?", "I'm good. What can I help with today?"],
        "thanks": ["You're welcome! Ask away if there's anything else.", "Glad to help. Anything else?"],
        "ack": ["Got it. Anything else?", "Okay! Continue whenever you like."],
        "farewell": ["Goodbye! Come back anytime.", "See you later!"],
        "identity": ["I'm GajahMada, an AI assistant built on the BumbleCore inference engine with a source-traceable knowledge base. I can answer questions, explain concepts, and look things up."],
        "capabilities": ["I can answer factual questions with sources, explain concepts, do calculations, summarize text you paste, and search knowledge. My open-ended generation (creative writing, translation) is still limited."],
    },
}

_UNAVAILABLE = {
    "id": {
        ConversationIntent.CREATIVE_WRITING: "Untuk menulis konten kreatif seperti ini saya butuh model generatif yang koheren, dan checkpoint BumbleCore yang aktif belum cukup terlatih. Daripada mengarang hasil yang tidak berkualitas, saya memilih jujur. Kamu bisa beri saya bahan atau poin-poinnya, dan saya bantu menyusunnya dalam bentuk kerangka.",
        ConversationIntent.TRANSLATION: "Penerjemahan membutuhkan kemampuan generatif yang belum tersedia di checkpoint BumbleCore saat ini, dan saya tidak mau memberi terjemahan yang tidak akurat.",
        ConversationIntent.TECHNICAL_ASSISTANCE: "Bantuan pemrograman membutuhkan model generatif yang koheren, sementara checkpoint BumbleCore yang aktif belum cukup terlatih untuk menghasilkan kode yang dapat dipercaya. Saya tidak ingin memberi kode yang keliru.",
        ConversationIntent.SUMMARIZATION: "Tempelkan teks yang ingin diringkas (setelah perintahnya, misalnya: \"Ringkas: <teks>\"), dan saya akan mengekstrak poin-poin utamanya.",
        ConversationIntent.CASUAL_CONVERSATION: "Saya belum bisa ngobrol bebas dengan baik karena model generatif BumbleCore yang aktif masih tahap awal. Tapi saya bisa menjawab pertanyaan faktual, menjelaskan konsep, dan menghitung. Coba tanyakan sesuatu!",
        ConversationIntent.REASONING: "Saya belum bisa menyelesaikan penalaran ini secara andal. Soal hitungan/logika formal bisa saya kerjakan jika dituliskan secara eksplisit, misalnya \"12 * (3 + 4)\".",
        "default": "Saya belum menemukan jawaban yang dapat saya pertanggungjawabkan untuk pertanyaan ini, dan saya tidak ingin mengarang. Coba beri konteks lebih spesifik atau tambahkan pengetahuannya lewat /ingest atau /crawl.",
    },
    "en": {
        ConversationIntent.CREATIVE_WRITING: "Writing creative content needs a coherent generative model, and the active BumbleCore checkpoint is not trained enough yet. I'd rather be honest than fabricate low-quality output. Give me the material or key points and I can help outline it.",
        ConversationIntent.TRANSLATION: "Translation needs generative capability the current BumbleCore checkpoint doesn't have yet, and I won't give an inaccurate translation.",
        ConversationIntent.TECHNICAL_ASSISTANCE: "Coding help needs a coherent generative model, and the active BumbleCore checkpoint isn't trained enough to produce trustworthy code. I'd rather not give you wrong code.",
        ConversationIntent.SUMMARIZATION: "Paste the text you want summarized after the command (e.g. \"Summarize: <text>\") and I'll extract the key points.",
        ConversationIntent.CASUAL_CONVERSATION: "I can't hold free-form chat well yet because the active BumbleCore generative model is still early-stage. I can answer factual questions, explain concepts, and calculate. Try asking something!",
        ConversationIntent.REASONING: "I can't solve this reasoning task reliably yet. Formal arithmetic/logic works when written explicitly, e.g. \"12 * (3 + 4)\".",
        "default": "I couldn't find an answer I can stand behind, and I don't want to make one up. Try adding more context, or add the knowledge via /ingest or /crawl.",
    },
}

_HEDGE = {
    "id": "Catatan: keyakinan saya untuk jawaban ini rendah, jadi sebaiknya diverifikasi ke sumber primer.",
    "en": "Note: my confidence in this answer is low, so please verify it against a primary source.",
}
_NOT_FOUND_MARKERS = ("belum menemukan", "tidak ingin menjawab", "belum ada data spesifik", "insufficient verified evidence")


_FUTURE_YEAR = re.compile(r"\b(20[3-9]\d|2[1-9]\d\d)\b")
_PRIVATE_STATE = re.compile(
    r"\b(saya|aku|gue|i|my)\b.*\b(kemarin|tadi|barusan|favorit|sarapan|makan|breakfast|lunch|dinner|yesterday|today|this morning)\b"
    r"|\b(tetangga|teman|pacar|neighbou?r|my friend)\b.*\b(saya|ku|favorit|kemarin|tadi|my)\b",
    re.I,
)
_FUTURE_ASK = re.compile(r"\b(akan|nanti|besok|tomorrow|will|prediksi|ramalan|predict)\b", re.I)


def unknowable_reason(question: str, current_year: Optional[int] = None) -> Optional[str]:
    """Questions no knowledge base can answer: future events or the user's private/unobserved state."""
    import datetime as _dt

    year = current_year or _dt.datetime.now().year
    for m in _FUTURE_YEAR.finditer(question or ""):
        if int(m.group(1)) > year:
            return "future_event"
    if _PRIVATE_STATE.search(question or ""):
        return "private_unobserved"
    if _FUTURE_ASK.search(question or "") and re.search(r"\b(harga saham|saham|stock|bitcoin|cuaca bulan depan|lottery|togel|lotre)\b", question or "", re.I):
        return "future_event"
    return None


_UNKNOWABLE = {
    "id": {
        "future_event": "Saya tidak bisa mengetahuinya karena itu menyangkut peristiwa di masa depan yang belum terjadi, dan saya tidak ingin menebak-nebak seolah-olah itu fakta.",
        "private_unobserved": "Saya tidak punya cara untuk mengetahui hal itu karena menyangkut keadaan pribadi yang tidak pernah saya lihat atau ceritakan. Kalau kamu ceritakan, saya bisa membantu dari situ.",
    },
    "en": {
        "future_event": "I can't know that: it's about a future event that hasn't happened, and I don't want to guess as if it were fact.",
        "private_unobserved": "I have no way of knowing that, since it's about personal details I've never been told. If you share them, I can help from there.",
    },
}


def _not_found_text(lang: str, question: str) -> str:
    """Honest decline that names the topic (short) instead of echoing the whole question."""
    from gajahmada_ai.conversation.memory import extract_entity, extract_topic

    topic = extract_entity(question) or extract_topic(question) or ""
    topic = topic[:60]
    if lang == "en":
        about = f' about "{topic}"' if topic else ""
        return (f"I couldn't find information{about} that I can stand behind, and I don't want to make one up. "
                "Try adding more context, or add the knowledge via /ingest or /crawl.")
    about = f' tentang "{topic}"' if topic else ""
    return (f"Saya belum menemukan informasi{about} yang dapat saya pertanggungjawabkan, dan saya tidak ingin mengarang. "
            "Coba beri konteks lebih spesifik, atau tambahkan pengetahuannya lewat /ingest atau /crawl.")


def detect_dialogue_act(text: str) -> Optional[str]:
    t = (text or "").strip()
    if len(t.split()) > 7:
        return None
    for name, rx in _ACTS:
        if rx.search(t):
            return name
    return None


def extractive_summary(source: str, max_sentences: int = 3) -> str:
    """Pick the most central sentences (term-frequency) in original order. No generation."""
    sents = split_sentences(source)
    if len(sents) <= max_sentences:
        return " ".join(sents)
    from gajahmada_ai.conversation.quality import content_tokens

    freq: Dict[str, int] = {}
    for s in sents:
        for tkn in set(content_tokens(s)):
            freq[tkn] = freq.get(tkn, 0) + 1
    scored = []
    for i, s in enumerate(sents):
        toks = content_tokens(s)
        score = sum(freq.get(tk, 0) for tk in set(toks)) / (len(toks) ** 0.5 + 1)
        scored.append((score + (0.3 if i == 0 else 0.0), i))
    top = sorted(sorted(scored, reverse=True)[:max_sentences], key=lambda x: x[1])
    return " ".join(sents[i] for _, i in top)


def _text_to_summarize(question: str) -> str:
    m = re.split(r"[:：]\s*|\n+", question, maxsplit=1)
    return m[1].strip() if len(m) > 1 and len(m[1].strip()) >= 120 else ""


class ResponseComposer:
    """Intent-aware composer over the existing pipeline output."""

    def compose(
        self,
        intent: IntentResult,
        question: str,
        raw_conclusion: str,
        capabilities: Optional[Dict[str, Any]] = None,
        evidence: Optional[List[Any]] = None,
        confidence: float = 0.0,
        verification_status: str = "UNVERIFIED",
        extra_sources: Optional[List[Dict[str, str]]] = None,
    ) -> ComposedResponse:
        caps = capabilities or {}
        lang = intent.language
        origin = str(caps.get("answer_origin") or ORIGIN_RULES)
        native_ran = bool(caps.get("neural_used_in_this_call"))
        native_ok = caps.get("native_output_accepted")
        body, footer_sources = split_sources(raw_conclusion or "")
        sources = _dedupe_sources(list(extra_sources or []) + footer_sources + sources_from_evidence(evidence or []))
        notes: List[str] = []
        it = intent.intent

        def make(text: str, org: str, **kw: Any) -> ComposedResponse:
            return ComposedResponse(
                text=text.strip(), sources=sources if kw.pop("with_sources", True) else [], origin=org, intent=it.value,
                native_bumblecore_generated=(org == ORIGIN_NATIVE), native_inference_ran=native_ran,
                native_output_accepted=native_ok, notes=notes, language=lang, **kw,
            )

        # 0. Strict NATIVE_ONLY mode: never substitute dialogue templates or rule fallbacks.
        if str(caps.get("inference_mode") or "").upper() == "NATIVE_ONLY":
            return make(body or raw_conclusion or "", origin, with_sources=False)

        # 1. Dialogue acts: fact-free, never retrieval.
        if it == ConversationIntent.CASUAL_CONVERSATION:
            act = detect_dialogue_act(question)
            if act:
                return make(_pick(_ACT_TEXT[lang][act], question), ORIGIN_DIALOGUE, with_sources=False)

        # 2. Summarization of user-provided text is extractive (no generation, no retrieval).
        if it == ConversationIntent.SUMMARIZATION and origin != ORIGIN_NATIVE:
            src = _text_to_summarize(question)
            if src:
                return make(extractive_summary(src, intent.strategy.max_sentences), ORIGIN_EXTRACTIVE, with_sources=False)
            return make(_UNAVAILABLE[lang][ConversationIntent.SUMMARIZATION], ORIGIN_UNAVAILABLE, with_sources=False)

        # 2B. Unknowable questions (future events, private unobserved state): decline instead of echoing loosely related facts.
        if it in (ConversationIntent.FACTUAL_QA, ConversationIntent.EXPLANATION, ConversationIntent.FOLLOW_UP, ConversationIntent.CASUAL_CONVERSATION):
            why = unknowable_reason(question)
            if why:
                notes.append(f"unknowable:{why}")
                return make(_UNKNOWABLE[lang][why], ORIGIN_UNAVAILABLE, with_sources=False)

        # 3. Generative-only intents need an accepted native generation.
        generative_only = it in (
            ConversationIntent.CREATIVE_WRITING, ConversationIntent.TRANSLATION, ConversationIntent.TECHNICAL_ASSISTANCE,
        )
        if generative_only and origin != ORIGIN_NATIVE:
            if native_ran and native_ok is False:
                notes.append("native_output_rejected_by_quality_gate")
            return make(_UNAVAILABLE[lang][it], ORIGIN_UNAVAILABLE, with_sources=False)

        # 4. Nothing usable at all (including the legacy "not found" boilerplate, which echoes the question).
        if not body.strip() or (any(m in body.lower() for m in _NOT_FOUND_MARKERS) and len(body) < 600):
            if native_ran and native_ok is False:
                notes.append("native_output_rejected_by_quality_gate")
            msg = _UNAVAILABLE[lang].get(it) if it in _UNAVAILABLE[lang] else _not_found_text(lang, question)
            return make(msg, ORIGIN_UNAVAILABLE, with_sources=False)

        # 5. Normal answer: reshape (not rewrite) pipeline output.
        keep_structure = intent.wants_structure or it in (ConversationIntent.TECHNICAL_ASSISTANCE, ConversationIntent.KNOWLEDGE_SEARCH)
        text = naturalize(body, question, intent, keep_structure=keep_structure)
        if native_ran and native_ok is False:
            notes.append("native_output_rejected_by_quality_gate")

        low_conf = confidence < 0.35 and verification_status != "VERIFIED"
        if (
            low_conf
            and origin in (ORIGIN_RULES, ORIGIN_EVIDENCE)
            and it in (ConversationIntent.FACTUAL_QA, ConversationIntent.EXPLANATION, ConversationIntent.FOLLOW_UP)
            and not any(m in text.lower() for m in _NOT_FOUND_MARKERS)
        ):
            text = f"{text}\n\n{_HEDGE[lang]}"
            notes.append("low_confidence_hedge")

        if origin in (ORIGIN_RULES, ORIGIN_EVIDENCE) and native_ran is False:
            notes.append("native_inference_not_used")
        return make(text, origin)


# ── Polite Question-Echoing Presentation Wrapper ───────────────────────────
_POLITE_ALREADY_PREFIX = re.compile(
    r"^\s*(?:baik(?:lah)?|tentu(?: saja)?|dengan senang hati|terima kasih atas pertanyaannya|mohon maaf|maaf|"
    r"certainly|of course|sure|gladly|regarding your question|i apologize|sorry|halo|hai|hello|hi|sama-sama|sampai jumpa)\b",
    re.I,
)
_Q_STRIP_PREFIX_ID = re.compile(
    r"^\s*(?:tolong\s+)?(?:"
    r"siapa(?:kah)?(?:\s+itu|\s+nama)?|"
    r"apa(?:kah)?(?:\s+itu|\s+saja|\s+yang\s+dimaksud\s+dengan|\s+arti(?:nya)?|\s+pengertian|\s+definisi)?|"
    r"sebutkan(?:lah)?(?:\s+isi|\s+daftar|\s+nama)?|"
    r"jelaskan(?:lah)?(?:\s+(?:tentang|mengenai|secara\s+singkat))?|"
    r"ceritakan(?:lah)?(?:\s+(?:tentang|mengenai))?|"
    r"beritahu(?:\s+saya)?(?:\s+(?:tentang|mengenai))?|"
    r"bagaimana(?:kah)?(?:\s+cara)?|"
    r"kapan(?:kah)?|"
    r"di\s*mana(?:kah)?|"
    r"mengapa|kenapa|"
    r"berapa(?:kah)?"
    r")\s+",
    re.I,
)
_Q_STRIP_PREFIX_EN = re.compile(
    r"^\s*(?:please\s+)?(?:"
    r"who\s+(?:is|was|are|were)|"
    r"what\s+(?:is|was|are|were)(?:\s+(?:the\s+meaning\s+of|the\s+definition\s+of))?|"
    r"explain(?:\s+about)?|"
    r"tell\s+me(?:\s+about)?|"
    r"list(?:\s+the)?|"
    r"how\s+(?:does|do|did|is|are|to)|"
    r"when\s+(?:was|did|is|were)|"
    r"where\s+(?:is|was|are|were)|"
    r"why\s+(?:is|are|does|do|did)"
    r")\s+",
    re.I,
)
_ROLE_LEAD_WORDS = frozenset({
    "presiden", "wakil", "menteri", "pendiri", "pencipta", "penemu", "raja", "sultan",
    "gubernur", "bupati", "walikota", "ketua", "pemenang", "penulis", "pengarang",
    "pemimpin", "tokoh", "pahlawan", "president", "minister", "founder", "creator",
    "inventor", "king", "queen", "winner", "author", "leader", "the", "a", "an",
})
_TRAILING_DANGLING = frozenset({
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "pada", "atau", "tentang", "mengenai",
    "of", "in", "to", "for", "with", "on", "at", "by", "and", "or", "the", "a", "an", "about",
})


def extract_question_echo_phrase(question: str, language: str = "id") -> str:
    """Extract a concise, natural topic phrase from the user's question to echo politely."""
    raw = re.sub(r"\s+", " ", (question or "").strip()).strip(" ?!.,;:\"'")
    if not raw:
        return ""
    is_who = bool(re.match(r"^(?:siapa(?:kah)?|who\s+(?:is|was))\b", raw, re.I))
    cleaned = _Q_STRIP_PREFIX_EN.sub("", raw) if language == "en" else _Q_STRIP_PREFIX_ID.sub("", raw)
    cleaned = _Q_STRIP_PREFIX_ID.sub("", cleaned) if language == "en" else _Q_STRIP_PREFIX_EN.sub("", cleaned)
    # Strip any nested leading question/filler phrases ("Jelaskan apa itu X" -> "X", "Dan ibu kota X" -> "ibu kota X")
    for _ in range(2):
        cleaned = re.sub(
            r"^(?:apa(?:kah)?\s+itu|apa(?:kah)?\s+yang|yang|dan|tentang|mengenai|itu|adalah|what\s+is|what\s+the|about|the)\s+",
            "",
            cleaned.strip(),
            flags=re.I,
        ).strip(" ?!.,;:")
    if not cleaned:
        cleaned = raw

    words = cleaned.split()
    if len(words) > 7:
        words = words[:7]
    while len(words) > 1 and words[-1].lower() in _TRAILING_DANGLING:
        words.pop()
    phrase = " ".join(words).strip()
    if not phrase:
        return ""

    # Title-case bare lowercase person names for "siapa <name>" queries ("siapa messi" -> "Messi")
    if is_who and phrase == phrase.lower() and words[0].lower() not in _ROLE_LEAD_WORDS and len(words) <= 4:
        phrase = " ".join(w.capitalize() for w in words)
    return phrase


def format_polite_response(
    question: str,
    answer: str,
    *,
    language: str = "id",
    abstained: bool = False,
) -> str:
    """
    Wrap an authorized answer with refined, polite phrasing that naturally repeats key words
    from the user's question while preserving `answer` verbatim inside the returned string
    (compatible with U-UAAE `verify_response_consistency(..., allowed_presentation_transform=True)`).
    """
    body = (answer or "").strip()
    if not body:
        return body
    if _POLITE_ALREADY_PREFIX.match(body):
        return body

    is_abstain = abstained or any(m in body.lower() for m in _NOT_FOUND_MARKERS) or "belum cukup" in body.lower()
    phrase = extract_question_echo_phrase(question, language=language)

    if language == "en":
        if is_abstain:
            prefix = f"I apologize, regarding your question about {phrase}, " if phrase else "I apologize, "
        else:
            templates = (
                [
                    f"Gladly, regarding {phrase}, ",
                    f"Regarding your question about {phrase}, ",
                ]
                if phrase
                else ["Gladly, "]
            )
            prefix = _pick(templates, question or body)
        return f"{prefix}{body}"

    # Default: refined, warm Bahasa Indonesia
    if is_abstain:
        prefix = f"Mohon maaf, terkait pertanyaan Anda mengenai {phrase}, " if phrase else "Mohon maaf, "
    else:
        templates = (
            [
                f"Baik, mengenai {phrase}, ",
                f"Dengan senang hati, untuk pertanyaan mengenai {phrase}: ",
                f"Terima kasih atas pertanyaannya mengenai {phrase}, ",
            ]
            if phrase
            else ["Baik, "]
        )
        prefix = _pick(templates, question or body)
    return f"{prefix}{body}"
