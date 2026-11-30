"""
Conversation memory (Release 2.6, additive).

Short-term *dialogue* memory only. It is deliberately separate from:
- the Knowledge Engine / RAG (external, provenance-tracked evidence), and
- the 5-tier persistent MemoryManager (long-term, signed, governed).

Nothing stored here is ever written to RAG, the ledger, or shared across sessions.
Sessions are namespaced by (actor, session_id), bounded (LRU + TTL), and held in process memory
(on Vercel serverless the client may also resend `history`, which seeds an empty session).
"""
from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence

from gajahmada_ai.conversation.intents import ConversationIntent, detect_language
from gajahmada_ai.conversation.quality import STOPWORDS

MAX_TURNS = 40
MAX_TURN_CHARS = 4000
MAX_SESSIONS = 512
SESSION_TTL_SEC = 3600
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_\-\.]{8,64}$")

_Q_WORDS = {
    "apa", "siapa", "kapan", "dimana", "mana", "bagaimana", "mengapa", "kenapa", "berapa", "apakah", "jelaskan",
    "ceritakan", "sebutkan", "tolong", "dong", "sih", "what", "who", "when", "where", "how", "why", "which",
    "tell", "explain", "please", "lalu", "terus", "kemudian", "kalau", "dia", "itu", "ini", "mereka",
}
_PRONOUN_RE = re.compile(
    r"\b(dia|ia|mereka|itu|ini|beliau|he|she|they|it|that|this|them|him|her|his|their|its)\b|\b\w{3,}nya\b", re.I
)
_STANDALONE_PRONOUN_RE = re.compile(r"\b(dia|ia|beliau|mereka|itu|ini|he|she|they|it|that|this|them|him|her)\b", re.I)
_NYA_WORDS = {"kenapanya", "bagaimananya", "apanya", "sebenarnya", "biasanya", "akhirnya", "sebaiknya", "rupanya", "ternyata", "tentunya", "memangnya"}
_VAGUE_RE = re.compile(r"(mengapa demikian|kenapa begitu|kenapa bisa begitu|yang tadi|lebih lanjut|why is that|tell me more|elaborate)", re.I)


@dataclass
class Turn:
    role: str            # "user" | "assistant"
    text: str
    intent: Optional[str] = None
    topic: Optional[str] = None
    entity: Optional[str] = None
    ts: float = field(default_factory=time.time)


@dataclass
class ResolvedQuery:
    original: str
    standalone: str
    used_history: bool
    antecedent: Optional[str] = None
    reason: str = "isolated"


class ConversationSession:
    def __init__(self, key: str):
        self.key = key
        self.turns: Deque[Turn] = deque(maxlen=MAX_TURNS)
        self.summary: str = ""
        self.last_touch = time.time()

    @property
    def has_history(self) -> bool:
        return any(t.role == "user" for t in self.turns)

    def last_topic(self) -> Optional[str]:
        for t in reversed(self.turns):
            if t.role == "user" and t.topic:
                return t.topic
        return None

    def last_entity(self) -> Optional[str]:
        for t in reversed(self.turns):
            if t.role == "user" and t.entity:
                return t.entity
        return None

    def last_answer(self) -> str:
        for t in reversed(self.turns):
            if t.role == "assistant":
                return t.text
        return ""


def extract_topic(text: str) -> Optional[str]:
    """Topic noun-phrase of a user message: strip interrogatives/function words, keep order."""
    toks = re.findall(r"[A-Za-zÀ-ɏ0-9][A-Za-zÀ-ɏ0-9\-']*", text or "")
    keep = [t for t in toks if t.lower() not in _Q_WORDS and t.lower() not in STOPWORDS]
    if not keep:
        return None
    phrase = " ".join(keep[:8]).strip()
    return phrase or None


_ENT_RE = re.compile(r"\b[A-Z][\w'\-]*(?:\s+(?:[A-Z][\w'\-]*|bin|binti|al|el|van|de|von|of|the))*")


def extract_entity(text: str) -> Optional[str]:
    """First proper-noun phrase (capitalized run) that is not just a sentence-initial question word."""
    for m in _ENT_RE.finditer(text or ""):
        words = [w for w in m.group(0).split() if w.lower() not in _Q_WORDS and w.lower() not in STOPWORDS]
        if words:
            ent = " ".join(words).strip()
            if len(ent) > 2:
                return ent
    return None


def _clip(s: str, n: int) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [p.strip() for p in parts if p and p.strip()]


class ConversationMemoryStore:
    def __init__(self, max_sessions: int = MAX_SESSIONS, ttl_sec: int = SESSION_TTL_SEC):
        self._sessions: "OrderedDict[str, ConversationSession]" = OrderedDict()
        self._lock = threading.Lock()
        self.max_sessions = max_sessions
        self.ttl_sec = ttl_sec

    # ── session handling ────────────────────────────────────────────────
    @staticmethod
    def make_key(actor: str, session_id: Optional[str]) -> Optional[str]:
        if not session_id or not SESSION_ID_RE.match(session_id):
            return None
        return hashlib.sha256(f"{actor}|{session_id}".encode()).hexdigest()[:32]

    def _evict(self) -> None:
        now = time.time()
        for k in [k for k, s in self._sessions.items() if now - s.last_touch > self.ttl_sec]:
            self._sessions.pop(k, None)
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)

    def get_or_create(self, key: str) -> ConversationSession:
        with self._lock:
            s = self._sessions.get(key)
            if s is None:
                s = ConversationSession(key)
                self._sessions[key] = s
            s.last_touch = time.time()
            self._sessions.move_to_end(key)
            self._evict()  # after insert so the bound is exact; the touched session is newest and survives
            return s

    def clear(self, key: str) -> None:
        with self._lock:
            self._sessions.pop(key, None)

    def seed_from_history(self, session: ConversationSession, history: Optional[Sequence[Dict[str, Any]]]) -> None:
        """Seed an empty session from client-provided history (stateless/serverless clients)."""
        if session.turns or not history:
            return
        for item in list(history)[-20:]:
            if not isinstance(item, dict):
                continue
            role = "assistant" if str(item.get("role", "")).lower() in ("assistant", "ai", "bot") else "user"
            text = _clip(str(item.get("content") or item.get("text") or ""), MAX_TURN_CHARS)
            if text:
                session.turns.append(
                    Turn(role=role, text=text, topic=extract_topic(text) if role == "user" else None,
                         entity=extract_entity(text) if role == "user" else None)
                )

    # ── turn recording ──────────────────────────────────────────────────
    def record_turn(
        self, session: ConversationSession, user_text: str, assistant_text: str, intent: ConversationIntent,
        resolved_text: Optional[str] = None,
    ) -> None:
        """Record a completed exchange. Small talk never overwrites the antecedent used by later follow-ups."""
        informational = intent not in (ConversationIntent.CASUAL_CONVERSATION,)
        basis = resolved_text or user_text
        topic = extract_topic(basis) if informational else None
        # A question without its own proper noun ("Siapa ...?") is referred to via its answer ("dia" = answer entity).
        entity = (extract_entity(basis) or extract_entity(assistant_text)) if informational else None
        with self._lock:
            session.turns.append(Turn("user", _clip(user_text, MAX_TURN_CHARS), intent.value, topic, entity))
            session.turns.append(Turn("assistant", _clip(assistant_text, MAX_TURN_CHARS), intent.value))
            session.last_touch = time.time()
            self._maybe_summarize(session)

    # ── follow-up reference resolution ──────────────────────────────────
    def resolve(self, session: Optional[ConversationSession], text: str, intent: ConversationIntent) -> ResolvedQuery:
        """Rewrite a follow-up into a standalone query (deterministic; never calls a model)."""
        original = (text or "").strip()
        if session is None or not session.has_history or intent != ConversationIntent.FOLLOW_UP:
            return ResolvedQuery(original, original, False)
        antecedent = session.last_entity() or session.last_topic()
        if not antecedent:
            return ResolvedQuery(original, original, False, reason="no_antecedent")

        if _VAGUE_RE.search(original):
            return ResolvedQuery(original, f"{original} (mengenai: {antecedent})", True, antecedent, "vague_reference")

        # "-nya" clitic: "mata uangnya" -> "mata uang <antecedent>"
        nya = re.search(r"\b(\w{2,}?)nya\b", original, re.I)
        if nya and nya.group(0).lower() not in _NYA_WORDS:
            standalone = re.sub(r"\b(\w{2,}?)nya\b", lambda m: f"{m.group(1)} {antecedent}", original, count=1, flags=re.I)
            return ResolvedQuery(original, standalone, True, antecedent, "nya_clitic")

        pron = _STANDALONE_PRONOUN_RE.search(original)
        if pron:
            standalone = _STANDALONE_PRONOUN_RE.sub(antecedent, original, count=1)
            return ResolvedQuery(original, standalone, True, antecedent, "pronoun_substitution")

        # No pronoun: if the message names its own entity it is already self-contained ("Dan ibu kota Jepang?").
        if extract_entity(original):
            return ResolvedQuery(original, original, False, reason="self_contained")
        return ResolvedQuery(original, f"{antecedent}: {original}", True, antecedent, "topic_prefix")

    # ── context selection for the model prompt ──────────────────────────
    def build_context(self, session: Optional[ConversationSession], query: str = "", budget_chars: int = 1200) -> str:
        """Most relevant recent turns within a char budget, plus rolling summary of older turns."""
        if session is None or not session.turns:
            return ""
        qtoks = {t for t in re.findall(r"\w{4,}", query.lower())}
        recent = list(session.turns)[-6:]
        older = list(session.turns)[:-6]
        picked: List[Turn] = list(recent)
        # Pull in older turns that share vocabulary with the current query (relevant-context selection).
        for t in reversed(older):
            if qtoks and qtoks.intersection(re.findall(r"\w{4,}", t.text.lower())):
                picked.insert(0, t)
                if len(picked) >= 10:
                    break
        lines = [f"{'Pengguna' if t.role == 'user' else 'Asisten'}: {_clip(t.text, 280)}" for t in picked]
        block = "\n".join(lines)
        if session.summary:
            block = f"Ringkasan percakapan sebelumnya: {session.summary}\n{block}"
        if len(block) > budget_chars:
            block = block[-budget_chars:]
            block = block[block.find("\n") + 1 :] if "\n" in block else block
        return block

    # ── summarization when long ─────────────────────────────────────────
    def _maybe_summarize(self, session: ConversationSession, threshold_turns: int = 24, keep_recent: int = 8) -> None:
        if len(session.turns) < threshold_turns:
            return
        turns = list(session.turns)
        old, recent = turns[:-keep_recent], turns[-keep_recent:]
        user_topics = [t.topic for t in old if t.role == "user" and t.topic]
        seen, uniq = set(), []
        for tp in user_topics:
            if tp.lower() not in seen:
                seen.add(tp.lower())
                uniq.append(tp)
        lang = detect_language(" ".join(t.text for t in old if t.role == "user")[:400])
        lead = "Topik yang telah dibahas: " if lang == "id" else "Topics discussed so far: "
        extra = ""
        if session.summary:
            extra = _clip(session.summary, 300) + " | "
        session.summary = _clip(extra + lead + "; ".join(uniq[-8:]), 600)
        session.turns.clear()
        session.turns.extend(recent)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"sessions": len(self._sessions), "turns": sum(len(s.turns) for s in self._sessions.values())}
