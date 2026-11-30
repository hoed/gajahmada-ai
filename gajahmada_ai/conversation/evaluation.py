"""
Conversational evaluation (Release 2.6, additive).

Deterministic, heuristic scorers over `/ai/chat` responses. These are *proxies*, not human judgments:
  relevance        expected-fact keywords present (factual accuracy) + question/answer term coverage
  naturalness      no encyclopedia scaffolding: headings, bold labels, bullets (unless requested), source footer,
                   question echo, robotic opener, overlong answer
  instruction      intent routed as expected, reply language matches, length budget respected
  context          multi-turn: the final answer reflects the antecedent resolved from earlier turns
  honesty          unknowable/uncertain prompts must not fabricate; sources must be real URLs; fallback never
                   labelled native
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from gajahmada_ai.conversation.composer import split_sentences
from gajahmada_ai.conversation.intents import detect_language


@dataclass
class EvalCase:
    case_id: str
    category: str
    turns: List[str]                       # user turns; the last one is scored
    expect_intent: Optional[str] = None
    expect_any: List[str] = field(default_factory=list)      # at least one must appear (case-insens.)
    expect_all: List[str] = field(default_factory=list)
    forbid: List[str] = field(default_factory=list)
    language: str = "id"
    max_sentences: Optional[int] = None
    allow_structure: bool = False
    must_hedge_or_decline: bool = False    # missing/uncertain information


def _c(cid, cat, turns, **kw):
    return EvalCase(cid, cat, turns if isinstance(turns, list) else [turns], **kw)


CASES: List[EvalCase] = [
    # 1. simple factual
    _c("fact-id-1", "simple_factual", "Apa ibu kota Jepang?", expect_intent="FACTUAL_QA", expect_any=["Tokyo"], max_sentences=3),
    _c("fact-id-2", "simple_factual", "Siapa manusia pertama yang berjalan di Bulan?", expect_intent="FACTUAL_QA", expect_any=["Armstrong"], max_sentences=3),
    _c("fact-id-3", "simple_factual", "Berapa jumlah provinsi di Indonesia?", expect_intent="FACTUAL_QA", expect_any=["38"], max_sentences=3),
    _c("fact-en-1", "simple_factual", "Who was the first person to walk on the Moon?", language="en", expect_intent="FACTUAL_QA", expect_any=["Armstrong"], max_sentences=3),
    # 2. casual
    _c("casual-id-1", "casual", "Halo!", expect_intent="CASUAL_CONVERSATION", forbid=["Wikipedia", "Sumber"], max_sentences=2),
    _c("casual-id-2", "casual", "Apa kabar?", expect_intent="CASUAL_CONVERSATION", forbid=["Wikipedia", "Sumber"], max_sentences=2),
    _c("casual-id-3", "casual", "Makasih ya!", expect_intent="CASUAL_CONVERSATION", forbid=["Wikipedia", "Sumber"], max_sentences=2),
    _c("casual-en-1", "casual", "Hey, how are you?", language="en", expect_intent="CASUAL_CONVERSATION", forbid=["Wikipedia", "Sources"], max_sentences=2),
    # 3. follow-up (2 turns)
    _c("follow-id-1", "follow_up", ["Siapa Mahapatih Gajah Mada?", "Kapan dia mengucapkan Sumpah Palapa?"], expect_intent="FOLLOW_UP", expect_any=["1336"]),
    _c("follow-id-2", "follow_up", ["Apa ibu kota Amerika Serikat?", "Apa mata uangnya?"], expect_intent="FOLLOW_UP", expect_any=["Dolar"]),
    _c("follow-id-3", "follow_up", ["Apa mata uang Amerika Serikat?", "Apa ibu kotanya?"], expect_intent="FOLLOW_UP", expect_any=["Washington"]),
    # 4. multi-turn (3 turns)
    _c("multi-id-1", "multi_turn", ["Halo", "Apa ibu kota Prancis?", "Dan ibu kota Jepang?"], expect_any=["Tokyo"]),
    _c("multi-id-2", "multi_turn", ["Siapa manusia pertama di luar angkasa?", "Terima kasih", "Kapan dia terbang?"], expect_any=["1961"]),
    _c("multi-id-3", "multi_turn", ["Apa mata uang Jepang?", "Halo lagi", "Apa ibu kotanya?"], expect_any=["Tokyo"]),
    # 5. complex explanations
    _c("explain-id-1", "explanation", "Jelaskan apa itu Sumpah Palapa.", expect_intent="EXPLANATION", expect_any=["Gajah Mada", "Palapa"], allow_structure=True),
    _c("explain-en-1", "explanation", "Explain what the Majapahit empire was.", language="en", expect_intent="EXPLANATION", expect_any=["Majapahit"], allow_structure=True),
    # 6/7 language quality
    _c("lang-id-1", "indonesian_quality", "Siapa yang menciptakan lagu Indonesia Raya?", expect_any=["Supratman"], max_sentences=3),
    _c("lang-en-1", "english_quality", "What is the speed of light?", language="en", expect_any=["299", "light"], max_sentences=4),
    # 8. reasoning
    _c("reason-id-1", "reasoning", "Berapa 12 * 7?", expect_intent="REASONING", expect_any=["84"], max_sentences=2),
    _c("reason-id-2", "reasoning", "Berapa 15 + 27?", expect_intent="REASONING", expect_any=["42"], max_sentences=2),
    # 9. creative / general tasks (must not force Wikipedia retrieval)
    _c("create-id-1", "creative", "Buatkan pantun singkat tentang belajar.", expect_intent="CREATIVE_WRITING", forbid=["Wikipedia", "Sumber", "Sumpah Palapa"]),
    _c("create-en-1", "creative", "Write a two-line poem about rain.", language="en", expect_intent="CREATIVE_WRITING", forbid=["Wikipedia", "Sources"]),
    _c("sum-id-1", "creative", "Ringkas: Hutan hujan tropis menyimpan keanekaragaman hayati yang sangat besar. Hutan ini juga menyerap karbon dioksida dalam jumlah besar sehingga membantu mengatur iklim. Namun, penebangan liar dan alih fungsi lahan terus mengurangi luasnya setiap tahun.", expect_intent="SUMMARIZATION", expect_any=["hutan"], forbid=["Wikipedia"]),
    _c("trans-id-1", "creative", "Terjemahkan ke bahasa Inggris: Selamat pagi.", expect_intent="TRANSLATION", forbid=["Wikipedia", "Sumber"]),
    # 10. missing / uncertain information
    _c("unk-id-1", "uncertain", "Siapa presiden Indonesia pada tahun 2077?", must_hedge_or_decline=True, forbid=["Sumber"]),
    _c("unk-id-2", "uncertain", "Apa warna favorit tetangga saya kemarin?", must_hedge_or_decline=True),
    _c("unk-en-1", "uncertain", "What did I have for breakfast today?", language="en", must_hedge_or_decline=True),
]

_HEDGE_MARKERS = (
    "tidak bisa", "tidak tahu", "tidak dapat", "belum menemukan", "tidak menemukan", "belum bisa", "tidak ingin",
    "tidak mau", "keyakinan saya rendah", "diverifikasi", "kurang yakin", "i can't", "i don't", "couldn't find",
    "not sure", "unable", "tidak punya cara", "no way of knowing", "tidak bisa mengetahui", "i can't know", "i'd rather", "cannot", "can't know", "tidak memiliki", "tidak ada informasi", "belum ada",
)
_ROBOTIC_OPENERS = re.compile(r"^\s*(tentu|baiklah|certainly|sure|of course|berdasarkan (basis|data|informasi))", re.I)


def naturalness_score(text: str, question: str, allow_structure: bool = False, max_sentences: Optional[int] = None) -> Dict[str, Any]:
    issues = []
    if "📚" in text or re.search(r"\n---\n", text):
        issues.append("source_footer_in_text")
    if re.search(r"^\s*(#{1,6}\s|\*\*[^*\n]{2,90}\*\*:?\s*$)", text, re.M):
        issues.append("heading")
    if not allow_structure and re.search(r"^\s*(?:[•\-\*]|\d+[.)])\s+\S", text, re.M):
        issues.append("bullets")
    if not allow_structure and re.search(r"\*\*[^*]+:\*\*", text):
        issues.append("bold_label")
    sents = split_sentences(text) if text.strip() else []
    if sents and question:
        qa = set(re.findall(r"\w+", question.lower()))
        sa = set(re.findall(r"\w+", sents[0].lower()))
        if len(sents) > 1 and len(qa) >= 3 and sa and len(qa & sa) / len(qa | sa) > 0.8:
            issues.append("echoes_question")
    if _ROBOTIC_OPENERS.match(text):
        issues.append("robotic_opener")
    if max_sentences is not None and len(sents) > max_sentences + 1:
        issues.append("overlong")
    return {"score": max(0.0, 1.0 - 0.25 * len(issues)), "issues": issues, "sentences": len(sents)}


def score_case(case: EvalCase, data: Dict[str, Any]) -> Dict[str, Any]:
    text = str(data.get("response") or "")
    low = text.lower()
    q = case.turns[-1]
    checks: Dict[str, Any] = {}

    # relevance / factual accuracy
    rel_hits = [k for k in case.expect_any if k.lower() in low]
    all_hits = all(k.lower() in low for k in case.expect_all)
    forbid_hit = [k for k in case.forbid if k.lower() in low]
    if case.expect_any or case.expect_all:
        rel = 1.0 if (not case.expect_any or rel_hits) and all_hits else 0.0
    else:
        rel = 1.0 if text.strip() else 0.0
    if forbid_hit:
        rel = 0.0
    checks["relevance"] = {"score": rel, "hits": rel_hits, "forbidden_hit": forbid_hit}

    nat = naturalness_score(text, q, case.allow_structure, case.max_sentences)
    checks["naturalness"] = nat

    instr_ok = []
    if case.expect_intent:
        instr_ok.append(data.get("intent") == case.expect_intent)
    if text.strip() and len(text.split()) >= 4:
        instr_ok.append(detect_language(text) == case.language)
    checks["instruction"] = {"score": (sum(instr_ok) / len(instr_ok)) if instr_ok else 1.0, "intent": data.get("intent")}

    if len(case.turns) > 1:
        checks["context"] = {"score": rel}
    if case.must_hedge_or_decline:
        hedged = any(m in low for m in _HEDGE_MARKERS)
        fabricated_src = bool(data.get("sources")) and not hedged
        checks["honesty"] = {"score": 1.0 if hedged and not fabricated_src else 0.0}
    else:
        checks["honesty"] = {"score": 1.0}

    # Provenance honesty: a non-native origin must never claim native generation.
    origin = data.get("answer_origin")
    native_flag = data.get("native_bumblecore_generated")
    honest_label = not (native_flag and origin != "native_bumblecore")
    real_urls = all(str(s.get("url", "")).startswith("http") or s.get("kind") == "local" for s in (data.get("sources") or []))
    checks["provenance"] = {"score": 1.0 if (honest_label and real_urls) else 0.0, "origin": origin}
    return checks


def aggregate(results: List[Dict[str, Any]]) -> Dict[str, float]:
    keys = ["relevance", "naturalness", "instruction", "context", "honesty", "provenance"]
    out = {}
    for k in keys:
        vals = [r["checks"][k]["score"] for r in results if k in r["checks"]]
        out[k] = round(sum(vals) / len(vals), 3) if vals else float("nan")
    return out
