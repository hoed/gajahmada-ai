"""
Generation quality gate for native BumbleCore output (Release 2.6, additive).

An early-stage checkpoint can produce syntactically-plausible but meaningless text. Presenting that as
the answer (and silently discarding verified knowledge) is the single biggest cause of irrelevant
replies. This gate decides whether a native generation is *usable as a user-facing answer*; it never
alters the text and never hides that native inference ran (callers keep `neural_used=True`).

Pure heuristics: function-word ratio, repetition, grounding overlap, termination.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

STOPWORDS = frozenset(
    """
    yang dan di ke dari ini itu dengan untuk pada adalah sebagai dalam atau juga oleh karena tentang akan telah sudah
    ada dapat bisa lebih satu mana saya kamu anda kami kita mereka dia ia nya pun lah kah sebuah suatu para bagi
    hingga sampai antara serta agar supaya namun tetapi tapi jika bila maka saat ketika setelah sebelum seperti
    the a an of to in on at for and or is are was were be been being it its this that these those with as by from
    i you he she we they me him her us them my your his our their not no but if then so than too very can will
    just do does did have has had
    """.split()
)

_TOKEN = re.compile(r"[A-Za-zÀ-ɏ0-9]+(?:-[A-Za-z0-9]+)*")


def content_tokens(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN.findall(text or "") if t.lower() not in STOPWORDS and len(t) > 2]


@dataclass
class QualityReport:
    usable: bool
    score: float
    reasons: List[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"usable": self.usable, "score": round(self.score, 3), "reasons": list(self.reasons), "metrics": self.metrics}


def assess_generation_quality(text: str, question: str = "", evidence: str = "") -> QualityReport:
    toks = [t.lower() for t in _TOKEN.findall(text or "")]
    n = len(toks)
    reasons: List[str] = []
    if n < 3:
        return QualityReport(False, 0.0, ["too_short"], {"tokens": n})

    stop_ratio = sum(1 for t in toks if t in STOPWORDS) / n
    distinct = len(set(toks)) / n
    trigrams = [tuple(toks[i : i + 3]) for i in range(n - 2)]
    rep_tri = 1.0 - (len(set(trigrams)) / len(trigrams)) if trigrams else 0.0
    ends_ok = bool(re.search(r"[.!?\"')\]:;…]\s*$", (text or "").strip()))

    score = 1.0
    if n >= 8 and stop_ratio > 0.55:
        score -= 0.55
        reasons.append("function_word_dominated")
    if n >= 8 and distinct < 0.5:
        score -= 0.4
        reasons.append("repetitive_tokens")
    if rep_tri > 0.2:
        score -= 0.35
        reasons.append("repeated_phrases")
    if not ends_ok and n >= 12:
        score -= 0.1
        reasons.append("unterminated")

    overlap = None
    grounding = content_tokens(question) + content_tokens(evidence)
    if grounding:
        gset = set(grounding)
        ctoks = content_tokens(text)
        if ctoks:
            overlap = sum(1 for t in ctoks if t in gset) / len(ctoks)
            q_hit = len(gset.intersection(ctoks)) / max(1, len(set(content_tokens(question)) or gset))
            if overlap < 0.08 and q_hit < 0.2:
                score -= 0.50
                reasons.append("ungrounded_vs_question_or_evidence")

    # Early-stage checkpoints frequently hallucinate synthetic Q&A continuations ("Pertanyaan: ...", "Jawaban: ...")
    if re.search(r"(?i)(?:^|\s)(?:pertanyaan|question|jawaban|answer)\s*:", text or ""):
        score -= 0.55
        reasons.append("prompt_leakage")

    score = max(0.0, min(1.0, score))
    metrics = {
        "tokens": n,
        "stopword_ratio": round(stop_ratio, 3),
        "distinct_ratio": round(distinct, 3),
        "repeated_trigram_ratio": round(rep_tri, 3),
        "grounding_overlap": None if overlap is None else round(overlap, 3),
    }
    return QualityReport(score >= 0.55, score, reasons, metrics)
