"""
GajahMada GNNM — Multilingual & Code Language Classifier (`language_classifier.py`, Release 2.6).

Extends the foundational ID/EN hints in `gajahmada_ai.gnnm.bumblecore.data_pipeline`
to classify:
- Natural languages: Indonesian (`id`), English (`en`), Malay (`ms`), Javanese (`jv`),
  Sundanese (`su`), Mixed (`mixed`), or non-Latin scripts (`ar`, `zh`, `ja`, `other`).
- Programming languages: `python`, `javascript`, `typescript`, `cpp`, `sql`, `code_general`.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

_LEXICONS: Dict[str, set[str]] = {
    "id": {
        "yang", "dan", "di", "dari", "untuk", "dengan", "adalah", "pada", "dalam",
        "ini", "itu", "tidak", "akan", "oleh", "sebagai", "atau", "juga", "karena",
        "dapat", "telah", "bahwa", "indonesia", "tersebut", "lebih", "merupakan",
    },
    "en": {
        "the", "and", "of", "to", "in", "is", "for", "with", "that", "this",
        "from", "are", "was", "were", "have", "has", "which", "their", "would",
        "about", "between", "through", "because", "while",
    },
    "ms": {
        "kerana", "daripada", "kepada", "ialah", "mereka", "tetapi", "bagaimanapun",
        "mengikut", "kerajaan", "malaysia", "boleh", "selepas", "sebelum", "sahaja",
    },
    "jv": {
        "ingkang", "punika", "wonten", "saking", "kagem", "menika", "sampun",
        "dereng", "boten", "mboten", "piyambakipun", "panjenengan", "kula", "ing",
    },
    "su": {
        "anjeun", "abdi", "kumaha", "ieu", "eta", "pikeun", "sareng", "henteu",
        "teu", "oge", "tina", "kana", "anu", "urang", "manehna", "nyarios",
    },
}

_CODE_PATTERNS: List[tuple[str, re.Pattern[str]]] = [
    ("typescript", re.compile(r"\b(?:interface\s+[A-Z]\w*|type\s+[A-Z]\w*\s*=|:\s*(?:string|number|boolean|Readonly<))")),
    ("python", re.compile(r"(?:^\s*def\s+\w+\s*\(|^\s*class\s+\w+.*:|^\s*from\s+[\w.]+\s+import\s+|\bif\s+__name__\s*==)", re.MULTILINE)),
    ("cpp", re.compile(r"(?:^\s*#include\s*<[\w./]+>|\bstd::\w+|\bint\s+main\s*\()", re.MULTILINE)),
    ("sql", re.compile(r"\bSELECT\s+.+\s+FROM\s+\w+(?:\s+WHERE\b|\s+JOIN\b|\s+GROUP\s+BY\b)", re.IGNORECASE | re.DOTALL)),
    ("javascript", re.compile(r"(?:\bconst\s+\w+\s*=\s*(?:async\s*)?\(|\bfunction\s+\w+\s*\(|\bmodule\.exports\b|\bconsole\.log\s*\()")),
]


class LanguageClassifier:
    """Fast deterministic natural & programming language classifier for GNNM curation."""

    def classify(self, text: str, declared_language: Optional[str] = None) -> Dict[str, Any]:
        sample = (text or "")[:4096]
        if not sample.strip():
            return {
                "language": "unknown",
                "is_code": False,
                "programming_language": None,
                "confidence": 0.0,
                "script": "empty",
            }

        # 1. Check programming language signatures
        for prog_lang, pat in _CODE_PATTERNS:
            if pat.search(sample):
                return {
                    "language": declared_language or "en",
                    "is_code": True,
                    "programming_language": prog_lang,
                    "confidence": 0.9,
                    "script": "code",
                }

        # 2. Script inspection
        arabic_chars = sum(1 for c in sample if "\u0600" <= c <= "\u06ff")
        cjk_chars = sum(1 for c in sample if "\u4e00" <= c <= "\u9fff")
        latin_chars = sum(1 for c in sample if ("a" <= c.lower() <= "z"))
        if arabic_chars > latin_chars and arabic_chars >= 8:
            return {"language": "ar", "is_code": False, "programming_language": None, "confidence": 0.85, "script": "arabic"}
        if cjk_chars > latin_chars and cjk_chars >= 8:
            return {"language": "zh", "is_code": False, "programming_language": None, "confidence": 0.85, "script": "cjk"}

        # 3. Stopword lexicon scoring across ID / EN / MS / JV / SU
        tokens = re.findall(r"[a-z]+", sample.lower())
        if not tokens:
            return {
                "language": declared_language or "unknown",
                "is_code": False,
                "programming_language": None,
                "confidence": 0.2,
                "script": "non_alpha",
            }

        scores: Dict[str, int] = {
            lg: sum(1 for w in tokens if w in vocab)
            for lg, vocab in _LEXICONS.items()
        }
        # Disambiguate Indonesian vs Malay when shared words occur without exclusive MS markers
        if scores["id"] > 0 and scores["ms"] > 0 and scores["id"] >= scores["ms"]:
            ms_exclusive = sum(1 for w in tokens if w in {"kerana", "daripada", "ialah", "kerajaan", "boleh", "sahaja"})
            if ms_exclusive == 0:
                scores["ms"] = 0

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_lang, best_hits = ranked[0]
        second_lang, second_hits = ranked[1]

        if best_hits == 0:
            return {
                "language": declared_language or "unknown",
                "is_code": False,
                "programming_language": None,
                "confidence": 0.25,
                "script": "latin",
            }

        # Balanced bilingual prose -> "mixed"
        if second_hits >= 2 and (second_hits / max(1, best_hits)) >= 0.55 and {best_lang, second_lang} <= {"id", "en"}:
            return {
                "language": "mixed",
                "is_code": False,
                "programming_language": None,
                "confidence": round(min(0.95, (best_hits + second_hits) / max(4, len(tokens) * 0.25)), 3),
                "script": "latin",
            }

        conf = round(min(0.98, max(0.45, best_hits / max(2.0, len(tokens) * 0.15))), 3)
        return {
            "language": best_lang,
            "is_code": False,
            "programming_language": None,
            "confidence": conf,
            "script": "latin",
        }
