"""
GajahMada GNNM — Configurable Data Quality Engine (`quality_filter.py`, Release 2.6).

Audits and filters pretraining documents and multi-format SFT conversations across:
- Empty text (`EMPTY_TEXT`)
- Broken encoding (`BROKEN_ENCODING`)
- Excessive HTML artifacts (`EXCESSIVE_HTML_ARTIFACTS`)
- Excessive noise / non-printable / symbol flood (`EXCESSIVE_NOISE`)
- Spam & URL floods (`SPAM_DETECTED`)
- Repeated character / token sequences (`REPEATED_CHAR_SEQUENCE`)
- Low-information text (`LOW_INFORMATION_TEXT`)
- Malformed conversations & invalid instruction-response pairs (`SFT_*`)
- Language mismatch (`LANGUAGE_MISMATCH`)
- Configurable extreme length bounds (`EXTREMELY_SHORT`, `EXTREMELY_LONG`)
- PII & sensitive secret redaction (`pii_redactions`)

Preserves full before-and-after statistics so curation decisions are completely auditable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Set

from gajahmada_ai.gnnm.bumblecore.data_pipeline import compute_quality_score
from gajahmada_ai.gnnm.data.huggingface.language_classifier import LanguageClassifier
from gajahmada_ai.gnnm.data.huggingface.normalizer import SFTFormatNormalizer, TextNormalizer

_REPEATED_CHAR_RE = re.compile(r"(.)\1{15,}")
_URL_RE = re.compile(r"https?://\S+", flags=re.IGNORECASE)
_SPAM_PHRASES_RE = re.compile(
    r"\b(?:click here now|buy viagra|free bitcoin|casino bonus|slot gacor|judol|togel online|subscribe now!!!)\b",
    flags=re.IGNORECASE,
)


@dataclass
class QualityFilterConfig:
    """Configurable, auditable thresholds for GNNM data quality filtering."""

    min_chars: int = 24
    max_chars: int = 200_000
    min_words: int = 4
    min_quality_score: float = 0.45
    min_unique_word_ratio: float = 0.20
    max_symbol_noise_ratio: float = 0.45
    max_html_tags_before_reject: int = 40
    max_urls_per_kb: float = 8.0
    allowed_languages: Optional[Set[str]] = None
    allow_code: bool = True
    strip_html: bool = True
    redact_pii: bool = True


@dataclass
class QualityAuditStats:
    """Before-and-after dataset filtering telemetry."""

    raw_records: int = 0
    accepted_records: int = 0
    rejected_records: int = 0
    raw_chars_total: int = 0
    accepted_chars_total: int = 0
    pii_redactions_total: int = 0
    quality_score_sum_before: float = 0.0
    quality_score_sum_after: float = 0.0
    rejection_reasons: Dict[str, int] = field(default_factory=dict)
    language_counts: Dict[str, int] = field(default_factory=dict)

    def record_rejection(self, reason: str) -> None:
        self.rejected_records += 1
        self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + 1

    def snapshot(self) -> Dict[str, Any]:
        return {
            "raw_records": self.raw_records,
            "accepted_records": self.accepted_records,
            "rejected_records": self.rejected_records,
            "acceptance_rate": round(self.accepted_records / max(1, self.raw_records), 4),
            "raw_chars_total": self.raw_chars_total,
            "accepted_chars_total": self.accepted_chars_total,
            "pii_redactions_total": self.pii_redactions_total,
            "avg_quality_score_before": round(self.quality_score_sum_before / max(1, self.raw_records), 4),
            "avg_quality_score_after": round(self.quality_score_sum_after / max(1, self.accepted_records), 4),
            "rejection_reasons": dict(self.rejection_reasons),
            "language_counts": dict(self.language_counts),
        }


class DataQualityEngine:
    """Auditable data quality inspector and filter for pretraining prose, code, and SFT conversations."""

    def __init__(self, config: Optional[QualityFilterConfig] = None):
        self.cfg = config or QualityFilterConfig()
        self.normalizer = TextNormalizer(
            strip_html=self.cfg.strip_html,
            enable_pii_redaction=self.cfg.redact_pii,
            preserve_newlines=True,
        )
        self.sft_normalizer = SFTFormatNormalizer(
            TextNormalizer(strip_html=False, enable_pii_redaction=self.cfg.redact_pii, preserve_newlines=True)
        )
        self.lang_classifier = LanguageClassifier()
        self.stats = QualityAuditStats()

    def evaluate_text(
        self,
        raw_text: Any,
        declared_language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Validate, normalize, and score a single pretraining document."""
        self.stats.raw_records += 1
        if not isinstance(raw_text, str) or not raw_text.strip():
            self.stats.record_rejection("EMPTY_TEXT")
            return {"accepted": False, "reason": "EMPTY_TEXT", "text": "", "quality_score": 0.0}

        self.stats.raw_chars_total += len(raw_text)
        raw_q = compute_quality_score(raw_text)
        self.stats.quality_score_sum_before += raw_q

        # Classify code vs prose first so code syntax `<T>` is not stripped as HTML
        pre_lang = self.lang_classifier.classify(raw_text, declared_language=declared_language)
        is_code = bool(pre_lang["is_code"])
        if is_code and not self.cfg.allow_code:
            self.stats.record_rejection("CODE_DISALLOWED_BY_CONFIG")
            return {"accepted": False, "reason": "CODE_DISALLOWED_BY_CONFIG", "text": "", "quality_score": raw_q}

        enc_diag = self.normalizer.inspect_encoding_and_html(raw_text)
        if enc_diag["broken_encoding"]:
            self.stats.record_rejection("BROKEN_ENCODING")
            return {"accepted": False, "reason": "BROKEN_ENCODING", "text": "", "quality_score": raw_q}
        if not is_code and enc_diag["html_tag_hits"] > self.cfg.max_html_tags_before_reject:
            self.stats.record_rejection("EXCESSIVE_HTML_ARTIFACTS")
            return {"accepted": False, "reason": "EXCESSIVE_HTML_ARTIFACTS", "text": "", "quality_score": raw_q}

        clean, norm_diag = self.normalizer.normalize(raw_text, is_code=is_code)
        self.stats.pii_redactions_total += int(norm_diag["pii_redactions"])

        if not clean:
            self.stats.record_rejection("EMPTY_AFTER_NORMALIZATION")
            return {"accepted": False, "reason": "EMPTY_AFTER_NORMALIZATION", "text": "", "quality_score": 0.0}

        if len(clean) < self.cfg.min_chars:
            self.stats.record_rejection("EXTREMELY_SHORT")
            return {"accepted": False, "reason": "EXTREMELY_SHORT", "text": clean, "quality_score": raw_q}
        if len(clean) > self.cfg.max_chars:
            self.stats.record_rejection("EXTREMELY_LONG")
            return {"accepted": False, "reason": "EXTREMELY_LONG", "text": "", "quality_score": raw_q}

        if _REPEATED_CHAR_RE.search(clean):
            self.stats.record_rejection("REPEATED_CHAR_SEQUENCE")
            return {"accepted": False, "reason": "REPEATED_CHAR_SEQUENCE", "text": clean, "quality_score": 0.1}

        if _SPAM_PHRASES_RE.search(clean):
            self.stats.record_rejection("SPAM_DETECTED")
            return {"accepted": False, "reason": "SPAM_DETECTED", "text": clean, "quality_score": 0.05}

        url_hits = len(_URL_RE.findall(clean))
        kb = max(0.25, len(clean) / 1024.0)
        if url_hits >= 3 and (url_hits / kb) > self.cfg.max_urls_per_kb:
            self.stats.record_rejection("SPAM_URL_FLOOD")
            return {"accepted": False, "reason": "SPAM_URL_FLOOD", "text": clean, "quality_score": 0.1}

        words = clean.split()
        if len(words) < self.cfg.min_words:
            self.stats.record_rejection("LOW_WORD_COUNT")
            return {"accepted": False, "reason": "LOW_WORD_COUNT", "text": clean, "quality_score": 0.1}

        # Symbol / noise ratio check (relaxed for code where brackets/operators are meaningful)
        alnum_space = sum(1 for c in clean if c.isalnum() or c.isspace())
        symbol_ratio = 1.0 - (alnum_space / max(1, len(clean)))
        max_noise = min(0.70, self.cfg.max_symbol_noise_ratio + 0.20) if is_code else self.cfg.max_symbol_noise_ratio
        if symbol_ratio > max_noise:
            self.stats.record_rejection("EXCESSIVE_NOISE")
            return {"accepted": False, "reason": "EXCESSIVE_NOISE", "text": clean, "quality_score": 0.15}

        unique_ratio = len({w.lower() for w in words}) / max(1, len(words))
        min_uniq = max(0.08, self.cfg.min_unique_word_ratio * 0.5) if is_code else self.cfg.min_unique_word_ratio
        if unique_ratio < min_uniq:
            self.stats.record_rejection("LOW_INFORMATION_TEXT")
            return {"accepted": False, "reason": "LOW_INFORMATION_TEXT", "text": clean, "quality_score": 0.2}

        q_after = max(compute_quality_score(clean), 0.75 if is_code else 0.0)
        if q_after < self.cfg.min_quality_score:
            self.stats.record_rejection("LOW_QUALITY_SCORE")
            return {"accepted": False, "reason": "LOW_QUALITY_SCORE", "text": clean, "quality_score": q_after}

        lang_info = self.lang_classifier.classify(clean, declared_language=declared_language)
        det_lang = str(lang_info["language"])
        if self.cfg.allowed_languages is not None and not is_code:
            if det_lang not in self.cfg.allowed_languages:
                self.stats.record_rejection("LANGUAGE_MISMATCH")
                return {
                    "accepted": False,
                    "reason": "LANGUAGE_MISMATCH",
                    "detected_language": det_lang,
                    "text": clean,
                    "quality_score": q_after,
                }

        self.stats.accepted_records += 1
        self.stats.accepted_chars_total += len(clean)
        self.stats.quality_score_sum_after += q_after
        lang_key = lang_info["programming_language"] if is_code and lang_info["programming_language"] else det_lang
        self.stats.language_counts[lang_key] = self.stats.language_counts.get(lang_key, 0) + 1

        return {
            "accepted": True,
            "reason": None,
            "text": clean,
            "quality_score": round(q_after, 4),
            "language": det_lang,
            "is_code": is_code,
            "programming_language": lang_info["programming_language"],
            "pii_redactions": int(norm_diag["pii_redactions"]),
        }

    def evaluate_sft_record(self, raw_record: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and normalize a multi-format SFT instruction/conversation record."""
        self.stats.raw_records += 1
        messages, err, meta = self.sft_normalizer.normalize_record(raw_record)
        if err or not messages:
            reason = f"SFT_{err or 'INVALID'}"
            self.stats.record_rejection(reason)
            return {"accepted": False, "reason": reason, "messages": None, "quality_score": 0.0}

        joined_assistant = "\n".join(m["content"] for m in messages if m["role"] == "assistant")
        joined_all = "\n".join(m["content"] for m in messages)
        self.stats.raw_chars_total += len(joined_all)
        q_score = compute_quality_score(joined_all)
        self.stats.quality_score_sum_before += q_score

        if len(joined_assistant.strip()) < 2:
            self.stats.record_rejection("INVALID_INSTRUCTION_RESPONSE")
            return {"accepted": False, "reason": "INVALID_INSTRUCTION_RESPONSE", "messages": None, "quality_score": 0.0}
        if _REPEATED_CHAR_RE.search(joined_assistant) or _SPAM_PHRASES_RE.search(joined_assistant):
            self.stats.record_rejection("SFT_SPAM_OR_REPETITION")
            return {"accepted": False, "reason": "SFT_SPAM_OR_REPETITION", "messages": None, "quality_score": 0.1}

        lang_info = self.lang_classifier.classify(joined_all, declared_language=raw_record.get("language"))
        det_lang = str(lang_info["language"])
        if self.cfg.allowed_languages is not None and not lang_info["is_code"]:
            if det_lang not in self.cfg.allowed_languages:
                self.stats.record_rejection("LANGUAGE_MISMATCH")
                return {"accepted": False, "reason": "LANGUAGE_MISMATCH", "messages": None, "quality_score": q_score}

        eff_q = max(q_score, 0.65)
        self.stats.accepted_records += 1
        self.stats.accepted_chars_total += len(joined_all)
        self.stats.pii_redactions_total += int(meta.get("pii_redactions", 0))
        self.stats.quality_score_sum_after += eff_q
        self.stats.language_counts[det_lang] = self.stats.language_counts.get(det_lang, 0) + 1

        return {
            "accepted": True,
            "reason": None,
            "messages": messages,
            "source_schema": meta.get("source_schema"),
            "quality_score": round(eff_q, 4),
            "language": det_lang,
            "pii_redactions": int(meta.get("pii_redactions", 0)),
        }
