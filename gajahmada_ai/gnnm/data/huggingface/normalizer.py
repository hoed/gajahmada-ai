"""
GajahMada GNNM — Text & Multi-Format SFT Normalizer (`normalizer.py`, Release 2.6).

Reuses `redact_pii()` from `gajahmada_ai.gnnm.bumblecore.data_pipeline` and adds:
- Broken encoding / mojibake detection (`\ufffd`, NUL/control bytes, UTF-8-as-Latin1 artifacts)
- Safe HTML script/style/tag stripping & HTML entity unescaping (with code-safe mode)
- Unicode NFC normalization & structured whitespace cleanup
- Multi-format SFT normalizer supporting:
  1. `instruction` / optional `input` / `response` (or `output`)
  2. `question` / `answer`
  3. `messages` (`[{"role": "system"|"user"|"assistant", "content": "..."}]`)
  4. `conversations` (`[{"from": "human"|"gpt"|"system", "value": "..."}]`)
"""
from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Optional, Tuple
import unicodedata

from gajahmada_ai.gnnm.bumblecore.data_pipeline import redact_pii

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MOJIBAKE_RE = re.compile(r"(?:Ã[\x80-\xbf]|â€™|â€œ|â€\x9d|Ã¢â‚¬|ï¿½)")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", flags=re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"</?(?:div|span|p|br|hr|table|tr|td|th|ul|ol|li|a|img|h[1-6]|body|html|head|meta|link|nav|footer|header|section|article|iframe|form|input|button)\b[^>]*>", flags=re.IGNORECASE)

_ROLE_ALIASES = {
    "system": "system",
    "sys": "system",
    "user": "user",
    "human": "user",
    "prompter": "user",
    "question": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "bot": "assistant",
    "model": "assistant",
    "answer": "assistant",
}


class TextNormalizer:
    """Deterministic Unicode, HTML, encoding, and PII normalizer for GNNM corpora."""

    def __init__(self, strip_html: bool = True, enable_pii_redaction: bool = True, preserve_newlines: bool = True):
        self.strip_html = bool(strip_html)
        self.enable_pii_redaction = bool(enable_pii_redaction)
        self.preserve_newlines = bool(preserve_newlines)

    def inspect_encoding_and_html(self, text: str) -> Dict[str, Any]:
        replacement_chars = text.count("\ufffd")
        control_chars = len(_CONTROL_CHAR_RE.findall(text))
        mojibake_hits = len(_MOJIBAKE_RE.findall(text))
        html_tag_hits = len(_HTML_TAG_RE.findall(text)) + len(_SCRIPT_STYLE_RE.findall(text))
        broken = (replacement_chars > 0) or (control_chars > 2) or (mojibake_hits >= 3)
        return {
            "broken_encoding": broken,
            "replacement_chars": replacement_chars,
            "control_chars": control_chars,
            "mojibake_hits": mojibake_hits,
            "html_tag_hits": html_tag_hits,
        }

    def normalize(self, text: str, is_code: bool = False) -> Tuple[str, Dict[str, Any]]:
        diag = self.inspect_encoding_and_html(text or "")
        out = unicodedata.normalize("NFC", text or "")
        out = _CONTROL_CHAR_RE.sub("", out)

        if self.strip_html and not is_code and diag["html_tag_hits"] > 0:
            out = _SCRIPT_STYLE_RE.sub(" ", out)
            out = _HTML_TAG_RE.sub(" ", out)
            out = html.unescape(out)

        pii_count = 0
        if self.enable_pii_redaction:
            out, pii_count = redact_pii(out)

        if is_code or self.preserve_newlines:
            out = out.replace("\r\n", "\n").replace("\r", "\n")
            out = re.sub(r"[ \t]+\n", "\n", out)
            out = re.sub(r"\n{3,}", "\n\n", out)
            if not is_code:
                out = re.sub(r"[ \t]{2,}", " ", out)
            out = out.strip()
        else:
            out = re.sub(r"\s+", " ", out).strip()

        diag["pii_redactions"] = pii_count
        return out, diag


class SFTFormatNormalizer:
    """Normalizes heterogeneous Hugging Face instruction/chat schemas into canonical GNNM `messages`."""

    def __init__(self, text_normalizer: Optional[TextNormalizer] = None):
        self.norm = text_normalizer or TextNormalizer(strip_html=False, enable_pii_redaction=True, preserve_newlines=True)

    def normalize_record(self, raw: Dict[str, Any]) -> Tuple[Optional[List[Dict[str, str]]], Optional[str], Dict[str, Any]]:
        """
        Convert a raw SFT dict into `[{"role": "system"|"user"|"assistant", "content": "..."}]`.
        Returns `(messages, error_code_or_none, metadata)`.
        """
        if not isinstance(raw, dict):
            return None, "NOT_A_DICT", {}

        pii_total = 0
        source_schema = "unknown"
        turns_raw: List[Tuple[str, str]] = []

        # Format 1 & 2: Chat `messages` or ShareGPT `conversations`
        if isinstance(raw.get("messages"), list):
            source_schema = "messages"
            for m in raw["messages"]:
                if not isinstance(m, dict):
                    return None, "MALFORMED_CONVERSATION_TURN", {}
                r = _ROLE_ALIASES.get(str(m.get("role", "")).strip().lower())
                if not r:
                    return None, "INVALID_CONVERSATION_ROLE", {}
                turns_raw.append((r, str(m.get("content") or "")))
        elif isinstance(raw.get("conversations"), list):
            source_schema = "conversations"
            for m in raw["conversations"]:
                if not isinstance(m, dict):
                    return None, "MALFORMED_CONVERSATION_TURN", {}
                role_key = m.get("role") or m.get("from") or ""
                val_key = m.get("content") if "content" in m else m.get("value", "")
                r = _ROLE_ALIASES.get(str(role_key).strip().lower())
                if not r:
                    return None, "INVALID_CONVERSATION_ROLE", {}
                turns_raw.append((r, str(val_key or "")))
        # Format 3: `instruction` (+ optional `input`/`system`) + `response`/`output`
        elif "instruction" in raw and ("response" in raw or "output" in raw):
            source_schema = "instruction_response"
            sys_txt = str(raw.get("system") or "").strip()
            if sys_txt:
                turns_raw.append(("system", sys_txt))
            instr = str(raw.get("instruction") or "").strip()
            inp = str(raw.get("input") or "").strip()
            user_txt = f"{instr}\n\n{inp}" if inp else instr
            resp_txt = str(raw.get("response") if "response" in raw else raw.get("output") or "")
            turns_raw.append(("user", user_txt))
            turns_raw.append(("assistant", resp_txt))
        # Format 4: `question` + `answer`
        elif "question" in raw and "answer" in raw:
            source_schema = "question_answer"
            sys_txt = str(raw.get("system") or "").strip()
            if sys_txt:
                turns_raw.append(("system", sys_txt))
            turns_raw.append(("user", str(raw.get("question") or "")))
            turns_raw.append(("assistant", str(raw.get("answer") or "")))
        else:
            return None, "UNSUPPORTED_SFT_SCHEMA", {}

        messages: List[Dict[str, str]] = []
        for idx, (role, content) in enumerate(turns_raw):
            if role == "system" and idx > 0:
                return None, "MISPLACED_SYSTEM_TURN", {}
            clean_c, diag = self.norm.normalize(content)
            if diag["broken_encoding"]:
                return None, "BROKEN_ENCODING_IN_SFT", {}
            pii_total += int(diag["pii_redactions"])
            if not clean_c:
                if role == "system":
                    continue
                return None, "EMPTY_TURN_CONTENT", {}
            messages.append({"role": role, "content": clean_c})

        non_sys = [m for m in messages if m["role"] != "system"]
        if len(non_sys) < 2:
            return None, "INSUFFICIENT_CONVERSATION_TURNS", {}
        if non_sys[0]["role"] != "user":
            return None, "CONVERSATION_MUST_START_WITH_USER", {}
        if not any(m["role"] == "assistant" for m in non_sys):
            return None, "MISSING_ASSISTANT_RESPONSE", {}

        # Verify strict user <-> assistant alternation so prompt/loss masking stays aligned
        for i in range(len(non_sys) - 1):
            if non_sys[i]["role"] == non_sys[i + 1]["role"]:
                return None, "CONSECUTIVE_IDENTICAL_ROLES", {}

        return messages, None, {"source_schema": source_schema, "pii_redactions": pii_total, "turn_count": len(messages)}
