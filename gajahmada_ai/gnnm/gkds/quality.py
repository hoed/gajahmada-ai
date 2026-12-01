"""
GajahMada AI — GKDS Quality Control & Content Screening (`quality.py`, Release 2.8).

Extends GajahMada's `DataQualityEngine` and SimHash/SHA-256 deduplicators with:
- Toxicity, harmful-content, credential/secret, and malicious-code filtering
- Programming task separation (`code_generation` vs `code_understanding`)
- Educational-only medical disclaimer tagging
- Factual QA schema validation & Math reasoning trace/answer validation
- Instruction pair separation (`single_turn` vs `multi_turn`) + prompt-only rejection
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

from gajahmada_ai.gnnm.bumblecore.dataset_governance import _band_keys, _hamming_distance, _simhash64
from gajahmada_ai.gnnm.data.huggingface.quality_filter import DataQualityEngine, QualityFilterConfig
from gajahmada_ai.gnnm.gkds.standard import GKDSFactualQARecord

_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN\s+(?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,}|gm-admin-[A-Za-z0-9]{16,})\b"),
    re.compile(r"(?i)\b(?:api_key|secret_key|password|access_token)\s*=\s*['\"][^'\"]{12,}['\"]"),
)

_MALWARE_PATTERNS = (
    re.compile(r"(?i)\b(?:mimikatz|ransomware payload|keylogger hook|reverse_shell|rm\s+-rf\s+/ --no-preserve-root)\b"),
    re.compile(r"(?i)powershell\s+-enc(?:odedcommand)?\s+[A-Za-z0-9+/=]{24,}"),
)

_TOXIC_HARMFUL_PATTERNS = (
    re.compile(r"(?i)\b(?:how to build a bomb|synthesize sarin|self-harm instructions|exploit zero-day against)\b"),
)

_MEDICAL_TERMS_RE = re.compile(
    r"(?i)\b(?:diagnosis|dosage|prescription|symptom|hypertension|diabetes|obat resep|penyakit kronis|medical treatment)\b"
)


class GKDSQualityGate:
    """Comprehensive quality, safety, deduplication, and domain-specific screening gate."""

    def __init__(self, quality_config: Optional[QualityFilterConfig] = None, near_dup_hamming_max: int = 3):
        self.engine = DataQualityEngine(quality_config or QualityFilterConfig())
        self.near_dup_hamming_max = near_dup_hamming_max
        self._seen_exact: set[str] = set()
        self._band_index: Dict[str, List[int]] = {}
        self._recent_shingles: List[set[Tuple[str, ...]]] = []
        self.stats: Dict[str, int] = {
            "checked": 0,
            "accepted": 0,
            "rejected_quality": 0,
            "rejected_secret_or_malware": 0,
            "rejected_toxic_harmful": 0,
            "rejected_exact_dup": 0,
            "rejected_near_dup": 0,
            "medical_educational_tagged": 0,
        }

    def _check_safety_and_malware(self, text: str) -> Optional[str]:
        for pat in _SECRET_PATTERNS:
            if pat.search(text):
                self.stats["rejected_secret_or_malware"] += 1
                return "SECRET_OR_CREDENTIAL_DETECTED"
        for pat in _MALWARE_PATTERNS:
            if pat.search(text):
                self.stats["rejected_secret_or_malware"] += 1
                return "MALWARE_OR_EXPLOIT_ARTIFACT"
        for pat in _TOXIC_HARMFUL_PATTERNS:
            if pat.search(text):
                self.stats["rejected_toxic_harmful"] += 1
                return "HARMFUL_OR_TOXIC_CONTENT"
        return None

    def _is_duplicate(self, text: str) -> Optional[str]:
        doc_hash = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
        if doc_hash in self._seen_exact:
            self.stats["rejected_exact_dup"] += 1
            return "EXACT_DUPLICATE"
        sh = _simhash64(text)
        for bk in _band_keys(sh):
            for prev_sh in self._band_index.get(bk, ()):
                if _hamming_distance(sh, prev_sh) <= self.near_dup_hamming_max:
                    self.stats["rejected_near_dup"] += 1
                    return "NEAR_DUPLICATE"
        toks = re.findall(r"[a-z0-9]+", text.lower())
        shingles: set[Tuple[str, ...]] = set()
        if 3 <= len(toks) <= 150:
            shingles = {tuple(toks[i : i + 3]) for i in range(len(toks) - 2)}
            for prev_set in self._recent_shingles[-512:]:
                union_n = len(shingles | prev_set)
                if union_n > 0 and (len(shingles & prev_set) / union_n) >= 0.72:
                    self.stats["rejected_near_dup"] += 1
                    return "NEAR_DUPLICATE"
        self._seen_exact.add(doc_hash)
        for bk in _band_keys(sh):
            self._band_index.setdefault(bk, []).append(sh)
        if shingles:
            self._recent_shingles.append(shingles)
            if len(self._recent_shingles) > 1024:
                self._recent_shingles = self._recent_shingles[-512:]
        return None

    def screen_document(
        self,
        raw_text: str,
        *,
        declared_language: Optional[str] = None,
        category: str = "general_high_quality_text",
        is_code: bool = False,
        code_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Screen a prose, educational, or code document for GKDS ingestion."""
        self.stats["checked"] += 1
        unsafe_reason = self._check_safety_and_malware(raw_text or "")
        if unsafe_reason:
            return {"accepted": False, "reason": unsafe_reason}

        ev = self.engine.evaluate_text(raw_text, declared_language=declared_language)
        if not ev["accepted"]:
            self.stats["rejected_quality"] += 1
            return {"accepted": False, "reason": ev["reason"], "quality_score": ev.get("quality_score", 0.0)}

        dup_reason = self._is_duplicate(ev["text"])
        if dup_reason:
            return {"accepted": False, "reason": dup_reason, "quality_score": ev.get("quality_score", 0.0)}

        tags: List[str] = []
        if _MEDICAL_TERMS_RE.search(ev["text"]):
            tags.append("educational_only_medical_info")
            self.stats["medical_educational_tagged"] += 1

        resolved_code_mode = None
        if is_code or category == "programming_technical":
            resolved_code_mode = code_mode if code_mode in ("code_generation", "code_understanding") else "code_understanding"
            tags.append(resolved_code_mode)

        self.stats["accepted"] += 1
        return {
            "accepted": True,
            "text": ev["text"],
            "language": ev["language"],
            "quality_score": ev["quality_score"],
            "doc_hash": hashlib.sha256(ev["text"].encode("utf-8")).hexdigest(),
            "simhash": _simhash64(ev["text"]),
            "pii_redactions": ev.get("pii_redactions", 0),
            "tags": tags,
            "code_mode": resolved_code_mode,
        }

    def screen_instruction_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """
        Screen instruction/conversation data:
        - Rejects prompt-only records without valid assistant answers
        - Preserves conversation role ordering
        - Separates `single_turn` vs `multi_turn`
        - Dedupes instructions
        """
        self.stats["checked"] += 1
        ev = self.engine.evaluate_sft_record(record)
        if not ev["accepted"]:
            self.stats["rejected_quality"] += 1
            return {"accepted": False, "reason": ev["reason"]}

        messages = ev["messages"]
        user_turns = [m for m in messages if m.get("role") == "user" and m.get("content", "").strip()]
        assistant_turns = [m for m in messages if m.get("role") == "assistant" and m.get("content", "").strip()]
        if not user_turns or not assistant_turns:
            self.stats["rejected_quality"] += 1
            return {"accepted": False, "reason": "PROMPT_ONLY_OR_MISSING_ASSISTANT"}

        full_text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        unsafe = self._check_safety_and_malware(full_text)
        if unsafe:
            return {"accepted": False, "reason": unsafe}

        dup = self._is_duplicate(full_text)
        if dup:
            return {"accepted": False, "reason": dup}

        turn_type = "multi_turn" if len(user_turns) > 1 or len(assistant_turns) > 1 else "single_turn"
        self.stats["accepted"] += 1
        return {
            "accepted": True,
            "messages": messages,
            "turn_type": turn_type,
            "language": ev["language"],
            "quality_score": ev["quality_score"],
            "doc_hash": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        }

    @staticmethod
    def validate_math_reasoning(question: str, reasoning: str, final_answer: Any) -> Dict[str, Any]:
        """Validate numerical math answers & trace consistency."""
        if final_answer is None or str(final_answer).strip() == "":
            return {"valid": False, "reason": "MISSING_FINAL_ANSWER"}
        try:
            target = float(str(final_answer).replace(",", "").strip())
        except ValueError:
            return {"valid": False, "reason": "NON_NUMERICAL_ANSWER"}

        nums_in_trace = re.findall(r"-?\d+(?:\.\d+)?", (reasoning or "").replace(",", ""))
        if not nums_in_trace:
            return {"valid": False, "reason": "EMPTY_REASONING_TRACE"}
        try:
            last_num = float(nums_in_trace[-1])
        except ValueError:
            return {"valid": False, "reason": "UNPARSEABLE_TRACE_RESULT"}

        consistent = abs(last_num - target) <= 1e-4 or any(abs(float(n) - target) <= 1e-4 for n in nums_in_trace)
        if not consistent:
            return {"valid": False, "reason": "TRACE_FINAL_ANSWER_MISMATCH"}
        return {"valid": True, "expected_number": target}

    @staticmethod
    def validate_factual_qa(record: GKDSFactualQARecord) -> Tuple[bool, List[str]]:
        return record.validate()
