"""
GajahMada BumbleCore-300M — Unified SFT Dataset Pipeline (`sft_pipeline.py`).

Supports:
- JSONL chat messages (`{"messages": [...], "metadata": {...}}`)
- ShareGPT conversations (`conversations`: `human`/`gpt`)
- Instruction/Input/Output (Alpaca style)
- QA pairs (`question`/`answer`)
- Multi-turn conversations with strict role validation
- 10 structured capability categories (A..J) with audit gate on `verified_expert_demonstrations`
- License & provenance validation (rejects missing/unspecified/disallowed licenses)
- Exact deduplication + held-out benchmark leakage firewall
- Deterministic zero-leakage train/validation split
- Assistant-only `-100` loss masking using native `GNNMBPETokenizer` special tokens
- Dynamic batch padding (multiple-of-8 aligned)
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from gajahmada_ai.gnnm.data.huggingface.normalizer import SFTFormatNormalizer
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer

SFT_CATEGORIES: Tuple[str, ...] = (
    "general_instruction",
    "conversation",
    "indonesian_language",
    "multilingual",
    "reasoning",
    "mathematics",
    "coding",
    "technical_knowledge",
    "safety",
    "verified_expert_demonstrations",
)

APPROVED_SFT_LICENSES: Set[str] = {
    "apache-2.0",
    "mit",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc0-1.0",
    "cc-by-4.0",
    "cc-by-3.0",
    "cc-by-sa-4.0",
    "cc-by-sa-3.0",
    "isc",
    "0bsd",
    "unlicense",
    "odbl-1.0",
    "cdla-permissive-2.0",
}

DISALLOWED_LICENSE_PATTERNS = (
    "unspecified",
    "unknown",
    "nc",
    "non-commercial",
    "proprietary",
    "all rights reserved",
    "mitre att&ck",
)

_CATEGORY_ALIASES: Dict[str, str] = {
    "sft_bilingual": "general_instruction",
    "knowledge_qa": "general_instruction",
    "explanation": "general_instruction",
    "factual_recall": "general_instruction",
    "grounded_qa": "general_instruction",
    "definition": "general_instruction",
    "summarization": "general_instruction",
    "classification": "general_instruction",
    "comparison": "general_instruction",
    "world_facts": "general_instruction",
    "everyday_general_knowledge": "general_instruction",
    "geography": "general_instruction",
    "science": "technical_knowledge",
    "cybersecurity": "technical_knowledge",
    "bitcoin_bips": "technical_knowledge",
    "tourism": "indonesian_language",
    "indonesian_instructions": "indonesian_language",
    "indonesian_knowledge": "indonesian_language",
    "abstention": "safety",
    "uncertainty_handling": "safety",
    "unanswerable_question": "safety",
    "math": "mathematics",
    "code": "coding",
    "programming": "coding",
    "dialogue": "conversation",
    "multi_turn": "conversation",
}


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _canonical_category(raw: Optional[str]) -> str:
    key = (raw or "general_instruction").strip().lower().replace("-", "_").replace(" ", "_")
    if key in SFT_CATEGORIES:
        return key
    return _CATEGORY_ALIASES.get(key, "general_instruction")


def is_license_allowed(license_str: Optional[str]) -> Tuple[bool, str]:
    """Validate that a record/source license is explicit, verified, and permitted for SFT."""
    raw = (license_str or "").strip()
    if not raw:
        return False, "MISSING_LICENSE"
    low = raw.lower()
    for bad in DISALLOWED_LICENSE_PATTERNS:
        if bad in low:
            return False, f"DISALLOWED_OR_UNSPECIFIED_LICENSE:{raw}"
    # Handle compound SPDX like "BSD-3-Clause OR CC0-1.0" or "Apache-2.0 (internal curated)"
    tokens = re.split(r"\s+or\s+|/|,|\(", low)
    for tok in tokens:
        clean = tok.strip(" )")
        if clean in APPROVED_SFT_LICENSES:
            return True, clean
    return False, f"UNAPPROVED_LICENSE:{raw}"


def validate_expert_verification(meta: Dict[str, Any]) -> Tuple[bool, str]:
    """Enforce auditable proof before any record can be labeled `verified_expert_demonstrations`."""
    ev = meta.get("expert_verification")
    if not isinstance(ev, dict):
        return False, "MISSING_EXPERT_VERIFICATION_EVIDENCE"
    required = ("reviewer_qualifications", "verification_date", "review_methodology")
    for field in required:
        if not str(ev.get(field) or "").strip():
            return False, f"MISSING_EXPERT_FIELD:{field}"
    return True, "OK"


def load_benchmark_firewall_hashes(benchmark_paths: Sequence[str | Path]) -> Set[str]:
    """Collect normalized SHA-256 hashes from held-out benchmark files to prevent SFT data leakage."""
    hashes: Set[str] = set()
    for p in benchmark_paths:
        bp = Path(p)
        if not bp.is_file():
            continue
        with bp.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                for field in ("prompt", "question", "input", "text"):
                    val = str(obj.get(field) or "").strip()
                    if val:
                        hashes.add(hashlib.sha256(_norm_ws(val).encode("utf-8")).hexdigest())
    return hashes


def normalize_sft_record(
    raw_obj: Dict[str, Any],
    *,
    default_source: str = "local_curated",
    default_license: str = "",
    default_language: str = "id",
    default_category: str = "general_instruction",
    normalizer: Optional[SFTFormatNormalizer] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Convert any supported SFT row into the canonical internal format with metadata & license checks."""
    norm = normalizer or SFTFormatNormalizer()
    messages, err, _ = norm.normalize_record(raw_obj)
    if err or not messages:
        return None, err or "INVALID_MESSAGES"

    raw_meta = raw_obj.get("metadata") if isinstance(raw_obj.get("metadata"), dict) else {}
    license_val = str(raw_meta.get("license") or raw_obj.get("license") or default_license).strip()
    lic_ok, lic_reason = is_license_allowed(license_val)
    if not lic_ok:
        return None, lic_reason

    source_val = str(raw_meta.get("source") or raw_obj.get("source") or default_source).strip()
    if not source_val:
        return None, "MISSING_PROVENANCE_SOURCE"

    language_val = str(raw_meta.get("language") or raw_obj.get("language") or default_language).strip().lower()
    raw_cat = raw_meta.get("category") or raw_obj.get("category") or default_category
    category_val = _canonical_category(str(raw_cat))

    metadata: Dict[str, Any] = {
        "language": language_val or "unknown",
        "category": category_val,
        "source": source_val,
        "license": license_val,
        "turns": len(messages),
    }
    if "expert_verification" in raw_meta:
        metadata["expert_verification"] = raw_meta["expert_verification"]
    if category_val == "verified_expert_demonstrations":
        ev_ok, ev_reason = validate_expert_verification(metadata)
        if not ev_ok:
            return None, ev_reason

    # Verify non-empty assistant answer quality (reject degenerate empty/whitespace replies)
    assistant_texts = [m["content"].strip() for m in messages if m["role"] == "assistant"]
    if not assistant_texts or any(len(a) < 2 for a in assistant_texts):
        return None, "EMPTY_OR_TOO_SHORT_ASSISTANT_RESPONSE"

    return {"messages": messages, "metadata": metadata}, "OK"


class SFTDatasetBuilder:
    """Validated, deduplicated, leakage-free SFT dataset builder with additive ingestion."""

    def __init__(
        self,
        *,
        val_ratio: float = 0.05,
        benchmark_paths: Optional[Sequence[str | Path]] = None,
    ):
        if not (0.0 <= val_ratio < 0.5):
            raise ValueError(f"val_ratio must be in [0, 0.5), got {val_ratio}")
        self.val_ratio = float(val_ratio)
        self.normalizer = SFTFormatNormalizer()
        self.benchmark_hashes = load_benchmark_firewall_hashes(benchmark_paths or [])
        self._seen_hashes: Set[str] = set()
        self.records: List[Dict[str, Any]] = []
        self.stats: Dict[str, int] = {
            "received": 0,
            "accepted": 0,
            "rejected_schema": 0,
            "rejected_license": 0,
            "rejected_duplicate": 0,
            "rejected_benchmark_leakage": 0,
            "rejected_other": 0,
        }

    def _record_fingerprint(self, messages: List[Dict[str, str]]) -> str:
        joined = "\n".join(f"{m['role']}:{_norm_ws(m['content'])}" for m in messages)
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()

    def _has_benchmark_overlap(self, messages: List[Dict[str, str]]) -> bool:
        if not self.benchmark_hashes:
            return False
        for m in messages:
            if m["role"] == "user":
                h = hashlib.sha256(_norm_ws(m["content"]).encode("utf-8")).hexdigest()
                if h in self.benchmark_hashes:
                    return True
        return False

    def add_records(
        self,
        raw_records: Iterable[Dict[str, Any]],
        *,
        default_source: str = "local_curated",
        default_license: str = "",
        default_language: str = "id",
        default_category: str = "general_instruction",
    ) -> Dict[str, int]:
        added = 0
        for obj in raw_records:
            self.stats["received"] += 1
            if not isinstance(obj, dict):
                self.stats["rejected_schema"] += 1
                continue
            rec, reason = normalize_sft_record(
                obj,
                default_source=default_source,
                default_license=default_license,
                default_language=default_language,
                default_category=default_category,
                normalizer=self.normalizer,
            )
            if rec is None:
                if "LICENSE" in reason:
                    self.stats["rejected_license"] += 1
                elif reason in ("UNSUPPORTED_SFT_SCHEMA", "INVALID_MESSAGES", "BROKEN_ENCODING_IN_SFT"):
                    self.stats["rejected_schema"] += 1
                else:
                    self.stats["rejected_other"] += 1
                continue

            fp = self._record_fingerprint(rec["messages"])
            if fp in self._seen_hashes:
                self.stats["rejected_duplicate"] += 1
                continue
            if self._has_benchmark_overlap(rec["messages"]):
                self.stats["rejected_benchmark_leakage"] += 1
                continue

            self._seen_hashes.add(fp)
            rec["metadata"]["fingerprint"] = fp
            self.records.append(rec)
            self.stats["accepted"] += 1
            added += 1
        return {"added": added, "total_accepted": self.stats["accepted"]}

    def add_jsonl_file(
        self,
        jsonl_path: str | Path,
        *,
        default_source: Optional[str] = None,
        default_license: str = "",
        default_language: str = "id",
        default_category: str = "general_instruction",
    ) -> Dict[str, int]:
        p = Path(jsonl_path)
        if not p.is_file():
            raise FileNotFoundError(f"SFT JSONL file not found: {p}")
        src = default_source or p.name
        rows: List[Dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    rows.append(json.loads(raw))
                except Exception:
                    self.stats["received"] += 1
                    self.stats["rejected_schema"] += 1
        return self.add_records(
            rows,
            default_source=src,
            default_license=default_license,
            default_language=default_language,
            default_category=default_category,
        )

    def split_train_val(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Deterministic hash-based train/validation split with zero overlap."""
        train: List[Dict[str, Any]] = []
        val: List[Dict[str, Any]] = []
        for rec in self.records:
            fp = rec["metadata"]["fingerprint"]
            bucket = int(fp[:8], 16) / 0xFFFFFFFF
            if self.val_ratio > 0.0 and bucket < self.val_ratio:
                val.append(rec)
            else:
                train.append(rec)
        # Ensure at least 1 val sample if val_ratio > 0 and len(records) >= 2
        if self.val_ratio > 0.0 and not val and len(train) >= 2:
            val.append(train.pop())
        return train, val

    def build_manifest(self) -> Dict[str, Any]:
        train, val = self.split_train_val()
        categories: Dict[str, int] = {}
        languages: Dict[str, int] = {}
        licenses: Dict[str, int] = {}
        sources: Dict[str, int] = {}
        fps: List[str] = []
        for rec in self.records:
            m = rec["metadata"]
            categories[m["category"]] = categories.get(m["category"], 0) + 1
            languages[m["language"]] = languages.get(m["language"], 0) + 1
            licenses[m["license"]] = licenses.get(m["license"], 0) + 1
            sources[m["source"]] = sources.get(m["source"], 0) + 1
            fps.append(m["fingerprint"])
        fps.sort()
        dataset_fp = hashlib.sha256("\n".join(fps).encode("utf-8")).hexdigest()
        return {
            "schema_version": "gnnm-sft-v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_fingerprint": dataset_fp,
            "total_records": len(self.records),
            "train_records": len(train),
            "validation_records": len(val),
            "stats": dict(self.stats),
            "categories": categories,
            "languages": languages,
            "licenses": licenses,
            "sources": sources,
        }


def encode_sft_example(
    tokenizer: GNNMBPETokenizer,
    messages: Sequence[Dict[str, str]],
    *,
    max_seq_len: int = 2048,
) -> Optional[Tuple[List[int], List[int]]]:
    """
    Encode a multi-turn conversation using native `GNNMBPETokenizer` special tokens
    with strict assistant-only loss masking (`-100` on BOS, role tags, system, user, and padding).
    Returns `(input_ids, labels)` of equal length `<= max_seq_len` (already shifted for next-token CE).
    """
    role_tok = {
        "system": tokenizer.special_to_id["<|sys|>"],
        "user": tokenizer.special_to_id["<|user|>"],
        "assistant": tokenizer.special_to_id["<|assistant|>"],
    }
    seq: List[int] = [tokenizer.bos_id]
    loss_mask: List[bool] = [False]

    for turn in messages:
        role = (turn.get("role") or "user").strip().lower()
        content = (turn.get("content") or "").strip()
        if not content:
            continue
        r_id = role_tok.get(role, role_tok["user"])
        seq.append(r_id)
        loss_mask.append(False)
        toks = tokenizer.encode(content, add_bos=False, add_eos=False)
        if role == "assistant":
            seq.extend(toks + [tokenizer.eos_id])
            loss_mask.extend([True] * (len(toks) + 1))
        else:
            seq.extend(toks)
            loss_mask.extend([False] * len(toks))

    if len(seq) > max_seq_len + 1:
        # Keep tail so final assistant response tokens are preserved
        seq = seq[-(max_seq_len + 1) :]
        loss_mask = loss_mask[-(max_seq_len + 1) :]

    if len(seq) < 2 or not any(loss_mask[1:]):
        return None

    x = seq[:-1]
    y = [tok if keep else -100 for tok, keep in zip(seq[1:], loss_mask[1:])]
    return x, y


def collate_sft_batch(
    batch: Sequence[Tuple[List[int], List[int]]],
    *,
    pad_id: int,
    max_seq_len: int = 2048,
    pad_to_multiple_of: int = 8,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Dynamic padding for a batch of `(input_ids, labels)` pairs (labels padded with `-100`)."""
    if not batch:
        raise ValueError("Cannot collate empty SFT batch.")
    max_len = min(max_seq_len, max(len(x) for x, _ in batch))
    if pad_to_multiple_of > 1 and max_len < max_seq_len:
        rem = max_len % pad_to_multiple_of
        if rem:
            max_len = min(max_seq_len, max_len + (pad_to_multiple_of - rem))

    xs: List[List[int]] = []
    ys: List[List[int]] = []
    for x, y in batch:
        x_t = list(x[:max_len])
        y_t = list(y[:max_len])
        pad_n = max_len - len(x_t)
        if pad_n > 0:
            x_t.extend([pad_id] * pad_n)
            y_t.extend([-100] * pad_n)
        xs.append(x_t)
        ys.append(y_t)
    return xs, ys


__all__ = [
    "APPROVED_SFT_LICENSES",
    "SFT_CATEGORIES",
    "SFTDatasetBuilder",
    "collate_sft_batch",
    "encode_sft_example",
    "is_license_allowed",
    "load_benchmark_firewall_hashes",
    "normalize_sft_record",
    "validate_expert_verification",
]
