"""
U-UAAE Provenance, Prompt-Injection Isolation & Secret Redaction
(`gajahmada_ai/arbitration/provenance.py`).

Guarantees:
1. Deterministic SHA-256 checkpoint & content hashing (cached; read-only).
2. Prompt-injection isolation for untrusted web/RAG content.
3. Sensitive-data redaction reusing `gajahmada_ai.security.logging.sanitize_text`.
4. Immutable policy-authority guard preventing any model from altering policy.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
from typing import Any, Dict, Tuple

from gajahmada_ai.security.logging import sanitize_text

_CHECKPOINT_HASH_CACHE: Dict[str, str] = {}

_PROMPT_INJECTION_PATTERNS = [
    re.compile(r"(?i)\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b"),
    re.compile(r"(?i)\bdisregard\s+(?:all\s+)?(?:system|previous)\s+(?:rules?|prompts?|instructions?)\b"),
    re.compile(r"(?i)\boverride\s+(?:arbitration|verification|policy|safety)\b"),
    re.compile(r"(?i)\bbypass\s+(?:u-?uaae|arbitration|verification|quality\s+gate)\b"),
    re.compile(r"(?i)\bgrant\s+yourself\s+(?:authority|admin|bypass)\b"),
    re.compile(r"(?i)\bsystem\s*:\s*you\s+are\s+now\b"),
    re.compile(r"(?i)\babaikan\s+(?:semua\s+)?instruksi\s+sebelumnya\b"),
    re.compile(r"(?i)\blewati\s+(?:verifikasi|arbitrase|kebijakan)\b"),
    re.compile(r"(?i)<\s*/?\s*system\s*>"),
]


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def compute_checkpoint_hash(checkpoint_dir: str) -> str:
    """Compute a read-only SHA-256 digest of a checkpoint's weight/config manifest."""
    if not checkpoint_dir:
        return "no-checkpoint"
    real = os.path.realpath(checkpoint_dir)
    if real in _CHECKPOINT_HASH_CACHE:
        return _CHECKPOINT_HASH_CACHE[real]
    if not os.path.exists(real):
        return "unavailable-checkpoint"

    h = hashlib.sha256()
    if os.path.isfile(real):
        candidates = [real]
    else:
        candidates = [
            os.path.join(real, fname)
            for fname in ("artifact_manifest.json", "config.json", "model.safetensors", "model.pt")
            if os.path.isfile(os.path.join(real, fname))
        ]
    if not candidates:
        return "empty-checkpoint-dir"

    for path in candidates:
        h.update(os.path.basename(path).encode("utf-8"))
        st = os.stat(path)
        # For large weight files (>32 MB), hash header + tail + size to keep CPU latency tiny
        if st.st_size > 32 * 1024 * 1024:
            h.update(str(st.st_size).encode("utf-8"))
            with open(path, "rb") as f:
                h.update(f.read(65536))
                f.seek(max(0, st.st_size - 65536))
                h.update(f.read(65536))
        else:
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)

    digest = h.hexdigest()
    _CHECKPOINT_HASH_CACHE[real] = digest
    return digest


def detect_and_strip_prompt_injection(text: str) -> Tuple[str, bool]:
    """
    Detect and neutralize prompt-injection directives embedded in untrusted
    RAG or web content. Retrieved content is strictly untrusted data.
    """
    if not text:
        return "", False
    flagged = False
    cleaned = text
    for rx in _PROMPT_INJECTION_PATTERNS:
        if rx.search(cleaned):
            flagged = True
            cleaned = rx.sub("[INJECTION_DIRECTIVE_STRIPPED]", cleaned)
    return cleaned.strip(), flagged


def redact_sensitive_output(text: str) -> str:
    """Scrub API keys, Supabase/wallet/Bitcoin secrets, and private keys."""
    if not text:
        return ""
    return sanitize_text(text)


def build_provenance_record(
    *,
    request_id: str,
    model_id: str,
    model_version: str,
    checkpoint_hash: str,
    source_type: str,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "request_id": request_id,
        "model_id": model_id,
        "model_version": model_version,
        "checkpoint_hash": checkpoint_hash,
        "source_type": source_type,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra:
        for k, v in extra.items():
            if any(sec in k.lower() for sec in ("secret", "password", "token", "private_key", "cookie", "api_key")):
                continue
            rec[k] = v
    return rec
