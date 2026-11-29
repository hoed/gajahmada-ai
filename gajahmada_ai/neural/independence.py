"""
GajahMada AI — Model Independence Policies & Inference Audit Logging (`independence.py`, Release 2.6).

Supported modes (`GAJAHMADA_INFERENCE_MODE`):
  - `NATIVE_ONLY`: All generation must come exclusively from native BumbleCore weights
    (`gajahmada-native` or `bumblecore-gateway`). No knowledge-synthesizer or external LLM fallback.
    If BumbleCore is unavailable, returns explicit `NATIVE_MODEL_UNAVAILABLE`.
  - `NATIVE_WITH_KNOWLEDGE`: Modular GNNM flow:
    User Input -> Context Builder -> Knowledge Retrieval (FAISS CPU / KG / Memory) ->
    BumbleCore Generation -> Response Validation -> Memory Update -> User Response.
  - `EXTERNAL_PROVIDER_DISABLED`: Strictly blocks external providers & legacy GGUF (`llama.cpp`),
    permitting only native BumbleCore + modular knowledge/symbolic components.
"""
from __future__ import annotations

from enum import Enum
import os
from typing import Any, Dict, Optional


class InferenceMode(str, Enum):
    NATIVE_ONLY = "NATIVE_ONLY"
    NATIVE_WITH_KNOWLEDGE = "NATIVE_WITH_KNOWLEDGE"
    EXTERNAL_PROVIDER_DISABLED = "EXTERNAL_PROVIDER_DISABLED"


def resolve_inference_mode(explicit_mode: Optional[str] = None) -> InferenceMode:
    raw = (explicit_mode or os.environ.get("GAJAHMADA_INFERENCE_MODE", "")).strip().upper()
    if raw == InferenceMode.NATIVE_ONLY.value:
        return InferenceMode.NATIVE_ONLY
    if raw == InferenceMode.EXTERNAL_PROVIDER_DISABLED.value:
        return InferenceMode.EXTERNAL_PROVIDER_DISABLED
    if os.environ.get("GAJAHMADA_EXTERNAL_PROVIDER_DISABLED", "").strip() == "1" and raw != InferenceMode.NATIVE_WITH_KNOWLEDGE.value:
        return InferenceMode.EXTERNAL_PROVIDER_DISABLED
    return InferenceMode.NATIVE_WITH_KNOWLEDGE


def record_inference_audit(
    audit_logger: Optional[Any],
    *,
    model_id: str,
    checkpoint_sha256: Optional[str],
    inference_node: str,
    mode: str,
    backend: str,
    neural_used: bool,
    knowledge_records_used: int,
    latency_ms: float,
    status: str,
) -> Optional[Dict[str, Any]]:
    """Record privacy-safe inference provenance without logging raw prompts or responses."""
    details = {
        "model_id": model_id or "none",
        "checkpoint_sha256": checkpoint_sha256 or "none",
        "inference_node": inference_node or "local",
        "mode": mode,
        "backend": backend or "none",
        "neural_used": bool(neural_used),
        "knowledge_records_used": int(knowledge_records_used),
        "latency_ms": round(float(latency_ms), 3),
    }
    if audit_logger is not None and hasattr(audit_logger, "record"):
        return audit_logger.record(
            event_type="BUMBLECORE_INFERENCE",
            severity="INFO" if status == "EXECUTED" else "WARN",
            actor="inference_router",
            action=f"inference:{mode}",
            outcome=status,
            details=details,
        )
    return details
