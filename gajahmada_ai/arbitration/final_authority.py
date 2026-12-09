"""
U-UAAE Single Final Response Authority (`gajahmada_ai/arbitration/final_authority.py`).

MANDATORY PRINCIPLE:
  NO ARBITRATION — NO ANSWER.
  NO VERIFIED DECISION — NO UNVERIFIED RESPONSE.
  ONE FINAL AUTHORITY: U-UAAE.

Provides:
- `FinalizationResult`: canonical internal finalization contract.
- `enforce_final_answer(...)`: single enforcement gate for ALL user-facing endpoints.
- `verify_response_consistency(...)`: 7-point integrity check preventing decision/response mismatch.
- `stream_authorized_answer(...)`: buffered streaming generator that NEVER emits tokens
  before U-UAAE authorization completes.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import asdict, dataclass, field
import json
import os
import time
import uuid
from typing import Any, Callable, Dict, Iterator, List, Optional

from gajahmada_ai.arbitration.provenance import redact_sensitive_output, sha256_text
from gajahmada_ai.arbitration.schemas import ArbitrationOutcome, FinalArbitratedResponse
from gajahmada_ai.arbitration.universal_engine import UniversalArbitrationEngine

_SAFE_TIMEOUT_MSG = (
    "Verifikasi jawaban oleh U-UAAE melampaui batas waktu yang ditentukan, "
    "sehingga jawaban belum dapat diotorisasi untuk ditampilkan."
)
_SAFE_ERROR_MSG = (
    "Verifikasi jawaban oleh U-UAAE tidak dapat diselesaikan karena kendala internal; "
    "sistem menahan jawaban yang belum terverifikasi demi menjaga akurasi."
)
_SAFE_UNAVAILABLE_MSG = (
    "Otoritas verifikasi U-UAAE sedang tidak tersedia; sistem tidak mengeluarkan jawaban tanpa arbitrase."
)
_VALID_FINAL_DECISIONS = {
    ArbitrationOutcome.ACCEPT.value,
    ArbitrationOutcome.REVISE.value,
    ArbitrationOutcome.ABSTAIN.value,
}


class FinalizationIntegrityError(RuntimeError):
    """Raised when a response fails decision-to-response consistency verification."""


@dataclass
class FinalizationResult:
    request_id: str
    final_answer: str
    canonical_answer: str
    canonical_answer_sha256: str
    decision: str
    authorized: bool
    selected_candidate_id: Optional[str]
    selected_model_id: Optional[str]
    verification_status: str
    evidence_references: List[str]
    provenance: Dict[str, Any]
    retrieval_attempts: int
    reason: str
    abstained: bool = False
    disagreement_detected: bool = False
    confidence: Dict[str, float] = field(default_factory=dict)
    contributing_models: List[str] = field(default_factory=list)
    candidate_ids: List[str] = field(default_factory=list)
    shadow_mode: bool = False
    error_code: Optional[str] = None
    duration_ms: float = 0.0
    audit_record: Dict[str, Any] = field(default_factory=dict)
    raw_arbitration: Optional[FinalArbitratedResponse] = field(default=None, repr=False)

    def to_contract_dict(self) -> Dict[str, Any]:
        """Public-safe response contract metadata (no internal secrets or raw objects)."""
        return {
            "request_id": self.request_id,
            "authorized_by": "U-UAAE/1.0",
            "decision": self.decision,
            "outcome": self.decision,
            "authorized": self.authorized,
            "selected_candidate_id": self.selected_candidate_id,
            "selected_model_id": self.selected_model_id,
            "contributing_models": list(self.contributing_models),
            "verification_status": self.verification_status,
            "evidence_references": list(self.evidence_references),
            "provenance": dict(self.provenance),
            "retrieval_attempts": self.retrieval_attempts,
            "reason": self.reason,
            "abstained": self.abstained,
            "disagreement_detected": self.disagreement_detected,
            "confidence": dict(self.confidence),
            "canonical_answer_sha256": self.canonical_answer_sha256,
            "shadow_mode": self.shadow_mode,
            "error_code": self.error_code,
            "duration_ms": round(self.duration_ms, 2),
        }


def verify_response_consistency(
    result: FinalizationResult,
    *,
    delivered_text: str,
    expected_request_id: str,
    allowed_presentation_transform: bool = False,
) -> None:
    """
    7-point consistency check preventing decision-to-response mismatch or post-arbitration substitution.
    Raises `FinalizationIntegrityError` on any violation.
    """
    # 1. Request ID association
    if not result.request_id or result.request_id != expected_request_id:
        raise FinalizationIntegrityError(
            f"REQUEST_ID_MISMATCH: expected '{expected_request_id}', got '{result.request_id}'"
        )

    # 2. Canonical answer integrity hash
    expected_hash = sha256_text(result.canonical_answer)
    if result.canonical_answer_sha256 != expected_hash:
        raise FinalizationIntegrityError("CANONICAL_ANSWER_HASH_MISMATCH")

    # 3. Valid final decision state (RETRIEVE_MORE must NEVER escape as final answer)
    if result.authorized:
        if result.decision not in _VALID_FINAL_DECISIONS:
            raise FinalizationIntegrityError(f"INVALID_AUTHORIZED_DECISION:{result.decision}")

    # 4. Selected candidate must belong to current request's candidates (when present)
    if result.selected_candidate_id and result.candidate_ids:
        if result.selected_candidate_id not in result.candidate_ids:
            raise FinalizationIntegrityError(
                f"CANDIDATE_ID_NOT_IN_REQUEST:{result.selected_candidate_id}"
            )

    # 5. Evidence references must belong to provenance evidence_ids when present
    prov_ev_ids = result.provenance.get("evidence_ids")
    if isinstance(prov_ev_ids, list) and result.evidence_references:
        if not set(result.evidence_references).issubset(set(prov_ev_ids)):
            raise FinalizationIntegrityError("EVIDENCE_REFERENCE_MISMATCH")

    # 6. Delivered text must match authorized final answer (unless explicit safe presentation wrapper)
    if not allowed_presentation_transform:
        if (delivered_text or "").strip() != (result.final_answer or "").strip():
            raise FinalizationIntegrityError("DELIVERED_ANSWER_MISMATCH_WITH_AUTHORIZED_FINAL_ANSWER")
    else:
        # Even with presentation formatting (e.g. legacy_style), core canonical text must be preserved
        if result.canonical_answer and result.canonical_answer.strip() not in (delivered_text or ""):
            raise FinalizationIntegrityError("PRESENTATION_TRANSFORM_ALTERED_CANONICAL_ANSWER")

    # 7. ABSTAIN consistency: abstained flag & decision must agree
    if result.decision == ArbitrationOutcome.ABSTAIN.value and not result.abstained:
        raise FinalizationIntegrityError("ABSTAIN_FLAG_INCONSISTENT")


def _build_deterministic_evidence(
    deterministic_policy: Optional[Dict[str, Any]],
    candidates: List[Any],
) -> List[Dict[str, Any]]:
    """
    Convert validated deterministic handlers (symbolic math or dialogue acts)
    into explicit provenance-tracked primary evidence so they still flow through U-UAAE
    without any unrestricted bypass.
    """
    if not deterministic_policy or not isinstance(deterministic_policy, dict):
        return []
    kind = str(deterministic_policy.get("kind") or "").strip().lower()
    if kind == "symbolic_math" and deterministic_policy.get("validated") is True:
        expr = str(deterministic_policy.get("expression") or "").strip()
        method = str(deterministic_policy.get("method") or "ast_symbolic_evaluator").strip()
        val = str(deterministic_policy.get("result") or "").strip()
        if val:
            return [{
                "evidence_id": f"ev-sym-{sha256_text(expr + val)[:10]}",
                "content": val,
                "source_name": f"deterministic_symbolic_math:{method}",
                "source_type": "primary_official",
                "verification_status": "VERIFIED",
                "metadata": {"expression": expr, "method": method, "deterministic": True},
            }]
    elif kind == "dialogue_act" and deterministic_policy.get("validated") is True:
        act = str(deterministic_policy.get("act") or "greeting").strip()
        reply = str(deterministic_policy.get("reply_text") or "").strip()
        if not reply and candidates:
            c0 = candidates[0]
            reply = c0.get("answer_text", "") if isinstance(c0, dict) else getattr(c0, "answer_text", "")
        if reply:
            return [{
                "evidence_id": f"ev-dlg-{sha256_text(act + reply)[:10]}",
                "content": reply,
                "source_name": f"deterministic_dialogue_policy:{act}",
                "source_type": "primary_official",
                "published_at": "2026-01-01",
                "verification_status": "VERIFIED",
                "metadata": {"dialogue_act": act, "deterministic": True},
            }]
    elif kind in ("creative_generation", "system_status") and deterministic_policy.get("validated") is True:
        reply = str(deterministic_policy.get("reply_text") or "").strip()
        if reply:
            return [{
                "evidence_id": f"ev-{kind[:3]}-{sha256_text(reply)[:10]}",
                "content": reply,
                "source_name": f"validated_policy:{kind}",
                "source_type": "primary_official",
                "published_at": "2026-01-01",
                "verification_status": "VERIFIED",
                "metadata": {"policy_kind": kind, "deterministic": True},
            }]
    return []


def _emit_audit(
    audit_record: Dict[str, Any],
    audit_callback: Optional[Callable[[Dict[str, Any]], None]],
) -> None:
    if audit_callback is not None:
        try:
            audit_callback(audit_record)
        except Exception:
            pass


def enforce_final_answer(
    query: str,
    candidates: List[Any],
    evidence: List[Any],
    *,
    engine: Optional[UniversalArbitrationEngine] = None,
    endpoint: str = "/ai/chat",
    model_context: Optional[Dict[str, Any]] = None,
    retrieval_context: Optional[Dict[str, Any]] = None,
    deterministic_policy: Optional[Dict[str, Any]] = None,
    timeout_seconds: float = 15.0,
    rollout_mode: Optional[str] = None,
    legacy_path_invoked: bool = False,
    audit_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> FinalizationResult:
    """
    Single mandatory final response authority for ALL user-facing endpoints.
    Guarantees that NO unverified candidate or legacy answer escapes on ACCEPT,
    REVISE, RETRIEVE_MORE, ABSTAIN, TIMEOUT, or EXCEPTION.
    """
    t0 = time.perf_counter()
    mctx = dict(model_context or {})
    request_id = str(mctx.get("request_id") or f"uaae-{uuid.uuid4().hex[:12]}")
    mctx["request_id"] = request_id

    mode = (rollout_mode or os.environ.get("GAJAHMADA_UUAAE_ROLLOUT_MODE", "enforce")).strip().lower()
    is_shadow = mode == "shadow"

    # Compute original candidate hashes for audit log (never log raw confidential text/secrets)
    orig_cand_ids: List[str] = []
    orig_first_text = ""
    for i, c in enumerate(candidates or []):
        if isinstance(c, dict):
            cid = str(c.get("candidate_id") or f"cand-in-{i+1}")
            txt = str(c.get("answer_text") or c.get("text") or "")
        else:
            cid = str(getattr(c, "candidate_id", f"cand-in-{i+1}"))
            txt = str(getattr(c, "answer_text", ""))
        orig_cand_ids.append(cid)
        if not orig_first_text and txt:
            orig_first_text = txt
    orig_hash = sha256_text(orig_first_text)

    def _safe_fail(decision_code: str, safe_msg: str, err_code: str, reason: str) -> FinalizationResult:
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        c_hash = sha256_text(safe_msg)
        audit = {
            "event": "uuaae.finalization",
            "request_id": request_id,
            "endpoint": endpoint,
            "original_candidate_ids": orig_cand_ids,
            "selected_candidate_id": None,
            "decision": decision_code,
            "authorized": False,
            "original_answer_hash": orig_hash,
            "final_answer_hash": c_hash,
            "verification_status": decision_code,
            "evidence_reference_ids": [],
            "retrieval_attempts": 0,
            "duration_ms": dur_ms,
            "error_code": err_code,
            "legacy_path_invoked": legacy_path_invoked,
            "shadow_mode": is_shadow,
        }
        _emit_audit(audit, audit_callback)
        return FinalizationResult(
            request_id=request_id,
            final_answer=safe_msg,
            canonical_answer=safe_msg,
            canonical_answer_sha256=c_hash,
            decision=decision_code,
            authorized=False,
            selected_candidate_id=None,
            selected_model_id=None,
            verification_status=decision_code,
            evidence_references=[],
            provenance={"request_id": request_id, "authority": "U-UAAE/1.0", "error_code": err_code},
            retrieval_attempts=0,
            reason=reason,
            abstained=True,
            disagreement_detected=False,
            confidence={"composite": 0.0},
            candidate_ids=orig_cand_ids,
            shadow_mode=is_shadow,
            error_code=err_code,
            duration_ms=dur_ms,
            audit_record=audit,
        )

    if engine is None:
        return _safe_fail(
            "VERIFICATION_ERROR",
            _SAFE_UNAVAILABLE_MSG,
            "ARBITRATION_ENGINE_UNAVAILABLE",
            "U-UAAE engine instance is not initialized.",
        )

    # Merge explicit deterministic evidence (math / dialogue) into U-UAAE evidence pool
    det_ev = _build_deterministic_evidence(deterministic_policy, candidates)
    merged_evidence = list(evidence or []) + det_ev

    # Execute arbitration with strict timeout isolation
    pool = ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(
        engine.arbitrate,
        query,
        candidates,
        merged_evidence,
        mctx,
        retrieval_context,
    )
    try:
        arb_res: FinalArbitratedResponse = fut.result(timeout=max(0.05, float(timeout_seconds)))
    except FuturesTimeoutError:
        pool.shutdown(wait=False, cancel_futures=True)
        return _safe_fail(
            "VERIFICATION_TIMEOUT",
            _SAFE_TIMEOUT_MSG,
            "ARBITRATION_TIMEOUT",
            f"U-UAAE arbitration exceeded timeout ({timeout_seconds}s).",
        )
    except Exception as exc:
        pool.shutdown(wait=False, cancel_futures=True)
        return _safe_fail(
            "VERIFICATION_ERROR",
            _SAFE_ERROR_MSG,
            f"ARBITRATION_EXCEPTION:{type(exc).__name__}",
            f"U-UAAE raised {type(exc).__name__}; unverified output withheld.",
        )
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    # Enforce deterministic decision handling (NEVER allow RETRIEVE_MORE to escape unresolved)
    outcome = arb_res.outcome
    if outcome == ArbitrationOutcome.RETRIEVE_MORE:
        outcome = ArbitrationOutcome.ABSTAIN
        final_text = (
            "Bukti tambahan yang diperlukan belum mencukupi setelah batas percobaan pengambilan bukti, "
            "sehingga U-UAAE memilih abstain."
        )
        abstained = True
    else:
        final_text = redact_sensitive_output(arb_res.final_answer or "").strip()
        abstained = bool(arb_res.abstained or outcome == ArbitrationOutcome.ABSTAIN)
        if not final_text:
            outcome = ArbitrationOutcome.ABSTAIN
            abstained = True
            final_text = "Bukti terverifikasi tidak mencukupi untuk memberikan jawaban yang andal."

    cand_ids = [ce.candidate_id for ce in arb_res.candidate_evaluations] or orig_cand_ids
    ev_refs = [e.evidence_id for e in arb_res.evidence_used]
    c_hash = sha256_text(final_text)
    dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    prov = dict(arb_res.provenance or {})
    prov["request_id"] = arb_res.request_id
    prov["evidence_ids"] = ev_refs
    prov["canonical_answer_sha256"] = c_hash
    prov["endpoint"] = endpoint

    reasons = prov.get("decision_reasons") or []
    reason_str = "; ".join(str(r) for r in reasons) if reasons else outcome.value

    audit = {
        "event": "uuaae.finalization",
        "request_id": arb_res.request_id,
        "endpoint": endpoint,
        "original_candidate_ids": cand_ids,
        "selected_candidate_id": arb_res.selected_candidate_id,
        "decision": outcome.value,
        "authorized": not is_shadow,
        "original_answer_hash": orig_hash,
        "final_answer_hash": c_hash,
        "verification_status": arb_res.verification_status,
        "evidence_reference_ids": ev_refs,
        "retrieval_attempts": arb_res.retrieval_attempts,
        "duration_ms": dur_ms,
        "error_code": None,
        "legacy_path_invoked": legacy_path_invoked,
        "shadow_mode": is_shadow,
    }
    _emit_audit(audit, audit_callback)

    result = FinalizationResult(
        request_id=arb_res.request_id,
        final_answer=final_text,
        canonical_answer=final_text,
        canonical_answer_sha256=c_hash,
        decision=outcome.value,
        authorized=not is_shadow,
        selected_candidate_id=arb_res.selected_candidate_id,
        selected_model_id=arb_res.selected_model_id,
        verification_status=arb_res.verification_status,
        evidence_references=ev_refs,
        provenance=prov,
        retrieval_attempts=arb_res.retrieval_attempts,
        reason=reason_str,
        abstained=abstained,
        disagreement_detected=arb_res.disagreement_detected,
        confidence=arb_res.confidence.to_dict(),
        contributing_models=list(arb_res.contributing_models),
        candidate_ids=cand_ids,
        shadow_mode=is_shadow,
        error_code=None,
        duration_ms=dur_ms,
        audit_record=audit,
        raw_arbitration=arb_res,
    )

    # Mandatory 7-point integrity verification BEFORE returning!
    verify_response_consistency(
        result,
        delivered_text=result.final_answer,
        expected_request_id=request_id,
    )
    return result


def stream_authorized_answer(
    query: str,
    candidates: List[Any],
    evidence: List[Any],
    *,
    engine: Optional[UniversalArbitrationEngine] = None,
    endpoint: str = "/api/v2/arbitration/stream",
    model_context: Optional[Dict[str, Any]] = None,
    retrieval_context: Optional[Dict[str, Any]] = None,
    timeout_seconds: float = 15.0,
    chunk_size: int = 32,
) -> Iterator[str]:
    """
    Buffered SSE streaming generator.
    Buffers 100% of candidate verification & U-UAAE arbitration BEFORE emitting any token.
    Zero candidate tokens are ever streamed prior to authorization.
    """
    fin = enforce_final_answer(
        query=query,
        candidates=candidates,
        evidence=evidence,
        engine=engine,
        endpoint=endpoint,
        model_context=model_context,
        retrieval_context=retrieval_context,
        timeout_seconds=timeout_seconds,
    )
    yield f"event: decision\ndata: {json.dumps(fin.to_contract_dict(), ensure_ascii=False)}\n\n"
    text = fin.final_answer
    step = max(8, int(chunk_size))
    for i in range(0, len(text), step):
        yield f"event: token\ndata: {json.dumps({'text': text[i:i+step], 'request_id': fin.request_id}, ensure_ascii=False)}\n\n"
    yield f"event: done\ndata: {json.dumps({'request_id': fin.request_id, 'decision': fin.decision, 'authorized': fin.authorized}, ensure_ascii=False)}\n\n"


_BYPASS_DECISION = "ARBITRATION_BYPASSED"
_NATIVE_UNAVAILABLE_SENTINEL = "NATIVE_MODEL_UNAVAILABLE"


def bypass_arbitration(
    query: str,
    fallback_text: Optional[str],
    *,
    endpoint: str = "/ai/chat",
    model_context: Optional[Dict[str, Any]] = None,
    audit_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> FinalizationResult:
    """Finalize a response WITHOUT U-UAAE arbitration (runtime control: U-UAAE OFF).

    Used only when the runtime control disables U-UAAE. It never calls the arbitration
    engine and never claims verification:
    - empty or unavailable fallback text -> abstain (same as the safe-fail path)
    - otherwise -> decision ARBITRATION_BYPASSED, authorized=False,
      verification_status NOT_ARBITRATED, so downstream labels show it was not verified.
    Downstream consistency checks (verify_response_consistency) still apply to the result.
    """
    t0 = time.perf_counter()
    mctx = dict(model_context or {})
    request_id = str(mctx.get("request_id") or f"uaae-{uuid.uuid4().hex[:12]}")
    text = str(fallback_text or "").strip()
    query_hash = sha256_text(str(query or ""))

    if not text or _NATIVE_UNAVAILABLE_SENTINEL in text:
        safe_msg = _SAFE_UNAVAILABLE_MSG
        decision = "ABSTAIN"
        reason = "Arbitration disabled by runtime control and no safe fallback text was produced."
        abstained = True
        final_text = safe_msg
        error_code = "BYPASS_NO_SAFE_FALLBACK"
    else:
        final_text = text
        decision = _BYPASS_DECISION
        reason = "U-UAAE disabled by runtime control; fallback response pipeline used and NOT verified by U-UAAE."
        abstained = False
        error_code = None

    c_hash = sha256_text(final_text)
    dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    audit = {
        "event": "uuaae.finalization",
        "request_id": request_id,
        "endpoint": endpoint,
        "query_sha256": query_hash,
        "decision": decision,
        "authorized": False,
        "arbitration_bypassed": True,
        "final_answer_hash": c_hash,
        "verification_status": "NOT_ARBITRATED" if not abstained else decision,
        "retrieval_attempts": 0,
        "duration_ms": dur_ms,
        "error_code": error_code,
    }
    _emit_audit(audit, audit_callback)
    return FinalizationResult(
        request_id=request_id,
        final_answer=final_text,
        canonical_answer=final_text,
        canonical_answer_sha256=c_hash,
        decision=decision,
        authorized=False,
        selected_candidate_id=None,
        selected_model_id=None,
        verification_status="NOT_ARBITRATED" if not abstained else decision,
        evidence_references=[],
        provenance={
            "request_id": request_id,
            "authority": "U-UAAE/1.0",
            "arbitration_bypassed": True,
            "error_code": error_code,
        },
        retrieval_attempts=0,
        reason=reason,
        abstained=abstained,
        disagreement_detected=False,
        confidence={"composite": 0.0},
        candidate_ids=[],
        shadow_mode=False,
        error_code=error_code,
        duration_ms=dur_ms,
        audit_record=audit,
    )
