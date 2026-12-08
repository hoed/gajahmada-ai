"""
Modules F, G, H — Evidence Fusion, GNNM-Grounded Answer Generation & Knowledge Ingestion (`fusion.py`).
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import re
import threading
import time
from typing import Any, Dict, List, Optional

from gajahmada_ai.cognition.answer_relevance import select_best_passage
from gajahmada_ai.gnnm.gkds.registry import GKDSRegistry
from gajahmada_ai.gnnm.gkds.standard import GKDSDatasetMetadata, GKDSDatasetState


# ─── Module H (Path A): Temporary Web Evidence Store (TTL, never auto-trained) ──
class TemporaryWebEvidenceStore:
    """Ephemeral TTL cache for web evidence used to answer current queries without polluting training."""

    def __init__(self, ttl_seconds: float = 1800.0):
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._items: Dict[str, Dict[str, Any]] = {}

    def put(self, query: str, evidence_bundle: Dict[str, Any]) -> str:
        key = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()[:24]
        with self._lock:
            self._items[key] = {
                "query": query,
                "stored_at": time.time(),
                "expires_at": time.time() + self.ttl_seconds,
                "training_eligible": False,
                "bundle": evidence_bundle,
            }
        return key

    def get(self, query: str) -> Optional[Dict[str, Any]]:
        key = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()[:24]
        now = time.time()
        with self._lock:
            entry = self._items.get(key)
            if not entry:
                return None
            if now > entry["expires_at"]:
                self._items.pop(key, None)
                return None
            return entry["bundle"]


# ─── Module H (Path B): Verified Knowledge Ingestion via GKDS ──────────────────
class VerifiedGKDSIngestionBridge:
    """Promotes only validated, licensed & provenanced web knowledge through GKDS governance."""

    def __init__(self, registry: Optional[GKDSRegistry] = None):
        self.registry = registry or GKDSRegistry()

    def register_verified_web_source(
        self,
        *,
        dataset_name: str,
        publisher: str,
        source_url: str,
        license_name: str,
        language: str,
        content: str,
        reviewer_id: str,
        quality_score: float = 0.80,
    ) -> Dict[str, Any]:
        c_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        meta = GKDSDatasetMetadata(
            dataset_name=dataset_name,
            publisher=publisher,
            original_url=source_url,
            license=license_name,
            license_verification_status="UNREVIEWED",
            language=language or "id",
            domain_category="indonesian_national_knowledge" if language == "id" else "general_high_quality_text",
            document_count=1,
            token_count=max(1, len(content.split())),
            content_hash=c_hash,
            quality_score=quality_score,
            state=GKDSDatasetState.DISCOVERED,
            intended_roles=["rag"],
            provenance_notes="AWI verified web knowledge ingestion (RAG-only unless explicitly approved).",
        )
        self.registry.register_dataset(meta, actor_id=reviewer_id)
        rev = self.registry.verify_license_and_provenance(dataset_name, reviewer_id=reviewer_id)
        if rev["state"] == GKDSDatasetState.REJECTED.value:
            return rev
        self.registry.transition_state(dataset_name, GKDSDatasetState.APPROVED, actor_id=reviewer_id)
        self.registry.transition_state(dataset_name, GKDSDatasetState.INGESTED, actor_id=reviewer_id)
        self.registry.transition_state(dataset_name, GKDSDatasetState.VALIDATED, actor_id=reviewer_id)
        return self.registry.transition_state(
            dataset_name,
            GKDSDatasetState.RAG_READY,
            actor_id=reviewer_id,
            training_eligible=False,
            rag_eligible=True,
        )


# ─── Module F: Evidence Fusion ──────────────────────────────────────────────────
class AWIEvidenceFusion:
    """Combines internal RAG/GKDS passages with validated external web evidence."""

    def fuse(
        self,
        query: str,
        *,
        internal_passages: Optional[List[str]] = None,
        web_assessment: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        internal_list = [p for p in (internal_passages or []) if p and p.strip()]
        best_internal = select_best_passage(query, internal_list, min_score=0.55)

        web_sources = (web_assessment or {}).get("accepted_sources") or []
        best_web_passages = [f"{s['title']}: {s['excerpt']}" for s in web_sources if s.get("excerpt")]
        best_web = select_best_passage(query, best_web_passages, min_score=0.45)

        has_internal = best_internal is not None
        has_web = bool(web_sources)

        if has_internal and has_web:
            mode = "HYBRID_ANSWER"
        elif has_web:
            mode = "WEB_VERIFIED" if (web_assessment or {}).get("evidence_status") == "VERIFIED_FACT" else "WEB_SINGLE_SOURCE"
        elif has_internal:
            mode = "INTERNAL_KNOWLEDGE"
        else:
            mode = "INSUFFICIENT_EVIDENCE"

        return {
            "intelligence_mode": mode,
            "best_internal_passage": best_internal[0] if best_internal else None,
            "best_internal_score": round(best_internal[1], 4) if best_internal else 0.0,
            "best_web_passage": best_web[0] if best_web else (web_sources[0]["excerpt"] if web_sources else None),
            "web_sources": web_sources,
            "evidence_status": (web_assessment or {}).get("evidence_status", "INTERNAL_ONLY" if has_internal else "UNVERIFIED"),
            "conflict_note": (web_assessment or {}).get("conflict_note"),
        }


def _strip_source_title_prefix(text: str) -> str:
    """Drop synthetic 'Article Title (Wikipedia ID): ' prefix when the excerpt itself is a full sentence."""
    clean = (text or "").strip()
    m = re.match(r"^([^:\n]{2,100}):\s+(.{36,})$", clean, flags=re.DOTALL)
    if m:
        body = m.group(2).strip()
        if body and (body[-1] in ".!?…" or len(body.split()) >= 7):
            return body
    return clean


def _extract_direct_answer_sentence(query: str, passage: str, *, answer_type: Optional[str] = None) -> str:
    """
    Extract the most directly responsive answer window using relevance + answer-type validation (P0-E).
    Never returns an irrelevant raw paragraph when no sentence meets the relevance threshold.
    """
    from gajahmada_ai.cognition.answer_relevance import (
        answer_type_match_score,
        definitional_lead_quality,
        is_overview_or_definition_query,
        relevance_score,
        split_clean_sentences,
    )

    text = _strip_source_title_prefix(passage)
    if not text:
        return ""
    sents = [s.strip() for s in split_clean_sentences(text) if len(s.strip()) >= 12]
    if len(sents) <= 1:
        # Even for single-sentence passages, reject completely irrelevant raw text
        return text if relevance_score(query, text) >= 0.45 else ""

    is_overview = is_overview_or_definition_query(query)
    if is_overview:
        scored_ov = sorted(
            (
                (
                    round(relevance_score(query, s), 3),
                    round(answer_type_match_score(query, s, answer_type=answer_type), 3),
                    round(definitional_lead_quality(query, s, unit_index=idx), 3),
                    -idx,
                    idx,
                    s,
                )
                for idx, s in enumerate(sents)
            ),
            reverse=True,
        )
        best_rel, _, _, _, best_idx, best_sent = scored_ov[0]
        if best_rel >= 0.45:
            if (
                best_idx + 1 < len(sents)
                and len(sents[best_idx + 1]) >= 24
                and len(best_sent) + 1 + len(sents[best_idx + 1]) <= 480
            ):
                return f"{best_sent} {sents[best_idx + 1]}".strip()
            return best_sent
        return ""

    scored = sorted(
        (
            (
                round(relevance_score(query, s), 3),
                round(answer_type_match_score(query, s, answer_type=answer_type), 3),
                -len(s),
                -idx,
                s,
            )
            for idx, s in enumerate(sents)
        ),
        reverse=True,
    )
    best_score, _, _, _, best_sent = scored[0]
    if best_score >= 0.45:
        return best_sent
    return ""


# ─── Module G: GNNM-Grounded Answer Generation ──────────────────────────────────
class AWIAnswerGenerator:
    """Formats structured evidence for GNNM and produces grounded, cited responses."""

    def generate_answer(
        self,
        query: str,
        fused: Dict[str, Any],
        *,
        model_router: Optional[Any] = None,
        preferred_backend: Optional[str] = None,
        use_neural: bool = True,
        search_failed: bool = False,
        search_error_note: str = "",
        retrieved_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        ts = retrieved_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        mode = fused.get("intelligence_mode", "INSUFFICIENT_EVIDENCE")
        web_sources = fused.get("web_sources") or []
        conflict_note = fused.get("conflict_note")

        if mode == "INSUFFICIENT_EVIDENCE":
            if search_failed:
                ans = (
                    f"Pencarian internet gagal ({search_error_note or 'semua penyedia pencarian tidak tersedia'}), "
                    "dan pengetahuan internal tidak mencukupi untuk menjawab pertanyaan ini secara terverifikasi."
                )
            else:
                ans = (
                    "Informasi yang ditemukan belum cukup atau belum dapat diverifikasi dari sumber yang relevan, "
                    "sehingga saya tidak ingin mengarang jawaban."
                )
            return {"answer": ans, "used_gnnm": False, "used_model_id": None, "retrieved_at": ts}

        # Build structured untrusted evidence context for GNNM
        ctx_parts: List[str] = []
        if fused.get("best_internal_passage"):
            ctx_parts.append(f"[Pengetahuan Internal] {fused['best_internal_passage']}")
        for idx, src in enumerate(web_sources[:3], start=1):
            ctx_parts.append(f"[Sumber Web {idx} | {src['domain']} | {src['source_type']}] {src['title']}: {src['excerpt']}")
        structured_ctx = "\n".join(ctx_parts)

        used_gnnm = False
        used_model_id: Optional[str] = None
        candidate_text = ""
        if use_neural and model_router is not None:
            try:
                from gajahmada_ai.cognition.answer_relevance import relevance_score
                from gajahmada_ai.conversation.quality import assess_generation_quality

                active_b = (
                    model_router.get_active_neural_backend(preferred_backend=preferred_backend)
                    if preferred_backend is not None
                    else model_router.get_active_neural_backend()
                )
                if active_b is not None:
                    # Controlled generation with question-first prompt + 1 lower-temperature retry on incoherence
                    for temp in (0.2, 0.05):
                        gen = active_b.generate(
                            prompt=(
                                f"Pertanyaan: {query}\n"
                                f"Jawab pertanyaan di atas secara langsung, ringkas, dan akurat terlebih dahulu "
                                f"dengan menggunakan konteks pendukung berikut:\n{structured_ctx}\n\nJawaban:"
                            ),
                            context=structured_ctx,
                            max_tokens=160,
                            temperature=temp,
                        )
                        if gen.neural_used and gen.text and len(gen.text.strip()) >= 12:
                            q_check = assess_generation_quality(gen.text, query, evidence=structured_ctx)
                            if q_check.usable and relevance_score(query, gen.text) >= 0.45:
                                candidate_text = gen.text.strip()
                                used_gnnm = True
                                used_model_id = getattr(gen, "model_id", None)
                                break
            except Exception:
                used_gnnm = False

        if not candidate_text:
            # Direct answer candidate extraction using QueryAnalyzer answer_type (never raw irrelevant paragraph)
            from gajahmada_ai.arbitration.query_analyzer import classify_answer_type

            at = classify_answer_type(query)
            parts: List[str] = []
            if fused.get("best_web_passage"):
                direct = _extract_direct_answer_sentence(query, str(fused["best_web_passage"]), answer_type=at)
                if direct:
                    parts.append(direct)
            if fused.get("best_internal_passage"):
                direct_int = _extract_direct_answer_sentence(query, str(fused["best_internal_passage"]), answer_type=at)
                if direct_int:
                    if not parts:
                        parts.append(direct_int)
                    elif direct_int[:50] not in parts[0]:
                        parts.append(direct_int)
            if parts:
                candidate_text = "\n\n".join(parts)
            else:
                candidate_text = (
                    "Informasi yang ditemukan belum cukup relevan untuk menjawab pertanyaan ini secara langsung, "
                    "sehingga saya memilih untuk tidak mengarang jawaban."
                )

        if conflict_note:
            candidate_text += f"\n\nCatatan perbedaan sumber: {conflict_note}"

        if web_sources:
            src_lines = [
                f"{i}. [{s['title']}]({s['canonical_url']}) ({s['domain']} · {s['source_type']})"
                for i, s in enumerate(web_sources[:4], start=1)
            ]
            candidate_text += "\n\nSumber:\n" + "\n".join(src_lines) + f"\n\nDiperiksa pada: {ts}"

        return {
            "answer": candidate_text,
            "used_gnnm": used_gnnm,
            "used_model_id": used_model_id,
            "retrieved_at": ts,
            "evidence_context": structured_ctx,
        }
