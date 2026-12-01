"""
GajahMada AI — Hybrid Knowledge Controller & GNNM Knowledge Adapter.

Coordinates all three knowledge systems without tightly coupling them to any single LLM backend:
1. Internal Knowledge (GNNM parameters via `ModelRouter`)
2. External Knowledge (documents, structured data, KG, distributed nodes via `HybridKnowledgeRetriever`)
3. Persistent Memory (via existing `MemoryManager`)

Also provides `GNNMKnowledgeAdapter` to connect token-budget-aware retrieved context
into `ModelRouter.route_generation(...)` while preserving all existing cognitive stages.
"""
import re
from typing import Any, Dict, List, Optional, Tuple

from gajahmada_ai.knowledge.context_builder import BuiltContext, TokenBudgetContextBuilder
from gajahmada_ai.knowledge.interfaces import (
    HybridKnowledgeConfig,
    KnowledgeAccessContext,
    KnowledgeController,
    RetrievalResult,
)
from gajahmada_ai.knowledge.retriever import HybridKnowledgeRetriever
from gajahmada_ai.knowledge.source_registry import SourceRegistry
from gajahmada_ai.reasoning.contradictions import ContradictionDetector


_PURE_MATH_RE = re.compile(r"^\s*(hitung|berapa|calculate|compute)?\s*[\d\s\+\-\*\/\(\)\.\^]+\??\s*$", re.IGNORECASE)
_SMALLTALK_RE = re.compile(r"^\s*(halo|hai|hello|hi|selamat pagi|selamat malam|terima kasih|thanks?)\W*$", re.IGNORECASE)
_BRACKET_CITE_RE = re.compile(r"\[([A-Za-z0-9_\-:.]{1,64})\]")
_SOURCE_ID_CITE_RE = re.compile(r"\bsource_id=([A-Za-z0-9_\-:.]{1,64})\b")
_URL_CITE_RE = re.compile(r"https?://[^\s)\]>'\"]+")


def _looks_indonesian(text: str) -> bool:
    tl = f" {(text or '').lower()} "
    id_markers = (" apa ", " siapa ", " kapan ", " bagaimana ", " jelaskan ", " berapa ", " tidak ", " indonesia ")
    return any(m in tl for m in id_markers)


_GROUNDING_STOPWORDS = {
    "apa", "apakah", "siapa", "kapan", "dimana", "di", "ke", "dari", "yang", "dan", "atau",
    "pada", "tahun", "ini", "itu", "adalah", "dalam", "untuk", "dengan", "berapa", "berapakah",
    "sebutkan", "jelaskan", "what", "who", "when", "where", "which", "the", "and", "for", "with",
    "from", "into", "does", "did", "was", "were", "are", "how",
}


def _has_meaningful_query_overlap(query: str, content: str) -> bool:
    q_toks = [
        t for t in re.findall(r"[a-z0-9]+", (query or "").lower())
        if len(t) >= 3 and t not in _GROUNDING_STOPWORDS
    ]
    if not q_toks:
        return True
    c_toks = set(re.findall(r"[a-z0-9]+", (content or "").lower()))
    overlap = sum(1 for t in q_toks if t in c_toks)
    if len(q_toks) <= 2:
        return overlap >= 1
    return (overlap / len(q_toks)) >= 0.30 or overlap >= 3


def verify_citations_against_evidence(
    text: str,
    included_sources: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Validate all inline citations (`[1]`, `[source_id]`, `source_id=...`, and URLs)
    against `included_sources`. Any ungrounded reference is flagged and stripped.
    """
    allowed_indices = {str(s.get("index")) for s in included_sources if s.get("index") is not None}
    allowed_ids = {
        str(val)
        for s in included_sources
        for val in (s.get("source_id"), s.get("record_id"))
        if val
    }
    allowed_urls = {str(s["source_url"]).rstrip("/") for s in included_sources if s.get("source_url")}

    valid_citations: List[str] = []
    fabricated_citations: List[str] = []
    cleaned = text or ""

    for m in _BRACKET_CITE_RE.finditer(text or ""):
        token = m.group(1).strip()
        if token in allowed_indices or token in allowed_ids:
            valid_citations.append(f"[{token}]")
        else:
            fabricated_citations.append(f"[{token}]")
            cleaned = cleaned.replace(f"[{token}]", "")

    for m in _SOURCE_ID_CITE_RE.finditer(text or ""):
        sid = m.group(1).strip()
        if sid in allowed_ids:
            valid_citations.append(f"source_id={sid}")
        else:
            fabricated_citations.append(f"source_id={sid}")
            cleaned = cleaned.replace(f"source_id={sid}", "[unverified-citation-removed]")

    for m in _URL_CITE_RE.finditer(text or ""):
        u = m.group(0).rstrip(".,;:")
        if u.rstrip("/") in allowed_urls:
            valid_citations.append(u)
        else:
            fabricated_citations.append(u)
            cleaned = cleaned.replace(u, "[unverified-url-removed]")

    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return {
        "clean": len(fabricated_citations) == 0,
        "valid_citations": sorted(set(valid_citations)),
        "fabricated_citations": fabricated_citations,
        "sanitized_text": cleaned,
    }


class HybridKnowledgeController(KnowledgeController):
    """Unified controller orchestrating Internal, External, and Persistent Memory access."""

    def __init__(
        self,
        retriever: HybridKnowledgeRetriever,
        source_registry: Optional[SourceRegistry] = None,
        context_builder: Optional[TokenBudgetContextBuilder] = None,
        config: Optional[HybridKnowledgeConfig] = None,
        contradiction_detector: Optional[ContradictionDetector] = None,
    ):
        self.retriever = retriever
        self.source_registry = source_registry or SourceRegistry()
        if getattr(self.retriever, "source_registry", None) is None:
            self.retriever.source_registry = self.source_registry
        self.config = config or HybridKnowledgeConfig()
        self.context_builder = context_builder or TokenBudgetContextBuilder(
            max_seq_len=max(256, self.config.max_context_tokens)
        )
        self.contradiction_detector = contradiction_detector or ContradictionDetector()
        self._agent_policies: Dict[str, Dict[str, Any]] = {}

    def register_agent_policy(self, agent_id: str, policy: Dict[str, Any]):
        """Configure agent-specific retrieval boundaries (allowed layers, source types, max_results)."""
        self._agent_policies[agent_id] = dict(policy)

    def _apply_agent_policy(self, ctx: KnowledgeAccessContext) -> KnowledgeAccessContext:
        if not ctx.agent_id or ctx.agent_id not in self._agent_policies:
            return ctx
        pol = self._agent_policies[ctx.agent_id]
        return KnowledgeAccessContext(
            actor_id=ctx.actor_id,
            actor_role=ctx.actor_role,
            agent_id=ctx.agent_id,
            node_id=ctx.node_id,
            org_id=ctx.org_id,
            allowed_source_types=pol.get("allowed_source_types", ctx.allowed_source_types),
            allowed_visibilities=pol.get("allowed_visibilities", ctx.allowed_visibilities),
            include_external=pol.get("include_external", ctx.include_external),
            include_memory=pol.get("include_memory", ctx.include_memory),
            include_distributed=pol.get("include_distributed", ctx.include_distributed),
            max_results=int(pol.get("max_results", ctx.max_results)),
        )

    def should_retrieve(self, query: str, access_context: KnowledgeAccessContext) -> Tuple[bool, str]:
        if not self.config.enabled:
            return False, "hybrid_knowledge_disabled"
        clean = (query or "").strip()
        if not clean:
            return False, "empty_query"
        if _PURE_MATH_RE.match(clean):
            return False, "deterministic_math_no_retrieval_needed"
        if _SMALLTALK_RE.match(clean):
            return False, "conversational_greeting_internal_only"
        return True, "retrieval_recommended"

    def detect_conflicts(self, results: List[RetrievalResult]) -> List[Dict[str, Any]]:
        if len(results) < 2:
            return []
        out: List[Dict[str, Any]] = []
        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                ra = results[i].record
                rb = results[j].record
                found = self.contradiction_detector.check_pair(
                    ra.record_id, ra.content, rb.record_id, rb.content
                )
                if found is not None:
                    out.append(dict(found.__dict__))
        return out

    def query(
        self,
        query: str,
        access_context: KnowledgeAccessContext,
        top_k: Optional[int] = None,
        metadata_filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        effective_ctx = self._apply_agent_policy(access_context)
        need_retrieval, reason = self.should_retrieve(query, effective_ctx)
        if not need_retrieval:
            return {
                "retrieval_executed": False,
                "reason": reason,
                "results": [],
                "conflicts": [],
                "memory_compatible_records": [],
                "knowledge_layers_used": {"external": 0, "memory": 0, "distributed": 0},
            }

        k = top_k if top_k is not None else min(effective_ctx.max_results, self.config.max_results)
        hits = self.retriever.retrieve(
            query=query,
            access_context=effective_ctx,
            top_k=max(1, int(k)),
            metadata_filters=metadata_filters,
        )
        conflicts = self.detect_conflicts(hits)

        layers = {"external": 0, "memory": 0, "distributed": 0}
        for h in hits:
            layer = h.record.knowledge_layer
            if layer in layers:
                layers[layer] += 1

        return {
            "retrieval_executed": True,
            "reason": reason,
            "results": hits,
            "conflicts": conflicts,
            "memory_compatible_records": [h.record.to_memory_compatible_dict() for h in hits],
            "knowledge_layers_used": layers,
        }

    def build_context(
        self,
        question: str,
        results: List[RetrievalResult],
        max_context_tokens: Optional[int] = None,
    ) -> BuiltContext:
        return self.context_builder.build(
            question=question,
            results=results,
            max_context_tokens=max_context_tokens or self.config.max_context_tokens,
        )


class GNNMKnowledgeAdapter:
    """
    Non-invasive adapter bridging `HybridKnowledgeController` and existing `ModelRouter`.
    Does NOT replace `ModelRouter` or bypass `CognitiveReasoningPipeline`.
    """

    def __init__(
        self,
        model_router: Any,
        knowledge_controller: HybridKnowledgeController,
    ):
        self.model_router = model_router
        self.knowledge_controller = knowledge_controller

    def generate(
        self,
        question: str,
        actor_context: KnowledgeAccessContext,
        options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        opts = options or {}
        top_k = opts.get("top_k")
        max_tokens = int(opts.get("max_tokens", 128))
        temperature = float(opts.get("temperature", 0.6))
        metadata_filters = opts.get("metadata_filters")

        retrieval_pkg = self.knowledge_controller.query(
            query=question,
            access_context=actor_context,
            top_k=top_k,
            metadata_filters=metadata_filters,
        )
        hits: List[RetrievalResult] = retrieval_pkg["results"]

        # Per-request IMMUTABLE TokenBudgetContextBuilder (Concurrency-safe: NEVER mutates shared builder!)
        active_backend = self.model_router.get_active_neural_backend() if self.model_router else None
        max_ctx_tokens = opts.get("max_context_tokens", self.knowledge_controller.config.max_context_tokens)
        req_max_seq = self.knowledge_controller.context_builder.max_seq_len
        req_tokenizer = self.knowledge_controller.context_builder.tokenizer
        if active_backend is not None:
            backend_ctx = getattr(getattr(active_backend, "metadata", None), "context_window", None)
            if isinstance(backend_ctx, int) and backend_ctx > 64:
                req_max_seq = backend_ctx
            gnnm_eng = getattr(active_backend, "_gnnm_engine", None)
            if gnnm_eng is not None and hasattr(gnnm_eng, "tokenizer"):
                req_tokenizer = gnnm_eng.tokenizer

        per_request_builder = TokenBudgetContextBuilder(
            max_seq_len=req_max_seq,
            reserved_output_tokens=min(max_tokens, self.knowledge_controller.context_builder.reserved_output_tokens),
            tokenizer=req_tokenizer,
            system_instructions=self.knowledge_controller.context_builder.system_instructions,
        )
        built = per_request_builder.build(
            question=question,
            results=hits,
            max_context_tokens=max_ctx_tokens,
        )

        gen_res = self.model_router.route_generation(
            prompt=question,
            context=built.context_block,
            task_type=opts.get("task_type", "general"),
            max_tokens=max_tokens,
            temperature=temperature,
        )

        grounded_mode = bool(opts.get("grounded_mode", False))
        min_grounded_score = float(opts.get("min_grounded_score", 0.34 if grounded_mode else 0.22))
        verified_hits = [
            h for h in hits if h.record.verification_status in ("VERIFIED", "INDEPENDENTLY_VERIFIED", "SOURCE_CORROBORATED")
        ]
        stale_hits = [h for h in hits if getattr(h, "is_stale", False)]
        unverified_hits = [h for h in hits if h not in verified_hits]
        conflicts = list(retrieval_pkg.get("conflicts") or [])
        usable_verified = [
            h for h in verified_hits
            if h.score >= min_grounded_score
            and not getattr(h, "is_stale", False)
            and (not grounded_mode or _has_meaningful_query_overlap(question, h.record.content))
        ]
        insufficient_evidence = (len(hits) == 0) or (grounded_mode and len(usable_verified) == 0)

        citation_check = verify_citations_against_evidence(gen_res.text or "", built.included_sources)
        final_text = citation_check["sanitized_text"] if not citation_check["clean"] else (gen_res.text or "")

        stale_warnings = [
            f"Stale source '{h.record.source_id or h.record.record_id}' (age={round(getattr(h, 'age_days', 0.0), 1)}d)"
            for h in stale_hits
        ]
        if grounded_mode and insufficient_evidence:
            if _looks_indonesian(question):
                final_text = (
                    "Informasi terverifikasi tidak mencukupi untuk menjawab pertanyaan ini secara akurat "
                    "dari sumber bukti yang tersedia."
                )
            else:
                final_text = (
                    "Insufficient verified evidence is available in the authorized knowledge base "
                    "to establish a grounded answer."
                )
            citation_check = {
                "clean": True,
                "valid_citations": [],
                "fabricated_citations": [],
                "sanitized_text": final_text,
            }
            verification_status = "INSUFFICIENT_EVIDENCE"
            grounded_ok = False
        elif conflicts:
            verification_status = "CONTRADICTED"
            grounded_ok = False
            conflict_note = (
                f" [Contradiction detected across {len(conflicts)} evidence pair(s); "
                "claims remain unverified pending human or primary source resolution.]"
            )
            if grounded_mode and conflict_note.strip() not in final_text:
                final_text = (final_text + conflict_note).strip()
        elif unverified_hits and not verified_hits:
            verification_status = "UNVERIFIED"
            grounded_ok = False
            if grounded_mode:
                final_text = (
                    f"{final_text} [Note: retrieved sources are UNVERIFIED and not established as fact.]"
                ).strip()
        else:
            verification_status = "VERIFIED" if verified_hits else "UNVERIFIED"
            grounded_ok = bool(verified_hits) and citation_check["clean"]

        if grounded_mode and stale_warnings and not insufficient_evidence:
            final_text = f"{final_text} [Stale warning: {'; '.join(stale_warnings)}]".strip()

        retrieval_quality = {
            "retrieval_executed": retrieval_pkg["retrieval_executed"],
            "retrieved_count": len(hits),
            "verified_count": len(verified_hits),
            "unverified_count": len(unverified_hits),
            "stale_count": len(stale_hits),
            "conflict_count": len(conflicts),
            "top_score": round(hits[0].score, 4) if hits else 0.0,
            "all_have_content_hash": all(bool(s.get("content_hash")) for s in built.included_sources),
            "stale_warnings": stale_warnings,
        }
        generation_quality = {
            "neural_used": gen_res.neural_used,
            "grounded_mode": grounded_mode,
            "grounded_ok": grounded_ok,
            "insufficient_evidence": insufficient_evidence,
            "verification_status": verification_status,
            "valid_citations": citation_check["valid_citations"],
            "fabricated_citations_detected": citation_check["fabricated_citations"],
            "citation_integrity_clean": citation_check["clean"],
        }

        return {
            "generation": gen_res,
            "text": final_text,
            "neural_used": gen_res.neural_used,
            "backend_name": gen_res.backend_name,
            "model_id": gen_res.model_id,
            "retrieval_executed": retrieval_pkg["retrieval_executed"],
            "sources": built.included_sources,
            "conflicts": conflicts,
            "knowledge_layers_used": retrieval_pkg["knowledge_layers_used"],
            "token_budget": built.token_budget,
            "memory_compatible_records": retrieval_pkg["memory_compatible_records"],
            "verification_status": verification_status,
            "insufficient_evidence": insufficient_evidence,
            "stale_warnings": stale_warnings,
            "citation_verification": citation_check,
            "retrieval_quality": retrieval_quality,
            "generation_quality": generation_quality,
        }
