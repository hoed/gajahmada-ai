"""
U-UAAE Adaptive Retrieval & AWI Controller (`gajahmada_ai/arbitration/retrieval_controller.py`).

Connects U-UAAE to existing AWI (`AWIOrchestrator`) and internal RAG/Knowledge
retrievers with:
- Maximum retrieval attempts
- Strict timeouts
- Per-minute rate limiting
- Source deduplication
- Prompt-injection isolation
- Suppression of unnecessary web retrieval for already-supported stable queries
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from gajahmada_ai.arbitration.evidence_manager import EvidenceManager
from gajahmada_ai.arbitration.schemas import EvidenceItem, QueryAnalysis


class AdaptiveRetrievalController:
    """Controls bounded, rate-limited, timeout-guarded adaptive retrieval for U-UAAE."""

    def __init__(
        self,
        *,
        awi_orchestrator: Optional[Any] = None,
        rag_retriever_fn: Optional[Callable[[str, int], List[Dict[str, Any]]]] = None,
        web_retriever_fn: Optional[Callable[[str, int], List[Dict[str, Any]]]] = None,
        max_attempts: int = 2,
        timeout_seconds: float = 8.0,
        rate_limit_per_minute: int = 30,
        evidence_manager: Optional[EvidenceManager] = None,
    ):
        self.awi_orchestrator = awi_orchestrator
        self.rag_retriever_fn = rag_retriever_fn
        self.web_retriever_fn = web_retriever_fn
        self.max_attempts = max(0, int(max_attempts))
        self.timeout_seconds = max(0.2, float(timeout_seconds))
        self.rate_limit_per_minute = max(1, int(rate_limit_per_minute))
        self.evidence_manager = evidence_manager or EvidenceManager()
        self._lock = threading.RLock()
        self._call_timestamps: Deque[float] = deque()

    def _allow_rate_limit(self, now: Optional[float] = None) -> bool:
        ts = now if now is not None else time.time()
        with self._lock:
            while self._call_timestamps and (ts - self._call_timestamps[0]) > 60.0:
                self._call_timestamps.popleft()
            if len(self._call_timestamps) >= self.rate_limit_per_minute:
                return False
            self._call_timestamps.append(ts)
            return True

    def generate_targeted_queries(self, query_analysis: QueryAnalysis, attempt: int) -> List[str]:
        base = query_analysis.query.strip()
        if attempt <= 1:
            if query_analysis.is_multi_part and query_analysis.sub_queries:
                return query_analysis.sub_queries[:2]
            return [base]
        # Second attempt: refine using extracted focus terms
        if query_analysis.focus_terms:
            refined = " ".join(t for t in query_analysis.focus_terms if not t.startswith("<"))[:120]
            if refined and refined.lower() != base.lower():
                return [f"{refined} sumber resmi"]
        return [base]

    def retrieve_more(
        self,
        query_analysis: QueryAnalysis,
        existing_evidence: List[EvidenceItem],
        *,
        attempt: int = 1,
        max_results: int = 5,
    ) -> Tuple[List[EvidenceItem], List[str]]:
        """
        Execute one bounded retrieval attempt (internal RAG + AWI web search)
        with timeout & rate-limit guards, returning merged deduplicated evidence + audit notes.
        """
        notes: List[str] = []
        if query_analysis.should_abstain_unanswerable:
            notes.append("RETRIEVAL_SKIPPED_UNANSWERABLE")
            return existing_evidence, notes
        if attempt > self.max_attempts:
            notes.append("RETRIEVAL_MAX_ATTEMPTS_REACHED")
            return existing_evidence, notes
        if not self._allow_rate_limit():
            notes.append("RETRIEVAL_RATE_LIMITED")
            return existing_evidence, notes

        queries = self.generate_targeted_queries(query_analysis, attempt)
        fetched_raw: List[Any] = []

        def _fetch_sync() -> List[Any]:
            items: List[Any] = []
            for q in queries:
                if self.rag_retriever_fn is not None:
                    try:
                        items.extend(self.rag_retriever_fn(q, max_results) or [])
                    except Exception as exc:
                        notes.append(f"RAG_RETRIEVAL_ERROR:{type(exc).__name__}")
                if self.web_retriever_fn is not None:
                    try:
                        items.extend(self.web_retriever_fn(q, max_results) or [])
                    except Exception as exc:
                        notes.append(f"WEB_RETRIEVAL_ERROR:{type(exc).__name__}")
                elif self.awi_orchestrator is not None:
                    try:
                        awi_res = self.awi_orchestrator.answer_query(
                            q,
                            internal_passages=[e.content for e in existing_evidence],
                        )
                        for src in (awi_res.get("sources") or []):
                            if isinstance(src, dict):
                                items.append({
                                    "content": src.get("snippet") or src.get("excerpt") or awi_res.get("answer", ""),
                                    "source_name": src.get("title") or src.get("domain") or "awi_web",
                                    "source_url": src.get("canonical_url") or src.get("source_url"),
                                    "published_at": src.get("publication_date"),
                                    "retrieved_at": src.get("retrieved_at"),
                                    "source_type": src.get("source_type", "web"),
                                    "verification_status": src.get("verification_status", "UNVERIFIED"),
                                })
                    except Exception as exc:
                        notes.append(f"AWI_RETRIEVAL_ERROR:{type(exc).__name__}")
            return items

        pool = ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(_fetch_sync)
        try:
            fetched_raw = fut.result(timeout=self.timeout_seconds)
            notes.append(f"RETRIEVAL_ATTEMPT_{attempt}_FETCHED:{len(fetched_raw)}")
        except FuturesTimeoutError:
            notes.append(f"RETRIEVAL_TIMEOUT_ATTEMPT_{attempt}")
            fetched_raw = []
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        # P0-B: Filter out irrelevant fetched documents before merging (never pad evidence count with noise)
        from gajahmada_ai.cognition.answer_relevance import relevance_score as _rel_score

        filtered_fetched: List[Any] = []
        dropped_irrelevant = 0
        for item in fetched_raw[: max(1, int(max_results)) * 2]:
            txt = (
                item.content
                if isinstance(item, EvidenceItem)
                else str(item.get("content") or item.get("excerpt") or item.get("snippet") or "")
                if isinstance(item, dict)
                else str(item)
            )
            if not txt.strip():
                continue
            if query_analysis.focus_terms and _rel_score(query_analysis.query, txt) < 0.45:
                dropped_irrelevant += 1
                continue
            filtered_fetched.append(item)
        if dropped_irrelevant:
            notes.append(f"RETRIEVAL_DROPPED_IRRELEVANT:{dropped_irrelevant}")

        merged, norm_notes = self.evidence_manager.normalize_evidence(
            list(existing_evidence) + filtered_fetched,
            query_analysis=query_analysis,
        )
        notes.extend(norm_notes)
        return merged, notes
