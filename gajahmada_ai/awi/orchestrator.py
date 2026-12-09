"""
Modules J & K — AWI End-to-End Orchestrator & Observability (`orchestrator.py`).
"""
from __future__ import annotations

from datetime import datetime, timezone
import re
import time
from typing import Any, Callable, Dict, List, Optional

from gajahmada_ai.runtime_controls.store import bump_counter

from gajahmada_ai.awi.crawler import AWIWebCrawler
from gajahmada_ai.awi.fusion import (
    AWIAnswerGenerator,
    AWIEvidenceFusion,
    TemporaryWebEvidenceStore,
    VerifiedGKDSIngestionBridge,
)
from gajahmada_ai.awi.router import AWIQueryRouter, AWIStrategy
from gajahmada_ai.awi.search import AWISearchEngine
from gajahmada_ai.awi.validator import AWISourceValidator


class AWIOrchestrator:
    """Coordinates Query Router -> Search -> Crawler -> Validator -> Fusion -> GNNM Answer."""

    def __init__(
        self,
        *,
        router: Optional[AWIQueryRouter] = None,
        search_engine: Optional[AWISearchEngine] = None,
        crawler: Optional[AWIWebCrawler] = None,
        validator: Optional[AWISourceValidator] = None,
        fusion: Optional[AWIEvidenceFusion] = None,
        generator: Optional[AWIAnswerGenerator] = None,
        temp_store: Optional[TemporaryWebEvidenceStore] = None,
        gkds_bridge: Optional[VerifiedGKDSIngestionBridge] = None,
        model_router: Optional[Any] = None,
        enabled_gate: Optional[Callable[[], bool]] = None,
    ):
        # Runtime ON/OFF gate (AWI control), read on every call. None keeps legacy behavior (enabled).
        # A gate that raises is treated as OFF: no external acquisition without a confirmed setting.
        self._enabled_gate = enabled_gate
        self.router = router or AWIQueryRouter()
        self.search_engine = search_engine or AWISearchEngine()
        self.crawler = crawler or AWIWebCrawler()
        self.validator = validator or AWISourceValidator()
        self.fusion = fusion or AWIEvidenceFusion()
        self.generator = generator or AWIAnswerGenerator()
        self.temp_store = temp_store or TemporaryWebEvidenceStore()
        self.gkds_bridge = gkds_bridge
        self.model_router = model_router
        self._recent_sources: List[Dict[str, Any]] = []

    def is_enabled(self) -> bool:
        if self._enabled_gate is None:
            return True
        try:
            return bool(self._enabled_gate())
        except Exception:
            return False

    def disabled_result(self) -> Dict[str, Any]:
        """Result shape while AWI is OFF: no search, crawl, temp cache, or external evidence."""
        ts_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        return {
            "answer": "",
            "intelligence_mode": "AWI_DISABLED",
            "search_performed": False,
            "sources": [],
            "evidence_status": "NOT_ACQUIRED",
            "stages": [{"stage": "AWI Control", "status": "DISABLED"}],
            "retrieval_metadata": {
                "routing_decision": None,
                "search_provider": [],
                "search_latency_ms": 0.0,
                "search_results_count": 0,
                "crawled_pages_count": 0,
                "accepted_sources_count": 0,
                "retrieval_latency_ms": 0.0,
                "generation_latency_ms": 0.0,
                "used_gnnm": False,
                "used_model_id": None,
                "selected_model": "auto",
                "preferred_backend": None,
                "awi_enabled": False,
                "final_answer_status": "AWI_DISABLED",
            },
            "timestamps": {"retrieved_at": ts_now, "total_latency_ms": 0.0},
            "errors": ["awi_disabled"],
        }

    def status(self) -> Dict[str, Any]:
        configured = self.search_engine.configured_providers()
        return {
            "module": "GajahMada Automatic Web Intelligence (AWI)",
            "active": True,
            "runtime_enabled": self.is_enabled(),
            "configured_search_providers": configured,
            "optional_api_providers": {
                "brave_search": "brave_search" in configured,
                "tavily": "tavily" in configured,
                "searxng": "searxng" in configured,
            },
            "recent_sources_count": len(self._recent_sources),
            "cache_ttl_seconds": self.temp_store.ttl_seconds,
            "security": {
                "ssrf_protection": True,
                "redirect_validation": True,
                "prompt_injection_filtering": True,
                "rate_limiting": True,
            },
        }

    def list_recent_sources(self, limit: int = 50) -> List[Dict[str, Any]]:
        return list(self._recent_sources[-int(limit) :])

    def answer_query(
        self,
        query: str,
        *,
        internal_passages: Optional[List[str]] = None,
        rag_scores: Optional[List[float]] = None,
        force_web: bool = False,
        model_router: Optional[Any] = None,
        preferred_backend: Optional[str] = None,
        selected_model: Optional[str] = None,
        use_neural: bool = True,
    ) -> Dict[str, Any]:
        if not self.is_enabled():
            # AWI OFF: no search, crawl, temp-cache lookup, or background work.
            return self.disabled_result()
        t_start = time.time()
        stages: List[Dict[str, str]] = [{"stage": "Internal Knowledge Search", "status": "COMPLETED"}]
        errors: List[str] = []

        explicit_urls = re.findall(r"https?://[^\s\"'<>]+", query or "")
        route = self.router.route(
            query,
            internal_passages=internal_passages,
            rag_scores=rag_scores,
            has_explicit_url=bool(explicit_urls),
        )

        search_performed = False
        search_res: Optional[Dict[str, Any]] = None
        crawl_res: Optional[Dict[str, Any]] = None
        web_assessment: Optional[Dict[str, Any]] = None
        search_failed = False
        search_err_note = ""

        if route.strategy == AWIStrategy.ABSTAIN_UNANSWERABLE and not force_web:
            ts_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            stages.append({"stage": "Validating Evidence", "status": "UNANSWERABLE_ABSTAINED"})
            stages.append({"stage": "Generating Answer", "status": "INSUFFICIENT_EVIDENCE"})
            return {
                "answer": "Informasi tersebut belum dapat diverifikasi saat ini (masa depan/tidak dapat dipastikan), sehingga saya tidak ingin mengarang jawaban.",
                "intelligence_mode": "INSUFFICIENT_EVIDENCE",
                "search_performed": False,
                "sources": [],
                "evidence_status": "UNANSWERABLE",
                "stages": stages,
                "retrieval_metadata": {
                    "routing_decision": route.to_dict(),
                    "search_provider": [],
                    "search_latency_ms": 0.0,
                    "search_results_count": 0,
                    "crawled_pages_count": 0,
                    "accepted_sources_count": 0,
                    "retrieval_latency_ms": 0.0,
                    "generation_latency_ms": 0.0,
                    "used_gnnm": False,
                    "selected_model": selected_model or "auto",
                    "awi_enabled": True,
                    "final_answer_status": "INSUFFICIENT_EVIDENCE",
                },
                "timestamps": {"retrieved_at": ts_now, "total_latency_ms": round((time.time() - t_start) * 1000.0, 2)},
                "errors": [],
            }

        need_web = force_web or route.strategy in (AWIStrategy.WEB_SEARCH_REQUIRED, AWIStrategy.HYBRID_INTELLIGENCE)
        if need_web:
            cached_bundle = self.temp_store.get(query) if not explicit_urls else None
            if cached_bundle is not None:
                web_assessment = cached_bundle
                search_performed = True
                stages.append({"stage": "Web Search", "status": "CACHE_HIT"})
                stages.append({"stage": "Crawling Sources", "status": "CACHE_HIT"})
                stages.append({"stage": "Validating Evidence", "status": "COMPLETED"})
            else:
                if explicit_urls:
                    stages.append({"stage": "Web Search", "status": "SKIPPED_EXPLICIT_URL"})
                    bump_counter("awi_crawl_count", timestamp=datetime.now(timezone.utc).isoformat())
                    crawl_res = self.crawler.crawl_urls(explicit_urls)
                    raw_items = crawl_res.get("pages") or []
                    errors.extend(f"{e['url']}: {e['error']}" for e in (crawl_res.get("errors") or []))
                    stages.append({"stage": "Crawling Sources", "status": "COMPLETED" if raw_items else "FAILED"})
                else:
                    search_performed = True
                    bump_counter("awi_search_count", timestamp=datetime.now(timezone.utc).isoformat())
                    search_res = self.search_engine.search(
                        query,
                        max_results=5,
                        requires_official_source=route.requires_official_source,
                    )
                    if not search_res["search_succeeded"]:
                        search_failed = True
                        search_err_note = "; ".join(
                            f"{pe['provider']}:{pe['error']}" for pe in search_res.get("provider_errors", [])
                        ) or "no_providers"
                        errors.append(f"SEARCH_FAILED: {search_err_note}")
                        stages.append({"stage": "Web Search", "status": "FAILED"})
                        raw_items = []
                    else:
                        stages.append({"stage": "Web Search", "status": "COMPLETED"})
                        hits = search_res.get("results") or []
                        # Keep rich pre-summarized hits (Wikipedia REST summary, LiveData) without slow HTML re-crawl
                        rich_hits = [
                            h for h in hits
                            if h.get("provider") in ("wikipedia_api", "live_data") and len(h.get("snippet", "")) >= 80
                        ]
                        rich_urls = {h["url"] for h in rich_hits}
                        urls_to_crawl = [h["url"] for h in hits if h.get("url") and h["url"] not in rich_urls][:3]
                        if urls_to_crawl:
                            bump_counter("awi_crawl_count", timestamp=datetime.now(timezone.utc).isoformat())
                        crawl_res = self.crawler.crawl_urls(urls_to_crawl) if urls_to_crawl else {"crawled_count": 0, "pages": [], "errors": []}
                        crawled_pages = crawl_res.get("pages") or []
                        crawled_urls = {p["source_url"] for p in crawled_pages}
                        raw_items = list(crawled_pages)
                        for h in hits:
                            if h["url"] not in crawled_urls and h.get("snippet"):
                                raw_items.append({
                                    "source_url": h["url"],
                                    "final_url": h["url"],
                                    "canonical_url": h["url"],
                                    "domain": h.get("domain", ""),
                                    "title": h.get("title", ""),
                                    "content": h.get("snippet", ""),
                                    "publication_date": h.get("published_at"),
                                    "retrieved_at": datetime.now(timezone.utc).isoformat(),
                                })
                        stages.append({"stage": "Crawling Sources", "status": "COMPLETED" if (crawled_pages or rich_hits) else "SNIPPET_ONLY"})

                web_assessment = self.validator.assess_evidence_set(query, raw_items)
                stages.append({"stage": "Validating Evidence", "status": web_assessment["evidence_status"]})
                if web_assessment.get("accepted_sources"):
                    bump_counter("awi_success", timestamp=datetime.now(timezone.utc).isoformat())
                    self.temp_store.put(query, web_assessment)
                    for src in web_assessment["accepted_sources"]:
                        self._recent_sources.append(src)
                    if len(self._recent_sources) > 200:
                        self._recent_sources = self._recent_sources[-200:]

        t_gen0 = time.time()
        fused = self.fusion.fuse(
            query,
            internal_passages=internal_passages,
            web_assessment=web_assessment,
        )
        gen = self.generator.generate_answer(
            query,
            fused,
            model_router=model_router or self.model_router,
            preferred_backend=preferred_backend,
            use_neural=use_neural,
            search_failed=search_failed,
            search_error_note=search_err_note,
        )
        gen_ms = round((time.time() - t_gen0) * 1000.0, 2)
        stages.append({"stage": "Generating Answer", "status": fused["intelligence_mode"]})

        total_ms = round((time.time() - t_start) * 1000.0, 2)
        sources = fused.get("web_sources") or []
        return {
            "answer": gen["answer"],
            "intelligence_mode": fused["intelligence_mode"],
            "search_performed": search_performed,
            "sources": sources,
            "evidence_status": fused["evidence_status"],
            "stages": stages,
            "retrieval_metadata": {
                "routing_decision": route.to_dict(),
                "search_provider": (search_res or {}).get("providers_used", []),
                "search_latency_ms": (search_res or {}).get("latency_ms", 0.0),
                "search_results_count": (search_res or {}).get("result_count", 0),
                "crawled_pages_count": (crawl_res or {}).get("crawled_count", 0),
                "accepted_sources_count": len(sources),
                "retrieval_latency_ms": round(total_ms - gen_ms, 2),
                "generation_latency_ms": gen_ms,
                "used_gnnm": gen.get("used_gnnm", False),
                "used_model_id": gen.get("used_model_id"),
                "selected_model": selected_model or "auto",
                "preferred_backend": preferred_backend,
                "awi_enabled": True,
                "final_answer_status": fused["intelligence_mode"],
            },
            "timestamps": {
                "retrieved_at": gen["retrieved_at"],
                "total_latency_ms": total_ms,
            },
            "errors": errors,
        }
