"""
Module J — AWI REST API Router (`/api/v2/awi/*`).
"""
from __future__ import annotations

from typing import Any, Callable, Dict
from fastapi import APIRouter, HTTPException

from gajahmada_ai.awi.security import AWISecurityError


def create_awi_router(get_runtime: Callable[[], Dict[str, Any]]) -> APIRouter:
    router = APIRouter(prefix="/api/v2/awi", tags=["awi"])

    def _awi():
        rt = get_runtime()
        awi = rt.get("awi")
        if awi is None:
            raise HTTPException(status_code=503, detail="AWI orchestrator not initialized")
        return awi

    def _awi_acquisition():
        """Return AWI only when runtime control allows external acquisition (search/crawl)."""
        awi = _awi()
        if not awi.is_enabled():
            raise HTTPException(
                status_code=503,
                detail="AWI is disabled by runtime control (awi_enabled=false); no external acquisition performed.",
            )
        return awi

    @router.get("/status")
    def awi_status():
        return _awi().status()

    @router.get("/sources")
    def awi_sources(limit: int = 50):
        srcs = _awi().list_recent_sources(limit=limit)
        return {"count": len(srcs), "sources": srcs}

    @router.post("/search")
    def awi_search(payload: Dict[str, Any]):
        from datetime import datetime, timezone
        from gajahmada_ai.runtime_controls.store import bump_counter

        query = str(payload.get("query", "")).strip()
        if not query:
            raise HTTPException(status_code=400, detail="query is required")
        awi = _awi_acquisition()
        now_ts = datetime.now(timezone.utc).isoformat()
        bump_counter("awi_invocations", timestamp=now_ts)
        bump_counter("awi_search_count", timestamp=now_ts)
        res = awi.search_engine.search(
            query,
            max_results=int(payload.get("max_results", 5)),
            requires_official_source=bool(payload.get("requires_official_source", False)),
        )
        if res.get("search_succeeded"):
            bump_counter("awi_success", timestamp=now_ts)
        return res

    @router.post("/crawl")
    def awi_crawl(payload: Dict[str, Any]):
        from datetime import datetime, timezone
        from gajahmada_ai.runtime_controls.store import bump_counter

        url = str(payload.get("url", "")).strip()
        if not url:
            raise HTTPException(status_code=400, detail="url is required")
        try:
            awi = _awi_acquisition()
            now_ts = datetime.now(timezone.utc).isoformat()
            bump_counter("awi_invocations", timestamp=now_ts)
            bump_counter("awi_crawl_count", timestamp=now_ts)
            page = awi.crawler.fetch_page(url)
            bump_counter("awi_success", timestamp=now_ts)
            return page.to_dict()
        except HTTPException:
            raise
        except AWISecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Crawl failed: {type(exc).__name__}") from exc

    @router.post("/verify")
    def awi_verify(payload: Dict[str, Any]):
        query = str(payload.get("query", "")).strip()
        raw_items = list(payload.get("sources") or [])
        if not query:
            raise HTTPException(status_code=400, detail="query is required")
        return _awi().validator.assess_evidence_set(query, raw_items)

    return router
