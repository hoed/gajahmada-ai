"""
Module B — Pluggable AWI Web Search Engine (`search.py`).

Supports multiple configurable adapters (Wikipedia, DuckDuckGo, Brave, Tavily, SearXNG)
with timeout/retry, rate limiting, deduplication, relevance + official-source ranking,
and honest provider failure reporting (never claims success when providers fail).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import re
import time
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from gajahmada_ai.awi.security import DomainRateLimiter, sanitize_web_text, validate_web_url

_OFFICIAL_DOMAIN_SUFFIXES = (".go.id", ".gov", ".gov.uk", ".edu", ".ac.id", ".who.int", ".un.org", ".europa.eu")
_ESTABLISHED_REF_DOMAINS = ("wikipedia.org", "wikidata.org", "britannica.com", "reuters.com", "apnews.com", "bbc.com", "kompas.com", "antaranews.com", "tempo.co")


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    provider: str
    domain: str = ""
    rank_score: float = 0.0
    is_official: bool = False
    published_at: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.domain and self.url:
            self.domain = (urlparse(self.url).hostname or "").lower()
        self.is_official = any(self.domain.endswith(suf) for suf in _OFFICIAL_DOMAIN_SUFFIXES)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SearchProviderAdapter:
    name: str = "base"

    def is_configured(self) -> bool:
        return True

    def search(self, query: str, max_results: int = 5, timeout: float = 5.0) -> List[SearchResult]:
        raise NotImplementedError


class WikipediaSearchAdapter(SearchProviderAdapter):
    name = "wikipedia_api"

    def search(self, query: str, max_results: int = 4, timeout: float = 5.0) -> List[SearchResult]:
        from gajahmada_ai.knowledge.open_knowledge import clean_search_topic

        topic = clean_search_topic(query) or query.strip()
        results: List[SearchResult] = []
        headers = {"User-Agent": "GajahMadaAWI/2.8"}
        with httpx.Client(timeout=timeout, headers=headers) as client:
            for lang in ("id", "en"):
                resp = client.get(
                    f"https://{lang}.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": topic,
                        "format": "json",
                        "srlimit": min(max_results, 3),
                        "utf8": 1,
                    },
                )
                if resp.status_code != 200:
                    continue
                for item in resp.json().get("query", {}).get("search", []) or []:
                    title = str(item.get("title", "")).strip()
                    snip = re.sub(r"<[^>]+>", "", str(item.get("snippet", ""))).strip()
                    if not title:
                        continue
                    url = f"https://{lang}.wikipedia.org/wiki/{title.replace(' ', '_')}"
                    results.append(
                        SearchResult(
                            title=f"{title} (Wikipedia {lang.upper()})",
                            url=url,
                            snippet=sanitize_web_text(snip),
                            provider=self.name,
                        )
                    )
        return results[:max_results]


class DuckDuckGoSearchAdapter(SearchProviderAdapter):
    name = "duckduckgo"

    def search(self, query: str, max_results: int = 5, timeout: float = 5.0) -> List[SearchResult]:
        results: List[SearchResult] = []
        headers = {"User-Agent": "GajahMadaAWI/2.8"}
        with httpx.Client(timeout=timeout, headers=headers) as client:
            resp = client.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            )
            if resp.status_code == 200:
                data = resp.json()
                if data.get("AbstractText") and data.get("AbstractURL"):
                    results.append(
                        SearchResult(
                            title=str(data.get("Heading") or query),
                            url=str(data["AbstractURL"]),
                            snippet=sanitize_web_text(str(data["AbstractText"])),
                            provider=self.name,
                        )
                    )
                for topic in (data.get("RelatedTopics") or [])[:max_results]:
                    if isinstance(topic, dict) and topic.get("Text") and topic.get("FirstURL"):
                        results.append(
                            SearchResult(
                                title=str(topic["Text"]).split(" - ")[0][:100],
                                url=str(topic["FirstURL"]),
                                snippet=sanitize_web_text(str(topic["Text"])),
                                provider=self.name,
                            )
                        )
            if not results:
                hresp = client.get("https://html.duckduckgo.com/html/", params={"q": query})
                if hresp.status_code == 200:
                    links = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', hresp.text, re.S)
                    snips = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|div|span)>', hresp.text, re.S)
                    for idx, (raw_u, raw_t) in enumerate(links[:max_results]):
                        u = raw_u
                        if "uddg=" in u:
                            u = unquote(parse_qs(urlparse(u).query).get("uddg", [u])[0])
                        t = sanitize_web_text(re.sub(r"<[^>]+>", "", raw_t))
                        s = sanitize_web_text(re.sub(r"<[^>]+>", "", snips[idx])) if idx < len(snips) else t
                        if u.startswith(("http://", "https://")):
                            results.append(SearchResult(title=t or u, url=u, snippet=s, provider=self.name))
        return results[:max_results]


class BraveSearchAdapter(SearchProviderAdapter):
    name = "brave_search"

    def is_configured(self) -> bool:
        return bool(os.environ.get("BRAVE_SEARCH_API_KEY", "").strip())

    def search(self, query: str, max_results: int = 5, timeout: float = 5.0) -> List[SearchResult]:
        key = os.environ.get("BRAVE_SEARCH_API_KEY", "").strip()
        if not key:
            raise RuntimeError("BRAVE_SEARCH_API_KEY not configured")
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(
                "https://api.search.brave.com/res/v1/web/search",
                params={"q": query, "count": min(max_results, 10)},
                headers={"X-Subscription-Token": key, "Accept": "application/json"},
            )
            resp.raise_for_status()
            web_items = (resp.json().get("web") or {}).get("results") or []
            return [
                SearchResult(
                    title=sanitize_web_text(str(it.get("title", ""))),
                    url=str(it.get("url", "")),
                    snippet=sanitize_web_text(str(it.get("description", ""))),
                    provider=self.name,
                    published_at=it.get("age"),
                )
                for it in web_items[:max_results]
                if it.get("url")
            ]


class TavilySearchAdapter(SearchProviderAdapter):
    name = "tavily"

    def is_configured(self) -> bool:
        return bool(os.environ.get("TAVILY_API_KEY", "").strip())

    def search(self, query: str, max_results: int = 5, timeout: float = 6.0) -> List[SearchResult]:
        key = os.environ.get("TAVILY_API_KEY", "").strip()
        if not key:
            raise RuntimeError("TAVILY_API_KEY not configured")
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(
                "https://api.tavily.com/search",
                json={"api_key": key, "query": query, "max_results": min(max_results, 10)},
            )
            resp.raise_for_status()
            return [
                SearchResult(
                    title=sanitize_web_text(str(it.get("title", ""))),
                    url=str(it.get("url", "")),
                    snippet=sanitize_web_text(str(it.get("content", ""))),
                    provider=self.name,
                )
                for it in (resp.json().get("results") or [])[:max_results]
                if it.get("url")
            ]


class SearXNGSearchAdapter(SearchProviderAdapter):
    name = "searxng"

    def is_configured(self) -> bool:
        return bool(os.environ.get("SEARXNG_BASE_URL", "").strip())

    def search(self, query: str, max_results: int = 5, timeout: float = 5.0) -> List[SearchResult]:
        base = os.environ.get("SEARXNG_BASE_URL", "").strip().rstrip("/")
        if not base:
            raise RuntimeError("SEARXNG_BASE_URL not configured")
        ok, reason, _ = validate_web_url(base, resolve_dns=True)
        if not ok:
            raise RuntimeError(f"Invalid SEARXNG_BASE_URL: {reason}")
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(f"{base}/search", params={"q": query, "format": "json"})
            resp.raise_for_status()
            return [
                SearchResult(
                    title=sanitize_web_text(str(it.get("title", ""))),
                    url=str(it.get("url", "")),
                    snippet=sanitize_web_text(str(it.get("content", ""))),
                    provider=self.name,
                    published_at=it.get("publishedDate"),
                )
                for it in (resp.json().get("results") or [])[:max_results]
                if it.get("url")
            ]


class AWISearchEngine:
    """Multi-provider search engine with retries, rate limiting, deduplication, and authority ranking."""

    def __init__(
        self,
        adapters: Optional[List[SearchProviderAdapter]] = None,
        *,
        timeout: float = 5.0,
        max_retries: int = 1,
        rate_limiter: Optional[DomainRateLimiter] = None,
    ):
        self.adapters: List[SearchProviderAdapter] = adapters or [
            BraveSearchAdapter(),
            TavilySearchAdapter(),
            SearXNGSearchAdapter(),
            WikipediaSearchAdapter(),
            DuckDuckGoSearchAdapter(),
        ]
        self.timeout = timeout
        self.max_retries = max_retries
        self.rate_limiter = rate_limiter or DomainRateLimiter(min_interval_seconds=0.15)

    def configured_providers(self) -> List[str]:
        return [a.name for a in self.adapters if a.is_configured()]

    @staticmethod
    def _score_result(query: str, res: SearchResult, requires_official: bool) -> float:
        q_terms = {t for t in re.findall(r"[a-z0-9]{3,}", (query or "").lower())}
        hay = f"{res.title} {res.snippet}".lower()
        h_terms = set(re.findall(r"[a-z0-9]{3,}", hay))
        overlap = len(q_terms & h_terms) / max(1, len(q_terms))
        bonus = 0.0
        if res.is_official:
            bonus += 0.35 if requires_official else 0.15
        elif any(res.domain.endswith(d) for d in _ESTABLISHED_REF_DOMAINS):
            bonus += 0.12
        return round(overlap + bonus, 4)

    def search(
        self,
        query: str,
        *,
        max_results: int = 6,
        requires_official_source: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.time()
        raw_results: List[SearchResult] = []
        providers_used: List[str] = []
        provider_errors: List[Dict[str, str]] = []

        active_adapters = [a for a in self.adapters if a.is_configured()]
        for adapter in active_adapters:
            self.rate_limiter.acquire(f"provider:{adapter.name}")
            last_err: Optional[str] = None
            for _attempt in range(self.max_retries + 1):
                try:
                    hits = adapter.search(query, max_results=max_results, timeout=self.timeout)
                    providers_used.append(adapter.name)
                    raw_results.extend(hits)
                    last_err = None
                    break
                except Exception as exc:
                    # Never include API keys or secrets in sanitized error messages
                    last_err = f"{type(exc).__name__}"
            if last_err is not None:
                provider_errors.append({"provider": adapter.name, "error": last_err})

        # Deduplicate by normalized URL and near-identical title
        seen_urls = set()
        seen_titles = set()
        deduped: List[SearchResult] = []
        for r in raw_results:
            u_norm = r.url.strip().rstrip("/")
            t_norm = re.sub(r"\W+", "", r.title.lower())
            if not u_norm or u_norm in seen_urls or (t_norm and t_norm in seen_titles):
                continue
            seen_urls.add(u_norm)
            if t_norm:
                seen_titles.add(t_norm)
            r.rank_score = self._score_result(query, r, requires_official_source)
            deduped.append(r)

        deduped.sort(key=lambda x: (x.rank_score, 1 if x.is_official else 0), reverse=True)
        final_hits = deduped[:max_results]
        all_failed = len(active_adapters) == 0 or (len(providers_used) == 0 and len(provider_errors) > 0)

        return {
            "query": query,
            "status": "SEARCH_FAILED" if all_failed else ("OK" if final_hits else "NO_RESULTS"),
            "search_succeeded": not all_failed,
            "providers_configured": [a.name for a in active_adapters],
            "providers_used": providers_used,
            "provider_errors": provider_errors,
            "results": [r.to_dict() for r in final_hits],
            "result_count": len(final_hits),
            "latency_ms": round((time.time() - t0) * 1000.0, 2),
        }
