"""
Module C — AWI Web Crawler & Content Extractor (`crawler.py`).

Uses Module D (`safe_http_get`) to safely fetch search results, remove navigation/ads/
boilerplate, extract title/canonical/metadata/publication date/JSON-LD, deduplicate
content hashes, limit pages per query, and cache crawled pages with TTL.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import html as html_lib
import json
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from gajahmada_ai.awi.security import (
    AWISecurityError,
    DomainRateLimiter,
    RobotsPolicyChecker,
    safe_http_get,
    sanitize_web_text,
)


@dataclass
class CrawledPage:
    source_url: str
    final_url: str
    canonical_url: str
    domain: str
    title: str
    content: str
    description: str
    publisher: str
    publication_date: Optional[str]
    language: str
    structured_data: List[Dict[str, Any]]
    content_hash: str
    retrieved_at: str
    from_cache: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _extract_meta(html_text: str, *names: str) -> str:
    for name in names:
        m = re.search(
            rf'<meta[^>]+(?:name|property)=["\']{re.escape(name)}["\'][^>]+content=["\']([^"\']+)["\']',
            html_text,
            re.IGNORECASE,
        )
        if not m:
            m = re.search(
                rf'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:name|property)=["\']{re.escape(name)}["\']',
                html_text,
                re.IGNORECASE,
            )
        if m:
            return sanitize_web_text(html_lib.unescape(m.group(1)))
    return ""


def _extract_json_ld(html_text: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for raw in re.findall(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', html_text, re.I | re.S)[:4]:
        try:
            obj = json.loads(raw.strip())
            if isinstance(obj, dict):
                out.append(obj)
            elif isinstance(obj, list):
                out.extend(x for x in obj if isinstance(x, dict))
        except Exception:
            continue
    return out


def extract_readable_page(
    html_text: str,
    *,
    source_url: str,
    final_url: str,
    max_content_chars: int = 4000,
) -> CrawledPage:
    title_m = re.search(r"<title[^>]*>(.*?)</title>", html_text, re.I | re.S)
    title = sanitize_web_text(html_lib.unescape(title_m.group(1))) if title_m else ""

    canon_m = re.search(r'<link[^>]+rel=["\']canonical["\'][^>]+href=["\']([^"\']+)["\']', html_text, re.I)
    canonical_url = canon_m.group(1).strip() if canon_m else final_url

    lang_m = re.search(r'<html[^>]+lang=["\']([a-zA-Z-]+)["\']', html_text, re.I)
    language = (lang_m.group(1).lower().split("-")[0] if lang_m else "") or "unknown"

    structured = _extract_json_ld(html_text)
    description = _extract_meta(html_text, "description", "og:description")
    publisher = _extract_meta(html_text, "og:site_name", "publisher", "author")
    pub_date: Optional[str] = _extract_meta(
        html_text, "article:published_time", "og:updated_time", "datePublished", "pubdate", "date"
    ) or None

    for ld in structured:
        if not pub_date and isinstance(ld.get("datePublished"), str):
            pub_date = sanitize_web_text(ld["datePublished"])[:32]
        if not publisher and isinstance(ld.get("publisher"), dict):
            publisher = sanitize_web_text(str(ld["publisher"].get("name", "")))

    # Strip boilerplate tags (scripts, styles, nav, header, footer, aside, ads)
    cleaned = re.sub(
        r"<(script|style|noscript|nav|header|footer|aside|form|iframe)[^>]*>.*?</\1>",
        " ",
        html_text,
        flags=re.I | re.S,
    )
    cleaned = re.sub(r"<!--.*?-->", " ", cleaned, flags=re.S)

    paragraphs: List[str] = []
    for p_raw in re.findall(r"<(?:p|article|li|h1|h2|h3)[^>]*>(.*?)</(?:p|article|li|h1|h2|h3)>", cleaned, re.I | re.S):
        txt = sanitize_web_text(html_lib.unescape(re.sub(r"<[^>]+>", " ", p_raw)))
        if len(txt) >= 35:
            paragraphs.append(txt)

    if not paragraphs:
        body_txt = sanitize_web_text(html_lib.unescape(re.sub(r"<[^>]+>", " ", cleaned)))
        paragraphs = [body_txt] if body_txt else []

    content = "\n".join(paragraphs)[:max_content_chars].strip()
    if language == "unknown":
        low = content.lower()
        language = "id" if any(w in low for w in (" yang ", " dan ", " adalah ", " pada ", " di ")) else "en"

    dom = (urlparse(final_url).hostname or "").lower()
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return CrawledPage(
        source_url=source_url,
        final_url=final_url,
        canonical_url=canonical_url,
        domain=dom,
        title=title or dom,
        content=content,
        description=description,
        publisher=publisher or dom,
        publication_date=pub_date,
        language=language,
        structured_data=structured,
        content_hash=content_hash,
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        from_cache=False,
    )


class AWIWebCrawler:
    """Bounded, SSRF-safe web crawler with TTL cache and duplicate content detection."""

    def __init__(
        self,
        *,
        max_pages_per_query: int = 4,
        max_content_chars: int = 4000,
        cache_ttl_seconds: float = 900.0,
        timeout: float = 6.0,
        rate_limiter: Optional[DomainRateLimiter] = None,
        robots_checker: Optional[RobotsPolicyChecker] = None,
        transport: Optional[httpx.BaseTransport] = None,
        resolve_dns: bool = True,
    ):
        self.max_pages_per_query = max_pages_per_query
        self.max_content_chars = max_content_chars
        self.cache_ttl_seconds = cache_ttl_seconds
        self.timeout = timeout
        self.rate_limiter = rate_limiter or DomainRateLimiter(min_interval_seconds=0.25)
        self.robots_checker = robots_checker
        self.transport = transport
        self.resolve_dns = resolve_dns
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[float, CrawledPage]] = {}

    def fetch_page(self, url: str) -> CrawledPage:
        now = time.time()
        with self._lock:
            cached = self._cache.get(url)
            if cached and (now - cached[0]) < self.cache_ttl_seconds:
                p = cached[1]
                return CrawledPage(**{**p.to_dict(), "from_cache": True})

        resp = safe_http_get(
            url,
            timeout=self.timeout,
            rate_limiter=self.rate_limiter,
            robots_checker=self.robots_checker,
            transport=self.transport,
            resolve_dns=self.resolve_dns,
        )
        if "json" in resp["content_type"]:
            body = sanitize_web_text(resp["text"][: self.max_content_chars])
            dom = (urlparse(resp["final_url"]).hostname or "").lower()
            page = CrawledPage(
                source_url=url,
                final_url=resp["final_url"],
                canonical_url=resp["final_url"],
                domain=dom,
                title=dom,
                content=body,
                description="",
                publisher=dom,
                publication_date=None,
                language="unknown",
                structured_data=[],
                content_hash=hashlib.sha256(body.encode("utf-8")).hexdigest(),
                retrieved_at=datetime.now(timezone.utc).isoformat(),
                from_cache=False,
            )
        else:
            page = extract_readable_page(
                resp["text"],
                source_url=url,
                final_url=resp["final_url"],
                max_content_chars=self.max_content_chars,
            )

        with self._lock:
            self._cache[url] = (now, page)
        return page

    def crawl_urls(self, urls: List[str]) -> Dict[str, Any]:
        pages: List[CrawledPage] = []
        errors: List[Dict[str, str]] = []
        seen_hashes = set()

        for u in urls[: self.max_pages_per_query]:
            try:
                page = self.fetch_page(u)
                if not page.content or page.content_hash in seen_hashes:
                    continue
                seen_hashes.add(page.content_hash)
                pages.append(page)
            except (AWISecurityError, Exception) as exc:
                errors.append({"url": u, "error": str(exc)})

        return {
            "crawled_count": len(pages),
            "pages": [p.to_dict() for p in pages],
            "errors": errors,
        }
