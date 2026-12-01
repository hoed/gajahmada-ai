# GAJAHMADA AUTOMATIC WEB INTELLIGENCE (AWI) — IMPLEMENTATION PLAN

**Date:** 2026-12-02

## Architecture & Module Layout (`gajahmada_ai/awi/`)
1. `gajahmada_ai/awi/__init__.py` — Public AWI package exports.
2. `gajahmada_ai/awi/security.py` (Module D) — Hop-by-hop SSRF-safe URL & redirect validator (`validate_web_url`), NAT64/`*.localhost`/`*.local` blocking, MIME/size limits, per-domain rate limiter, `robots.txt` checker, HTML sanitization & prompt-injection stripping.
3. `gajahmada_ai/awi/router.py` (Module A) — `AWIQueryRouter` classifying 11 query types, estimating internal knowledge confidence, and selecting `INTERNAL_FIRST`, `WEB_SEARCH_REQUIRED`, or `HYBRID_INTELLIGENCE`.
4. `gajahmada_ai/awi/search.py` (Module B) — `SearchProviderAdapter` interface + implementations (`WikipediaSearchAdapter`, `DuckDuckGoSearchAdapter`, `BraveSearchAdapter`, `TavilySearchAdapter`, `SearXNGSearchAdapter`), timeout/retry, rate limit, dedup, relevance + official-source ranking, honest failure reporting.
5. `gajahmada_ai/awi/crawler.py` (Module C) — `AWIWebCrawler` with SSRF-safe hop-by-hop fetching, streaming byte cap, boilerplate removal, metadata/canonical/publication-date/JSON-LD extraction, content hashing, duplicate detection, and TTL cache.
6. `gajahmada_ai/awi/validator.py` (Module E) — `AWISourceValidator` computing full source metadata (`source_url`, `canonical_url`, `domain`, `title`, `publisher`, `publication_date`, `retrieved_at`, `language`, `content_hash`, `source_type`, `relevance_score`, `credibility_score`, `verification_status`), classifying sources (`Official`, `Academic`, `Government`, `Established News`, `Community`, `Unknown`), multi-source corroboration, and conflict detection.
7. `gajahmada_ai/awi/fusion.py` (Modules F, G, H) — `AWIEvidenceFusion`, `AWIAnswerGenerator` (integrating with GNNM `ModelRouter` & grounded synthesis), `TemporaryWebEvidenceStore` (TTL cache, never auto-trained), and `VerifiedGKDSIngestionBridge` (strictly governed by `GKDSRegistry`).
8. `gajahmada_ai/awi/orchestrator.py` (Modules J, K) — `AWIOrchestrator` running the end-to-end AWI pipeline with full diagnostics (never logging secrets/tokens) and integrating with `/ai/chat` + `/api/v2/awi/*`.
9. `gajahmada_ai/api/awi_routes.py` — `POST /api/v2/awi/search`, `POST /api/v2/awi/crawl`, `POST /api/v2/awi/verify`, `GET /api/v2/awi/sources`, `GET /api/v2/awi/status`.
10. Frontend (`interface/html/app.js`, `interface/html/platform.js`, `interface/html/index.html`) — AWI process status steps, expandable source cards (title, domain, publication date, retrieved_at, clickable link, source tier), and honest separation of `Internal Knowledge`, `Web Verified`, `Hybrid Answer`, `Insufficient Evidence`, and `ED25519` cryptographic signing.
11. Tests (`tests/awi/test_awi_suite.py`) — All 10 required AWI test cases (real queries, security SSRF/redirect/prompt-injection tests, conflicting/insufficient evidence, all-providers-failing, API & UI integration, independent benchmark).
