"""Regression tests for biographical/definitional QA quality and static scrollable System Logs UI."""
from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.arbitration.candidate_normalizer import extract_atomic_claims
from gajahmada_ai.awi.crawler import AWIWebCrawler
from gajahmada_ai.awi.orchestrator import AWIOrchestrator
from gajahmada_ai.awi.search import AWISearchEngine, SearchProviderAdapter, SearchResult
from gajahmada_ai.awi.validator import AWISourceValidator
from gajahmada_ai.cognition.answer_relevance import (
    is_overview_or_definition_query,
    select_best_passage,
)

MESSI_WIKI_ID = (
    'Lionel Andrés "Leo" Messi (lahir 24 Juni 1987) adalah seorang pemain sepak bola profesional '
    "asal Argentina yang bermain sebagai penyerang dan kapten untuk klub Major League Soccer Inter Miami "
    "dan tim nasional Argentina. "
    "Messi telah memenangkan delapan penghargaan Ballon d'Or dan enam Sepatu Emas Eropa. "
    "Ia juga membawa tim nasional Argentina menjuarai Piala Dunia FIFA 2022."
)
MESSI_WIKIDATA = "Lionel Messi: pemain sepak bola profesional asal Argentina (juara Piala Dunia 2022, nomor punggung 10)."


class _MessiStubAdapter(SearchProviderAdapter):
    name = "stub_wiki"

    def search(self, query: str, max_results: int = 5, timeout: float = 5.0):
        return [
            SearchResult(
                title="Lionel Messi (Wikipedia ID)",
                url="https://id.wikipedia.org/wiki/Lionel_Messi",
                snippet=MESSI_WIKI_ID,
                provider="wikipedia_api",
            ),
            SearchResult(
                title="Lionel Messi (Wikidata Q615)",
                url="https://www.wikidata.org/wiki/Q615",
                snippet=MESSI_WIKIDATA,
                provider="wikipedia_api",
            ),
        ]


def test_overview_query_detection_distinguishes_biography_from_narrow_slots():
    assert is_overview_or_definition_query("siapa messi") is True
    assert is_overview_or_definition_query("Apa itu fotosintesis?") is True
    assert is_overview_or_definition_query("Jelaskan blockchain") is True
    assert is_overview_or_definition_query("Siapa presiden pertama Indonesia?") is False
    assert is_overview_or_definition_query("Siapa presiden Indonesia saat ini?") is False
    assert is_overview_or_definition_query("Apa ibu kota Jepang?") is False


def test_select_best_passage_prefers_biographical_lead_over_shorter_trivia():
    picked = select_best_passage("siapa messi", [f"Lionel Messi (Wikipedia ID): {MESSI_WIKI_ID}"], min_score=0.45)
    assert picked is not None
    text, score = picked
    assert score >= 0.9
    # Must explain WHO Messi is (Argentine professional footballer), not only the shorter Ballon d'Or sentence
    assert "pemain sepak bola profesional asal Argentina" in text
    assert "Ballon d'Or" in text


def test_validator_does_not_flag_false_numeric_conflict_on_biography_sources():
    validator = AWISourceValidator()
    assessment = validator.assess_evidence_set(
        "siapa messi",
        [
            {
                "source_url": "https://id.wikipedia.org/wiki/Lionel_Messi",
                "domain": "id.wikipedia.org",
                "title": "Lionel Messi (Wikipedia ID)",
                "content": MESSI_WIKI_ID,
            },
            {
                "source_url": "https://www.wikidata.org/wiki/Q615",
                "domain": "www.wikidata.org",
                "title": "Lionel Messi (Wikidata Q615)",
                "content": MESSI_WIKIDATA,
            },
        ],
    )
    assert assessment["evidence_status"] == "VERIFIED_FACT"
    assert assessment["conflict_note"] is None


def test_extract_atomic_claims_ignores_awi_citation_and_timestamp_footers():
    sample = (
        "Lionel Andrés Messi adalah seorang pemain sepak bola profesional asal Argentina.\n\n"
        "Sumber:\n"
        "1. [Lionel Messi (Wikipedia ID)](https://id.wikipedia.org/wiki/Lionel_Messi) (id.wikipedia.org · Community)\n\n"
        "Diperiksa pada: 2026-12-08 03:30:58 UTC"
    )
    claims = extract_atomic_claims(sample)
    assert len(claims) == 1
    assert "pemain sepak bola profesional asal Argentina" in claims[0]


def test_end_to_end_chat_answers_siapa_messi_completely_and_accepts_in_uuaae(monkeypatch):
    server.ensure_initialized()
    import gajahmada_ai.core.engine as engine_mod

    monkeypatch.setattr(engine_mod, "crawl_internet_knowledge", lambda _q: None)
    stub_orch = AWIOrchestrator(
        search_engine=AWISearchEngine(adapters=[_MessiStubAdapter()]),
        crawler=AWIWebCrawler(resolve_dns=False),
    )
    monkeypatch.setattr(server, "awi_orchestrator", stub_orch)

    client = TestClient(server.app)
    resp = client.post("/ai/chat", json={"prompt": "siapa messi"})
    assert resp.status_code == 200
    payload = resp.json()
    ans = payload["response"]

    assert "pemain sepak bola profesional asal Argentina" in ans
    assert "Sumber:\n1." not in ans  # structured sources belong in payload["sources"], not raw footer dump
    assert len(payload["sources"]) >= 1
    assert payload["evidence_status"] == "VERIFIED_FACT"
    assert payload["intelligence_mode"] == "WEB_VERIFIED"
    assert payload["arbitration"]["decision"] == "ACCEPT"
    assert payload["answer_origin"] in ("knowledge_evidence", "native_bumblecore")


def test_system_logs_panel_has_static_height_and_internal_scroll():
    repo_root = Path(__file__).resolve().parents[2]
    index_html = (repo_root / "interface" / "html" / "index.html").read_text(encoding="utf-8")
    style_css = (repo_root / "interface" / "html" / "style.css").read_text(encoding="utf-8")
    app_js = (repo_root / "interface" / "html" / "app.js").read_text(encoding="utf-8")

    # Desktop dashboard Row 01 & System Logs box must enforce bounded height (never grow infinitely downward)
    assert "body:not(.view-home) .top-arch-grid" in index_html
    assert "max-height: 215px;" in index_html
    assert "max-height: 205px;" in index_html
    assert "#watch-terminal.terminal-screen" in index_html
    assert "overflow-y: auto !important;" in index_html
    assert "flex: 1 1 0;" in style_css
    assert "MAX_TERMINAL_LOG_LINES = 200" in app_js
    assert "wasNearBottom" in app_js
