"""
GajahMada Automatic Web Intelligence (AWI).

Provides intelligent query routing, pluggable web search adapters, SSRF-safe web
crawling, source credibility validation, evidence fusion with GNNM/GKDS/RAG,
and transparent citations & observability.
"""
from gajahmada_ai.awi.router import AWIRouteDecision, AWIQueryCategory, AWIQueryRouter, AWIStrategy

__all__ = [
    "AWIQueryCategory",
    "AWIQueryRouter",
    "AWIRouteDecision",
    "AWIStrategy",
]
