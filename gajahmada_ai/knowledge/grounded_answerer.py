"""
GajahMada AI — Production Grounded Answerer (`knowledge/grounded_answerer.py`).

Production retrieval-first answering layer for GNNM/BumbleCore checkpoints:
1. Retrieves evidence from the curated offline knowledge base (world_facts,
   GKDS national knowledge, GKDS curated corpus) via deterministic BM25.
2. If evidence score & query overlap exceed strict thresholds → returns the
   GROUNDED answer sentence (never fabricated), labeled with its source.
3. If no sufficient evidence → returns None (caller MUST abstain honestly or
   fall back to the neural model with explicit uncertainty labeling).

Design intent: production factual correctness is sourced from curated evidence,
NOT from neural parameter memory of a small checkpoint.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from gajahmada_ai.knowledge.retriever import BM25Index
from gajahmada_ai.knowledge.world_facts import get_world_knowledge_corpus

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

@dataclass
class _Doc:
    record_id: str
    content: str
    source: str


class GroundedAnswerer:
    """Deterministic evidence-grounded answerer over the curated offline KB."""

    def __init__(
        self,
        *,
        min_score: float = 3.0,
        min_overlap: float = 0.5,
        extra_jsonl: Optional[List[str]] = None,
    ):
        self.min_score = float(min_score)
        self.min_overlap = float(min_overlap)
        self._bm25 = BM25Index()
        self._docs: List[_Doc] = []
        self._load_corpus(extra_jsonl or ["datasets/gkds/factual_qa.jsonl"])
        self._by_id = {d.record_id: d for d in self._docs}
        self._ids = [d.record_id for d in self._docs]

    # ------------------------------------------------------------------ corpus
    def _load_corpus(self, extra_jsonl: List[str]) -> None:
        rid = 0
        for sentence in get_world_knowledge_corpus():
            rid += 1
            self._docs.append(_Doc(f"wf-{rid}", sentence, "world_facts (curated offline)"))

        nk_path = os.path.join(REPO_ROOT, "datasets", "gkds", "indonesian_national_knowledge.jsonl")
        if os.path.isfile(nk_path):
            with open(nk_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    title = str(r.get("title") or "").strip()
                    content = str(r.get("content") or "").strip()
                    if not content:
                        continue
                    rid += 1
                    self._docs.append(_Doc(f"nk-{rid}", f"{title}. {content}" if title else content,
                                           f"gkds:{r.get('record_id', rid)}"))

        for rel in extra_jsonl:
            path = rel if os.path.isabs(rel) else os.path.join(REPO_ROOT, rel)
            if not os.path.isfile(path):
                continue
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    q = str(r.get("question") or "").strip()
                    a = str(r.get("answer") or "").strip()
                    ctx = str(r.get("context") or "").strip()
                    if not q or not a:
                        continue
                    rid += 1
                    text = f"{q} {a}"
                    if ctx:
                        text = f"{ctx} {text}"
                    self._docs.append(_Doc(f"qa-{rid}", text, f"qa:{r.get('source', 'gkds')}"))

    # ------------------------------------------------------------------ scoring
    @staticmethod
    def _tokens(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", (text or "").lower())

    def answer(self, question: str) -> Optional[Dict[str, str]]:
        """Return {'answer','source','score'} for grounded answers, else None."""
        q = (question or "").strip()
        if not q or not self._docs:
            return None
        scores = self._bm25.score_all(q, self._docs)  # type: ignore[arg-type]
        if not scores:
            return None
        best_id = max(scores, key=lambda k: scores[k])
        best_score = scores[best_id]
        doc = self._by_id[best_id]

        # Strict evidence gating: score threshold AND sufficient query-term overlap
        q_terms = set(self._tokens(q))
        if not q_terms:
            return None
        d_terms = set(self._tokens(doc.content))
        overlap = len(q_terms & d_terms) / len(q_terms)
        if best_score < self.min_score or overlap < self.min_overlap:
            return None
        return {
            "answer": doc.content,
            "source": doc.source,
            "score": round(best_score, 4),
            "overlap": round(overlap, 3),
        }
