"""
GajahMada AI — ContributionTracker & Deterministic PoI Calculator (`gajahmada_ai/blockchain/contribution.py`).

Purpose:
    Tracks verifiable node contributions (`INFERENCE_TOKENS`, `KNOWLEDGE_INGESTED`,
    `REFUGE_PROVIDED`, `TRAINING_STEPS`) in SQLite WAL and computes 100% deterministic
    Proof-of-Intelligence (PoI) compute credit rewards using existing quality gates
    (`relevance_score` from `cognition.answer_relevance` and `QualityFilter` from
    `gnnm.data.huggingface.quality_filter`).

Inputs:
    - `node_id`, `contribution_type`, quantitative metrics (`inference_tokens`,
      `knowledge_docs`, `refuge_hours`, `resource_percent_given`, `training_steps`),
      and optional `(question, answer)` or `document_text` for deterministic quality scoring.

Outputs:
    - `ContributionRecord` entries, deterministic PoI reward values (`calculate_poi_reward`),
      and per-node aggregated contribution summaries (`get_node_summary`, `list_all_summaries`).

Side Effects:
    - Persists contribution rows to SQLite WAL (`contributions.db` or `:memory:`).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import os
import sqlite3
import time
import uuid
from typing import Any, Dict, List, Optional

from gajahmada_ai.cognition.answer_relevance import relevance_score


class ContributionType(str, Enum):
    """Canonical Proof-of-Intelligence contribution categories (Roadmap Phase 4.1)."""

    INFERENCE_TOKENS = "INFERENCE_TOKENS"
    KNOWLEDGE_INGESTED = "KNOWLEDGE_INGESTED"
    REFUGE_PROVIDED = "REFUGE_PROVIDED"
    TRAINING_STEPS = "TRAINING_STEPS"


@dataclass(frozen=True)
class ContributionRecord:
    contribution_id: str
    node_id: str
    contribution_type: str
    amount: float
    quality_score: float
    reward_credits: float
    timestamp: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contribution_id": self.contribution_id,
            "node_id": self.node_id,
            "contribution_type": self.contribution_type,
            "amount": round(self.amount, 4),
            "quality_score": round(self.quality_score, 4),
            "reward_credits": round(self.reward_credits, 6),
            "timestamp": round(self.timestamp, 4),
        }


def compute_document_quality_score(document_text: str) -> float:
    """Derive deterministic [0.0, 1.0] quality score using the HF governance `QualityFilter`."""
    clean = (document_text or "").strip()
    if not clean:
        return 0.0
    try:
        from gajahmada_ai.gnnm.data.huggingface.quality_filter import QualityFilter

        qf = QualityFilter(min_chars=20)
        res = qf.evaluate(clean)
        if isinstance(res, dict):
            return round(max(0.0, min(1.0, float(res.get("quality_score", 0.75 if res.get("passed") else 0.0)))), 6)
        passed = bool(getattr(res, "passed", True))
        score = float(getattr(res, "quality_score", 0.8 if passed else 0.0))
        return round(max(0.0, min(1.0, score if passed else 0.0)), 6)
    except Exception:
        # Deterministic length/diversity fallback if optional filter signature differs
        words = clean.split()
        if len(words) < 4:
            return 0.0
        uniq_ratio = len(set(w.lower() for w in words)) / len(words)
        return round(max(0.0, min(1.0, uniq_ratio)), 6)


def calculate_poi_reward(
    *,
    inference_tokens: int = 0,
    quality_score: float = 1.0,
    task_multiplier: float = 0.01,
    knowledge_docs: int = 0,
    quality_filter_score: float = 1.0,
    refuge_hours: float = 0.0,
    resource_percent_given: float = 0.0,
    training_steps: int = 0,
    training_step_weight: float = 0.05,
) -> float:
    """
    100% deterministic Proof-of-Intelligence reward formula (Roadmap Phase 4.2):
      reward = (inference_tokens * quality_score * task_multiplier)
               + (knowledge_docs * quality_filter_score)
               + (refuge_hours * resource_percent_given)
               + (training_steps * training_step_weight)
    """
    inf_part = max(0, int(inference_tokens)) * max(0.0, min(1.0, float(quality_score))) * max(0.0, float(task_multiplier))
    know_part = max(0, int(knowledge_docs)) * max(0.0, min(1.0, float(quality_filter_score)))
    ref_part = max(0.0, float(refuge_hours)) * max(0.0, min(100.0, float(resource_percent_given)))
    trn_part = max(0, int(training_steps)) * max(0.0, float(training_step_weight))
    return round(inf_part + know_part + ref_part + trn_part, 6)


class ContributionTracker:
    """SQLite WAL tracker for node PoI contributions (Roadmap Phase 4.1 & 4.2)."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or ":memory:"
        self._mem_conn: Optional[sqlite3.Connection] = None
        if self.db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self.db_path == ":memory:":
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
            return self._mem_conn
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS poi_contributions (
                    contribution_id TEXT PRIMARY KEY,
                    node_id TEXT NOT NULL,
                    contribution_type TEXT NOT NULL,
                    amount REAL NOT NULL,
                    quality_score REAL NOT NULL,
                    reward_credits REAL NOT NULL,
                    timestamp REAL NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_poi_node ON poi_contributions(node_id);")
            conn.commit()
        finally:
            if self.db_path != ":memory:":
                conn.close()

    def _insert(self, rec: ContributionRecord) -> ContributionRecord:
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO poi_contributions
                (contribution_id, node_id, contribution_type, amount, quality_score, reward_credits, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.contribution_id,
                    rec.node_id,
                    rec.contribution_type,
                    rec.amount,
                    rec.quality_score,
                    rec.reward_credits,
                    rec.timestamp,
                ),
            )
            conn.commit()
        finally:
            if self.db_path != ":memory:":
                conn.close()
        return rec

    def record_inference(
        self,
        node_id: str,
        inference_tokens: int,
        *,
        question: Optional[str] = None,
        answer: Optional[str] = None,
        quality_score: Optional[float] = None,
        task_multiplier: float = 0.01,
    ) -> ContributionRecord:
        q_score = (
            float(quality_score)
            if quality_score is not None
            else (relevance_score(question, answer) if (question and answer) else 1.0)
        )
        q_score = max(0.0, min(1.0, q_score))
        reward = calculate_poi_reward(
            inference_tokens=inference_tokens,
            quality_score=q_score,
            task_multiplier=task_multiplier,
        )
        return self._insert(
            ContributionRecord(
                contribution_id=f"poi-{uuid.uuid4().hex[:12]}",
                node_id=node_id,
                contribution_type=ContributionType.INFERENCE_TOKENS.value,
                amount=float(max(0, int(inference_tokens))),
                quality_score=q_score,
                reward_credits=reward,
                timestamp=time.time(),
            )
        )

    def record_knowledge_ingested(
        self,
        node_id: str,
        knowledge_docs: int = 1,
        *,
        document_text: Optional[str] = None,
        quality_filter_score: Optional[float] = None,
    ) -> ContributionRecord:
        qf_score = (
            float(quality_filter_score)
            if quality_filter_score is not None
            else (compute_document_quality_score(document_text) if document_text is not None else 0.85)
        )
        qf_score = max(0.0, min(1.0, qf_score))
        reward = calculate_poi_reward(knowledge_docs=knowledge_docs, quality_filter_score=qf_score)
        return self._insert(
            ContributionRecord(
                contribution_id=f"poi-{uuid.uuid4().hex[:12]}",
                node_id=node_id,
                contribution_type=ContributionType.KNOWLEDGE_INGESTED.value,
                amount=float(max(0, int(knowledge_docs))),
                quality_score=qf_score,
                reward_credits=reward,
                timestamp=time.time(),
            )
        )

    def record_refuge_provided(
        self,
        node_id: str,
        refuge_hours: float,
        resource_percent_given: float,
    ) -> ContributionRecord:
        pct = max(0.0, min(100.0, float(resource_percent_given)))
        hrs = max(0.0, float(refuge_hours))
        reward = calculate_poi_reward(refuge_hours=hrs, resource_percent_given=pct)
        return self._insert(
            ContributionRecord(
                contribution_id=f"poi-{uuid.uuid4().hex[:12]}",
                node_id=node_id,
                contribution_type=ContributionType.REFUGE_PROVIDED.value,
                amount=hrs,
                quality_score=round(pct / 100.0, 4),
                reward_credits=reward,
                timestamp=time.time(),
            )
        )

    def record_training_steps(
        self,
        node_id: str,
        training_steps: int,
        *,
        training_step_weight: float = 0.05,
    ) -> ContributionRecord:
        steps = max(0, int(training_steps))
        reward = calculate_poi_reward(training_steps=steps, training_step_weight=training_step_weight)
        return self._insert(
            ContributionRecord(
                contribution_id=f"poi-{uuid.uuid4().hex[:12]}",
                node_id=node_id,
                contribution_type=ContributionType.TRAINING_STEPS.value,
                amount=float(steps),
                quality_score=1.0,
                reward_credits=reward,
                timestamp=time.time(),
            )
        )

    def get_node_summary(self, node_id: str) -> Dict[str, Any]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT contribution_type, SUM(amount), SUM(reward_credits), COUNT(*)
                FROM poi_contributions WHERE node_id = ? GROUP BY contribution_type
                """,
                (node_id,),
            ).fetchall()
        finally:
            if self.db_path != ":memory:":
                conn.close()

        by_type: Dict[str, Dict[str, Any]] = {}
        total_reward = 0.0
        total_events = 0
        for ctype, sum_amt, sum_rew, cnt in rows:
            by_type[ctype] = {
                "total_amount": round(float(sum_amt or 0.0), 4),
                "reward_credits": round(float(sum_rew or 0.0), 6),
                "events": int(cnt or 0),
            }
            total_reward += float(sum_rew or 0.0)
            total_events += int(cnt or 0)
        return {
            "node_id": node_id,
            "total_earned_credits": round(total_reward, 6),
            "total_events": total_events,
            "by_type": by_type,
        }

    def list_all_summaries(self) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            node_rows = conn.execute("SELECT DISTINCT node_id FROM poi_contributions").fetchall()
        finally:
            if self.db_path != ":memory:":
                conn.close()
        summaries = [self.get_node_summary(r[0]) for r in node_rows]
        summaries.sort(key=lambda s: s["total_earned_credits"], reverse=True)
        return summaries
