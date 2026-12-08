"""
U-UAAE Learning & Feedback Store (`gajahmada_ai/arbitration/feedback.py`).

Stores structured arbitration outcomes in SQLite WAL (`arbitration_feedback.db`):
- Accepted / corrected answers
- Unsupported & contradicted claims
- Retrieval failures
- Model-specific errors
- Operator-reviewed training examples

SECURITY RULE:
- NEVER auto-trains on user interactions.
- Unverified web content or adversarial user feedback stays `QUARANTINED`
  and can ONLY enter training datasets after explicit operator approval.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from gajahmada_ai.arbitration.provenance import redact_sensitive_output, sha256_text
from gajahmada_ai.arbitration.schemas import FinalArbitratedResponse


class ArbitrationFeedbackStore:
    """Persistent, quarantine-gated feedback store for GNNM learning integration."""

    def __init__(self, db_path: str = "./data/arbitration_feedback.db"):
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS arbitration_feedback (
                    feedback_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    selected_model_id TEXT,
                    final_answer TEXT NOT NULL,
                    verification_status TEXT NOT NULL,
                    unsupported_claims_json TEXT NOT NULL,
                    retrieval_triggered INTEGER NOT NULL DEFAULT 0,
                    abstained INTEGER NOT NULL DEFAULT 0,
                    evidence_hashes_json TEXT NOT NULL,
                    review_status TEXT NOT NULL DEFAULT 'QUARANTINED',
                    reviewed_by TEXT,
                    reviewed_at REAL,
                    dataset_version TEXT,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_arb_fb_review ON arbitration_feedback(review_status, created_at);
                """
            )

    def record_arbitration(self, result: FinalArbitratedResponse) -> str:
        fid = f"arbfb-{uuid.uuid4().hex[:12]}"
        unsupported = []
        for ce in result.candidate_evaluations:
            for ca in ce.claim_assessments:
                if ca.state.value in ("UNSUPPORTED", "CONTRADICTED"):
                    unsupported.append({
                        "model_id": ce.model_id,
                        "claim": redact_sensitive_output(ca.claim_text),
                        "state": ca.state.value,
                    })
        ev_hashes = [e.content_hash or sha256_text(e.content) for e in result.evidence_used]
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO arbitration_feedback
                    (feedback_id, request_id, query, outcome, selected_model_id, final_answer,
                     verification_status, unsupported_claims_json, retrieval_triggered, abstained,
                     evidence_hashes_json, review_status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'QUARANTINED', ?)
                """,
                (
                    fid,
                    result.request_id,
                    redact_sensitive_output(result.query),
                    result.outcome.value,
                    result.selected_model_id,
                    redact_sensitive_output(result.final_answer),
                    result.verification_status,
                    json.dumps(unsupported, ensure_ascii=False),
                    1 if result.retrieval_triggered else 0,
                    1 if result.abstained else 0,
                    json.dumps(ev_hashes),
                    time.time(),
                ),
            )
        return fid

    def approve_for_training(self, feedback_id: str, *, reviewer_id: str, dataset_version: str = "gkds-v2.8.4") -> bool:
        """Explicit operator approval required before any example may enter training datasets."""
        if not reviewer_id or not reviewer_id.strip():
            raise ValueError("reviewer_id is required to approve training examples.")
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT verification_status, abstained FROM arbitration_feedback WHERE feedback_id = ?",
                (feedback_id,),
            ).fetchone()
            if row is None:
                return False
            # Never approve unverified or contradicted answers into training corpus
            if row["verification_status"] not in ("VERIFIED", "VERIFIED_BY_EVIDENCE", "PARTIALLY_VERIFIED"):
                return False
            cur = conn.execute(
                """
                UPDATE arbitration_feedback
                SET review_status = 'APPROVED', reviewed_by = ?, reviewed_at = ?, dataset_version = ?
                WHERE feedback_id = ?
                """,
                (reviewer_id.strip(), time.time(), dataset_version, feedback_id),
            )
            return cur.rowcount == 1

    def export_approved_training_examples(self, limit: int = 500) -> List[Dict[str, Any]]:
        """Export ONLY operator-approved, verified examples with full provenance."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT feedback_id, request_id, query, final_answer, selected_model_id,
                       verification_status, evidence_hashes_json, reviewed_by, dataset_version, created_at
                FROM arbitration_feedback
                WHERE review_status = 'APPROVED'
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [
            {
                "feedback_id": r["feedback_id"],
                "request_id": r["request_id"],
                "prompt": r["query"],
                "completion": r["final_answer"],
                "source_model_id": r["selected_model_id"],
                "verification_status": r["verification_status"],
                "evidence_hashes": json.loads(r["evidence_hashes_json"]),
                "reviewed_by": r["reviewed_by"],
                "dataset_version": r["dataset_version"],
            }
            for r in rows
        ]

    def reject_for_training(self, feedback_id: str, *, reviewer_id: str, reason: str = "") -> bool:
        """Explicitly reject a quarantined interaction so it never enters training datasets."""
        if not reviewer_id or not reviewer_id.strip():
            raise ValueError("reviewer_id is required to reject training examples.")
        tag = f"rejected:{reason.strip()[:80]}" if reason and reason.strip() else "rejected"
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE arbitration_feedback
                SET review_status = 'REJECTED', reviewed_by = ?, reviewed_at = ?, dataset_version = ?
                WHERE feedback_id = ?
                """,
                (reviewer_id.strip(), time.time(), tag, feedback_id),
            )
            return cur.rowcount == 1

    def record_user_statement(
        self,
        statement: str,
        *,
        topic: str = "",
        expected_answer: str = "",
        source_ref: str = "",
        verification_status: str = "UNVERIFIED",
    ) -> str:
        """
        Capture a user/operator factual statement or correction into QUARANTINED status.
        Never auto-approved and never auto-mutates RAG or model weights.
        """
        clean_stmt = redact_sensitive_output((statement or "").strip())
        if not clean_stmt:
            raise ValueError("statement must not be empty.")
        clean_ans = redact_sensitive_output((expected_answer or clean_stmt).strip())
        clean_q = redact_sensitive_output((topic or clean_stmt).strip())
        fid = f"arbstmt-{uuid.uuid4().hex[:12]}"
        req_id = f"stmt-{uuid.uuid4().hex[:10]}"
        ev_hashes = [sha256_text(source_ref.strip())] if source_ref and source_ref.strip() else []
        v_status = (verification_status or "UNVERIFIED").strip().upper()
        if v_status not in ("UNVERIFIED", "PARTIALLY_VERIFIED", "VERIFIED", "VERIFIED_BY_EVIDENCE"):
            v_status = "UNVERIFIED"
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO arbitration_feedback
                    (feedback_id, request_id, query, outcome, selected_model_id, final_answer,
                     verification_status, unsupported_claims_json, retrieval_triggered, abstained,
                     evidence_hashes_json, review_status, created_at)
                VALUES (?, ?, ?, 'USER_STATEMENT', 'user_statement', ?, ?, '[]', 0, 0, ?, 'QUARANTINED', ?)
                """,
                (
                    fid,
                    req_id,
                    clean_q,
                    clean_ans,
                    v_status,
                    json.dumps(ev_hashes),
                    time.time(),
                ),
            )
        return fid

    def list_feedback(
        self,
        *,
        review_status: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """List stored interactions filtered by review_status (QUARANTINED / APPROVED / REJECTED)."""
        sql = (
            "SELECT feedback_id, request_id, query, outcome, selected_model_id, final_answer, "
            "verification_status, unsupported_claims_json, abstained, evidence_hashes_json, "
            "review_status, reviewed_by, reviewed_at, dataset_version, created_at "
            "FROM arbitration_feedback "
        )
        params: List[Any] = []
        if review_status:
            sql += "WHERE review_status = ? "
            params.append(review_status.strip().upper())
        sql += "ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(int(limit), 1000)))
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {
                "feedback_id": r["feedback_id"],
                "request_id": r["request_id"],
                "query": r["query"],
                "outcome": r["outcome"],
                "selected_model_id": r["selected_model_id"],
                "final_answer": r["final_answer"],
                "verification_status": r["verification_status"],
                "unsupported_claims": json.loads(r["unsupported_claims_json"]),
                "abstained": bool(r["abstained"]),
                "evidence_hashes": json.loads(r["evidence_hashes_json"]),
                "review_status": r["review_status"],
                "reviewed_by": r["reviewed_by"],
                "reviewed_at": r["reviewed_at"],
                "dataset_version": r["dataset_version"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def export_approved_dpo_pairs(self, limit: int = 500) -> List[Dict[str, Any]]:
        """Export operator-approved (prompt, chosen, rejected) pairs where unsupported/contradicted claims exist."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT feedback_id, request_id, query, final_answer, unsupported_claims_json,
                       verification_status, evidence_hashes_json, reviewed_by, dataset_version
                FROM arbitration_feedback
                WHERE review_status = 'APPROVED' AND abstained = 0
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (max(1, min(int(limit), 2000)),),
            ).fetchall()
        pairs: List[Dict[str, Any]] = []
        for r in rows:
            claims = json.loads(r["unsupported_claims_json"] or "[]")
            rejected_texts = [
                str(c.get("claim", "")).strip()
                for c in claims
                if isinstance(c, dict) and str(c.get("claim", "")).strip()
            ]
            if not rejected_texts:
                continue
            pairs.append(
                {
                    "feedback_id": r["feedback_id"],
                    "request_id": r["request_id"],
                    "prompt": r["query"],
                    "chosen": r["final_answer"],
                    "rejected": " ".join(rejected_texts[:3]),
                    "verification_status": r["verification_status"],
                    "evidence_hashes": json.loads(r["evidence_hashes_json"]),
                    "reviewed_by": r["reviewed_by"],
                    "dataset_version": r["dataset_version"],
                }
            )
        return pairs

    def list_knowledge_gaps(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Aggregate ABSTAIN queries ranked by frequency to guide curated ingestion/crawling."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT LOWER(TRIM(query)) AS norm_q,
                       MAX(query) AS sample_query,
                       COUNT(*) AS occurrences,
                       MAX(created_at) AS last_seen_at
                FROM arbitration_feedback
                WHERE abstained = 1
                GROUP BY LOWER(TRIM(query))
                ORDER BY occurrences DESC, last_seen_at DESC
                LIMIT ?
                """,
                (max(1, min(int(limit), 500)),),
            ).fetchall()
        return [
            {
                "query": r["sample_query"],
                "occurrences": int(r["occurrences"]),
                "last_seen_at": float(r["last_seen_at"]),
            }
            for r in rows
        ]

    def summary(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT review_status, COUNT(*) AS cnt FROM arbitration_feedback GROUP BY review_status"
            ).fetchall()
            gap_row = conn.execute(
                "SELECT COUNT(DISTINCT LOWER(TRIM(query))) AS gaps FROM arbitration_feedback WHERE abstained = 1"
            ).fetchone()
        counts = {r["review_status"]: int(r["cnt"]) for r in rows}
        return {
            "total": sum(counts.values()),
            "by_review_status": counts,
            "unique_knowledge_gaps": int(gap_row["gaps"]) if gap_row else 0,
        }
