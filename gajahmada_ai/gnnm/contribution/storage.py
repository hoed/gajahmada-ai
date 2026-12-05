"""
Federated Contribution Protocol — SQLite WAL queue (`gajahmada_ai/gnnm/contribution/storage.py`).

`contribution_queue` stores every submission with an auditable, strictly ordered status machine.
Status changes are atomic compare-and-set UPDATEs so two workers can never process the same
contribution twice. Secrets (HF tokens) are never stored; the upload token is kept only as a SHA-256 hash.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class ContributionStatus(str, Enum):
    PENDING = "PENDING"
    VALIDATING = "VALIDATING"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    PUSHED_TO_HF = "PUSHED_TO_HF"
    PENDING_REVIEW = "PENDING_REVIEW"


ACTIVE_STATUSES = (
    ContributionStatus.PENDING,
    ContributionStatus.VALIDATING,
    ContributionStatus.PENDING_REVIEW,
    ContributionStatus.ACCEPTED,
)
TERMINAL_STATUSES = (ContributionStatus.REJECTED, ContributionStatus.PUSHED_TO_HF)

# current status -> statuses it may move to (enforced inside the UPDATE itself)
_TRANSITIONS: Dict[ContributionStatus, tuple] = {
    ContributionStatus.PENDING: (ContributionStatus.VALIDATING, ContributionStatus.REJECTED),
    ContributionStatus.VALIDATING: (
        ContributionStatus.ACCEPTED,
        ContributionStatus.REJECTED,
        ContributionStatus.PENDING_REVIEW,
    ),
    ContributionStatus.PENDING_REVIEW: (ContributionStatus.ACCEPTED, ContributionStatus.REJECTED),
    ContributionStatus.ACCEPTED: (ContributionStatus.PUSHED_TO_HF, ContributionStatus.REJECTED),
}

_PUBLIC_FIELDS = (
    "contribution_id",
    "hf_username",
    "global_step",
    "val_loss",
    "tokens_processed",
    "sha256",
    "parameter_count",
    "node_id",
    "signature_verified",
    "status",
    "rejection_reason",
    "notes",
    "submitted_at",
    "resolved_at",
    "hf_push_commit_sha",
)


def new_contribution_id() -> str:
    return f"contrib-{uuid.uuid4().hex[:16]}"


def hash_upload_token(token: str) -> str:
    return hashlib.sha256((token or "").encode("utf-8")).hexdigest()


class ContributionStorage:
    """Persistent, thread-safe `contribution_queue` (SQLite WAL)."""

    def __init__(self, db_path: str = "./data/contribution_queue.db"):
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
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS contribution_queue (
                        contribution_id TEXT PRIMARY KEY,
                        hf_username TEXT NOT NULL,
                        global_step INTEGER NOT NULL,
                        val_loss REAL NOT NULL,
                        tokens_processed INTEGER NOT NULL,
                        sha256 TEXT NOT NULL,
                        parameter_count INTEGER NOT NULL,
                        training_config_json TEXT NOT NULL DEFAULT '{}',
                        node_id TEXT,
                        signature_verified INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL,
                        rejection_reason TEXT,
                        notes TEXT,
                        upload_token_hash TEXT,
                        upload_expires_at REAL,
                        upload_path TEXT,
                        upload_received_at REAL,
                        gate_report_json TEXT,
                        submitted_at REAL NOT NULL,
                        resolved_at REAL,
                        hf_push_commit_sha TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_contrib_status ON contribution_queue(status, submitted_at);
                    CREATE INDEX IF NOT EXISTS idx_contrib_user ON contribution_queue(hf_username, status);
                    CREATE INDEX IF NOT EXISTS idx_contrib_sha ON contribution_queue(sha256);
                    """
                )
                conn.commit()
            finally:
                conn.close()

    # ── writes ───────────────────────────────────────────────────────────────
    def create(
        self,
        *,
        hf_username: str,
        global_step: int,
        val_loss: float,
        tokens_processed: int,
        sha256: str,
        parameter_count: int,
        training_config: Optional[Dict[str, Any]] = None,
        node_id: Optional[str] = None,
        signature_verified: bool = False,
        upload_token: Optional[str] = None,
        upload_ttl_sec: int = 3600,
        contribution_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        cid = contribution_id or new_contribution_id()
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO contribution_queue
                        (contribution_id, hf_username, global_step, val_loss, tokens_processed, sha256,
                         parameter_count, training_config_json, node_id, signature_verified, status,
                         upload_token_hash, upload_expires_at, submitted_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        hf_username,
                        int(global_step),
                        float(val_loss),
                        int(tokens_processed),
                        sha256.lower(),
                        int(parameter_count),
                        json.dumps(training_config or {}, sort_keys=True, ensure_ascii=False),
                        node_id,
                        1 if signature_verified else 0,
                        ContributionStatus.PENDING.value,
                        hash_upload_token(upload_token) if upload_token else None,
                        now + max(60, int(upload_ttl_sec)) if upload_token else None,
                        now,
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        logger.info("contribution.created id=%s user=%s step=%s", cid, hf_username, global_step)
        return self.get(cid) or {}

    def update_status(
        self,
        contribution_id: str,
        new_status: ContributionStatus,
        *,
        rejection_reason: Optional[str] = None,
        notes: Optional[str] = None,
        hf_push_commit_sha: Optional[str] = None,
        gate_report: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Atomic compare-and-set. Returns False if the current status does not allow this transition."""
        allowed_from = [s.value for s, targets in _TRANSITIONS.items() if new_status in targets]
        if not allowed_from:
            return False
        now = time.time()
        resolved = now if new_status in TERMINAL_STATUSES else None
        placeholders = ",".join("?" for _ in allowed_from)
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    f"""
                    UPDATE contribution_queue
                    SET status = ?,
                        rejection_reason = COALESCE(?, rejection_reason),
                        notes = COALESCE(?, notes),
                        hf_push_commit_sha = COALESCE(?, hf_push_commit_sha),
                        gate_report_json = COALESCE(?, gate_report_json),
                        resolved_at = COALESCE(?, resolved_at)
                    WHERE contribution_id = ? AND status IN ({placeholders})
                    """,
                    (
                        new_status.value,
                        rejection_reason,
                        notes,
                        hf_push_commit_sha,
                        json.dumps(gate_report, ensure_ascii=False) if gate_report is not None else None,
                        resolved,
                        contribution_id,
                        *allowed_from,
                    ),
                )
                conn.commit()
                changed = cur.rowcount == 1
            finally:
                conn.close()
        if changed:
            logger.info("contribution.status id=%s -> %s", contribution_id, new_status.value)
        return changed

    def append_note(self, contribution_id: str, note: str) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "UPDATE contribution_queue SET notes = ? WHERE contribution_id = ?",
                    (note[:500], contribution_id),
                )
                conn.commit()
            finally:
                conn.close()

    def set_upload(self, contribution_id: str, path: str) -> bool:
        """Record the received upload and burn the one-time upload token."""
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    UPDATE contribution_queue
                    SET upload_path = ?, upload_received_at = ?, upload_token_hash = NULL
                    WHERE contribution_id = ? AND status = ? AND upload_path IS NULL
                    """,
                    (path, time.time(), contribution_id, ContributionStatus.PENDING.value),
                )
                conn.commit()
                return cur.rowcount == 1
            finally:
                conn.close()

    # ── reads ────────────────────────────────────────────────────────────────
    @staticmethod
    def _row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
        if row is None:
            return None
        data = dict(row)
        data["training_config"] = json.loads(data.pop("training_config_json") or "{}")
        data["gate_report"] = json.loads(data.pop("gate_report_json")) if data.get("gate_report_json") else None
        data["signature_verified"] = bool(data.get("signature_verified"))
        return data

    def get(self, contribution_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM contribution_queue WHERE contribution_id = ?", (contribution_id,)
                ).fetchone()
            finally:
                conn.close()
        return self._row_to_dict(row)

    def list_pending(self, limit: int = 100) -> List[Dict[str, Any]]:
        return self.list_all(limit=limit, statuses=(ContributionStatus.PENDING, ContributionStatus.PENDING_REVIEW))

    def list_all(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        statuses: Optional[tuple] = None,
    ) -> List[Dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        offset = max(0, int(offset))
        where, params = "", []
        if statuses:
            where = f"WHERE status IN ({','.join('?' for _ in statuses)})"
            params = [s.value if isinstance(s, ContributionStatus) else str(s) for s in statuses]
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"SELECT * FROM contribution_queue {where} ORDER BY submitted_at DESC LIMIT ? OFFSET ?",
                    (*params, limit, offset),
                ).fetchall()
            finally:
                conn.close()
        return [self._row_to_dict(r) for r in rows if r is not None]

    def count(self, statuses: Optional[tuple] = None) -> int:
        where, params = "", []
        if statuses:
            where = f"WHERE status IN ({','.join('?' for _ in statuses)})"
            params = [s.value for s in statuses]
        with self._lock:
            conn = self._connect()
            try:
                return int(conn.execute(f"SELECT COUNT(*) FROM contribution_queue {where}", params).fetchone()[0])
            finally:
                conn.close()

    def count_active(self, hf_username: str) -> int:
        statuses = [s.value for s in ACTIVE_STATUSES]
        with self._lock:
            conn = self._connect()
            try:
                return int(
                    conn.execute(
                        f"SELECT COUNT(*) FROM contribution_queue WHERE hf_username = ? "
                        f"AND status IN ({','.join('?' for _ in statuses)})",
                        (hf_username, *statuses),
                    ).fetchone()[0]
                )
            finally:
                conn.close()

    def find_duplicate_sha(self, sha256: str, exclude_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """An earlier non-rejected contribution carrying identical weights (replay / resubmission)."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT * FROM contribution_queue
                    WHERE sha256 = ? AND status != ? AND contribution_id != ?
                    ORDER BY submitted_at ASC LIMIT 1
                    """,
                    (sha256.lower(), ContributionStatus.REJECTED.value, exclude_id or ""),
                ).fetchone()
            finally:
                conn.close()
        return self._row_to_dict(row)

    def verify_upload_token(self, contribution_id: str, token: str) -> bool:
        """Constant-time check of the one-time upload token (also enforces expiry and PENDING state)."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT upload_token_hash, upload_expires_at, status, upload_path "
                    "FROM contribution_queue WHERE contribution_id = ?",
                    (contribution_id,),
                ).fetchone()
            finally:
                conn.close()
        if row is None or not row["upload_token_hash"] or row["upload_path"]:
            return False
        if row["status"] != ContributionStatus.PENDING.value:
            return False
        if row["upload_expires_at"] is not None and time.time() > float(row["upload_expires_at"]):
            return False
        return hmac.compare_digest(row["upload_token_hash"], hash_upload_token(token))

    @staticmethod
    def to_public_dict(record: Dict[str, Any]) -> Dict[str, Any]:
        """Strip internals (token hash, server paths, training config) before returning to clients."""
        return {k: record.get(k) for k in _PUBLIC_FIELDS}
