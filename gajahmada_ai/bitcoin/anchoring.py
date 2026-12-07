"""
Bitcoin Knowledge & Model Commitment Anchoring Service (Phase 5).

Security & Architecture Invariants:
- Stores full models, datasets, and documents strictly OFF-CHAIN.
- Anchors ONLY deterministic 38-byte canonical SHA-256 commitments via OP_RETURN
  (`GMA1` magic + 2-byte subject code + 32-byte SHA-256 digest; well within 80-byte relay limit).
- Never embeds PII, private metadata, or full datasets on Bitcoin.
- Full explicit lifecycle: CREATED -> SIGNED -> BROADCAST -> MEMPOOL -> CONFIRMED | REORGED | FAILED.
- Explicit operator authorization required for signing & broadcast; Mainnet guarded fail-closed.
- Duplicate prevention & retry-safe idempotency in SQLite WAL.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional

from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.confirmation_tracker import ConfirmationTracker
from gajahmada_ai.bitcoin.exceptions import (
    BitcoinDisabledError,
    BitcoinIntegrationError,
)
from gajahmada_ai.bitcoin.models import BitcoinNetwork
from gajahmada_ai.bitcoin.node_monitor import BitcoinNodeMonitor

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

ANCHOR_SUBJECT_CODES: Dict[str, str] = {
    "model_checkpoint": "MC",
    "base_checkpoint": "BC",
    "dataset_manifest": "DM",
    "dataset_governance": "DG",
    "knowledge_snapshot": "KS",
    "federation_attestation": "FA",
    "training_round": "TR",
    "aggregated_update": "AU",
    "evaluation_report": "ER",
    "quality_gate": "QG",
    "release_approval": "RA",
    "model_lineage": "ML",
    "contribution_evidence": "CE",
    "protocol_release": "PR",
    "survival_event": "SR",
}

OP_RETURN_MAX_BYTES = 80
COMMITMENT_MAGIC = b"GMA1"


def _utc_iso(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc).isoformat()


def build_op_return_commitment(subject_type: str, artifact_sha256: str) -> str:
    """
    Build deterministic 38-byte OP_RETURN payload hex:
      4B magic (`GMA1`) + 2B subject code + 32B SHA-256 commitment digest.
    """
    stype = (subject_type or "").strip().lower()
    if stype not in ANCHOR_SUBJECT_CODES:
        raise ValueError(f"Unsupported anchor subject_type '{subject_type}'. Allowed: {sorted(ANCHOR_SUBJECT_CODES)}")
    clean_hash = (artifact_sha256 or "").strip().lower()
    if not _SHA256_HEX_RE.match(clean_hash):
        raise ValueError("artifact_sha256 must be a valid 64-character lowercase hex SHA-256 digest.")

    payload = COMMITMENT_MAGIC + ANCHOR_SUBJECT_CODES[stype].encode("ascii") + bytes.fromhex(clean_hash)
    if len(payload) > OP_RETURN_MAX_BYTES:
        raise ValueError(f"OP_RETURN payload exceeds {OP_RETURN_MAX_BYTES} bytes.")
    return payload.hex()


def default_required_confirmations(network: BitcoinNetwork, subject_type: str) -> int:
    if network == BitcoinNetwork.REGTEST:
        return 1
    if network in (BitcoinNetwork.TESTNET, BitcoinNetwork.SIGNET):
        return 2
    # Mainnet: higher confirmation policy for model/protocol anchors
    return 6 if subject_type in ("model_checkpoint", "protocol_release", "federation_attestation") else 3


class BitcoinAnchoringService:
    """SQLite WAL service managing off-chain-to-Bitcoin commitment anchoring."""

    def __init__(
        self,
        config: BitcoinConfig,
        monitor: BitcoinNodeMonitor,
        *,
        db_path: Optional[str] = None,
        confirmation_tracker: Optional[ConfirmationTracker] = None,
    ):
        self.config = config
        self.monitor = monitor
        self.tracker = confirmation_tracker or ConfirmationTracker(monitor.rpc)
        self.db_path = db_path or ":memory:"
        self._lock = threading.Lock()
        self._mem_conn: Optional[sqlite3.Connection] = None
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self.db_path == ":memory:":
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._mem_conn.row_factory = sqlite3.Row
            yield self._mem_conn
            self._mem_conn.commit()
        else:
            parent = os.path.dirname(os.path.abspath(self.db_path))
            os.makedirs(parent, exist_ok=True)
            conn = sqlite3.connect(self.db_path, timeout=15.0)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                yield conn
                conn.commit()
            finally:
                conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS bitcoin_anchors (
                    anchor_id TEXT PRIMARY KEY,
                    bitcoin_network TEXT NOT NULL,
                    subject_type TEXT NOT NULL,
                    artifact_ref TEXT NOT NULL,
                    artifact_sha256 TEXT NOT NULL,
                    commitment_version TEXT NOT NULL,
                    op_return_hex TEXT NOT NULL,
                    required_confirmations INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    operator_id TEXT,
                    signed_tx_hex TEXT,
                    txid TEXT,
                    block_hash TEXT,
                    confirmations INTEGER NOT NULL DEFAULT 0,
                    reorg_count INTEGER NOT NULL DEFAULT 0,
                    error_detail TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE (bitcoin_network, subject_type, artifact_sha256)
                );

                CREATE TABLE IF NOT EXISTS bitcoin_anchor_audit (
                    event_id TEXT PRIMARY KEY,
                    anchor_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )

    def _require_enabled(self) -> None:
        if not self.config.enabled or not self.config.anchoring_enabled:
            raise BitcoinDisabledError(
                "Bitcoin anchoring is disabled (set GAJAHMADA_BITCOIN_ENABLED=true and "
                "GAJAHMADA_BITCOIN_ANCHORING_ENABLED=true)."
            )

    def _audit(self, conn: sqlite3.Connection, anchor_id: str, event_type: str, details: Dict[str, Any]) -> None:
        conn.execute(
            "INSERT INTO bitcoin_anchor_audit (event_id, anchor_id, event_type, details_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (f"ancaud-{uuid.uuid4().hex[:12]}", anchor_id, event_type, json.dumps(details, sort_keys=True), time.time()),
        )

    def prepare_anchor(
        self,
        *,
        subject_type: str,
        artifact_sha256: str,
        artifact_ref: str,
        required_confirmations: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Create a deterministic `CREATED` anchor commitment without signing or broadcasting."""
        self._require_enabled()
        stype = (subject_type or "").strip().lower()
        clean_hash = (artifact_sha256 or "").strip().lower()
        clean_ref = (artifact_ref or "").strip()[:160]
        if not clean_ref:
            raise ValueError("artifact_ref is required (non-sensitive identifier).")

        op_return_hex = build_op_return_commitment(stype, clean_hash)
        req_conf = int(required_confirmations) if required_confirmations is not None else default_required_confirmations(self.config.network, stype)
        req_conf = max(1, req_conf)
        now = time.time()
        anchor_id = f"anc-{uuid.uuid4().hex[:14]}"

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM bitcoin_anchors WHERE bitcoin_network = ? AND subject_type = ? AND artifact_sha256 = ?",
                (self.config.network.value, stype, clean_hash),
            ).fetchone()
            if existing is not None:
                raise BitcoinIntegrationError(
                    f"DUPLICATE_ANCHOR: commitment already exists as '{existing['anchor_id']}' (status={existing['status']})."
                )

            conn.execute(
                """
                INSERT INTO bitcoin_anchors
                    (anchor_id, bitcoin_network, subject_type, artifact_ref, artifact_sha256,
                     commitment_version, op_return_hex, required_confirmations, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 'v1', ?, ?, 'CREATED', ?, ?)
                """,
                (anchor_id, self.config.network.value, stype, clean_ref, clean_hash, op_return_hex, req_conf, now, now),
            )
            self._audit(conn, anchor_id, "ANCHOR_CREATED", {"subject_type": stype, "artifact_ref": clean_ref})
            row = conn.execute("SELECT * FROM bitcoin_anchors WHERE anchor_id = ?", (anchor_id,)).fetchone()
            return self._row_to_dict(row)

    def authorize_and_sign(
        self,
        anchor_id: str,
        *,
        operator_id: str,
        signed_tx_hex: str,
    ) -> Dict[str, Any]:
        """Record an explicitly operator-authorized signed raw transaction (`CREATED` -> `SIGNED`)."""
        self._require_enabled()
        clean_op = (operator_id or "").strip()
        clean_hex = (signed_tx_hex or "").strip().lower()
        if not clean_op:
            raise PermissionError("Explicit operator_id authorization is required to sign an anchor.")
        if not clean_hex or len(clean_hex) < 20 or not all(c in "0123456789abcdef" for c in clean_hex):
            raise ValueError("signed_tx_hex must be valid raw transaction hex.")

        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM bitcoin_anchors WHERE anchor_id = ?", (anchor_id,)).fetchone()
            if row is None:
                raise KeyError(f"Anchor '{anchor_id}' not found.")
            if row["status"] not in ("CREATED", "FAILED", "REORGED"):
                raise BitcoinIntegrationError(f"Cannot sign anchor in state '{row['status']}'.")
            conn.execute(
                """
                UPDATE bitcoin_anchors
                SET status = 'SIGNED', operator_id = ?, signed_tx_hex = ?, error_detail = NULL, updated_at = ?
                WHERE anchor_id = ?
                """,
                (clean_op, clean_hex, now, anchor_id),
            )
            self._audit(conn, anchor_id, "ANCHOR_SIGNED", {"operator_id": clean_op})
            updated = conn.execute("SELECT * FROM bitcoin_anchors WHERE anchor_id = ?", (anchor_id,)).fetchone()
            return self._row_to_dict(updated)

    def broadcast_anchor(self, anchor_id: str) -> Dict[str, Any]:
        """Broadcast a `SIGNED` anchor transaction via Bitcoin Core `sendrawtransaction` (Mainnet guarded)."""
        self._require_enabled()
        self.monitor.assert_financial_operation_allowed()

        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM bitcoin_anchors WHERE anchor_id = ?", (anchor_id,)).fetchone()
            if row is None:
                raise KeyError(f"Anchor '{anchor_id}' not found.")
            if row["status"] in ("BROADCAST", "MEMPOOL", "CONFIRMED") and row["txid"]:
                # Retry-safe idempotency
                return self._row_to_dict(row)
            if row["status"] != "SIGNED" or not row["signed_tx_hex"]:
                raise BitcoinIntegrationError(f"Anchor must be SIGNED before broadcast (current={row['status']}).")

            now = time.time()
            try:
                txid = self.monitor.rpc.call("sendrawtransaction", [row["signed_tx_hex"]])
                if not isinstance(txid, str) or len(txid) != 64:
                    raise BitcoinIntegrationError("Bitcoin Core returned invalid txid from sendrawtransaction.")
            except BitcoinIntegrationError as exc:
                conn.execute(
                    "UPDATE bitcoin_anchors SET status = 'FAILED', error_detail = ?, updated_at = ? WHERE anchor_id = ?",
                    (str(exc), now, anchor_id),
                )
                self._audit(conn, anchor_id, "ANCHOR_BROADCAST_FAILED", {"error": str(exc)})
                raise

            conn.execute(
                """
                UPDATE bitcoin_anchors
                SET status = 'BROADCAST', txid = ?, error_detail = NULL, updated_at = ?
                WHERE anchor_id = ?
                """,
                (txid, now, anchor_id),
            )
            self._audit(conn, anchor_id, "ANCHOR_BROADCAST", {"txid": txid})
            updated = conn.execute("SELECT * FROM bitcoin_anchors WHERE anchor_id = ?", (anchor_id,)).fetchone()
            return self._row_to_dict(updated)

    def refresh_status(self, anchor_id: str) -> Dict[str, Any]:
        """Query confirmation tracker and update status (`MEMPOOL` / `CONFIRMED` / `REORGED`), safe across RPC outages."""
        self._require_enabled()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM bitcoin_anchors WHERE anchor_id = ?", (anchor_id,)).fetchone()
            if row is None:
                raise KeyError(f"Anchor '{anchor_id}' not found.")
            if not row["txid"]:
                return self._row_to_dict(row)

            st = self.tracker.check_transaction(
                row["txid"],
                required_confirmations=int(row["required_confirmations"]),
                known_block_hash=row["block_hash"],
            )
            now = time.time()
            if st.state == "RPC_UNAVAILABLE":
                # Preserve last known state cleanly; record transient error for recovery
                conn.execute(
                    "UPDATE bitcoin_anchors SET error_detail = ?, updated_at = ? WHERE anchor_id = ?",
                    (st.error, now, anchor_id),
                )
                updated = conn.execute("SELECT * FROM bitcoin_anchors WHERE anchor_id = ?", (anchor_id,)).fetchone()
                return self._row_to_dict(updated)

            reorg_inc = 1 if st.reorg_detected else 0
            new_status = st.state if st.state in ("MEMPOOL", "CONFIRMED", "REORGED") else "FAILED"
            conn.execute(
                """
                UPDATE bitcoin_anchors
                SET status = ?, confirmations = ?, block_hash = ?, reorg_count = reorg_count + ?,
                    error_detail = ?, updated_at = ?
                WHERE anchor_id = ?
                """,
                (new_status, st.confirmations, st.block_hash, reorg_inc, st.error, now, anchor_id),
            )
            self._audit(conn, anchor_id, f"ANCHOR_STATUS_{new_status}", st.to_dict())
            updated = conn.execute("SELECT * FROM bitcoin_anchors WHERE anchor_id = ?", (anchor_id,)).fetchone()
            return self._row_to_dict(updated)

    def verify_anchor_proof(self, anchor_id: str, artifact_sha256: str) -> Dict[str, Any]:
        """Verify that an off-chain artifact hash matches the anchored commitment and is CONFIRMED."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM bitcoin_anchors WHERE anchor_id = ?", (anchor_id,)).fetchone()
            if row is None:
                return {"verified": False, "reason": "ANCHOR_NOT_FOUND"}
            expected_op = build_op_return_commitment(row["subject_type"], artifact_sha256)
            hash_matches = (
                row["artifact_sha256"] == artifact_sha256.strip().lower()
                and row["op_return_hex"] == expected_op
            )
            confirmed = row["status"] == "CONFIRMED" and int(row["confirmations"]) >= int(row["required_confirmations"])
            return {
                "verified": bool(hash_matches and confirmed),
                "hash_matches": hash_matches,
                "confirmed": confirmed,
                "status": row["status"],
                "confirmations": int(row["confirmations"]),
                "required_confirmations": int(row["required_confirmations"]),
                "txid": row["txid"],
                "block_hash": row["block_hash"],
            }

    def get_anchor(self, anchor_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM bitcoin_anchors WHERE anchor_id = ?", (anchor_id,)).fetchone()
            return self._row_to_dict(row) if row else None

    def list_anchors(
        self,
        *,
        status: Optional[str] = None,
        subject_type: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status.strip().upper())
        if subject_type:
            clauses.append("subject_type = ?")
            params.append(subject_type.strip().lower())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM bitcoin_anchors {where_sql} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "anchor_id": row["anchor_id"],
            "bitcoin_network": row["bitcoin_network"],
            "subject_type": row["subject_type"],
            "artifact_ref": row["artifact_ref"],
            "artifact_sha256": row["artifact_sha256"],
            "commitment_version": row["commitment_version"],
            "op_return_hex": row["op_return_hex"],
            "op_return_bytes": len(bytes.fromhex(row["op_return_hex"])),
            "required_confirmations": int(row["required_confirmations"]),
            "status": row["status"],
            "operator_id": row["operator_id"],
            "txid": row["txid"],
            "block_hash": row["block_hash"],
            "confirmations": int(row["confirmations"]),
            "reorg_count": int(row["reorg_count"]),
            "error_detail": row["error_detail"],
            "created_at": _utc_iso(float(row["created_at"])),
            "updated_at": _utc_iso(float(row["updated_at"])),
        }
