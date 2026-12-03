"""
Bitcoin Settlement & Service Economy Layer (Phase 6).

Policy & Architecture Separation:
  A. Internal PoI Credits (`CreditLedger` / `INTERNAL_POI_COMPUTE_CREDIT`) remain strictly
     non-monetary internal compute accounting units — NEVER conflated with Bitcoin.
  B. On-chain Bitcoin Settlement (`BitcoinSettlementService`) handles quotes, payment intents,
     idempotency keys, confirmation policies, reorg/expiry/dispute handling, and service release.
  C. Optional Lightning payments are isolated behind `LightningPaymentAdapter` and are NOT
     required for core Bitcoin settlement.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional

from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.exceptions import (
    BitcoinDisabledError,
    BitcoinIntegrationError,
    BitcoinMainnetGuardError,
)
from gajahmada_ai.bitcoin.models import BitcoinNetwork
from gajahmada_ai.bitcoin.node_monitor import BitcoinNodeMonitor
from gajahmada_ai.bitcoin.transaction_verifier import BitcoinTransactionVerifier
from gajahmada_ai.bitcoin.wallet_adapter import validate_address_for_network

SETTLEMENT_POLICY_NOTICE = (
    "Bitcoin settlement tracks external BTC payments independently from GajahMada internal "
    "PoI compute credits (INTERNAL_POI_COMPUTE_CREDIT). PoI credits are not Bitcoin and are "
    "not redeemable for BTC or fiat."
)

ALLOWED_SERVICE_CATEGORIES = frozenset({
    "ai_inference",
    "gpu_compute",
    "model_hosting",
    "knowledge_access",
    "dataset_processing",
    "institutional_ai",
    "node_infrastructure",
})


def _utc_iso(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc).isoformat()


class LightningPaymentAdapter(ABC):
    """Optional Lightning Network adapter interface (not required for core on-chain settlement)."""

    @abstractmethod
    def create_invoice(self, *, amount_sats: int, memo: str, expiry_seconds: int) -> Dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def check_invoice(self, payment_hash: str) -> Dict[str, Any]:
        raise NotImplementedError


class BitcoinSettlementService:
    """Idempotent, confirmation-gated SQLite WAL Bitcoin settlement manager."""

    def __init__(
        self,
        config: BitcoinConfig,
        monitor: BitcoinNodeMonitor,
        *,
        db_path: Optional[str] = None,
        verifier: Optional[BitcoinTransactionVerifier] = None,
        lightning_adapter: Optional[LightningPaymentAdapter] = None,
    ):
        self.config = config
        self.monitor = monitor
        self.verifier = verifier or BitcoinTransactionVerifier(monitor.rpc)
        self.lightning = lightning_adapter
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
                CREATE TABLE IF NOT EXISTS bitcoin_settlements (
                    settlement_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    bitcoin_network TEXT NOT NULL,
                    service_category TEXT NOT NULL,
                    requester_id TEXT NOT NULL,
                    destination_address TEXT NOT NULL,
                    amount_sats INTEGER NOT NULL,
                    received_sats INTEGER NOT NULL DEFAULT 0,
                    required_confirmations INTEGER NOT NULL,
                    allow_zero_conf INTEGER NOT NULL DEFAULT 0,
                    payment_rail TEXT NOT NULL,
                    txid TEXT UNIQUE,
                    block_hash TEXT,
                    confirmations INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    execution_ref TEXT,
                    notes TEXT,
                    expires_at REAL NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bitcoin_settlement_audit (
                    event_id TEXT PRIMARY KEY,
                    settlement_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )

    def _require_enabled(self) -> None:
        if not self.config.enabled or not self.config.settlement_enabled:
            raise BitcoinDisabledError(
                "Bitcoin settlement is disabled (set GAJAHMADA_BITCOIN_ENABLED=true and "
                "GAJAHMADA_BITCOIN_SETTLEMENT_ENABLED=true)."
            )
        if self.config.network == BitcoinNetwork.MAINNET and not self.config.allow_mainnet_financial:
            raise BitcoinMainnetGuardError(
                "Mainnet Bitcoin settlement is blocked until GAJAHMADA_BITCOIN_ALLOW_MAINNET_FINANCIAL=true."
            )

    def _audit(self, conn: sqlite3.Connection, settlement_id: str, event_type: str, details: Dict[str, Any]) -> None:
        conn.execute(
            "INSERT INTO bitcoin_settlement_audit (event_id, settlement_id, event_type, details_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (f"setaud-{uuid.uuid4().hex[:12]}", settlement_id, event_type, json.dumps(details, sort_keys=True), time.time()),
        )

    def create_quote(
        self,
        *,
        idempotency_key: str,
        service_category: str,
        requester_id: str,
        destination_address: str,
        amount_sats: int,
        ttl_seconds: int = 900,
        required_confirmations: Optional[int] = None,
        allow_zero_conf: bool = False,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Create an idempotent Bitcoin settlement quote & payment intent."""
        self._require_enabled()
        clean_idem = (idempotency_key or "").strip()
        if not clean_idem:
            raise ValueError("idempotency_key is required.")
        cat = (service_category or "").strip().lower()
        if cat not in ALLOWED_SERVICE_CATEGORIES:
            raise ValueError(f"Unsupported service_category '{service_category}'.")
        if int(amount_sats) <= 0:
            raise ValueError("amount_sats must be > 0.")

        validate_address_for_network(destination_address, self.config.network)
        default_conf = 1 if self.config.network == BitcoinNetwork.REGTEST else (2 if self.config.network in (BitcoinNetwork.TESTNET, BitcoinNetwork.SIGNET) else 6)
        req_conf = max(1, int(required_confirmations) if required_confirmations is not None else default_conf)
        ts = now if now is not None else time.time()
        exp = ts + max(60, int(ttl_seconds))

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM bitcoin_settlements WHERE idempotency_key = ?",
                (clean_idem,),
            ).fetchone()
            if existing is not None:
                return self._row_to_dict(existing)

            sid = f"btcset-{uuid.uuid4().hex[:14]}"
            conn.execute(
                """
                INSERT INTO bitcoin_settlements
                    (settlement_id, idempotency_key, bitcoin_network, service_category, requester_id,
                     destination_address, amount_sats, required_confirmations, allow_zero_conf,
                     payment_rail, status, expires_at, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ONCHAIN_BTC', 'AWAITING_PAYMENT', ?, ?, ?)
                """,
                (
                    sid,
                    clean_idem,
                    self.config.network.value,
                    cat,
                    (requester_id or "anonymous").strip()[:128],
                    destination_address.strip(),
                    int(amount_sats),
                    req_conf,
                    1 if allow_zero_conf else 0,
                    exp,
                    ts,
                    ts,
                ),
            )
            self._audit(conn, sid, "SETTLEMENT_QUOTED", {"service_category": cat, "amount_sats": int(amount_sats)})
            row = conn.execute("SELECT * FROM bitcoin_settlements WHERE settlement_id = ?", (sid,)).fetchone()
            return self._row_to_dict(row)

    def verify_payment(
        self,
        settlement_id: str,
        *,
        txid: str,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Verify an on-chain Bitcoin payment against quote, expiry, duplicate-txid, and confirmation policy."""
        self._require_enabled()
        clean_txid = (txid or "").strip().lower()
        if len(clean_txid) != 64 or not all(c in "0123456789abcdef" for c in clean_txid):
            raise ValueError("txid must be a valid 64-character hex transaction ID.")

        ts = now if now is not None else time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM bitcoin_settlements WHERE settlement_id = ?", (settlement_id,)).fetchone()
            if row is None:
                raise KeyError(f"Settlement '{settlement_id}' not found.")

            if row["status"] in ("SETTLED", "REFUNDED"):
                return self._row_to_dict(row)

            # Check expiration BEFORE accepting new unverified payment
            if row["txid"] is None and float(row["expires_at"]) < ts:
                conn.execute(
                    "UPDATE bitcoin_settlements SET status = 'EXPIRED', notes = 'Payment intent expired.', updated_at = ? WHERE settlement_id = ?",
                    (ts, settlement_id),
                )
                self._audit(conn, settlement_id, "SETTLEMENT_EXPIRED", {"txid": clean_txid})
                updated = conn.execute("SELECT * FROM bitcoin_settlements WHERE settlement_id = ?", (settlement_id,)).fetchone()
                return self._row_to_dict(updated)

            # Duplicate txid protection across distinct settlements
            other = conn.execute(
                "SELECT settlement_id FROM bitcoin_settlements WHERE txid = ? AND settlement_id != ?",
                (clean_txid, settlement_id),
            ).fetchone()
            if other is not None:
                raise BitcoinIntegrationError(
                    f"DUPLICATE_PAYMENT_TXID: txid already bound to settlement '{other['settlement_id']}'."
                )

            ver = self.verifier.verify_payment(
                txid=clean_txid,
                expected_address=row["destination_address"],
                expected_sats=int(row["amount_sats"]),
                required_confirmations=int(row["required_confirmations"]),
                allow_zero_conf=bool(row["allow_zero_conf"]),
                known_block_hash=row["block_hash"],
            )

            # Bind txid once destination & amount are not mismatched (or keep audit notes)
            bind_txid = clean_txid if ver.status in ("AUTHORIZED", "MEMPOOL_PENDING", "REORGED") else row["txid"]
            conn.execute(
                """
                UPDATE bitcoin_settlements
                SET txid = ?, received_sats = ?, confirmations = ?, block_hash = ?,
                    status = ?, notes = ?, updated_at = ?
                WHERE settlement_id = ?
                """,
                (
                    bind_txid,
                    ver.received_sats,
                    ver.confirmations,
                    ver.block_hash,
                    ver.status,
                    ver.reason,
                    ts,
                    settlement_id,
                ),
            )
            self._audit(conn, settlement_id, f"PAYMENT_{ver.status}", ver.to_dict())
            updated = conn.execute("SELECT * FROM bitcoin_settlements WHERE settlement_id = ?", (settlement_id,)).fetchone()
            return self._row_to_dict(updated)

    def mark_service_executed(self, settlement_id: str, *, execution_ref: str) -> Dict[str, Any]:
        """Finalize service execution ONLY when payment is `AUTHORIZED`."""
        self._require_enabled()
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM bitcoin_settlements WHERE settlement_id = ?", (settlement_id,)).fetchone()
            if row is None:
                raise KeyError(f"Settlement '{settlement_id}' not found.")
            if row["status"] != "AUTHORIZED":
                raise BitcoinIntegrationError(
                    f"SERVICE_RELEASE_BLOCKED: settlement status is '{row['status']}' (must be AUTHORIZED)."
                )
            conn.execute(
                "UPDATE bitcoin_settlements SET status = 'SETTLED', execution_ref = ?, updated_at = ? WHERE settlement_id = ?",
                (execution_ref.strip()[:160], now, settlement_id),
            )
            self._audit(conn, settlement_id, "SERVICE_SETTLED", {"execution_ref": execution_ref})
            updated = conn.execute("SELECT * FROM bitcoin_settlements WHERE settlement_id = ?", (settlement_id,)).fetchone()
            return self._row_to_dict(updated)

    def record_dispute_or_refund(
        self,
        settlement_id: str,
        *,
        status: str = "DISPUTED",
        reason: str = "",
    ) -> Dict[str, Any]:
        self._require_enabled()
        st = status.strip().upper()
        if st not in ("DISPUTED", "REFUNDED"):
            raise ValueError("status must be DISPUTED or REFUNDED.")
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM bitcoin_settlements WHERE settlement_id = ?", (settlement_id,)).fetchone()
            if row is None:
                raise KeyError(f"Settlement '{settlement_id}' not found.")
            conn.execute(
                "UPDATE bitcoin_settlements SET status = ?, notes = ?, updated_at = ? WHERE settlement_id = ?",
                (st, reason[:240], now, settlement_id),
            )
            self._audit(conn, settlement_id, f"SETTLEMENT_{st}", {"reason": reason})
            updated = conn.execute("SELECT * FROM bitcoin_settlements WHERE settlement_id = ?", (settlement_id,)).fetchone()
            return self._row_to_dict(updated)

    def get_settlement(self, settlement_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM bitcoin_settlements WHERE settlement_id = ?", (settlement_id,)).fetchone()
            return self._row_to_dict(row) if row else None

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "settlement_id": row["settlement_id"],
            "idempotency_key": row["idempotency_key"],
            "bitcoin_network": row["bitcoin_network"],
            "service_category": row["service_category"],
            "requester_id": row["requester_id"],
            "destination_address": row["destination_address"],
            "amount_sats": int(row["amount_sats"]),
            "received_sats": int(row["received_sats"]),
            "required_confirmations": int(row["required_confirmations"]),
            "allow_zero_conf": bool(row["allow_zero_conf"]),
            "payment_rail": row["payment_rail"],
            "txid": row["txid"],
            "block_hash": row["block_hash"],
            "confirmations": int(row["confirmations"]),
            "status": row["status"],
            "execution_ref": row["execution_ref"],
            "notes": row["notes"],
            "expires_at": _utc_iso(float(row["expires_at"])),
            "created_at": _utc_iso(float(row["created_at"])),
            "updated_at": _utc_iso(float(row["updated_at"])),
            "policy_notice": SETTLEMENT_POLICY_NOTICE,
        }
