"""
Hybrid Bitcoin Wallet ↔ GajahMada Ed25519 Node Identity Binding Service (Phase 2).

Preserves strict separation between:
  - GajahMada Node Identity (Ed25519 `node_id`, authoritative for GIP messaging)
  - Bitcoin Wallet Identity (`bitcoin_address`, optional ownership binding)
  - MetaMask / EVM SIWE (`gip_id.py`, completely independent & untouched)

Security controls:
  - Single-use cryptographic challenge nonce with TTL expiration
  - Domain and Bitcoin network binding
  - Atomic replay protection in SQLite WAL
  - One wallet may own multiple nodes; each node retains its own Ed25519 identity
  - Wallet replacement (marks prior binding `REPLACED`) and revocation (`REVOKED`)
  - Per-target rate limiting & append-only audit trail
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import secrets
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional

from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.exceptions import (
    BitcoinDisabledError,
    BitcoinIntegrationError,
    BitcoinNetworkMismatchError,
)
from gajahmada_ai.bitcoin.wallet_adapter import (
    BitcoinWalletAdapter,
    supported_proof_schemes,
    validate_address_for_network,
)


def _utc_iso(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc).isoformat()


class BitcoinIdentityBindingService:
    """SQLite WAL registry for Bitcoin wallet ownership challenges and node bindings."""

    def __init__(
        self,
        config: BitcoinConfig,
        wallet_adapter: BitcoinWalletAdapter,
        *,
        db_path: Optional[str] = None,
        challenge_ttl_seconds: int = 300,
        binding_ttl_seconds: int = 86400 * 30,
        rate_limit_max_challenges: int = 10,
        rate_limit_window_seconds: int = 60,
    ):
        self.config = config
        self.wallet_adapter = wallet_adapter
        self.db_path = db_path or ":memory:"
        self.challenge_ttl_seconds = max(30, int(challenge_ttl_seconds))
        self.binding_ttl_seconds = max(300, int(binding_ttl_seconds))
        self.rate_limit_max_challenges = max(1, int(rate_limit_max_challenges))
        self.rate_limit_window_seconds = max(5, int(rate_limit_window_seconds))
        self._lock = threading.Lock()
        self._rate_hits: Dict[str, List[float]] = {}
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
                CREATE TABLE IF NOT EXISTS bitcoin_identity_challenges (
                    challenge_id TEXT PRIMARY KEY,
                    node_id TEXT NOT NULL,
                    bitcoin_network TEXT NOT NULL,
                    bitcoin_address TEXT NOT NULL,
                    address_type TEXT NOT NULL,
                    proof_scheme TEXT NOT NULL,
                    wallet_provider TEXT NOT NULL,
                    challenge_nonce TEXT NOT NULL UNIQUE,
                    challenge_domain TEXT NOT NULL,
                    challenge_message TEXT NOT NULL,
                    issued_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    used INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS bitcoin_identity_bindings (
                    binding_id TEXT PRIMARY KEY,
                    node_id TEXT NOT NULL,
                    bitcoin_network TEXT NOT NULL,
                    bitcoin_address TEXT NOT NULL,
                    address_type TEXT NOT NULL,
                    proof_scheme TEXT NOT NULL,
                    wallet_provider TEXT NOT NULL,
                    challenge_nonce TEXT NOT NULL,
                    challenge_domain TEXT NOT NULL,
                    verified_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    status TEXT NOT NULL,
                    revoked_at REAL,
                    revocation_reason TEXT,
                    replaced_by_binding_id TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_btc_bind_node ON bitcoin_identity_bindings(node_id, status);
                CREATE INDEX IF NOT EXISTS idx_btc_bind_addr ON bitcoin_identity_bindings(bitcoin_address, status);

                CREATE TABLE IF NOT EXISTS bitcoin_identity_audit (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    bitcoin_address TEXT,
                    bitcoin_network TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )

    def _require_enabled(self) -> None:
        if not self.config.enabled or not self.config.identity_enabled:
            raise BitcoinDisabledError(
                "Bitcoin identity binding is disabled (set GAJAHMADA_BITCOIN_ENABLED=true and "
                "GAJAHMADA_BITCOIN_IDENTITY_ENABLED=true)."
            )

    def _check_rate_limit(self, key: str, now: float) -> None:
        hits = self._rate_hits.setdefault(key, [])
        cutoff = now - self.rate_limit_window_seconds
        hits[:] = [t for t in hits if t >= cutoff]
        if len(hits) >= self.rate_limit_max_challenges:
            raise BitcoinIntegrationError("RATE_LIMITED: Too many Bitcoin identity challenges requested.")
        hits.append(now)

    def _record_audit(
        self,
        conn: sqlite3.Connection,
        *,
        event_type: str,
        node_id: str,
        bitcoin_address: Optional[str],
        outcome: str,
        details: Optional[Dict[str, Any]] = None,
        now: Optional[float] = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO bitcoin_identity_audit
                (event_id, event_type, node_id, bitcoin_address, bitcoin_network, outcome, details_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"btcaud-{uuid.uuid4().hex[:14]}",
                event_type,
                node_id,
                bitcoin_address,
                self.config.network.value,
                outcome,
                json.dumps(details or {}, sort_keys=True),
                now if now is not None else time.time(),
            ),
        )

    def create_challenge(
        self,
        *,
        node_id: str,
        bitcoin_address: str,
        challenge_domain: str = "gajahmada.local",
        proof_scheme: str = "BIP322",
        wallet_provider: str = "generic-bitcoin-wallet",
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Issue a single-use, time-bounded ownership challenge bound to node_id, network, and domain."""
        self._require_enabled()
        clean_node = (node_id or "").strip()
        clean_addr = (bitcoin_address or "").strip()
        clean_domain = (challenge_domain or "gajahmada.local").strip().lower()
        clean_scheme = (proof_scheme or "BIP322").strip().upper()
        clean_provider = (wallet_provider or "generic-bitcoin-wallet").strip()[:64]
        if not clean_node:
            raise ValueError("node_id is required.")

        ts = now if now is not None else time.time()
        with self._lock:
            self._check_rate_limit(f"{clean_node}:{clean_addr}", ts)
            addr_type = validate_address_for_network(clean_addr, self.config.network)
            allowed_schemes = supported_proof_schemes(addr_type)
            if clean_scheme not in allowed_schemes:
                raise ValueError(
                    f"Proof scheme '{clean_scheme}' unsupported for {addr_type}; supported: {list(allowed_schemes)}"
                )

            challenge_id = f"btcch-{uuid.uuid4().hex[:14]}"
            nonce = secrets.token_hex(16)
            expires_at = ts + self.challenge_ttl_seconds
            message = (
                f"GajahMada AI Hybrid Bitcoin Identity Binding\n"
                f"Domain: {clean_domain}\n"
                f"Network: {self.config.network.value}\n"
                f"Node ID (Ed25519): {clean_node}\n"
                f"Bitcoin Address: {clean_addr}\n"
                f"Scheme: {clean_scheme}\n"
                f"Nonce: {nonce}\n"
                f"Issued At: {_utc_iso(ts)}\n"
                f"Expires At: {_utc_iso(expires_at)}"
            )

            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO bitcoin_identity_challenges
                        (challenge_id, node_id, bitcoin_network, bitcoin_address, address_type,
                         proof_scheme, wallet_provider, challenge_nonce, challenge_domain,
                         challenge_message, issued_at, expires_at, used)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        challenge_id,
                        clean_node,
                        self.config.network.value,
                        clean_addr,
                        addr_type,
                        clean_scheme,
                        clean_provider,
                        nonce,
                        clean_domain,
                        message,
                        ts,
                        expires_at,
                    ),
                )
                self._record_audit(
                    conn,
                    event_type="BITCOIN_IDENTITY_CHALLENGE_ISSUED",
                    node_id=clean_node,
                    bitcoin_address=clean_addr,
                    outcome="ISSUED",
                    details={"challenge_id": challenge_id, "address_type": addr_type, "scheme": clean_scheme},
                    now=ts,
                )

        return {
            "challenge_id": challenge_id,
            "node_id": clean_node,
            "bitcoin_network": self.config.network.value,
            "bitcoin_address": clean_addr,
            "address_type": addr_type,
            "proof_scheme": clean_scheme,
            "wallet_provider": clean_provider,
            "challenge_nonce": nonce,
            "challenge_domain": clean_domain,
            "challenge_message": message,
            "issued_at": _utc_iso(ts),
            "expires_at": _utc_iso(expires_at),
        }

    def verify_and_bind(
        self,
        *,
        challenge_nonce: str,
        signature: str,
        expected_domain: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Verify ownership proof against single-use challenge and create/replace node binding."""
        self._require_enabled()
        ts = now if now is not None else time.time()
        clean_nonce = (challenge_nonce or "").strip()
        if not clean_nonce:
            raise ValueError("challenge_nonce is required.")

        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM bitcoin_identity_challenges WHERE challenge_nonce = ?",
                (clean_nonce,),
            ).fetchone()
            if row is None:
                raise BitcoinIntegrationError("CHALLENGE_NOT_FOUND")

            if int(row["used"]) != 0:
                self._record_audit(
                    conn,
                    event_type="BITCOIN_IDENTITY_REPLAY_BLOCKED",
                    node_id=row["node_id"],
                    bitcoin_address=row["bitcoin_address"],
                    outcome="REJECTED",
                    details={"reason": "CHALLENGE_ALREADY_USED"},
                    now=ts,
                )
                raise BitcoinIntegrationError("CHALLENGE_REPLAY_DETECTED")

            if float(row["expires_at"]) < ts:
                conn.execute(
                    "UPDATE bitcoin_identity_challenges SET used = 1 WHERE challenge_id = ?",
                    (row["challenge_id"],),
                )
                self._record_audit(
                    conn,
                    event_type="BITCOIN_IDENTITY_VERIFY_FAILED",
                    node_id=row["node_id"],
                    bitcoin_address=row["bitcoin_address"],
                    outcome="REJECTED",
                    details={"reason": "CHALLENGE_EXPIRED"},
                    now=ts,
                )
                raise BitcoinIntegrationError("CHALLENGE_EXPIRED")

            if row["bitcoin_network"] != self.config.network.value:
                raise BitcoinNetworkMismatchError(
                    f"Challenge network '{row['bitcoin_network']}' does not match active '{self.config.network.value}'."
                )

            if expected_domain and row["challenge_domain"] != expected_domain.strip().lower():
                raise BitcoinIntegrationError("CHALLENGE_DOMAIN_MISMATCH")

            # Mark nonce consumed atomically BEFORE external verification to prevent race-condition replay
            cur = conn.execute(
                "UPDATE bitcoin_identity_challenges SET used = 1 WHERE challenge_id = ? AND used = 0",
                (row["challenge_id"],),
            )
            if cur.rowcount != 1:
                raise BitcoinIntegrationError("CHALLENGE_REPLAY_DETECTED")

            valid, reason = self.wallet_adapter.verify_ownership_proof(
                address=row["bitcoin_address"],
                message=row["challenge_message"],
                signature=signature,
                proof_scheme=row["proof_scheme"],
            )
            if not valid:
                self._record_audit(
                    conn,
                    event_type="BITCOIN_IDENTITY_VERIFY_FAILED",
                    node_id=row["node_id"],
                    bitcoin_address=row["bitcoin_address"],
                    outcome="REJECTED",
                    details={"reason": reason},
                    now=ts,
                )
                raise BitcoinIntegrationError(f"OWNERSHIP_PROOF_INVALID: {reason}")

            binding_id = f"btcbind-{uuid.uuid4().hex[:14]}"
            binding_exp = ts + self.binding_ttl_seconds

            # Wallet replacement: mark any existing active binding for this node_id as REPLACED
            prior_rows = conn.execute(
                "SELECT binding_id, bitcoin_address FROM bitcoin_identity_bindings WHERE node_id = ? AND status = 'VERIFIED'",
                (row["node_id"],),
            ).fetchall()
            replaced_ids = [r["binding_id"] for r in prior_rows]
            if replaced_ids:
                conn.execute(
                    """
                    UPDATE bitcoin_identity_bindings
                    SET status = 'REPLACED', revoked_at = ?, revocation_reason = 'WALLET_REPLACED',
                        replaced_by_binding_id = ?
                    WHERE node_id = ? AND status = 'VERIFIED'
                    """,
                    (ts, binding_id, row["node_id"]),
                )

            conn.execute(
                """
                INSERT INTO bitcoin_identity_bindings
                    (binding_id, node_id, bitcoin_network, bitcoin_address, address_type,
                     proof_scheme, wallet_provider, challenge_nonce, challenge_domain,
                     verified_at, expires_at, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'VERIFIED')
                """,
                (
                    binding_id,
                    row["node_id"],
                    row["bitcoin_network"],
                    row["bitcoin_address"],
                    row["address_type"],
                    row["proof_scheme"],
                    row["wallet_provider"],
                    row["challenge_nonce"],
                    row["challenge_domain"],
                    ts,
                    binding_exp,
                ),
            )
            self._record_audit(
                conn,
                event_type="BITCOIN_IDENTITY_BOUND",
                node_id=row["node_id"],
                bitcoin_address=row["bitcoin_address"],
                outcome="VERIFIED",
                details={"binding_id": binding_id, "replaced_binding_ids": replaced_ids, "verifier": reason},
                now=ts,
            )

        return {
            "binding_id": binding_id,
            "node_id": row["node_id"],
            "bitcoin_network": row["bitcoin_network"],
            "bitcoin_address": row["bitcoin_address"],
            "address_type": row["address_type"],
            "proof_scheme": row["proof_scheme"],
            "wallet_provider": row["wallet_provider"],
            "challenge_nonce": row["challenge_nonce"],
            "challenge_domain": row["challenge_domain"],
            "verified_at": _utc_iso(ts),
            "expires_at": _utc_iso(binding_exp),
            "status": "VERIFIED",
            "replaced_binding_ids": replaced_ids,
        }

    def revoke_binding(
        self,
        *,
        node_id: str,
        reason: str = "OPERATOR_REVOKED",
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Revoke active verified Bitcoin identity binding(s) for `node_id`."""
        self._require_enabled()
        clean_node = (node_id or "").strip()
        ts = now if now is not None else time.time()
        with self._lock, self._connect() as conn:
            active = conn.execute(
                "SELECT binding_id, bitcoin_address FROM bitcoin_identity_bindings WHERE node_id = ? AND status = 'VERIFIED'",
                (clean_node,),
            ).fetchall()
            if not active:
                return {"node_id": clean_node, "revoked_count": 0, "status": "NO_ACTIVE_BINDING"}

            conn.execute(
                """
                UPDATE bitcoin_identity_bindings
                SET status = 'REVOKED', revoked_at = ?, revocation_reason = ?
                WHERE node_id = ? AND status = 'VERIFIED'
                """,
                (ts, reason, clean_node),
            )
            for r in active:
                self._record_audit(
                    conn,
                    event_type="BITCOIN_IDENTITY_REVOKED",
                    node_id=clean_node,
                    bitcoin_address=r["bitcoin_address"],
                    outcome="REVOKED",
                    details={"binding_id": r["binding_id"], "reason": reason},
                    now=ts,
                )
        return {
            "node_id": clean_node,
            "revoked_count": len(active),
            "revoked_binding_ids": [r["binding_id"] for r in active],
            "status": "REVOKED",
            "revoked_at": _utc_iso(ts),
        }

    def get_active_binding(self, node_id: str, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        ts = now if now is not None else time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM bitcoin_identity_bindings
                WHERE node_id = ? AND status = 'VERIFIED' AND expires_at > ?
                ORDER BY verified_at DESC LIMIT 1
                """,
                ((node_id or "").strip(), ts),
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def list_bindings(
        self,
        *,
        node_id: Optional[str] = None,
        bitcoin_address: Optional[str] = None,
        include_inactive: bool = False,
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if node_id:
            clauses.append("node_id = ?")
            params.append(node_id.strip())
        if bitcoin_address:
            clauses.append("bitcoin_address = ?")
            params.append(bitcoin_address.strip())
        if not include_inactive:
            clauses.append("status = 'VERIFIED'")
            clauses.append("expires_at > ?")
            params.append(time.time())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM bitcoin_identity_bindings {where_sql} ORDER BY verified_at DESC",
                params,
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def list_audit_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM bitcoin_identity_audit ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [
                {
                    "event_id": r["event_id"],
                    "event_type": r["event_type"],
                    "node_id": r["node_id"],
                    "bitcoin_address": r["bitcoin_address"],
                    "bitcoin_network": r["bitcoin_network"],
                    "outcome": r["outcome"],
                    "details": json.loads(r["details_json"] or "{}"),
                    "created_at": _utc_iso(float(r["created_at"])),
                }
                for r in rows
            ]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "binding_id": row["binding_id"],
            "node_id": row["node_id"],
            "bitcoin_network": row["bitcoin_network"],
            "bitcoin_address": row["bitcoin_address"],
            "address_type": row["address_type"],
            "proof_scheme": row["proof_scheme"],
            "wallet_provider": row["wallet_provider"],
            "challenge_nonce": row["challenge_nonce"],
            "challenge_domain": row["challenge_domain"],
            "verified_at": _utc_iso(float(row["verified_at"])),
            "expires_at": _utc_iso(float(row["expires_at"])),
            "status": row["status"],
            "revoked_at": _utc_iso(float(row["revoked_at"])) if row["revoked_at"] is not None else None,
            "revocation_reason": row["revocation_reason"],
            "replaced_by_binding_id": row["replaced_by_binding_id"],
        }
