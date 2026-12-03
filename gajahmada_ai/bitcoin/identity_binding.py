"""
Hybrid Bitcoin Wallet ↔ GajahMada Ed25519 Node Identity Binding Service (Release 2.8.4 Hardened).

Security invariants (P0-1, P0-2, P0-3):
1. Two-Layer Ownership Verification:
   - Layer A: Caller MUST prove control of `node_id` via an Ed25519 signature over the
     canonical challenge request payload. Arbitrary unowned `node_id`s are rejected.
   - Layer B: Caller MUST prove control of `bitcoin_address` via production BIP-322
     (P2WPKH / P2TR) or legacy `verifymessage` (P2PKH).
2. Explicit Rebind Protection:
   - Silent wallet replacement is blocked. Replacing an existing `VERIFIED` binding
     requires an explicit Ed25519-signed challenge with `rebind=True`.
3. Atomic Nonce Consumption (`CREATED -> PROCESSING -> CONSUMED | FAILED | EXPIRED`):
   - Claiming a challenge commits `PROCESSING` in an independent `BEGIN IMMEDIATE`
     transaction BEFORE signature verification executes.
   - Failed verification commits `FAILED` (terminal) — NEVER rolls back to `CREATED`.
   - Concurrent verification attempts against the same nonce are atomically rejected.
4. Rate limiting on both challenge issuance and verification, UTC timestamps, and
   expired challenge cleanup.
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
from gajahmada_ai.security.crypto import NodeIdentity, canonical_json_bytes


def _utc_iso(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc).isoformat()


def build_node_ownership_payload(
    *,
    node_id: str,
    bitcoin_network: str,
    bitcoin_address: str,
    challenge_domain: str = "gajahmada.local",
    proof_scheme: str = "BIP322",
    rebind: bool = False,
) -> Dict[str, Any]:
    """Canonical payload signed by the node's Ed25519 key to prove Node ID ownership (Layer A)."""
    return {
        "action": "BITCOIN_IDENTITY_CHALLENGE",
        "node_id": (node_id or "").strip(),
        "bitcoin_network": (bitcoin_network or "").strip().lower(),
        "bitcoin_address": (bitcoin_address or "").strip(),
        "challenge_domain": (challenge_domain or "gajahmada.local").strip().lower(),
        "proof_scheme": (proof_scheme or "BIP322").strip().upper(),
        "rebind": bool(rebind),
    }


def sign_node_ownership_request(
    identity: NodeIdentity,
    *,
    bitcoin_network: str,
    bitcoin_address: str,
    challenge_domain: str = "gajahmada.local",
    proof_scheme: str = "BIP322",
    rebind: bool = False,
) -> str:
    """Sign a canonical Layer-A Node ID ownership request with `identity` (Ed25519)."""
    payload = build_node_ownership_payload(
        node_id=identity.node_id,
        bitcoin_network=bitcoin_network,
        bitcoin_address=bitcoin_address,
        challenge_domain=challenge_domain,
        proof_scheme=proof_scheme,
        rebind=rebind,
    )
    return identity.sign_message(canonical_json_bytes(payload))


class BitcoinIdentityBindingService:
    """SQLite WAL registry for two-layer Bitcoin ↔ Ed25519 node identity bindings."""

    def __init__(
        self,
        config: BitcoinConfig,
        wallet_adapter: BitcoinWalletAdapter,
        *,
        db_path: Optional[str] = None,
        local_identity: Optional[NodeIdentity] = None,
        challenge_ttl_seconds: int = 300,
        binding_ttl_seconds: int = 86400 * 30,
        rate_limit_max_challenges: int = 10,
        rate_limit_max_verifications: int = 15,
        rate_limit_window_seconds: int = 60,
    ):
        self.config = config
        self.wallet_adapter = wallet_adapter
        self.local_identity = local_identity or NodeIdentity()
        self.db_path = db_path or ":memory:"
        self.challenge_ttl_seconds = max(30, int(challenge_ttl_seconds))
        self.binding_ttl_seconds = max(300, int(binding_ttl_seconds))
        self.rate_limit_max_challenges = max(1, int(rate_limit_max_challenges))
        self.rate_limit_max_verifications = max(1, int(rate_limit_max_verifications))
        self.rate_limit_window_seconds = max(5, int(rate_limit_window_seconds))
        self._lock = threading.Lock()
        self._rate_hits: Dict[str, List[float]] = {}
        self._mem_conn: Optional[sqlite3.Connection] = None
        self._init_db()

    @contextmanager
    def _connect(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        if self.db_path == ":memory:":
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
                self._mem_conn.row_factory = sqlite3.Row
            conn = self._mem_conn
            conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            try:
                yield conn
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        else:
            parent = os.path.dirname(os.path.abspath(self.db_path))
            os.makedirs(parent, exist_ok=True)
            conn = sqlite3.connect(self.db_path, timeout=15.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
                try:
                    yield conn
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect(immediate=True) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bitcoin_identity_challenges (
                    challenge_id TEXT PRIMARY KEY,
                    node_id TEXT NOT NULL,
                    node_ed25519_pubkey TEXT NOT NULL,
                    bitcoin_network TEXT NOT NULL,
                    bitcoin_address TEXT NOT NULL,
                    address_type TEXT NOT NULL,
                    proof_scheme TEXT NOT NULL,
                    wallet_provider TEXT NOT NULL,
                    rebind_requested INTEGER NOT NULL DEFAULT 0,
                    challenge_nonce TEXT NOT NULL UNIQUE,
                    challenge_domain TEXT NOT NULL,
                    challenge_message TEXT NOT NULL,
                    state TEXT NOT NULL DEFAULT 'CREATED',
                    issued_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    claimed_at REAL,
                    completed_at REAL,
                    failure_reason TEXT
                )
                """
            )
            # Backward-compatible column upgrades for existing v2.8.3 SQLite files
            existing_ch_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(bitcoin_identity_challenges)").fetchall()
            }
            for col, ddl in (
                ("node_ed25519_pubkey", "TEXT NOT NULL DEFAULT ''"),
                ("rebind_requested", "INTEGER NOT NULL DEFAULT 0"),
                ("state", "TEXT NOT NULL DEFAULT 'CREATED'"),
                ("claimed_at", "REAL"),
                ("completed_at", "REAL"),
                ("failure_reason", "TEXT"),
            ):
                if col not in existing_ch_cols:
                    conn.execute(f"ALTER TABLE bitcoin_identity_challenges ADD COLUMN {col} {ddl}")

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_btc_ch_state_exp ON bitcoin_identity_challenges(state, expires_at)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_btc_ch_node ON bitcoin_identity_challenges(node_id, state)"
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bitcoin_identity_bindings (
                    binding_id TEXT PRIMARY KEY,
                    node_id TEXT NOT NULL,
                    node_ed25519_pubkey TEXT NOT NULL DEFAULT '',
                    bitcoin_network TEXT NOT NULL,
                    bitcoin_address TEXT NOT NULL,
                    address_type TEXT NOT NULL,
                    proof_scheme TEXT NOT NULL,
                    wallet_provider TEXT NOT NULL,
                    challenge_nonce TEXT NOT NULL UNIQUE,
                    challenge_domain TEXT NOT NULL,
                    verified_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    status TEXT NOT NULL,
                    revoked_at REAL,
                    revocation_reason TEXT,
                    replaced_by_binding_id TEXT
                )
                """
            )
            existing_b_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(bitcoin_identity_bindings)").fetchall()
            }
            if "node_ed25519_pubkey" not in existing_b_cols:
                conn.execute("ALTER TABLE bitcoin_identity_bindings ADD COLUMN node_ed25519_pubkey TEXT NOT NULL DEFAULT ''")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_btc_bind_node ON bitcoin_identity_bindings(node_id, status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_btc_bind_addr ON bitcoin_identity_bindings(bitcoin_address, status)"
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bitcoin_identity_audit (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    bitcoin_address TEXT,
                    bitcoin_network TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def _require_enabled(self) -> None:
        if not self.config.enabled or not self.config.identity_enabled:
            raise BitcoinDisabledError(
                "Bitcoin identity binding is disabled (set GAJAHMADA_BITCOIN_ENABLED=true and "
                "GAJAHMADA_BITCOIN_IDENTITY_ENABLED=true)."
            )

    def _check_rate_limit(self, bucket: str, max_hits: int, now: float) -> None:
        hits = self._rate_hits.setdefault(bucket, [])
        cutoff = now - self.rate_limit_window_seconds
        hits[:] = [t for t in hits if t >= cutoff]
        if len(hits) >= max_hits:
            raise BitcoinIntegrationError("RATE_LIMITED: Too many requests.")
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
        node_ed25519_signature: str,
        bitcoin_address: str,
        challenge_domain: str = "gajahmada.local",
        proof_scheme: str = "BIP322",
        wallet_provider: str = "generic-bitcoin-wallet",
        rebind: bool = False,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Layer A: Cryptographically verify Ed25519 control of `node_id`, then issue a
        single-use, time-bounded Bitcoin ownership challenge.
        """
        self._require_enabled()
        clean_node = (node_id or "").strip()
        clean_sig = (node_ed25519_signature or "").strip()
        clean_addr = (bitcoin_address or "").strip()
        clean_domain = (challenge_domain or "gajahmada.local").strip().lower()
        clean_scheme = (proof_scheme or "BIP322").strip().upper()
        clean_provider = (wallet_provider or "generic-bitcoin-wallet").strip()[:64]
        if not clean_node:
            raise ValueError("node_id is required.")

        ts = now if now is not None else time.time()
        with self._lock:
            self._check_rate_limit(f"ch:{clean_node}:{clean_addr}", self.rate_limit_max_challenges, ts)

            if self.local_identity.is_revoked(clean_node):
                raise PermissionError("NODE_OWNERSHIP_VERIFICATION_FAILED")

            # Layer A: verify Ed25519 signature over canonical request payload
            ownership_payload = build_node_ownership_payload(
                node_id=clean_node,
                bitcoin_network=self.config.network.value,
                bitcoin_address=clean_addr,
                challenge_domain=clean_domain,
                proof_scheme=clean_scheme,
                rebind=rebind,
            )
            if not clean_sig or not self.local_identity.verify_message(
                canonical_json_bytes(ownership_payload),
                clean_sig,
                clean_node,
            ):
                with self._connect(immediate=True) as conn:
                    self._record_audit(
                        conn,
                        event_type="BITCOIN_NODE_OWNERSHIP_REJECTED",
                        node_id=clean_node,
                        bitcoin_address=clean_addr,
                        outcome="REJECTED",
                        details={"reason": "INVALID_ED25519_SIGNATURE"},
                        now=ts,
                    )
                raise PermissionError("NODE_OWNERSHIP_VERIFICATION_FAILED")

            addr_type = validate_address_for_network(clean_addr, self.config.network)
            allowed_schemes = supported_proof_schemes(addr_type)
            if clean_scheme not in allowed_schemes:
                raise ValueError(
                    f"Proof scheme '{clean_scheme}' unsupported for {addr_type}; supported: {list(allowed_schemes)}"
                )

            rebind_err: Optional[Exception] = None
            with self._connect(immediate=True) as conn:
                # Block silent replacement unless explicit authenticated rebind=True
                existing_active = conn.execute(
                    """
                    SELECT binding_id, bitcoin_address FROM bitcoin_identity_bindings
                    WHERE node_id = ? AND status = 'VERIFIED' AND expires_at > ?
                    """,
                    (clean_node, ts),
                ).fetchone()
                if existing_active is not None and not rebind:
                    self._record_audit(
                        conn,
                        event_type="BITCOIN_SILENT_REPLACEMENT_BLOCKED",
                        node_id=clean_node,
                        bitcoin_address=clean_addr,
                        outcome="REJECTED",
                        details={"existing_binding_id": existing_active["binding_id"]},
                        now=ts,
                    )
                    rebind_err = BitcoinIntegrationError("EXISTING_BINDING_REQUIRES_EXPLICIT_REBIND")
                else:
                    challenge_id = f"btcch-{uuid.uuid4().hex[:14]}"
                    nonce = secrets.token_hex(16)
                    expires_at = ts + self.challenge_ttl_seconds
                    message = (
                        f"GajahMada AI Hybrid Bitcoin Identity Binding\n"
                        f"Challenge ID: {challenge_id}\n"
                        f"Domain: {clean_domain}\n"
                        f"Network: {self.config.network.value}\n"
                        f"Node ID (Ed25519): {clean_node}\n"
                        f"Bitcoin Address: {clean_addr}\n"
                        f"Scheme: {clean_scheme}\n"
                        f"Rebind: {'true' if rebind else 'false'}\n"
                        f"Nonce: {nonce}\n"
                        f"Issued At: {_utc_iso(ts)}\n"
                        f"Expires At: {_utc_iso(expires_at)}"
                    )

                    conn.execute(
                        """
                        INSERT INTO bitcoin_identity_challenges
                            (challenge_id, node_id, node_ed25519_pubkey, bitcoin_network, bitcoin_address,
                             address_type, proof_scheme, wallet_provider, rebind_requested,
                             challenge_nonce, challenge_domain, challenge_message, state,
                             issued_at, expires_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'CREATED', ?, ?)
                        """,
                        (
                            challenge_id,
                            clean_node,
                            clean_node,
                            self.config.network.value,
                            clean_addr,
                            addr_type,
                            clean_scheme,
                            clean_provider,
                            1 if rebind else 0,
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
                        details={"challenge_id": challenge_id, "address_type": addr_type, "rebind": bool(rebind)},
                        now=ts,
                    )
            if rebind_err is not None:
                raise rebind_err

        return {
            "challenge_id": challenge_id,
            "node_id": clean_node,
            "node_ed25519_pubkey": clean_node,
            "bitcoin_network": self.config.network.value,
            "bitcoin_address": clean_addr,
            "address_type": addr_type,
            "proof_scheme": clean_scheme,
            "wallet_provider": clean_provider,
            "rebind": bool(rebind),
            "challenge_nonce": nonce,
            "challenge_domain": clean_domain,
            "challenge_message": message,
            "state": "CREATED",
            "issued_at": _utc_iso(ts),
            "expires_at": _utc_iso(expires_at),
        }

    def verify_and_bind(
        self,
        *,
        challenge_nonce: str,
        signature: str,
        expected_domain: Optional[str] = None,
        expected_address: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Layer B + P0-3 Atomic Nonce Lifecycle:
        1. Independent `BEGIN IMMEDIATE` transaction atomically claims `CREATED -> PROCESSING`
           (or transitions to `EXPIRED` / rejects replay).
        2. Bitcoin proof verification executes OUTSIDE the claim transaction so failures
           NEVER roll back nonce consumption.
        3. Independent commit records terminal `FAILED` (unusable) or `CONSUMED` + binding.
        """
        self._require_enabled()
        ts = now if now is not None else time.time()
        clean_nonce = (challenge_nonce or "").strip()
        if not clean_nonce:
            raise ValueError("challenge_nonce is required.")

        # ── Step 1: Independent Atomic Claim Transaction (CREATED -> PROCESSING) ──
        step1_err: Optional[Exception] = None
        ch_data: Dict[str, Any] = {}
        with self._lock:
            self._check_rate_limit(f"ver:{clean_nonce[:12]}", self.rate_limit_max_verifications, ts)
            with self._connect(immediate=True) as conn:
                row = conn.execute(
                    "SELECT * FROM bitcoin_identity_challenges WHERE challenge_nonce = ?",
                    (clean_nonce,),
                ).fetchone()
                if row is None:
                    step1_err = BitcoinIntegrationError("CHALLENGE_NOT_FOUND")
                else:
                    ch_state = str(row["state"])
                    if ch_state != "CREATED":
                        self._record_audit(
                            conn,
                            event_type="BITCOIN_IDENTITY_REPLAY_BLOCKED",
                            node_id=row["node_id"],
                            bitcoin_address=row["bitcoin_address"],
                            outcome="REJECTED",
                            details={"challenge_id": row["challenge_id"], "state": ch_state},
                            now=ts,
                        )
                        step1_err = BitcoinIntegrationError("CHALLENGE_REPLAY_DETECTED")
                    elif float(row["expires_at"]) < ts:
                        conn.execute(
                            "UPDATE bitcoin_identity_challenges SET state = 'EXPIRED', completed_at = ?, failure_reason = 'EXPIRED' WHERE challenge_id = ?",
                            (ts, row["challenge_id"]),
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
                        step1_err = BitcoinIntegrationError("CHALLENGE_EXPIRED")
                    elif row["bitcoin_network"] != self.config.network.value:
                        conn.execute(
                            "UPDATE bitcoin_identity_challenges SET state = 'FAILED', completed_at = ?, failure_reason = 'NETWORK_MISMATCH' WHERE challenge_id = ?",
                            (ts, row["challenge_id"]),
                        )
                        step1_err = BitcoinNetworkMismatchError("CHALLENGE_NETWORK_MISMATCH")
                    elif expected_domain and row["challenge_domain"] != expected_domain.strip().lower():
                        conn.execute(
                            "UPDATE bitcoin_identity_challenges SET state = 'FAILED', completed_at = ?, failure_reason = 'DOMAIN_MISMATCH' WHERE challenge_id = ?",
                            (ts, row["challenge_id"]),
                        )
                        step1_err = BitcoinIntegrationError("CHALLENGE_DOMAIN_MISMATCH")
                    elif expected_address and row["bitcoin_address"].lower() != expected_address.strip().lower():
                        conn.execute(
                            "UPDATE bitcoin_identity_challenges SET state = 'FAILED', completed_at = ?, failure_reason = 'ADDRESS_MISMATCH' WHERE challenge_id = ?",
                            (ts, row["challenge_id"]),
                        )
                        step1_err = BitcoinIntegrationError("CHALLENGE_ADDRESS_MISMATCH")
                    else:
                        # Atomic claim: ONLY ONE concurrent caller can win `WHERE state = 'CREATED'`
                        cur = conn.execute(
                            """
                            UPDATE bitcoin_identity_challenges
                            SET state = 'PROCESSING', claimed_at = ?
                            WHERE challenge_id = ? AND state = 'CREATED'
                            """,
                            (ts, row["challenge_id"]),
                        )
                        if cur.rowcount != 1:
                            step1_err = BitcoinIntegrationError("CHALLENGE_REPLAY_DETECTED")
                        else:
                            ch_data = dict(row)
        if step1_err is not None:
            raise step1_err

        # ── Step 2: Cryptographic Verification OUTSIDE Claim Transaction ──────────
        try:
            valid, reason = self.wallet_adapter.verify_ownership_proof(
                address=ch_data["bitcoin_address"],
                message=ch_data["challenge_message"],
                signature=signature,
                proof_scheme=ch_data["proof_scheme"],
            )
        except Exception as exc:
            valid, reason = False, f"VERIFIER_EXCEPTION:{type(exc).__name__}"

        # ── Step 3: Independent Terminal Commit (FAILED or CONSUMED + Binding) ────
        step3_err: Optional[Exception] = None
        with self._lock, self._connect(immediate=True) as conn:
            if not valid:
                conn.execute(
                    """
                    UPDATE bitcoin_identity_challenges
                    SET state = 'FAILED', completed_at = ?, failure_reason = ?
                    WHERE challenge_id = ?
                    """,
                    (ts, reason, ch_data["challenge_id"]),
                )
                self._record_audit(
                    conn,
                    event_type="BITCOIN_IDENTITY_VERIFY_FAILED",
                    node_id=ch_data["node_id"],
                    bitcoin_address=ch_data["bitcoin_address"],
                    outcome="REJECTED",
                    details={"challenge_id": ch_data["challenge_id"], "reason": reason},
                    now=ts,
                )
                step3_err = BitcoinIntegrationError("OWNERSHIP_PROOF_INVALID")
            else:
                # Enforce explicit rebind guard atomically against concurrent bindings
                prior_rows = conn.execute(
                    """
                    SELECT binding_id, bitcoin_address FROM bitcoin_identity_bindings
                    WHERE node_id = ? AND status = 'VERIFIED' AND expires_at > ?
                    """,
                    (ch_data["node_id"], ts),
                ).fetchall()
                replaced_ids = [r["binding_id"] for r in prior_rows]
                if replaced_ids and not int(ch_data.get("rebind_requested") or 0):
                    conn.execute(
                        """
                        UPDATE bitcoin_identity_challenges
                        SET state = 'FAILED', completed_at = ?, failure_reason = 'EXISTING_BINDING_CONFLICT'
                        WHERE challenge_id = ?
                        """,
                        (ts, ch_data["challenge_id"]),
                    )
                    step3_err = BitcoinIntegrationError("EXISTING_BINDING_REQUIRES_EXPLICIT_REBIND")
                else:
                    binding_id = f"btcbind-{uuid.uuid4().hex[:14]}"
                    binding_exp = ts + self.binding_ttl_seconds
                    if replaced_ids:
                        conn.execute(
                            """
                            UPDATE bitcoin_identity_bindings
                            SET status = 'REPLACED', revoked_at = ?, revocation_reason = 'AUTHORIZED_REBIND',
                                replaced_by_binding_id = ?
                            WHERE node_id = ? AND status = 'VERIFIED'
                            """,
                            (ts, binding_id, ch_data["node_id"]),
                        )

                    conn.execute(
                        """
                        INSERT INTO bitcoin_identity_bindings
                            (binding_id, node_id, node_ed25519_pubkey, bitcoin_network, bitcoin_address,
                             address_type, proof_scheme, wallet_provider, challenge_nonce, challenge_domain,
                             verified_at, expires_at, status)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'VERIFIED')
                        """,
                        (
                            binding_id,
                            ch_data["node_id"],
                            ch_data["node_ed25519_pubkey"],
                            ch_data["bitcoin_network"],
                            ch_data["bitcoin_address"],
                            ch_data["address_type"],
                            ch_data["proof_scheme"],
                            ch_data["wallet_provider"],
                            ch_data["challenge_nonce"],
                            ch_data["challenge_domain"],
                            ts,
                            binding_exp,
                        ),
                    )
                    conn.execute(
                        "UPDATE bitcoin_identity_challenges SET state = 'CONSUMED', completed_at = ? WHERE challenge_id = ?",
                        (ts, ch_data["challenge_id"]),
                    )
                    self._record_audit(
                        conn,
                        event_type="BITCOIN_IDENTITY_BOUND",
                        node_id=ch_data["node_id"],
                        bitcoin_address=ch_data["bitcoin_address"],
                        outcome="VERIFIED",
                        details={
                            "binding_id": binding_id,
                            "replaced_binding_ids": replaced_ids,
                            "verifier": reason,
                            "rebind": bool(ch_data.get("rebind_requested")),
                        },
                        now=ts,
                    )
        if step3_err is not None:
            raise step3_err

        return {
            "binding_id": binding_id,
            "node_id": ch_data["node_id"],
            "node_ed25519_pubkey": ch_data["node_ed25519_pubkey"],
            "bitcoin_network": ch_data["bitcoin_network"],
            "bitcoin_address": ch_data["bitcoin_address"],
            "address_type": ch_data["address_type"],
            "proof_scheme": ch_data["proof_scheme"],
            "wallet_provider": ch_data["wallet_provider"],
            "challenge_nonce": ch_data["challenge_nonce"],
            "challenge_domain": ch_data["challenge_domain"],
            "verified_at": _utc_iso(ts),
            "expires_at": _utc_iso(binding_exp),
            "status": "VERIFIED",
            "replaced_binding_ids": replaced_ids,
        }

    def cleanup_expired_challenges(self, now: Optional[float] = None) -> int:
        """Transition expired `CREATED` challenges to `EXPIRED` and return count updated."""
        ts = now if now is not None else time.time()
        with self._lock, self._connect(immediate=True) as conn:
            cur = conn.execute(
                """
                UPDATE bitcoin_identity_challenges
                SET state = 'EXPIRED', completed_at = ?, failure_reason = 'TTL_EXPIRED'
                WHERE state = 'CREATED' AND expires_at < ?
                """,
                (ts, ts),
            )
            return int(cur.rowcount)

    def get_challenge_state(self, challenge_nonce: str) -> Optional[str]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT state FROM bitcoin_identity_challenges WHERE challenge_nonce = ?",
                ((challenge_nonce or "").strip(),),
            ).fetchone()
            return str(row["state"]) if row else None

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
        with self._lock, self._connect(immediate=True) as conn:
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
            "node_ed25519_pubkey": row["node_ed25519_pubkey"],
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
