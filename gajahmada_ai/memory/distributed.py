"""
GajahMada AI — Verifiable GIP/2.0 Distributed Memory Replicator (`gajahmada_ai/memory/distributed.py`).

Purpose:
    Integrates the local 5-tier `MemoryManager` with authenticated GIP/2.0 network transport
    for verifiable multi-node quorum replication (`min_quorum = 3`), replay-protected unique
    `replication_tx_id` envelopes, dynamic revoked-node rejection, deterministic LWW conflict
    resolution with total tie-breaking, read-after-write consistency, kill-switch awareness,
    and SQLite WAL persistence across process restarts.

Non-Negotiable Rules (Release 2.7 Priority 2):
    - Local Python boolean callbacks NEVER count as proof of remote replication.
    - Every remote quorum confirmation requires an Ed25519-signed `MEM_REPLICATE_ACK` from a
      distinct, non-revoked `PeerTrustState.TRUSTED` peer over GIP/2.0.
    - Private/Session/Agent scoped records (`PRIVATE`, `SESSION`, `AGENT`) are strictly blocked
      from outbound replication.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
from typing import Any, Coroutine, Dict, List, Optional, Set, Tuple, TypeVar
import uuid

from gajahmada_ai.memory.manager import MemoryManager
from gajahmada_ai.memory.models import MemoryType, VerificationStatus, VisibilityPolicy
from gajahmada_ai.network.discovery import PeerDiscoveryRegistry, PeerTrustState
from gajahmada_ai.network.protocol import GIPMessage, GIPMessageType
from gajahmada_ai.network.transport import TransportBackend
from gajahmada_ai.security.crypto import NodeIdentity, canonical_json_bytes

_T = TypeVar("_T")

_FORBIDDEN_REPLICATION_SCOPES = frozenset({
    VisibilityPolicy.PRIVATE.value,
    VisibilityPolicy.SESSION.value,
    VisibilityPolicy.AGENT.value,
})


def _run_coro_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class ReplicaNodeHandle:
    """
    Legacy/compatibility descriptor retained ONLY so imports do not break.
    Release 2.7 Security Enforcement: unverified local callbacks registered via
    `ReplicaNodeHandle` are NEVER counted as cryptographic remote quorum confirmations.
    """

    def __init__(
        self,
        node_id: str,
        latency_ms: float = 25.0,
        write_fn: Optional[Any] = None,
        read_fn: Optional[Any] = None,
        purge_fn: Optional[Any] = None,
        endpoint: str = "",
    ):
        self.node_id = node_id
        self.latency_ms = float(latency_ms)
        self.write_fn = write_fn
        self.read_fn = read_fn
        self.purge_fn = purge_fn
        self.endpoint = endpoint


class DistributedMemoryReplicator:
    """
    GIP/2.0 network-authenticated quorum memory replicator with SQLite WAL persistence,
    replay protection, dynamic revocation checks, and read-after-write consistency.
    """

    DEFAULT_QUORUM = 3

    def __init__(
        self,
        local_memory: MemoryManager,
        identity: NodeIdentity,
        min_quorum: int = DEFAULT_QUORUM,
        *,
        discovery: Optional[PeerDiscoveryRegistry] = None,
        transport: Optional[TransportBackend] = None,
        storage_path: Optional[str] = None,
        timeout_sec: float = 5.0,
        max_retries: int = 2,
        retry_backoff_sec: float = 0.10,
    ):
        self.local_memory = local_memory
        self.identity = identity
        self.min_quorum = max(1, int(min_quorum))
        self.discovery = discovery
        self.transport = transport
        self.storage_path = storage_path or ":memory:"
        self.timeout_sec = max(0.2, float(timeout_sec))
        self.max_retries = max(0, min(5, int(max_retries)))
        self.retry_backoff_sec = max(0.0, float(retry_backoff_sec))

        self.kill_switch_active: bool = False
        self._in_flight_writes: int = 0
        self._lock = threading.RLock()
        self._mem_conn: Optional[sqlite3.Connection] = None
        self._unverified_handles: Dict[str, ReplicaNodeHandle] = {}
        self._peer_latencies_ms: Dict[str, float] = {}
        self._signed_envelopes: Dict[str, Dict[str, Any]] = {}
        self._quorum_states: Dict[str, str] = {}
        self._last_quorum_state: Optional[str] = None
        self._confirmed_nodes_by_record: Dict[str, List[str]] = {}
        self._ack_proofs_by_record: Dict[str, Dict[str, Dict[str, Any]]] = {}

        if self.storage_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(self.storage_path)), exist_ok=True)
        self._init_schema()
        self._load_persisted_state()

    # ── SQLite WAL Persistence & Recovery ─────────────────────────────────────

    def _connect(self) -> sqlite3.Connection:
        if self.storage_path == ":memory:":
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
            return self._mem_conn
        conn = sqlite3.connect(self.storage_path, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS replicated_envelopes (
                        record_id TEXT PRIMARY KEY,
                        replication_tx_id TEXT NOT NULL,
                        envelope_nonce TEXT NOT NULL,
                        origin_node_id TEXT NOT NULL,
                        content TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        updated_at REAL NOT NULL,
                        memory_type TEXT NOT NULL,
                        visibility_policy TEXT NOT NULL,
                        signature TEXT NOT NULL,
                        quorum_state TEXT NOT NULL,
                        confirmed_nodes_json TEXT NOT NULL,
                        ack_proofs_json TEXT NOT NULL,
                        persisted_at REAL NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS replication_tx_log (
                        origin_node_id TEXT NOT NULL,
                        replication_tx_id TEXT NOT NULL,
                        envelope_nonce TEXT NOT NULL,
                        record_id TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        recorded_at REAL NOT NULL,
                        PRIMARY KEY (origin_node_id, replication_tx_id),
                        UNIQUE (origin_node_id, envelope_nonce)
                    )
                    """
                )
                conn.commit()
            finally:
                if self.storage_path != ":memory:":
                    conn.close()

    def _load_persisted_state(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT record_id, replication_tx_id, envelope_nonce, origin_node_id, content,
                           content_hash, updated_at, memory_type, visibility_policy, signature,
                           quorum_state, confirmed_nodes_json, ack_proofs_json
                    FROM replicated_envelopes
                    """
                ).fetchall()
            finally:
                if self.storage_path != ":memory:":
                    conn.close()

            for row in rows:
                (
                    rid,
                    tx_id,
                    nonce,
                    origin,
                    content,
                    chash,
                    upd,
                    mtype,
                    vis,
                    sig,
                    qstate,
                    cnodes_j,
                    acks_j,
                ) = row
                env = {
                    "replication_tx_id": tx_id,
                    "envelope_nonce": nonce,
                    "record_id": rid,
                    "content": content,
                    "content_hash": chash,
                    "updated_at": float(upd),
                    "origin_node_id": origin,
                    "memory_type": mtype,
                    "visibility_policy": vis,
                    "signature": sig,
                }
                ok, _ = self.verify_envelope(env)
                if not ok:
                    continue
                self._signed_envelopes[rid] = env
                self._quorum_states[rid] = str(qstate)
                self._last_quorum_state = str(qstate)
                self._confirmed_nodes_by_record[rid] = list(json.loads(cnodes_j or "[]"))
                self._ack_proofs_by_record[rid] = dict(json.loads(acks_j or "{}"))

                # Ensure local MemoryManager also holds the record after a node restart
                if self.local_memory.storage.get_record(rid) is None:
                    try:
                        self.local_memory.store(
                            content=content,
                            memory_type=MemoryType(str(mtype).lower()),
                            origin_node_id=origin,
                            source_type="distributed_quorum_recovered",
                            author="survival_replicator",
                            confidence=0.90,
                            verification_status=VerificationStatus.VERIFIED,
                            visibility_policy=VisibilityPolicy(str(vis).upper()),
                            record_id=rid,
                            skip_contradiction_scan=True,
                        )
                    except Exception:
                        pass

    def _persist_envelope_state(
        self,
        envelope: Dict[str, Any],
        quorum_state: str,
        confirmed_nodes: List[str],
        ack_proofs: Dict[str, Dict[str, Any]],
    ) -> None:
        rid = envelope["record_id"]
        with self._lock:
            self._signed_envelopes[rid] = dict(envelope)
            self._quorum_states[rid] = quorum_state
            self._last_quorum_state = quorum_state
            self._confirmed_nodes_by_record[rid] = list(confirmed_nodes)
            self._ack_proofs_by_record[rid] = dict(ack_proofs)

            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO replicated_envelopes (
                        record_id, replication_tx_id, envelope_nonce, origin_node_id, content,
                        content_hash, updated_at, memory_type, visibility_policy, signature,
                        quorum_state, confirmed_nodes_json, ack_proofs_json, persisted_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rid,
                        envelope["replication_tx_id"],
                        envelope["envelope_nonce"],
                        envelope["origin_node_id"],
                        envelope["content"],
                        envelope["content_hash"],
                        float(envelope["updated_at"]),
                        envelope["memory_type"],
                        envelope["visibility_policy"],
                        envelope["signature"],
                        quorum_state,
                        json.dumps(confirmed_nodes),
                        json.dumps(ack_proofs),
                        round(time.time(), 4),
                    ),
                )
                conn.commit()
            finally:
                if self.storage_path != ":memory:":
                    conn.close()

    def _check_and_record_tx_log(self, envelope: Dict[str, Any]) -> Tuple[str, str]:
        """
        Replay & transaction-ID guard backed by SQLite WAL:
          - Returns `("NEW", "OK")` if `(origin_node_id, replication_tx_id)` & `envelope_nonce` are fresh.
          - Returns `("IDEMPOTENT_RETRY", "OK")` if exact same `(origin, tx_id, nonce, record_id, content_hash)`
            was already processed (safe network retry).
          - Returns `("REJECTED", reason)` on duplicate nonce with different tx_id or tx_id parameter mismatch.
        """
        origin = str(envelope["origin_node_id"])
        tx_id = str(envelope["replication_tx_id"])
        nonce = str(envelope["envelope_nonce"])
        rid = str(envelope["record_id"])
        chash = str(envelope["content_hash"])

        with self._lock:
            conn = self._connect()
            try:
                row_tx = conn.execute(
                    """
                    SELECT envelope_nonce, record_id, content_hash
                    FROM replication_tx_log
                    WHERE origin_node_id = ? AND replication_tx_id = ?
                    """,
                    (origin, tx_id),
                ).fetchone()
                if row_tx is not None:
                    prev_nonce, prev_rid, prev_hash = row_tx
                    if prev_nonce == nonce and prev_rid == rid and prev_hash == chash:
                        return "IDEMPOTENT_RETRY", "OK"
                    return "REJECTED", "TX_ID_CONFLICT"

                row_nonce = conn.execute(
                    """
                    SELECT replication_tx_id FROM replication_tx_log
                    WHERE origin_node_id = ? AND envelope_nonce = ?
                    """,
                    (origin, nonce),
                ).fetchone()
                if row_nonce is not None:
                    return "REJECTED", "ENVELOPE_NONCE_REPLAY"

                conn.execute(
                    """
                    INSERT INTO replication_tx_log
                    (origin_node_id, replication_tx_id, envelope_nonce, record_id, content_hash, recorded_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (origin, tx_id, nonce, rid, chash, round(time.time(), 4)),
                )
                conn.commit()
                return "NEW", "OK"
            finally:
                if self.storage_path != ":memory:":
                    conn.close()

    # ── Kill Switch & Revocation Helpers ──────────────────────────────────────

    def activate_kill_switch(self) -> None:
        """Non-negotiable owner kill switch."""
        with self._lock:
            self.kill_switch_active = True

    def reset_kill_switch(self) -> None:
        with self._lock:
            self.kill_switch_active = False

    def _is_node_revoked(self, node_id: str) -> bool:
        if self.identity.is_revoked(node_id):
            return True
        if self.discovery is not None and self.discovery.get_trust_state(node_id) == PeerTrustState.REVOKED:
            return True
        return False

    def _is_trusted_remote_peer(self, node_id: str) -> bool:
        if not node_id or node_id == self.identity.node_id:
            return False
        if self._is_node_revoked(node_id):
            return False
        if self.discovery is None:
            return False
        return self.discovery.get_trust_state(node_id) == PeerTrustState.TRUSTED

    @property
    def runtime_state(self) -> str:
        """
        Truthful replication runtime state (Priority 6):
          - `KILL_SWITCH_ACTIVE`
          - `REPLICATION_PENDING`
          - `QUORUM_COMMITTED`
          - `LOCAL_ONLY`
        """
        with self._lock:
            if self.kill_switch_active:
                return "KILL_SWITCH_ACTIVE"
            if self._in_flight_writes > 0:
                return "REPLICATION_PENDING"
            if self._last_quorum_state in ("QUORUM_COMMITTED", "REPLICATION_PENDING", "LOCAL_ONLY"):
                return self._last_quorum_state
            return "LOCAL_ONLY"

    def set_peer_latency_hint(self, node_id: str, latency_ms: float) -> None:
        self._peer_latencies_ms[node_id] = max(0.1, float(latency_ms))

    def register_replica(self, replica: ReplicaNodeHandle) -> None:
        """
        Retained for API compatibility; revocations are rejected immediately and
        unauthenticated local callbacks are NEVER counted toward remote quorum.
        """
        if self._is_node_revoked(replica.node_id):
            raise PermissionError(f"Cannot register revoked replica node '{replica.node_id[:12]}...'")
        self._unverified_handles[replica.node_id] = replica
        self._peer_latencies_ms[replica.node_id] = replica.latency_ms

    # ── Signed Envelope & Deterministic LWW ───────────────────────────────────

    @staticmethod
    def _signable_bytes(envelope: Dict[str, Any]) -> bytes:
        core = {
            "replication_tx_id": envelope["replication_tx_id"],
            "envelope_nonce": envelope["envelope_nonce"],
            "record_id": envelope["record_id"],
            "content_hash": envelope["content_hash"],
            "updated_at": envelope["updated_at"],
            "origin_node_id": envelope["origin_node_id"],
            "memory_type": envelope["memory_type"],
            "visibility_policy": envelope["visibility_policy"],
        }
        return canonical_json_bytes(core)

    def build_signed_envelope(
        self,
        record_id: str,
        content: str,
        *,
        memory_type: str = MemoryType.SEMANTIC.value,
        visibility_policy: str = VisibilityPolicy.COLLECTIVE.value,
        updated_at: Optional[float] = None,
        replication_tx_id: Optional[str] = None,
        envelope_nonce: Optional[str] = None,
        signer: Optional[NodeIdentity] = None,
    ) -> Dict[str, Any]:
        vis_upper = str(visibility_policy).strip().upper()
        if vis_upper in _FORBIDDEN_REPLICATION_SCOPES:
            raise PermissionError(f"Scope '{vis_upper}' cannot be replicated to external peers.")

        active_signer = signer or self.identity
        if self._is_node_revoked(active_signer.node_id):
            raise PermissionError("Revoked node identity cannot sign replication envelopes.")

        ts = round(float(updated_at if updated_at is not None else time.time()), 4)
        clean = content.strip()
        if not clean:
            raise ValueError("Replication content cannot be empty.")
        content_hash = hashlib.sha256(clean.encode("utf-8")).hexdigest()
        tx_id = (replication_tx_id or "").strip() or f"rtx-{uuid.uuid4().hex[:20]}"
        nonce = (envelope_nonce or "").strip() or secrets.token_hex(12)

        env: Dict[str, Any] = {
            "replication_tx_id": tx_id,
            "envelope_nonce": nonce,
            "record_id": record_id,
            "content": clean,
            "content_hash": content_hash,
            "updated_at": ts,
            "origin_node_id": active_signer.node_id,
            "memory_type": str(memory_type).lower(),
            "visibility_policy": vis_upper,
        }
        env["signature"] = active_signer.sign_message(self._signable_bytes(env))
        return env

    def verify_envelope(self, envelope: Dict[str, Any]) -> Tuple[bool, str]:
        """Verify SHA-256 content checksum, scope policy, dynamic non-revocation, and Ed25519 signature."""
        if not isinstance(envelope, dict):
            return False, "INVALID_ENVELOPE_TYPE"
        origin = str(envelope.get("origin_node_id") or "").strip()
        sig = str(envelope.get("signature") or "").strip()
        content = str(envelope.get("content") or "")
        tx_id = str(envelope.get("replication_tx_id") or "").strip()
        nonce = str(envelope.get("envelope_nonce") or "").strip()
        vis = str(envelope.get("visibility_policy") or "").strip().upper()

        if not (origin and sig and content and tx_id and nonce):
            return False, "MISSING_ENVELOPE_FIELDS"
        if vis in _FORBIDDEN_REPLICATION_SCOPES:
            return False, "FORBIDDEN_VISIBILITY_SCOPE"
        if self._is_node_revoked(origin):
            return False, "ORIGIN_NODE_REVOKED"

        actual_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if actual_hash != envelope.get("content_hash"):
            return False, "CONTENT_CHECKSUM_MISMATCH"
        if not self.identity.verify_message(self._signable_bytes(envelope), sig, origin):
            return False, "INVALID_ED25519_SIGNATURE"
        return True, "VALID"

    def resolve_conflict_lww(self, env_a: Dict[str, Any], env_b: Dict[str, Any]) -> Dict[str, Any]:
        """
        Deterministic Last-Write-Wins (LWW) conflict resolution using Ed25519-signed timestamps
        and total deterministic tie-breaking `(updated_at, content_hash, origin_node_id, replication_tx_id)`.
        Invalid or revoked-origin envelopes are strictly rejected.
        """
        ok_a, reason_a = self.verify_envelope(env_a)
        ok_b, reason_b = self.verify_envelope(env_b)
        if not ok_a and not ok_b:
            raise ValueError(f"Both conflicting memory envelopes failed verification ({reason_a}, {reason_b}).")
        if ok_a and not ok_b:
            return env_a
        if ok_b and not ok_a:
            return env_b

        key_a = (
            float(env_a["updated_at"]),
            str(env_a["content_hash"]),
            str(env_a["origin_node_id"]),
            str(env_a["replication_tx_id"]),
        )
        key_b = (
            float(env_b["updated_at"]),
            str(env_b["content_hash"]),
            str(env_b["origin_node_id"]),
            str(env_b["replication_tx_id"]),
        )
        return env_a if key_a >= key_b else env_b

    # ── GIP/2.0 Outbound Replication, Retry/Timeout, & Quorum Verification ────

    def _ordered_trusted_peers(self) -> List[Dict[str, Any]]:
        if self.discovery is None:
            return []
        peers = [
            p
            for p in self.discovery.list_active_peers()
            if self._is_trusted_remote_peer(p.get("node_id", "")) and p.get("endpoint")
        ]
        peers.sort(key=lambda p: (self._peer_latencies_ms.get(p["node_id"], 50.0), p["node_id"]))
        return peers

    async def _send_gip_with_retry(
        self,
        endpoint: str,
        recipient_node_id: str,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        if self.transport is None:
            raise RuntimeError("NO_GIP_TRANSPORT")
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            if self.kill_switch_active:
                raise PermissionError("KILL_SWITCH_ACTIVE")
            if self._is_node_revoked(recipient_node_id):
                raise PermissionError(f"PEER_REVOKED:{recipient_node_id[:12]}")

            msg = GIPMessage(
                message_type=GIPMessageType.GIP_SYNC,
                sender_node_id=self.identity.node_id,
                recipient_node_id=recipient_node_id,
                payload=payload,
            ).sign(self.identity)
            t0 = time.perf_counter()
            try:
                resp = await asyncio.wait_for(
                    self.transport.send_message(endpoint, msg),
                    timeout=self.timeout_sec,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._peer_latencies_ms[recipient_node_id] = round(elapsed_ms, 2)
                if not isinstance(resp, dict):
                    raise ValueError("Invalid non-dict GIP replication response.")
                return resp
            except PermissionError:
                raise
            except Exception as exc:
                last_err = exc
                if self.discovery is not None:
                    self.discovery.mark_verified_contact(recipient_node_id, alive=False, error=type(exc).__name__)
                if attempt < self.max_retries and not self.kill_switch_active:
                    if self.retry_backoff_sec > 0:
                        await asyncio.sleep(self.retry_backoff_sec * (attempt + 1))
                    continue
                break
        raise TimeoutError(f"REPLICATION_RETRY_EXHAUSTED:{type(last_err).__name__}:{last_err}")

    def _verify_write_ack(
        self,
        raw_ack: Any,
        *,
        expected_peer_id: str,
        envelope: Dict[str, Any],
    ) -> Tuple[bool, Dict[str, Any], str]:
        if not isinstance(raw_ack, dict):
            return False, {}, "MISSING_REPLICATION_ACK"
        if not self._is_trusted_remote_peer(expected_peer_id):
            return False, {}, "PEER_NOT_TRUSTED_OR_REVOKED"
        responder = str(raw_ack.get("responder_node_id") or "").strip()
        sig = str(raw_ack.get("signature") or "").strip()
        if responder != expected_peer_id or not sig:
            return False, {}, "ACK_RESPONDER_OR_SIGNATURE_MISMATCH"

        signable = {k: v for k, v in raw_ack.items() if k != "signature"}
        if not self.identity.verify_dict(signable, sig, expected_peer_id):
            return False, {}, "INVALID_ED25519_ACK_SIGNATURE"

        if raw_ack.get("ack_type") != "MEM_REPLICATE_ACK":
            return False, raw_ack, "UNEXPECTED_ACK_TYPE"
        if raw_ack.get("status") != "ACK":
            return False, raw_ack, f"PEER_NACK:{raw_ack.get('reason_code', 'REJECTED')}"
        if (
            raw_ack.get("replication_tx_id") != envelope["replication_tx_id"]
            or raw_ack.get("record_id") != envelope["record_id"]
            or raw_ack.get("content_hash") != envelope["content_hash"]
        ):
            return False, raw_ack, "ACK_ENVELOPE_BINDING_MISMATCH"
        if self.discovery is not None:
            self.discovery.mark_verified_contact(expected_peer_id, alive=True)
        return True, raw_ack, "VERIFIED"

    async def replicate_write_async(
        self,
        content: str,
        *,
        record_id: Optional[str] = None,
        memory_type: MemoryType = MemoryType.SEMANTIC,
        visibility_policy: VisibilityPolicy = VisibilityPolicy.COLLECTIVE,
        updated_at: Optional[float] = None,
        replication_tx_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Store locally and replicate over authenticated GIP/2.0 to distinct `TRUSTED` peers.
        Counts ONLY cryptographically verified Ed25519 `MEM_REPLICATE_ACK` receipts from
        distinct non-revoked `TRUSTED` node identities (never local boolean callbacks).
        """
        if self.kill_switch_active:
            raise PermissionError("Distributed memory write blocked: owner kill switch is active.")
        if visibility_policy.value in _FORBIDDEN_REPLICATION_SCOPES:
            raise PermissionError(f"Visibility '{visibility_policy.value}' is forbidden from remote replication.")

        with self._lock:
            self._in_flight_writes += 1

        try:
            local_rec = self.local_memory.store(
                content=content,
                memory_type=memory_type,
                origin_node_id=self.identity.node_id,
                source_type="distributed_quorum_memory",
                author="survival_replicator",
                confidence=0.90,
                verification_status=VerificationStatus.VERIFIED,
                visibility_policy=visibility_policy,
                record_id=record_id,
                skip_contradiction_scan=True,
            )
            rid = local_rec["record_id"]
            envelope = self.build_signed_envelope(
                record_id=rid,
                content=content,
                memory_type=memory_type.value,
                visibility_policy=visibility_policy.value,
                updated_at=updated_at,
                replication_tx_id=replication_tx_id,
            )

            tx_status, tx_reason = self._check_and_record_tx_log(envelope)
            if tx_status == "REJECTED":
                raise ValueError(f"Local replication transaction rejected: {tx_reason}")

            with self._lock:
                existing = self._signed_envelopes.get(rid)
                winner = self.resolve_conflict_lww(existing, envelope) if existing else envelope

            confirmed_set: Set[str] = {self.identity.node_id}
            confirmed_nodes: List[str] = [self.identity.node_id]
            ack_proofs: Dict[str, Dict[str, Any]] = {}
            peer_errors: Dict[str, str] = {}

            # Initial state before network confirmations arrive
            initial_state = (
                "QUORUM_COMMITTED"
                if (self.min_quorum == 1 and self.transport is None and not self._ordered_trusted_peers())
                else "REPLICATION_PENDING"
            )
            self._persist_envelope_state(winner, initial_state, confirmed_nodes, ack_proofs)

            if self.transport is not None:
                for peer in self._ordered_trusted_peers():
                    if self.kill_switch_active:
                        raise PermissionError("Distributed memory replication aborted: owner kill switch activated.")
                    pid = peer["node_id"]
                    if pid in confirmed_set:
                        continue
                    try:
                        resp = await self._send_gip_with_retry(
                            peer["endpoint"],
                            pid,
                            {
                                "kind": "mem_replicate_write",
                                "envelope": winner,
                            },
                        )
                        raw_ack = resp.get("replication_ack")
                        ok_ack, ver_ack, ack_reason = self._verify_write_ack(
                            raw_ack,
                            expected_peer_id=pid,
                            envelope=winner,
                        )
                        if ok_ack:
                            confirmed_set.add(pid)
                            confirmed_nodes.append(pid)
                            ack_proofs[pid] = ver_ack
                        else:
                            peer_errors[pid] = ack_reason
                            # Opportunistic catch-up if peer rejected due to holding a newer valid LWW version
                            newer_cand = (raw_ack or {}).get("winning_envelope") if isinstance(raw_ack, dict) else None
                            if isinstance(newer_cand, dict):
                                ok_new, _ = self.verify_envelope(newer_cand)
                                if ok_new and newer_cand.get("record_id") == rid:
                                    winner = self.resolve_conflict_lww(winner, newer_cand)
                    except PermissionError:
                        raise
                    except Exception as exc:
                        peer_errors[pid] = str(exc)

            # Note: Quorum requires `min_quorum` distinct trusted identities (and if min_quorum > 1, remote signed ACKs!)
            quorum_met = len(confirmed_nodes) >= self.min_quorum
            if quorum_met:
                final_state = "QUORUM_COMMITTED"
            elif len(confirmed_nodes) == 1 and not self._ordered_trusted_peers() and self.min_quorum == 1:
                final_state = "LOCAL_ONLY"
            else:
                final_state = "REPLICATION_PENDING" if self._ordered_trusted_peers() else "LOCAL_ONLY"

            self._persist_envelope_state(winner, final_state, confirmed_nodes, ack_proofs)

            return {
                "record_id": rid,
                "replication_tx_id": winner["replication_tx_id"],
                "content_hash": winner["content_hash"],
                "confirmations": len(confirmed_nodes),
                "required_quorum": self.min_quorum,
                "quorum_committed": quorum_met,
                "runtime_state": final_state,
                "confirmed_nodes": confirmed_nodes,
                "ack_proofs": ack_proofs,
                "peer_errors": peer_errors,
                "envelope": winner,
            }
        finally:
            with self._lock:
                self._in_flight_writes = max(0, self._in_flight_writes - 1)

    def replicate_write(
        self,
        content: str,
        *,
        record_id: Optional[str] = None,
        memory_type: MemoryType = MemoryType.SEMANTIC,
        visibility_policy: VisibilityPolicy = VisibilityPolicy.COLLECTIVE,
        updated_at: Optional[float] = None,
        replication_tx_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return _run_coro_sync(
            self.replicate_write_async(
                content=content,
                record_id=record_id,
                memory_type=memory_type,
                visibility_policy=visibility_policy,
                updated_at=updated_at,
                replication_tx_id=replication_tx_id,
            )
        )

    # ── Read-After-Write Consistent Quorum Read ───────────────────────────────

    def _verify_read_response(
        self,
        raw_resp: Any,
        *,
        expected_peer_id: str,
        expected_record_id: str,
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(raw_resp, dict):
            return None
        if not self._is_trusted_remote_peer(expected_peer_id):
            return None
        responder = str(raw_resp.get("responder_node_id") or "").strip()
        sig = str(raw_resp.get("signature") or "").strip()
        if responder != expected_peer_id or raw_resp.get("record_id") != expected_record_id or not sig:
            return None

        signable = {k: v for k, v in raw_resp.items() if k != "signature"}
        if not self.identity.verify_dict(signable, sig, expected_peer_id):
            return None
        if self.discovery is not None:
            self.discovery.mark_verified_contact(expected_peer_id, alive=True)
        if not raw_resp.get("found"):
            return None

        env = raw_resp.get("envelope")
        if not isinstance(env, dict) or env.get("record_id") != expected_record_id:
            return None
        ok, _ = self.verify_envelope(env)
        return env if ok else None

    async def read_nearest_async(self, record_id: str) -> Optional[Dict[str, Any]]:
        """
        Read-after-write consistent verified read:
          1. Starts from local persisted watermark (`self._signed_envelopes.get(record_id)`),
             guaranteeing a node NEVER reads an older version than what it already wrote/observed.
          2. Queries lowest-latency `TRUSTED` non-revoked peers over authenticated GIP/2.0
             (`mem_replicate_read`) up to read-quorum coverage (`R` where `R + W > N` or at least 1
             live peer check) so newer LWW writes committed on peers are deterministically merged!
          3. Verifies both peer response Ed25519 signature and inner envelope Ed25519 + SHA-256.
        """
        if self.kill_switch_active:
            return None

        best: Optional[Dict[str, Any]] = None
        with self._lock:
            local_env = self._signed_envelopes.get(record_id)
        if local_env is not None:
            ok_loc, _ = self.verify_envelope(local_env)
            if ok_loc:
                best = dict(local_env)

        peers = self._ordered_trusted_peers()
        if self.transport is not None and peers:
            # Read quorum size R: ensures overlap with write quorum `min_quorum` (`R + W > N`, min 1)
            total_cluster = 1 + len(peers)
            eff_w = min(self.min_quorum, total_cluster)
            required_remote_reads = max(1, total_cluster - eff_w + 1 - (1 if best is not None else 0))
            remote_responses = 0

            for peer in peers:
                if self.kill_switch_active:
                    return None
                pid = peer["node_id"]
                try:
                    resp = await self._send_gip_with_retry(
                        peer["endpoint"],
                        pid,
                        {
                            "kind": "mem_replicate_read",
                            "record_id": record_id,
                        },
                    )
                    cand = self._verify_read_response(
                        resp.get("read_response"),
                        expected_peer_id=pid,
                        expected_record_id=record_id,
                    )
                    remote_responses += 1
                    if cand is not None:
                        best = self.resolve_conflict_lww(best, cand) if best is not None else cand
                    if best is not None and remote_responses >= required_remote_reads:
                        break
                except Exception:
                    continue

            # Persist opportunistic read-repair if remote peer returned a newer LWW version
            if best is not None and (local_env is None or best["content_hash"] != local_env.get("content_hash") or best["updated_at"] != local_env.get("updated_at")):
                with self._lock:
                    qstate = self._quorum_states.get(record_id, "QUORUM_COMMITTED")
                    cnodes = self._confirmed_nodes_by_record.get(record_id, [best["origin_node_id"], self.identity.node_id])
                    acks = self._ack_proofs_by_record.get(record_id, {})
                self._persist_envelope_state(best, qstate, cnodes, acks)
                self._apply_envelope_to_local_memory(best)

        return best

    def read_nearest(self, record_id: str) -> Optional[Dict[str, Any]]:
        return _run_coro_sync(self.read_nearest_async(record_id=record_id))

    # ── Inbound GIP/2.0 Handlers (Write, Read, Purge) ─────────────────────────

    def _apply_envelope_to_local_memory(self, winner: Dict[str, Any]) -> None:
        rid = winner["record_id"]
        existing_rec = self.local_memory.storage.get_record(rid)
        try:
            mtype = MemoryType(str(winner["memory_type"]).lower())
        except ValueError:
            mtype = MemoryType.SEMANTIC
        try:
            vis = VisibilityPolicy(str(winner["visibility_policy"]).upper())
        except ValueError:
            vis = VisibilityPolicy.COLLECTIVE

        if existing_rec is None:
            self.local_memory.store(
                content=winner["content"],
                memory_type=mtype,
                origin_node_id=winner["origin_node_id"],
                source_type="distributed_quorum_replica",
                author=f"peer:{winner['origin_node_id'][:12]}",
                signature=winner["signature"],
                confidence=0.90,
                verification_status=VerificationStatus.VERIFIED,
                visibility_policy=vis,
                record_id=rid,
                skip_contradiction_scan=True,
            )
        elif existing_rec.get("content") != winner["content"]:
            existing_rec["content"] = winner["content"]
            existing_rec["integrity_hash"] = winner["content_hash"]
            existing_rec["updated_at"] = winner["updated_at"]
            self.local_memory.storage.save_record(existing_rec)

    def _build_signed_write_ack(
        self,
        *,
        status: str,
        replication_tx_id: str,
        record_id: str,
        content_hash: str,
        updated_at: float,
        reason_code: str = "",
        idempotent_replay: bool = False,
        winning_envelope: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        ack: Dict[str, Any] = {
            "ack_type": "MEM_REPLICATE_ACK",
            "status": status,
            "replication_tx_id": replication_tx_id,
            "record_id": record_id,
            "content_hash": content_hash,
            "updated_at": float(updated_at),
            "responder_node_id": self.identity.node_id,
            "idempotent_replay": bool(idempotent_replay),
            "timestamp": round(time.time(), 4),
        }
        if reason_code:
            ack["reason_code"] = reason_code
        if winning_envelope is not None:
            ack["winning_envelope"] = winning_envelope
        ack["signature"] = self.identity.sign_dict(ack)
        return ack

    def handle_incoming_gip(self, msg: GIPMessage) -> Optional[Dict[str, Any]]:
        """
        Dispatch inbound GIP/2.0 distributed memory operations (`GIP_SYNC`):
          - `mem_replicate_write`
          - `mem_replicate_read`
          - `mem_guest_purge`
        Returns `None` if `msg.payload['kind']` is not a distributed memory message.
        """
        kind = str((msg.payload or {}).get("kind") or "").strip()
        if kind == "mem_replicate_write":
            return self.receive_gip_write(msg)
        if kind == "mem_replicate_read":
            return self.receive_gip_read(msg)
        if kind == "mem_guest_purge":
            return self.receive_gip_purge(msg)
        return None

    def receive_gip_write(self, msg: GIPMessage) -> Dict[str, Any]:
        p = msg.payload or {}
        env = p.get("envelope") if isinstance(p.get("envelope"), dict) else {}
        tx_id = str(env.get("replication_tx_id") or "")
        rid = str(env.get("record_id") or "")
        chash = str(env.get("content_hash") or "")
        upd = float(env.get("updated_at") or 0.0)

        def nack(code: str, winning: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            return {
                "accepted": False,
                "replication_ack": self._build_signed_write_ack(
                    status="NACK",
                    replication_tx_id=tx_id,
                    record_id=rid,
                    content_hash=chash,
                    updated_at=upd,
                    reason_code=code,
                    winning_envelope=winning,
                ),
            }

        if self.kill_switch_active:
            return nack("KILL_SWITCH_ACTIVE")
        if not self._is_trusted_remote_peer(msg.sender_node_id):
            return nack("SENDER_NOT_TRUSTED_OR_REVOKED")

        ok_env, reason_env = self.verify_envelope(env)
        if not ok_env:
            return nack(reason_env)

        tx_state, tx_reason = self._check_and_record_tx_log(env)
        if tx_state == "REJECTED":
            return nack(tx_reason)
        if tx_state == "IDEMPOTENT_RETRY":
            return {
                "accepted": True,
                "replication_ack": self._build_signed_write_ack(
                    status="ACK",
                    replication_tx_id=tx_id,
                    record_id=rid,
                    content_hash=chash,
                    updated_at=upd,
                    idempotent_replay=True,
                ),
            }

        with self._lock:
            existing = self._signed_envelopes.get(rid)
            if existing is not None:
                ok_ex, _ = self.verify_envelope(existing)
                if ok_ex:
                    winner = self.resolve_conflict_lww(existing, env)
                    if winner is existing and (
                        existing["content_hash"] != env["content_hash"]
                        or float(existing["updated_at"]) != float(env["updated_at"])
                    ):
                        return nack("STALE_LWW_VERSION", winning=existing)
                else:
                    winner = env
            else:
                winner = env

            cnodes = list(dict.fromkeys([winner["origin_node_id"], self.identity.node_id]))
            self._persist_envelope_state(winner, "QUORUM_COMMITTED", cnodes, {})
            self._apply_envelope_to_local_memory(winner)

        return {
            "accepted": True,
            "replication_ack": self._build_signed_write_ack(
                status="ACK",
                replication_tx_id=tx_id,
                record_id=rid,
                content_hash=chash,
                updated_at=upd,
            ),
        }

    def receive_gip_read(self, msg: GIPMessage) -> Dict[str, Any]:
        rid = str((msg.payload or {}).get("record_id") or "").strip()
        if self.kill_switch_active or not self._is_trusted_remote_peer(msg.sender_node_id) or not rid:
            resp: Dict[str, Any] = {
                "record_id": rid,
                "responder_node_id": self.identity.node_id,
                "found": False,
                "envelope": None,
                "timestamp": round(time.time(), 4),
            }
            resp["signature"] = self.identity.sign_dict(resp)
            return {"accepted": False, "read_response": resp}

        with self._lock:
            env = self._signed_envelopes.get(rid)
        if env is not None:
            ok, _ = self.verify_envelope(env)
            if not ok:
                env = None

        resp = {
            "record_id": rid,
            "responder_node_id": self.identity.node_id,
            "found": env is not None,
            "envelope": env,
            "timestamp": round(time.time(), 4),
        }
        resp["signature"] = self.identity.sign_dict(resp)
        return {"accepted": True, "read_response": resp}

    def purge_origin_records(self, origin_node_id: str) -> int:
        with self._lock:
            to_delete = [
                rid for rid, env in self._signed_envelopes.items() if env.get("origin_node_id") == origin_node_id
            ]
            for rid in to_delete:
                self._signed_envelopes.pop(rid, None)
                self._quorum_states.pop(rid, None)
                self._confirmed_nodes_by_record.pop(rid, None)
                self._ack_proofs_by_record.pop(rid, None)
                try:
                    self.local_memory.storage.delete_record(rid)
                except Exception:
                    pass

            if to_delete:
                conn = self._connect()
                try:
                    conn.executemany(
                        "DELETE FROM replicated_envelopes WHERE record_id = ?",
                        [(rid,) for rid in to_delete],
                    )
                    conn.commit()
                finally:
                    if self.storage_path != ":memory:":
                        conn.close()
            return len(to_delete)

    def receive_gip_purge(self, msg: GIPMessage) -> Dict[str, Any]:
        target_origin = str((msg.payload or {}).get("origin_node_id") or "").strip()
        if not self._is_trusted_remote_peer(msg.sender_node_id) or target_origin != msg.sender_node_id:
            return {"accepted": False, "removed": 0}
        removed = self.purge_origin_records(target_origin)
        ack = {
            "ack_type": "MEM_PURGE_ACK",
            "origin_node_id": target_origin,
            "responder_node_id": self.identity.node_id,
            "removed": removed,
            "timestamp": round(time.time(), 4),
        }
        ack["signature"] = self.identity.sign_dict(ack)
        return {"accepted": True, "removed": removed, "purge_ack": ack}

    async def broadcast_guest_purge_async(self, origin_node_id: Optional[str] = None) -> Dict[str, Any]:
        target = origin_node_id or self.identity.node_id
        purged_replicas = 0
        removed_remote = 0
        if self.transport is not None and target == self.identity.node_id:
            for peer in self._ordered_trusted_peers():
                msg = GIPMessage(
                    message_type=GIPMessageType.GIP_SYNC,
                    sender_node_id=self.identity.node_id,
                    recipient_node_id=peer["node_id"],
                    payload={
                        "kind": "mem_guest_purge",
                        "origin_node_id": target,
                    },
                ).sign(self.identity)
                try:
                    res = await asyncio.wait_for(
                        self.transport.send_message(peer["endpoint"], msg),
                        timeout=min(3.0, self.timeout_sec),
                    )
                    raw_ack = res.get("purge_ack")
                    if isinstance(raw_ack, dict):
                        sig = str(raw_ack.get("signature") or "")
                        signable = {k: v for k, v in raw_ack.items() if k != "signature"}
                        if self.identity.verify_dict(signable, sig, peer["node_id"]):
                            purged_replicas += 1
                            removed_remote += int(raw_ack.get("removed", 0))
                except Exception:
                    continue

        local_removed = self.purge_origin_records(target)
        return {
            "purged_replicas": purged_replicas,
            "remote_records_removed": removed_remote,
            "local_envelopes_removed": local_removed,
        }

    def broadcast_guest_purge(self, origin_node_id: Optional[str] = None) -> Dict[str, Any]:
        return _run_coro_sync(self.broadcast_guest_purge_async(origin_node_id=origin_node_id))

    def status_summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "runtime_state": self.runtime_state,
                "kill_switch_active": self.kill_switch_active,
                "min_quorum": self.min_quorum,
                "tracked_records_count": len(self._signed_envelopes),
                "quorum_committed_count": sum(1 for v in self._quorum_states.values() if v == "QUORUM_COMMITTED"),
                "replication_pending_count": sum(1 for v in self._quorum_states.values() if v == "REPLICATION_PENDING"),
                "trusted_remote_peers_count": len(self._ordered_trusted_peers()),
            }
