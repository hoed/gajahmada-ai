"""
GajahMada AI — Quorum-Replicated Distributed Memory (`gajahmada_ai/memory/distributed.py`).

Purpose:
    Extends the local 5-tier `MemoryManager` with multi-node quorum replication
    (`min_quorum = 3`), latency-ordered nearest-available reads, SHA-256 content checksum
    verification, and Ed25519-signed timestamp Last-Write-Wins (LWW) conflict resolution.
    Honors the non-negotiable owner kill switch (`kill_switch_active`).

Inputs:
    - `local_memory`: Local `MemoryManager` instance.
    - `identity`: `NodeIdentity` for signing replicated envelopes and verifying peer LWW writes.
    - Registered replica backends (in-process peer replicas or GIP/2.0 HTTP replica adapters).

Outputs:
    - Quorum write receipts (`replicate_write`), nearest-node verified reads (`read_nearest`),
      and deterministic LWW conflict resolution outcomes (`resolve_conflict_lww`).

Side Effects:
    - Writes verified records to local `MemoryManager` and registered consenting peer replicas;
      purges guest replicas when `purge_guest_state` is triggered by a hard kill switch.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from gajahmada_ai.memory.manager import MemoryManager
from gajahmada_ai.memory.models import MemoryType, VerificationStatus, VisibilityPolicy
from gajahmada_ai.security.crypto import NodeIdentity, canonical_json_bytes


@dataclass
class ReplicaNodeHandle:
    """Descriptor and write/read callbacks for a consenting distributed memory replica."""

    node_id: str
    latency_ms: float
    write_fn: Callable[[Dict[str, Any]], bool]
    read_fn: Callable[[str], Optional[Dict[str, Any]]]
    purge_fn: Optional[Callable[[str], int]] = None


class DistributedMemoryReplicator:
    """
    Quorum-based memory replication & signed LWW conflict resolver (Roadmap Phase 2.3).
    Default `min_quorum = 3` confirmations required before a write is marked `quorum_committed`.
    """

    DEFAULT_QUORUM = 3

    def __init__(
        self,
        local_memory: MemoryManager,
        identity: NodeIdentity,
        min_quorum: int = DEFAULT_QUORUM,
    ):
        self.local_memory = local_memory
        self.identity = identity
        self.min_quorum = max(1, int(min_quorum))
        self.kill_switch_active: bool = False
        self._replicas: Dict[str, ReplicaNodeHandle] = {}
        self._signed_envelopes: Dict[str, Dict[str, Any]] = {}

    def activate_kill_switch(self) -> None:
        """Non-negotiable owner kill switch."""
        self.kill_switch_active = True

    def reset_kill_switch(self) -> None:
        self.kill_switch_active = False

    def register_replica(self, replica: ReplicaNodeHandle) -> None:
        if self.identity.is_revoked(replica.node_id):
            raise PermissionError(f"Cannot register revoked replica node '{replica.node_id[:12]}...'")
        self._replicas[replica.node_id] = replica

    @staticmethod
    def _signable_bytes(envelope: Dict[str, Any]) -> bytes:
        core = {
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
        signer: Optional[NodeIdentity] = None,
    ) -> Dict[str, Any]:
        active_signer = signer or self.identity
        ts = round(float(updated_at if updated_at is not None else time.time()), 4)
        clean = content.strip()
        content_hash = hashlib.sha256(clean.encode("utf-8")).hexdigest()
        env: Dict[str, Any] = {
            "record_id": record_id,
            "content": clean,
            "content_hash": content_hash,
            "updated_at": ts,
            "origin_node_id": active_signer.node_id,
            "memory_type": memory_type,
            "visibility_policy": visibility_policy,
        }
        env["signature"] = active_signer.sign_message(self._signable_bytes(env))
        return env

    def verify_envelope(self, envelope: Dict[str, Any]) -> Tuple[bool, str]:
        """Verify SHA-256 content checksum and Ed25519 signature."""
        origin = str(envelope.get("origin_node_id") or "")
        sig = str(envelope.get("signature") or "")
        content = str(envelope.get("content") or "")
        if not origin or not sig or not content:
            return False, "MISSING_ENVELOPE_FIELDS"
        if self.identity.is_revoked(origin):
            return False, "ORIGIN_NODE_REVOKED"
        actual_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if actual_hash != envelope.get("content_hash"):
            return False, "CONTENT_CHECKSUM_MISMATCH"
        if not self.identity.verify_message(self._signable_bytes(envelope), sig, origin):
            return False, "INVALID_ED25519_SIGNATURE"
        return True, "VALID"

    def resolve_conflict_lww(self, env_a: Dict[str, Any], env_b: Dict[str, Any]) -> Dict[str, Any]:
        """
        Deterministic Last-Write-Wins (LWW) conflict resolution using Ed25519-signed timestamps.
        Invalidly signed envelopes are always rejected; ties break deterministically by `content_hash`.
        """
        ok_a, reason_a = self.verify_envelope(env_a)
        ok_b, reason_b = self.verify_envelope(env_b)
        if not ok_a and not ok_b:
            raise ValueError(f"Both conflicting memory envelopes failed verification ({reason_a}, {reason_b}).")
        if ok_a and not ok_b:
            return env_a
        if ok_b and not ok_a:
            return env_b

        key_a = (float(env_a["updated_at"]), str(env_a["content_hash"]))
        key_b = (float(env_b["updated_at"]), str(env_b["content_hash"]))
        return env_a if key_a >= key_b else env_b

    def replicate_write(
        self,
        content: str,
        *,
        record_id: Optional[str] = None,
        memory_type: MemoryType = MemoryType.SEMANTIC,
        visibility_policy: VisibilityPolicy = VisibilityPolicy.COLLECTIVE,
        updated_at: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Store locally and replicate across registered peer replicas.
        Requires `confirmations >= self.min_quorum` (default 3) to achieve `quorum_committed=True`.
        """
        if self.kill_switch_active:
            raise PermissionError("Distributed memory write blocked: owner kill switch is active.")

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
        )

        # Apply LWW if record already existed locally
        existing = self._signed_envelopes.get(rid)
        winner = self.resolve_conflict_lww(existing, envelope) if existing else envelope
        self._signed_envelopes[rid] = winner

        confirmed_nodes: List[str] = [self.identity.node_id]  # local store is confirmation #1
        for nid, handle in sorted(self._replicas.items(), key=lambda kv: kv[1].latency_ms):
            try:
                if handle.write_fn(dict(winner)):
                    confirmed_nodes.append(nid)
            except Exception:
                continue

        quorum_met = len(confirmed_nodes) >= self.min_quorum
        return {
            "record_id": rid,
            "content_hash": winner["content_hash"],
            "confirmations": len(confirmed_nodes),
            "required_quorum": self.min_quorum,
            "quorum_committed": quorum_met,
            "confirmed_nodes": confirmed_nodes,
            "envelope": winner,
        }

    def read_nearest(self, record_id: str) -> Optional[Dict[str, Any]]:
        """Read from the lowest-latency available replica (or local cache) with checksum & signature verification."""
        if self.kill_switch_active:
            return None

        # Sort candidates by latency (replicas sorted ascending, plus local fallback)
        for _nid, handle in sorted(self._replicas.items(), key=lambda kv: kv[1].latency_ms):
            try:
                candidate = handle.read_fn(record_id)
                if candidate is not None:
                    ok, _ = self.verify_envelope(candidate)
                    if ok:
                        return candidate
            except Exception:
                continue

        local_env = self._signed_envelopes.get(record_id)
        if local_env is not None:
            ok, _ = self.verify_envelope(local_env)
            if ok:
                return local_env
        return None

    def broadcast_guest_purge(self, origin_node_id: Optional[str] = None) -> Dict[str, Any]:
        """Broadcast guest-state deletion across all registered replicas during hard kill-switch shutdown."""
        target = origin_node_id or self.identity.node_id
        purged_replicas = 0
        removed_records = 0
        for handle in self._replicas.values():
            if handle.purge_fn is not None:
                try:
                    removed_records += int(handle.purge_fn(target))
                    purged_replicas += 1
                except Exception:
                    continue
        to_delete = [rid for rid, env in self._signed_envelopes.items() if env.get("origin_node_id") == target]
        for rid in to_delete:
            self._signed_envelopes.pop(rid, None)
        return {
            "purged_replicas": purged_replicas,
            "remote_records_removed": removed_records,
            "local_envelopes_removed": len(to_delete),
        }
