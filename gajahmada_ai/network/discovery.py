from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Dict, List, Optional, Set


class PeerTrustState(str, Enum):
    """Explicit peer trust lifecycle (P1 Remediation): Ed25519 signature != network trust."""
    UNKNOWN = "UNKNOWN"
    PENDING = "PENDING"
    AUTHENTICATED = "AUTHENTICATED"
    TRUSTED = "TRUSTED"
    REVOKED = "REVOKED"


@dataclass
class PeerDescriptor:
    node_id: str
    endpoint: str
    node_name: str = "gajahmada-peer"
    capabilities: List[str] = field(default_factory=lambda: ["symbolic", "evidence", "memory"])
    reputation_advisory: float = 0.75  # Advisory metadata only, never treated as truth guarantee
    trust_state: PeerTrustState = PeerTrustState.PENDING
    last_seen: float = field(default_factory=time.time)
    remote_verified_alive: bool = False
    last_verified_contact: Optional[float] = None
    last_verification_error: Optional[str] = None
    revoked: bool = False
    bitcoin_metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "endpoint": self.endpoint,
            "node_name": self.node_name,
            "capabilities": self.capabilities,
            "reputation_advisory": round(self.reputation_advisory, 3),
            "trust_state": self.trust_state.value if isinstance(self.trust_state, PeerTrustState) else str(self.trust_state),
            "last_seen": self.last_seen,
            "remote_verified_alive": self.remote_verified_alive,
            "last_verified_contact": self.last_verified_contact,
            "last_verification_error": self.last_verification_error,
            "revoked": self.revoked,
            "bitcoin_metadata": self.bitcoin_metadata,
        }


class PeerDiscoveryRegistry:
    """
    Layer 2 & Layer 7 Peer Discovery, Trust State Machine, and Capability Registry.
    Enforces: UNKNOWN -> PENDING -> AUTHENTICATED -> TRUSTED -> REVOKED.
    """

    def __init__(self):
        self._peers_by_id: Dict[str, PeerDescriptor] = {}
        self._revoked_ids: Set[str] = set()

    def register_peer(
        self,
        node_id: str,
        endpoint: str,
        node_name: str = "gajahmada-peer",
        capabilities: Optional[List[str]] = None,
        trust_state: PeerTrustState = PeerTrustState.PENDING,
        bitcoin_metadata: Optional[Dict[str, Any]] = None,
    ) -> PeerDescriptor:
        if node_id in self._revoked_ids:
            raise PermissionError(f"Cannot register revoked peer node_id '{node_id[:12]}...'")
        existing = self._peers_by_id.get(node_id)
        # Do not silently elevate an existing PENDING peer unless explicitly requested as TRUSTED
        effective_trust = existing.trust_state if (existing and trust_state == PeerTrustState.PENDING) else trust_state
        effective_btc = bitcoin_metadata if bitcoin_metadata is not None else (existing.bitcoin_metadata if existing else None)
        desc = PeerDescriptor(
            node_id=node_id,
            endpoint=endpoint.strip().rstrip("/"),
            node_name=node_name,
            capabilities=capabilities or ["symbolic", "evidence", "memory"],
            trust_state=effective_trust,
            last_seen=time.time(),
            revoked=False,
            bitcoin_metadata=effective_btc,
        )
        self._peers_by_id[node_id] = desc
        return desc

    def set_trust_state(self, node_id: str, state: PeerTrustState) -> PeerDescriptor:
        if node_id not in self._peers_by_id:
            raise KeyError(f"Peer '{node_id[:12]}...' not found in discovery registry.")
        if state == PeerTrustState.REVOKED:
            self.revoke_peer(node_id)
        else:
            self._peers_by_id[node_id].trust_state = state
            self._peers_by_id[node_id].revoked = False
        return self._peers_by_id[node_id]

    def get_trust_state(self, node_id: str) -> PeerTrustState:
        if node_id in self._revoked_ids:
            return PeerTrustState.REVOKED
        peer = self._peers_by_id.get(node_id)
        return peer.trust_state if peer else PeerTrustState.UNKNOWN

    def is_trusted(self, node_id: str) -> bool:
        return self.get_trust_state(node_id) == PeerTrustState.TRUSTED

    def revoke_peer(self, node_id: str):
        self._revoked_ids.add(node_id)
        if node_id in self._peers_by_id:
            self._peers_by_id[node_id].revoked = True
            self._peers_by_id[node_id].trust_state = PeerTrustState.REVOKED
            self._peers_by_id[node_id].remote_verified_alive = False

    def mark_verified_contact(self, node_id: str, *, alive: bool = True, error: Optional[str] = None) -> None:
        """
        Update remote availability strictly from observed GIP/2.0 network contact.
        Never infer remote availability merely from local peer registration.
        """
        peer = self._peers_by_id.get(node_id)
        if peer is None or peer.revoked:
            return
        now = round(time.time(), 4)
        peer.remote_verified_alive = bool(alive)
        if alive:
            peer.last_verified_contact = now
            peer.last_seen = now
            peer.last_verification_error = None
        else:
            peer.last_verification_error = (error or "UNREACHABLE")[:160]

    def verified_live_peers(self) -> List[Dict[str, Any]]:
        return [
            p.to_dict()
            for p in self._peers_by_id.values()
            if not p.revoked and p.trust_state == PeerTrustState.TRUSTED and p.remote_verified_alive
        ]

    def verified_live_peers_count(self) -> int:
        return sum(
            1
            for p in self._peers_by_id.values()
            if not p.revoked and p.trust_state == PeerTrustState.TRUSTED and p.remote_verified_alive
        )

    def find_peers_with_capability(self, capability: str) -> List[PeerDescriptor]:
        return [
            p for p in self._peers_by_id.values()
            if not p.revoked and p.trust_state == PeerTrustState.TRUSTED and capability in p.capabilities
        ]

    def find_bitcoin_peers(
        self,
        *,
        network: Optional[str] = None,
        require_verified_identity: bool = False,
        require_anchoring: bool = False,
        settlement_method: Optional[str] = None,
        trusted_only: bool = True,
    ) -> List[PeerDescriptor]:
        """Filter peers advertising valid optional Bitcoin capabilities."""
        out: List[PeerDescriptor] = []
        for p in self._peers_by_id.values():
            if p.revoked:
                continue
            if trusted_only and p.trust_state != PeerTrustState.TRUSTED:
                continue
            bm = p.bitcoin_metadata
            if not isinstance(bm, dict) or not bm.get("bitcoin_enabled"):
                continue
            if network and str(bm.get("bitcoin_network", "")).lower() != network.lower():
                continue
            if require_verified_identity and not bm.get("wallet_identity_verified"):
                continue
            if require_anchoring and not bm.get("anchoring_capable"):
                continue
            if settlement_method and settlement_method not in (bm.get("supported_settlement_methods") or []):
                continue
            out.append(p)
        return out

    def list_active_peers(self) -> List[Dict[str, Any]]:
        return [p.to_dict() for p in self._peers_by_id.values() if not p.revoked]
