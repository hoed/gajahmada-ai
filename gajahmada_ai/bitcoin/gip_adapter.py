"""
Bitcoin-Aware GIP/2.0 Peer Capability & Interoperability Adapter (Phase 3).

Preserves GIP/2.0 as the primary node-to-node communication protocol and Ed25519
as the authoritative node identity. Adds optional, sanitized Bitcoin metadata
to `GIP-CAPABILITY` / `GIP-DISCOVERY` announcements while remaining 100%
backward-compatible with legacy GIP/2.0 peers that do not use Bitcoin.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.exceptions import BitcoinNetworkMismatchError
from gajahmada_ai.bitcoin.identity_binding import BitcoinIdentityBindingService
from gajahmada_ai.bitcoin.models import BitcoinNetwork
from gajahmada_ai.bitcoin.node_monitor import BitcoinNodeMonitor
from gajahmada_ai.bitcoin.wallet_adapter import validate_address_for_network
from gajahmada_ai.network.discovery import PeerDescriptor, PeerDiscoveryRegistry, PeerTrustState
from gajahmada_ai.network.protocol import GIPMessage, GIPMessageType, GIPProtocolValidator
from gajahmada_ai.security.crypto import NodeIdentity

_FORBIDDEN_METADATA_KEYS = frozenset({
    "rpc_password", "rpc_user", "rpc_cookie", "rpc_url", "private_key", "seed_phrase", "mnemonic", "xprv", "tprv"
})


class BitcoinGIPAdapter:
    """Builds and validates optional Bitcoin-aware GIP/2.0 peer announcements."""

    def __init__(
        self,
        config: BitcoinConfig,
        discovery: PeerDiscoveryRegistry,
        validator: GIPProtocolValidator,
        monitor: Optional[BitcoinNodeMonitor] = None,
        identity_service: Optional[BitcoinIdentityBindingService] = None,
    ):
        self.config = config
        self.discovery = discovery
        self.validator = validator
        self.monitor = monitor
        self.identity_service = identity_service

    def build_local_peer_metadata(self, node_id: str) -> Dict[str, Any]:
        """Build public-safe optional Bitcoin capability metadata for this node."""
        if not self.config.enabled:
            return {
                "bitcoin_enabled": False,
                "bitcoin_network": None,
                "bitcoin_node_available": False,
                "wallet_identity_verified": False,
                "bitcoin_address": None,
                "address_type": None,
                "service_capabilities": [],
                "supported_settlement_methods": [],
                "anchoring_capable": False,
                "operator_policy": {"mainnet_financial_enabled": False, "non_custodial": True},
            }

        health = self.monitor.check_health() if self.monitor is not None else None
        binding = self.identity_service.get_active_binding(node_id) if self.identity_service is not None else None

        caps: List[str] = ["bitcoin:status"]
        if self.config.identity_enabled:
            caps.append("bitcoin:identity")
        if self.config.anchoring_enabled:
            caps.append("bitcoin:anchoring")
        if self.config.settlement_enabled:
            caps.append("bitcoin:settlement")

        settlement_methods = ["onchain_btc"] if self.config.settlement_enabled else []

        return {
            "bitcoin_enabled": True,
            "bitcoin_network": self.config.network.value,
            "bitcoin_node_available": bool(health and health.connected and health.network_matches),
            "wallet_identity_verified": bool(binding and binding.get("status") == "VERIFIED"),
            "bitcoin_address": binding.get("bitcoin_address") if binding else None,
            "address_type": binding.get("address_type") if binding else None,
            "service_capabilities": caps,
            "supported_settlement_methods": settlement_methods,
            "anchoring_capable": bool(self.config.anchoring_enabled),
            "operator_policy": {
                "mainnet_financial_enabled": bool(self.config.allow_mainnet_financial),
                "non_custodial": True,
            },
        }

    def build_capability_announcement(
        self,
        identity: NodeIdentity,
        *,
        endpoint: str,
        node_name: str = "gajahmada-node",
        base_capabilities: Optional[List[str]] = None,
        settlement_ref: Optional[Dict[str, Any]] = None,
        anchoring_ref: Optional[Dict[str, Any]] = None,
    ) -> GIPMessage:
        """Create an Ed25519-signed GIP/2.0 capability message with optional Bitcoin metadata."""
        btc_meta = self.build_local_peer_metadata(identity.node_id)
        caps = list(base_capabilities or ["symbolic", "evidence", "memory"])
        for c in btc_meta.get("service_capabilities", []):
            if c not in caps:
                caps.append(c)

        payload: Dict[str, Any] = {
            "endpoint": endpoint.strip().rstrip("/"),
            "node_name": node_name,
            "capabilities": caps,
            "bitcoin_metadata": btc_meta,
        }
        if settlement_ref is not None:
            payload["settlement_ref"] = settlement_ref
        if anchoring_ref is not None:
            payload["anchoring_ref"] = anchoring_ref

        msg = GIPMessage(
            message_type=GIPMessageType.GIP_CAPABILITY,
            sender_node_id=identity.node_id,
            payload=payload,
        )
        return msg.sign(identity)

    @staticmethod
    def validate_peer_bitcoin_metadata(meta: Any) -> Tuple[bool, str]:
        """Validate optional peer Bitcoin metadata without leaking secrets or trusting self-labels blindly."""
        if meta is None:
            return True, "LEGACY_PEER_NO_BITCOIN_METADATA"
        if not isinstance(meta, dict):
            return False, "INVALID_BITCOIN_METADATA_TYPE"

        lower_keys = {str(k).lower() for k in meta.keys()}
        forbidden = lower_keys & _FORBIDDEN_METADATA_KEYS
        if forbidden:
            return False, f"FORBIDDEN_SECRET_FIELDS_IN_PEER_METADATA:{sorted(forbidden)}"

        if not meta.get("bitcoin_enabled"):
            return True, "BITCOIN_DISABLED_PEER"

        raw_net = str(meta.get("bitcoin_network") or "").strip()
        try:
            net = BitcoinNetwork.from_rpc_chain(raw_net)
        except ValueError:
            return False, f"INVALID_PEER_BITCOIN_NETWORK:{raw_net}"

        addr = meta.get("bitcoin_address")
        if addr:
            try:
                validate_address_for_network(str(addr), net)
            except (ValueError, BitcoinNetworkMismatchError) as exc:
                return False, f"INVALID_PEER_BITCOIN_ADDRESS:{exc}"

        return True, "VALID_BITCOIN_PEER_METADATA"

    def process_peer_announcement(self, message: GIPMessage) -> Dict[str, Any]:
        """
        Verify Ed25519 GIP/2.0 signature and register/update peer (legacy or Bitcoin-aware).

        Security invariants:
        - Invalid Ed25519 signature or replayed nonce is rejected.
        - Never elevates peer trust to TRUSTED merely because Bitcoin metadata is present.
        - Legacy peers without `bitcoin_metadata` are accepted with full compatibility.
        """
        valid_sig, sig_reason = self.validator.validate(message)
        if not valid_sig:
            return {"accepted": False, "reason": sig_reason}

        if message.message_type not in (GIPMessageType.GIP_CAPABILITY, GIPMessageType.GIP_DISCOVERY):
            return {"accepted": False, "reason": f"UNSUPPORTED_MESSAGE_TYPE:{message.message_type}"}

        payload = message.payload or {}
        endpoint = str(payload.get("endpoint") or "").strip()
        if not endpoint:
            return {"accepted": False, "reason": "MISSING_PEER_ENDPOINT"}

        btc_meta = payload.get("bitcoin_metadata")
        ok_meta, meta_reason = self.validate_peer_bitcoin_metadata(btc_meta)
        if not ok_meta:
            return {"accepted": False, "reason": meta_reason}

        node_name = str(payload.get("node_name") or "gajahmada-peer")
        capabilities = list(payload.get("capabilities") or ["symbolic", "evidence", "memory"])

        try:
            desc: PeerDescriptor = self.discovery.register_peer(
                node_id=message.sender_node_id,
                endpoint=endpoint,
                node_name=node_name,
                capabilities=capabilities,
                trust_state=PeerTrustState.PENDING,
                bitcoin_metadata=btc_meta,
            )
        except PermissionError as exc:
            return {"accepted": False, "reason": str(exc)}

        return {
            "accepted": True,
            "reason": meta_reason,
            "peer": desc.to_dict(),
            "legacy_peer": btc_meta is None,
        }
