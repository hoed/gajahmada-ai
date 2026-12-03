"""
Phase 3 Automated Interoperability & Security Tests — Bitcoin-Aware GIP/2.0 Adapter
(`gajahmada_ai/bitcoin/gip_adapter.py`, `gajahmada_ai/network/discovery.py`).
"""
from __future__ import annotations

import hashlib
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.gip_adapter import BitcoinGIPAdapter
from gajahmada_ai.bitcoin.identity_binding import (
    BitcoinIdentityBindingService,
    sign_node_ownership_request,
)
from gajahmada_ai.bitcoin.models import BitcoinNetwork
from gajahmada_ai.bitcoin.wallet_adapter import BitcoinWalletAdapter
from gajahmada_ai.network.discovery import PeerDiscoveryRegistry, PeerTrustState
from gajahmada_ai.network.protocol import GIPMessage, GIPMessageType, GIPProtocolValidator
from gajahmada_ai.security.crypto import NodeIdentity

REGTEST_ADDR = "bcrt1qw508d6qejxtdg4y5r3zarvary0c5xw7kygt080"
MAINNET_ADDR = "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4"


def _verifier(address: str, message: str, signature: str, scheme: str) -> bool:
    expected = "bip322:" + hashlib.sha256(f"{scheme}:{address}:{message}".encode("utf-8")).hexdigest()
    return signature == expected


def _sign(address: str, message: str, scheme: str = "BIP322") -> str:
    return "bip322:" + hashlib.sha256(f"{scheme}:{address}:{message}".encode("utf-8")).hexdigest()


def test_legacy_and_bitcoin_aware_gip_interoperability(tmp_path):
    local_disc = PeerDiscoveryRegistry()
    validator = GIPProtocolValidator(NodeIdentity())
    cfg = BitcoinConfig(
        enabled=True,
        network=BitcoinNetwork.REGTEST,
        identity_enabled=True,
        anchoring_enabled=True,
        settlement_enabled=True,
    )
    wa = BitcoinWalletAdapter(cfg, proof_verifier=_verifier)
    id_svc = BitcoinIdentityBindingService(cfg, wa, db_path=str(tmp_path / "gip_btc.db"))
    adapter = BitcoinGIPAdapter(cfg, local_disc, validator, identity_service=id_svc)

    # 1. Legacy GIP/2.0 peer (no bitcoin_metadata) MUST be accepted seamlessly
    legacy_id = NodeIdentity()
    legacy_msg = GIPMessage(
        message_type=GIPMessageType.GIP_CAPABILITY,
        sender_node_id=legacy_id.node_id,
        payload={
            "endpoint": "http://127.0.0.1:8101",
            "node_name": "legacy-node",
            "capabilities": ["symbolic", "evidence", "memory"],
        },
    ).sign(legacy_id)

    res_legacy = adapter.process_peer_announcement(legacy_msg)
    assert res_legacy["accepted"] is True
    assert res_legacy["legacy_peer"] is True
    assert res_legacy["peer"]["trust_state"] == "PENDING"
    assert res_legacy["peer"]["bitcoin_metadata"] is None

    # 2. Bitcoin-aware GIP/2.0 peer with verified identity binding
    btc_peer_id = NodeIdentity(key_path=str(tmp_path / "btc_peer.pem"))
    ch = id_svc.create_challenge(
        node_id=btc_peer_id.node_id,
        node_ed25519_signature=sign_node_ownership_request(
            btc_peer_id, bitcoin_network="regtest", bitcoin_address=REGTEST_ADDR
        ),
        bitcoin_address=REGTEST_ADDR,
    )
    id_svc.verify_and_bind(
        challenge_nonce=ch["challenge_nonce"],
        signature=_sign(REGTEST_ADDR, ch["challenge_message"]),
    )

    btc_msg = adapter.build_capability_announcement(
        btc_peer_id,
        endpoint="http://127.0.0.1:8102",
        node_name="btc-hybrid-node",
        anchoring_ref={"anchor_id": "anc-001"},
    )
    res_btc = adapter.process_peer_announcement(btc_msg)
    assert res_btc["accepted"] is True
    assert res_btc["legacy_peer"] is False
    # Never auto-elevated to TRUSTED
    assert res_btc["peer"]["trust_state"] == "PENDING"
    assert res_btc["peer"]["bitcoin_metadata"]["wallet_identity_verified"] is True
    assert res_btc["peer"]["bitcoin_metadata"]["bitcoin_address"] == REGTEST_ADDR

    # Only returned by trusted_only=True after explicit operator trust promotion
    assert len(local_disc.find_bitcoin_peers(network="regtest", trusted_only=True)) == 0
    local_disc.set_trust_state(btc_peer_id.node_id, PeerTrustState.TRUSTED)
    found = local_disc.find_bitcoin_peers(
        network="regtest",
        require_verified_identity=True,
        require_anchoring=True,
        settlement_method="onchain_btc",
        trusted_only=True,
    )
    assert len(found) == 1
    assert found[0].node_id == btc_peer_id.node_id


def test_gip_adapter_rejects_invalid_sig_secrets_and_network_mismatch():
    disc = PeerDiscoveryRegistry()
    validator = GIPProtocolValidator(NodeIdentity())
    cfg = BitcoinConfig(enabled=True, network=BitcoinNetwork.REGTEST)
    adapter = BitcoinGIPAdapter(cfg, disc, validator)
    peer_id = NodeIdentity()

    # Invalid Ed25519 signature rejected
    bad_sig = GIPMessage(
        message_type=GIPMessageType.GIP_CAPABILITY,
        sender_node_id=peer_id.node_id,
        payload={"endpoint": "http://127.0.0.1:8103"},
        signature="forged_ed25519_sig",
    )
    assert adapter.process_peer_announcement(bad_sig)["accepted"] is False

    # Forbidden secret key inside bitcoin_metadata rejected
    secret_msg = GIPMessage(
        message_type=GIPMessageType.GIP_CAPABILITY,
        sender_node_id=peer_id.node_id,
        payload={
            "endpoint": "http://127.0.0.1:8103",
            "bitcoin_metadata": {"bitcoin_enabled": True, "bitcoin_network": "regtest", "rpc_password": "leak"},
        },
    ).sign(peer_id)
    res_sec = adapter.process_peer_announcement(secret_msg)
    assert res_sec["accepted"] is False
    assert "FORBIDDEN_SECRET_FIELDS" in res_sec["reason"]

    # Network mismatch (mainnet address claiming regtest) rejected
    mismatch_msg = GIPMessage(
        message_type=GIPMessageType.GIP_CAPABILITY,
        sender_node_id=peer_id.node_id,
        payload={
            "endpoint": "http://127.0.0.1:8103",
            "bitcoin_metadata": {
                "bitcoin_enabled": True,
                "bitcoin_network": "regtest",
                "bitcoin_address": MAINNET_ADDR,
            },
        },
    ).sign(peer_id)
    res_mm = adapter.process_peer_announcement(mismatch_msg)
    assert res_mm["accepted"] is False
    assert "INVALID_PEER_BITCOIN_ADDRESS" in res_mm["reason"]


def test_bitcoin_peers_api_endpoint(monkeypatch):
    server.ensure_initialized()
    client = TestClient(server.app)
    disc = PeerDiscoveryRegistry()
    disc.register_peer(
        node_id="peer-btc-1",
        endpoint="http://127.0.0.1:8201",
        trust_state=PeerTrustState.TRUSTED,
        bitcoin_metadata={
            "bitcoin_enabled": True,
            "bitcoin_network": "regtest",
            "wallet_identity_verified": True,
            "bitcoin_address": REGTEST_ADDR,
        },
    )
    monkeypatch.setattr(server, "peer_discovery", disc)

    r = client.get("/api/v2/bitcoin/peers?network=regtest&require_verified_identity=true&trusted_only=true")
    assert r.status_code == 200
    d = r.json()
    assert d["count"] == 1
    assert d["peers"][0]["node_id"] == "peer-btc-1"
