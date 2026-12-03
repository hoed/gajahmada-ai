"""
Phase 2 Automated Security Test Suite — Hybrid Bitcoin Wallet Identity Binding
(`wallet_adapter.py`, `identity_binding.py`, `/api/v2/bitcoin/identity/*`).
"""
from __future__ import annotations

import hashlib
import json
import httpx
import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.exceptions import (
    BitcoinDisabledError,
    BitcoinIntegrationError,
    BitcoinNetworkMismatchError,
)
from gajahmada_ai.bitcoin.identity_binding import BitcoinIdentityBindingService
from gajahmada_ai.bitcoin.models import BitcoinNetwork
from gajahmada_ai.bitcoin.node_monitor import BitcoinNodeMonitor
from gajahmada_ai.bitcoin.rpc_client import BitcoinRPCClient
from gajahmada_ai.bitcoin.wallet_adapter import (
    BitcoinWalletAdapter,
    classify_bitcoin_address,
    validate_address_for_network,
)

# Valid deterministic test addresses (Bech32 regtest / mainnet & legacy regtest P2PKH)
REGTEST_P2WPKH_1 = "bcrt1qw508d6qejxtdg4y5r3zarvary0c5xw7kygt080"
REGTEST_P2WPKH_2 = "bcrt1qrp33g0q5c5txsp9arysrx4k6zdkfs4nce4xj0gdcccefvpysxf3qzf4jry"
REGTEST_P2TR_1 = "bcrt1p5cyxnuxmeuwuvkwfem96lqzszd02n6xdcjrs20cac6yqjjwudpxqkedrcr"
REGTEST_LEGACY_1 = "mipcBbFg9gMiCh81Kj8tqqdgoZub1ZJRfn"
MAINNET_P2WPKH_1 = "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4"


def _deterministic_bip322_verifier(address: str, message: str, signature: str, scheme: str) -> bool:
    expected = "bip322:" + hashlib.sha256(f"{scheme}:{address}:{message}".encode("utf-8")).hexdigest()
    return signature == expected


def _sign_deterministic(address: str, message: str, scheme: str = "BIP322") -> str:
    return "bip322:" + hashlib.sha256(f"{scheme}:{address}:{message}".encode("utf-8")).hexdigest()


def _make_service(tmp_path, *, rate_limit: int = 10) -> BitcoinIdentityBindingService:
    cfg = BitcoinConfig(
        enabled=True,
        network=BitcoinNetwork.REGTEST,
        wallet_enabled=True,
        identity_enabled=True,
    )
    adapter = BitcoinWalletAdapter(cfg, proof_verifier=_deterministic_bip322_verifier)
    return BitcoinIdentityBindingService(
        cfg,
        adapter,
        db_path=str(tmp_path / "btc_id.db"),
        challenge_ttl_seconds=120,
        rate_limit_max_challenges=rate_limit,
    )


def test_address_classification_and_network_guard():
    t1, nets1 = classify_bitcoin_address(REGTEST_P2WPKH_1)
    assert t1 == "P2WPKH"
    assert BitcoinNetwork.REGTEST in nets1

    t2, nets2 = classify_bitcoin_address(REGTEST_P2TR_1)
    assert t2 == "P2TR"
    assert BitcoinNetwork.REGTEST in nets2

    assert validate_address_for_network(REGTEST_P2WPKH_1, BitcoinNetwork.REGTEST) == "P2WPKH"
    assert validate_address_for_network(MAINNET_P2WPKH_1, BitcoinNetwork.MAINNET) == "P2WPKH"

    # Mainnet address MUST fail on regtest
    with pytest.raises(BitcoinNetworkMismatchError):
        validate_address_for_network(MAINNET_P2WPKH_1, BitcoinNetwork.REGTEST)

    # Regtest address MUST fail on mainnet
    with pytest.raises(BitcoinNetworkMismatchError):
        validate_address_for_network(REGTEST_P2WPKH_1, BitcoinNetwork.MAINNET)


def test_valid_proof_replay_block_and_invalid_proof(tmp_path):
    svc = _make_service(tmp_path)
    ch = svc.create_challenge(node_id="ed25519-node-alpha", bitcoin_address=REGTEST_P2WPKH_1)
    sig = _sign_deterministic(REGTEST_P2WPKH_1, ch["challenge_message"])

    # Valid proof binds cleanly
    binding = svc.verify_and_bind(challenge_nonce=ch["challenge_nonce"], signature=sig)
    assert binding["status"] == "VERIFIED"
    assert binding["node_id"] == "ed25519-node-alpha"
    assert binding["bitcoin_address"] == REGTEST_P2WPKH_1
    assert binding["address_type"] == "P2WPKH"

    # Replay attempt with exact same nonce MUST fail
    with pytest.raises(BitcoinIntegrationError, match="REPLAY"):
        svc.verify_and_bind(challenge_nonce=ch["challenge_nonce"], signature=sig)

    # Invalid proof MUST fail
    ch2 = svc.create_challenge(node_id="ed25519-node-beta", bitcoin_address=REGTEST_P2TR_1)
    with pytest.raises(BitcoinIntegrationError, match="OWNERSHIP_PROOF_INVALID"):
        svc.verify_and_bind(challenge_nonce=ch2["challenge_nonce"], signature="bip322:forged_signature_00000000")
    assert svc.get_active_binding("ed25519-node-beta") is None


def test_expired_challenge_and_wrong_domain(tmp_path):
    svc = _make_service(tmp_path)
    t0 = 1_700_000_000.0
    ch = svc.create_challenge(
        node_id="ed25519-node-exp",
        bitcoin_address=REGTEST_P2WPKH_1,
        challenge_domain="node.gajahmada.id",
        now=t0,
    )
    sig = _sign_deterministic(REGTEST_P2WPKH_1, ch["challenge_message"])

    # Expired challenge rejected
    with pytest.raises(BitcoinIntegrationError, match="CHALLENGE_EXPIRED"):
        svc.verify_and_bind(challenge_nonce=ch["challenge_nonce"], signature=sig, now=t0 + 600.0)

    # Wrong domain rejected
    ch2 = svc.create_challenge(
        node_id="ed25519-node-dom",
        bitcoin_address=REGTEST_P2WPKH_1,
        challenge_domain="node.gajahmada.id",
        now=t0,
    )
    sig2 = _sign_deterministic(REGTEST_P2WPKH_1, ch2["challenge_message"])
    with pytest.raises(BitcoinIntegrationError, match="DOMAIN_MISMATCH"):
        svc.verify_and_bind(
            challenge_nonce=ch2["challenge_nonce"],
            signature=sig2,
            expected_domain="evil.phishing.example",
            now=t0 + 10.0,
        )


def test_multi_node_wallet_replacement_revocation_and_rate_limit(tmp_path):
    svc = _make_service(tmp_path, rate_limit=4)

    # One wallet binds to two independent Ed25519 nodes
    for nid in ("ed25519-node-1", "ed25519-node-2"):
        ch = svc.create_challenge(node_id=nid, bitcoin_address=REGTEST_P2WPKH_1)
        svc.verify_and_bind(
            challenge_nonce=ch["challenge_nonce"],
            signature=_sign_deterministic(REGTEST_P2WPKH_1, ch["challenge_message"]),
        )
    owned = svc.list_bindings(bitcoin_address=REGTEST_P2WPKH_1)
    assert {b["node_id"] for b in owned} == {"ed25519-node-1", "ed25519-node-2"}

    # Wallet replacement on node-1 -> old binding marked REPLACED, new binding VERIFIED
    ch_rep = svc.create_challenge(node_id="ed25519-node-1", bitcoin_address=REGTEST_P2WPKH_2)
    b_new = svc.verify_and_bind(
        challenge_nonce=ch_rep["challenge_nonce"],
        signature=_sign_deterministic(REGTEST_P2WPKH_2, ch_rep["challenge_message"]),
    )
    assert len(b_new["replaced_binding_ids"]) == 1
    active_1 = svc.get_active_binding("ed25519-node-1")
    assert active_1 is not None and active_1["bitcoin_address"] == REGTEST_P2WPKH_2

    all_1 = svc.list_bindings(node_id="ed25519-node-1", include_inactive=True)
    statuses = {b["bitcoin_address"]: b["status"] for b in all_1}
    assert statuses[REGTEST_P2WPKH_1] == "REPLACED"
    assert statuses[REGTEST_P2WPKH_2] == "VERIFIED"

    # Revocation
    rev = svc.revoke_binding(node_id="ed25519-node-1", reason="KEY_ROTATION")
    assert rev["status"] == "REVOKED"
    assert rev["revoked_count"] == 1
    assert svc.get_active_binding("ed25519-node-1") is None

    # Audit trail recorded
    events = [e["event_type"] for e in svc.list_audit_events(limit=20)]
    assert "BITCOIN_IDENTITY_BOUND" in events
    assert "BITCOIN_IDENTITY_REVOKED" in events

    # Rate limit enforced
    for _ in range(4):
        svc.create_challenge(node_id="ed25519-rl", bitcoin_address=REGTEST_P2TR_1)
    with pytest.raises(BitcoinIntegrationError, match="RATE_LIMITED"):
        svc.create_challenge(node_id="ed25519-rl", bitcoin_address=REGTEST_P2TR_1)


def test_legacy_p2pkh_bitcoin_core_rpc_verifymessage():
    cfg = BitcoinConfig(enabled=True, network=BitcoinNetwork.REGTEST, wallet_enabled=True)

    def _rpc_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body["method"] == "verifymessage":
            addr, sig, _msg = body["params"]
            ok = (addr == REGTEST_LEGACY_1) and (sig == "valid_legacy_base64_signature_xyz")
            return httpx.Response(200, json={"result": ok, "error": None, "id": "gm-1"})
        return httpx.Response(404, json={"result": None, "error": {"code": -32601, "message": "not found"}})

    rpc = BitcoinRPCClient(cfg, transport=httpx.MockTransport(_rpc_handler))
    adapter = BitcoinWalletAdapter(cfg, rpc_client=rpc)

    ok, reason = adapter.verify_ownership_proof(
        address=REGTEST_LEGACY_1,
        message="hello",
        signature="valid_legacy_base64_signature_xyz",
        proof_scheme="BITCOIN_SIGNED_MESSAGE",
    )
    assert ok is True
    assert reason == "VERIFIED_BY_BITCOIN_CORE_RPC"

    # P2WPKH must reject legacy BITCOIN_SIGNED_MESSAGE scheme
    bad_ok, bad_reason = adapter.verify_ownership_proof(
        address=REGTEST_P2WPKH_1,
        message="hello",
        signature="valid_legacy_base64_signature_xyz",
        proof_scheme="BITCOIN_SIGNED_MESSAGE",
    )
    assert bad_ok is False
    assert "not supported" in bad_reason.lower()


def test_identity_api_endpoints_and_rbac(monkeypatch, tmp_path):
    server.ensure_initialized()
    client = TestClient(server.app)
    rt = server.get_runtime_context()
    admin_key = rt["auth"].admin_api_key

    # Disabled default -> 503 fail-closed
    cfg_off = BitcoinConfig(enabled=False)
    mon_off = BitcoinNodeMonitor(cfg_off)
    wa_off = BitcoinWalletAdapter(cfg_off)
    svc_off = BitcoinIdentityBindingService(cfg_off, wa_off, db_path=str(tmp_path / "off.db"))
    monkeypatch.setattr(server, "bitcoin_monitor", mon_off)
    monkeypatch.setattr(server, "bitcoin_wallet_adapter", wa_off)
    monkeypatch.setattr(server, "bitcoin_identity_service", svc_off)

    assert client.get("/api/v2/bitcoin/wallet/status").status_code == 200
    assert (
        client.post(
            "/api/v2/bitcoin/identity/challenge",
            json={"bitcoin_address": REGTEST_P2WPKH_1},
        ).status_code
        == 503
    )

    # Enabled identity service
    svc_on = _make_service(tmp_path)
    mon_on = BitcoinNodeMonitor(svc_on.config)
    monkeypatch.setattr(server, "bitcoin_monitor", mon_on)
    monkeypatch.setattr(server, "bitcoin_wallet_adapter", svc_on.wallet_adapter)
    monkeypatch.setattr(server, "bitcoin_identity_service", svc_on)

    # Wrong network rejected with 400
    r_bad = client.post(
        "/api/v2/bitcoin/identity/challenge",
        json={"bitcoin_address": MAINNET_P2WPKH_1},
    )
    assert r_bad.status_code == 400

    # Valid challenge + verify
    r_ch = client.post(
        "/api/v2/bitcoin/identity/challenge",
        json={"bitcoin_address": REGTEST_P2WPKH_1, "proof_scheme": "BIP322"},
    )
    assert r_ch.status_code == 200
    ch = r_ch.json()
    sig = _sign_deterministic(REGTEST_P2WPKH_1, ch["challenge_message"])

    r_ver = client.post(
        "/api/v2/bitcoin/identity/verify",
        json={"challenge_nonce": ch["challenge_nonce"], "signature": sig},
    )
    assert r_ver.status_code == 200
    assert r_ver.json()["status"] == "VERIFIED"

    # Replay via API -> 409 Conflict
    r_rep = client.post(
        "/api/v2/bitcoin/identity/verify",
        json={"challenge_nonce": ch["challenge_nonce"], "signature": sig},
    )
    assert r_rep.status_code == 409

    # Bindings listing
    r_list = client.get("/api/v2/bitcoin/identity/bindings")
    assert r_list.status_code == 200
    assert r_list.json()["count"] == 1

    # Unauthorized revoke -> 401
    assert client.delete("/api/v2/bitcoin/identity/binding").status_code == 401

    # Authorized revoke -> 200
    r_del = client.delete(
        "/api/v2/bitcoin/identity/binding",
        headers={"X-API-Key": admin_key},
    )
    assert r_del.status_code == 200
    assert r_del.json()["status"] == "REVOKED"
