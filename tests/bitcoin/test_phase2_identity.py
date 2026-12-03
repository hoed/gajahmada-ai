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
from gajahmada_ai.bitcoin.identity_binding import (
    BitcoinIdentityBindingService,
    sign_node_ownership_request,
)
from gajahmada_ai.bitcoin.models import BitcoinNetwork
from gajahmada_ai.bitcoin.node_monitor import BitcoinNodeMonitor
from gajahmada_ai.bitcoin.rpc_client import BitcoinRPCClient
from gajahmada_ai.bitcoin.wallet_adapter import (
    BitcoinWalletAdapter,
    classify_bitcoin_address,
    validate_address_for_network,
)
from gajahmada_ai.security.crypto import NodeIdentity

# Valid deterministic test addresses (Bech32 regtest / mainnet & legacy regtest P2PKH)
REGTEST_P2WPKH_1 = "bcrt1qw508d6qejxtdg4y5r3zarvary0c5xw7kygt080"
REGTEST_P2WPKH_2 = "bcrt1p5cyxnuxmeuwuvkwfem96lqzszd02n6xdcjrs20cac6yqjjwudpxqkedrcr"
REGTEST_P2TR_1 = "bcrt1p5cyxnuxmeuwuvkwfem96lqzszd02n6xdcjrs20cac6yqjjwudpxqkedrcr"
REGTEST_LEGACY_1 = "mipcBbFg9gMiCh81Kj8tqqdgoZub1ZJRfn"
MAINNET_P2WPKH_1 = "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4"


def _deterministic_bip322_verifier(address: str, message: str, signature: str, scheme: str) -> bool:
    expected = "bip322:" + hashlib.sha256(f"{scheme}:{address}:{message}".encode("utf-8")).hexdigest()
    return signature == expected


def _sign_deterministic(address: str, message: str, scheme: str = "BIP322") -> str:
    return "bip322:" + hashlib.sha256(f"{scheme}:{address}:{message}".encode("utf-8")).hexdigest()


def _make_service(tmp_path, *, rate_limit: int = 10, local_identity=None) -> BitcoinIdentityBindingService:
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
        local_identity=local_identity or NodeIdentity(key_path=str(tmp_path / "svc_local.pem")),
        challenge_ttl_seconds=120,
        rate_limit_max_challenges=rate_limit,
    )


def _create_signed_challenge(
    svc: BitcoinIdentityBindingService,
    ident: NodeIdentity,
    address: str,
    *,
    proof_scheme: str = "BIP322",
    challenge_domain: str = "gajahmada.local",
    rebind: bool = False,
    now=None,
):
    node_sig = sign_node_ownership_request(
        ident,
        bitcoin_address=address,
        bitcoin_network=svc.config.network.value,
        proof_scheme=proof_scheme,
        challenge_domain=challenge_domain,
        rebind=rebind,
    )
    return svc.create_challenge(
        node_id=ident.node_id,
        bitcoin_address=address,
        proof_scheme=proof_scheme,
        challenge_domain=challenge_domain,
        node_ed25519_signature=node_sig,
        rebind=rebind,
        now=now,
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
    alpha = NodeIdentity(key_path=str(tmp_path / "alpha.pem"))
    beta = NodeIdentity(key_path=str(tmp_path / "beta.pem"))

    ch = _create_signed_challenge(svc, alpha, REGTEST_P2WPKH_1)
    sig = _sign_deterministic(REGTEST_P2WPKH_1, ch["challenge_message"])

    # Valid proof binds cleanly
    binding = svc.verify_and_bind(challenge_nonce=ch["challenge_nonce"], signature=sig)
    assert binding["status"] == "VERIFIED"
    assert binding["node_id"] == alpha.node_id
    assert binding["bitcoin_address"] == REGTEST_P2WPKH_1
    assert binding["address_type"] == "P2WPKH"

    # Replay attempt with exact same nonce MUST fail
    with pytest.raises(BitcoinIntegrationError, match="REPLAY"):
        svc.verify_and_bind(challenge_nonce=ch["challenge_nonce"], signature=sig)

    # Invalid proof MUST fail
    ch2 = _create_signed_challenge(svc, beta, REGTEST_P2TR_1)
    with pytest.raises(BitcoinIntegrationError, match="OWNERSHIP_PROOF_INVALID"):
        svc.verify_and_bind(challenge_nonce=ch2["challenge_nonce"], signature="bip322:forged_signature_00000000")
    assert svc.get_active_binding(beta.node_id) is None


def test_expired_challenge_and_wrong_domain(tmp_path):
    svc = _make_service(tmp_path)
    t0 = 1_700_000_000.0
    n_exp = NodeIdentity(key_path=str(tmp_path / "exp.pem"))
    n_dom = NodeIdentity(key_path=str(tmp_path / "dom.pem"))

    ch = _create_signed_challenge(
        svc,
        n_exp,
        REGTEST_P2WPKH_1,
        challenge_domain="node.gajahmada.id",
        now=t0,
    )
    sig = _sign_deterministic(REGTEST_P2WPKH_1, ch["challenge_message"])

    # Expired challenge rejected
    with pytest.raises(BitcoinIntegrationError, match="CHALLENGE_EXPIRED"):
        svc.verify_and_bind(challenge_nonce=ch["challenge_nonce"], signature=sig, now=t0 + 600.0)

    # Wrong domain rejected
    ch2 = _create_signed_challenge(
        svc,
        n_dom,
        REGTEST_P2WPKH_1,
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
    node1 = NodeIdentity(key_path=str(tmp_path / "node1.pem"))
    node2 = NodeIdentity(key_path=str(tmp_path / "node2.pem"))
    node_rl = NodeIdentity(key_path=str(tmp_path / "node_rl.pem"))

    # One wallet binds to two independent Ed25519 nodes
    for ident in (node1, node2):
        ch = _create_signed_challenge(svc, ident, REGTEST_P2WPKH_1)
        svc.verify_and_bind(
            challenge_nonce=ch["challenge_nonce"],
            signature=_sign_deterministic(REGTEST_P2WPKH_1, ch["challenge_message"]),
        )
    owned = svc.list_bindings(bitcoin_address=REGTEST_P2WPKH_1)
    assert {b["node_id"] for b in owned} == {node1.node_id, node2.node_id}

    # Silent replacement without rebind=True MUST fail (P0-1)
    with pytest.raises(BitcoinIntegrationError, match="EXISTING_BINDING_REQUIRES_EXPLICIT_REBIND"):
        _create_signed_challenge(svc, node1, REGTEST_P2WPKH_2, rebind=False)

    # Explicit authenticated wallet replacement on node1 -> old binding marked REPLACED, new VERIFIED
    ch_rep = _create_signed_challenge(svc, node1, REGTEST_P2WPKH_2, rebind=True)
    b_new = svc.verify_and_bind(
        challenge_nonce=ch_rep["challenge_nonce"],
        signature=_sign_deterministic(REGTEST_P2WPKH_2, ch_rep["challenge_message"]),
    )
    assert len(b_new["replaced_binding_ids"]) == 1
    active_1 = svc.get_active_binding(node1.node_id)
    assert active_1 is not None and active_1["bitcoin_address"] == REGTEST_P2WPKH_2

    all_1 = svc.list_bindings(node_id=node1.node_id, include_inactive=True)
    statuses = {b["bitcoin_address"]: b["status"] for b in all_1}
    assert statuses[REGTEST_P2WPKH_1] == "REPLACED"
    assert statuses[REGTEST_P2WPKH_2] == "VERIFIED"

    # Revocation
    rev = svc.revoke_binding(node_id=node1.node_id, reason="KEY_ROTATION")
    assert rev["status"] == "REVOKED"
    assert rev["revoked_count"] == 1
    assert svc.get_active_binding(node1.node_id) is None

    # Audit trail recorded
    events = [e["event_type"] for e in svc.list_audit_events(limit=20)]
    assert "BITCOIN_IDENTITY_BOUND" in events
    assert "BITCOIN_IDENTITY_REVOKED" in events

    # Rate limit enforced
    for _ in range(4):
        _create_signed_challenge(svc, node_rl, REGTEST_P2TR_1)
    with pytest.raises(BitcoinIntegrationError, match="RATE_LIMITED"):
        _create_signed_challenge(svc, node_rl, REGTEST_P2TR_1)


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
    node_ident = rt["identity"]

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
            json={
                "node_id": node_ident.node_id,
                "bitcoin_address": REGTEST_P2WPKH_1,
                "node_ed25519_signature": "A" * 86,
            },
        ).status_code
        == 503
    )

    # Enabled identity service (bound to server's own Ed25519 node identity)
    svc_on = _make_service(tmp_path, local_identity=node_ident)
    mon_on = BitcoinNodeMonitor(svc_on.config)
    monkeypatch.setattr(server, "bitcoin_monitor", mon_on)
    monkeypatch.setattr(server, "bitcoin_wallet_adapter", svc_on.wallet_adapter)
    monkeypatch.setattr(server, "bitcoin_identity_service", svc_on)

    # Wrong network rejected with 400
    bad_node_sig = sign_node_ownership_request(
        node_ident,
        bitcoin_address=MAINNET_P2WPKH_1,
        bitcoin_network="regtest",
        proof_scheme="BIP322",
        challenge_domain="gajahmada.local",
    )
    r_bad = client.post(
        "/api/v2/bitcoin/identity/challenge",
        json={
            "node_id": node_ident.node_id,
            "bitcoin_address": MAINNET_P2WPKH_1,
            "node_ed25519_signature": bad_node_sig,
        },
    )
    assert r_bad.status_code == 400

    # Valid Layer-A Ed25519 signed challenge + Layer-B Bitcoin proof verify
    valid_node_sig = sign_node_ownership_request(
        node_ident,
        bitcoin_address=REGTEST_P2WPKH_1,
        bitcoin_network="regtest",
        proof_scheme="BIP322",
        challenge_domain="gajahmada.local",
    )
    r_ch = client.post(
        "/api/v2/bitcoin/identity/challenge",
        json={
            "node_id": node_ident.node_id,
            "bitcoin_address": REGTEST_P2WPKH_1,
            "proof_scheme": "BIP322",
            "node_ed25519_signature": valid_node_sig,
        },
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
