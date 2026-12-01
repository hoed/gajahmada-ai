"""Comprehensive automated tests for GIP-ID 1.0 (MetaMask / SIWE / EIP-712 / ERC-1271 / Multi-Node)."""
from __future__ import annotations

import secrets
import time
import ecdsa
from fastapi.testclient import TestClient
import pytest

from gajahmada_ai.api import server
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.eip_crypto import (
    _pubkey_to_eth_address,
    eip712_digest,
    sign_digest_secp256k1,
    sign_personal_message,
)
from gajahmada_ai.security.gip_id import GIPIDRole, GajahMadaIdentityRegistry


def _make_wallet():
    sk = ecdsa.SigningKey.generate(curve=ecdsa.SECP256k1)
    sk_hex = "0x" + sk.to_string().hex()
    addr = _pubkey_to_eth_address(sk.verifying_key)
    return addr, sk_hex


def _build_siwe(addr: str, nonce: str, *, domain: str = "gajahmada.local", uri: str = "https://gajahmada.local", chain_id: int = 137, exp: str | None = None) -> str:
    lines = [
        f"{domain} wants you to sign in with your Ethereum account:",
        addr,
        "",
        "Authenticate GajahMada Node",
        "",
        f"URI: {uri}",
        "Version: 1",
        f"Chain ID: {chain_id}",
        f"Nonce: {nonce}",
        "Issued At: 2026-12-01T00:00:00Z",
    ]
    if exp:
        lines.append(f"Expiration Time: {exp}")
    return "\n".join(lines)


def test_valid_siwe_eip712_and_replay_expiration_wrong_domain_chain(tmp_path):
    reg = GajahMadaIdentityRegistry(db_path=str(tmp_path / "gip.db"))
    addr, sk_hex = _make_wallet()

    # 1. Valid SIWE auth
    n1 = reg.generate_nonce(ttl_seconds=120)["nonce"]
    msg1 = _build_siwe(addr, n1)
    sig1 = sign_personal_message(msg1, sk_hex)
    auth = reg.authenticate_siwe(
        msg1, sig1, expected_domain="gajahmada.local", expected_uri="https://gajahmada.local", expected_chain_id=137
    )
    assert auth["authenticated"] is True
    assert auth["wallet_address"] == addr
    assert reg.validate_session(auth["session_token"]) is not None

    # 2. Replayed nonce MUST fail
    with pytest.raises(PermissionError, match="NONCE_ALREADY_USED"):
        reg.authenticate_siwe(msg1, sig1, expected_domain="gajahmada.local", expected_chain_id=137)

    # 3. Invalid signature MUST fail
    n2 = reg.generate_nonce()["nonce"]
    msg2 = _build_siwe(addr, n2)
    _, other_sk = _make_wallet()
    bad_sig = sign_personal_message(msg2, other_sk)
    with pytest.raises(PermissionError, match="INVALID_WALLET_SIGNATURE"):
        reg.authenticate_siwe(msg2, bad_sig)

    # 4. Expired nonce MUST fail
    n3 = reg.generate_nonce(ttl_seconds=30)["nonce"]
    msg3 = _build_siwe(addr, n3)
    sig3 = sign_personal_message(msg3, sk_hex)
    with pytest.raises(PermissionError, match="NONCE_EXPIRED"):
        reg.authenticate_siwe(msg3, sig3, now_ts=time.time() + 1000)

    # 5. Wrong domain & wrong chain ID MUST fail
    n4 = reg.generate_nonce()["nonce"]
    msg4 = _build_siwe(addr, n4, domain="evil.example", chain_id=1)
    sig4 = sign_personal_message(msg4, sk_hex)
    with pytest.raises(PermissionError, match="SIWE_DOMAIN_MISMATCH"):
        reg.authenticate_siwe(msg4, sig4, expected_domain="gajahmada.local")
    with pytest.raises(PermissionError, match="SIWE_CHAIN_ID_MISMATCH"):
        reg.authenticate_siwe(msg4, sig4, expected_chain_id=137)

    # 6. EIP-712 eth_signTypedData_v4
    n5 = reg.generate_nonce()["nonce"]
    typed = {
        "domain": {"name": "GajahMada GIP-ID", "version": "1", "chainId": 137},
        "primaryType": "NodeAuth",
        "types": {
            "NodeAuth": [
                {"name": "wallet", "type": "address"},
                {"name": "nonce", "type": "string"},
                {"name": "action", "type": "string"},
            ]
        },
        "message": {"wallet": addr, "nonce": n5, "action": "REGISTER_NODE"},
    }
    sig_712 = sign_digest_secp256k1(eip712_digest(typed), sk_hex)
    res_712 = reg.authenticate_typed_data(typed, sig_712, expected_chain_id=137)
    assert res_712["auth_scheme"] == "EIP-712"


def test_erc1271_contract_wallet_verification(tmp_path):
    reg = GajahMadaIdentityRegistry(db_path=str(tmp_path / "erc1271.db"))
    contract_addr = "0x1111111111111111111111111111111111111111"
    n = reg.generate_nonce()["nonce"]
    msg = _build_siwe(contract_addr, n)
    res = reg.authenticate_siwe(
        msg,
        "0x" + "ab" * 65,
        erc1271_verifier=lambda addr, digest, sig: addr == contract_addr,
    )
    assert res["authenticated"] is True
    assert res["auth_scheme"] == "ERC-1271"


def test_multi_node_ownership_rotation_revocation_transfer_and_compromise(tmp_path):
    reg = GajahMadaIdentityRegistry(db_path=str(tmp_path / "nodes.db"))
    wallet_a, _ = _make_wallet()
    wallet_b, _ = _make_wallet()
    wallet_recovery, _ = _make_wallet()

    # Unauthorized registration (different authenticated wallet) MUST fail
    with pytest.raises(PermissionError, match="UNAUTHORIZED_NODE_REGISTRATION"):
        reg.register_node(
            owner_wallet_address=wallet_a,
            node_id="node-a1",
            node_public_key="ed25519-pub-1",
            authenticated_wallet=wallet_b,
        )

    # Self-assigning NETWORK_ADMIN MUST fail (least privilege)
    with pytest.raises(PermissionError, match="LEAST_PRIVILEGE_VIOLATION"):
        reg.register_node(
            owner_wallet_address=wallet_a,
            node_id="node-admin",
            node_public_key="ed25519-pub-admin",
            authenticated_wallet=wallet_a,
            node_role=GIPIDRole.NETWORK_ADMIN,
        )

    # Wallet A owns Node A1, A2, A3 with independent keys
    for i in (1, 2, 3):
        ident = NodeIdentity(key_path=str(tmp_path / f"node_{i}.pem"))
        ident.load_or_create()
        reg.register_node(
            owner_wallet_address=wallet_a,
            node_id=f"node-a{i}",
            node_public_key=ident.node_id,
            authenticated_wallet=wallet_a,
            multisig_signers=[wallet_a, wallet_b],
            multisig_threshold=2 if i == 1 else 1,
        )
    assert len(reg.list_nodes_by_wallet(wallet_a)) == 3

    # Key rotation on node-a2
    rotated = reg.rotate_node_key("node-a2", "new-ed25519-pub-a2", wallet_a)
    assert rotated["node_public_key"] == "new-ed25519-pub-a2"

    # Revoke node-a3 -> A1 & A2 remain active
    rev = reg.revoke_node("node-a3", "Decommissioned", wallet_a)
    assert rev["authorization_status"] == "REVOKED"
    assert reg.get_node("node-a2")["authorization_status"] == "ACTIVE"

    # Multi-sig ownership transfer on node-a1 requires 2 approvals
    with pytest.raises(PermissionError, match="MULTISIG_REQUIRED"):
        reg.transfer_node_ownership("node-a1", wallet_b, wallet_a, approver_wallets=[wallet_a])
    transferred = reg.transfer_node_ownership("node-a1", wallet_b, wallet_a, approver_wallets=[wallet_a, wallet_b])
    assert transferred["owner_wallet_address"] == wallet_b

    # Wallet compromise recovery on remaining nodes of wallet_a
    comp = reg.handle_wallet_compromise(wallet_a, recovery_wallet=wallet_recovery, approver_wallets=[wallet_a])
    assert "node-a2" in comp["affected_nodes"]
    assert reg.get_node("node-a2")["owner_wallet_address"] == wallet_recovery


def test_unauthorized_model_provisioning_and_api_endpoints(tmp_path):
    from gajahmada_ai.neural.distributed_registry import DistributedModelDescriptor, DistributedModelRegistry

    reg = GajahMadaIdentityRegistry(db_path=str(tmp_path / "prov.db"))
    dreg = DistributedModelRegistry(storage_path=str(tmp_path / "dreg.json"))
    wallet_a, sk_a = _make_wallet()
    ident = NodeIdentity(key_path=str(tmp_path / "node_prov.pem"))
    ident.load_or_create()

    reg.register_node(
        owner_wallet_address=wallet_a,
        node_id="node-prov-1",
        node_public_key=ident.node_id,
        authenticated_wallet=wallet_a,
        require_owner_approval=True,
    )
    desc = DistributedModelDescriptor(
        model_id="gnnm-prov",
        model_name="GNNM Prov",
        version="1.0.0",
        architecture="GNNM",
        parameter_count=984000,
        tokenizer_hash="a" * 32,
        model_weight_hash="b" * 32,
        supported_languages=["id"],
        supported_capabilities=["chat"],
        context_length=256,
        inference_endpoint="http://127.0.0.1:8000",
        hardware_requirements={"min_ram_gb": 0.1, "min_cpu_cores": 1},
        node_identity=ident.node_id,
        readiness_status="EXPERIMENTAL_TINY",
    )
    dreg.advertise_model(desc, signer_identity=ident)

    # Auth alone without owner_approved=True MUST fail
    with pytest.raises(PermissionError, match="OWNER_APPROVAL_REQUIRED"):
        reg.provision_model_for_node(
            node_id="node-prov-1",
            actor_wallet=wallet_a,
            distributed_registry=dreg,
            descriptor=desc,
            checkpoint_dir=str(tmp_path / "missing"),
            owner_approved=False,
        )

    # HTTP API smoke test
    server.ensure_initialized()
    client = TestClient(server.app)
    nonce = client.get("/api/v2/gip-id/nonce").json()["nonce"]
    msg = _build_siwe(wallet_a, nonce)
    sig = sign_personal_message(msg, sk_a)
    v = client.post("/api/v2/gip-id/verify", json={"message": msg, "signature": sig})
    assert v.status_code == 200
    tok = v.json()["session_token"]
    nodes = client.get("/api/v2/gip-id/nodes", headers={"X-GIP-ID-Session": tok})
    assert nodes.status_code == 200 and nodes.json()["count"] == 0
