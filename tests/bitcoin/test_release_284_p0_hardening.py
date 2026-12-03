"""
Release 2.8.4 P0 Security & Federated Learning Hardening Test Suite.

Tests REAL production cryptographic verification (zero mock verifiers!):
- P0-1: Two-layer Ed25519 Node Ownership + explicit authorized rebind
- P0-2: Real production BIP-322 Simple verification for P2WPKH (ECDSA) & P2TR (BIP-340 Schnorr)
- P0-3: Atomic SQLite WAL nonce consumption (`CREATED -> PROCESSING -> CONSUMED | FAILED | EXPIRED`) + concurrency
- P0-4: Persistent FL across restarts, real checkpoint weight updates, Ed25519-signed operator approval, & rollback
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.bitcoin.bip322 import (
    _G,
    _N,
    _P,
    _encode_varint,
    _point_mul,
    _tagged_hash,
    bip322_p2tr_sighash,
    bip322_p2wpkh_sighash,
    encode_segwit_address,
    hash160,
    verify_bip322_simple,
)
from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.exceptions import BitcoinIntegrationError
from gajahmada_ai.bitcoin.identity_binding import (
    BitcoinIdentityBindingService,
    sign_node_ownership_request,
)
from gajahmada_ai.bitcoin.models import BitcoinNetwork
from gajahmada_ai.bitcoin.node_monitor import BitcoinNodeMonitor
from gajahmada_ai.bitcoin.wallet_adapter import BitcoinWalletAdapter
from gajahmada_ai.learning.federated import (
    FederatedLearningCoordinator,
    FederatedParticipantUpdate,
    FederatedRoundConfig,
    sign_operator_approval,
)
from gajahmada_ai.security.crypto import NodeIdentity


# ── Test-Only BIP-322 Real Cryptographic Signers (Separated from Production) ──

def _encode_der_int(val: int) -> bytes:
    b = val.to_bytes((val.bit_length() + 7) // 8 or 1, "big")
    if b[0] & 0x80:
        b = b"\x00" + b
    return b"\x02" + bytes([len(b)]) + b


def _test_p2wpkh_keypair(privkey_int: int, hrp: str = "bcrt") -> tuple[int, bytes, str]:
    pt = _point_mul(privkey_int, _G)
    assert pt is not None
    prefix = b"\x02" if (pt[1] % 2 == 0) else b"\x03"
    pub33 = prefix + pt[0].to_bytes(32, "big")
    addr = encode_segwit_address(hrp, 0, hash160(pub33))
    return privkey_int, pub33, addr


def _test_sign_bip322_p2wpkh(privkey_int: int, pub33: bytes, message: str) -> str:
    witprog20 = hash160(pub33)
    sighash = bip322_p2wpkh_sighash(message, witprog20)
    z = int.from_bytes(sighash, "big")
    # Deterministic RFC-like nonce for repeatable test vectors
    k = (int.from_bytes(hashlib.sha256(privkey_int.to_bytes(32, "big") + sighash).digest(), "big") % (_N - 1)) + 1
    R = _point_mul(k, _G)
    assert R is not None
    r = R[0] % _N
    s = (pow(k, _N - 2, _N) * (z + r * privkey_int)) % _N
    if s > _N // 2:
        s = _N - s
    der_body = _encode_der_int(r) + _encode_der_int(s)
    der = b"\x30" + bytes([len(der_body)]) + der_body + b"\x01"
    witness = _encode_varint(2) + _encode_varint(len(der)) + der + _encode_varint(len(pub33)) + pub33
    return base64.b64encode(witness).decode("ascii")


def _test_p2tr_keypair(privkey_int: int, hrp: str = "bcrt") -> tuple[int, bytes, str]:
    pt = _point_mul(privkey_int, _G)
    assert pt is not None
    d = privkey_int if (pt[1] % 2 == 0) else (_N - privkey_int)
    pub_x32 = pt[0].to_bytes(32, "big")
    addr = encode_segwit_address(hrp, 1, pub_x32)
    return d, pub_x32, addr


def _test_sign_bip322_p2tr(d: int, pub_x32: bytes, message: str) -> str:
    sighash = bip322_p2tr_sighash(message, pub_x32, hash_type=0x00)
    k0 = (int.from_bytes(_tagged_hash("BIP0340/nonce", d.to_bytes(32, "big") + pub_x32 + sighash), "big") % (_N - 1)) + 1
    R = _point_mul(k0, _G)
    assert R is not None
    k = k0 if (R[1] % 2 == 0) else (_N - k0)
    rx = R[0].to_bytes(32, "big")
    e = int.from_bytes(_tagged_hash("BIP0340/challenge", rx + pub_x32 + sighash), "big") % _N
    s = (k + e * d) % _N
    sig64 = rx + s.to_bytes(32, "big")
    witness = _encode_varint(1) + _encode_varint(len(sig64)) + sig64
    return base64.b64encode(witness).decode("ascii")


# ── P0-2: Real Production BIP-322 Verification Tests ──────────────────────────

def test_production_bip322_p2wpkh_and_p2tr_real_crypto():
    cfg = BitcoinConfig(enabled=True, network=BitcoinNetwork.REGTEST, identity_enabled=True)
    # Default production adapter (NO injected test verifier!)
    adapter = BitcoinWalletAdapter(cfg)
    assert adapter.status()["production_bip322_verifier"] == "pure_python_bip322_simple"

    # 1. Valid P2WPKH proof
    priv1, pub1, addr1 = _test_p2wpkh_keypair(0x111122223333444455556666777788889999AAAABBBBCCCCDDDDEEEEFFFF0001)
    msg = "GajahMada AI Release 2.8.4 BIP-322 Real P2WPKH Proof"
    sig1 = _test_sign_bip322_p2wpkh(priv1, pub1, msg)
    ok, reason = adapter.verify_ownership_proof(address=addr1, message=msg, signature=sig1, proof_scheme="BIP322")
    assert ok is True and reason == "VERIFIED_BIP322_P2WPKH"

    # Wrong message MUST fail
    ok_wm, _ = adapter.verify_ownership_proof(address=addr1, message=msg + " tampered", signature=sig1, proof_scheme="BIP322")
    assert ok_wm is False

    # Wrong address MUST fail
    _, _, addr_other = _test_p2wpkh_keypair(0x9999888877776666555544443333222211110000AAAABBBBCCCCDDDDEEEE0002)
    ok_wa, _ = adapter.verify_ownership_proof(address=addr_other, message=msg, signature=sig1, proof_scheme="BIP322")
    assert ok_wa is False

    # 2. Valid P2TR (Taproot BIP-340 Schnorr) proof
    d2, pub_x2, addr_tr = _test_p2tr_keypair(0xABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789)
    msg_tr = "GajahMada AI Release 2.8.4 BIP-322 Real P2TR Taproot Proof"
    sig_tr = _test_sign_bip322_p2tr(d2, pub_x2, msg_tr)
    ok_tr, reason_tr = adapter.verify_ownership_proof(address=addr_tr, message=msg_tr, signature=sig_tr, proof_scheme="BIP322")
    assert ok_tr is True and reason_tr == "VERIFIED_BIP322_P2TR"

    # Tampered P2TR proof MUST fail
    bad_tr = _test_sign_bip322_p2tr(d2, pub_x2, msg_tr + "x")
    assert adapter.verify_ownership_proof(address=addr_tr, message=msg_tr, signature=bad_tr, proof_scheme="BIP322")[0] is False

    # Malformed base64 & wrong network HRP MUST fail
    assert adapter.verify_ownership_proof(address=addr1, message=msg, signature="!!!not-base64!!!", proof_scheme="BIP322")[0] is False
    _, _, main_addr = _test_p2wpkh_keypair(0x123456789, hrp="bc")
    assert adapter.verify_ownership_proof(address=main_addr, message=msg, signature=sig1, proof_scheme="BIP322")[0] is False


# ── P0-1 & P0-3: Two-Layer Node Ownership + Atomic Nonce Consumption ──────────

def test_p0_node_ownership_rebind_and_atomic_nonce_consumption(tmp_path):
    node_a = NodeIdentity(key_path=str(tmp_path / "node_a.pem"))
    attacker = NodeIdentity(key_path=str(tmp_path / "attacker.pem"))
    cfg = BitcoinConfig(enabled=True, network=BitcoinNetwork.REGTEST, identity_enabled=True)
    adapter = BitcoinWalletAdapter(cfg)  # Real production BIP-322!
    svc = BitcoinIdentityBindingService(
        cfg, adapter, db_path=str(tmp_path / "btc_p0.db"), local_identity=node_a
    )

    priv1, pub1, addr1 = _test_p2wpkh_keypair(0x5555111122223333444455556666777788889999AAAABBBBCCCCDDDDEEEE0001)
    d2, pub_x2, addr2 = _test_p2tr_keypair(0x6666111122223333444455556666777788889999AAAABBBBCCCCDDDDEEEE0002)

    # 1. Attacker trying to claim node_a using attacker's Ed25519 signature MUST FAIL
    forged_sig = sign_node_ownership_request(attacker, bitcoin_network="regtest", bitcoin_address=addr1)
    with pytest.raises(PermissionError, match="NODE_OWNERSHIP_VERIFICATION_FAILED"):
        svc.create_challenge(node_id=node_a.node_id, node_ed25519_signature=forged_sig, bitcoin_address=addr1)

    # 2. Failed Bitcoin proof MUST STILL consume the challenge (state == 'FAILED', NO rollback!)
    valid_node_sig = sign_node_ownership_request(node_a, bitcoin_network="regtest", bitcoin_address=addr1)
    ch_fail = svc.create_challenge(node_id=node_a.node_id, node_ed25519_signature=valid_node_sig, bitcoin_address=addr1)
    with pytest.raises(BitcoinIntegrationError, match="OWNERSHIP_PROOF_INVALID"):
        svc.verify_and_bind(challenge_nonce=ch_fail["challenge_nonce"], signature=base64.b64encode(b"\x01\x01\x00").decode())
    assert svc.get_challenge_state(ch_fail["challenge_nonce"]) == "FAILED"

    # Retrying exact same nonce with a VALID Bitcoin proof MUST fail with REPLAY
    real_sig_for_failed = _test_sign_bip322_p2wpkh(priv1, pub1, ch_fail["challenge_message"])
    with pytest.raises(BitcoinIntegrationError, match="CHALLENGE_REPLAY_DETECTED"):
        svc.verify_and_bind(challenge_nonce=ch_fail["challenge_nonce"], signature=real_sig_for_failed)

    # 3. Concurrent verification race on a fresh challenge: ONLY ONE succeeds!
    ch_race = svc.create_challenge(node_id=node_a.node_id, node_ed25519_signature=valid_node_sig, bitcoin_address=addr1)
    real_sig_race = _test_sign_bip322_p2wpkh(priv1, pub1, ch_race["challenge_message"])

    def _try_verify(_):
        try:
            return ("OK", svc.verify_and_bind(challenge_nonce=ch_race["challenge_nonce"], signature=real_sig_race))
        except BitcoinIntegrationError as exc:
            return ("ERR", str(exc))

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_try_verify, range(4)))
    ok_count = sum(1 for tag, _ in results if tag == "OK")
    err_count = sum(1 for tag, _ in results if tag == "ERR")
    assert ok_count == 1 and err_count == 3
    assert svc.get_challenge_state(ch_race["challenge_nonce"]) == "CONSUMED"

    # 4. Silent replacement MUST be blocked without explicit rebind=True
    sig_no_rebind = sign_node_ownership_request(node_a, bitcoin_network="regtest", bitcoin_address=addr2, rebind=False)
    with pytest.raises(BitcoinIntegrationError, match="EXISTING_BINDING_REQUIRES_EXPLICIT_REBIND"):
        svc.create_challenge(node_id=node_a.node_id, node_ed25519_signature=sig_no_rebind, bitcoin_address=addr2, rebind=False)

    # 5. Authorized rebind=True with Ed25519 signature + real P2TR Taproot proof SUCCEEDS!
    sig_rebind = sign_node_ownership_request(node_a, bitcoin_network="regtest", bitcoin_address=addr2, rebind=True)
    ch_rebind = svc.create_challenge(node_id=node_a.node_id, node_ed25519_signature=sig_rebind, bitcoin_address=addr2, rebind=True)
    p2tr_sig = _test_sign_bip322_p2tr(d2, pub_x2, ch_rebind["challenge_message"])
    b2 = svc.verify_and_bind(challenge_nonce=ch_rebind["challenge_nonce"], signature=p2tr_sig)
    assert b2["status"] == "VERIFIED"
    assert b2["bitcoin_address"] == addr2
    assert len(b2["replaced_binding_ids"]) == 1

    # 6. Expired challenge cleanup
    t_old = 1_700_000_000.0
    sig_exp = sign_node_ownership_request(node_a, bitcoin_network="regtest", bitcoin_address=addr1, rebind=True)
    ch_exp = svc.create_challenge(node_id=node_a.node_id, node_ed25519_signature=sig_exp, bitcoin_address=addr1, rebind=True, now=t_old)
    cleaned = svc.cleanup_expired_challenges(now=t_old + 600.0)
    assert cleaned == 1
    assert svc.get_challenge_state(ch_exp["challenge_nonce"]) == "EXPIRED"


# ── P0-4: Persistent FL, Real Checkpoint Apply, Signed Approval & Rollback ────

def test_p0_federated_learning_persistent_checkpoint_and_signed_approval(tmp_path):
    db_path = str(tmp_path / "fl_prod.db")
    ckpt_root = str(tmp_path / "fl_ckpts")
    base_dir = tmp_path / "base_ckpt"
    base_dir.mkdir()
    base_weights = {"layer0": [1.0, 2.0, 3.0], "layer1": [-0.5, 0.5]}
    (base_dir / "weights.json").write_text(json.dumps(base_weights, sort_keys=True), encoding="utf-8")
    base_sha = hashlib.sha256((base_dir / "weights.json").read_bytes()).hexdigest()

    p1 = NodeIdentity(key_path=str(tmp_path / "p1.pem"))
    p2 = NodeIdentity(key_path=str(tmp_path / "p2.pem"))
    p3 = NodeIdentity(key_path=str(tmp_path / "p3.pem"))
    operator = NodeIdentity(key_path=str(tmp_path / "operator.pem"))
    rogue_op = NodeIdentity(key_path=str(tmp_path / "rogue.pem"))

    coord1 = FederatedLearningCoordinator(
        local_identity=NodeIdentity(key_path=str(tmp_path / "coord.pem")),
        db_path=db_path,
        checkpoints_root=ckpt_root,
        enabled=True,
    )
    for p in (p1, p2, p3):
        coord1.register_participant(
            node_id=p.node_id,
            model_architecture_id="bumblecore-300m",
            model_version="2.8.4",
            tokenizer_sha256="tok-32k",
            dataset_provenance={"corpus": "id5"},
        )

    cfg = FederatedRoundConfig(
        base_model_id="bumblecore-300m",
        model_architecture_hash="arch-300m",
        tokenizer_sha256="tok-32k",
        min_participants=3,
        max_update_l2_norm=5.0,
        max_eval_loss=5.5,
        min_eval_score=0.70,
        eligible_node_ids={p1.node_id, p2.node_id, p3.node_id},
        base_checkpoint_dir=str(base_dir),
        base_checkpoint_sha256=base_sha,
        authorized_approver_ids={operator.node_id},
    )
    coord1.start_round(cfg, round_id="fl-e2e-1")

    for p, delta in (
        (p1, {"layer0": [0.1, -0.1, 0.2], "layer1": [0.05, -0.05]}),
        (p2, {"layer0": [0.12, -0.08, 0.18], "layer1": [0.04, -0.06]}),
        (p3, {"layer0": [0.14, -0.12, 0.22], "layer1": [0.06, -0.04]}),
    ):
        upd = FederatedParticipantUpdate(
            round_id="fl-e2e-1",
            node_id=p.node_id,
            base_checkpoint_hash=base_sha,
            model_architecture_hash="arch-300m",
            tokenizer_sha256="tok-32k",
            sample_count=100,
            local_loss=4.9,
            weight_deltas=delta,
        ).sign(p)
        assert coord1.submit_update(upd)["accepted"] is True

    # Simulate process restart BEFORE aggregation -> state recovered from SQLite WAL!
    coord2 = FederatedLearningCoordinator(
        local_identity=NodeIdentity(key_path=str(tmp_path / "coord.pem")),
        db_path=db_path,
        checkpoints_root=ckpt_root,
        enabled=True,
    )
    agg = coord2.aggregate_round("fl-e2e-1")
    assert agg["status"] == "AGGREGATED"
    assert agg["checkpoint_applied"] is True
    assert agg["smoke_test_passed"] is True
    cand_dir = agg["candidate_checkpoint_dir"]
    cand_sha = agg["candidate_checkpoint_sha256"]
    assert os.path.isfile(os.path.join(cand_dir, "weights.json"))
    assert cand_sha != base_sha

    # Verify ACTUAL weights on disk were updated by coordinate median ([0.12, -0.10, 0.20])
    updated_w = json.loads((tmp_path / "fl_ckpts" / "fl-e2e-1_candidate" / "weights.json").read_text(encoding="utf-8"))
    assert updated_w["layer0"] == [1.12, 1.9, 3.2]
    assert updated_w["layer1"] == [-0.45, 0.45]

    # Evaluation gate
    ev = coord2.evaluate_candidate("fl-e2e-1", eval_loss=4.7, eval_score=0.81, baseline_eval_score=0.75)
    assert ev["state"] == "EVAL_PASSED"
    eval_sha = ev["evaluation"]["report_sha256"]

    # Unauthorized / unsigned approval MUST FAIL
    with pytest.raises(PermissionError):
        coord2.approve_and_promote("fl-e2e-1", approver_id=operator.node_id, approval_signature="")
    rogue_sig = sign_operator_approval(rogue_op, round_id="fl-e2e-1", candidate_checkpoint_sha256=cand_sha, evaluation_report_sha256=eval_sha)
    with pytest.raises(PermissionError, match="APPROVER_NOT_AUTHORIZED"):
        coord2.approve_and_promote("fl-e2e-1", approver_id=rogue_op.node_id, approval_signature=rogue_sig)

    # Signed authorized operator approval SUCCEEDS
    op_sig = sign_operator_approval(operator, round_id="fl-e2e-1", candidate_checkpoint_sha256=cand_sha, evaluation_report_sha256=eval_sha)
    prom = coord2.approve_and_promote("fl-e2e-1", approver_id=operator.node_id, approval_signature=op_sig, reason="Verified improvement")
    assert prom["status"] == "PROMOTED"
    assert coord2.status()["active_checkpoint_sha256"] == cand_sha

    # Real checkpoint rollback restores base checkpoint & verifies its SHA-256!
    rb = coord2.rollback_promotion(operator_id=operator.node_id, reason="Canary rollback drill")
    assert rb["status"] == "ROLLED_BACK"
    assert rb["restored_checkpoint_sha256"] == base_sha
    assert coord2.status()["active_promoted_round_id"] is None
