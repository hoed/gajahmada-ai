"""Real PQC (ML-DSA-65, ML-KEM-768, Hybrid), Key Lifecycle & API Key Pepper Tests."""
from __future__ import annotations

import pytest

from gajahmada_ai.developer.keys import DeveloperKeyError, _key_pepper
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.gdpacs.pqc import (
    CryptoAlgorithm,
    CryptoPolicyNegotiator,
    DowngradeAttackError,
    HybridKEMAdapter,
    HybridSignatureAdapter,
    KeyRevocationError,
    MLDSASignatureAdapter,
    MLKEMAdapter,
    PersistentPQCKeyManager,
    detect_pqc_provider_status,
    sign_artifact_manifest,
    verify_artifact_manifest,
)


def test_real_mldsa_65_sign_and_verify():
    status = detect_pqc_provider_status()
    if not status["fips_204_ml_dsa"]:
        pytest.skip("OpenSSL 3.5+ or liboqs not available on host")

    key_id, priv_pem, pub_pem = MLDSASignatureAdapter.generate_keypair(algorithm_id=CryptoAlgorithm.ML_DSA_65)
    assert key_id.startswith("mldsa_")
    signer = MLDSASignatureAdapter(
        algorithm_id=CryptoAlgorithm.ML_DSA_65,
        private_key_pem=priv_pem,
        public_key_pem=pub_pem,
    )
    msg = b"gajahmada-opticore-1b-checkpoint-step-40"
    sig = signer.sign(msg)
    assert signer.verify(msg, sig, pub_pem) is True
    assert signer.verify(b"tampered", sig, pub_pem) is False


def test_real_mlkem_768_encap_decap_and_hybrid_kem():
    status = detect_pqc_provider_status()
    if not status["fips_203_ml_kem"]:
        pytest.skip("OpenSSL 3.5+ or liboqs not available on host")

    _, kem_priv, kem_pub = MLKEMAdapter.generate_keypair()
    kem = MLKEMAdapter()
    env = kem.encapsulate_and_encrypt(b"sovereign-model-key", kem_pub, "opticore-1b")
    assert env["pqc_active"] is True
    assert env["hybrid_active"] is False
    pt = kem.decapsulate_and_decrypt(env, kem_priv, "opticore-1b")
    assert pt == b"sovereign-model-key"

    # Hybrid X25519 + ML-KEM-768
    recipient = NodeIdentity(key_path=None)
    hybrid = HybridKEMAdapter()
    h_env = hybrid.encapsulate_and_encrypt(
        b"hybrid-secret-payload",
        recipient.node_id,
        "gip-v2",
        recipient_mlkem_public_pem=kem_pub,
    )
    assert h_env["algorithm_id"] == CryptoAlgorithm.HYBRID_X25519_ML_KEM_768.value
    assert h_env["hybrid_active"] is True
    assert h_env["pqc_active"] is True
    h_pt = hybrid.decapsulate_and_decrypt(
        h_env,
        recipient,
        "gip-v2",
        recipient_mlkem_private_pem=kem_priv,
    )
    assert h_pt == b"hybrid-secret-payload"


def test_no_hybrid_claim_when_pqc_inactive_and_real_hybrid_when_active():
    node = NodeIdentity(key_path=None)
    # Without ML-DSA private key, compatibility_fallback must NOT emit HYBRID-* claim
    compat = HybridSignatureAdapter(node, compatibility_fallback=True)
    compat_env = compat.sign_envelope(b"payload")
    assert compat_env["algorithm_id"] == CryptoAlgorithm.ED25519.value
    assert compat_env["hybrid_active"] is False
    assert compat_env["pqc_active"] is False
    assert compat_env["quantum_resistant_active"] is False

    status = detect_pqc_provider_status()
    if status["fips_204_ml_dsa"]:
        _, dsa_priv, dsa_pub = MLDSASignatureAdapter.generate_keypair()
        real_hybrid = HybridSignatureAdapter(node, mldsa_private_pem=dsa_priv, mldsa_public_pem=dsa_pub)
        h_sig = real_hybrid.sign(b"cross-node-payload")
        assert real_hybrid.verify(b"cross-node-payload", h_sig, node.node_id, mldsa_public_pem=dsa_pub) is True


def test_cross_node_and_cross_version_interoperability():
    status = detect_pqc_provider_status()
    if not (status["fips_203_ml_kem"] and status["fips_204_ml_dsa"]):
        pytest.skip("OpenSSL 3.5+ or liboqs not available on host")

    # v2 hybrid-capable Node A <-> v2 hybrid-capable Node B
    neg_v2 = CryptoPolicyNegotiator(
        min_protocol_version=1,
        current_protocol_version=2,
        allowed_signature_algs=(CryptoAlgorithm.HYBRID_ED25519_ML_DSA_65, CryptoAlgorithm.ED25519),
        allowed_kem_algs=(CryptoAlgorithm.HYBRID_X25519_ML_KEM_768, CryptoAlgorithm.X25519_HKDF_AES256GCM),
    )
    res_v2 = neg_v2.negotiate(
        peer_protocol_version=2,
        peer_signature_algs=[CryptoAlgorithm.HYBRID_ED25519_ML_DSA_65.value, CryptoAlgorithm.ED25519.value],
        peer_kem_algs=[CryptoAlgorithm.HYBRID_X25519_ML_KEM_768.value, CryptoAlgorithm.X25519_HKDF_AES256GCM.value],
    )
    assert res_v2["negotiated_protocol_version"] == 2
    assert res_v2["hybrid_active"] is True
    assert res_v2["pqc_active"] is True
    assert res_v2["quantum_safe_claim"] is True

    # v2 Node A <-> Legacy v1 Node C (Ed25519 + X25519 only)
    res_v1 = neg_v2.negotiate(
        peer_protocol_version=1,
        peer_signature_algs=[CryptoAlgorithm.ED25519.value],
        peer_kem_algs=[CryptoAlgorithm.X25519_HKDF_AES256GCM.value],
    )
    assert res_v1["negotiated_protocol_version"] == 1
    assert res_v1["hybrid_active"] is False
    assert res_v1["pqc_active"] is False
    assert res_v1["quantum_safe_claim"] is False

    # Cross-node signed manifest with Hybrid Ed25519 + ML-DSA-65
    node_a = NodeIdentity(key_path=None)
    _, dsa_priv_a, dsa_pub_a = MLDSASignatureAdapter.generate_keypair()
    manifest = sign_artifact_manifest(
        {"model": "gnnm-opticore-1b", "step": 60},
        node_a,
        artifact_type="checkpoint",
        algorithm=CryptoAlgorithm.HYBRID_ED25519_ML_DSA_65,
        mldsa_private_pem=dsa_priv_a,
    )
    assert manifest["hybrid_active"] is True
    assert manifest["pqc_active"] is True
    ok, reason = verify_artifact_manifest(manifest, mldsa_public_pem=dsa_pub_a)
    assert ok is True
    assert reason == "VERIFIED"


def test_persistent_pqc_key_lifecycle_rotation_and_revocation(tmp_path):
    db_file = str(tmp_path / "pqc_keys.db")
    mgr1 = PersistentPQCKeyManager(db_path=db_file, database_url="")
    k1 = mgr1.register_key(
        node_id="node-alpha",
        algorithm_id=CryptoAlgorithm.ML_DSA_65,
        public_key_pem="PUB-PEM-V1",
        key_version=1,
    )
    assert k1["status"] == "ACTIVE"

    k2 = mgr1.rotate_key(k1["key_id"], new_public_key_pem="PUB-PEM-V2")
    assert k2["key_version"] == 2
    assert k2["status"] == "ACTIVE"

    # Old rotated key fails active check
    with pytest.raises(DowngradeAttackError):
        mgr1.assert_key_valid(k1["key_id"])

    mgr1.revoke_key(k2["key_id"], reason="compromised_node")

    # Verify revocation persists across a fresh manager instance
    mgr2 = PersistentPQCKeyManager(db_path=db_file, database_url="")
    with pytest.raises(KeyRevocationError):
        mgr2.assert_key_valid(k2["key_id"])


def test_developer_api_key_pepper_fail_closed_in_production(monkeypatch):
    for var in ("GAJAHMADA_DEV_KEY_PEPPER", "GAJAHMADA_GDPACS_HASH_PEPPER", "GAJAHMADA_ADMIN_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("VERCEL", "1")
    with pytest.raises(DeveloperKeyError) as exc_info:
        _key_pepper()
    assert exc_info.value.code == "DEV_KEY_PEPPER_MISSING"

    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("GAJAHMADA_REQUIRE_DURABLE_STORAGE", raising=False)
    monkeypatch.delenv("GAJAHMADA_ENV", raising=False)
    dev_pepper = _key_pepper()
    assert dev_pepper != b"gajahmada-dev-api-key-v1"
    assert len(dev_pepper) >= 32
