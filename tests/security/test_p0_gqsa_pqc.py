"""P0 Security Hardening & P1 GQSA PQC Agility / Signed Manifest Tests."""
from __future__ import annotations

import hashlib
import hmac
import time
import pytest

from gajahmada_ai.developer.auth import DeveloperAuthError, _session_pepper
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.g_idfas.cloudflare import CloudflareWAFClient
from gajahmada_ai.security.g_idfas.storage import GIDFASStorage
from gajahmada_ai.security.gdpacs.pqc import (
    CryptoAlgorithm,
    DowngradeAttackError,
    HybridKEMAdapter,
    HybridSignatureAdapter,
    KeyRevocationError,
    PQCProviderUnavailableError,
    detect_pqc_provider_status,
    sign_artifact_manifest,
    verify_artifact_manifest,
)


def test_session_pepper_fail_closed_in_production(monkeypatch):
    for var in ("GAJAHMADA_SESSION_PEPPER", "GAJAHMADA_GDPACS_HASH_PEPPER", "GAJAHMADA_ADMIN_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("VERCEL", "1")
    with pytest.raises(DeveloperAuthError) as exc_info:
        _session_pepper()
    assert exc_info.value.code == "SESSION_PEPPER_MISSING"


def test_session_pepper_dev_never_uses_static_string(monkeypatch):
    for var in (
        "GAJAHMADA_SESSION_PEPPER",
        "GAJAHMADA_GDPACS_HASH_PEPPER",
        "GAJAHMADA_ADMIN_API_KEY",
        "VERCEL",
        "GAJAHMADA_REQUIRE_DURABLE_STORAGE",
        "GAJAHMADA_ENV",
    ):
        monkeypatch.delenv(var, raising=False)
    pepper = _session_pepper()
    assert pepper != b"gajahmada-session-domain-v1"
    assert len(pepper) >= 32


def test_cloudflare_webhook_replay_persists_across_instances(tmp_path):
    db_file = str(tmp_path / "g_idfas_replay.db")
    storage = GIDFASStorage(db_path=db_file)
    secret = "cf-webhook-secret-test"
    ts = str(int(time.time()))
    raw_body = b'{"event":"block","ip":"203.0.113.10"}'
    sig = hmac.new(secret.encode("utf-8"), f"{ts}.".encode("utf-8") + raw_body, hashlib.sha256).hexdigest()

    client_instance_1 = CloudflareWAFClient(webhook_secret=secret)
    ok1, err1 = client_instance_1.verify_webhook_signature(
        raw_body,
        f"sha256={sig}",
        ts,
        replay_checker=lambda k, ttl: storage.check_and_record_webhook_replay(k, ttl_seconds=ttl),
    )
    assert ok1 is True
    assert err1 == "VERIFIED"

    # Simulate a brand-new serverless instance with empty in-memory cache
    client_instance_2 = CloudflareWAFClient(webhook_secret=secret)
    ok2, err2 = client_instance_2.verify_webhook_signature(
        raw_body,
        f"sha256={sig}",
        ts,
        replay_checker=lambda k, ttl: storage.check_and_record_webhook_replay(k, ttl_seconds=ttl),
    )
    assert ok2 is False
    assert err2 == "WEBHOOK_REPLAY_DETECTED"


def test_gqsa_pqc_honest_status_and_fail_closed_adapters():
    status = detect_pqc_provider_status()
    assert status["quantum_safe_claim"] is False

    node = NodeIdentity(key_path=None)
    if status["provider"] == "none":
        with pytest.raises(PQCProviderUnavailableError):
            HybridSignatureAdapter(node, compatibility_fallback=False).sign_envelope(b"test")
        with pytest.raises(PQCProviderUnavailableError):
            HybridKEMAdapter().encapsulate_and_encrypt(b"secret", node.node_id, "ctx")


def test_signed_artifact_manifest_verify_tamper_downgrade_and_revocation():
    signer = NodeIdentity(key_path=None)
    payload = {
        "model_profile": "gnnm-opticore-1b",
        "step": 40,
        "checkpoint_sha256": "abc123",
    }
    manifest = sign_artifact_manifest(payload, signer, artifact_type="checkpoint", key_version=2)
    ok, reason = verify_artifact_manifest(manifest, min_key_version=2)
    assert ok is True
    assert reason == "VERIFIED"

    # Tamper detection
    tampered = dict(manifest)
    tampered["payload"] = {"model_profile": "gnnm-opticore-1b", "step": 999, "checkpoint_sha256": "abc123"}
    ok_t, reason_t = verify_artifact_manifest(tampered)
    assert ok_t is False
    assert reason_t == "PAYLOAD_SHA256_MISMATCH"

    # Anti-downgrade key_version check
    with pytest.raises(DowngradeAttackError):
        verify_artifact_manifest(manifest, min_key_version=3)

    # Revoked signer check
    with pytest.raises(KeyRevocationError):
        verify_artifact_manifest(manifest, revoked_key_ids={signer.node_id})
