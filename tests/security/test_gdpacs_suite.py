"""
Comprehensive Test Suite for GajahMada Dynamic Pairing & API Credential System (GDPACS).

Covers:
1. Unit tests: CSPRNG key generation, domain-separated hashing (zero raw secret in DB/logs),
   redaction in `security/logging.py`, full lifecycle (CREATE/VALIDATE/ROTATE+grace/SUSPEND/REVOKE/EXPIRE),
   scope enforcement, single-use pairing code & replay protection, PQC readiness & downgrade blocking.
2. Integration tests: Automatic Node Pairing (Ed25519 challenge-response + admin approval),
   Automatic Model Pairing on real on-disk checkpoints (GNNM-Tiny-01, BumbleCore-12M, BumbleCore-300M),
   GCID policy enforcement, cross-node & cross-model isolation, Distributed Offline Policy Cache,
   FastAPI routes (/api/v2/gdpacs/* and /api/v1/*), query-param rejection, rate limiting,
   and Inference Server (`create_inference_app`) GDPACS + legacy fallback.
3. Multi-process verification: Two independent OS worker processes pairing via Ed25519,
   receiving distinct bound NODE_API_KEYs, proving cross-node isolation and live revocation.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from gajahmada_ai.api.gdpacs_routes import create_gdpacs_router
from gajahmada_ai.security.auth import AuthManager
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.gdpacs import (
    CredentialType,
    CryptoAlgorithm,
    CryptoPolicyNegotiator,
    DistributedAuthPolicyCache,
    DowngradeAttackError,
    Ed25519SignatureAdapter,
    GDPACSCredentialError,
    GDPACSPairingError,
    GDPACSService,
    IdentityType,
    MLDSASignatureAdapter,
    MLKEMAdapter,
    PQCProviderUnavailableError,
    X25519KEMAdapter,
    build_node_challenge_message,
    generate_api_token,
    hash_credential_token,
)
from gajahmada_ai.security.logging import sanitize_headers, sanitize_text


REPO_ROOT = Path(__file__).resolve().parents[2]


# ─── 1. UNIT TESTS ────────────────────────────────────────────────────────────


def test_csprng_key_generation_hashing_and_zero_raw_storage(tmp_path):
    db_path = str(tmp_path / "gdpacs_unit.db")
    svc = GDPACSService(db_path=db_path)

    # Prefix & uniqueness check across all 5 credential types
    seen_tokens = set()
    for ctype, expected_prefix in (
        (CredentialType.NODE_API_KEY, "gm_node_"),
        (CredentialType.MODEL_API_KEY, "gm_model_"),
        (CredentialType.SERVICE_API_KEY, "gm_service_"),
        (CredentialType.ADMIN_API_KEY, "gm_admin_"),
        (CredentialType.DEPLOYMENT_API_KEY, "gm_deploy_"),
    ):
        cid, prefix, raw = generate_api_token(ctype)
        assert cid.startswith("cred_")
        assert raw.startswith(expected_prefix)
        assert prefix.startswith(expected_prefix)
        assert len(raw) >= 48  # prefix + >= 256-bit urlsafe entropy
        assert raw not in seen_tokens
        seen_tokens.add(raw)

    created = svc.credentials.create_credential(
        credential_type=CredentialType.NODE_API_KEY,
        owner_identity_type=IdentityType.NODE,
        owner_identity_id="node-unit-01",
        bound_resource_id="node-unit-01",
        scopes=["node:heartbeat", "node:sync"],
        issuer_identity="admin-test",
        ttl_seconds=3600,
    )
    raw_secret = created["api_key"]
    assert raw_secret.startswith("gm_node_")
    assert created["status"] == "ACTIVE"

    # Raw secret MUST NEVER exist anywhere in SQLite database
    raw_db_bytes = Path(db_path).read_bytes()
    assert raw_secret.encode("utf-8") not in raw_db_bytes

    # Hash is stored and matches domain-separated hash
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT token_hash FROM gdpacs_api_credentials WHERE credential_id = ?",
            (created["credential_id"],),
        ).fetchone()
        assert row is not None
        assert row[0] == hash_credential_token(raw_secret)

    # Metadata listing never returns raw secret or hash
    listed = svc.credentials.list_credentials()
    assert len(listed) == 1
    assert raw_secret not in json.dumps(listed)


def test_logging_redaction_strips_gdpacs_keys_and_gip_session():
    _, _, raw_node_key = generate_api_token(CredentialType.NODE_API_KEY)
    _, _, raw_model_key = generate_api_token(CredentialType.MODEL_API_KEY)
    _, _, raw_admin_key = generate_api_token(CredentialType.ADMIN_API_KEY)

    sample = f"auth failed for {raw_node_key} and {raw_model_key} admin={raw_admin_key} sess=gip1-abcdef1234567890"
    cleaned = sanitize_text(sample)
    assert raw_node_key not in cleaned
    assert raw_model_key not in cleaned
    assert raw_admin_key not in cleaned
    assert "gip1-abcdef1234567890" not in cleaned

    hdrs = sanitize_headers({
        "X-API-Key": raw_admin_key,
        "X-GIP-ID-Session": "gip1-secret-session-token-123456",
        "Content-Type": "application/json",
    })
    assert hdrs["X-API-Key"] == "[REDACTED]"
    assert hdrs["X-GIP-ID-Session"] in ("[REDACTED]", "[REDACTED_SECRET]")
    assert hdrs["Content-Type"] == "application/json"


def test_credential_lifecycle_rotate_grace_suspend_revoke_expire(tmp_path):
    svc = GDPACSService(db_path=str(tmp_path / "lifecycle.db"))
    now = time.time()

    # Scope namespace isolation: SERVICE_API_KEY cannot receive model:* or node:* scopes
    with pytest.raises(GDPACSCredentialError):
        svc.credentials.create_credential(
            credential_type=CredentialType.SERVICE_API_KEY,
            owner_identity_type=IdentityType.OPERATOR,
            owner_identity_id="op-01",
            bound_resource_id="svc-gateway",
            scopes=["model:inference", "node:sync"],
            issuer_identity="admin-01",
            ttl_seconds=600,
        )

    created = svc.credentials.create_credential(
        credential_type=CredentialType.SERVICE_API_KEY,
        owner_identity_type=IdentityType.SERVICE,
        owner_identity_id="svc-gateway",
        bound_resource_id="svc-gateway",
        scopes=["service:inference", "service:communicate"],
        issuer_identity="admin-01",
        ttl_seconds=600,
    )
    old_key = created["api_key"]
    old_id = created["credential_id"]

    # Valid with matching scope, rejected with ungranted scope
    assert svc.credentials.validate_token(old_key, required_scope="service:inference")["valid"] is True
    assert svc.credentials.validate_token(old_key, required_scope="admin:pairing")["valid"] is False

    # Rotate with 120s grace window
    rot = svc.credentials.rotate_credential(old_id, rotated_by="admin-01", grace_period_sec=120, ttl_seconds=600)
    new_key = rot["api_key"]
    new_id = rot["credential_id"]
    assert new_key != old_key

    # During grace window, both old and new work
    assert svc.credentials.validate_token(old_key, required_scope="service:inference", now_epoch=now + 30)["valid"] is True
    assert svc.credentials.validate_token(new_key, required_scope="service:inference", now_epoch=now + 30)["valid"] is True

    # After grace window expires, old key is rejected while new key remains valid
    expired_old = svc.credentials.validate_token(old_key, required_scope="service:inference", now_epoch=now + 200)
    assert expired_old["valid"] is False
    assert svc.credentials.validate_token(new_key, required_scope="service:inference", now_epoch=now + 200)["valid"] is True

    # Expiration enforcement
    assert svc.credentials.validate_token(new_key, required_scope="service:inference", now_epoch=now + 900)["valid"] is False

    # Suspend & revoke
    svc.credentials.suspend_credential(new_id, actor_id="admin-01", reason="SUSPICIOUS_ACTIVITY")
    assert svc.credentials.validate_token(new_key, now_epoch=now + 50)["valid"] is False

    svc.credentials.revoke_credential(new_id, revoked_by="admin-01", reason="COMPROMISED")
    assert new_id in svc.credentials.list_revoked_ids()


def test_pqc_readiness_adapters_and_downgrade_protection():
    alice = NodeIdentity(key_path=None)
    bob = NodeIdentity(key_path=None)

    # Ed25519 production adapter
    sig_adapter = Ed25519SignatureAdapter(alice)
    msg = b"gdpacs-handshake-v1"
    sig = sig_adapter.sign(msg)
    assert sig_adapter.verify(msg, sig, alice.node_id) is True
    assert sig_adapter.verify(msg + b"!", sig, alice.node_id) is False

    # X25519 KEM -> HKDF -> AES-256-GCM production adapter
    kem_adapter = X25519KEMAdapter()
    dek = os.urandom(32)
    env = kem_adapter.encapsulate_and_encrypt(dek, bob.node_id, context="gdpacs:test")
    assert kem_adapter.decapsulate_and_decrypt(env, bob, context="gdpacs:test") == dek

    # Tampered algorithm_id triggers DowngradeAttackError
    tampered = dict(env, algorithm_id="PLAIN-NONE")
    with pytest.raises(DowngradeAttackError):
        kem_adapter.decapsulate_and_decrypt(tampered, bob, context="gdpacs:test")

    # ML-DSA and ML-KEM honestly report PQCProviderUnavailableError (no fake PQC)
    with pytest.raises(PQCProviderUnavailableError):
        MLDSASignatureAdapter(CryptoAlgorithm.ML_DSA_65).sign(msg)
    with pytest.raises(PQCProviderUnavailableError):
        MLKEMAdapter().encapsulate_and_encrypt(b"key", bob.node_id, context="gdpacs:pqc")

    # Protocol & algorithm downgrade protection
    negotiator = CryptoPolicyNegotiator(min_protocol_version=2, current_protocol_version=2)
    with pytest.raises(DowngradeAttackError):
        negotiator.negotiate(
            peer_protocol_version=1,
            peer_signature_algs=[CryptoAlgorithm.ED25519.value],
            peer_kem_algs=[CryptoAlgorithm.X25519_HKDF_AES256GCM.value],
        )
    ok = negotiator.negotiate(
        peer_protocol_version=2,
        peer_signature_algs=[CryptoAlgorithm.ED25519.value],
        peer_kem_algs=[CryptoAlgorithm.X25519_HKDF_AES256GCM.value],
    )
    assert ok["pqc_active"] is False
    assert ok["quantum_safe_claim"] is False
    assert ok["signature_algorithm"] == CryptoAlgorithm.ED25519.value


# ─── 2. INTEGRATION TESTS ─────────────────────────────────────────────────────


def test_automatic_node_pairing_replay_protection_and_least_privilege(tmp_path):
    authority = NodeIdentity(key_path=None)
    worker = NodeIdentity(key_path=None)
    svc = GDPACSService(db_path=str(tmp_path / "node_pair.db"), authority_identity=authority)

    # Least-privilege: requesting node:admin is rejected
    with pytest.raises(GDPACSPairingError):
        svc.pairing.request_node_pairing(
            node_id=worker.node_id,
            ed25519_pubkey=worker.node_id,
            requested_scopes=["node:admin"],
        )

    # Step 1: Request pairing -> receives single-use pairing code + challenge nonce
    req = svc.pairing.request_node_pairing(
        node_id=worker.node_id,
        ed25519_pubkey=worker.node_id,
        requested_scopes=["node:heartbeat", "node:training:participate"],
    )
    assert req["state"] == "CHALLENGE_PENDING"
    challenge_msg = build_node_challenge_message(
        req["request_id"], worker.node_id, req["challenge_nonce"], req["expires_at_epoch"]
    )
    sig = worker.sign_message(challenge_msg)

    # Step 2: Verify challenge-response -> moves to APPROVAL_PENDING
    ver = svc.pairing.verify_node_pairing(
        request_id=req["request_id"],
        node_id=worker.node_id,
        pairing_code=req["pairing_code"],
        challenge_signature=sig,
    )
    assert ver["state"] == "APPROVAL_PENDING"

    # Replay attempt with same pairing code MUST fail
    with pytest.raises(GDPACSPairingError):
        svc.pairing.verify_node_pairing(
            request_id=req["request_id"],
            node_id=worker.node_id,
            pairing_code=req["pairing_code"],
            challenge_signature=sig,
        )

    # Step 3: Admin approves -> NODE_API_KEY issued once & node ACTIVE
    approved = svc.pairing.approve_pairing(req["request_id"], admin_id="admin-01")
    assert approved["state"] == "ACTIVE"
    node_key = approved["credential"]["api_key"]
    assert node_key.startswith("gm_node_")

    # Valid for bound node, rejected for another node (cross-node reuse blocked)
    assert svc.authorize(raw_api_key=node_key, required_scope="node:heartbeat", expected_owner_id=worker.node_id).allowed is True
    assert svc.authorize(raw_api_key=node_key, required_scope="node:heartbeat", expected_owner_id="other-node-id").allowed is False

    # Suspending node immediately blocks its active credential
    svc.pairing.suspend_node(worker.node_id, admin_id="admin-01", reason="MAINTENANCE")
    assert svc.authorize(raw_api_key=node_key, required_scope="node:heartbeat", expected_owner_id=worker.node_id).allowed is False


def _ensure_checkpoint_for_test(ckpt_dir: Path, tmp_path: Path, model_id: str) -> Path:
    """Use real on-disk checkpoint when present; build a valid minimal safetensors checkpoint on CI where weights are gitignored."""
    has_meta = (ckpt_dir / "config.json").is_file() and (ckpt_dir / "tokenizer.json").is_file()
    has_weights = (ckpt_dir / "model.safetensors").is_file() or (ckpt_dir / "model.pt").is_file()
    if has_meta and has_weights:
        return ckpt_dir

    import shutil
    import struct
    from gajahmada_ai.gnnm.config import GNNMConfig
    from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer

    synth = tmp_path / f"ci_ckpt_{model_id}"
    synth.mkdir(parents=True, exist_ok=True)
    if (ckpt_dir / "config.json").is_file():
        shutil.copy2(ckpt_dir / "config.json", synth / "config.json")
    else:
        GNNMConfig(name=model_id, vocab_size=512, d_model=64, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=128).save(
            str(synth / "config.json")
        )
    if (ckpt_dir / "tokenizer.json").is_file():
        shutil.copy2(ckpt_dir / "tokenizer.json", synth / "tokenizer.json")
    else:
        tok = GNNMBPETokenizer()
        tok.train(["GajahMada sovereign AI checkpoint pairing verification corpus."], target_vocab_size=300)
        tok.save(str(synth / "tokenizer.json"))

    hdr = json.dumps({"weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}).encode("utf-8")
    (synth / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + (b"\x00" * 16))
    return synth


@pytest.mark.parametrize(
    "model_id,family,rel_dir",
    [
        ("GNNM-Tiny-01", "GNNM", "models/gnnm-01-tiny"),
        ("BumbleCore-12M", "BUMBLECORE", "models/gnnm-01-12m"),
        ("BumbleCore-300M", "BUMBLECORE", "models/bumblecore-300m-card-sync"),
    ],
)
def test_automatic_model_pairing_real_checkpoints_and_gcid(tmp_path, model_id, family, rel_dir):
    ckpt_dir = _ensure_checkpoint_for_test(REPO_ROOT / rel_dir, tmp_path, model_id)

    svc = GDPACSService(db_path=str(tmp_path / f"model_{model_id}.db"))

    # GCID blocks model:checkpoint:export on inference tier
    with pytest.raises(GDPACSPairingError):
        svc.pairing.request_model_pairing(
            model_id=model_id,
            model_family=family,
            model_version="1.0.0",
            checkpoint_dir=str(ckpt_dir),
            deployment_tier="inference",
            requested_scopes=["model:inference", "model:checkpoint:export"],
        )

    # Valid inference-tier model pairing
    req = svc.pairing.request_model_pairing(
        model_id=model_id,
        model_family=family,
        model_version="1.0.0",
        checkpoint_dir=str(ckpt_dir),
        deployment_tier="inference",
        requested_scopes=["model:inference", "model:health"],
    )
    assert req["state"] == "CHALLENGE_PENDING"
    assert len(req["checkpoint_sha256"]) == 64

    # Wrong checkpoint hash rejected
    with pytest.raises(GDPACSPairingError):
        svc.pairing.verify_model_pairing(
            request_id=req["request_id"],
            model_id=model_id,
            pairing_code=req["pairing_code"],
            checkpoint_sha256="0" * 64,
            runtime_health_verified=True,
        )

    ver = svc.pairing.verify_model_pairing(
        request_id=req["request_id"],
        model_id=model_id,
        pairing_code=req["pairing_code"],
        checkpoint_sha256=req["checkpoint_sha256"],
        runtime_health_verified=True,
    )
    assert ver["state"] == "ACTIVE"
    model_key = ver["credential"]["api_key"]
    assert model_key.startswith("gm_model_")

    # Bound to exact model_id; cross-model access rejected
    assert svc.authorize(raw_api_key=model_key, required_scope="model:inference", model_id=model_id).allowed is True
    assert svc.authorize(raw_api_key=model_key, required_scope="model:inference", model_id="Some-Other-Model").allowed is False
    assert svc.authorize(raw_api_key=model_key, required_scope="model:checkpoint:export", model_id=model_id).allowed is False


def test_distributed_offline_policy_cache_and_revocation_sync(tmp_path):
    authority = NodeIdentity(key_path=None)
    worker = NodeIdentity(key_path=None)
    svc = GDPACSService(db_path=str(tmp_path / "offline.db"), authority_identity=authority, offline_grace_sec=120)

    # Register active node in registry so signed offline claims can be issued
    with svc.credentials._connect() as conn:
        conn.execute(
            """
            INSERT INTO gdpacs_node_registry
                (node_id, ed25519_pubkey, state, scopes_json, created_at, updated_at)
            VALUES (?, ?, 'ACTIVE', '["node:heartbeat"]', '2026-12-07T00:00:00Z', '2026-12-07T00:00:00Z')
            """,
            (worker.node_id, worker.node_id),
        )
        conn.commit()

    created = svc.credentials.create_credential(
        credential_type=CredentialType.NODE_API_KEY,
        owner_identity_type=IdentityType.NODE,
        owner_identity_id=worker.node_id,
        bound_resource_id=worker.node_id,
        scopes=["node:heartbeat"],
        issuer_identity="admin-01",
    )
    cid = created["credential_id"]

    # Sync signed policy v1 to distributed node cache
    bundle_v1 = svc.authz.issue_signed_policy()
    cache = DistributedAuthPolicyCache(authority.node_id)
    synced = cache.sync_signed_policy(bundle_v1)
    assert synced["policy_version"] == 1

    now = bundle_v1["policy"]["issued_at_epoch"]
    # Raw unsigned claims dictionary MUST be rejected
    unsigned_claims = {
        "credential_id": cid,
        "owner_identity_type": "NODE",
        "owner_identity_id": worker.node_id,
        "scopes": ["node:heartbeat"],
        "expires_at_epoch": now + 3600,
    }
    unsigned_res = cache.validate_offline(cached_credential_claims=unsigned_claims, required_scope="node:heartbeat", now_epoch=now + 10)
    assert unsigned_res["authorized"] is False
    assert unsigned_res["code"] == "UNSIGNED_OFFLINE_CLAIMS_REJECTED"

    # Authority-signed offline claims succeed within grace period
    signed_claims = svc.authz.issue_signed_offline_claims(cid)
    assert cache.validate_offline(signed_claims_bundle=signed_claims, required_scope="node:heartbeat", now_epoch=now + 30)["authorized"] is True

    # Offline grace period expiration blocks stale validation
    stale = cache.validate_offline(signed_claims_bundle=signed_claims, required_scope="node:heartbeat", now_epoch=now + 300)
    assert stale["authorized"] is False
    assert stale["code"] == "OFFLINE_GRACE_PERIOD_EXPIRED"

    # Revoke credential, issue v2, sync -> offline cache immediately rejects revoked credential
    svc.credentials.revoke_credential(cid, revoked_by="admin-01", reason="KEY_LEAK")
    bundle_v2 = svc.authz.issue_signed_policy()
    cache.sync_signed_policy(bundle_v2)
    revoked_res = cache.validate_offline(
        signed_claims_bundle=signed_claims,
        required_scope="node:heartbeat",
        now_epoch=bundle_v2["policy"]["issued_at_epoch"] + 5,
    )
    assert revoked_res["authorized"] is False
    assert revoked_res["code"] == "CREDENTIAL_REVOKED_IN_POLICY"

    # Rollback to v1 is rejected
    with pytest.raises(ValueError):
        cache.sync_signed_policy(bundle_v1)


def test_gdpacs_fastapi_routes_query_param_rejection_and_rate_limit(tmp_path):
    authority = NodeIdentity(key_path=None)
    worker = NodeIdentity(key_path=None)
    auth = AuthManager(identity=authority, admin_key_file=str(tmp_path / "admin.key"))
    gdpacs = GDPACSService(db_path=str(tmp_path / "api.db"), authority_identity=authority)

    rt = {"auth": auth, "gdpacs_service": gdpacs, "identity": authority}
    app = FastAPI()
    app.include_router(create_gdpacs_router(lambda: rt, prefix="/api/v2/gdpacs"))
    app.include_router(create_gdpacs_router(lambda: rt, prefix="/api/v1"))
    client = TestClient(app)

    admin_hdr = {"X-API-Key": auth.admin_api_key}

    # Public status endpoint works on both /api/v2/gdpacs and /api/v1
    st = client.get("/api/v2/gdpacs/status")
    assert st.status_code == 200
    assert st.json()["enabled"] is True

    # Node pairing via HTTP (/api/v1/pairing/node/request -> verify -> approve)
    r1 = client.post(
        "/api/v1/pairing/node/request",
        json={"node_id": worker.node_id, "ed25519_pubkey": worker.node_id, "requested_scopes": ["node:heartbeat"]},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    sig = worker.sign_message(
        build_node_challenge_message(d1["request_id"], worker.node_id, d1["challenge_nonce"], d1["expires_at_epoch"])
    )

    r2 = client.post(
        "/api/v1/pairing/node/verify",
        json={
            "request_id": d1["request_id"],
            "node_id": worker.node_id,
            "pairing_code": d1["pairing_code"],
            "challenge_signature": sig,
        },
    )
    assert r2.status_code == 200
    assert r2.json()["state"] == "APPROVAL_PENDING"

    r3 = client.post("/api/v2/gdpacs/admin/pairing/approve", headers=admin_hdr, json={"request_id": d1["request_id"]})
    assert r3.status_code == 200
    node_key = r3.json()["credential"]["api_key"]
    assert node_key.startswith("gm_node_")

    # /auth/validate succeeds with header, fails with query param
    ok_val = client.post(
        "/api/v2/gdpacs/auth/validate",
        headers={"X-API-Key": node_key},
        json={"required_scope": "node:heartbeat", "expected_owner_id": worker.node_id},
    )
    assert ok_val.status_code == 200
    assert ok_val.json()["authorized"] is True

    q_fail = client.post(
        f"/api/v2/gdpacs/auth/validate?api_key={node_key}",
        json={"required_scope": "node:heartbeat"},
    )
    assert q_fail.status_code == 400

    # Signed policy endpoint
    pol = client.get("/api/v2/gdpacs/auth/policy", headers=admin_hdr)
    assert pol.status_code == 200
    assert "signature" in pol.json()

    # Anti-brute-force rate limiting triggers HTTP 429 (> 30 req/min on auth_validate)
    got_429 = False
    for _ in range(35):
        resp = client.post(
            "/api/v2/gdpacs/auth/validate",
            headers={"X-API-Key": node_key},
            json={"required_scope": "node:heartbeat", "expected_owner_id": worker.node_id},
        )
        if resp.status_code == 429:
            got_429 = True
            break
    assert got_429 is True


def test_inference_server_gdpacs_and_legacy_fallback(tmp_path):
    from gajahmada_ai.inference_server.app import InferenceServiceConfig, create_inference_app

    gdpacs = GDPACSService(db_path=str(tmp_path / "infer_gdpacs.db"))
    created = gdpacs.credentials.create_credential(
        credential_type=CredentialType.MODEL_API_KEY,
        owner_identity_type=IdentityType.MODEL,
        owner_identity_id="BumbleCore-12M",
        bound_resource_id="BumbleCore-12M",
        scopes=["model:inference"],
        issuer_identity="admin-01",
    )
    model_key = created["api_key"]

    cfg = InferenceServiceConfig(
        api_key="legacy-secret-key-at-least-16-chars",
        auto_load_on_startup=False,
    )
    app = create_inference_app(config=cfg, runtime=None, gdpacs_service=gdpacs)
    client = TestClient(app)

    # Query param credential is rejected with 400
    r_q = client.get(f"/v1/models?api_key={model_key}")
    assert r_q.status_code == 400

    # Orphan MODEL_API_KEY (model not yet in gdpacs_model_registry) MUST be denied fail-closed (403)
    r_orphan = client.get("/v1/models", headers={"Authorization": f"Bearer {model_key}", "X-Model-Id": "BumbleCore-12M"})
    assert r_orphan.status_code == 403

    # Register ACTIVE BumbleCore-12M record in gdpacs_model_registry
    with gdpacs.credentials._connect() as conn:
        conn.execute(
            """
            INSERT INTO gdpacs_model_registry (
                model_id, model_family, model_version, architecture_json, parameter_count,
                tokenizer_version, checkpoint_sha256, release_manifest_sha256, model_license,
                gcid_status, status, active_credential_id, created_at, updated_at
            ) VALUES ('BumbleCore-12M', 'BUMBLECORE', '1.0.0', '{}', 11240000, 'bpe-v32768', 'a', 'b', 'Apache-2.0', 'ELIGIBLE', 'ACTIVE', ?, '2026-12-07T00:00:00Z', '2026-12-07T00:00:00Z')
            """,
            (created["credential_id"],),
        )
        conn.commit()

    # Valid bound GDPACS MODEL_API_KEY now passes auth
    r_gdpacs = client.get("/v1/models", headers={"Authorization": f"Bearer {model_key}", "X-Model-Id": "BumbleCore-12M"})
    assert r_gdpacs.status_code == 200

    # Wrong model_id is blocked with 403
    r_wrong = client.get("/v1/models", headers={"Authorization": f"Bearer {model_key}", "X-Model-Id": "BumbleCore-300M"})
    assert r_wrong.status_code == 403

    # Legacy GAJAHMADA_INFERENCE_KEY still works 100%
    r_legacy = client.get("/v1/models", headers={"X-Inference-Key": cfg.api_key})
    assert r_legacy.status_code == 200


# ─── 3. MULTI-PROCESS VERIFICATION ────────────────────────────────────────────


def test_multiprocess_independent_worker_pairing_and_revocation(tmp_path):
    """
    Spawns two independent OS worker processes that each generate an Ed25519 identity,
    pair against the shared GDPACS SQLite database, receive bound NODE_API_KEYs,
    and verify cross-node isolation + immediate revocation propagation.
    """
    db_path = str(tmp_path / "mp_gdpacs.db")
    authority_key = str(tmp_path / "authority.pem")
    authority = NodeIdentity(key_path=authority_key)
    svc = GDPACSService(
        db_path=db_path,
        authority_identity=authority,
        auto_approve_least_privilege_nodes=True,
    )

    worker_script = (
        "import json, sys\n"
        "from gajahmada_ai.security.crypto import NodeIdentity\n"
        "from gajahmada_ai.security.gdpacs import GDPACSService, build_node_challenge_message\n"
        "db_path, auth_key, worker_key = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "auth_id = NodeIdentity(key_path=auth_key)\n"
        "worker_id = NodeIdentity(key_path=worker_key)\n"
        "svc = GDPACSService(db_path=db_path, authority_identity=auth_id, auto_approve_least_privilege_nodes=True)\n"
        "req = svc.pairing.request_node_pairing(node_id=worker_id.node_id, ed25519_pubkey=worker_id.node_id, requested_scopes=['node:heartbeat', 'node:discover'])\n"
        "msg = build_node_challenge_message(req['request_id'], worker_id.node_id, req['challenge_nonce'], req['expires_at_epoch'])\n"
        "sig = worker_id.sign_message(msg)\n"
        "res = svc.pairing.verify_node_pairing(request_id=req['request_id'], node_id=worker_id.node_id, pairing_code=req['pairing_code'], challenge_signature=sig)\n"
        "print(json.dumps({'node_id': worker_id.node_id, 'state': res['state'], 'credential_id': res['credential']['credential_id'], 'api_key': res['credential']['api_key']}))\n"
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    p1 = subprocess.Popen(
        [sys.executable, "-c", worker_script, db_path, authority_key, str(tmp_path / "w1.pem")],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    p2 = subprocess.Popen(
        [sys.executable, "-c", worker_script, db_path, authority_key, str(tmp_path / "w2.pem")],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    out1, err1 = p1.communicate(timeout=30)
    out2, err2 = p2.communicate(timeout=30)
    assert p1.returncode == 0, f"Worker 1 failed: {err1}"
    assert p2.returncode == 0, f"Worker 2 failed: {err2}"

    w1 = json.loads(out1.strip())
    w2 = json.loads(out2.strip())
    assert w1["state"] == "ACTIVE"
    assert w2["state"] == "ACTIVE"
    assert w1["node_id"] != w2["node_id"]
    assert w1["api_key"] != w2["api_key"]

    # Cross-node isolation: w1 key works for w1, rejected for w2
    assert svc.authorize(raw_api_key=w1["api_key"], required_scope="node:heartbeat", expected_owner_id=w1["node_id"]).allowed is True
    assert svc.authorize(raw_api_key=w1["api_key"], required_scope="node:heartbeat", expected_owner_id=w2["node_id"]).allowed is False
    assert svc.authorize(raw_api_key=w2["api_key"], required_scope="node:heartbeat", expected_owner_id=w2["node_id"]).allowed is True

    # Revoking worker 1 immediately stops worker 1 without affecting worker 2
    svc.credentials.revoke_credential(w1["credential_id"], revoked_by="admin-01", reason="ROTATION_TEST")
    assert svc.authorize(raw_api_key=w1["api_key"], required_scope="node:heartbeat", expected_owner_id=w1["node_id"]).allowed is False
    assert svc.authorize(raw_api_key=w2["api_key"], required_scope="node:heartbeat", expected_owner_id=w2["node_id"]).allowed is True
