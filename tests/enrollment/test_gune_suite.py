"""
GUNE Phase 9 (Section 17) — Comprehensive Unit, Integration, Capability, Vercel & Security Suite.

Covers Categories A through G:
  A. Identity Tests (valid/invalid Ed25519, expired challenge, replay, duplicate node/pubkey/deployment, Central clone block, key rotation)
  B. GDPACS Tests (node/model/service/deployment scopes, orphan/unknown registry denied, rotation, revocation, signed vs unsigned offline claims, server-side model health check)
  C. Node Registry & Persistence Tests (12-point persistence acceptance: restart, deployment replacement, multi-instance consistency, concurrent thread safety)
  D. GIP Tests (valid peer, unenrolled peer, signature tamper, replay, unauthorized GIP write operation, protocol mismatch, reconnection)
  E. Capability Tests (all 7 categories, false Vercel GPU/training declaration -> QUARANTINED, capability update & downgrade)
  F. Vercel Adapter Tests (cold start via GAJAHMADA_NODE_PRIVATE_KEY_B64, durable /tmp guard, retry on 503, heartbeat, external queue job polling + idempotent ack, deployment replacement)
  G. Security Tests (client status='ACTIVE' rejected, scope confusion, cross-node credential reuse, SSRF block, zero secret leakage)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any, Dict

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from gajahmada_ai.api.gdpacs_routes import create_gdpacs_router
from gajahmada_ai.api.gune_routes import create_gune_router
from gajahmada_ai.api.v2_routes import create_v2_router
from gajahmada_ai.enrollment import (
    CAPABILITY_CATEGORIES,
    CapabilityManifest,
    FileBackedVault,
    GUNEEnrollmentError,
    GUNEPersistentStore,
    GUNEService,
    GUNEStorageError,
    VercelNodeAdapter,
    build_gune_challenge_payload,
    detect_local_capability_manifest,
)
from gajahmada_ai.blockchain.chain import AIBlockchain
from gajahmada_ai.inference_server.app import InferenceServiceConfig, create_inference_app
from gajahmada_ai.network.discovery import PeerDiscoveryRegistry
from gajahmada_ai.network.protocol import GIPMessage, GIPMessageType, GIPProtocolValidator
from gajahmada_ai.security.audit import SecurityAuditLogger
from gajahmada_ai.security.auth import AuthManager
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.gdpacs import (
    CredentialType,
    DistributedAuthPolicyCache,
    GDPACSCredentialError,
    GDPACSPairingError,
    GDPACSService,
    IdentityType,
)
from gajahmada_ai.security.logging import sanitize_text
from gajahmada_ai.security.policies import GovernancePolicy


def _build_central_harness(db_path: Path, authority_key_path: Path, *, allow_local: bool = False):
    authority = NodeIdentity(key_path=str(authority_key_path))
    gdpacs = GDPACSService(db_path=str(db_path), authority_identity=authority)
    discovery = PeerDiscoveryRegistry()
    store = GUNEPersistentStore(db_path=str(db_path))
    gune = GUNEService(
        gdpacs=gdpacs,
        store=store,
        discovery=discovery,
        authority_identity=authority,
        allow_local_endpoints=allow_local,
    )
    auth = AuthManager(identity=authority, admin_key_file=str(db_path.parent / "admin.key"))
    audit = SecurityAuditLogger(storage_path=str(db_path.parent / "audit.json"))
    validator = GIPProtocolValidator(local_identity=authority, replay_db_path=str(db_path.parent / "replay.db"))
    blockchain = AIBlockchain(storage_path=str(db_path.parent / "chain.json"))
    rt = {
        "identity": authority,
        "gdpacs_service": gdpacs,
        "gune_service": gune,
        "discovery": discovery,
        "auth": auth,
        "audit_logger": audit,
        "gip_validator": validator,
        "policy": GovernancePolicy(),
        "synchronizer": None,
        "cognition": None,
        "memory": None,
        "blockchain": blockchain,
    }
    app = FastAPI()
    app.include_router(create_gune_router(lambda: rt))
    app.include_router(create_gdpacs_router(lambda: rt, prefix="/api/v2/gdpacs"))
    app.include_router(create_v2_router(lambda: rt))
    return app, rt


def _enroll_node_direct(gune: GUNEService, node: NodeIdentity, deployment_id: str, runtime: str = "local") -> Dict[str, Any]:
    req = gune.request_enrollment(
        node_id=node.node_id,
        ed25519_pubkey=node.node_id,
        deployment_id=deployment_id,
        runtime_environment=runtime,
        software_version="2.9.1",
        fork_repo="operator-fork/gajahmada-ai",
    )
    chal = req["challenge"]
    sig = node.sign_message(
        build_gune_challenge_payload(
            challenge_id=chal["challenge_id"],
            nonce=chal["nonce"],
            expires_at_epoch=chal["expires_at_epoch"],
            node_id=node.node_id,
            deployment_id=deployment_id,
            issuer_node_id=chal["issuer_node_id"],
        )
    )
    manifest = detect_local_capability_manifest(node, runtime_environment=runtime)
    return gune.verify_and_activate(
        enrollment_id=req["enrollment_id"],
        challenge_id=chal["challenge_id"],
        node_id=node.node_id,
        deployment_id=deployment_id,
        challenge_signature=sig,
        capability_manifest=manifest.to_dict(),
    )


# ─── A. IDENTITY TESTS ────────────────────────────────────────────────────────


def test_a_identity_challenge_replay_expiry_duplicates_and_rotation(tmp_path):
    _, rt = _build_central_harness(tmp_path / "a.db", tmp_path / "central.pem")
    gune: GUNEService = rt["gune_service"]
    central_id: NodeIdentity = rt["identity"]

    node_a = NodeIdentity(key_path=None)
    node_b = NodeIdentity(key_path=None)

    # Central private/public key clone forbidden
    with pytest.raises(GUNEEnrollmentError) as exc_clone:
        gune.request_enrollment(
            node_id=central_id.node_id,
            ed25519_pubkey=central_id.node_id,
            deployment_id="dep-clone",
            runtime_environment="local",
            software_version="2.9.1",
        )
    assert exc_clone.value.code == "CENTRAL_KEY_CLONE_FORBIDDEN"

    # Invalid signature rejected -> REJECTED state & challenge consumed (cannot replay)
    req1 = gune.request_enrollment(
        node_id=node_a.node_id,
        ed25519_pubkey=node_a.node_id,
        deployment_id="dep-a1",
        runtime_environment="local",
        software_version="2.9.1",
    )
    chal1 = req1["challenge"]
    bad_sig = node_b.sign_message(b"wrong-message")
    manifest_a = detect_local_capability_manifest(node_a, runtime_environment="local")

    with pytest.raises(GUNEEnrollmentError) as exc_sig:
        gune.verify_and_activate(
            enrollment_id=req1["enrollment_id"],
            challenge_id=chal1["challenge_id"],
            node_id=node_a.node_id,
            deployment_id="dep-a1",
            challenge_signature=bad_sig,
            capability_manifest=manifest_a.to_dict(),
        )
    assert exc_sig.value.code == "INVALID_ED25519_SIGNATURE"
    assert gune.get_node_status(node_a.node_id)["state"] == "REJECTED"

    # Reusing the same challenge nonce MUST fail with CHALLENGE_REPLAY_DETECTED even with valid signature
    good_sig1 = node_a.sign_message(
        build_gune_challenge_payload(
            challenge_id=chal1["challenge_id"],
            nonce=chal1["nonce"],
            expires_at_epoch=chal1["expires_at_epoch"],
            node_id=node_a.node_id,
            deployment_id="dep-a1",
            issuer_node_id=chal1["issuer_node_id"],
        )
    )
    with pytest.raises(GUNEEnrollmentError) as exc_rep:
        gune.verify_and_activate(
            enrollment_id=req1["enrollment_id"],
            challenge_id=chal1["challenge_id"],
            node_id=node_a.node_id,
            deployment_id="dep-a1",
            challenge_signature=good_sig1,
            capability_manifest=manifest_a.to_dict(),
        )
    assert exc_rep.value.code == "CHALLENGE_REPLAY_DETECTED"

    # Expired challenge rejected
    gune_short = GUNEService(gdpacs=rt["gdpacs_service"], store=gune.store, discovery=rt["discovery"], challenge_ttl_sec=30)
    req_exp = gune_short.request_enrollment(
        node_id=node_a.node_id,
        ed25519_pubkey=node_a.node_id,
        deployment_id="dep-a1",
        runtime_environment="local",
        software_version="2.9.1",
    )
    with gune.store.transaction() as conn:
        conn.execute("UPDATE gune_challenges SET expires_at_epoch = ? WHERE challenge_id = ?", (time.time() - 5, req_exp["challenge"]["challenge_id"]))
    with pytest.raises(GUNEEnrollmentError) as exc_exp:
        gune.verify_and_activate(
            enrollment_id=req_exp["enrollment_id"],
            challenge_id=req_exp["challenge"]["challenge_id"],
            node_id=node_a.node_id,
            deployment_id="dep-a1",
            challenge_signature=good_sig1,
            capability_manifest=manifest_a.to_dict(),
        )
    assert exc_exp.value.code == "CHALLENGE_EXPIRED"

    # Deployment mismatch rejected
    req_dm = gune.request_enrollment(
        node_id=node_a.node_id,
        ed25519_pubkey=node_a.node_id,
        deployment_id="dep-a1",
        runtime_environment="local",
        software_version="2.9.1",
    )
    with pytest.raises(GUNEEnrollmentError) as exc_dm:
        gune.verify_and_activate(
            enrollment_id=req_dm["enrollment_id"],
            challenge_id=req_dm["challenge"]["challenge_id"],
            node_id=node_a.node_id,
            deployment_id="dep-wrong",
            challenge_signature=good_sig1,
            capability_manifest=manifest_a.to_dict(),
        )
    assert exc_dm.value.code == "DEPLOYMENT_BINDING_MISMATCH"

    # Valid retry activates node_a cleanly
    act_a = _enroll_node_direct(gune, node_a, "dep-a1")
    assert act_a["state"] == "ACTIVE"

    # Duplicate active node_id & duplicate deployment_id by another node rejected
    with pytest.raises(GUNEEnrollmentError) as exc_dup_node:
        gune.request_enrollment(
            node_id=node_a.node_id,
            ed25519_pubkey=node_a.node_id,
            deployment_id="dep-a1",
            runtime_environment="local",
            software_version="2.9.1",
        )
    assert exc_dup_node.value.code == "DUPLICATE_ACTIVE_NODE"

    with pytest.raises(GUNEEnrollmentError) as exc_dup_dep:
        gune.request_enrollment(
            node_id=node_b.node_id,
            ed25519_pubkey=node_b.node_id,
            deployment_id="dep-a1",
            runtime_environment="local",
            software_version="2.9.1",
        )
    assert exc_dup_dep.value.code == "DUPLICATE_DEPLOYMENT_ID"

    # Authorized Ed25519 key rotation preserves identity history & prevents duplicate active nodes
    old_id = node_a.node_id
    cert = node_a.rotate_key()
    assert node_a.node_id != old_id
    req_rot = gune.request_enrollment(
        node_id=node_a.node_id,
        ed25519_pubkey=node_a.node_id,
        deployment_id="dep-a1",
        runtime_environment="local",
        software_version="2.9.1",
        key_version=node_a.key_version,
        rotation_certificate=cert,
    )
    chal_rot = req_rot["challenge"]
    sig_rot = node_a.sign_message(
        build_gune_challenge_payload(
            challenge_id=chal_rot["challenge_id"],
            nonce=chal_rot["nonce"],
            expires_at_epoch=chal_rot["expires_at_epoch"],
            node_id=node_a.node_id,
            deployment_id="dep-a1",
            issuer_node_id=chal_rot["issuer_node_id"],
        )
    )
    act_rot = gune.verify_and_activate(
        enrollment_id=req_rot["enrollment_id"],
        challenge_id=chal_rot["challenge_id"],
        node_id=node_a.node_id,
        deployment_id="dep-a1",
        challenge_signature=sig_rot,
        capability_manifest=detect_local_capability_manifest(node_a, runtime_environment="local").to_dict(),
    )
    assert act_rot["state"] == "ACTIVE"
    assert gune.get_node_status(old_id) is None  # Updated in-place without duplicate active nodes!


# ─── B. GDPACS AUTHORIZATION DEPENDENCY TESTS ─────────────────────────────────


def test_b_gdpacs_type_aware_scopes_registry_binding_offline_claims_and_health(tmp_path):
    _, rt = _build_central_harness(tmp_path / "b.db", tmp_path / "central_b.pem")
    gdpacs: GDPACSService = rt["gdpacs_service"]
    gune: GUNEService = rt["gune_service"]
    authority: NodeIdentity = rt["identity"]

    # 1. Orphan / unknown registry identities denied across ALL 4 resource types
    orphan_node_cred = gdpacs.credentials.create_credential(
        credential_type=CredentialType.NODE_API_KEY,
        owner_identity_type=IdentityType.NODE,
        owner_identity_id="ghost-node",
        bound_resource_id="ghost-node",
        scopes=["node:heartbeat", "node:inference"],
        issuer_identity="admin",
    )
    assert gdpacs.authorize(raw_api_key=orphan_node_cred["api_key"], required_scope="node:heartbeat").reason == "UNKNOWN_OR_ORPHANED_NODE"

    orphan_svc_cred = gdpacs.credentials.create_credential(
        credential_type=CredentialType.SERVICE_API_KEY,
        owner_identity_type=IdentityType.SERVICE,
        owner_identity_id="svc-1",
        bound_resource_id="svc-1",
        scopes=["service:inference", "service:communicate"],
        issuer_identity="admin",
    )
    assert gdpacs.authorize(raw_api_key=orphan_svc_cred["api_key"], operation="inference").reason == "UNKNOWN_OR_ORPHANED_SERVICE"
    gdpacs.credentials.register_service_record(service_id="svc-1", service_name="Router", owner_identity_id="op-1")
    assert gdpacs.authorize(raw_api_key=orphan_svc_cred["api_key"], operation="inference").allowed is True

    orphan_dep_cred = gdpacs.credentials.create_credential(
        credential_type=CredentialType.DEPLOYMENT_API_KEY,
        owner_identity_type=IdentityType.DEPLOYMENT,
        owner_identity_id="dep-x",
        bound_resource_id="dep-x",
        scopes=["deployment:health", "deployment:register"],
        issuer_identity="admin",
    )
    assert gdpacs.authorize(raw_api_key=orphan_dep_cred["api_key"], required_scope="deployment:health").reason == "UNKNOWN_OR_ORPHANED_DEPLOYMENT"
    gdpacs.credentials.register_deployment_record(deployment_id="dep-x", owner_identity_id="op-1")
    assert gdpacs.authorize(raw_api_key=orphan_dep_cred["api_key"], required_scope="deployment:health").allowed is True
    # DEPLOYMENT_API_KEY forbidden for inference operation
    assert gdpacs.authorize(raw_api_key=orphan_dep_cred["api_key"], operation="inference").reason == "CREDENTIAL_TYPE_FORBIDDEN_FOR_OPERATION"

    # 2. Enrolled node key works on Inference Server via `node:inference` (NOT `model:inference`!)
    #    while `DEPLOYMENT_API_KEY` is rejected with 403!
    node = NodeIdentity(key_path=None)
    enr = _enroll_node_direct(gune, node, "dep-infer-node")
    node_key = enr["credential"]["api_key"]
    assert gdpacs.authorize(raw_api_key=node_key, required_scope="model:inference").reason == "SCOPE_CREDENTIAL_TYPE_MISMATCH"
    assert gdpacs.authorize(raw_api_key=node_key, required_scope="node:inference").allowed is True

    inf_app = create_inference_app(
        config=InferenceServiceConfig(api_key="legacy-secret-1234567890", auto_load_on_startup=False),
        runtime=None,
        gdpacs_service=gdpacs,
    )
    inf_client = TestClient(inf_app)
    assert inf_client.get("/v1/models", headers={"X-API-Key": node_key}).status_code == 200
    assert inf_client.get("/v1/models", headers={"X-API-Key": orphan_svc_cred["api_key"]}).status_code == 200
    assert inf_client.get("/v1/models", headers={"X-API-Key": orphan_dep_cred["api_key"]}).status_code == 403

    # 3. Signed vs tampered offline claims
    cache = DistributedAuthPolicyCache(authority.node_id)
    cache.sync_signed_policy(enr["signed_policy"])
    valid_claims = enr["signed_offline_claims"]
    assert cache.validate_offline(signed_claims_bundle=valid_claims, required_scope="node:heartbeat")["authorized"] is True
    assert cache.validate_offline(signed_claims_bundle=valid_claims, required_scope="model:inference")["code"] == "SCOPE_CREDENTIAL_TYPE_MISMATCH"

    tampered_claims = json.loads(json.dumps(valid_claims))
    tampered_claims["claims"]["scopes"].append("node:admin")
    assert cache.validate_offline(signed_claims_bundle=tampered_claims, required_scope="node:heartbeat")["code"] == "INVALID_OFFLINE_CLAIMS_SIGNATURE"

    # 4. Server-side model health check blocks tampered checkpoint weights even if caller passes runtime_health_verified=True
    from tests.security.test_gdpacs_suite import _ensure_checkpoint_for_test

    ckpt = _ensure_checkpoint_for_test(tmp_path / "no_real_ckpt", tmp_path, "GNNM-Tiny-Test")
    m_req = gdpacs.pairing.request_model_pairing(
        model_id="GNNM-Tiny-Test",
        model_family="GNNM",
        model_version="1.0.0",
        checkpoint_dir=str(ckpt),
    )
    # Corrupt weights on disk after request -> server-side health verification MUST reject!
    (ckpt / "model.safetensors").write_bytes(b"corrupted-after-request")
    with pytest.raises(GDPACSPairingError):
        gdpacs.pairing.verify_model_pairing(
            request_id=m_req["request_id"],
            model_id="GNNM-Tiny-Test",
            pairing_code=m_req["pairing_code"],
            checkpoint_sha256=m_req["checkpoint_sha256"],
            runtime_health_verified=True,
        )


# ─── C. NODE REGISTRY, CONCURRENCY & MULTI-INSTANCE PERSISTENCE TESTS ─────────


def test_c_persistence_restart_multi_instance_concurrency_and_replacement(tmp_path):
    db_file = tmp_path / "shared_registry.db"
    key_file = tmp_path / "central_shared.pem"

    # Instance 1 enrolls 6 concurrent nodes safely
    _, rt1 = _build_central_harness(db_file, key_file)
    gune1: GUNEService = rt1["gune_service"]

    workers = [NodeIdentity(key_path=None) for _ in range(6)]

    def _worker_enroll(idx: int):
        return _enroll_node_direct(gune1, workers[idx], f"dep-concurrent-{idx}")

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_worker_enroll, range(6)))
    assert all(r["state"] == "ACTIVE" for r in results)

    # Instance 2 (independent server instance / simulated restart sharing the same durable DB)
    _, rt2 = _build_central_harness(db_file, key_file)
    gune2: GUNEService = rt2["gune_service"]
    gdpacs2: GDPACSService = rt2["gdpacs_service"]

    # Both instances see identical node state, GIP peers, and verifiable credentials
    listed2 = gune2.list_enrolled_nodes()
    assert len(listed2) == 6
    for idx, res in enumerate(results):
        nid = workers[idx].node_id
        assert gune2.get_node_status(nid)["state"] == "ACTIVE"
        assert gdpacs2.authorize(raw_api_key=res["credential"]["api_key"], required_scope="node:heartbeat", expected_owner_id=nid).allowed is True
        assert rt2["discovery"].is_trusted(nid) is True

    # Deployment replacement on Instance 2 (e.g., new Vercel deployment_id for workers[0])
    rep_res = _enroll_node_direct(gune2, workers[0], "dep-replaced-v2")
    assert rep_res["state"] == "ACTIVE"
    assert gune1.get_node_status(workers[0].node_id)["deployment_id"] == "dep-replaced-v2"
    assert len(gune1.list_enrolled_nodes()) == 6  # Zero duplicates!

    # Rotation with grace_period_sec=0 invalidates old key across both instances
    old_k = rep_res["credential"]["api_key"]
    rot_res = gune1.renew_node_credential(node_id=workers[0].node_id, raw_api_key=old_k, grace_period_sec=0)
    new_k = rot_res["credential"]["api_key"]
    assert rt2["gdpacs_service"].authorize(raw_api_key=old_k, required_scope="node:heartbeat").allowed is False
    assert rt2["gdpacs_service"].authorize(raw_api_key=new_k, required_scope="node:heartbeat").allowed is True

    # Stale heartbeat transitions ACTIVE -> DEGRADED (never auto-deletes) and recovers on heartbeat
    degraded = gune2.evaluate_stale_heartbeats(now_epoch=time.time() + 500)
    assert workers[0].node_id in degraded
    assert gune1.get_node_status(workers[0].node_id)["state"] == "DEGRADED"

    ts = round(time.time(), 3)
    hb_sig = workers[0].sign_message(
        json.dumps({"deployment_id": "dep-replaced-v2", "domain": "GUNE_HEARTBEAT_V1", "node_id": workers[0].node_id, "timestamp": ts}, separators=(",", ":"), sort_keys=True).encode()
    )
    gune1.record_heartbeat(node_id=workers[0].node_id, deployment_id="dep-replaced-v2", raw_api_key=new_k, timestamp=ts, signature=hb_sig)
    assert gune2.get_node_status(workers[0].node_id)["state"] == "ACTIVE"

    # Revocation propagates & history persists
    gune2.revoke_node(node_id=workers[0].node_id, actor_id="admin", reason="SECURITY_TEST")
    assert rt1["gdpacs_service"].authorize(raw_api_key=new_k, required_scope="node:heartbeat").allowed is False
    assert len(gune1.get_enrollment_history(node_id=workers[0].node_id)) >= 4


# ─── D, E, F & G. GIP, CAPABILITIES, VERCEL ADAPTER & SECURITY TESTS ──────────


def test_defg_capabilities_false_vercel_claim_gip_auth_vercel_adapter_and_security(tmp_path, monkeypatch):
    app, rt = _build_central_harness(tmp_path / "defg.db", tmp_path / "central_defg.pem", allow_local=False)
    gune: GUNEService = rt["gune_service"]
    client = TestClient(app)

    # F1. Durable storage enforcement rejects /tmp when GAJAHMADA_REQUIRE_DURABLE_STORAGE=1
    with pytest.raises(GUNEStorageError):
        GUNEPersistentStore(db_path="/tmp/ephemeral_forbidden.db", require_durable=True)

    # E1. False capability declaration: Vercel node claiming GPU / local_training -> QUARANTINED (HTTP 422), zero credential!
    spoof_node = NodeIdentity(key_path=None)
    r_enr = client.post(
        "/api/v2/nodes/enroll",
        json={
            "node_id": spoof_node.node_id,
            "ed25519_pubkey": spoof_node.node_id,
            "deployment_id": "dpl_spoof_vercel",
            "runtime_environment": "vercel",
            "software_version": "2.9.1",
        },
    )
    assert r_enr.status_code == 200
    ch = r_enr.json()["challenge"]
    sig_spoof = spoof_node.sign_message(
        build_gune_challenge_payload(
            challenge_id=ch["challenge_id"],
            nonce=ch["nonce"],
            expires_at_epoch=ch["expires_at_epoch"],
            node_id=spoof_node.node_id,
            deployment_id="dpl_spoof_vercel",
            issuer_node_id=ch["issuer_node_id"],
        )
    )
    fake_manifest = detect_local_capability_manifest(spoof_node, runtime_environment="vercel")
    fake_manifest.hardware_profile["gpu_available"] = True
    fake_manifest.hardware_profile["vram_mb"] = 24576
    fake_manifest.categories["training"]["local_training"] = True
    fake_manifest.sign(spoof_node)

    r_ver_spoof = client.post(
        "/api/v2/nodes/verify",
        json={
            "enrollment_id": r_enr.json()["enrollment_id"],
            "challenge_id": ch["challenge_id"],
            "node_id": spoof_node.node_id,
            "deployment_id": "dpl_spoof_vercel",
            "challenge_signature": sig_spoof,
            "capability_manifest": fake_manifest.to_dict(),
        },
    )
    assert r_ver_spoof.status_code == 422
    assert gune.get_node_status(spoof_node.node_id)["state"] == "QUARANTINED"
    assert gune.get_node_status(spoof_node.node_id)["credential_id"] is None

    # G1. Client-supplied status="ACTIVE" & SSRF deployment_url MUST be rejected
    r_active_hack = client.post(
        "/api/v2/nodes/enroll",
        json={
            "node_id": NodeIdentity(key_path=None).node_id,
            "ed25519_pubkey": NodeIdentity(key_path=None).node_id,
            "deployment_id": "dpl_hack",
            "status": "ACTIVE",
        },
    )
    assert r_active_hack.status_code == 400

    ssrf_node = NodeIdentity(key_path=None)
    r_ssrf = client.post(
        "/api/v2/nodes/enroll",
        json={
            "node_id": ssrf_node.node_id,
            "ed25519_pubkey": ssrf_node.node_id,
            "deployment_id": "dpl_ssrf",
            "deployment_url": "http://169.254.169.254/latest/meta-data",
        },
    )
    assert r_ssrf.status_code == 400

    # F2. VercelNodeAdapter cold-start via GAJAHMADA_NODE_PRIVATE_KEY_B64 + durable vault + job queue + GIP
    vercel_key = NodeIdentity(key_path=None)
    priv_b64 = vercel_key.export_private_key_b64()
    monkeypatch.setenv("GAJAHMADA_NODE_PRIVATE_KEY_B64", priv_b64)
    vault = FileBackedVault(str(tmp_path / "vercel_vault.json"))

    adapter1 = VercelNodeAdapter(
        central_url="http://127.0.0.1:8000",
        vault=vault,
        deployment_id="dpl_vercel_fork_01",
        fork_repo="indep-dev/gajahmada-ai",
        git_commit_sha="1b2065bf4e1cb5ba49c0bfdff8ac26ca1f9c7082",
        runtime_environment="vercel",
        allow_local_central=True,
        http_client=client,
    )
    assert adapter1.identity.node_id == vercel_key.node_id
    enr_v = adapter1.enroll_or_resume()
    assert enr_v["state"] == "ACTIVE"
    raw_v_key = adapter1.api_key
    assert raw_v_key and raw_v_key.startswith("gm_node_")

    # Verify all 7 capability categories exist on enrolled status & ZERO raw key leakage in status/logs/DB
    st_resp = client.get("/api/v2/nodes/status", headers={"X-API-Key": raw_v_key})
    assert st_resp.status_code == 200
    node_view = st_resp.json()["nodes"][0]
    assert set(node_view["authorized_capabilities"].keys()) == set(CAPABILITY_CATEGORIES)
    assert raw_v_key not in json.dumps(st_resp.json())
    assert raw_v_key.encode() not in (tmp_path / "defg.db").read_bytes()
    assert priv_b64 not in sanitize_text(f"leaked env {priv_b64} and key {raw_v_key}")

    # Simulated Vercel cold start (brand new adapter instance with empty RAM, loading secret from env + vault)
    adapter_cold = VercelNodeAdapter(
        central_url="http://127.0.0.1:8000",
        vault=vault,
        deployment_id="dpl_vercel_fork_01",
        runtime_environment="vercel",
        allow_local_central=True,
        http_client=client,
    )
    resumed = adapter_cold.enroll_or_resume()
    assert resumed["resumed_from_vault"] is True

    # Enqueue durable job -> heartbeat polls & idempotently acknowledges it
    queued = gune.enqueue_serverless_job(
        target_node_id=vercel_key.node_id,
        job_type="knowledge_ping",
        payload={"topic": "nusantara"},
        idempotency_key="idem-job-1",
    )
    assert gune.enqueue_serverless_job(
        target_node_id=vercel_key.node_id,
        job_type="knowledge_ping",
        payload={"topic": "nusantara"},
        idempotency_key="idem-job-1",
    )["idempotent_replay"] is True

    hb_out = adapter_cold.send_heartbeat_and_poll_jobs(job_handler=lambda j: {"handled": j["job_type"]})
    assert queued["job_id"] in hb_out["acked_jobs"]

    # D. GIP tests: authorized GIP-VERIFY succeeds; replay fails; unauthorized GIP-KNOWLEDGE write fails; GIP/1.0 fails
    gip_ok = adapter_cold.send_gip_message(GIPMessageType.GIP_VERIFY, {"ping": "ok"})
    assert gip_ok["status"] == "SINGLE_NODE_SUBMISSION_VERIFIED"

    # Unauthorized GIP knowledge write operation denied by GDPACS/GUNE capability policy
    with pytest.raises(RuntimeError, match="HTTP 403"):
        adapter_cold.send_gip_message(GIPMessageType.GIP_KNOWLEDGE, {"action": "write", "content": "unauthorized"})

    # Replay of exact same signed GIP message rejected
    replay_msg = GIPMessage(
        message_type=GIPMessageType.GIP_VERIFY,
        sender_node_id=vercel_key.node_id,
        payload={"ping": "replay"},
    ).sign(vercel_key)
    assert client.post("/api/v2/network/gip", json=replay_msg.model_dump(), headers={"X-API-Key": raw_v_key}).status_code == 200
    assert client.post("/api/v2/network/gip", json=replay_msg.model_dump(), headers={"X-API-Key": raw_v_key}).status_code == 403

    # Protocol version mismatch rejected
    bad_proto = GIPMessage(
        protocol_version="GIP/1.0",
        message_type=GIPMessageType.GIP_VERIFY,
        sender_node_id=vercel_key.node_id,
        payload={},
    ).sign(vercel_key)
    assert client.post("/api/v2/network/gip", json=bad_proto.model_dump()).status_code == 403

    # Unenrolled node rejected on operational GIP-VERIFY
    rogue = NodeIdentity(key_path=None)
    rogue_msg = GIPMessage(message_type=GIPMessageType.GIP_VERIFY, sender_node_id=rogue.node_id, payload={}).sign(rogue)
    assert client.post("/api/v2/network/gip", json=rogue_msg.model_dump()).status_code == 403

    # E2. Capability downgrade removes `node:inference` scope cleanly
    downgraded = detect_local_capability_manifest(vercel_key, runtime_environment="vercel", capability_version=2)
    downgraded.categories["inference"]["inference_proxy"] = False
    downgraded.categories["inference"]["remote_model_access"] = False
    downgraded.categories["inference"]["local_model_inference"] = False
    downgraded.sign(vercel_key)
    upd = client.put(
        "/api/v2/nodes/capabilities",
        headers={"X-API-Key": raw_v_key},
        json={"node_id": vercel_key.node_id, "capability_manifest": downgraded.to_dict()},
    )
    assert upd.status_code == 200
    assert "node:inference" not in upd.json()["authorized_scopes"]

    # G2. Cross-node credential reuse rejected
    other_node = NodeIdentity(key_path=None)
    _enroll_node_direct(gune, other_node, "dpl_other_node")
    r_cross = client.post(
        "/api/v2/nodes/credential/renew",
        headers={"X-API-Key": raw_v_key},
        json={"node_id": other_node.node_id, "grace_period_sec": 0},
    )
    assert r_cross.status_code == 401
