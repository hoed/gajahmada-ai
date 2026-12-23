"""
Cryptographic Contract Test Suite for Node 1 Enrollment Receipts (15 Required Cases + Authority Key Fail-Closed).

Verifies exact compatibility with Node 2 Ed25519 receipt verification hardening:
- RFC 8032 Ed25519
- Raw 32-byte public key, Base64URL without padding
- Raw 64-byte signature, Base64URL without padding
- Canonical JSON: json.dumps(receipt_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
- Authority pinning via GAJAHMADA_AUTHORITY_NODE_ID
- QUARANTINED -> ACTIVE re-signing & poll_enrollment_status() fail-closed verification
- Authority key rotation consistency & Vercel production authority key fail-closed
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Tuple

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from gajahmada_ai.api.gune_routes import create_gune_router
from gajahmada_ai.enrollment.service import GUNEEnrollmentError, GUNEService
from gajahmada_ai.enrollment.storage import GUNEPersistentStore
from gajahmada_ai.enrollment.vercel_adapter import (
    FileBackedVault,
    VercelNodeAdapter,
    verify_enrollment_receipt,
)
from gajahmada_ai.network.discovery import PeerDiscoveryRegistry
from gajahmada_ai.security.crypto import NodeIdentity, _b64url_decode, canonical_json_bytes
from gajahmada_ai.security.gdpacs import CredentialType, GDPACSService, IdentityType


def _build_control_plane(tmp_path: Path, monkeypatch) -> Tuple[TestClient, GUNEService, NodeIdentity, str]:
    monkeypatch.setenv("GAJAHMADA_GUNE_REQUIRE_ADMIN_APPROVAL", "1")
    db_path = str(tmp_path / "receipt_contract.db")
    authority = NodeIdentity(key_path=str(tmp_path / "node1_authority.pem"))
    store = GUNEPersistentStore(db_path=db_path)
    gdpacs = GDPACSService(db_path=db_path, authority_identity=authority, shared_store=store)
    discovery = PeerDiscoveryRegistry()
    gune = GUNEService(
        gdpacs=gdpacs,
        store=store,
        discovery=discovery,
        authority_identity=authority,
        allow_local_endpoints=True,
    )
    admin_cred = gdpacs.credentials.create_credential(
        credential_type=CredentialType.ADMIN_API_KEY,
        owner_identity_type=IdentityType.OPERATOR,
        owner_identity_id="admin-crypto-test",
        bound_resource_id="gune-admin",
        scopes=["admin:nodes", "admin:pairing"],
        issuer_identity="root",
        activate_immediately=True,
    )
    app = FastAPI()
    app.include_router(create_gune_router(lambda: {"gune_service": gune, "gdpacs_service": gdpacs}))
    return TestClient(app), gune, authority, admin_cred["api_key"]


def _enroll_quarantined(
    client: TestClient, authority: NodeIdentity, tmp_path: Path, name: str = "node2"
) -> Tuple[VercelNodeAdapter, NodeIdentity, Dict[str, Any]]:
    node_id = NodeIdentity(key_path=str(tmp_path / f"{name}.pem"))
    vault = FileBackedVault(str(tmp_path / f"{name}_vault.json"))
    adapter = VercelNodeAdapter(
        central_url="http://testserver",
        identity=node_id,
        vault=vault,
        deployment_id=f"dep-{name}",
        fork_repo="hoed/gajahmada-node-2",
        runtime_environment="local",
        allow_local_central=True,
        http_client=client,
        expected_authority_node_id=authority.node_id,
    )
    ver_res = adapter.enroll_or_resume()
    return adapter, node_id, ver_res


def test_01_to_11_receipt_signature_tampering_missing_and_key_checks(tmp_path: Path, monkeypatch):
    """Covers required cases 1..11: valid, invalid sig, 6 tampered fields, missing sig, invalid pubkey, authority mismatch."""
    client, _gune, authority, _admin_key = _build_control_plane(tmp_path, monkeypatch)
    _adapter, node2_id, ver_res = _enroll_quarantined(client, authority, tmp_path)
    envelope = ver_res["enrollment_receipt"]
    body = envelope["receipt"]

    # 1. Valid receipt signature
    verified = verify_enrollment_receipt(
        envelope,
        trusted_authority_node_id=authority.node_id,
        expected_node_id=node2_id.node_id,
        expected_enrollment_id=ver_res["enrollment_id"],
        expected_credential_id=ver_res["credential"]["credential_id"],
        expected_state="QUARANTINED",
    )
    assert verified["receipt_id"] == body["receipt_id"]
    assert len(_b64url_decode(authority.node_id)) == 32
    assert len(_b64url_decode(envelope["signature"])) == 64

    # 2. Invalid signature (flipped byte)
    bad_sig = copy.deepcopy(envelope)
    sig_chars = list(bad_sig["signature"])
    sig_chars[0] = "A" if sig_chars[0] != "A" else "B"
    bad_sig["signature"] = "".join(sig_chars)
    with pytest.raises(RuntimeError, match="AUTHORITY_RECEIPT_SIGNATURE_INVALID"):
        verify_enrollment_receipt(bad_sig, trusted_authority_node_id=authority.node_id, expected_node_id=node2_id.node_id)

    # 3. Modified issuer
    other_auth = NodeIdentity(key_path=None)
    tampered_issuer = copy.deepcopy(envelope)
    tampered_issuer["receipt"]["issuer_node_id"] = other_auth.node_id
    with pytest.raises(RuntimeError, match="AUTHORITY_PIN_MISMATCH"):
        verify_enrollment_receipt(tampered_issuer, trusted_authority_node_id=authority.node_id, expected_node_id=node2_id.node_id)

    # 4. Modified node ID
    tampered_node = copy.deepcopy(envelope)
    tampered_node["receipt"]["node_id"] = other_auth.node_id
    with pytest.raises(RuntimeError, match="RECEIPT_NODE_ID_MISMATCH"):
        verify_enrollment_receipt(tampered_node, trusted_authority_node_id=authority.node_id, expected_node_id=node2_id.node_id)

    # 5. Modified enrollment ID
    tampered_enr = copy.deepcopy(envelope)
    tampered_enr["receipt"]["enrollment_id"] = "genr-tampered0000"
    with pytest.raises(RuntimeError, match="AUTHORITY_RECEIPT_SIGNATURE_INVALID"):
        verify_enrollment_receipt(tampered_enr, trusted_authority_node_id=authority.node_id, expected_node_id=node2_id.node_id)

    # 6. Modified credential ID
    tampered_cred = copy.deepcopy(envelope)
    tampered_cred["receipt"]["credential_id"] = "gcred-tampered0000"
    with pytest.raises(RuntimeError, match="AUTHORITY_RECEIPT_SIGNATURE_INVALID"):
        verify_enrollment_receipt(tampered_cred, trusted_authority_node_id=authority.node_id, expected_node_id=node2_id.node_id)

    # 7. Modified state (QUARANTINED -> ACTIVE forgery)
    tampered_state = copy.deepcopy(envelope)
    tampered_state["receipt"]["state"] = "ACTIVE"
    with pytest.raises(RuntimeError, match="AUTHORITY_RECEIPT_SIGNATURE_INVALID"):
        verify_enrollment_receipt(
            tampered_state,
            trusted_authority_node_id=authority.node_id,
            expected_node_id=node2_id.node_id,
            expected_state="ACTIVE",
        )

    # 8. Modified authorized scopes (privilege escalation)
    tampered_scopes = copy.deepcopy(envelope)
    tampered_scopes["receipt"]["authorized_scopes"] = ["node:heartbeat", "admin:nodes"]
    with pytest.raises(RuntimeError, match="AUTHORITY_RECEIPT_SIGNATURE_INVALID"):
        verify_enrollment_receipt(tampered_scopes, trusted_authority_node_id=authority.node_id, expected_node_id=node2_id.node_id)

    # 9. Missing signature
    missing_sig = {"receipt": copy.deepcopy(body), "signature": ""}
    with pytest.raises(RuntimeError, match="ENROLLMENT_RECEIPT_SIGNATURE_MISSING"):
        verify_enrollment_receipt(missing_sig, trusted_authority_node_id=authority.node_id, expected_node_id=node2_id.node_id)

    # 10. Invalid public key (wrong length & missing pin)
    with pytest.raises(RuntimeError, match="INVALID_AUTHORITY_PUBLIC_KEY"):
        verify_enrollment_receipt(envelope, trusted_authority_node_id="short_not_32_bytes", expected_node_id=node2_id.node_id)
    with pytest.raises(RuntimeError, match="AUTHORITY_PIN_REQUIRED"):
        verify_enrollment_receipt(envelope, trusted_authority_node_id=None, expected_node_id=node2_id.node_id)

    # 11. Authority mismatch (valid 32-byte pubkey, wrong authority)
    with pytest.raises(RuntimeError, match="AUTHORITY_PIN_MISMATCH"):
        verify_enrollment_receipt(envelope, trusted_authority_node_id=other_auth.node_id, expected_node_id=node2_id.node_id)

    # Non-local Central URL without GAJAHMADA_AUTHORITY_NODE_ID must fail closed
    monkeypatch.delenv("GAJAHMADA_AUTHORITY_NODE_ID", raising=False)
    with pytest.raises(RuntimeError, match="AUTHORITY_PIN_REQUIRED"):
        VercelNodeAdapter(
            central_url="https://ai.gajahmada.web.id",
            identity=node2_id,
            runtime_environment="local",
            allow_local_central=False,
            expected_authority_node_id=None,
        )


def test_12_and_13_quarantined_and_active_receipt_lifecycle_and_poll_fail_closed(tmp_path: Path, monkeypatch):
    """Covers required cases 12 & 13: QUARANTINED receipt, ACTIVE re-signed receipt, and poll_enrollment_status() hardening."""
    client, gune, authority, admin_key = _build_control_plane(tmp_path, monkeypatch)
    adapter, node2_id, ver_res = _enroll_quarantined(client, authority, tmp_path)

    # 12. QUARANTINED receipt has minimal scopes & valid signature
    assert ver_res["state"] == "QUARANTINED"
    q_rcpt = ver_res["enrollment_receipt"]["receipt"]
    assert q_rcpt["state"] == "QUARANTINED"
    assert q_rcpt["authorized_scopes"] == ["node:heartbeat"]
    assert len(q_rcpt["pending_scopes"]) >= 1
    assert adapter.poll_enrollment_status()["state"] == "QUARANTINED"

    # Forged ACTIVE status without valid ACTIVE receipt signature must be rejected by poll_enrollment_status()
    orig_request = adapter._request

    def _forged_active_poll(method, path, **kwargs):
        data = orig_request(method, path, **kwargs)
        if path.startswith("/api/v2/nodes/status/"):
            data = copy.deepcopy(data)
            data["state"] = "ACTIVE"
            data["enrollment_receipt"]["receipt"]["state"] = "ACTIVE"
            # Signature still corresponds to QUARANTINED receipt -> MUST fail closed
        return data

    monkeypatch.setattr(adapter, "_request", _forged_active_poll)
    with pytest.raises(RuntimeError, match="AUTHORITY_RECEIPT_SIGNATURE_INVALID"):
        adapter.poll_enrollment_status()
    assert adapter.state == "QUARANTINED"
    monkeypatch.setattr(adapter, "_request", orig_request)

    # 13. Admin approves -> ACTIVE receipt re-signed by authority -> poll verifies & transitions to ACTIVE
    appr = client.post(
        "/api/v2/nodes/approve",
        headers={"X-API-Key": admin_key},
        json={"node_id": node2_id.node_id, "reason": "APPROVED_FOR_CRYPTO_TEST"},
    )
    assert appr.status_code == 200
    appr_data = appr.json()
    assert appr_data["state"] == "ACTIVE"
    assert "enrollment_receipt" in appr_data

    polled = adapter.poll_enrollment_status()
    assert polled["state"] == "ACTIVE"
    assert adapter.state == "ACTIVE"
    a_rcpt = verify_enrollment_receipt(
        polled["enrollment_receipt"],
        trusted_authority_node_id=authority.node_id,
        expected_node_id=node2_id.node_id,
        expected_enrollment_id=adapter.enrollment_id,
        expected_credential_id=adapter.credential_id,
        expected_state="ACTIVE",
    )
    assert a_rcpt["state"] == "ACTIVE"
    assert a_rcpt["pending_scopes"] == []
    assert a_rcpt["approved_by"] == "admin-crypto-test"
    assert set(a_rcpt["authorized_scopes"]) == set(appr_data["authorized_scopes"])

    # Restart recovery re-verifies vaulted ACTIVE receipt (tampering vault receipt fails closed)
    vault_path = tmp_path / "node2_vault.json"
    saved = json.loads(vault_path.read_text(encoding="utf-8"))
    saved[node2_id.node_id]["enrollment_receipt"]["receipt"]["authorized_scopes"].append("admin:root")
    vault_path.write_text(json.dumps(saved), encoding="utf-8")

    restarted = VercelNodeAdapter(
        central_url="http://testserver",
        identity=node2_id,
        vault=FileBackedVault(str(vault_path)),
        deployment_id="dep-node2",
        runtime_environment="local",
        allow_local_central=True,
        http_client=client,
        expected_authority_node_id=authority.node_id,
    )
    with pytest.raises(RuntimeError, match="AUTHORITY_RECEIPT_SIGNATURE_INVALID"):
        restarted.enroll_or_resume()


def test_14_key_rotation_consistency_and_authority_fail_closed(tmp_path: Path, monkeypatch):
    """Covers required case 14: authority key rotation between /verify and /approve + server.py Vercel fail-closed."""
    client, gune, authority_v1, _admin_key = _build_control_plane(tmp_path, monkeypatch)
    _adapter, node2_id, _ver_res = _enroll_quarantined(client, authority_v1, tmp_path)

    # Case 14a: Unrelated authority key swap (not in previous_node_ids) MUST fail closed on approve_node()
    rogue_authority = NodeIdentity(key_path=None)
    gune.authority_identity = rogue_authority
    with pytest.raises(GUNEEnrollmentError) as exc_info:
        gune.approve_node(node_id=node2_id.node_id, admin_id="admin-01")
    assert exc_info.value.code == "AUTHORITY_KEY_ROTATION_MISMATCH"

    # Case 14b: Legitimate authority key rotation (previous_node_ids contains v1) updates issuer_node_id & signs with v2
    authority_v2 = NodeIdentity(key_path=None)
    authority_v2.previous_node_ids.append(authority_v1.node_id)
    gune.authority_identity = authority_v2
    approved = gune.approve_node(node_id=node2_id.node_id, admin_id="admin-01")
    rcpt_env = approved["enrollment_receipt"]
    assert rcpt_env["receipt"]["issuer_node_id"] == authority_v2.node_id
    verify_enrollment_receipt(
        rcpt_env,
        trusted_authority_node_id=authority_v2.node_id,
        expected_node_id=node2_id.node_id,
        expected_state="ACTIVE",
    )

    # Case 14c: server.py MUST fail closed on Vercel without persistent GAJAHMADA_NODE_PRIVATE_KEY_B64/PEM
    import gajahmada_ai.api.server as srv

    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("GAJAHMADA_NODE_PRIVATE_KEY_B64", raising=False)
    monkeypatch.delenv("GAJAHMADA_NODE_PRIVATE_KEY_PEM", raising=False)
    monkeypatch.setattr(srv, "IS_VERCEL", True)
    monkeypatch.setattr(srv, "identity", None)
    monkeypatch.setattr(srv, "gune_service", None)
    monkeypatch.setattr(srv, "authority_identity_error", None)
    srv.ensure_initialized()
    assert srv.identity is None
    assert srv.gune_service is None
    assert srv.authority_identity_error and "AUTHORITY_PRIVATE_KEY_REQUIRED" in srv.authority_identity_error

    # Case 14d: server.py MUST fail closed if GAJAHMADA_AUTHORITY_NODE_ID mismatches loaded private key
    valid_key = NodeIdentity(key_path=None)
    monkeypatch.setenv("GAJAHMADA_NODE_PRIVATE_KEY_B64", valid_key.export_private_key_b64())
    monkeypatch.setenv("GAJAHMADA_AUTHORITY_NODE_ID", NodeIdentity(key_path=None).node_id)
    monkeypatch.setattr(srv, "identity", None)
    monkeypatch.setattr(srv, "gune_service", None)
    monkeypatch.setattr(srv, "authority_identity_error", None)
    srv.ensure_initialized()
    assert srv.gune_service is None
    assert srv.authority_identity_error and "AUTHORITY_NODE_ID_MISMATCH" in srv.authority_identity_error


def test_15_canonical_json_serialization_compatibility_with_node2():
    """Covers required case 15: exact canonical JSON byte parity with Node 2 contract (UTF-8, compact, sorted, non-ASCII)."""
    authority = NodeIdentity(key_path=None)
    subject = NodeIdentity(key_path=None)
    payload = {
        "z_unicode": "Nusantara — Garuda ✓",
        "authorized_scopes": ["node:heartbeat", "node:communication"],
        "capability_version": 1,
        "credential_id": "gcred-abc123",
        "enrollment_id": "genr-abc123",
        "fork_repo": None,
        "issued_at": "2026-12-23T15:30:00+00:00",
        "issuer_node_id": authority.node_id,
        "node_id": subject.node_id,
        "ed25519_pubkey": subject.node_id,
        "state": "ACTIVE",
        "active_flag": True,
    }
    expected_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    actual_bytes = canonical_json_bytes(payload)
    assert actual_bytes == expected_bytes
    assert b"\\u2713" not in actual_bytes  # ensure_ascii=False preserved raw UTF-8

    sig = authority.sign_message(actual_bytes)
    assert "=" not in sig
    assert len(_b64url_decode(sig)) == 64

    # Re-parsed from pretty-printed DB/HTTP JSON must still verify identically
    re_parsed = json.loads(json.dumps(payload, indent=2))
    verify_enrollment_receipt(
        {"receipt": re_parsed, "signature": sig},
        trusted_authority_node_id=authority.node_id,
        expected_node_id=subject.node_id,
        expected_enrollment_id="genr-abc123",
        expected_credential_id="gcred-abc123",
        expected_state="ACTIVE",
    )


def test_16_vercel_readonly_fs_with_missing_authority_key_survives_lifespan_and_fails_closed(
    tmp_path: Path, monkeypatch
):
    """Vercel read-only CWD + missing authority key must NOT crash lifespan (no NodeIdentity() fallback) and must fail-closed on GUNE."""
    import gajahmada_ai.api.server as srv

    ro_dir = tmp_path / "readonly_var_task"
    ro_dir.mkdir(parents=True, exist_ok=True)
    ro_dir.chmod(0o555)
    try:
        monkeypatch.chdir(ro_dir)
        monkeypatch.setenv("VERCEL", "1")
        monkeypatch.delenv("GAJAHMADA_NODE_PRIVATE_KEY_B64", raising=False)
        monkeypatch.delenv("GAJAHMADA_NODE_PRIVATE_KEY_PEM", raising=False)
        monkeypatch.delenv("GAJAHMADA_AUTHORITY_NODE_ID", raising=False)
        monkeypatch.setattr(srv, "IS_VERCEL", True)
        monkeypatch.setattr(srv, "identity", None)
        monkeypatch.setattr(srv, "gdpacs_service", None)
        monkeypatch.setattr(srv, "gune_service", None)
        monkeypatch.setattr(srv, "bitcoin_monitor", None)
        monkeypatch.setattr(srv, "bitcoin_identity_service", None)
        monkeypatch.setattr(srv, "federated_coordinator", None)
        monkeypatch.setattr(srv, "survival_agent", None)
        monkeypatch.setattr(srv, "authority_identity_error", None)

        with TestClient(srv.app) as client:
            live = client.get("/health/live")
            assert live.status_code == 200
            assert live.json()["ok"] is True

            assert srv.identity is None
            assert srv.gune_service is None
            assert srv.gdpacs_service is None
            assert srv.bitcoin_identity_service is None
            assert srv.federated_coordinator is None
            assert srv.authority_identity_error and "AUTHORITY_PRIVATE_KEY_REQUIRED" in srv.authority_identity_error

            # GUNE endpoints fail-closed with 503
            st = client.get("/api/v2/nodes/status", headers={"X-API-Key": srv.auth_manager.admin_api_key})
            assert st.status_code == 503
    finally:
        ro_dir.chmod(0o755)

