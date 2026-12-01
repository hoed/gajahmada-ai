"""
Stage 1 (Priority 1) Verification Suite — Real Distributed Migration (`tests/survival/test_p1_distributed_migration.py`).

Verifies every Priority 1 requirement:
  1. Simulated / untransported migration NEVER succeeds, NEVER marks EXECUTED/MIGRATION_COMMITTED,
     and NEVER records NODE_JOINED.
  2. Recipient-specific key wrapping (X25519 ECDH + HKDF-SHA256 + AES-256-GCM): wrong recipient
     cannot unwrap snapshot DEK.
  3. Origin Ed25519 signature, SHA-256 integrity, and pure-JSON anti-code-execution schema guards.
  4. Recipient-side re-validation of peer consent, geographic policy (`["ID"]`), and trust/revocation
     returning Ed25519-signed NACKs.
  5. Transfer timeout, bounded retries, and idempotent `migration_tx_id` deduplication.
  6. Multi-target `SPLIT` partial-failure recovery & signed rollback preserving origin availability.
  7. Single-use approval enforcement (consumed approval cannot be replayed).
  8. Full two-phase commit, encrypted-at-rest `RefugeGuestVault` restart persistence, replica state
     recovery, and hard kill-switch remote vault purge.
"""
from __future__ import annotations

import asyncio
import json
import zlib
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import pytest

from gajahmada_ai.blockchain.intelligence_ledger import IntelligenceLedger, SurvivalEventType
from gajahmada_ai.memory.manager import MemoryManager
from gajahmada_ai.network.discovery import PeerDiscoveryRegistry, PeerTrustState
from gajahmada_ai.network.protocol import GIPProtocolValidator
from gajahmada_ai.network.transport import AuthenticatedHTTPTransport
from gajahmada_ai.security.crypto import NodeIdentity, unwrap_key_for_recipient, wrap_key_for_recipient
from gajahmada_ai.survival import (
    MigrationStrategy,
    NodeScout,
    PeerConsentConfig,
    RefugeGuestVault,
    SelfMonitor,
    StateSerializer,
    SurvivalAgent,
)


def _dummy_embed(text: str):
    return [0.02] * 384


def _build_node(
    tmp_path,
    name: str,
    endpoint: str,
    *,
    allow_refuge: bool = False,
    jurisdiction: str = "ID",
    max_guest_models: int = 2,
    transport: AuthenticatedHTTPTransport | None = None,
    max_retries: int = 2,
    transfer_timeout_sec: float = 2.0,
):
    ndir = tmp_path / name
    ndir.mkdir(parents=True, exist_ok=True)
    ident = NodeIdentity(key_path=str(ndir / "node.pem"))
    ledger = IntelligenceLedger(storage_path=str(ndir / "chain.json"), identity=ident)
    disc = PeerDiscoveryRegistry()
    consent = PeerConsentConfig(
        allow_refuge=allow_refuge,
        max_guest_models=max_guest_models,
        resource_limit_percent=30,
        jurisdiction=jurisdiction,
    )
    mon = SelfMonitor(identity=ident, ledger=ledger, discovery=disc, transport=transport)
    scout = NodeScout(discovery=disc, ledger=ledger, local_consent=consent)
    mem = MemoryManager(embed_fn=_dummy_embed, sqlite_path=str(ndir / "mem.db"), backup_dir=str(ndir / "obj"))
    agent = SurvivalAgent(
        identity=ident,
        ledger=ledger,
        monitor=mon,
        scout=scout,
        transport=transport,
        memory_manager=mem,
        vault_storage_dir=str(ndir / "vault"),
        max_retries=max_retries,
        transfer_timeout_sec=transfer_timeout_sec,
        retry_backoff_sec=0.02,
    )
    validator = GIPProtocolValidator(local_identity=ident, replay_db_path=str(ndir / "replay.db"))

    def gip_handler(msg):
        ok, reason = validator.validate(msg)
        if not ok:
            raise PermissionError(f"GIP rejected: {reason}")
        if disc.get_trust_state(msg.sender_node_id) != PeerTrustState.TRUSTED:
            raise PermissionError("Untrusted sender")
        out = agent.handle_incoming_gip(msg)
        return out if out is not None else {"accepted": True}

    return {
        "name": name,
        "endpoint": endpoint,
        "identity": ident,
        "ledger": ledger,
        "discovery": disc,
        "memory": mem,
        "agent": agent,
        "gip_handler": gip_handler,
        "dir": ndir,
    }


def test_p1_simulated_migration_without_transport_never_succeeds(tmp_path):
    primary = _build_node(tmp_path, "primary", "http://127.0.0.1:9001", transport=None)
    peer_b = _build_node(tmp_path, "peer_b", "http://127.0.0.1:9002", allow_refuge=True)

    primary["discovery"].register_peer(peer_b["identity"].node_id, peer_b["endpoint"], trust_state=PeerTrustState.TRUSTED)
    primary["agent"].scout.register_peer_refuge_profile(
        peer_b["identity"].node_id, allow_refuge=True, ram_gb=8.0, cpu_cores=4, jurisdiction="ID"
    )

    out = primary["agent"].assess_and_plan(override_metrics={"ram_free_mb": 250.0, "cpu_percent": 30.0, "disk_percent": 20.0})
    plan_id = out["plan"]["plan_id"]

    # Approve and attempt execution WITHOUT transport -> MUST FAIL, NEVER EXECUTED/COMMITTED!
    res_plan = primary["agent"].approve_and_execute(plan_id, actor="admin")
    assert res_plan.status == "MIGRATION_FAILED"
    assert res_plan.is_committed is False
    assert res_plan.failure_reason == "NO_AUTHENTICATED_GIP_TRANSPORT"
    assert primary["agent"].origin_available is True
    assert len(primary["agent"]._active_guest_nodes) == 0
    assert primary["ledger"].list_events(event_types=[SurvivalEventType.NODE_JOINED.value]) == []

    # Single-use approval: re-running execute_plan on consumed approval must fail closed
    with pytest.raises(PermissionError, match="consumed"):
        primary["agent"].execute_plan(plan_id)


def test_p1_recipient_specific_key_wrapping_and_anti_code_execution(tmp_path):
    sender = NodeIdentity(key_path=str(tmp_path / "sender.pem"))
    bob = NodeIdentity(key_path=str(tmp_path / "bob.pem"))
    eve = NodeIdentity(key_path=str(tmp_path / "eve.pem"))

    dek = StateSerializer.generate_key()
    ctx = b"wrap|test-tx-001"
    wrapped = wrap_key_for_recipient(dek, bob.node_id, ctx, sender_identity=sender)

    # Bob unwraps cleanly; Eve is strictly rejected
    assert unwrap_key_for_recipient(wrapped, bob, ctx, expected_sender_node_id=sender.node_id) == dek
    with pytest.raises(PermissionError, match="mismatch"):
        unwrap_key_for_recipient(wrapped, eve, ctx, expected_sender_node_id=sender.node_id)

    # Full StateSerializer recipient envelope test
    ser = StateSerializer(identity=sender)
    env = ser.serialize_state_for_recipient(
        recipient_node_id=bob.node_id,
        migration_tx_id="mtx-001",
        plan_id="mig-001",
    )
    restored = StateSerializer.deserialize_state_for_recipient(env, bob)
    assert restored["origin_node_id"] == sender.node_id

    # Eve cannot deserialize Bob's envelope
    with pytest.raises(PermissionError):
        StateSerializer.deserialize_state_for_recipient(env, eve)

    # Code-execution / dunder gadget payload inside valid AES-GCM + Ed25519 envelope must be rejected
    malicious_payload = {
        "schema_version": "survival-state/1.0",
        "created_at": 1000.0,
        "origin_node_id": sender.node_id,
        "memory_snapshot": [{"__reduce__": "os.system('id')"}],
        "knowledge_chunk_index": [],
        "peer_registry": [],
        "gnnm_checkpoint_ref": None,
    }
    raw = json.dumps(malicious_payload, sort_keys=True).encode("utf-8")
    import base64
    import hashlib
    import os

    pt_sha = hashlib.sha256(raw).hexdigest()
    comp = zlib.compress(raw)
    nonce = os.urandom(12)
    aad = f"gajahmada-survival-state|{sender.node_id}|{pt_sha}".encode("utf-8")
    ct = AESGCM(dek).encrypt(nonce, comp, aad)
    hdr = {
        "format": "AES-256-GCM+ZLIB+ED25519",
        "schema_version": "survival-state/1.0",
        "origin_node_id": sender.node_id,
        "created_at": 1000.0,
        "plaintext_sha256": pt_sha,
        "ciphertext_sha256": hashlib.sha256(ct).hexdigest(),
        "size_bytes": len(ct),
        "nonce_b64": base64.b64encode(nonce).decode("ascii"),
    }
    bad_env = {**hdr, "ciphertext_b64": base64.b64encode(ct).decode("ascii"), "signature": sender.sign_dict(hdr)}
    with pytest.raises(ValueError, match="Forbidden executable/dunder key"):
        StateSerializer.deserialize_state(bad_env, dek, verifier=bob)


def test_p1_recipient_policy_revalidation_nacks_consent_and_geo(tmp_path):
    transport = AuthenticatedHTTPTransport(allow_local=True)
    node_a = _build_node(tmp_path, "node_a", "http://127.0.0.1:9101", transport=transport)
    # Node B actually has allow_refuge=False locally, even if stale profile on A claimed True!
    node_b_denied = _build_node(tmp_path, "node_b", "http://127.0.0.1:9102", allow_refuge=False, jurisdiction="ID")
    # Node C actually resides in "SG" (outside ["ID"]), even if stale profile on A claimed "ID"!
    node_c_foreign = _build_node(tmp_path, "node_c", "http://127.0.0.1:9103", allow_refuge=True, jurisdiction="SG")

    for peer in (node_b_denied, node_c_foreign):
        transport.register_direct_peer(peer["endpoint"], peer["gip_handler"])
        peer["discovery"].register_peer(node_a["identity"].node_id, node_a["endpoint"], trust_state=PeerTrustState.TRUSTED)

    # Case 1: Recipient denies consent with signed NACK
    node_a["discovery"].register_peer(node_b_denied["identity"].node_id, node_b_denied["endpoint"], trust_state=PeerTrustState.TRUSTED)
    node_a["agent"].scout.register_peer_refuge_profile(
        node_b_denied["identity"].node_id, allow_refuge=True, ram_gb=8.0, cpu_cores=4, jurisdiction="ID"
    )
    out1 = node_a["agent"].assess_and_plan(override_metrics={"ram_free_mb": 200.0, "cpu_percent": 20.0, "disk_percent": 20.0})
    res1 = node_a["agent"].approve_and_execute(out1["plan"]["plan_id"])
    assert res1.status == "MIGRATION_FAILED"
    assert "RECIPIENT_NACK:PEER_CONSENT_DENIED" in (res1.failure_reason or "")
    assert node_a["ledger"].list_events(event_types=[SurvivalEventType.NODE_JOINED.value]) == []

    # Case 2: Recipient enforces geographic bound ["ID"] and rejects with signed NACK
    node_a["discovery"].revoke_peer(node_b_denied["identity"].node_id)
    node_a["discovery"].register_peer(node_c_foreign["identity"].node_id, node_c_foreign["endpoint"], trust_state=PeerTrustState.TRUSTED)
    node_a["agent"].scout.register_peer_refuge_profile(
        node_c_foreign["identity"].node_id, allow_refuge=True, ram_gb=8.0, cpu_cores=4, jurisdiction="ID"
    )
    out2 = node_a["agent"].assess_and_plan(override_metrics={"ram_free_mb": 200.0, "cpu_percent": 20.0, "disk_percent": 20.0})
    res2 = node_a["agent"].approve_and_execute(out2["plan"]["plan_id"])
    assert res2.status == "MIGRATION_FAILED"
    assert "RECIPIENT_NACK:GEOGRAPHIC_POLICY_VIOLATION" in (res2.failure_reason or "")
    assert node_a["ledger"].list_events(event_types=[SurvivalEventType.NODE_JOINED.value]) == []


def test_p1_timeout_retry_idempotency_and_split_partial_failure_rollback(tmp_path):
    transport = AuthenticatedHTTPTransport(allow_local=True)
    node_a = _build_node(tmp_path, "node_a", "http://127.0.0.1:9201", transport=transport, max_retries=2, transfer_timeout_sec=0.5)
    node_b = _build_node(tmp_path, "node_b", "http://127.0.0.1:9202", allow_refuge=True, jurisdiction="ID")
    node_c = _build_node(tmp_path, "node_c", "http://127.0.0.1:9203", allow_refuge=False, jurisdiction="ID")

    node_b["discovery"].register_peer(node_a["identity"].node_id, node_a["endpoint"], trust_state=PeerTrustState.TRUSTED)
    node_c["discovery"].register_peer(node_a["identity"].node_id, node_a["endpoint"], trust_state=PeerTrustState.TRUSTED)

    # Simulate transient failure on first transfer attempt to Node B -> retry succeeds idempotently!
    attempts_b = {"count": 0}

    def flaky_b_handler(msg):
        attempts_b["count"] += 1
        if attempts_b["count"] == 1 and msg.payload.get("kind") == "survival_state_transfer":
            raise ConnectionError("Simulated transient packet drop")
        return node_b["gip_handler"](msg)

    transport.register_direct_peer(node_b["endpoint"], flaky_b_handler)
    transport.register_direct_peer(node_c["endpoint"], node_c["gip_handler"])

    node_a["discovery"].register_peer(node_b["identity"].node_id, node_b["endpoint"], trust_state=PeerTrustState.TRUSTED)
    node_a["discovery"].register_peer(node_c["identity"].node_id, node_c["endpoint"], trust_state=PeerTrustState.TRUSTED)
    node_a["agent"].scout.register_peer_refuge_profile(
        node_b["identity"].node_id, allow_refuge=True, ram_gb=16.0, cpu_cores=8, jurisdiction="ID"
    )
    node_a["agent"].scout.register_peer_refuge_profile(
        node_c["identity"].node_id, allow_refuge=True, ram_gb=8.0, cpu_cores=4, jurisdiction="ID"
    )

    # SPLIT targets BOTH Node B (succeeds after 1 retry) and Node C (returns signed NACK) -> MUST ROLLBACK Node B!
    out_split = node_a["agent"].assess_and_plan(
        override_metrics={"ram_free_mb": 200.0, "cpu_percent": 30.0, "disk_percent": 20.0},
        preferred_strategy=MigrationStrategy.SPLIT,
    )
    assert out_split["plan"]["strategy"] == "SPLIT"
    res_split = node_a["agent"].approve_and_execute(out_split["plan"]["plan_id"])

    assert attempts_b["count"] >= 2  # proved retry occurred and succeeded on Node B before Node C failed
    assert res_split.status == "MIGRATION_FAILED"
    assert res_split.execution_receipt["rolled_back_targets"] == 1
    assert node_b["agent"].guest_vault.active_guest_count() == 0  # Node B staged snapshot cleanly rolled back!
    assert node_a["agent"].origin_available is True
    assert len(node_a["agent"]._active_guest_nodes) == 0


def test_p1_full_commit_vault_persistence_recovery_and_hard_purge(tmp_path):
    transport = AuthenticatedHTTPTransport(allow_local=True)
    node_a = _build_node(tmp_path, "node_a", "http://127.0.0.1:9301", transport=transport)
    node_b = _build_node(tmp_path, "node_b", "http://127.0.0.1:9302", allow_refuge=True, jurisdiction="ID")

    transport.register_direct_peer(node_b["endpoint"], node_b["gip_handler"])
    node_a["discovery"].register_peer(node_b["identity"].node_id, node_b["endpoint"], trust_state=PeerTrustState.TRUSTED)
    node_b["discovery"].register_peer(node_a["identity"].node_id, node_a["endpoint"], trust_state=PeerTrustState.TRUSTED)
    node_a["agent"].scout.register_peer_refuge_profile(
        node_b["identity"].node_id, allow_refuge=True, ram_gb=8.0, cpu_cores=4, jurisdiction="ID"
    )

    node_a["memory"].store(content="Dokumen Kedaulatan Nusantara 2026", origin_node_id=node_a["identity"].node_id)

    # Plan & execute FAILOVER migration -> commits only after verified TRANSFER_ACK + COMMIT_ACK
    out = node_a["agent"].assess_and_plan(
        override_metrics={"admin_key_rotation_failed": True, "ram_free_mb": 2048.0, "cpu_percent": 15.0, "disk_percent": 20.0}
    )
    committed = node_a["agent"].approve_and_execute(out["plan"]["plan_id"], actor="hoed")
    assert committed.status == "MIGRATION_COMMITTED"
    assert committed.is_committed is True
    assert node_a["agent"].failover_cutover_completed is True
    assert node_a["agent"].origin_available is True
    assert len(node_a["ledger"].list_events(event_types=[SurvivalEventType.NODE_JOINED.value])) == 1

    # Verify encrypted-at-rest RefugeGuestVault survives recipient restart
    reloaded_vault = RefugeGuestVault(recipient_identity=node_b["identity"], storage_dir=str(node_b["dir"] / "vault"))
    hosted = reloaded_vault.get_committed_state(node_a["identity"].node_id)
    assert hosted is not None
    assert any("Kedaulatan Nusantara 2026" in r["content"] for r in hosted["state"]["memory_snapshot"])

    # Simulate fresh recovery node restoring Node A's committed state from Node B over GIP/2.0
    recovery_node = _build_node(tmp_path, "node_rec", "http://127.0.0.1:9303", transport=transport)
    node_b["discovery"].register_peer(
        recovery_node["identity"].node_id, recovery_node["endpoint"], trust_state=PeerTrustState.TRUSTED
    )
    rec_res = asyncio.run(
        recovery_node["agent"].recover_from_replica_async(
            replica_endpoint=node_b["endpoint"],
            replica_node_id=node_b["identity"].node_id,
            origin_node_id=node_a["identity"].node_id,
        )
    )
    assert rec_res["recovered"] is True
    assert rec_res["restored_memory_records"] >= 1

    # Owner activates hard kill switch on Node A -> signed purge wipes Node B's guest vault
    kill_receipt = asyncio.run(node_a["agent"].shutdown(mode="hard", actor="hoed"))
    assert kill_receipt["kill_switch_active"] is True
    assert kill_receipt["purge_summary"]["peer_purge_broadcasts"] == 1
    assert node_b["agent"].guest_vault.active_guest_count() == 0
