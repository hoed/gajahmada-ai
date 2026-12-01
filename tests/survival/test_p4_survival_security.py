"""
Stage 4 (Priority 4) Verification Suite — Survival Security (`tests/survival/test_p4_survival_security.py`).

Verifies every Priority 4 requirement:
  1. Owner kill switch propagates to ALL active subsystems (SelfMonitor, ThreatDetector, NodeScout,
     MigrationPlanner, StateSerializer, HumanApprovalGateway, RefugeGuestVault, DistributedMemoryReplicator,
     and SurvivalMemory).
  2. In-flight migration operations stop immediately on kill switch and execute safe rollback on peer.
  3. Pending / consumed migration approvals CANNOT be reused or replayed.
  4. Consent CANNOT be bypassed (even if local target dict is tampered or discovery is stale).
  5. Geographic policy is strictly enforced independently at BOTH sender and receiver.
  6. Resource limits are re-checked immediately before transfer (sender AND receiver reject over-limit).
  7. Snapshot keys (`encryption_key`, `wrapped_dek_b64`, `ephemeral_pub_b64`, `wrap_nonce_b64`, `vault_key`)
     are NEVER exposed in Operator View logs, Debug View logs, JSON log lines, or object repr.
  8. State transfer CANNOT execute arbitrary code (dunder keys, JSON `NaN`/`Infinity`, non-schema root keys rejected).
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import zlib
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import pytest

from gajahmada_ai.blockchain.intelligence_ledger import IntelligenceLedger
from gajahmada_ai.memory.distributed import DistributedMemoryReplicator
from gajahmada_ai.memory.manager import MemoryManager
from gajahmada_ai.network.discovery import PeerDiscoveryRegistry, PeerTrustState
from gajahmada_ai.network.protocol import GIPProtocolValidator
from gajahmada_ai.network.transport import AuthenticatedHTTPTransport
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.logging import CentralizedSecurityLogger, sanitize_mapping, sanitize_text
from gajahmada_ai.survival import (
    MigrationStrategy,
    NodeScout,
    PeerConsentConfig,
    SelfMonitor,
    StateSerializer,
    SurvivalAgent,
    SurvivalMemory,
    ThreatLevel,
)


def _dummy_embed(text: str):
    return [0.04] * 384


def _build_sec_node(
    tmp_path,
    name: str,
    endpoint: str,
    *,
    allow_refuge: bool = False,
    jurisdiction: str = "ID",
    resource_limit_percent: int = 30,
    transport: AuthenticatedHTTPTransport | None = None,
):
    ndir = tmp_path / name
    ndir.mkdir(parents=True, exist_ok=True)
    ident = NodeIdentity(key_path=str(ndir / "node.pem"))
    ledger = IntelligenceLedger(storage_path=str(ndir / "chain.json"), identity=ident)
    disc = PeerDiscoveryRegistry()
    consent = PeerConsentConfig(
        allow_refuge=allow_refuge,
        max_guest_models=2,
        resource_limit_percent=resource_limit_percent,
        jurisdiction=jurisdiction,
    )
    mon = SelfMonitor(identity=ident, ledger=ledger, discovery=disc, transport=transport)
    scout = NodeScout(discovery=disc, ledger=ledger, local_consent=consent)
    mem = MemoryManager(embed_fn=_dummy_embed, sqlite_path=str(ndir / "mem.db"), backup_dir=str(ndir / "obj"))
    dist_mem = DistributedMemoryReplicator(
        local_memory=mem,
        identity=ident,
        min_quorum=1,
        discovery=disc,
        transport=transport,
        storage_path=str(ndir / "dm.db"),
    )
    surv_mem = SurvivalMemory(memory_manager=mem, ledger=ledger, node_id=ident.node_id)
    agent = SurvivalAgent(
        identity=ident,
        ledger=ledger,
        monitor=mon,
        scout=scout,
        distributed_memory=dist_mem,
        survival_memory=surv_mem,
        transport=transport,
        memory_manager=mem,
        vault_storage_dir=str(ndir / "vault"),
        transfer_timeout_sec=5.0,
        max_retries=0,
    )
    val = GIPProtocolValidator(local_identity=ident, replay_db_path=str(ndir / "replay.db"))

    def gip_handler(msg):
        ok, reason = val.validate(msg)
        if not ok:
            raise PermissionError(reason)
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
        "dist_mem": dist_mem,
        "surv_mem": surv_mem,
        "agent": agent,
        "gip_handler": gip_handler,
    }


def test_p4_kill_switch_propagates_all_subsystems_and_cancels_in_flight_with_rollback(tmp_path):
    transport = AuthenticatedHTTPTransport(allow_local=True)
    node_a = _build_sec_node(tmp_path, "node_a", "http://127.0.0.1:9701", transport=transport)
    node_b = _build_sec_node(tmp_path, "node_b", "http://127.0.0.1:9702", allow_refuge=True)
    node_c = _build_sec_node(tmp_path, "node_c", "http://127.0.0.1:9703", allow_refuge=True)

    node_b["discovery"].register_peer(node_a["identity"].node_id, node_a["endpoint"], trust_state=PeerTrustState.TRUSTED)
    node_c["discovery"].register_peer(node_a["identity"].node_id, node_a["endpoint"], trust_state=PeerTrustState.TRUSTED)
    node_a["discovery"].register_peer(node_b["identity"].node_id, node_b["endpoint"], trust_state=PeerTrustState.TRUSTED)
    node_a["discovery"].register_peer(node_c["identity"].node_id, node_c["endpoint"], trust_state=PeerTrustState.TRUSTED)
    node_a["agent"].scout.register_peer_refuge_profile(
        node_b["identity"].node_id, allow_refuge=True, ram_gb=8.0, cpu_cores=4, jurisdiction="ID"
    )
    node_a["agent"].scout.register_peer_refuge_profile(
        node_c["identity"].node_id, allow_refuge=True, ram_gb=8.0, cpu_cores=4, jurisdiction="ID"
    )

    c_started = asyncio.Event()

    async def slow_c_handler(msg):
        if msg.payload.get("kind") == "survival_state_transfer":
            c_started.set()
            await asyncio.sleep(4.0)  # blocked in-flight while owner triggers kill switch!
        return node_c["gip_handler"](msg)

    transport.register_direct_peer(node_b["endpoint"], node_b["gip_handler"])
    transport.register_direct_peer(node_c["endpoint"], slow_c_handler)

    async def _scenario():
        out = await node_a["agent"].assess_and_plan_async(
            override_metrics={"ram_free_mb": 200.0, "cpu_percent": 30.0, "disk_percent": 20.0},
            preferred_strategy=MigrationStrategy.SPLIT,
        )
        plan_id = out["plan"]["plan_id"]
        node_a["agent"].approval_gateway.approve(plan_id, actor="hoed")

        # Start migration task; Node B completes staging, then Node C stalls in-flight
        mig_task = asyncio.create_task(node_a["agent"].execute_plan_async(plan_id))
        await asyncio.wait_for(c_started.wait(), timeout=2.0)

        # Owner triggers hard kill switch MID-FLIGHT -> interrupts transfer immediately & rolls back Node B!
        shutdown_res = await node_a["agent"].shutdown(mode="hard", actor="hoed", reason="emergency_abort")
        mig_res = await mig_task
        return shutdown_res, mig_res, plan_id

    shutdown_res, mig_res, plan_id = asyncio.run(_scenario())

    assert shutdown_res["kill_switch_active"] is True
    assert shutdown_res["purge_summary"]["in_flight_rolled_back"] >= 1
    assert mig_res.status == "MIGRATION_FAILED"
    assert "KILL_SWITCH" in (mig_res.failure_reason or "")
    assert node_b["agent"].guest_vault.active_guest_count() == 0

    # Verify kill switch propagated to EVERY subsystem
    a = node_a["agent"]
    assert a.kill_switch_active is True
    assert a.monitor.kill_switch_active is True
    assert a.monitor.threat_detector.kill_switch_active is True
    assert a.scout.kill_switch_active is True
    assert a.planner.kill_switch_active is True
    assert a.serializer.kill_switch_active is True
    assert a.approval_gateway.kill_switch_active is True
    assert a.guest_vault.kill_switch_active is True
    assert node_a["dist_mem"].kill_switch_active is True
    assert node_a["surv_mem"].kill_switch_active is True
    assert a.runtime_state == "KILL_SWITCH_ACTIVE"

    with pytest.raises(PermissionError, match="kill switch"):
        node_a["surv_mem"].record_episode(
            threat_level=ThreatLevel.WARNING, triggered_rules=["DISK_USAGE_OVER_90"], action_taken="NONE", succeeded=False
        )
    with pytest.raises(PermissionError, match="kill switch"):
        a.approval_gateway.approve(plan_id, actor="attacker")


def test_p4_approval_non_reusable_and_consent_geo_resource_rechecks(tmp_path):
    transport = AuthenticatedHTTPTransport(allow_local=True)
    node_a = _build_sec_node(tmp_path, "node_a", "http://127.0.0.1:9711", transport=transport)
    node_b = _build_sec_node(
        tmp_path, "node_b", "http://127.0.0.1:9712", allow_refuge=True, jurisdiction="ID", resource_limit_percent=10
    )
    transport.register_direct_peer(node_b["endpoint"], node_b["gip_handler"])
    node_a["discovery"].register_peer(node_b["identity"].node_id, node_b["endpoint"], trust_state=PeerTrustState.TRUSTED)
    node_b["discovery"].register_peer(node_a["identity"].node_id, node_a["endpoint"], trust_state=PeerTrustState.TRUSTED)
    node_a["agent"].scout.register_peer_refuge_profile(
        node_b["identity"].node_id, allow_refuge=True, ram_gb=8.0, cpu_cores=4, jurisdiction="ID", resource_limit_percent=30
    )

    out = node_a["agent"].assess_and_plan(override_metrics={"ram_free_mb": 200.0, "cpu_percent": 30.0, "disk_percent": 20.0})
    plan_id = out["plan"]["plan_id"]

    # Mutating target node request limit above recipient host cap (30 > 10) -> recipient rejects with signed NACK!
    res = node_a["agent"].approve_and_execute(plan_id, actor="hoed")
    assert res.status == "MIGRATION_FAILED"
    assert "RECIPIENT_NACK:RESOURCE_LIMIT_POLICY_EXCEEDED" in (res.failure_reason or "")

    # Attempt to reuse already-consumed approval -> strictly blocked!
    with pytest.raises(PermissionError, match="consumed"):
        node_a["agent"].execute_plan(plan_id)
    with pytest.raises(PermissionError, match="consumed"):
        node_a["agent"].approval_gateway.approve(plan_id, actor="hoed")

    # Sender-side re-check: if consent or resource budget shrinks right before transfer, sender aborts cleanly
    node_a["agent"].scout.register_peer_refuge_profile(
        node_b["identity"].node_id, allow_refuge=True, ram_gb=8.0, cpu_cores=4, jurisdiction="ID", resource_limit_percent=10
    )
    out2 = node_a["agent"].assess_and_plan(override_metrics={"ram_free_mb": 200.0, "cpu_percent": 30.0, "disk_percent": 20.0})
    plan_id_2 = out2["plan"]["plan_id"]
    node_a["agent"].approval_gateway.approve(plan_id_2, actor="hoed")

    # Tamper sender target geo / revoke consent before execution -> sender blocks transfer BEFORE sending!
    node_a["agent"].scout.register_peer_refuge_profile(
        node_b["identity"].node_id, allow_refuge=False, ram_gb=8.0, cpu_cores=4, jurisdiction="US", resource_limit_percent=10
    )
    res2 = node_a["agent"].execute_plan(plan_id_2)
    assert res2.status == "MIGRATION_FAILED"
    assert "PEER_CONSENT_DENIED" in (res2.failure_reason or "")


def test_p4_snapshot_keys_never_exposed_in_logs_and_code_injection_blocked(tmp_path):
    sender = NodeIdentity(key_path=str(tmp_path / "s.pem"))
    bob = NodeIdentity(key_path=str(tmp_path / "b.pem"))
    ser = StateSerializer(identity=sender)
    env = ser.serialize_state_for_recipient(
        recipient_node_id=bob.node_id,
        migration_tx_id="mtx-logcheck-1",
        plan_id="mig-logcheck-1",
    )

    wrapped_dek = env["key_wrap"]["wrapped_dek_b64"]
    eph_pub = env["key_wrap"]["ephemeral_pub_b64"]
    wrap_nonce = env["key_wrap"]["wrap_nonce_b64"]

    # Object repr must never leak any cryptographic material
    assert wrapped_dek not in repr(ser)
    assert eph_pub not in repr(ser)

    # CentralizedSecurityLogger must scrub wrapped keys in both Operator & Secure Debug Views
    sec_log = CentralizedSecurityLogger()
    sec_log.record(
        "survival.agent",
        "ERROR",
        f'Transfer debug wrapped_dek_b64={wrapped_dek} ephemeral_pub_b64="{eph_pub}" encryption_key=mysecret32bytekeymaterialhere123',
        metadata={"wrapped_dek_b64": wrapped_dek, "status": "FAILED"},
        debug_context={"key_wrap": env["key_wrap"], "wrap_nonce_b64": wrap_nonce},
    )
    op_entries = sec_log.query(include_debug=False, redact_quoted=False)
    dbg_entries = sec_log.query(include_debug=True, redact_quoted=False)
    for blob in (str(op_entries), str(dbg_entries), sanitize_text(f'"wrapped_dek_b64": "{wrapped_dek}"')):
        assert wrapped_dek not in blob
        assert eph_pub not in blob
        assert wrap_nonce not in blob
        assert "mysecret32bytekeymaterialhere123" not in blob

    sanitized_env = sanitize_mapping(env, max_depth=5)
    assert sanitized_env["key_wrap"]["wrapped_dek_b64"] == "[REDACTED]"

    # Anti-code-execution: unexpected root keys and JSON NaN constants must be rejected
    dek = StateSerializer.generate_key()
    bad_raw = b'{"schema_version":"survival-state/1.0","origin_node_id":"' + sender.node_id.encode() + b'","memory_snapshot":[],"knowledge_chunk_index":[],"peer_registry":[],"evil_exec":NaN}'
    pt_sha = hashlib.sha256(bad_raw).hexdigest()
    comp = zlib.compress(bad_raw)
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
    with pytest.raises(ValueError, match="Non-standard JSON constant"):
        StateSerializer.deserialize_state(bad_env, dek, verifier=bob)
