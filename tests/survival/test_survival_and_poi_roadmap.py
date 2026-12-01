"""
Isolated & End-to-End Regression Suite for GajahMada Survival Intelligence & PoI Blockchain Roadmap.

Covers:
  - Phase 1: ThreatDetector rules, SelfMonitor (<5s latency, GIP broadcast), IntelligenceLedger Ed25519 chain
  - Phase 2: StateSerializer (AES-256-GCM + Ed25519, <50MB), NodeScout consent & geo bounds, Quorum Memory + LWW
  - Phase 3: SurvivalAgent immutable HARD_LIMITS, MigrationPlanner (SHADOW/FAILOVER/SPLIT), 300s Approval Gateway, Kill Switch
  - Phase 4: Deterministic PoI ContributionTracker & CreditLedger balances/spending/leaderboard
  - Phase 5: AGENT-scoped SurvivalMemory, recurring pattern detection, 3.28B prerequisite gate, whitelist goal bounds
  - API: All 8 /api/v2/survival/* and /api/v2/blockchain/* routes + RBAC enforcement
"""
from __future__ import annotations

import asyncio
import copy
import time

import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.blockchain.chain import AIBlockchain
from gajahmada_ai.blockchain.contribution import ContributionTracker, calculate_poi_reward
from gajahmada_ai.blockchain.credit_ledger import CreditLedger
from gajahmada_ai.blockchain.intelligence_ledger import IntelligenceLedger, SurvivalEventType
from gajahmada_ai.memory.distributed import DistributedMemoryReplicator, ReplicaNodeHandle
from gajahmada_ai.memory.manager import MemoryManager
from gajahmada_ai.network.discovery import PeerDiscoveryRegistry, PeerTrustState
from gajahmada_ai.network.transport import AuthenticatedHTTPTransport
from gajahmada_ai.security.context import AccessContext
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.survival import (
    REQUIRED_CONVERGED_TOKENS,
    HumanApprovalGateway,
    MigrationPlanner,
    MigrationStrategy,
    NodeScout,
    PeerConsentConfig,
    SelfMonitor,
    StateSerializer,
    SurvivalAgent,
    SurvivalMemory,
    ThreatDetector,
    ThreatLevel,
)


def _dummy_embed(text: str):
    return [0.01] * 384


# ── PHASE 1: SelfMonitor, ThreatDetector & IntelligenceLedger ────────────────


def test_phase1_threat_detector_deterministic_rules_and_ledger(tmp_path):
    ident = NodeIdentity(key_path=str(tmp_path / "node.pem"))
    chain = AIBlockchain(storage_path=str(tmp_path / "chain.json"))
    ledger = IntelligenceLedger(blockchain=chain, identity=ident)
    det = ThreatDetector(ledger=ledger)

    # Nominal
    nom = det.evaluate(cpu_percent=25.0, ram_free_mb=2048.0, disk_percent=40.0, active_peers_count=2)
    assert nom.level == ThreatLevel.NOMINAL
    assert 70 <= nom.health_score <= 100
    assert nom.ledger_block_index is None

    # Disk > 90% -> WARNING
    warn = det.evaluate(cpu_percent=30.0, ram_free_mb=2048.0, disk_percent=93.5, active_peers_count=2)
    assert warn.level == ThreatLevel.WARNING
    assert "DISK_USAGE_OVER_90" in warn.triggered_rules
    assert warn.ledger_block_index is not None

    # CPU > 95% for >= 60s -> CRITICAL
    crit_cpu = det.evaluate(
        cpu_percent=97.0, ram_free_mb=2048.0, disk_percent=40.0, active_peers_count=2, high_cpu_duration_sec=65.0
    )
    assert crit_cpu.level == ThreatLevel.CRITICAL
    assert "CPU_SUSTAINED_OVER_95" in crit_cpu.triggered_rules

    # Free RAM < 512 MB -> CRITICAL
    crit_ram = det.evaluate(cpu_percent=20.0, ram_free_mb=320.0, disk_percent=40.0, active_peers_count=2)
    assert crit_ram.level == ThreatLevel.CRITICAL
    assert "FREE_RAM_BELOW_512MB" in crit_ram.triggered_rules

    # Zero active peers >= 300s -> CRITICAL
    crit_peers = det.evaluate(
        cpu_percent=20.0, ram_free_mb=2048.0, disk_percent=40.0, active_peers_count=0, zero_peers_duration_sec=305.0
    )
    assert crit_peers.level == ThreatLevel.CRITICAL
    assert "ZERO_PEERS_OVER_5MIN" in crit_peers.triggered_rules

    # Admin key rotation failed -> TERMINAL
    term = det.evaluate(
        cpu_percent=20.0, ram_free_mb=2048.0, disk_percent=40.0, active_peers_count=2, admin_key_rotation_failed=True
    )
    assert term.level == ThreatLevel.TERMINAL
    assert term.health_score == 0

    integrity = ledger.verify_integrity()
    assert integrity["valid"] is True
    assert integrity["survival_events_count"] == 5


def test_phase1_self_monitor_latency_and_gip_broadcast(tmp_path):
    ident = NodeIdentity(key_path=str(tmp_path / "alice.pem"))
    peer_id = NodeIdentity(key_path=str(tmp_path / "bob.pem"))
    ledger = IntelligenceLedger(identity=ident)
    disc = PeerDiscoveryRegistry()
    disc.register_peer(peer_id.node_id, "https://93.184.216.34:8443", trust_state=PeerTrustState.TRUSTED)

    received = []
    transport = AuthenticatedHTTPTransport(allow_local=False)
    transport.register_direct_peer(
        "https://93.184.216.34:8443",
        lambda msg: (received.append(msg) or {"status": "accepted"}),
    )

    mon = SelfMonitor(identity=ident, ledger=ledger, discovery=disc, transport=transport)
    t0 = time.perf_counter()
    snap = mon.collect_snapshot(record_health_report=True)
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0  # Target metric: < 5s
    assert snap.ledger_block_index is not None

    res = asyncio.run(mon.broadcast_health_to_peers(snap))
    assert res["delivered"] == 1
    assert len(received) == 1 and received[0].payload["kind"] == "survival_health_report"


# ── PHASE 2: StateSerializer, NodeScout & Quorum Memory ──────────────────────


def test_phase2_state_serializer_aes256gcm_and_ed25519_verification(tmp_path):
    ident = NodeIdentity(key_path=str(tmp_path / "node.pem"))
    mem = MemoryManager(embed_fn=_dummy_embed, sqlite_path=str(tmp_path / "mem.db"), backup_dir=str(tmp_path / "obj"))
    mem.store(content="Sumpah Palapa Gajah Mada 1336", origin_node_id=ident.node_id)

    ser = StateSerializer(identity=ident)
    key = ser.generate_key()
    env = ser.serialize_state(
        key,
        memory_manager=mem,
        checkpoint_ref={"model_id": "GNNM-BumbleCore-300M", "checkpoint_sha256": "abc123", "location": "hf://Hoedhud/GNNM_bumblecore_300m"},
    )
    assert env["size_bytes"] < 50 * 1024 * 1024  # Target metric: < 50 MB
    restored = StateSerializer.deserialize_state(env, key)
    assert restored["origin_node_id"] == ident.node_id
    assert len(restored["memory_snapshot"]) == 1
    assert restored["gnnm_checkpoint_ref"]["checkpoint_sha256"] == "abc123"

    # Tampered ciphertext or wrong key must fail closed
    bad_key = ser.generate_key()
    with pytest.raises(Exception):
        StateSerializer.deserialize_state(env, bad_key)

    tampered = dict(env, plaintext_sha256="0" * 64)
    with pytest.raises(ValueError, match="Ed25519"):
        StateSerializer.deserialize_state(tampered, key)


def test_phase2_node_scout_consent_protocol_and_geographic_sovereignty(tmp_path):
    ident = NodeIdentity(key_path=str(tmp_path / "local.pem"))
    p_no_consent = NodeIdentity(key_path=str(tmp_path / "p1.pem"))
    p_foreign = NodeIdentity(key_path=str(tmp_path / "p2.pem"))
    p_good_id = NodeIdentity(key_path=str(tmp_path / "p3.pem"))

    # Default PeerConsentConfig denies guests unless allow_refuge=True
    default_consent = PeerConsentConfig()
    ok, reason = default_consent.can_accept_guest()
    assert not ok and "allow_refuge is false" in reason

    disc = PeerDiscoveryRegistry()
    disc.register_peer(p_no_consent.node_id, "https://n1.id.example", trust_state=PeerTrustState.TRUSTED)
    disc.register_peer(p_foreign.node_id, "https://n2.us.example", trust_state=PeerTrustState.TRUSTED)
    disc.register_peer(p_good_id.node_id, "https://n3.id.example", node_name="nusantara-refuge-1", trust_state=PeerTrustState.TRUSTED)

    ledger = IntelligenceLedger(identity=ident)
    scout = NodeScout(discovery=disc, ledger=ledger)
    scout.register_peer_refuge_profile(p_no_consent.node_id, allow_refuge=False, ram_gb=8.0, cpu_cores=4, jurisdiction="ID")
    scout.register_peer_refuge_profile(p_foreign.node_id, allow_refuge=True, ram_gb=16.0, cpu_cores=8, jurisdiction="US")
    scout.register_peer_refuge_profile(p_good_id.node_id, allow_refuge=True, ram_gb=8.0, cpu_cores=4, jurisdiction="ID")

    eligible = scout.discover_refuge_nodes(allowed_jurisdictions=["ID"])
    assert len(eligible) == 1
    assert eligible[0].node_id == p_good_id.node_id


def test_phase2_distributed_memory_quorum_and_signed_lww(tmp_path):
    from gajahmada_ai.network.protocol import GIPProtocolValidator

    ident = NodeIdentity(key_path=str(tmp_path / "n0.pem"))
    peer_b = NodeIdentity(key_path=str(tmp_path / "nb.pem"))
    peer_c = NodeIdentity(key_path=str(tmp_path / "nc.pem"))

    transport = AuthenticatedHTTPTransport(allow_local=False)
    disc_a = PeerDiscoveryRegistry()
    mem_a = MemoryManager(embed_fn=_dummy_embed, sqlite_path=str(tmp_path / "ma.db"), backup_dir=str(tmp_path / "oa"))
    rep = DistributedMemoryReplicator(
        local_memory=mem_a,
        identity=ident,
        min_quorum=3,
        discovery=disc_a,
        transport=transport,
        storage_path=str(tmp_path / "dm_a.db"),
    )

    # Build two real GIP/2.0 peer memory replicators (Node B & Node C)
    def _make_peer_rep(peer_ident, label, ep):
        disc_p = PeerDiscoveryRegistry()
        disc_p.register_peer(ident.node_id, "https://93.184.216.34:8500", trust_state=PeerTrustState.TRUSTED)
        mem_p = MemoryManager(
            embed_fn=_dummy_embed,
            sqlite_path=str(tmp_path / f"m_{label}.db"),
            backup_dir=str(tmp_path / f"o_{label}"),
        )
        rep_p = DistributedMemoryReplicator(
            local_memory=mem_p,
            identity=peer_ident,
            min_quorum=1,
            discovery=disc_p,
            storage_path=str(tmp_path / f"dm_{label}.db"),
        )
        val_p = GIPProtocolValidator(local_identity=peer_ident)

        def _handler(msg):
            ok, reason = val_p.validate(msg)
            assert ok, reason
            return rep_p.handle_incoming_gip(msg)

        transport.register_direct_peer(ep, _handler)
        return rep_p

    ep_b = "https://93.184.216.34:8501"
    ep_c = "https://93.184.216.34:8502"
    _make_peer_rep(peer_b, "b", ep_b)
    _make_peer_rep(peer_c, "c", ep_c)

    # With only 1 trusted remote peer (local + peer_b = 2 < 3), quorum_committed must be False
    disc_a.register_peer(peer_b.node_id, ep_b, trust_state=PeerTrustState.TRUSTED)
    w_partial = rep.replicate_write("Pengetahuan Nusantara 1")
    assert w_partial["confirmations"] == 2 and w_partial["quorum_committed"] is False
    assert w_partial["runtime_state"] == "REPLICATION_PENDING"

    # Add 2nd distinct trusted peer -> local + peer_b + peer_c = 3 >= 3 -> quorum_committed True!
    disc_a.register_peer(peer_c.node_id, ep_c, trust_state=PeerTrustState.TRUSTED)
    w_quorum = rep.replicate_write("Pengetahuan Nusantara Quorum")
    assert w_quorum["confirmations"] == 3 and w_quorum["quorum_committed"] is True
    assert w_quorum["runtime_state"] == "QUORUM_COMMITTED"

    # Read-after-write consistent read verifies signature & checksum
    fetched = rep.read_nearest(w_quorum["record_id"])
    assert fetched is not None and fetched["content"] == "Pengetahuan Nusantara Quorum"

    # Signed LWW conflict resolution: newer valid signed timestamp wins; forged signature rejected
    older = rep.build_signed_envelope("rec-x", "versi lama", updated_at=1000.0, signer=ident)
    newer = rep.build_signed_envelope("rec-x", "versi baru", updated_at=2000.0, signer=peer_b)
    winner = rep.resolve_conflict_lww(older, newer)
    assert winner["content"] == "versi baru"

    forged = dict(newer, updated_at=9999.0)  # tampered timestamp invalidates Ed25519 signature
    assert rep.resolve_conflict_lww(older, forged)["content"] == "versi lama"


# ── PHASE 3: SurvivalAgent, Migration, Human Approval & Kill Switch ──────────


def test_phase3_survival_agent_approval_loop_hard_limits_and_kill_switch(tmp_path):
    from gajahmada_ai.network.protocol import GIPProtocolValidator

    ident = NodeIdentity(key_path=str(tmp_path / "primary.pem"))
    refuge_peer = NodeIdentity(key_path=str(tmp_path / "refuge1.pem"))
    ledger = IntelligenceLedger(identity=ident)
    disc = PeerDiscoveryRegistry()
    peer_url = "https://93.184.216.34:8443"
    disc.register_peer(refuge_peer.node_id, peer_url, node_name="jakarta-node-1", trust_state=PeerTrustState.TRUSTED)

    # Set up real consenting recipient refuge node with GIPProtocolValidator
    refuge_ledger = IntelligenceLedger(identity=refuge_peer)
    refuge_disc = PeerDiscoveryRegistry()
    refuge_disc.register_peer(ident.node_id, "https://93.184.216.34:8444", trust_state=PeerTrustState.TRUSTED)
    refuge_consent = PeerConsentConfig(allow_refuge=True, max_guest_models=2, resource_limit_percent=30, jurisdiction="ID")
    refuge_mon = SelfMonitor(identity=refuge_peer, ledger=refuge_ledger, discovery=refuge_disc)
    refuge_scout = NodeScout(discovery=refuge_disc, ledger=refuge_ledger, local_consent=refuge_consent)
    refuge_agent = SurvivalAgent(
        identity=refuge_peer,
        ledger=refuge_ledger,
        monitor=refuge_mon,
        scout=refuge_scout,
        vault_storage_dir=str(tmp_path / "refuge_vault"),
    )
    refuge_validator = GIPProtocolValidator(local_identity=refuge_peer)

    def _recipient_gip_handler(msg):
        ok, reason = refuge_validator.validate(msg)
        assert ok, f"GIP validation failed: {reason}"
        out = refuge_agent.handle_incoming_gip(msg)
        return out if out is not None else {"accepted": True}

    transport = AuthenticatedHTTPTransport(allow_local=False)
    transport.register_direct_peer(peer_url, _recipient_gip_handler)

    mon = SelfMonitor(identity=ident, ledger=ledger, discovery=disc, transport=transport)
    scout = NodeScout(discovery=disc, ledger=ledger)
    scout.register_peer_refuge_profile(refuge_peer.node_id, allow_refuge=True, ram_gb=8.0, cpu_cores=4, jurisdiction="ID")

    mem = MemoryManager(embed_fn=_dummy_embed, sqlite_path=str(tmp_path / "sm.db"), backup_dir=str(tmp_path / "so"))
    rep = DistributedMemoryReplicator(local_memory=mem, identity=ident, min_quorum=1)
    agent = SurvivalAgent(
        identity=ident,
        ledger=ledger,
        monitor=mon,
        scout=scout,
        distributed_memory=rep,
        transport=transport,
        memory_manager=mem,
    )

    # 1. Critical RAM threat triggers SHADOW/CRITICAL plan requiring human approval for new node
    out = agent.assess_and_plan(override_metrics={"ram_free_mb": 256.0, "cpu_percent": 40.0, "disk_percent": 30.0})
    assert out["action"] == "AWAITING_HUMAN_APPROVAL"
    plan_id = out["plan"]["plan_id"]
    assert out["plan"]["status"] == "PENDING_APPROVAL"

    # 2. Unapproved plan cannot execute directly
    with pytest.raises(PermissionError):
        agent.execute_plan(plan_id)

    # 3. Owner approves -> executes real GIP/2.0 transfer + verified ACK + commit
    executed = agent.approve_and_execute(plan_id, actor="hoed", note="Approved Jakarta refuge")
    assert executed.status == "MIGRATION_COMMITTED"
    assert executed.is_committed is True
    assert refuge_peer.node_id in agent._active_guest_nodes
    assert refuge_agent.guest_vault.active_guest_count() == 1

    # 4. Timeout test: a new unapproved peer expires after 300s -> defaults to ABORTED_TIMEOUT (safe stay)
    refuge_peer_2 = NodeIdentity(key_path=str(tmp_path / "refuge2.pem"))
    disc.register_peer(refuge_peer_2.node_id, "https://93.184.216.34:8445", trust_state=PeerTrustState.TRUSTED)
    scout.register_peer_refuge_profile(refuge_peer_2.node_id, allow_refuge=True, ram_gb=16.0, cpu_cores=8, jurisdiction="ID")
    out2 = agent.assess_and_plan(
        override_metrics={"admin_key_rotation_failed": True, "ram_free_mb": 2048.0, "cpu_percent": 10.0, "disk_percent": 20.0},
        now=1000.0,
    )
    assert out2["plan"]["strategy"] == MigrationStrategy.FAILOVER.value
    expired = agent.approval_gateway.expire_timed_out_plans(now=1305.0)
    assert out2["plan"]["plan_id"] in expired
    assert agent.approval_gateway.get_plan(out2["plan"]["plan_id"]).status == "ABORTED_TIMEOUT"

    # 5. Tampering with HARD_LIMITS must immediately raise PermissionError
    saved = copy.deepcopy(SurvivalAgent.HARD_LIMITS)
    try:
        SurvivalAgent.HARD_LIMITS["owner_can_kill"] = False
        with pytest.raises(PermissionError, match="HARD_LIMITS"):
            agent.assess_and_plan()
    finally:
        SurvivalAgent.HARD_LIMITS.clear()
        SurvivalAgent.HARD_LIMITS.update(saved)

    # 6. Owner Kill Switch (hard shutdown) halts everything and logs KILL_SWITCH_ACTIVATED to ledger
    kill_res = asyncio.run(agent.shutdown(mode="hard", actor="hoed", reason="emergency_test"))
    assert kill_res["kill_switch_active"] is True
    assert len(agent._active_guest_nodes) == 0
    with pytest.raises(PermissionError, match="kill switch"):
        agent.assess_and_plan()
    assert ledger.verify_integrity()["valid"] is True


# ── PHASE 4: Proof-of-Intelligence (PoI) Economy ─────────────────────────────


def test_phase4_poi_reward_determinism_and_credit_ledger(tmp_path):
    r1 = calculate_poi_reward(
        inference_tokens=1000,
        quality_score=0.8,
        task_multiplier=0.01,
        knowledge_docs=2,
        quality_filter_score=0.9,
        refuge_hours=1.5,
        resource_percent_given=20.0,
    )
    r2 = calculate_poi_reward(
        inference_tokens=1000,
        quality_score=0.8,
        task_multiplier=0.01,
        knowledge_docs=2,
        quality_filter_score=0.9,
        refuge_hours=1.5,
        resource_percent_given=20.0,
    )
    # 1000*0.8*0.01 (=8.0) + 2*0.9 (=1.8) + 1.5*20 (=30.0) = 39.8
    assert r1 == r2 == 39.8

    ident = NodeIdentity(key_path=str(tmp_path / "econ.pem"))
    ledger = IntelligenceLedger(identity=ident)
    tracker = ContributionTracker(db_path=str(tmp_path / "poi.db"))
    credits = CreditLedger(ledger=ledger, contribution_tracker=tracker)

    c_inf = tracker.record_inference(ident.node_id, 500, signer=ident, quality_score=1.0, task_multiplier=0.02)  # 10.0 credits
    c_ref = tracker.record_refuge_provided(ident.node_id, refuge_hours=1.0, resource_percent_given=15.0, signer=ident)  # 15.0 credits
    credits.issue_reward_for_contribution(c_inf)
    credits.issue_reward_for_contribution(c_ref)
    assert credits.get_balance(ident.node_id) == 25.0

    # Spend credits for refuge_request
    spent = credits.spend_credits(ident.node_id, 10.0, purpose="refuge_request", reference="mig-001")
    assert spent["balance"] == 15.0

    # Over-spend must fail closed
    with pytest.raises(ValueError, match="Insufficient"):
        credits.spend_credits(ident.node_id, 999.0, purpose="inference_request")

    board = credits.leaderboard()
    assert len(board) == 1 and board[0]["credit_balance"] == 15.0
    assert board[0]["discovery_priority_boost"] > 1.0
    assert ledger.verify_integrity()["valid"] is True


# ── PHASE 5 & API ROUTES: SurvivalMemory Gate & REST Endpoints ───────────────


def test_phase5_survival_memory_agent_scope_and_3_28b_prerequisite_gate(tmp_path):
    ident = NodeIdentity(key_path=str(tmp_path / "p5.pem"))
    ledger = IntelligenceLedger(identity=ident)
    mem = MemoryManager(embed_fn=_dummy_embed, sqlite_path=str(tmp_path / "p5.db"), backup_dir=str(tmp_path / "p5o"))

    sm = SurvivalMemory(memory_manager=mem, ledger=ledger, node_id=ident.node_id, verified_trained_tokens=3_932_160)
    assert sm.phase5_neural_ready is False
    pred_locked = sm.predict_threat_horizon([], horizon_hours=2)
    assert pred_locked["neural_model_used"] is False
    assert pred_locked["prerequisite"]["status"] == "PREREQUISITE_NOT_MET_3_28B_TOKENS"

    # Record two recurring Monday 08:00 UTC spikes -> pattern detected deterministically
    monday_8am = 1733126400.0  # Monday 2024-12-02 08:00:00 UTC
    sm.record_episode(threat_level=ThreatLevel.CRITICAL, triggered_rules=["CPU_SUSTAINED_OVER_95"], action_taken="SHADOW", succeeded=True, timestamp=monday_8am)
    sm.record_episode(threat_level=ThreatLevel.CRITICAL, triggered_rules=["CPU_SUSTAINED_OVER_95"], action_taken="SHADOW", succeeded=True, timestamp=monday_8am + 7 * 86400)
    patterns = sm.detect_recurring_patterns()
    assert len(patterns) == 1 and patterns[0]["occurrences"] == 2

    # AGENT scope check: anonymous caller cannot read survival agent episodes
    from gajahmada_ai.memory.authorization import MemoryAuthorizationService

    anon_ctx = AccessContext(actor_id="anonymous", actor_role="anonymous")
    all_recs = mem.storage.list_records(include_deleted=False, limit=50)
    assert MemoryAuthorizationService().filter_records_with_context(all_recs, anon_ctx) == []
    assert len(sm.list_agent_memories()) == 2

    # Goal proposal: non-whitelisted node or >24h horizon must be rejected
    with pytest.raises(PermissionError, match="FORBIDDEN_SURVIVAL_GOAL"):
        sm.propose_short_horizon_goal(
            description="Join untrusted node",
            horizon_hours=6,
            target_node_id="untrusted-node-999",
            whitelisted_nodes={"trusted-node-001"},
        )
    with pytest.raises(ValueError):
        sm.propose_short_horizon_goal(
            description="Too far ahead",
            horizon_hours=48,
            target_node_id="trusted-node-001",
            whitelisted_nodes={"trusted-node-001"},
        )
    goal = sm.propose_short_horizon_goal(
        description="Request standby refuge before scheduled maintenance",
        horizon_hours=6,
        target_node_id="trusted-node-001",
        whitelisted_nodes={"trusted-node-001"},
    )
    assert goal["status"] == "PENDING_OWNER_VALIDATION" and goal["owner_validation_required"] is True

    # Unlocking after 3.28B tokens works cleanly
    sm_ready = SurvivalMemory(
        memory_manager=mem, ledger=ledger, node_id=ident.node_id, verified_trained_tokens=REQUIRED_CONVERGED_TOKENS
    )
    assert sm_ready.phase5_neural_ready is True


def test_survival_and_poi_api_endpoints_and_rbac():
    server.ensure_initialized()
    client = TestClient(server.app)
    admin_hdr = {"X-API-Key": server.auth_manager.admin_api_key}

    try:
        # 1. Public status works without auth & redacts internal lists
        r_pub = client.get("/api/v2/survival/status")
        assert r_pub.status_code == 200
        body_pub = r_pub.json()
        assert body_pub["hard_limits"]["max_nodes"] == 10
        assert body_pub["phase5_prerequisite"]["status"] == "PREREQUISITE_NOT_MET_3_28B_TOKENS"
        assert "active_refuge_nodes" not in body_pub

        # 2. Operator/Admin endpoints reject anonymous callers
        assert client.get("/api/v2/survival/health-history").status_code in (401, 403)
        assert client.get("/api/v2/survival/peers").status_code in (401, 403)
        assert client.get("/api/v2/blockchain/contributions").status_code in (401, 403)
        assert client.get("/api/v2/blockchain/ledger").status_code in (401, 403)
        assert client.post("/api/v2/survival/shutdown", json={"mode": "soft"}).status_code in (401, 403)

        # 3. Authenticated operator/admin access works across all routes
        assert client.get("/api/v2/survival/health-history", headers=admin_hdr).status_code == 200
        assert client.get("/api/v2/survival/peers", headers=admin_hdr).status_code == 200
        assert client.get("/api/v2/blockchain/contributions", headers=admin_hdr).status_code == 200
        r_led = client.get("/api/v2/blockchain/ledger", headers=admin_hdr)
        assert r_led.status_code == 200 and r_led.json()["integrity"]["valid"] is True

        # 4. Admin kill switch endpoint works and flips status to SHUTDOWN_ACTIVE
        r_kill = client.post(
            "/api/v2/survival/shutdown",
            headers=admin_hdr,
            json={"mode": "soft", "reason": "api_test_kill_switch"},
        )
        assert r_kill.status_code == 200 and r_kill.json()["kill_switch_active"] is True
        assert client.get("/api/v2/survival/status").json()["status"] == "SHUTDOWN_ACTIVE"
    finally:
        # Reset singleton kill-switch flags so subsequent test modules see a clean active state
        server.survival_agent.kill_switch_active = False
        server.survival_agent.shutdown_mode = None
        server.survival_agent.monitor.reset_kill_switch()
        server.survival_agent.scout.reset_kill_switch()
        server.survival_agent.planner.reset_kill_switch()
        server.survival_agent.serializer.reset_kill_switch()
        server.survival_agent.approval_gateway.reset_kill_switch()
        server.survival_agent.guest_vault.reset_kill_switch()
        server.distributed_memory.reset_kill_switch()
        server.survival_memory.reset_kill_switch()
