"""
Stage 6 (Priority 6) Verification Suite — Production Observability (`tests/survival/test_p6_production_observability.py`).

Verifies every Priority 6 requirement:
  1. All 9 truthful runtime states are observable during real lifecycle transitions:
       - LOCAL_ONLY
       - REPLICATION_PENDING
       - QUORUM_COMMITTED
       - MIGRATION_PREPARING
       - MIGRATION_TRANSFERRING
       - MIGRATION_VERIFIED
       - MIGRATION_COMMITTED
       - MIGRATION_FAILED
       - KILL_SWITCH_ACTIVE
  2. Remote node availability is NEVER inferred from locally registered nodes (`PeerDiscoveryRegistry`
     or `P2PNetwork.peers`); `/api/v2/observatory/overview`, `/api/v2/survival/peers`,
     `SelfMonitor`, and `build_subsystem_health_report` report `remote_availability_verified=False`
     and `DEGRADED` until real remote GIP/2.0 verification occurs.
"""
from __future__ import annotations

import asyncio

from gajahmada_ai.blockchain.intelligence_ledger import IntelligenceLedger
from gajahmada_ai.memory.distributed import DistributedMemoryReplicator
from gajahmada_ai.memory.manager import MemoryManager
from gajahmada_ai.network.discovery import PeerDiscoveryRegistry, PeerTrustState
from gajahmada_ai.network.p2p import P2PNetwork
from gajahmada_ai.network.protocol import GIPProtocolValidator
from gajahmada_ai.network.transport import AuthenticatedHTTPTransport
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.observability import build_subsystem_health_report
from gajahmada_ai.survival import (
    NodeScout,
    PeerConsentConfig,
    SelfMonitor,
    SurvivalAgent,
)
from gajahmada_ai.survival.agent import SURVIVAL_RUNTIME_STATES


def _dummy_embed(text: str):
    return [0.05] * 384


def _make_obs_node(tmp_path, name: str, ep: str, transport: AuthenticatedHTTPTransport, *, allow_refuge: bool = False):
    ndir = tmp_path / name
    ndir.mkdir(parents=True, exist_ok=True)
    ident = NodeIdentity(key_path=str(ndir / "node.pem"))
    ledger = IntelligenceLedger(storage_path=str(ndir / "chain.json"), identity=ident)
    disc = PeerDiscoveryRegistry()
    mem = MemoryManager(embed_fn=_dummy_embed, sqlite_path=str(ndir / "mem.db"), backup_dir=str(ndir / "obj"))
    dist_mem = DistributedMemoryReplicator(
        local_memory=mem,
        identity=ident,
        min_quorum=2,
        discovery=disc,
        transport=transport,
        storage_path=str(ndir / "dm.db"),
    )
    mon = SelfMonitor(identity=ident, ledger=ledger, discovery=disc, transport=transport)
    scout = NodeScout(
        discovery=disc,
        ledger=ledger,
        local_consent=PeerConsentConfig(allow_refuge=allow_refuge, jurisdiction="ID"),
    )
    agent = SurvivalAgent(
        identity=ident,
        ledger=ledger,
        monitor=mon,
        scout=scout,
        distributed_memory=dist_mem,
        transport=transport,
        memory_manager=mem,
        vault_storage_dir=str(ndir / "vault"),
        max_retries=0,
    )
    val = GIPProtocolValidator(local_identity=ident, replay_db_path=str(ndir / "replay.db"))

    def handler(msg):
        ok, reason = val.validate(msg)
        if not ok:
            raise PermissionError(reason)
        if disc.get_trust_state(msg.sender_node_id) != PeerTrustState.TRUSTED:
            raise PermissionError("Untrusted sender")
        out = agent.handle_incoming_gip(msg)
        if out is not None:
            return out
        dm_out = dist_mem.handle_incoming_gip(msg)
        return dm_out if dm_out is not None else {"status": "accepted", "accepted": True}

    return {
        "identity": ident,
        "discovery": disc,
        "dist_mem": dist_mem,
        "monitor": mon,
        "agent": agent,
        "endpoint": ep,
        "handler": handler,
    }


def test_p6_never_infer_remote_availability_from_local_registration(tmp_path):
    transport = AuthenticatedHTTPTransport(allow_local=True)
    node_a = _make_obs_node(tmp_path, "a", "http://127.0.0.1:9801", transport)
    node_b = _make_obs_node(tmp_path, "b", "http://127.0.0.1:9802", transport, allow_refuge=True)

    # Register Node B locally on Node A WITHOUT any network call or live peer endpoint
    p2p = P2PNetwork("127.0.0.1", 9801, allow_local=True)
    p2p.add_peer(node_b["endpoint"])
    node_a["discovery"].register_peer(node_b["identity"].node_id, node_b["endpoint"], trust_state=PeerTrustState.TRUSTED)

    snap_before = node_a["monitor"].collect_snapshot()
    assert snap_before.registered_peers_count == 1
    assert snap_before.verified_remote_peers_count == 0
    assert snap_before.active_peers_count == 0

    report_before = build_subsystem_health_report({
        "p2p": p2p,
        "discovery": node_a["discovery"],
        "survival_agent": node_a["agent"],
        "distributed_memory": node_a["dist_mem"],
    })
    assert report_before["distributed_network"]["status"] == "DEGRADED"
    assert report_before["distributed_network"]["remote_availability_verified"] is False
    assert report_before["distributed_network"]["verified_live_peers_count"] == 0
    assert report_before["distributed_network"]["registered_peers_count"] == 1
    assert report_before["survival_runtime"]["runtime_state"] == "LOCAL_ONLY"

    # Now attach real GIP transport & verify remote response -> verified count becomes 1 & HEALTHY!
    transport.register_direct_peer(node_b["endpoint"], node_b["handler"])
    node_b["discovery"].register_peer(node_a["identity"].node_id, node_a["endpoint"], trust_state=PeerTrustState.TRUSTED)
    bcast = asyncio.run(node_a["monitor"].broadcast_health_to_peers(snap_before))
    assert bcast["delivered"] == 1

    snap_after = node_a["monitor"].collect_snapshot()
    assert snap_after.verified_remote_peers_count == 1
    assert snap_after.active_peers_count == 1

    report_after = build_subsystem_health_report({
        "p2p": p2p,
        "discovery": node_a["discovery"],
        "survival_agent": node_a["agent"],
        "distributed_memory": node_a["dist_mem"],
    })
    assert report_after["distributed_network"]["status"] == "HEALTHY"
    assert report_after["distributed_network"]["remote_availability_verified"] is True
    assert report_after["distributed_network"]["verified_live_peers_count"] == 1

    # Also verify live HTTP observatory & survival observability endpoints
    from fastapi.testclient import TestClient
    from gajahmada_ai.api import server

    server.ensure_initialized()
    client = TestClient(server.app)
    admin_hdr = {"X-API-Key": server.auth_manager.admin_api_key}
    r_ov = client.get("/api/v2/observatory/overview", headers=admin_hdr)
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["survival_runtime_state"] in SURVIVAL_RUNTIME_STATES
    assert ov["counts"]["verified_live_peers"] <= ov["counts"]["registered_peers"]
    r_sp = client.get("/api/v2/survival/peers", headers=admin_hdr)
    assert r_sp.status_code == 200
    assert r_sp.json()["verified_live_peers_count"] <= r_sp.json()["registered_peers_count"]


def test_p6_all_nine_truthful_runtime_states_observed(tmp_path):
    transport = AuthenticatedHTTPTransport(allow_local=True)
    node_a = _make_obs_node(tmp_path, "a", "http://127.0.0.1:9811", transport)
    node_b = _make_obs_node(tmp_path, "b", "http://127.0.0.1:9812", transport, allow_refuge=True)
    node_a["discovery"].register_peer(node_b["identity"].node_id, node_b["endpoint"], trust_state=PeerTrustState.TRUSTED)
    node_b["discovery"].register_peer(node_a["identity"].node_id, node_a["endpoint"], trust_state=PeerTrustState.TRUSTED)
    node_a["agent"].scout.register_peer_refuge_profile(
        node_b["identity"].node_id, allow_refuge=True, ram_gb=8.0, cpu_cores=4, jurisdiction="ID"
    )

    observed: set[str] = set()
    # 1. LOCAL_ONLY
    observed.add(node_a["agent"].runtime_state)

    # 2. REPLICATION_PENDING (peer unreachable -> no remote ACK)
    transport.register_direct_peer(
        node_b["endpoint"], lambda _msg: (_ for _ in ()).throw(ConnectionError("offline"))
    )
    w_pend = node_a["dist_mem"].replicate_write("Pending replication", record_id="obs-rec-1")
    assert w_pend["runtime_state"] == "REPLICATION_PENDING"
    observed.add(node_a["agent"].runtime_state)

    # 3. QUORUM_COMMITTED (peer reachable -> quorum satisfied)
    transport.register_direct_peer(node_b["endpoint"], node_b["handler"])
    w_comm = node_a["dist_mem"].replicate_write("Quorum replication", record_id="obs-rec-2")
    assert w_comm["runtime_state"] == "QUORUM_COMMITTED"
    observed.add(node_a["agent"].runtime_state)

    # Capture intermediate migration phases (PREPARING, TRANSFERRING, VERIFIED, COMMITTED)
    def observing_handler(msg):
        kind = msg.payload.get("kind")
        if kind == "survival_state_transfer":
            observed.add(node_a["agent"].runtime_state)  # MIGRATION_TRANSFERRING
        elif kind == "survival_migration_commit":
            observed.add(node_a["agent"].runtime_state)  # MIGRATION_VERIFIED
        return node_b["handler"](msg)

    transport.register_direct_peer(node_b["endpoint"], observing_handler)

    # 4, 5, 6, 7. Preparing (recorded in gateway/consume) -> Transferring -> Verified -> Committed
    out = node_a["agent"].assess_and_plan(override_metrics={"ram_free_mb": 200.0, "cpu_percent": 30.0, "disk_percent": 20.0})
    pid = out["plan"]["plan_id"]
    orig_consume = node_a["agent"].approval_gateway.consume_approval

    def spy_consume(p_id):
        res = orig_consume(p_id)
        observed.add(res.status)  # MIGRATION_PREPARING
        return res

    node_a["agent"].approval_gateway.consume_approval = spy_consume
    res_ok = node_a["agent"].approve_and_execute(pid)
    assert res_ok.status == "MIGRATION_COMMITTED"
    observed.add(node_a["agent"].runtime_state)  # MIGRATION_COMMITTED

    # 8. MIGRATION_FAILED (fail when target fails)
    transport.register_direct_peer(
        node_b["endpoint"], lambda _msg: (_ for _ in ()).throw(ConnectionError("link severed"))
    )
    out2 = node_a["agent"].assess_and_plan(override_metrics={"ram_free_mb": 200.0, "cpu_percent": 30.0, "disk_percent": 20.0})
    assert out2["plan"]["status"] == "MIGRATION_FAILED"
    observed.add(node_a["agent"].runtime_state)  # MIGRATION_FAILED

    # 9. KILL_SWITCH_ACTIVE
    asyncio.run(node_a["agent"].shutdown(mode="soft", actor="hoed"))
    observed.add(node_a["agent"].runtime_state)

    assert observed == set(SURVIVAL_RUNTIME_STATES)
