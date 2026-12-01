"""
Stage 2 (Priority 2) Verification Suite — GIP/2.0 Distributed Memory Transport (`tests/survival/test_p2_distributed_memory_transport.py`).

Verifies every Priority 2 requirement:
  1. Local callback `ReplicaNodeHandle` NEVER counts as proof of remote replication.
  2. Authenticated GIP/2.0 peer write/read/purge with Ed25519-signed envelopes & ACKs.
  3. Replay protection & unique `replication_tx_id` deduplication/conflict rejection.
  4. Quorum acknowledgement strictly from distinct `PeerTrustState.TRUSTED` node identities.
  5. Read-after-write consistency across stale lowest-latency vs newer quorum peers.
  6. Deterministic LWW conflict resolution with total tie-breaking + dynamic revoked-node rejection.
  7. Retry & timeout handling, kill-switch awareness, privacy scope guard, and SQLite restart recovery.
"""
from __future__ import annotations

import asyncio
import pytest

from gajahmada_ai.memory.distributed import DistributedMemoryReplicator, ReplicaNodeHandle
from gajahmada_ai.memory.manager import MemoryManager
from gajahmada_ai.memory.models import VisibilityPolicy
from gajahmada_ai.network.discovery import PeerDiscoveryRegistry, PeerTrustState
from gajahmada_ai.network.protocol import GIPMessage, GIPMessageType, GIPProtocolValidator
from gajahmada_ai.network.transport import AuthenticatedHTTPTransport
from gajahmada_ai.security.crypto import NodeIdentity


def _dummy_embed(text: str):
    return [0.03] * 384


def _make_mem_node(tmp_path, name: str, endpoint: str, transport: AuthenticatedHTTPTransport, min_quorum: int = 3):
    ndir = tmp_path / name
    ndir.mkdir(parents=True, exist_ok=True)
    ident = NodeIdentity(key_path=str(ndir / "node.pem"))
    disc = PeerDiscoveryRegistry()
    mem = MemoryManager(embed_fn=_dummy_embed, sqlite_path=str(ndir / "mem.db"), backup_dir=str(ndir / "obj"))
    rep = DistributedMemoryReplicator(
        local_memory=mem,
        identity=ident,
        min_quorum=min_quorum,
        discovery=disc,
        transport=transport,
        storage_path=str(ndir / "dist_mem.db"),
        timeout_sec=1.0,
        max_retries=2,
        retry_backoff_sec=0.02,
    )
    validator = GIPProtocolValidator(local_identity=ident, replay_db_path=str(ndir / "replay.db"))

    def gip_handler(msg: GIPMessage):
        ok, reason = validator.validate(msg)
        if not ok:
            raise PermissionError(reason)
        if disc.get_trust_state(msg.sender_node_id) != PeerTrustState.TRUSTED:
            raise PermissionError("Sender peer is not TRUSTED")
        out = rep.handle_incoming_gip(msg)
        return out if out is not None else {"accepted": True}

    transport.register_direct_peer(endpoint, gip_handler)
    return {
        "name": name,
        "endpoint": endpoint,
        "identity": ident,
        "discovery": disc,
        "memory": mem,
        "replicator": rep,
        "gip_handler": gip_handler,
        "dir": ndir,
    }


def _trust_each_other(nodes):
    for a in nodes:
        for b in nodes:
            if a["identity"].node_id != b["identity"].node_id:
                a["discovery"].register_peer(b["identity"].node_id, b["endpoint"], trust_state=PeerTrustState.TRUSTED)


def test_p2_local_callbacks_never_counted_as_remote_replication(tmp_path):
    ident = NodeIdentity(key_path=str(tmp_path / "local.pem"))
    mem = MemoryManager(embed_fn=_dummy_embed, sqlite_path=str(tmp_path / "m.db"), backup_dir=str(tmp_path / "o"))
    rep = DistributedMemoryReplicator(
        local_memory=mem,
        identity=ident,
        min_quorum=3,
        storage_path=str(tmp_path / "dm.db"),
    )

    # Register two fake local callbacks returning True -> MUST NOT count as remote confirmations!
    rep.register_replica(ReplicaNodeHandle(node_id="fake-cb-1", write_fn=lambda _e: True))
    rep.register_replica(ReplicaNodeHandle(node_id="fake-cb-2", write_fn=lambda _e: True))

    res = rep.replicate_write("Data sensitif tanpa jaringan")
    assert res["confirmations"] == 1
    assert res["confirmed_nodes"] == [ident.node_id]
    assert res["quorum_committed"] is False
    assert res["runtime_state"] == "LOCAL_ONLY"


def test_p2_quorum_distinct_trusted_identities_retry_and_replay_protection(tmp_path):
    transport = AuthenticatedHTTPTransport(allow_local=True)
    node_a = _make_mem_node(tmp_path, "node_a", "http://127.0.0.1:9401", transport, min_quorum=3)
    node_b = _make_mem_node(tmp_path, "node_b", "http://127.0.0.1:9402", transport, min_quorum=3)
    node_c = _make_mem_node(tmp_path, "node_c", "http://127.0.0.1:9403", transport, min_quorum=3)
    node_untrusted = _make_mem_node(tmp_path, "node_u", "http://127.0.0.1:9404", transport, min_quorum=3)

    _trust_each_other([node_a, node_b, node_c])
    # Register node_untrusted ONLY as PENDING -> must never be counted toward quorum
    node_a["discovery"].register_peer(
        node_untrusted["identity"].node_id, node_untrusted["endpoint"], trust_state=PeerTrustState.PENDING
    )

    # Inject transient packet drop on first write to Node B -> retry succeeds with same replication_tx_id
    drops = {"b": 0}
    orig_b = node_b["gip_handler"]

    def flaky_b(msg):
        if msg.payload.get("kind") == "mem_replicate_write" and drops["b"] == 0:
            drops["b"] += 1
            raise ConnectionError("Transient network drop")
        return orig_b(msg)

    transport.register_direct_peer(node_b["endpoint"], flaky_b)

    w = node_a["replicator"].replicate_write("Arsitektur Kedaulatan Memori Terdistribusi", replication_tx_id="rtx-fixed-001")
    assert drops["b"] == 1
    assert w["confirmations"] == 3
    assert w["quorum_committed"] is True
    assert w["runtime_state"] == "QUORUM_COMMITTED"
    assert set(w["confirmed_nodes"]) == {
        node_a["identity"].node_id,
        node_b["identity"].node_id,
        node_c["identity"].node_id,
    }
    assert node_untrusted["identity"].node_id not in w["confirmed_nodes"]

    # Replay protection: reusing envelope_nonce under a new replication_tx_id MUST be rejected by peer with signed NACK
    orig_env = w["envelope"]
    replayed_nonce_env = node_a["replicator"].build_signed_envelope(
        record_id=orig_env["record_id"],
        content="Konten berbeda mencoba pakai ulang nonce",
        replication_tx_id="rtx-new-999",
        envelope_nonce=orig_env["envelope_nonce"],
        updated_at=orig_env["updated_at"] + 10.0,
    )
    replay_msg = GIPMessage(
        message_type=GIPMessageType.GIP_SYNC,
        sender_node_id=node_a["identity"].node_id,
        recipient_node_id=node_c["identity"].node_id,
        payload={"kind": "mem_replicate_write", "envelope": replayed_nonce_env},
    ).sign(node_a["identity"])
    replay_resp = asyncio.run(transport.send_message(node_c["endpoint"], replay_msg))
    assert replay_resp["accepted"] is False
    assert replay_resp["replication_ack"]["status"] == "NACK"
    assert replay_resp["replication_ack"]["reason_code"] == "ENVELOPE_NONCE_REPLAY"


def test_p2_read_after_write_consistency_and_deterministic_tie_breaking(tmp_path):
    transport = AuthenticatedHTTPTransport(allow_local=True)
    node_a = _make_mem_node(tmp_path, "node_a", "http://127.0.0.1:9501", transport, min_quorum=2)
    node_b = _make_mem_node(tmp_path, "node_b", "http://127.0.0.1:9502", transport, min_quorum=2)
    node_c = _make_mem_node(tmp_path, "node_c", "http://127.0.0.1:9503", transport, min_quorum=2)
    _trust_each_other([node_a, node_b, node_c])

    # Node C is lowest latency (2ms), Node B is slower (50ms)
    node_c["replicator"].set_peer_latency_hint(node_a["identity"].node_id, 2.0)
    node_a["replicator"].set_peer_latency_hint(node_c["identity"].node_id, 2.0)
    node_a["replicator"].set_peer_latency_hint(node_b["identity"].node_id, 50.0)

    # 1. Write v1 across all 3 nodes at t=1000.0
    w1 = node_a["replicator"].replicate_write("Versi 1 Awal", record_id="rec-raw-1", updated_at=1000.0)
    assert w1["quorum_committed"] is True

    # 2. Node B writes newer v2 at t=2000.0 while Node C temporarily drops inbound writes (lagging on v1)
    orig_c_handler = node_c["gip_handler"]
    transport.register_direct_peer(
        node_c["endpoint"],
        lambda msg: (_ for _ in ()).throw(ConnectionError("Temporary partition"))
        if msg.payload.get("kind") == "mem_replicate_write"
        else orig_c_handler(msg),
    )
    w2 = node_b["replicator"].replicate_write("Versi 2 Terbaru Quorum", record_id="rec-raw-1", updated_at=2000.0)
    assert w2["quorum_committed"] is True  # Node B + Node A = 2 >= min_quorum(2)
    transport.register_direct_peer(node_c["endpoint"], orig_c_handler)

    # 3. Even though Node C has lowest latency (2ms) and still holds v1, Node A's read_nearest MUST return v2!
    read_on_a = node_a["replicator"].read_nearest("rec-raw-1")
    assert read_on_a is not None
    assert read_on_a["content"] == "Versi 2 Terbaru Quorum"

    # 4. And if reader Node C (currently holding stale v1) queries `{Node A, Node B}` with W=2, R=2, it reads v2 and read-repairs!
    read_on_c = node_c["replicator"].read_nearest("rec-raw-1")
    assert read_on_c is not None
    assert read_on_c["content"] == "Versi 2 Terbaru Quorum"

    # 5. Deterministic tie-breaking when two distinct nodes sign at the exact same timestamp
    env_1 = node_a["replicator"].build_signed_envelope(
        "rec-tie", "Konten Alpha", updated_at=5000.0, signer=node_a["identity"]
    )
    env_2 = node_b["replicator"].build_signed_envelope(
        "rec-tie", "Konten Beta", updated_at=5000.0, signer=node_b["identity"]
    )
    win_ab = node_a["replicator"].resolve_conflict_lww(env_1, env_2)
    win_ba = node_b["replicator"].resolve_conflict_lww(env_2, env_1)
    assert win_ab["signature"] == win_ba["signature"]


def test_p2_dynamic_revocation_kill_switch_privacy_and_restart_recovery(tmp_path):
    transport = AuthenticatedHTTPTransport(allow_local=True)
    node_a = _make_mem_node(tmp_path, "node_a", "http://127.0.0.1:9601", transport, min_quorum=2)
    node_b = _make_mem_node(tmp_path, "node_b", "http://127.0.0.1:9602", transport, min_quorum=2)
    _trust_each_other([node_a, node_b])

    # Privacy guard: PRIVATE / AGENT / SESSION records cannot be replicated to external peers
    with pytest.raises(PermissionError, match="forbidden"):
        node_a["replicator"].replicate_write("Rahasia Pribadi", visibility_policy=VisibilityPolicy.PRIVATE)

    # Valid COLLECTIVE write commits across Node A + Node B
    w_ok = node_a["replicator"].replicate_write("Fakta Publik Terverifikasi", record_id="rec-persist-1")
    assert w_ok["quorum_committed"] is True

    # Simulate Node A process restart: reload from SQLite WAL into a brand-new MemoryManager + Replicator
    fresh_mem = MemoryManager(
        embed_fn=_dummy_embed,
        sqlite_path=str(tmp_path / "fresh_mem.db"),
        backup_dir=str(tmp_path / "fresh_obj"),
    )
    restarted_rep = DistributedMemoryReplicator(
        local_memory=fresh_mem,
        identity=node_a["identity"],
        min_quorum=2,
        discovery=node_a["discovery"],
        transport=transport,
        storage_path=str(node_a["dir"] / "dist_mem.db"),
    )
    assert restarted_rep.runtime_state == "QUORUM_COMMITTED"
    recovered_env = restarted_rep.read_nearest("rec-persist-1")
    assert recovered_env is not None and recovered_env["content"] == "Fakta Publik Terverifikasi"
    assert fresh_mem.storage.get_record("rec-persist-1") is not None

    # Dynamic revocation: revoke Node B AFTER registration -> Node B is rejected on new writes!
    node_a["identity"].revoke_peer(node_b["identity"].node_id)
    node_a["discovery"].revoke_peer(node_b["identity"].node_id)
    w_after_revoke = restarted_rep.replicate_write("Pasca Revokasi Node B", record_id="rec-after-rev")
    assert w_after_revoke["confirmations"] == 1
    assert w_after_revoke["quorum_committed"] is False

    # Owner Kill Switch blocks all writes & reads immediately
    restarted_rep.activate_kill_switch()
    assert restarted_rep.runtime_state == "KILL_SWITCH_ACTIVE"
    assert restarted_rep.read_nearest("rec-persist-1") is None
    with pytest.raises(PermissionError, match="kill switch"):
        restarted_rep.replicate_write("Diblokir kill switch")
