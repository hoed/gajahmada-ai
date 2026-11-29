"""
Security boundary tests for SSRF DNS/IPv6 guards, read-only anonymous chat,
scope-header stripping, same-organization promotion collusion, checkpoint path
confinement, and peer endpoint redaction.
"""
from __future__ import annotations

import socket
import unittest.mock as mock
import uuid
import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.network.discovery import PeerTrustState
from gajahmada_ai.network.federation import OrganizationProfile
from gajahmada_ai.security.context import AccessContext
from gajahmada_ai.security.crypto import NodeIdentity, canonical_json_bytes
from gajahmada_ai.security.ssrf import validate_peer_url


@pytest.fixture(scope="module")
def client() -> TestClient:
    server.ensure_initialized()
    return TestClient(server.app)


def _admin_headers() -> dict:
    server.ensure_initialized()
    assert server.auth_manager is not None
    return {"x-api-key": server.auth_manager.admin_api_key}


def test_ssrf_dns_resolution_and_ipv6_mapped_bypasses_blocked() -> None:
    # IPv4-mapped IPv6 cloud metadata & loopback
    ok1, _ = validate_peer_url("http://[::ffff:169.254.169.254]:8080", allow_local=True)
    assert ok1 is False

    ok2, _ = validate_peer_url("http://[::ffff:127.0.0.1]:8080", allow_local=False)
    assert ok2 is False

    # Carrier-grade NAT / Alibaba metadata & AWS IPv6 IMDS
    ok3, _ = validate_peer_url("http://100.100.100.200:80", allow_local=True)
    assert ok3 is False

    ok4, _ = validate_peer_url("http://[fd00:ec2::254]:80", allow_local=True)
    assert ok4 is False

    # Internal suffix hostname
    ok5, _ = validate_peer_url("https://redis.corp.internal:8443", allow_local=True)
    assert ok5 is False

    # DNS rebinding / hostname resolving to cloud metadata or private IP
    fake_addrinfo_meta = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))]
    with mock.patch("socket.getaddrinfo", return_value=fake_addrinfo_meta):
        ok_dns_meta, reason = validate_peer_url("https://rebind.example.org", allow_local=False)
        assert ok_dns_meta is False
        assert "DNS resolved" in reason

    fake_addrinfo_priv = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.24.0.5", 443))]
    with mock.patch("socket.getaddrinfo", return_value=fake_addrinfo_priv):
        ok_dns_priv, _ = validate_peer_url("https://internal-alias.example.org", allow_local=False)
        assert ok_dns_priv is False


def test_anonymous_chat_is_strictly_read_only(client: TestClient) -> None:
    assert server.memory_manager is not None
    assert server.blockchain is not None

    before_mem = server.memory_manager.storage.health()["active_records"]
    before_chain = len(server.blockchain.chain)
    before_working = server.memory_manager.stats()["tiers"].get("working", 0)

    marker = f"anon-readonly-{uuid.uuid4().hex[:8]}"
    resp = client.post("/ai/chat", json={"prompt": f"Hitung 12 * 12 ({marker})"})
    assert resp.status_code == 200
    assert resp.json()["block_index"] == 0

    assert server.memory_manager.storage.health()["active_records"] == before_mem
    assert len(server.blockchain.chain) == before_chain
    assert server.memory_manager.stats()["tiers"].get("working", 0) == before_working


def test_anonymous_scope_headers_cannot_spoof_org_agent_or_session() -> None:
    ctx = AccessContext.from_actor_dict(
        {"actor": "anonymous", "role": "anonymous"},
        organization_id="org-secret",
        agent_id="agent-secret",
        session_id="sess-secret",
    )
    assert ctx.organization_id is None
    assert ctx.agent_id is None
    assert ctx.session_id is None
    assert ctx.access_level == "public"


def test_knowledge_promotion_blocks_session_scope_and_same_org_collusion(client: TestClient) -> None:
    # 1. SESSION-scoped record cannot be promoted to COLLECTIVE
    r_sess = client.post(
        "/api/v2/memory",
        headers=_admin_headers(),
        json={
            "content": "Catatan sesi internal yang tidak boleh menjadi publik.",
            "memory_type": "semantic",
            "visibility_policy": "SESSION",
            "verification_status": "UNVERIFIED",
        },
    )
    assert r_sess.status_code == 200
    sess_id = r_sess.json()["record_id"]

    r_prom_sess = client.post(
        f"/api/v2/knowledge/promote/{sess_id}",
        headers=_admin_headers(),
        json={"independent_sources": ["https://example.org/doc"]},
    )
    assert r_prom_sess.status_code == 403

    # 2. Two TRUSTED nodes belonging to the SAME federated org cannot achieve INDEPENDENTLY_VERIFIED
    r_local = client.post(
        "/api/v2/memory",
        headers=_admin_headers(),
        json={
            "content": f"Klaim riset uji kolusi {uuid.uuid4().hex[:6]}",
            "memory_type": "semantic",
            "visibility_policy": "LOCAL",
            "verification_status": "UNVERIFIED",
        },
    )
    assert r_local.status_code == 200
    rec = r_local.json()

    node_a = NodeIdentity(key_path=None)
    node_b = NodeIdentity(key_path=None)
    assert server.peer_discovery is not None
    assert server.federation_registry is not None

    for idx, nd in enumerate((node_a, node_b)):
        server.peer_discovery.register_peer(
            node_id=nd.node_id,
            endpoint=f"http://127.0.0.1:812{idx}",
            node_name=f"same-org-peer-{idx}",
            trust_state=PeerTrustState.TRUSTED,
        )
        # Note: OrganizationProfile keys by org_id; verify what happens when two nodes share one org_id
    # Register node_a under org-collude; patch list_organizations to map both nodes to org-collude
    same_org_list = [
        {"org_id": "org-collude-1", "org_name": "Collude Lab", "org_type": "research_lab", "node_id": node_a.node_id, "endpoint": "http://127.0.0.1:8120"},
        {"org_id": "org-collude-1", "org_name": "Collude Lab", "org_type": "research_lab", "node_id": node_b.node_id, "endpoint": "http://127.0.0.1:8121"},
    ]

    def _sign_att(nd: NodeIdentity, ev_hash: str, ref: str) -> dict:
        payload = canonical_json_bytes({
            "record_id": rec["record_id"],
            "record_hash": rec["integrity_hash"],
            "evidence_hash": ev_hash,
            "source_ref": ref,
            "verifier_node_id": nd.node_id,
        })
        return {
            "node_id": nd.node_id,
            "signature": nd.sign_message(payload),
            "evidence_hash": ev_hash,
            "source_ref": ref,
        }

    att_a = _sign_att(node_a, "ev-hash-aaa111", "https://example.org/a")
    att_b = _sign_att(node_b, "ev-hash-bbb222", "https://example.org/b")

    with mock.patch.object(server.federation_registry, "list_organizations", return_value=same_org_list):
        r_collude = client.post(
            f"/api/v2/knowledge/promote/{rec['record_id']}",
            headers=_admin_headers(),
            json={
                "independent_sources": ["https://example.org/a", "https://example.org/b"],
                "verification_method": "independent_node_verification",
                "node_attestations": [att_a, att_b],
            },
        )
        assert r_collude.status_code == 400
        assert "distinct" in r_collude.json()["detail"].lower()


def test_learning_train_blocks_checkpoint_path_traversal(client: TestClient) -> None:
    resp = client.post(
        "/api/v2/learning/train",
        headers=_admin_headers(),
        json={
            "mode": "continued_pretraining",
            "base_checkpoint_dir": "../../etc",
            "steps": 1,
        },
    )
    assert resp.status_code == 400
    assert "models" in resp.json()["detail"]


def test_peer_endpoints_redacted_for_anonymous_callers(client: TestClient) -> None:
    assert client.get("/node/peers").status_code == 401
    assert client.get("/node/peers", headers=_admin_headers()).status_code == 200

    anon_info = client.get("/node/info").json()
    assert anon_info["peers"] == []
    assert "peers_count" in anon_info

    anon_net = client.get("/api/v2/network").json()
    assert anon_net["peers_urls"] == []

    anon_obs = client.get("/api/v2/observatory/nodes").json()
    assert anon_obs["bootstrap_urls"] == []
    assert all(p["endpoint"] is None for p in anon_obs["peers"])
