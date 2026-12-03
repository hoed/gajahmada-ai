"""
Phase 5 Automated Test Suite — Bitcoin Knowledge & Model Commitment Anchoring
(`confirmation_tracker.py`, `anchoring.py`, `/api/v2/bitcoin/anchoring*`).
"""
from __future__ import annotations

import hashlib
import json
import httpx
import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.bitcoin.anchoring import BitcoinAnchoringService, build_op_return_commitment
from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.exceptions import BitcoinIntegrationError
from gajahmada_ai.bitcoin.models import BitcoinNetwork
from gajahmada_ai.bitcoin.node_monitor import BitcoinNodeMonitor
from gajahmada_ai.bitcoin.rpc_client import BitcoinRPCClient

ARTIFACT_HASH = hashlib.sha256(b"bumblecore-300m-step-760-safetensors").hexdigest()
TXID_1 = "a" * 64
BLOCK_1 = "b" * 64
BLOCK_2 = "c" * 64


def test_op_return_commitment_valid_and_invalid_hashes():
    op_hex = build_op_return_commitment("model_checkpoint", ARTIFACT_HASH)
    raw = bytes.fromhex(op_hex)
    assert len(raw) == 38
    assert raw[:4] == b"GMA1"
    assert raw[4:6] == b"MC"
    assert raw[6:].hex() == ARTIFACT_HASH

    with pytest.raises(ValueError):
        build_op_return_commitment("model_checkpoint", "not-a-sha256")
    with pytest.raises(ValueError):
        build_op_return_commitment("unknown_subject", ARTIFACT_HASH)


def test_full_anchoring_lifecycle_reorg_and_rpc_recovery(tmp_path):
    state = {"mode": "mempool", "rpc_down": False}

    def _rpc_handler(req: httpx.Request) -> httpx.Response:
        if state["rpc_down"]:
            raise httpx.ConnectError("bitcoind temporarily offline")
        body = json.loads(req.content.decode("utf-8"))
        m = body["method"]
        if m == "getblockchaininfo":
            return httpx.Response(200, json={"result": {"chain": "regtest", "blocks": 200, "headers": 200, "verificationprogress": 1.0, "initialblockdownload": False, "pruned": False}, "error": None})
        if m == "getnetworkinfo":
            return httpx.Response(200, json={"result": {"version": 270000, "subversion": "/Satoshi:27.0.0/", "connections": 2}, "error": None})
        if m == "sendrawtransaction":
            return httpx.Response(200, json={"result": TXID_1, "error": None})
        if m == "getrawtransaction":
            if state["mode"] == "mempool":
                return httpx.Response(200, json={"result": {"txid": TXID_1, "confirmations": 0}, "error": None})
            if state["mode"] == "confirmed":
                return httpx.Response(200, json={"result": {"txid": TXID_1, "confirmations": 2, "blockhash": BLOCK_1}, "error": None})
            if state["mode"] == "reorged":
                return httpx.Response(200, json={"result": {"txid": TXID_1, "confirmations": 1, "blockhash": BLOCK_2}, "error": None})
        return httpx.Response(404, json={"result": None, "error": {"code": -32601, "message": "not found"}})

    cfg = BitcoinConfig(enabled=True, network=BitcoinNetwork.REGTEST, anchoring_enabled=True)
    rpc = BitcoinRPCClient(cfg, transport=httpx.MockTransport(_rpc_handler))
    mon = BitcoinNodeMonitor(cfg, rpc_client=rpc)
    svc = BitcoinAnchoringService(cfg, mon, db_path=str(tmp_path / "anchors.db"))

    # 1. Prepare CREATED commitment
    anc = svc.prepare_anchor(
        subject_type="model_checkpoint",
        artifact_sha256=ARTIFACT_HASH,
        artifact_ref="Hoedhud/GNNM_bumblecore_300m@step-760",
        required_confirmations=2,
    )
    assert anc["status"] == "CREATED"
    assert anc["op_return_bytes"] == 38

    # 2. Duplicate commitment MUST be rejected
    with pytest.raises(BitcoinIntegrationError, match="DUPLICATE_ANCHOR"):
        svc.prepare_anchor(
            subject_type="model_checkpoint",
            artifact_sha256=ARTIFACT_HASH,
            artifact_ref="duplicate-attempt",
        )

    # 3. Sign with explicit operator authorization & broadcast
    signed = svc.authorize_and_sign(anc["anchor_id"], operator_id="operator-hoed", signed_tx_hex="0200000001" + "ab" * 40)
    assert signed["status"] == "SIGNED"

    bc = svc.broadcast_anchor(anc["anchor_id"])
    assert bc["status"] == "BROADCAST"
    assert bc["txid"] == TXID_1

    # 4. Mempool (0 conf) -> MEMPOOL, NOT confirmed/final
    st_mem = svc.refresh_status(anc["anchor_id"])
    assert st_mem["status"] == "MEMPOOL"
    assert svc.verify_anchor_proof(anc["anchor_id"], ARTIFACT_HASH)["verified"] is False

    # 5. RPC interruption -> preserves state without crashing
    state["rpc_down"] = True
    st_down = svc.refresh_status(anc["anchor_id"])
    assert st_down["status"] == "MEMPOOL"
    assert st_down["error_detail"] is not None

    # 6. RPC recovers & confirms (>= 2 confs) -> CONFIRMED & proof verified!
    state["rpc_down"] = False
    state["mode"] = "confirmed"
    st_conf = svc.refresh_status(anc["anchor_id"])
    assert st_conf["status"] == "CONFIRMED"
    assert st_conf["block_hash"] == BLOCK_1
    proof = svc.verify_anchor_proof(anc["anchor_id"], ARTIFACT_HASH)
    assert proof["verified"] is True
    assert proof["hash_matches"] is True

    # 7. Chain reorganization (blockhash changed BLOCK_1 -> BLOCK_2) -> REORGED!
    state["mode"] = "reorged"
    st_reorg = svc.refresh_status(anc["anchor_id"])
    assert st_reorg["status"] == "REORGED"
    assert st_reorg["reorg_count"] == 1
    assert svc.verify_anchor_proof(anc["anchor_id"], ARTIFACT_HASH)["verified"] is False


def test_anchoring_api_endpoints_and_rbac(monkeypatch, tmp_path):
    server.ensure_initialized()
    client = TestClient(server.app)
    admin_key = server.get_runtime_context()["auth"].admin_api_key

    cfg = BitcoinConfig(enabled=True, network=BitcoinNetwork.REGTEST, anchoring_enabled=True)
    mon = BitcoinNodeMonitor(cfg)
    svc = BitcoinAnchoringService(cfg, mon, db_path=str(tmp_path / "api_anc.db"))
    monkeypatch.setattr(server, "bitcoin_monitor", mon)
    monkeypatch.setattr(server, "bitcoin_anchoring_service", svc)

    # Unauthenticated prepare -> 401
    r_unauth = client.post(
        "/api/v2/bitcoin/anchoring/prepare",
        json={"subject_type": "dataset_manifest", "artifact_sha256": ARTIFACT_HASH, "artifact_ref": "gkds-v2.8.2"},
    )
    assert r_unauth.status_code == 401

    # Authenticated prepare -> 200 CREATED
    r_ok = client.post(
        "/api/v2/bitcoin/anchoring/prepare",
        headers={"X-API-Key": admin_key},
        json={"subject_type": "dataset_manifest", "artifact_sha256": ARTIFACT_HASH, "artifact_ref": "gkds-v2.8.2"},
    )
    assert r_ok.status_code == 200
    anc_id = r_ok.json()["anchor_id"]

    # Duplicate prepare -> 409 Conflict
    r_dup = client.post(
        "/api/v2/bitcoin/anchoring/prepare",
        headers={"X-API-Key": admin_key},
        json={"subject_type": "dataset_manifest", "artifact_sha256": ARTIFACT_HASH, "artifact_ref": "gkds-v2.8.2"},
    )
    assert r_dup.status_code == 409

    # List & Get
    assert client.get("/api/v2/bitcoin/anchoring").json()["count"] == 1
    assert client.get(f"/api/v2/bitcoin/anchoring/{anc_id}").status_code == 200
