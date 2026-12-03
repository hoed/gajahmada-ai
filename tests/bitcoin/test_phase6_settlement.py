"""
Phase 6 Automated Test Suite — Bitcoin Settlement, Transaction Verification,
Idempotency, Reorg/Expiry Handling & PoI Separation (`/api/v2/bitcoin/settlement/*`).
"""
from __future__ import annotations

import json
import httpx
import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.exceptions import BitcoinIntegrationError
from gajahmada_ai.bitcoin.models import BitcoinNetwork
from gajahmada_ai.bitcoin.node_monitor import BitcoinNodeMonitor
from gajahmada_ai.bitcoin.rpc_client import BitcoinRPCClient
from gajahmada_ai.bitcoin.settlement import BitcoinSettlementService

DEST_ADDR = "bcrt1qw508d6qejxtdg4y5r3zarvary0c5xw7kygt080"
OTHER_ADDR = "bcrt1qrp33g0q5c5txsp9arysrx4k6zdkfs4nce4xj0gdcccefvpysxf3qzf4jry"
TX_OK = "1" * 64
TX_LOW = "2" * 64
TX_WRONG_DEST = "3" * 64
BLK_A = "a" * 64
BLK_B = "b" * 64


def _make_settlement_service(tmp_path, tx_map: dict) -> BitcoinSettlementService:
    def _rpc(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body["method"] == "getrawtransaction":
            txid = body["params"][0]
            if txid in tx_map:
                return httpx.Response(200, json={"result": tx_map[txid], "error": None})
            return httpx.Response(500, json={"result": None, "error": {"code": -5, "message": "No such tx"}})
        return httpx.Response(404, json={"result": None, "error": {"code": -32601, "message": "not found"}})

    cfg = BitcoinConfig(enabled=True, network=BitcoinNetwork.REGTEST, settlement_enabled=True)
    rpc = BitcoinRPCClient(cfg, transport=httpx.MockTransport(_rpc))
    mon = BitcoinNodeMonitor(cfg, rpc_client=rpc)
    return BitcoinSettlementService(cfg, mon, db_path=str(tmp_path / "settle.db"))


def test_settlement_happy_path_idempotency_and_reorg(tmp_path):
    tx_map = {
        TX_OK: {
            "txid": TX_OK,
            "confirmations": 0,
            "vout": [{"value": 0.0005, "scriptPubKey": {"address": DEST_ADDR}}],
        }
    }
    svc = _make_settlement_service(tmp_path, tx_map)

    # Idempotent quote creation
    q1 = svc.create_quote(
        idempotency_key="idem-req-001",
        service_category="ai_inference",
        requester_id="org-legal-01",
        destination_address=DEST_ADDR,
        amount_sats=50_000,
        required_confirmations=2,
    )
    q2 = svc.create_quote(
        idempotency_key="idem-req-001",
        service_category="ai_inference",
        requester_id="org-legal-01",
        destination_address=DEST_ADDR,
        amount_sats=50_000,
        required_confirmations=2,
    )
    assert q1["settlement_id"] == q2["settlement_id"]
    assert "INTERNAL_POI_COMPUTE_CREDIT" in q1["policy_notice"]

    # Unconfirmed mempool payment -> MEMPOOL_PENDING & service release BLOCKED
    v_mem = svc.verify_payment(q1["settlement_id"], txid=TX_OK)
    assert v_mem["status"] == "MEMPOOL_PENDING"
    with pytest.raises(BitcoinIntegrationError, match="SERVICE_RELEASE_BLOCKED"):
        svc.mark_service_executed(q1["settlement_id"], execution_ref="job-001")

    # Confirmed (>= 2 confs) -> AUTHORIZED
    tx_map[TX_OK]["confirmations"] = 2
    tx_map[TX_OK]["blockhash"] = BLK_A
    v_ok = svc.verify_payment(q1["settlement_id"], txid=TX_OK)
    assert v_ok["status"] == "AUTHORIZED"
    assert v_ok["received_sats"] == 50_000

    # Reorganization before execution -> REORGED & service release blocked
    tx_map[TX_OK]["blockhash"] = BLK_B
    v_reorg = svc.verify_payment(q1["settlement_id"], txid=TX_OK)
    assert v_reorg["status"] == "REORGED"
    with pytest.raises(BitcoinIntegrationError, match="SERVICE_RELEASE_BLOCKED"):
        svc.mark_service_executed(q1["settlement_id"], execution_ref="job-001")

    # Re-confirmed on new chain -> AUTHORIZED -> SETTLED
    tx_map[TX_OK]["confirmations"] = 3
    v_ok2 = svc.verify_payment(q1["settlement_id"], txid=TX_OK)
    assert v_ok2["status"] == "AUTHORIZED"
    settled = svc.mark_service_executed(q1["settlement_id"], execution_ref="job-001")
    assert settled["status"] == "SETTLED"


def test_settlement_wrong_amount_wrong_dest_duplicate_tx_and_expired(tmp_path):
    tx_map = {
        TX_OK: {
            "txid": TX_OK,
            "confirmations": 2,
            "blockhash": BLK_A,
            "vout": [{"value": 0.0005, "scriptPubKey": {"address": DEST_ADDR}}],
        },
        TX_LOW: {
            "txid": TX_LOW,
            "confirmations": 2,
            "blockhash": BLK_A,
            "vout": [{"value": 0.0001, "scriptPubKey": {"address": DEST_ADDR}}],
        },
        TX_WRONG_DEST: {
            "txid": TX_WRONG_DEST,
            "confirmations": 2,
            "blockhash": BLK_A,
            "vout": [{"value": 0.0005, "scriptPubKey": {"address": OTHER_ADDR}}],
        },
    }
    svc = _make_settlement_service(tmp_path, tx_map)
    t0 = 1_700_000_000.0

    # Wrong amount -> AMOUNT_MISMATCH
    q_low = svc.create_quote(
        idempotency_key="idem-low", service_category="gpu_compute", requester_id="u1",
        destination_address=DEST_ADDR, amount_sats=50_000, now=t0,
    )
    assert svc.verify_payment(q_low["settlement_id"], txid=TX_LOW, now=t0 + 10)["status"] == "AMOUNT_MISMATCH"

    # Wrong destination -> DESTINATION_MISMATCH
    q_dst = svc.create_quote(
        idempotency_key="idem-dst", service_category="gpu_compute", requester_id="u1",
        destination_address=DEST_ADDR, amount_sats=50_000, now=t0,
    )
    assert svc.verify_payment(q_dst["settlement_id"], txid=TX_WRONG_DEST, now=t0 + 10)["status"] == "DESTINATION_MISMATCH"

    # Expired quote -> EXPIRED
    q_exp = svc.create_quote(
        idempotency_key="idem-exp", service_category="knowledge_access", requester_id="u1",
        destination_address=DEST_ADDR, amount_sats=50_000, ttl_seconds=60, now=t0,
    )
    assert svc.verify_payment(q_exp["settlement_id"], txid=TX_OK, now=t0 + 120)["status"] == "EXPIRED"

    # Duplicate txid reuse across two quotes MUST fail
    q_a = svc.create_quote(
        idempotency_key="idem-a", service_category="ai_inference", requester_id="u1",
        destination_address=DEST_ADDR, amount_sats=50_000, now=t0,
    )
    q_b = svc.create_quote(
        idempotency_key="idem-b", service_category="ai_inference", requester_id="u2",
        destination_address=DEST_ADDR, amount_sats=50_000, now=t0,
    )
    assert svc.verify_payment(q_a["settlement_id"], txid=TX_OK, now=t0 + 10)["status"] == "AUTHORIZED"
    with pytest.raises(BitcoinIntegrationError, match="DUPLICATE_PAYMENT_TXID"):
        svc.verify_payment(q_b["settlement_id"], txid=TX_OK, now=t0 + 15)


def test_settlement_api_endpoints(monkeypatch, tmp_path):
    server.ensure_initialized()
    client = TestClient(server.app)

    tx_map = {
        TX_OK: {
            "txid": TX_OK,
            "confirmations": 2,
            "blockhash": BLK_A,
            "vout": [{"value": 0.0005, "scriptPubKey": {"address": DEST_ADDR}}],
        }
    }
    svc = _make_settlement_service(tmp_path, tx_map)
    monkeypatch.setattr(server, "bitcoin_monitor", svc.monitor)
    monkeypatch.setattr(server, "bitcoin_settlement_service", svc)

    r_q = client.post(
        "/api/v2/bitcoin/settlement/quote",
        json={
            "idempotency_key": "api-idem-1",
            "service_category": "institutional_ai",
            "requester_id": "firm-id-1",
            "destination_address": DEST_ADDR,
            "amount_sats": 50_000,
        },
    )
    assert r_q.status_code == 200
    sid = r_q.json()["settlement_id"]

    r_v = client.post(f"/api/v2/bitcoin/settlement/{sid}/verify", json={"txid": TX_OK})
    assert r_v.status_code == 200
    assert r_v.json()["status"] == "AUTHORIZED"

    r_g = client.get(f"/api/v2/bitcoin/settlement/{sid}")
    assert r_g.status_code == 200
    assert r_g.json()["txid"] == TX_OK
