"""
Phase 6 Integration Tests — Unified Survival Core × Bitcoin Resilience.

Note on Regtest environment: `bitcoind` binary is not installed on this Linux host,
so Regtest JSON-RPC tests use a realistic stateful in-process `BitcoinRPCClient`
transport simulating `bitcoind` RPC responses (blocks, mempool, confirmations,
chain reorgs, and RPC outages).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Any, Dict, List

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

from fastapi.testclient import TestClient
import httpx

from gajahmada_ai.bitcoin.anchoring import BitcoinAnchoringService
from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.models import BitcoinNetwork
from gajahmada_ai.bitcoin.node_monitor import BitcoinNodeMonitor
from gajahmada_ai.bitcoin.rpc_client import BitcoinRPCClient
from gajahmada_ai.gnnm.bumblecore.architecture import build_bumblecore_smoke_config
from gajahmada_ai.gnnm.model import HAS_TORCH
from gajahmada_ai.gnnm.recovery import sha256_file
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.gnnm.trainer import GNNMTrainer
from gajahmada_ai.integration import (
    BitcoinIntegrationBridge,
    UnifiedTrainingSurvivalCore,
    build_default_model_adapter_registry,
)
from gajahmada_ai.learning.collaborative import CollaborativeTrainingCoordinator
from gajahmada_ai.learning.node_agent import NodeTrainingAgent
from gajahmada_ai.security.crypto import NodeIdentity


def _skipif_no_torch(fn):
    return pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")(fn) if pytest else fn


class StatefulRegtestRPCTransport:
    """In-process stateful Regtest bitcoind JSON-RPC simulator supporting mining, reorg & outage."""

    def __init__(self):
        self.online = True
        self.height = 105
        self.mempool: Dict[str, str] = {}
        self.confirmed: Dict[str, Dict[str, Any]] = {}
        self._tx_seq = 0

    def as_httpx_transport(self) -> httpx.MockTransport:
        def _handler(request: httpx.Request) -> httpx.Response:
            import json as _json

            if not self.online:
                raise httpx.ConnectError("Simulated bitcoind RPC outage", request=request)
            req_obj = _json.loads(request.content.decode("utf-8"))
            res = self(str(request.url), req_obj, dict(request.headers), 5.0)
            return httpx.Response(200, json={"id": req_obj.get("id", 1), **res})

        return httpx.MockTransport(_handler)

    def __call__(self, _url: str, payload: Dict[str, Any], _headers: Dict[str, str], _timeout: float) -> Dict[str, Any]:
        if not self.online:
            raise ConnectionError("Simulated bitcoind RPC outage")
        method = payload.get("method")
        params = payload.get("params") or []
        if method == "getblockchaininfo":
            return {"result": {"chain": "regtest", "blocks": self.height, "headers": self.height, "initialblockdownload": False, "pruned": False}, "error": None}
        if method == "getnetworkinfo":
            return {"result": {"version": 270000, "connections": 1}, "error": None}
        if method == "getwalletinfo":
            return {"result": {"walletname": "gajahmada_regtest", "balance": 10.0}, "error": None}
        if method == "createrawtransaction":
            return {"result": "0200000000010000", "error": None}
        if method == "fundrawtransaction":
            return {"result": {"hex": "020000000001beef"}, "error": None}
        if method == "signrawtransactionwithwallet":
            return {"result": {"hex": "02000000" + "ab" * 60, "complete": True}, "error": None}
        if method == "sendrawtransaction":
            self._tx_seq += 1
            txid = f"{self._tx_seq:064x}"
            self.mempool[txid] = str(params[0]) if params else "0200"
            return {"result": txid, "error": None}
        if method == "getrawtransaction":
            txid = str(params[0])
            if txid in self.confirmed:
                c = self.confirmed[txid]
                confs = max(1, self.height - c["blockheight"] + 1)
                return {"result": {"txid": txid, "confirmations": confs, "blockhash": c["blockhash"]}, "error": None}
            if txid in self.mempool:
                return {"result": {"txid": txid, "confirmations": 0}, "error": None}
            return {"result": None, "error": {"code": -5, "message": "No such mempool or blockchain transaction"}}
        return {"result": None, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def mine_all_mempool(self, blocks: int = 1) -> None:
        self.height += blocks
        bhash = f"{self.height:064x}"
        for txid in list(self.mempool.keys()):
            self.mempool.pop(txid)
            self.confirmed[txid] = {"blockheight": self.height, "blockhash": bhash}

    def simulate_reorg(self, txid: str) -> None:
        self.confirmed.pop(txid, None)
        self.mempool.pop(txid, None)


def test_regtest_anchor_lifecycle_reorg_outage_and_retry(tmp_path):
    cfg = BitcoinConfig(
        enabled=True,
        network=BitcoinNetwork.REGTEST,
        rpc_url="http://127.0.0.1:18443",
        anchoring_enabled=True,
        wallet_enabled=True,
        wallet_name="gajahmada_regtest",
    )
    transport = StatefulRegtestRPCTransport()
    rpc = BitcoinRPCClient(cfg, transport=transport.as_httpx_transport())
    monitor = BitcoinNodeMonitor(cfg, rpc)
    anc_svc = BitcoinAnchoringService(cfg, monitor, db_path=str(tmp_path / "btc_anc.db"))
    bridge = BitcoinIntegrationBridge(
        config=cfg,
        monitor=monitor,
        anchoring_service=anc_svc,
        queue_db_path=str(tmp_path / "bridge_q.db"),
    )

    # 1. Enqueue without authorization -> PENDING_AUTHORIZATION
    q1 = bridge.anchor_service.enqueue_commitment(
        artifact_type="model_checkpoint",
        artifact_sha256="a" * 64,
        model_id="BumbleCore-300M",
        model_version="0.1.0",
        node_id="node-regtest-1",
        operator_authorized=False,
    )
    assert q1["state"] == "PENDING_AUTHORIZATION"
    res_unauth = bridge.anchor_service.process_queue_once()
    assert res_unauth["processed"] == 0

    # Idempotent enqueue returns same queue item
    q1_dup = bridge.anchor_service.enqueue_commitment(
        artifact_type="model_checkpoint",
        artifact_sha256="a" * 64,
        model_id="BumbleCore-300M",
        model_version="0.1.0",
        node_id="node-regtest-1",
        operator_authorized=False,
    )
    assert q1_dup["queue_id"] == q1["queue_id"]

    # 2. Simulate RPC outage -> schedules retry cleanly without losing state
    bridge.anchor_service.authorize(q1["queue_id"], operator_auth_ref="op-key-1")
    transport.online = False
    res_outage = bridge.anchor_service.process_queue_once(now_epoch=time.time())
    assert res_outage["status"] == "DEGRADED"
    assert res_outage["deferred"] == 1

    # 3. Restore RPC -> broadcast -> MEMPOOL -> mine block -> CONFIRMED
    transport.online = True
    res_bcast = bridge.anchor_service.process_queue_once(now_epoch=time.time() + 1000.0)
    assert res_bcast["processed"] == 1
    q_mem = bridge.anchor_service.find_by_artifact_sha256("a" * 64)
    assert q_mem["state"] in ("BROADCAST", "MEMPOOL")
    txid = q_mem["txid"]

    transport.mine_all_mempool(blocks=1)
    res_conf = bridge.anchor_service.process_queue_once(now_epoch=time.time() + 1001.0)
    assert res_conf["confirmed"] == 1
    ev_ok = bridge.proof_verifier.verify_checkpoint_proof(checkpoint_sha256="a" * 64, local_provenance_valid=True)
    assert ev_ok.bitcoin_verified is True
    assert ev_ok.bitcoin_status == "VERIFIED"

    # 4. Simulate chain reorganization -> invalidates confirmation -> re-queues & recovers
    transport.simulate_reorg(txid)
    res_reorg = bridge.anchor_service.process_queue_once(now_epoch=time.time() + 1002.0, check_confirmed=True)
    assert res_reorg["reorged"] == 1
    ev_reorg = bridge.proof_verifier.verify_checkpoint_proof(checkpoint_sha256="a" * 64, local_provenance_valid=True)
    assert ev_reorg.bitcoin_verified is False
    assert ev_reorg.reorg_detected is True


@_skipif_no_torch
def test_survival_core_recovery_during_bitcoin_outage_and_adapters(tmp_path):
    # Create a tiny checkpoint + test Survival Core recovery even when Bitcoin is offline
    tok = GNNMBPETokenizer()
    cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size, max_seq_len=32)
    ckpt_dir = tmp_path / "tiny_ckpt"
    pairs = [([12] * 16, [13] * 16)] * 6
    trainer = GNNMTrainer(cfg, tok, lr=3e-4, seed=42, precision="fp32")
    trainer.train_steps(pairs, steps=2, batch_size=2, total_schedule_steps=2)
    trainer.save_resumable_checkpoint(str(ckpt_dir), stream_source=pairs, export_safetensors=True)

    # Bitcoin enabled but offline (DEGRADED)
    btc_cfg = BitcoinConfig(enabled=True, network=BitcoinNetwork.REGTEST, anchoring_enabled=True)
    transport = StatefulRegtestRPCTransport()
    transport.online = False
    rpc = BitcoinRPCClient(btc_cfg, transport=transport.as_httpx_transport())
    monitor = BitcoinNodeMonitor(btc_cfg, rpc)
    anc = BitcoinAnchoringService(btc_cfg, monitor, db_path=str(tmp_path / "anc_off.db"))
    bridge = BitcoinIntegrationBridge(config=btc_cfg, monitor=monitor, anchoring_service=anc, queue_db_path=str(tmp_path / "q_off.db"))

    reg = build_default_model_adapter_registry("./models")
    core = UnifiedTrainingSurvivalCore(adapter_registry=reg, bitcoin_bridge=bridge)

    # Local recovery MUST succeed even while Bitcoin RPC is offline
    rec = core.recovery_manager.recover_checkpoint(
        model_id="GNNM-Tiny-01",
        checkpoint_dir=str(ckpt_dir),
        mode="EXACT_RESUME",
        stream_source=pairs,
    )
    assert rec["recovery_mode"] == "exact_resume"
    assert rec["bitcoin_evidence"]["bitcoin_verified"] is False
    assert rec["trainer"].global_step == 2

    # Validate all 3 real on-disk model adapters (Tiny-01, BumbleCore-12M, BumbleCore-300M)
    for model_id, rel_path in [
        ("GNNM-Tiny-01", "models/gnnm-01-tiny"),
        ("BumbleCore-12M", "models/gnnm-01-12m"),
        ("BumbleCore-300M", "models/bumblecore-300m-card-sync"),
    ]:
        if os.path.isdir(rel_path):
            val_res = reg.get_adapter(model_id).validate_architecture_and_tokenizer(rel_path)
            assert val_res["valid"] is True


@_skipif_no_torch
def test_mandatory_independent_eval_and_bridge_observability_api(tmp_path):
    # 1. Mandatory independent evaluation gate: missing val_sequences -> PENDING_EVALUATION (never ACCEPTED)
    tok = GNNMBPETokenizer()
    cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size, max_seq_len=32)
    base_dir = tmp_path / "base"
    pairs = [([12] * 16, [13] * 16)] * 6
    t = GNNMTrainer(cfg, tok, lr=3e-4, seed=42, precision="fp32")
    t.train_steps(pairs, steps=1, batch_size=2, total_schedule_steps=1)
    t.save_resumable_checkpoint(str(base_dir), export_safetensors=True)

    coord = CollaborativeTrainingCoordinator(
        db_path=str(tmp_path / "c.db"),
        artifacts_root=str(tmp_path / "art"),
        coordinator_identity=NodeIdentity(key_path=str(tmp_path / "ck.pem")),
    )
    rnd = coord.create_round_and_jobs(
        model_name=cfg.name,
        model_version="2.9.1",
        base_checkpoint_dir=str(base_dir),
        dataset_id="ds-1",
        dataset_manifest_sha256="b" * 64,
        num_jobs=1,
    )
    nid = NodeIdentity(key_path=str(tmp_path / "n1.pem"))
    agent = NodeTrainingAgent(identity=nid, work_dir=str(tmp_path / "w1"), coordinator=coord)
    agent.register()
    # Submit directly with require_independent_eval=True and val_sequences=None
    sig_c, n_c, t_c = agent._sign_payload({"action": "claim_job"})
    job = coord.claim_job(node_id=nid.node_id, signature=sig_c, nonce=n_c, timestamp_epoch=t_c)
    assert job is not None
    from gajahmada_ai.learning.safetensors_aggregation import compute_safetensors_delta

    dmeta = compute_safetensors_delta(str(base_dir), t.model.state_dict(), str(tmp_path / "d.safetensors"))
    bs, bn, bt = agent._sign_payload({"action": "begin_upload", "job_id": job["job_id"], "expected_sha256": dmeta["transport_sha256"], "compressed": False})
    uid = coord.begin_chunked_upload(node_id=nid.node_id, job_id=job["job_id"], expected_sha256=dmeta["transport_sha256"], compressed=False, signature=bs, nonce=bn, timestamp_epoch=bt)
    with open(dmeta["transport_path"], "rb") as f:
        coord.append_upload_chunk(uid, f.read())
    ss, sn, st = agent._sign_payload({"action": "submit_update", "upload_id": uid, "job_id": job["job_id"], "round_id": rnd["round_id"], "base_checkpoint_sha256": job["base_checkpoint_sha256"], "sample_count": 4, "tokens_processed": 64})
    sub = coord.submit_chunked_update(
        upload_id=uid,
        node_id=nid.node_id,
        job_id=job["job_id"],
        round_id=rnd["round_id"],
        base_checkpoint_sha256=job["base_checkpoint_sha256"],
        sample_count=4,
        tokens_processed=64,
        reported_loss=1.0,
        signature=ss,
        nonce=sn,
        timestamp_epoch=st,
        val_sequences=None,
        require_independent_eval=True,
    )
    assert sub["status"] == "PENDING_EVALUATION"

    # 2. API observability endpoint
    from gajahmada_ai.api.server import app

    client = TestClient(app)
    r = client.get("/api/v2/bitcoin/bridge/status")
    assert r.status_code == 200
    body = r.json()
    assert body["survival_core_status"] in ("CONNECTED", "CONFIGURED")
    assert body["bitcoin_connectivity"]["status"] in ("DISABLED", "CONFIGURED", "CONNECTED", "DEGRADED")
