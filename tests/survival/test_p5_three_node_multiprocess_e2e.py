"""
Stage 5 (Priority 5) Verification Suite — Isolated Three-Node Multi-Process E2E Test
(`tests/survival/test_p5_three_node_multiprocess_e2e.py`).

Spawns three genuinely separate OS processes (`uvicorn gajahmada_ai.api.server:app`)
bound to independent TCP ports with isolated data directories, keys, SQLite databases,
and `config.yaml` policies:
  - Node A: Primary GajahMada node (`allow_refuge: false`)
  - Node B: Consenting refuge & replica node (`allow_refuge: true`, `jurisdiction: "ID"`)
  - Node C: Independent verification & quorum node (`allow_refuge: false`, `jurisdiction: "ID"`)

Executes all 11 real network scenarios over live HTTP + GIP/2.0:
  1. Register trusted nodes across A, B, and C.
  2. Replicate memory via `POST /api/v2/memory/replicate`.
  3. Verify `min_quorum=3` (`QUORUM_COMMITTED` + distinct signed ACKs).
  4. Plan, approve, and transfer encrypted survival state (`A -> B`).
  5. Verify Ed25519 signatures, SHA-256 hashes, X25519 key unwrapping, and consent/geo.
  6. Receive signed TRANSFER_ACK + COMMIT_ACK over HTTP.
  7. Commit migration (`MIGRATION_COMMITTED` + `NODE_JOINED` on Node A & Node B ledgers).
  8. Simulate Node A process failure (terminate OS process + wipe Node A's local SQLite state).
  9. Query surviving quorum replica from Node C AND recover Node A's state from Node B over HTTP.
 10. Activate owner hard kill switch on Node A (`POST /api/v2/survival/shutdown`).
 11. Verify unauthorized operations, post-kill operations, and purged remote guest/replica state.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from typing import Dict

import httpx
import pytest


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _NodeProcess:
    def __init__(self, tmp_dir, name: str, port: int, allow_refuge: bool, admin_key: str):
        self.name = name
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.admin_key = admin_key
        self.headers = {"X-API-Key": admin_key}
        self.data_dir = tmp_dir / name
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.data_dir / "config.yaml"
        self.config_path.write_text(
            "\n".join([
                "node:",
                '  host: "127.0.0.1"',
                f"  port: {port}",
                f'  name: "{name}"',
                "network:",
                "  bootstrap_peers: []",
                "ai:",
                '  model_path: "./models/nonexistent-e2e-fast"',
                '  embedding_model: "all-MiniLM-L6-v2"',
                "survival:",
                f"  allow_refuge: {'true' if allow_refuge else 'false'}",
                "  max_guest_models: 2",
                "  resource_limit_percent: 30",
                '  jurisdiction: "ID"',
                "",
            ]),
            encoding="utf-8",
        )
        self.log_path = self.data_dir / "uvicorn.log"
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        env = os.environ.copy()
        for proxy_var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            env.pop(proxy_var, None)
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["GAJAHMADA_DATA_DIR"] = str(self.data_dir)
        env["GAJAHMADA_CONFIG_PATH"] = str(self.config_path)
        env["GAJAHMADA_ADMIN_KEY"] = self.admin_key
        env["GAJAHMADA_ALLOWED_ORIGINS"] = "http://127.0.0.1"
        env["PYTHONUNBUFFERED"] = "1"
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        log_f = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "gajahmada_ai.api.server:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--log-level",
                "warning",
            ],
            cwd=repo_root,
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )
        self._wait_ready()

    def _wait_ready(self, timeout: float = 25.0) -> None:
        deadline = time.time() + timeout
        with httpx.Client(timeout=2.0, trust_env=False) as client:
            while time.time() < deadline:
                if self.proc is not None and self.proc.poll() is not None:
                    logs = self.log_path.read_text(encoding="utf-8", errors="ignore")
                    raise RuntimeError(f"Node {self.name} exited prematurely ({self.proc.returncode}):\n{logs}")
                try:
                    r = client.get(f"{self.url}/health")
                    if r.status_code == 200:
                        return
                except Exception:
                    pass
                time.sleep(0.15)
        logs = self.log_path.read_text(encoding="utf-8", errors="ignore")
        raise TimeoutError(f"Node {self.name} failed to become ready in {timeout}s:\n{logs}")

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        self.proc = None


def test_p5_three_node_multiprocess_e2e_lifecycle(tmp_path):
    port_a, port_b, port_c = _free_port(), _free_port(), _free_port()
    node_a = _NodeProcess(tmp_path, "node-a-primary", port_a, allow_refuge=False, admin_key="gm-e2e-key-node-a")
    node_b = _NodeProcess(tmp_path, "node-b-replica", port_b, allow_refuge=True, admin_key="gm-e2e-key-node-b")
    node_c = _NodeProcess(tmp_path, "node-c-quorum", port_c, allow_refuge=False, admin_key="gm-e2e-key-node-c")

    try:
        node_a.start()
        node_b.start()
        node_c.start()

        # Distinct OS PIDs confirm genuine multi-process isolation
        assert len({node_a.proc.pid, node_b.proc.pid, node_c.proc.pid}) == 3

        with httpx.Client(timeout=10.0, trust_env=False) as client:
            # Fetch public Ed25519 node_ids from /api/v2/nodes
            info_a = client.get(f"{node_a.url}/api/v2/nodes", headers=node_a.headers).json()
            info_b = client.get(f"{node_b.url}/api/v2/nodes", headers=node_b.headers).json()
            info_c = client.get(f"{node_c.url}/api/v2/nodes", headers=node_c.headers).json()
            id_a = info_a["self_node"]["node_id"]
            id_b = info_b["self_node"]["node_id"]
            id_c = info_c["self_node"]["node_id"]
            assert len({id_a, id_b, id_c}) == 3

            # ── 1. Register trusted nodes across A, B, C ──────────────────────
            mesh_pairs = [
                (node_a, id_b, node_b.url, "node-b-replica"),
                (node_a, id_c, node_c.url, "node-c-quorum"),
                (node_b, id_a, node_a.url, "node-a-primary"),
                (node_b, id_c, node_c.url, "node-c-quorum"),
                (node_c, id_a, node_a.url, "node-a-primary"),
                (node_c, id_b, node_b.url, "node-b-replica"),
            ]
            for owner, peer_id, peer_url, peer_name in mesh_pairs:
                r = client.post(
                    f"{owner.url}/api/v2/nodes/register",
                    headers=owner.headers,
                    json={"node_id": peer_id, "endpoint": peer_url, "node_name": peer_name},
                )
                assert r.status_code == 200, r.text
                assert r.json()["trust_state"] == "TRUSTED"

            # Register refuge capability profile on Node A: B allows refuge, C denies refuge
            r_prof_b = client.post(
                f"{node_a.url}/api/v2/survival/peers/profile",
                headers=node_a.headers,
                json={
                    "node_id": id_b,
                    "allow_refuge": True,
                    "ram_gb": 8.0,
                    "cpu_cores": 4,
                    "jurisdiction": "ID",
                    "max_guest_models": 2,
                    "resource_limit_percent": 30,
                },
            )
            assert r_prof_b.status_code == 200
            r_prof_c = client.post(
                f"{node_a.url}/api/v2/survival/peers/profile",
                headers=node_a.headers,
                json={
                    "node_id": id_c,
                    "allow_refuge": False,
                    "ram_gb": 8.0,
                    "cpu_cores": 4,
                    "jurisdiction": "ID",
                },
            )
            assert r_prof_c.status_code == 200

            # ── 2 & 3. Replicate memory over HTTP GIP/2.0 & verify quorum ─────
            secret_fact = "Kedaulatan Data Nusantara Multi-Node E2E Quorum 2026"
            rep_res = client.post(
                f"{node_a.url}/api/v2/memory/replicate",
                headers=node_a.headers,
                json={
                    "content": secret_fact,
                    "record_id": "rec-e2e-quorum-01",
                    "memory_type": "semantic",
                    "visibility_policy": "COLLECTIVE",
                },
            )
            assert rep_res.status_code == 200, rep_res.text
            rep_body = rep_res.json()
            assert rep_body["confirmations"] == 3
            assert rep_body["quorum_committed"] is True
            assert rep_body["runtime_state"] == "QUORUM_COMMITTED"
            assert set(rep_body["confirmed_nodes"]) == {id_a, id_b, id_c}
            assert len(rep_body["ack_proofs"]) == 2  # Signed ACK receipts from B and C

            # Read back via Node B and Node C HTTP endpoints
            read_c = client.get(f"{node_c.url}/api/v2/memory/replicated/rec-e2e-quorum-01", headers=node_c.headers)
            assert read_c.status_code == 200
            assert read_c.json()["envelope"]["content"] == secret_fact

            # ── 4, 5, 6, 7. Plan, Approve & Transfer Encrypted Survival State ─
            assess_res = client.post(
                f"{node_a.url}/api/v2/survival/assess",
                headers=node_a.headers,
                json={"override_metrics": {"ram_free_mb": 256.0, "cpu_percent": 35.0, "disk_percent": 25.0}},
            )
            assert assess_res.status_code == 200, assess_res.text
            assess_body = assess_res.json()
            assert assess_body["action"] == "AWAITING_HUMAN_APPROVAL"
            plan_id = assess_body["plan"]["plan_id"]
            assert assess_body["plan"]["target_nodes"][0]["node_id"] == id_b  # Selected B, NOT non-consenting C

            approve_res = client.post(
                f"{node_a.url}/api/v2/survival/approve",
                headers=node_a.headers,
                json={"plan_id": plan_id, "note": "Multi-node E2E owner approval"},
            )
            assert approve_res.status_code == 200, approve_res.text
            app_body = approve_res.json()
            assert app_body["committed"] is True
            assert app_body["status"] == "migration_committed"
            assert app_body["plan"]["status"] == "MIGRATION_COMMITTED"
            assert id_b in app_body["plan"]["verified_acks"]
            assert id_b in app_body["plan"]["commit_acks"]

            # Confirm Node B actually hosts Node A's committed snapshot via live HTTP status
            b_status = client.get(f"{node_b.url}/api/v2/survival/status", headers=node_b.headers).json()
            assert any(g["origin_node_id"] == id_a for g in b_status["hosted_guests"])

            # Confirm Node A ledger recorded MIGRATION_VERIFIED, NODE_JOINED, and MIGRATION_COMMITTED
            a_ledger = client.get(f"{node_a.url}/api/v2/blockchain/ledger", headers=node_a.headers).json()
            assert a_ledger["integrity"]["valid"] is True
            a_ev_types = {ev["event_type"] for ev in a_ledger["events"]}
            assert {"MIGRATION_INITIATED", "MIGRATION_VERIFIED", "NODE_JOINED", "MIGRATION_COMMITTED"} <= a_ev_types

            # ── 8. Simulate Primary Node Failure (Kill Node A & wipe its DB) ──
            node_a.stop()
            # Wipe volatile SQLite memory & distributed DB (preserve node_key.pem so identity persists)
            shutil.rmtree(node_a.data_dir / "knowledge_store", ignore_errors=True)
            assert not (node_a.data_dir / "knowledge_store").exists()

            # Confirm Node A port is dead while Node C can still read replicated data from Node B
            with pytest.raises(httpx.ConnectError):
                client.get(f"{node_a.url}/health")
            c_while_a_down = client.get(
                f"{node_c.url}/api/v2/memory/replicated/rec-e2e-quorum-01",
                headers=node_c.headers,
            )
            assert c_while_a_down.status_code == 200
            assert c_while_a_down.json()["envelope"]["content"] == secret_fact

            # ── 9. Recover Node A State From Consenting Replica (Node B) ───────
            node_a.start()
            # Re-register B & C on restarted Node A
            for peer_id, peer_url, peer_name in [(id_b, node_b.url, "node-b"), (id_c, node_c.url, "node-c")]:
                client.post(
                    f"{node_a.url}/api/v2/nodes/register",
                    headers=node_a.headers,
                    json={"node_id": peer_id, "endpoint": peer_url, "node_name": peer_name},
                )

            rec_res = client.post(
                f"{node_a.url}/api/v2/survival/recover",
                headers=node_a.headers,
                json={"replica_endpoint": node_b.url, "replica_node_id": id_b},
            )
            assert rec_res.status_code == 200, rec_res.text
            rec_body = rec_res.json()
            assert rec_body["recovered"] is True
            assert rec_body["from_replica_node_id"] == id_b
            assert rec_body["restored_memory_records"] >= 1
            recovered_contents = [r.get("content", "") for r in rec_body["state"]["memory_snapshot"]]
            assert secret_fact in recovered_contents

            # ── 10 & 11. Activate Owner Kill Switch & Verify Unauthorized Blocks
            # Unauthorized callers (no key or wrong key) MUST always fail closed
            assert client.post(f"{node_a.url}/api/v2/survival/shutdown", json={"mode": "hard"}).status_code in (401, 403)
            assert client.post(
                f"{node_a.url}/api/v2/memory/replicate",
                headers={"X-API-Key": "forged-key"},
                json={"content": "unauthorized"},
            ).status_code in (401, 403)

            # Owner activates HARD kill switch on Node A -> purges remote vault on B & memory acrossmesh!
            kill_res = client.post(
                f"{node_a.url}/api/v2/survival/shutdown",
                headers=node_a.headers,
                json={"mode": "hard", "reason": "e2e_final_owner_kill_switch"},
            )
            assert kill_res.status_code == 200, kill_res.text
            k_body = kill_res.json()
            assert k_body["kill_switch_active"] is True
            assert k_body["runtime_state"] == "KILL_SWITCH_ACTIVE"
            assert k_body["purge_summary"]["peer_purge_broadcasts"] >= 1

            # Verify status & stoppage of ALL post-kill operations on Node A
            pub_status = client.get(f"{node_a.url}/api/v2/survival/status").json()
            assert pub_status["status"] == "SHUTDOWN_ACTIVE"
            assert pub_status["runtime_state"] == "KILL_SWITCH_ACTIVE"
            assert client.post(
                f"{node_a.url}/api/v2/survival/assess",
                headers=node_a.headers,
                json={"override_metrics": {"ram_free_mb": 128.0}},
            ).status_code == 403
            assert client.post(
                f"{node_a.url}/api/v2/memory/replicate",
                headers=node_a.headers,
                json={"content": "Blocked after kill switch"},
            ).status_code == 403

            # Verify Node B hosted guest snapshot was cryptographically purged via GIP/2.0!
            b_status_after = client.get(f"{node_b.url}/api/v2/survival/status", headers=node_b.headers).json()
            assert not any(g["origin_node_id"] == id_a for g in b_status_after["hosted_guests"])

            # Verify ledger integrity on Node A & Node B remains valid
            assert client.get(f"{node_a.url}/api/v2/blockchain/ledger", headers=node_a.headers).json()["integrity"]["valid"] is True
            assert client.get(f"{node_b.url}/api/v2/blockchain/ledger", headers=node_b.headers).json()["integrity"]["valid"] is True
    finally:
        node_a.stop()
        node_b.stop()
        node_c.stop()
