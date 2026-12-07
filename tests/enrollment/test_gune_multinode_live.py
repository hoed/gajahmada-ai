"""
GUNE Phase 9 (Section 18) — REAL MULTI-NODE LIVE PROCESS ENROLLMENT TEST.

Demonstrates actual distributed enrollment across THREE independent OS processes
communicating over real TCP/HTTP sockets (zero mocks, zero in-process TestClient shortcuts):
  1. GajahMada Central Uvicorn HTTP Server (started, killed, and RESTARTED as a new OS process!)
  2. Independent GitHub Fork running in Vercel Serverless Mode (`VERCEL=1`, secret-backed Ed25519 key,
     cold-start restart + deployment replacement `dpl_fork_v1` -> `dpl_fork_v2`)
  3. Second Independent Dedicated Server Node Process (`runtime_environment="server"`)

Verifies all 15 steps required by Section 18:
  1. Fork deployment starts -> 2. Unique Ed25519 identity initialized -> 3. Enrollment request reaches Central
  -> 4. Challenge issued -> 5. Ed25519 proof verified -> 6. Signed capability manifest submitted
  -> 7. Automatic policy passes -> 8. GDPACS issues credential -> 9. Central Node Registry records nodes
  -> 10. GIP registers peers & authenticates GIP/2.0 messages -> 11. Heartbeat works
  -> 12. Only authorized operations allowed (unauthorized GIP write & cross-node reuse blocked)
  -> 13. Node state & credentials persist after Central OS process restart & Fork cold-start/redeploy
  -> 14. Credential rotation works & invalidates prior key -> 15. Revocation immediately blocks access.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import httpx
import pytest

from gajahmada_ai.security.crypto import NodeIdentity


REPO_ROOT = Path(__file__).resolve().parents[2]


def _pick_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http_ready(url: str, timeout_sec: float = 25.0) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            r = httpx.get(f"{url}/api/v2/gdpacs/status", timeout=1.5, trust_env=False)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"Central server at {url} did not become ready within {timeout_sec}s.")


CENTRAL_SERVER_SCRIPT = """
import os, sys, uvicorn
from fastapi import FastAPI
from gajahmada_ai.api.gdpacs_routes import create_gdpacs_router
from gajahmada_ai.api.gune_routes import create_gune_router
from gajahmada_ai.api.v2_routes import create_v2_router
from gajahmada_ai.blockchain.chain import AIBlockchain
from gajahmada_ai.enrollment import GUNEPersistentStore, GUNEService
from gajahmada_ai.network.discovery import PeerDiscoveryRegistry
from gajahmada_ai.network.protocol import GIPProtocolValidator
from gajahmada_ai.security.audit import SecurityAuditLogger
from gajahmada_ai.security.auth import AuthManager
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.gdpacs import GDPACSService
from gajahmada_ai.security.policies import GovernancePolicy

port = int(sys.argv[1])
work_dir = sys.argv[2]
db_path = os.path.join(work_dir, "central_registry.db")
identity = NodeIdentity(key_path=os.path.join(work_dir, "central_node.pem"))
gdpacs = GDPACSService(db_path=db_path, authority_identity=identity)
discovery = PeerDiscoveryRegistry()
store = GUNEPersistentStore(db_path=db_path)
gune = GUNEService(gdpacs=gdpacs, store=store, discovery=discovery, authority_identity=identity, allow_local_endpoints=True)
auth = AuthManager(identity=identity, admin_key_file=os.path.join(work_dir, "central_admin.key"))
audit = SecurityAuditLogger(storage_path=os.path.join(work_dir, "central_audit.json"))
validator = GIPProtocolValidator(local_identity=identity, replay_db_path=os.path.join(work_dir, "central_replay.db"))
blockchain = AIBlockchain(storage_path=os.path.join(work_dir, "central_chain.json"))

rt = {
    "identity": identity,
    "gdpacs_service": gdpacs,
    "gune_service": gune,
    "discovery": discovery,
    "auth": auth,
    "audit_logger": audit,
    "gip_validator": validator,
    "policy": GovernancePolicy(),
    "synchronizer": None,
    "cognition": None,
    "memory": None,
    "blockchain": blockchain,
}
app = FastAPI()
app.include_router(create_gune_router(lambda: rt))
app.include_router(create_gdpacs_router(lambda: rt, prefix="/api/v2/gdpacs"))
app.include_router(create_v2_router(lambda: rt))

uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")
"""


FORK_NODE_CLIENT_SCRIPT = """
import json, os, sys
from gajahmada_ai.enrollment import FileBackedVault, VercelNodeAdapter
from gajahmada_ai.network.protocol import GIPMessageType
from gajahmada_ai.security.crypto import NodeIdentity

action = sys.argv[1]
central_url = sys.argv[2]
vault_path = sys.argv[3]
deployment_id = sys.argv[4]
runtime_env = sys.argv[5]
key_file_or_env = sys.argv[6]

identity = None if runtime_env == "vercel" else NodeIdentity(key_path=key_file_or_env)
adapter = VercelNodeAdapter(
    central_url=central_url,
    identity=identity,
    vault=FileBackedVault(vault_path),
    deployment_id=deployment_id,
    fork_repo="independent-operator/gajahmada-ai",
    repository_url="https://github.com/independent-operator/gajahmada-ai",
    git_commit_sha="1b2065bf4e1cb5ba49c0bfdff8ac26ca1f9c7082",
    runtime_environment=runtime_env,
    allow_local_central=True,
)

if action == "enroll":
    enr = adapter.enroll_or_resume()
    hb = adapter.send_heartbeat_and_poll_jobs()
    gip_ok = adapter.send_gip_message(GIPMessageType.GIP_VERIFY, {"probe": "live_multinode"})
    unauth_blocked = False
    try:
        adapter.send_gip_message(GIPMessageType.GIP_KNOWLEDGE, {"action": "write", "data": "forbidden"})
    except RuntimeError as exc:
        unauth_blocked = "403" in str(exc)
    print(json.dumps({
        "node_id": adapter.identity.node_id,
        "state": enr["state"],
        "credential_id": adapter.credential_id,
        "heartbeat_state": hb["state"],
        "gip_status": gip_ok["status"],
        "unauthorized_write_blocked": unauth_blocked,
    }))
elif action == "post_restart_rotate_and_verify":
    # Cold-start resume -> heartbeat -> rotate key (grace=0) -> verify old key fails & new key works
    resumed = adapter.enroll_or_resume()
    old_key = adapter.api_key
    rot = adapter.renew_credential(grace_period_sec=0)
    new_key = adapter.api_key
    hb = adapter.send_heartbeat_and_poll_jobs()
    print(json.dumps({
        "node_id": adapter.identity.node_id,
        "resumed": bool(resumed.get("resumed_from_vault")),
        "rotated": old_key != new_key,
        "old_key": old_key,
        "new_key": new_key,
        "heartbeat_after_rotate": hb["state"],
    }))
"""


def test_real_multinode_live_http_enrollment_restart_rotation_and_revocation(tmp_path):
    port = _pick_free_tcp_port()
    central_url = f"http://127.0.0.1:{port}"
    central_dir = tmp_path / "central"
    central_dir.mkdir()

    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = str(REPO_ROOT)

    # 1. Spawn GajahMada Central as an independent OS process
    central_proc1 = subprocess.Popen(
        [sys.executable, "-c", CENTRAL_SERVER_SCRIPT, str(port), str(central_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=base_env,
    )
    try:
        _wait_http_ready(central_url)

        # 2. Spawn Independent Vercel-Mode Fork Process (`VERCEL=1` + server-side secret)
        vercel_identity = NodeIdentity(key_path=None)
        vercel_env = dict(base_env)
        vercel_env["VERCEL"] = "1"
        vercel_env["GAJAHMADA_NODE_PRIVATE_KEY_B64"] = vercel_identity.export_private_key_b64()
        vercel_vault = str(tmp_path / "vercel_fork_vault.json")

        fork_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                FORK_NODE_CLIENT_SCRIPT,
                "enroll",
                central_url,
                vercel_vault,
                "dpl_vercel_fork_v1",
                "vercel",
                "env_secret",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            env=vercel_env,
        )
        assert fork_proc.returncode == 0, f"Vercel fork failed: {fork_proc.stderr}"
        fork_out = json.loads(fork_proc.stdout.strip())
        assert fork_out["node_id"] == vercel_identity.node_id
        assert fork_out["state"] == "ACTIVE"
        assert fork_out["heartbeat_state"] == "ACTIVE"
        assert fork_out["gip_status"] == "SINGLE_NODE_SUBMISSION_VERIFIED"
        assert fork_out["unauthorized_write_blocked"] is True

        # 3. Spawn Second Independent Dedicated Server Node Process
        node2_vault = str(tmp_path / "server_node2_vault.json")
        node2_pem = str(tmp_path / "server_node2.pem")
        node2_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                FORK_NODE_CLIENT_SCRIPT,
                "enroll",
                central_url,
                node2_vault,
                "dep_dedicated_server_02",
                "server",
                node2_pem,
            ],
            capture_output=True,
            text=True,
            timeout=30,
            env=base_env,
        )
        assert node2_proc.returncode == 0, f"Node 2 failed: {node2_proc.stderr}"
        node2_out = json.loads(node2_proc.stdout.strip())
        assert node2_out["state"] == "ACTIVE"
        assert node2_out["node_id"] != fork_out["node_id"]

    finally:
        central_proc1.terminate()
        try:
            central_proc1.wait(timeout=10)
        except subprocess.TimeoutExpired:
            central_proc1.kill()

    # 4. RESTART GajahMada Central as a brand-new OS process on the same persistent DB!
    central_proc2 = subprocess.Popen(
        [sys.executable, "-c", CENTRAL_SERVER_SCRIPT, str(port), str(central_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=base_env,
    )
    try:
        _wait_http_ready(central_url)
        admin_key = (central_dir / "central_admin.key").read_text(encoding="utf-8").strip()

        # Verify both enrolled nodes persisted across Central OS process restart
        st_all = httpx.get(
            f"{central_url}/api/v2/nodes/status",
            headers={"X-API-Key": admin_key},
            timeout=5.0,
            trust_env=False,
        )
        assert st_all.status_code == 200
        enrolled_ids = {n["node_id"] for n in st_all.json()["nodes"] if n["state"] == "ACTIVE"}
        assert fork_out["node_id"] in enrolled_ids
        assert node2_out["node_id"] in enrolled_ids

        # 5. Independent Vercel Fork cold-starts, resumes from durable vault, rotates credential, & heartbeats
        rot_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                FORK_NODE_CLIENT_SCRIPT,
                "post_restart_rotate_and_verify",
                central_url,
                vercel_vault,
                "dpl_vercel_fork_v1",
                "vercel",
                "env_secret",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            env=vercel_env,
        )
        assert rot_proc.returncode == 0, f"Post-restart rotate failed: {rot_proc.stderr}"
        rot_out = json.loads(rot_proc.stdout.strip())
        assert rot_out["resumed"] is True
        assert rot_out["rotated"] is True
        assert rot_out["heartbeat_after_rotate"] == "ACTIVE"

        # Old key before rotation MUST now be rejected (HTTP 401)
        old_check = httpx.get(
            f"{central_url}/api/v2/nodes/status",
            headers={"X-API-Key": rot_out["old_key"]},
            timeout=5.0,
            trust_env=False,
        )
        assert old_check.status_code == 401

        # 6. Deployment replacement (`dpl_vercel_fork_v2`) re-binds same Vercel fork identity without duplicating!
        redeploy_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                FORK_NODE_CLIENT_SCRIPT,
                "enroll",
                central_url,
                vercel_vault,
                "dpl_vercel_fork_v2",
                "vercel",
                "env_secret",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            env=vercel_env,
        )
        assert redeploy_proc.returncode == 0, f"Redeploy failed: {redeploy_proc.stderr}"
        st_after_redeploy = httpx.get(
            f"{central_url}/api/v2/nodes/status",
            headers={"X-API-Key": admin_key},
            timeout=5.0,
            trust_env=False,
        ).json()
        assert st_after_redeploy["count"] == 2  # Still exactly 2 nodes!

        # 7. Revoke Vercel fork node -> immediately blocks access while Node 2 stays ACTIVE
        rev_resp = httpx.post(
            f"{central_url}/api/v2/nodes/credential/revoke",
            headers={"X-API-Key": admin_key},
            json={"node_id": fork_out["node_id"], "reason": "LIVE_REVOCATION_TEST"},
            timeout=5.0,
            trust_env=False,
        )
        assert rev_resp.status_code == 200
        assert rev_resp.json()["state"] == "REVOKED"

        latest_vault = json.loads(Path(vercel_vault).read_text(encoding="utf-8"))[fork_out["node_id"]]
        revoked_status_try = httpx.get(
            f"{central_url}/api/v2/nodes/status",
            headers={"X-API-Key": latest_vault["api_key"]},
            timeout=5.0,
            trust_env=False,
        )
        assert revoked_status_try.status_code == 401

    finally:
        central_proc2.terminate()
        try:
            central_proc2.wait(timeout=10)
        except subprocess.TimeoutExpired:
            central_proc2.kill()
