#!/usr/bin/env python3
"""
GajahMada AI — Federation Node Agent (Node 2+ Outbound-HTTPS Runner for Windows/Linux).

Connects a secondary federation node (e.g. Node 2 Windows PC) to Node 1 Central Control Plane
strictly via authenticated outbound HTTPS (`/api/v2/nodes/*`).

Security guarantees:
- Generates/loads an independent Ed25519 keypair per node (NEVER reuses Node 1's private key).
- NEVER accesses Node 1's Supabase PostgreSQL directly.
- Persists issued GDPACS `NODE_API_KEY` locally in a 0600 `FileBackedVault`.
- Executes only explicit allowlisted job types (`health_ping`, `capability_refresh`) unless
  additional handlers are registered.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gajahmada_ai.enrollment.vercel_adapter import FileBackedVault, VercelNodeAdapter
from gajahmada_ai.security.crypto import NodeIdentity

_STOP_REQUESTED = False


def _handle_stop(_signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def _execute_allowlisted_job(job: Dict[str, Any], adapter: VercelNodeAdapter) -> Dict[str, Any]:
    """Execute only strictly allowlisted federation control-plane jobs (no arbitrary shell/SQL)."""
    jtype = str(job.get("job_type") or "").strip().lower()
    if jtype == "health_ping":
        return {"ok": True, "node_id": adapter.identity.node_id, "pong_epoch": time.time()}
    if jtype == "capability_refresh":
        return {"ok": True, "node_id": adapter.identity.node_id, "runtime_environment": adapter.runtime_environment}
    return {"ok": False, "error": f"UNSUPPORTED_JOB_TYPE:{jtype}"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GajahMada Federation Node Agent (Outbound HTTPS to Node 1 Control Plane)")
    p.add_argument(
        "--central-url",
        default=os.environ.get("GAJAHMADA_CENTRAL_URL", "https://ai.gajahmada.web.id"),
        help="Node 1 Central Control Plane base URL",
    )
    p.add_argument(
        "--key-path",
        default=os.environ.get("GAJAHMADA_NODE_KEY_PATH", "./data/node2_key.pem"),
        help="Dedicated Ed25519 private key path for this node (never share Node 1 key)",
    )
    p.add_argument(
        "--vault-path",
        default=os.environ.get("GAJAHMADA_NODE_VAULT_PATH", "./data/node2_vault.json"),
        help="Local 0600 credential vault path for GDPACS NODE_API_KEY",
    )
    p.add_argument(
        "--deployment-id",
        default=os.environ.get("GAJAHMADA_DEPLOYMENT_ID", "gajahmada-node-2-windows"),
    )
    p.add_argument("--fork-repo", default=os.environ.get("GAJAHMADA_FORK_REPO", "hoed/gajahmada-node-2"))
    p.add_argument("--authority-node-id", default=os.environ.get("GAJAHMADA_AUTHORITY_NODE_ID", ""))
    p.add_argument("--runtime-env", default=os.environ.get("GAJAHMADA_NODE_RUNTIME_ENV", "local"))
    p.add_argument("--interval-sec", type=float, default=30.0, help="Heartbeat & job-poll interval in seconds")
    p.add_argument("--enroll-only", action="store_true", help="Enroll/verify node and exit")
    p.add_argument("--once", action="store_true", help="Run one enroll + heartbeat + job-ack cycle and exit")
    p.add_argument("--allow-local-central", action="store_true", help="Allow localhost Central URL for local testing")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    signal.signal(signal.SIGINT, _handle_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop)

    key_path = Path(args.key_path)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    identity = NodeIdentity(key_path=str(key_path), allow_env_key_secret=True)
    vault = FileBackedVault(str(Path(args.vault_path)))

    adapter = VercelNodeAdapter(
        central_url=args.central_url,
        identity=identity,
        vault=vault,
        deployment_id=args.deployment_id,
        fork_repo=args.fork_repo,
        runtime_environment=args.runtime_env,
        allow_local_central=args.allow_local_central,
        expected_authority_node_id=args.authority_node_id or None,
    )

    print(
        f"[NODE-AGENT] node_id={identity.node_id} deployment={args.deployment_id} central={args.central_url}",
        flush=True,
    )
    enr = adapter.enroll_or_resume()
    print(f"[NODE-AGENT] Enrollment result: state={enr.get('state')} cred_id={enr.get('credential_id')}", flush=True)
    if args.enroll_only:
        print(json.dumps({"node_id": identity.node_id, "enrollment": enr}, indent=2))
        return 0

    while not _STOP_REQUESTED:
        try:
            if adapter.state == "QUARANTINED":
                st = adapter.poll_enrollment_status()
                print(
                    f"[NODE-AGENT] Awaiting Node 1 admin approval (state={st.get('state')})",
                    flush=True,
                )
                if st.get("state") != "ACTIVE":
                    if args.once:
                        break
                    time.sleep(max(1.0, float(args.interval_sec)))
                    continue
            hb = adapter.send_heartbeat_and_poll_jobs(
                job_handler=lambda job: _execute_allowlisted_job(job, adapter),
            )
            acked = hb.get("acked_jobs") or []
            print(
                f"[NODE-AGENT] Heartbeat OK state={hb.get('state')} acked_jobs={len(acked)}",
                flush=True,
            )
        except Exception as exc:
            print(f"[NODE-AGENT][WARN] Heartbeat/job cycle error: {exc}", file=sys.stderr, flush=True)
        if args.once:
            break
        time.sleep(max(1.0, float(args.interval_sec)))

    print("[NODE-AGENT] Stopped cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
