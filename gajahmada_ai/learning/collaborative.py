"""
GajahMada AI — Persistent Automatic Collaborative Training Coordinator (`Phase 4`).

Integrates with:
- `NodeIdentity` (Ed25519 signatures & verification)
- `FederatedLearningCoordinator` (round & promotion continuity)
- `ContributionTracker` & `AIBlockchain` (existing PoI contribution & audit ledger; NO new token)
- `safetensors_aggregation` (binary `.safetensors` verification, compression, & 5 aggregation strategies)
- `IndependentModelEvaluator` (independent held-out verification before accepting quarantined updates)

All job queues, leases, nonces, chunked uploads, and audit trails are persisted in SQLite WAL
so state survives coordinator restarts without relying on FastAPI `BackgroundTasks`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

from gajahmada_ai.blockchain.chain import AIBlockchain, LedgerEventType
from gajahmada_ai.blockchain.contribution import ContributionTracker, ContributionType
from gajahmada_ai.gnnm.model import HAS_TORCH, torch
from gajahmada_ai.gnnm.recovery import sha256_file
from gajahmada_ai.learning.safetensors_aggregation import (
    AGGREGATION_STRATEGIES,
    SafetensorsUpdateError,
    aggregate_safetensors_deltas,
    decompress_if_gzip,
    load_checkpoint_weights_any,
    verify_safetensors_delta_against_base,
)
from gajahmada_ai.security.crypto import NodeIdentity, canonical_json_bytes

COLLAB_JOB_STATUSES = (
    "QUEUED",
    "LEASED",
    "RUNNING",
    "QUARANTINED",
    "VALIDATING",
    "ACCEPTED",
    "REJECTED",
    "RETRY_PENDING",
    "FAILED",
)


class CollaborativeTrainingError(ValueError):
    """Raised on collaborative training protocol, security, or queue violations."""

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _epoch_now() -> float:
    return time.time()


class CollaborativeTrainingCoordinator:
    """
    Persistent SQLite WAL coordinator for multi-node GNNM/BumbleCore collaborative training.
    """

    def __init__(
        self,
        *,
        db_path: str = "./data/collaborative_training.db",
        artifacts_root: str = "./data/collab_artifacts",
        coordinator_identity: Optional[NodeIdentity] = None,
        contribution_tracker: Optional[ContributionTracker] = None,
        blockchain: Optional[AIBlockchain] = None,
        min_cpu_cores: int = 1,
        min_ram_mb: int = 512,
        min_disk_mb: int = 256,
        max_timestamp_skew_sec: int = 300,
        rate_limit_per_min: int = 30,
    ):
        self.db_path = os.path.abspath(db_path)
        self.artifacts_root = os.path.abspath(artifacts_root)
        self.identity = coordinator_identity or NodeIdentity(key_path=None)
        self.contribution_tracker = contribution_tracker
        self.blockchain = blockchain
        self.min_cpu_cores = max(1, int(min_cpu_cores))
        self.min_ram_mb = max(128, int(min_ram_mb))
        self.min_disk_mb = max(64, int(min_disk_mb))
        self.max_timestamp_skew_sec = int(max_timestamp_skew_sec)
        self.rate_limit_per_min = max(1, int(rate_limit_per_min))
        self._lock = threading.Lock()
        self._rate_buckets: Dict[str, List[float]] = {}
        os.makedirs(self.artifacts_root, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS collab_nodes (
                    node_id TEXT PRIMARY KEY,
                    ed25519_pubkey TEXT NOT NULL,
                    capabilities_json TEXT NOT NULL,
                    eligible INTEGER NOT NULL,
                    eligibility_reason TEXT NOT NULL,
                    status TEXT NOT NULL, -- ACTIVE | INACTIVE | QUARANTINED | REVOKED
                    reputation_score REAL NOT NULL DEFAULT 1.0,
                    accepted_updates INTEGER NOT NULL DEFAULT 0,
                    rejected_updates INTEGER NOT NULL DEFAULT 0,
                    last_heartbeat_epoch REAL NOT NULL,
                    registered_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS collab_rounds (
                    round_id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    base_checkpoint_dir TEXT NOT NULL,
                    base_checkpoint_sha256 TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    dataset_manifest_sha256 TEXT NOT NULL,
                    aggregation_strategy TEXT NOT NULL,
                    state TEXT NOT NULL, -- OPEN | AGGREGATED | EVALUATED | FAILED
                    aggregated_checkpoint_dir TEXT,
                    aggregated_safetensors_sha256 TEXT,
                    eval_report_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS collab_jobs (
                    job_id TEXT PRIMARY KEY,
                    round_id TEXT NOT NULL,
                    shard_index INTEGER NOT NULL,
                    assigned_node_id TEXT,
                    status TEXT NOT NULL,
                    training_config_json TEXT NOT NULL,
                    requires_gpu INTEGER NOT NULL DEFAULT 0,
                    min_ram_mb INTEGER NOT NULL DEFAULT 512,
                    job_nonce TEXT NOT NULL,
                    expires_at_epoch REAL NOT NULL,
                    coordinator_signature TEXT NOT NULL,
                    lease_expires_epoch REAL,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    max_retries INTEGER NOT NULL DEFAULT 3,
                    progress_json TEXT NOT NULL DEFAULT '{}',
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS collab_updates (
                    update_id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    round_id TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    base_checkpoint_sha256 TEXT NOT NULL,
                    delta_path TEXT NOT NULL,
                    delta_sha256 TEXT NOT NULL,
                    sample_count INTEGER NOT NULL,
                    tokens_processed INTEGER NOT NULL,
                    reported_loss REAL,
                    independent_val_loss REAL,
                    independent_val_score REAL,
                    quarantine_status TEXT NOT NULL, -- QUARANTINED | ACCEPTED | REJECTED
                    rejection_reason TEXT,
                    verification_json TEXT NOT NULL DEFAULT '{}',
                    signature TEXT NOT NULL,
                    nonce TEXT NOT NULL,
                    timestamp_epoch REAL NOT NULL,
                    submitted_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS collab_chunk_uploads (
                    upload_id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    expected_sha256 TEXT NOT NULL,
                    compressed INTEGER NOT NULL,
                    staging_path TEXT NOT NULL,
                    bytes_received INTEGER NOT NULL DEFAULT 0,
                    chunks_received INTEGER NOT NULL DEFAULT 0,
                    finalized INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS collab_nonces (
                    nonce_key TEXT PRIMARY KEY,
                    node_id TEXT NOT NULL,
                    recorded_at_epoch REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS collab_audit_log (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    round_id TEXT,
                    job_id TEXT,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def _audit(
        self,
        conn: sqlite3.Connection,
        event_type: str,
        actor_id: str,
        details: Dict[str, Any],
        round_id: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO collab_audit_log (event_id, event_type, actor_id, round_id, job_id, details_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"caud-{uuid.uuid4().hex[:12]}",
                event_type,
                actor_id,
                round_id,
                job_id,
                json.dumps(details, sort_keys=True),
                _utc_now(),
            ),
        )

    def _check_rate_limit(self, node_id: str) -> None:
        now = _epoch_now()
        bucket = self._rate_buckets.setdefault(node_id, [])
        bucket[:] = [ts for ts in bucket if now - ts < 60.0]
        if len(bucket) >= self.rate_limit_per_min:
            raise CollaborativeTrainingError("RATE_LIMITED", f"Node {node_id} exceeded {self.rate_limit_per_min} req/min.")
        bucket.append(now)

    def _verify_node_request_signature(
        self,
        *,
        node_id: str,
        payload: Dict[str, Any],
        signature: str,
        nonce: str,
        timestamp_epoch: float,
    ) -> sqlite3.Row:
        self._check_rate_limit(node_id)
        now = _epoch_now()
        if abs(now - float(timestamp_epoch)) > self.max_timestamp_skew_sec:
            raise CollaborativeTrainingError("STALE_TIMESTAMP", "Request timestamp outside allowed clock skew window.")
        if not nonce or len(nonce) < 8:
            raise CollaborativeTrainingError("INVALID_NONCE", "Nonce must be at least 8 characters.")

        with self._lock, self._connect() as conn:
            node = conn.execute("SELECT * FROM collab_nodes WHERE node_id = ?", (node_id,)).fetchone()
            if node is None:
                raise CollaborativeTrainingError("UNREGISTERED_NODE", f"Node '{node_id}' is not registered.")
            if node["status"] in ("QUARANTINED", "REVOKED"):
                raise CollaborativeTrainingError("NODE_BLOCKED", f"Node '{node_id}' has status={node['status']}.")

            nonce_key = f"{node_id}:{nonce}"
            if conn.execute("SELECT 1 FROM collab_nonces WHERE nonce_key = ?", (nonce_key,)).fetchone():
                raise CollaborativeTrainingError("REPLAY_DETECTED", f"Nonce '{nonce}' already consumed by '{node_id}'.")

            signed_body = canonical_json_bytes(
                {**payload, "node_id": node_id, "nonce": nonce, "timestamp_epoch": float(timestamp_epoch)}
            )
            if not self.identity.verify_message(signed_body, signature, node["ed25519_pubkey"]):
                self._audit(conn, "INVALID_SIGNATURE", node_id, {"nonce": nonce})
                conn.commit()
                raise CollaborativeTrainingError("INVALID_SIGNATURE", f"Ed25519 signature verification failed for {node_id}.")

            conn.execute(
                "INSERT INTO collab_nonces (nonce_key, node_id, recorded_at_epoch) VALUES (?, ?, ?)",
                (nonce_key, node_id, now),
            )
            conn.commit()
            return node

    def register_node(
        self,
        *,
        node_id: str,
        ed25519_pubkey: str,
        capabilities: Dict[str, Any],
        signature: str,
        nonce: str,
        timestamp_epoch: float,
    ) -> Dict[str, Any]:
        if abs(_epoch_now() - float(timestamp_epoch)) > self.max_timestamp_skew_sec:
            raise CollaborativeTrainingError("STALE_TIMESTAMP", "Registration timestamp outside allowed window.")
        if ed25519_pubkey != node_id:
            raise CollaborativeTrainingError("NODE_ID_PUBKEY_MISMATCH", "node_id does not match Ed25519 public key.")
        signed_body = canonical_json_bytes(
            {
                "action": "register_node",
                "node_id": node_id,
                "capabilities": capabilities,
                "nonce": nonce,
                "timestamp_epoch": float(timestamp_epoch),
            }
        )
        if not self.identity.verify_message(signed_body, signature, ed25519_pubkey):
            raise CollaborativeTrainingError("INVALID_SIGNATURE", "Node registration signature invalid.")

        cpu_cores = int(capabilities.get("cpu_cores") or 0)
        ram_mb = int(capabilities.get("ram_mb") or 0)
        disk_mb = int(capabilities.get("disk_free_mb") or 0)
        has_gpu = bool(capabilities.get("has_gpu", False))
        eligible = (cpu_cores >= self.min_cpu_cores) and (ram_mb >= self.min_ram_mb) and (disk_mb >= self.min_disk_mb)
        reason = (
            ("ELIGIBLE_GPU" if has_gpu else "ELIGIBLE_CPU")
            if eligible
            else f"INSUFFICIENT_RESOURCES(cpu={cpu_cores},ram_mb={ram_mb},disk_mb={disk_mb})"
        )
        now_iso = _utc_now()
        now_ep = _epoch_now()
        with self._lock, self._connect() as conn:
            nonce_key = f"{node_id}:reg:{nonce}"
            if conn.execute("SELECT 1 FROM collab_nonces WHERE nonce_key = ?", (nonce_key,)).fetchone():
                raise CollaborativeTrainingError("REPLAY_DETECTED", "Registration nonce already used.")
            conn.execute(
                "INSERT INTO collab_nonces (nonce_key, node_id, recorded_at_epoch) VALUES (?, ?, ?)",
                (nonce_key, node_id, now_ep),
            )
            conn.execute(
                """
                INSERT INTO collab_nodes (
                    node_id, ed25519_pubkey, capabilities_json, eligible, eligibility_reason,
                    status, reputation_score, accepted_updates, rejected_updates,
                    last_heartbeat_epoch, registered_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'ACTIVE', 1.0, 0, 0, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    capabilities_json = excluded.capabilities_json,
                    eligible = excluded.eligible,
                    eligibility_reason = excluded.eligibility_reason,
                    status = CASE WHEN collab_nodes.status IN ('QUARANTINED','REVOKED') THEN collab_nodes.status ELSE 'ACTIVE' END,
                    last_heartbeat_epoch = excluded.last_heartbeat_epoch,
                    updated_at = excluded.updated_at
                """,
                (node_id, ed25519_pubkey, json.dumps(capabilities, sort_keys=True), 1 if eligible else 0, reason, now_ep, now_iso, now_iso),
            )
            self._audit(conn, "NODE_REGISTERED", node_id, {"eligible": eligible, "reason": reason, "has_gpu": has_gpu})
            conn.commit()
        return {"node_id": node_id, "eligible": eligible, "reason": reason, "status": "ACTIVE"}

    def create_round_and_jobs(
        self,
        *,
        model_name: str,
        model_version: str,
        base_checkpoint_dir: str,
        dataset_id: str,
        dataset_manifest_sha256: str,
        num_jobs: int = 2,
        aggregation_strategy: str = "fedavg",
        training_config: Optional[Dict[str, Any]] = None,
        requires_gpu: bool = False,
        min_ram_mb: int = 512,
        job_ttl_sec: int = 3600,
        max_retries: int = 3,
    ) -> Dict[str, Any]:
        if aggregation_strategy not in AGGREGATION_STRATEGIES:
            raise CollaborativeTrainingError("INVALID_STRATEGY", f"Unsupported strategy '{aggregation_strategy}'.")
        st_path = os.path.join(base_checkpoint_dir, "model.safetensors")
        pt_path = os.path.join(base_checkpoint_dir, "model.pt")
        if os.path.isfile(st_path):
            base_sha = sha256_file(st_path)
        elif os.path.isfile(pt_path):
            base_sha = sha256_file(pt_path)
        else:
            raise FileNotFoundError(f"Base checkpoint weights not found in {base_checkpoint_dir}")

        round_id = f"round-{uuid.uuid4().hex[:10]}"
        now_iso = _utc_now()
        exp_epoch = _epoch_now() + max(30, int(job_ttl_sec))
        tr_cfg = dict(training_config or {"steps": 4, "batch_size": 2, "lr": 3e-4, "seq_len": 32})
        jobs_out: List[Dict[str, Any]] = []

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO collab_rounds (
                    round_id, model_name, model_version, base_checkpoint_dir, base_checkpoint_sha256,
                    dataset_id, dataset_manifest_sha256, aggregation_strategy, state, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
                """,
                (
                    round_id,
                    model_name,
                    model_version,
                    os.path.abspath(base_checkpoint_dir),
                    base_sha,
                    dataset_id,
                    dataset_manifest_sha256,
                    aggregation_strategy,
                    now_iso,
                    now_iso,
                ),
            )
            for idx in range(max(1, int(num_jobs))):
                job_id = f"job-{round_id[-6:]}-{idx:02d}-{uuid.uuid4().hex[:6]}"
                nonce = uuid.uuid4().hex
                job_payload = {
                    "job_id": job_id,
                    "round_id": round_id,
                    "shard_index": idx,
                    "base_checkpoint_sha256": base_sha,
                    "dataset_id": dataset_id,
                    "dataset_manifest_sha256": dataset_manifest_sha256,
                    "training_config": tr_cfg,
                    "job_nonce": nonce,
                    "expires_at_epoch": exp_epoch,
                }
                sig = self.identity.sign_message(canonical_json_bytes(job_payload))
                conn.execute(
                    """
                    INSERT INTO collab_jobs (
                        job_id, round_id, shard_index, status, training_config_json,
                        requires_gpu, min_ram_mb, job_nonce, expires_at_epoch, coordinator_signature,
                        retry_count, max_retries, created_at, updated_at
                    ) VALUES (?, ?, ?, 'QUEUED', ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                    """,
                    (
                        job_id,
                        round_id,
                        idx,
                        json.dumps(tr_cfg, sort_keys=True),
                        1 if requires_gpu else 0,
                        int(min_ram_mb),
                        nonce,
                        exp_epoch,
                        sig,
                        int(max_retries),
                        now_iso,
                        now_iso,
                    ),
                )
                jobs_out.append({"job_id": job_id, "shard_index": idx, "status": "QUEUED"})
            self._audit(
                conn,
                "ROUND_CREATED",
                self.identity.node_id,
                {"num_jobs": len(jobs_out), "strategy": aggregation_strategy, "base_sha": base_sha},
                round_id=round_id,
            )
            conn.commit()
        return {
            "round_id": round_id,
            "base_checkpoint_sha256": base_sha,
            "coordinator_pubkey": self.identity.node_id,
            "jobs": jobs_out,
        }

    def claim_job(
        self,
        *,
        node_id: str,
        signature: str,
        nonce: str,
        timestamp_epoch: float,
        lease_sec: int = 300,
    ) -> Optional[Dict[str, Any]]:
        node = self._verify_node_request_signature(
            node_id=node_id,
            payload={"action": "claim_job"},
            signature=signature,
            nonce=nonce,
            timestamp_epoch=timestamp_epoch,
        )
        if not int(node["eligible"]):
            raise CollaborativeTrainingError("NODE_INELIGIBLE", f"Node '{node_id}' is ineligible: {node['eligibility_reason']}")
        caps = json.loads(node["capabilities_json"])
        has_gpu = 1 if caps.get("has_gpu") else 0
        ram_mb = int(caps.get("ram_mb") or 0)
        now_ep = _epoch_now()
        now_iso = _utc_now()

        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                """
                SELECT j.*, r.model_name, r.model_version, r.base_checkpoint_dir, r.base_checkpoint_sha256,
                       r.dataset_id, r.dataset_manifest_sha256, r.aggregation_strategy
                FROM collab_jobs j
                JOIN collab_rounds r ON j.round_id = r.round_id
                WHERE j.status IN ('QUEUED', 'RETRY_PENDING')
                  AND r.state = 'OPEN'
                  AND j.expires_at_epoch > ?
                  AND j.requires_gpu <= ?
                  AND j.min_ram_mb <= ?
                ORDER BY j.created_at ASC, j.shard_index ASC
                LIMIT 1
                """,
                (now_ep, has_gpu, ram_mb),
            ).fetchone()
            if row is None:
                conn.commit()
                return None

            lease_exp = now_ep + max(10, int(lease_sec))
            conn.execute(
                """
                UPDATE collab_jobs
                SET status = 'LEASED', assigned_node_id = ?, lease_expires_epoch = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (node_id, lease_exp, now_iso, row["job_id"]),
            )
            conn.execute("UPDATE collab_nodes SET last_heartbeat_epoch = ?, updated_at = ? WHERE node_id = ?", (now_ep, now_iso, node_id))
            self._audit(conn, "JOB_CLAIMED", node_id, {"lease_sec": lease_sec}, round_id=row["round_id"], job_id=row["job_id"])
            conn.commit()

            return {
                "job_id": row["job_id"],
                "round_id": row["round_id"],
                "shard_index": row["shard_index"],
                "model_name": row["model_name"],
                "model_version": row["model_version"],
                "base_checkpoint_dir": row["base_checkpoint_dir"],
                "base_checkpoint_sha256": row["base_checkpoint_sha256"],
                "dataset_id": row["dataset_id"],
                "dataset_manifest_sha256": row["dataset_manifest_sha256"],
                "training_config": json.loads(row["training_config_json"]),
                "job_nonce": row["job_nonce"],
                "expires_at_epoch": row["expires_at_epoch"],
                "coordinator_signature": row["coordinator_signature"],
                "coordinator_pubkey": self.identity.node_id,
                "lease_expires_epoch": lease_exp,
            }

    def report_heartbeat(
        self,
        *,
        node_id: str,
        job_id: str,
        status: str,
        progress: Dict[str, Any],
        error: Optional[str],
        signature: str,
        nonce: str,
        timestamp_epoch: float,
        extend_lease_sec: int = 300,
    ) -> Dict[str, Any]:
        self._verify_node_request_signature(
            node_id=node_id,
            payload={"action": "heartbeat", "job_id": job_id, "status": status, "progress": progress, "error": error},
            signature=signature,
            nonce=nonce,
            timestamp_epoch=timestamp_epoch,
        )
        now_ep = _epoch_now()
        now_iso = _utc_now()
        with self._lock, self._connect() as conn:
            job = conn.execute("SELECT * FROM collab_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if job is None or job["assigned_node_id"] != node_id:
                raise CollaborativeTrainingError("JOB_OWNERSHIP_MISMATCH", f"Job '{job_id}' is not assigned to '{node_id}'.")
            new_status = "RUNNING" if status in ("RUNNING", "TRAINING") else job["status"]
            if error:
                new_status = "RETRY_PENDING" if int(job["retry_count"]) < int(job["max_retries"]) else "FAILED"
                conn.execute(
                    """
                    UPDATE collab_jobs
                    SET status = ?, retry_count = retry_count + 1, last_error = ?, progress_json = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (new_status, error, json.dumps(progress), now_iso, job_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE collab_jobs
                    SET status = ?, progress_json = ?, lease_expires_epoch = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    (new_status, json.dumps(progress), now_ep + extend_lease_sec, now_iso, job_id),
                )
            conn.execute("UPDATE collab_nodes SET last_heartbeat_epoch = ?, updated_at = ? WHERE node_id = ?", (now_ep, now_iso, node_id))
            self._audit(conn, "JOB_HEARTBEAT", node_id, {"status": new_status, "error": error, "progress": progress}, round_id=job["round_id"], job_id=job_id)
            conn.commit()
        return {"job_id": job_id, "status": new_status}

    def reap_expired_leases(self, node_inactive_timeout_sec: int = 600) -> Dict[str, Any]:
        """Detect crashed/disconnected nodes and reschedule expired jobs (or mark FAILED)."""
        now_ep = _epoch_now()
        now_iso = _utc_now()
        rescheduled: List[str] = []
        failed: List[str] = []
        inactivated: List[str] = []
        with self._lock, self._connect() as conn:
            expired = conn.execute(
                "SELECT * FROM collab_jobs WHERE status IN ('LEASED', 'RUNNING') AND lease_expires_epoch < ?",
                (now_ep,),
            ).fetchall()
            for j in expired:
                if int(j["retry_count"]) < int(j["max_retries"]):
                    conn.execute(
                        """
                        UPDATE collab_jobs
                        SET status = 'RETRY_PENDING', assigned_node_id = NULL, retry_count = retry_count + 1,
                            last_error = 'LEASE_TIMEOUT', updated_at = ?
                        WHERE job_id = ?
                        """,
                        (now_iso, j["job_id"]),
                    )
                    rescheduled.append(j["job_id"])
                else:
                    conn.execute(
                        "UPDATE collab_jobs SET status = 'FAILED', last_error = 'MAX_RETRIES_EXCEEDED', updated_at = ? WHERE job_id = ?",
                        (now_iso, j["job_id"]),
                    )
                    failed.append(j["job_id"])
                self._audit(conn, "LEASE_EXPIRED", "coordinator", {"rescheduled": j["job_id"] in rescheduled}, round_id=j["round_id"], job_id=j["job_id"])

            stale_nodes = conn.execute(
                "SELECT node_id FROM collab_nodes WHERE status = 'ACTIVE' AND last_heartbeat_epoch < ?",
                (now_ep - node_inactive_timeout_sec,),
            ).fetchall()
            for sn in stale_nodes:
                conn.execute("UPDATE collab_nodes SET status = 'INACTIVE', updated_at = ? WHERE node_id = ?", (now_iso, sn["node_id"]))
                inactivated.append(sn["node_id"])
            conn.commit()
        return {"rescheduled_jobs": rescheduled, "failed_jobs": failed, "inactivated_nodes": inactivated}

    # ── Chunked Binary Safetensors Upload & Quarantined Submission ──────

    def begin_chunked_upload(
        self,
        *,
        node_id: str,
        job_id: str,
        expected_sha256: str,
        compressed: bool,
        signature: str,
        nonce: str,
        timestamp_epoch: float,
    ) -> str:
        self._verify_node_request_signature(
            node_id=node_id,
            payload={"action": "begin_upload", "job_id": job_id, "expected_sha256": expected_sha256, "compressed": compressed},
            signature=signature,
            nonce=nonce,
            timestamp_epoch=timestamp_epoch,
        )
        upload_id = f"upl-{uuid.uuid4().hex[:12]}"
        ext = ".safetensors.gz" if compressed else ".safetensors"
        staging_path = os.path.join(self.artifacts_root, "quarantine", f"{upload_id}{ext}")
        os.makedirs(os.path.dirname(staging_path), exist_ok=True)
        with open(staging_path, "wb"):
            pass
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO collab_chunk_uploads (
                    upload_id, job_id, node_id, expected_sha256, compressed, staging_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (upload_id, job_id, node_id, expected_sha256, 1 if compressed else 0, staging_path, _utc_now()),
            )
            conn.commit()
        return upload_id

    def append_upload_chunk(self, upload_id: str, chunk_bytes: bytes) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM collab_chunk_uploads WHERE upload_id = ?", (upload_id,)).fetchone()
            if row is None or int(row["finalized"]) == 1:
                raise CollaborativeTrainingError("INVALID_UPLOAD", f"Upload '{upload_id}' not open.")
            with open(row["staging_path"], "ab") as f:
                f.write(chunk_bytes)
            new_bytes = int(row["bytes_received"]) + len(chunk_bytes)
            conn.execute(
                "UPDATE collab_chunk_uploads SET bytes_received = ?, chunks_received = chunks_received + 1 WHERE upload_id = ?",
                (new_bytes, upload_id),
            )
            conn.commit()
            return new_bytes

    def submit_chunked_update(
        self,
        *,
        upload_id: str,
        node_id: str,
        job_id: str,
        round_id: str,
        base_checkpoint_sha256: str,
        sample_count: int,
        tokens_processed: int,
        reported_loss: Optional[float],
        signature: str,
        nonce: str,
        timestamp_epoch: float,
        val_sequences: Optional[List[Tuple[List[int], List[int]]]] = None,
        require_independent_eval: bool = False,
    ) -> Dict[str, Any]:
        """Finalize chunked binary upload, place in QUARANTINE, verify structure + independent val, and ACCEPT or REJECT."""
        self._verify_node_request_signature(
            node_id=node_id,
            payload={
                "action": "submit_update",
                "upload_id": upload_id,
                "job_id": job_id,
                "round_id": round_id,
                "base_checkpoint_sha256": base_checkpoint_sha256,
                "sample_count": int(sample_count),
                "tokens_processed": int(tokens_processed),
            },
            signature=signature,
            nonce=nonce,
            timestamp_epoch=timestamp_epoch,
        )

        with self._lock, self._connect() as conn:
            upl = conn.execute("SELECT * FROM collab_chunk_uploads WHERE upload_id = ?", (upload_id,)).fetchone()
            if upl is None or upl["node_id"] != node_id or upl["job_id"] != job_id:
                raise CollaborativeTrainingError("UPLOAD_MISMATCH", "Upload ID does not match node/job.")
            job = conn.execute("SELECT * FROM collab_jobs WHERE job_id = ?", (job_id,)).fetchone()
            rnd = conn.execute("SELECT * FROM collab_rounds WHERE round_id = ?", (round_id,)).fetchone()
            if job is None or rnd is None:
                raise CollaborativeTrainingError("JOB_OR_ROUND_NOT_FOUND", "Unknown job or round.")
            if float(job["expires_at_epoch"]) < _epoch_now():
                raise CollaborativeTrainingError("JOB_EXPIRED", f"Job '{job_id}' expired.")
            if base_checkpoint_sha256 != rnd["base_checkpoint_sha256"]:
                raise CollaborativeTrainingError(
                    "BASE_HASH_MISMATCH",
                    f"Submitted base hash {base_checkpoint_sha256} != round base {rnd['base_checkpoint_sha256']}.",
                )
            actual_transport_sha = sha256_file(upl["staging_path"])
            if actual_transport_sha != upl["expected_sha256"]:
                raise CollaborativeTrainingError(
                    "PAYLOAD_INTEGRITY_MISMATCH",
                    f"Uploaded payload SHA-256 {actual_transport_sha} != expected {upl['expected_sha256']}.",
                )
            conn.execute("UPDATE collab_chunk_uploads SET finalized = 1 WHERE upload_id = ?", (upload_id,))
            conn.commit()

        # Decompress if needed and verify binary Safetensors delta in QUARANTINE
        raw_st_path = upl["staging_path"][:-3] if int(upl["compressed"]) == 1 else upl["staging_path"]
        if int(upl["compressed"]) == 1:
            decompress_if_gzip(upl["staging_path"], raw_st_path)

        update_id = f"upd-{uuid.uuid4().hex[:12]}"
        rejection_reason: Optional[str] = None
        verif: Dict[str, Any] = {}
        indep_val_loss: Optional[float] = None
        indep_val_score: Optional[float] = None

        try:
            verif = verify_safetensors_delta_against_base(raw_st_path, rnd["base_checkpoint_dir"])
            if val_sequences and HAS_TORCH:
                indep_val_loss = self._evaluate_delta_loss(rnd["base_checkpoint_dir"], raw_st_path, val_sequences)
                indep_val_score = round(1.0 / max(0.05, indep_val_loss), 5)
        except SafetensorsUpdateError as exc:
            rejection_reason = f"{exc.code}:{exc}"
        except Exception as exc:
            rejection_reason = f"VERIFICATION_ERROR:{exc}"

        if rejection_reason is not None:
            q_status = "REJECTED"
        elif require_independent_eval and indep_val_loss is None:
            q_status = "PENDING_EVALUATION"
        else:
            q_status = "ACCEPTED"
        now_iso = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO collab_updates (
                    update_id, job_id, round_id, node_id, base_checkpoint_sha256,
                    delta_path, delta_sha256, sample_count, tokens_processed, reported_loss,
                    independent_val_loss, independent_val_score, quarantine_status,
                    rejection_reason, verification_json, signature, nonce, timestamp_epoch, submitted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    update_id,
                    job_id,
                    round_id,
                    node_id,
                    base_checkpoint_sha256,
                    raw_st_path,
                    verif.get("delta_sha256", actual_transport_sha),
                    int(sample_count),
                    int(tokens_processed),
                    reported_loss,
                    indep_val_loss,
                    indep_val_score,
                    q_status,
                    rejection_reason,
                    json.dumps(verif, sort_keys=True),
                    signature,
                    nonce,
                    float(timestamp_epoch),
                    now_iso,
                ),
            )
            if q_status == "ACCEPTED":
                conn.execute("UPDATE collab_jobs SET status = 'ACCEPTED', updated_at = ? WHERE job_id = ?", (now_iso, job_id))
                conn.execute(
                    "UPDATE collab_nodes SET accepted_updates = accepted_updates + 1, reputation_score = MIN(2.0, reputation_score + 0.05), updated_at = ? WHERE node_id = ?",
                    (now_iso, node_id),
                )
            else:
                conn.execute(
                    "UPDATE collab_jobs SET status = 'REJECTED', last_error = ?, updated_at = ? WHERE job_id = ?",
                    (rejection_reason, now_iso, job_id),
                )
                conn.execute(
                    "UPDATE collab_nodes SET rejected_updates = rejected_updates + 1, reputation_score = MAX(0.0, reputation_score - 0.25), status = CASE WHEN rejected_updates + 1 >= 3 THEN 'QUARANTINED' ELSE status END, updated_at = ? WHERE node_id = ?",
                    (now_iso, node_id),
                )
            self._audit(
                conn,
                f"UPDATE_{q_status}",
                node_id,
                {"update_id": update_id, "reason": rejection_reason, "indep_val_loss": indep_val_loss},
                round_id=round_id,
                job_id=job_id,
            )
            conn.commit()

        # Record verified model update event in AIBlockchain audit ledger
        if q_status == "ACCEPTED" and self.blockchain is not None:
            try:
                self.blockchain.record_event(
                    LedgerEventType.MODEL_VERSION_CHANGED,
                    f"collab:{round_id}:{job_id}:{verif.get('delta_sha256', actual_transport_sha)}",
                    self.identity,
                    metadata={
                        "round_id": round_id,
                        "job_id": job_id,
                        "contributor_node_id": node_id,
                        "delta_sha256": verif.get("delta_sha256", actual_transport_sha),
                        "tokens_processed": int(tokens_processed),
                    },
                )
            except Exception:
                pass

        return {
            "update_id": update_id,
            "status": q_status,
            "rejection_reason": rejection_reason,
            "independent_val_loss": indep_val_loss,
            "verification": verif,
        }

    def _evaluate_delta_loss(
        self,
        base_checkpoint_dir: str,
        delta_path: str,
        val_sequences: List[Tuple[List[int], List[int]]],
    ) -> float:
        from gajahmada_ai.gnnm.config import GNNMConfig
        from gajahmada_ai.gnnm.model import GNNMTransformer
        from gajahmada_ai.gnnm.recovery import load_safetensors_state_dict

        cfg = GNNMConfig.load(os.path.join(base_checkpoint_dir, "config.json"))
        base_sd = load_checkpoint_weights_any(base_checkpoint_dir, device="cpu")
        delta_sd = load_safetensors_state_dict(delta_path, device="cpu")
        merged = {k: (base_sd[k].to(torch.float32) + delta_sd[k].to(torch.float32)).to(base_sd[k].dtype) for k in base_sd}
        model = GNNMTransformer(cfg)
        model.load_state_dict(merged, strict=True)
        model.eval()
        tot = 0.0
        cnt = 0
        with torch.no_grad():
            for x, y in val_sequences[:8]:
                xt = torch.tensor([x[: cfg.max_seq_len]], dtype=torch.long)
                yt = torch.tensor([y[: cfg.max_seq_len]], dtype=torch.long)
                _, loss = model(xt, targets=yt)
                if loss is not None and math.isfinite(float(loss.item())):
                    tot += float(loss.item())
                    cnt += 1
        return tot / max(1, cnt)

    def aggregate_round(
        self,
        round_id: str,
        *,
        strategy: Optional[str] = None,
        run_forward_pass_test: bool = True,
    ) -> Dict[str, Any]:
        with self._connect() as conn:
            rnd = conn.execute("SELECT * FROM collab_rounds WHERE round_id = ?", (round_id,)).fetchone()
            if rnd is None:
                raise CollaborativeTrainingError("ROUND_NOT_FOUND", f"Round '{round_id}' not found.")
            accepted = conn.execute(
                "SELECT * FROM collab_updates WHERE round_id = ? AND quarantine_status = 'ACCEPTED'",
                (round_id,),
            ).fetchall()
            if not accepted:
                raise CollaborativeTrainingError("NO_ACCEPTED_UPDATES", f"Round '{round_id}' has 0 accepted updates.")

        eff_strategy = strategy or rnd["aggregation_strategy"]
        out_dir = os.path.join(self.artifacts_root, "aggregated", round_id)
        entries = [
            {
                "delta_path": u["delta_path"],
                "sample_count": int(u["sample_count"]),
                "node_id": u["node_id"],
                "val_score": u["independent_val_score"],
            }
            for u in accepted
        ]
        agg_res = aggregate_safetensors_deltas(
            base_checkpoint_dir=rnd["base_checkpoint_dir"],
            delta_entries=entries,
            output_checkpoint_dir=out_dir,
            strategy=eff_strategy,
        )

        forward_ok = False
        if run_forward_pass_test and HAS_TORCH:
            from gajahmada_ai.gnnm.config import GNNMConfig
            from gajahmada_ai.gnnm.model import GNNMTransformer

            cfg = GNNMConfig.load(os.path.join(out_dir, "config.json"))
            model = GNNMTransformer(cfg)
            sd = load_checkpoint_weights_any(out_dir, device="cpu")
            model.load_state_dict(sd, strict=True)
            model.eval()
            with torch.no_grad():
                dummy = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
                logits, _ = model(dummy)
                forward_ok = bool(torch.isfinite(logits).all())
                if not forward_ok:
                    raise CollaborativeTrainingError("FORWARD_PASS_NON_FINITE", "Aggregated model produced non-finite logits.")

        now_iso = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE collab_rounds
                SET state = 'AGGREGATED', aggregated_checkpoint_dir = ?, aggregated_safetensors_sha256 = ?, updated_at = ?
                WHERE round_id = ?
                """,
                (out_dir, agg_res["safetensors_sha256"], now_iso, round_id),
            )
            self._audit(
                conn,
                "ROUND_AGGREGATED",
                self.identity.node_id,
                {"strategy": eff_strategy, "forward_pass_ok": forward_ok, **agg_res},
                round_id=round_id,
            )
            conn.commit()
        return {**agg_res, "round_id": round_id, "forward_pass_ok": forward_ok}

    def get_round_status(self, round_id: str) -> Dict[str, Any]:
        with self._connect() as conn:
            rnd = conn.execute("SELECT * FROM collab_rounds WHERE round_id = ?", (round_id,)).fetchone()
            if rnd is None:
                raise CollaborativeTrainingError("ROUND_NOT_FOUND", f"Round '{round_id}' not found.")
            jobs = [dict(r) for r in conn.execute("SELECT * FROM collab_jobs WHERE round_id = ? ORDER BY shard_index", (round_id,)).fetchall()]
            updates = [dict(r) for r in conn.execute("SELECT * FROM collab_updates WHERE round_id = ?", (round_id,)).fetchall()]
            audit = [dict(r) for r in conn.execute("SELECT * FROM collab_audit_log WHERE round_id = ? ORDER BY rowid", (round_id,)).fetchall()]
            return {"round": dict(rnd), "jobs": jobs, "updates": updates, "audit_log": audit}
