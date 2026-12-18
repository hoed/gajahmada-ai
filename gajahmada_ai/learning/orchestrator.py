"""
Multi-Compute Training Orchestrator (Control Plane Persistence & Fencing Leases).

Coordinates external GPU workers (Google Colab, Windows 11 local GPU, Linux GPU,
cloud workers) with monotonic fencing tokens, sequential checkpoint-resume
handoffs, and signed artifact manifest tracking.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
from queue import Empty, LifoQueue
import secrets
import sqlite3
import threading
from typing import Any, Dict, Iterator, List, Optional
import uuid

from gajahmada_ai.enrollment.storage import (
    _PostgresConnAdapter,
    _normalize_postgres_url,
    utc_now_iso,
)


VALID_WORKER_STATUSES = (
    "REGISTERED",
    "IDLE",
    "CLAIMED",
    "RUNNING",
    "CHECKPOINTING",
    "STOPPING",
    "COMPLETED",
    "FAILED",
    "LOST",
    "EXPIRED",
)

VALID_JOB_STATUSES = (
    "QUEUED",
    "RUNNING",
    "PAUSED_CHECKPOINTED",
    "COMPLETED",
    "FAILED",
    "CANCELLED",
)


class OrchestratorError(RuntimeError):
    def __init__(self, message: str, *, code: str = "ORCHESTRATOR_ERROR", status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class LeaseFencedError(OrchestratorError):
    def __init__(self, message: str = "Worker lease is stale, expired, or fenced by a newer worker."):
        super().__init__(message, code="LEASE_FENCED", status_code=409)


def _hash_worker_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


class TrainingOrchestratorService:
    """Dual SQLite WAL / Pooled PostgreSQL orchestrator for distributed GPU training."""

    def __init__(self, db_path: Optional[str] = None, *, database_url: Optional[str] = None):
        env_db_url = database_url if database_url is not None else (
            os.environ.get("GAJAHMADA_REGISTRY_DATABASE_URL") or os.environ.get("DATABASE_URL") or ""
        )
        self.database_url = env_db_url.strip()
        self.is_postgres = bool(self.database_url)
        self._lock = threading.RLock()
        self._pg_pool: Optional[LifoQueue] = LifoQueue(maxsize=4) if self.is_postgres else None

        if self.is_postgres:
            self.db_path = None
        else:
            if (
                os.environ.get("VERCEL") == "1" or os.environ.get("GAJAHMADA_REQUIRE_DURABLE_STORAGE") == "1"
            ) and not db_path:
                raise OrchestratorError(
                    "PostgreSQL database URL is required for Training Orchestrator in production.",
                    code="DURABLE_DB_REQUIRED",
                    status_code=503,
                )
            resolved = db_path or os.path.join(
                os.environ.get("GAJAHMADA_DATA_DIR", "data"),
                "training_orchestrator.db",
            )
            os.makedirs(os.path.dirname(resolved) or ".", exist_ok=True)
            self.db_path = resolved

        self._init_schema()

    def _connect(self):
        if self.is_postgres:
            import psycopg
            from psycopg.rows import dict_row

            assert self._pg_pool is not None
            try:
                raw = self._pg_pool.get_nowait()
                if raw.closed:
                    raw = None
            except Empty:
                raw = None
            if raw is None:
                raw = psycopg.connect(
                    _normalize_postgres_url(self.database_url),
                    row_factory=dict_row,
                    connect_timeout=5,
                )
            return _PostgresConnAdapter(raw)

        assert self.db_path is not None
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _release(self, conn) -> None:
        if self.is_postgres and self._pg_pool is not None:
            raw = conn.raw_conn
            if not raw.closed:
                try:
                    self._pg_pool.put_nowait(raw)
                    return
                except Exception:
                    pass
            raw.close()
        else:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[Any]:
        with self._lock:
            conn = self._connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                self._release(conn)

    def _init_schema(self) -> None:
        if self.is_postgres:
            try:
                with self.transaction() as conn:
                    row = conn.execute(
                        "SELECT to_regclass('public.training_workers') AS t1, "
                        "to_regclass('public.training_jobs') AS t2"
                    ).fetchone()
                    if row is not None:
                        t1 = row["t1"] if isinstance(row, dict) else row[0]
                        t2 = row["t2"] if isinstance(row, dict) else row[1]
                        if t1 and t2:
                            return
            except Exception:
                pass
        migration_path = (
            Path(__file__).resolve().parent.parent
            / "storage"
            / "migrations"
            / "015_training_orchestrator.sql"
        )
        sql_text = migration_path.read_text(encoding="utf-8")
        sql_lines = [ln for ln in sql_text.splitlines() if not ln.strip().startswith("--")]
        statements = [s.strip() for s in "\n".join(sql_lines).split(";") if s.strip()]
        with self.transaction() as conn:
            for stmt in statements:
                conn.execute(stmt)

    # ------------------------------------------------------------------
    # Worker Registration & Auth
    # ------------------------------------------------------------------

    def register_worker(
        self,
        *,
        worker_name: str,
        provider_type: str,
        node_id: Optional[str] = None,
        gpu_name: Optional[str] = None,
        vram_gb: float = 0.0,
        precision_support: str = "bf16",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        worker_id = f"wrk_{uuid.uuid4().hex[:12]}"
        raw_token = f"gm_wrk_{secrets.token_urlsafe(32)}"
        token_hash = _hash_worker_token(raw_token)
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO compute_workers (
                    worker_id, worker_name, provider_type, node_id, gpu_name, vram_gb,
                    precision_support, token_hash, status, last_heartbeat_at,
                    metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'IDLE', ?, ?, ?, ?)
                """,
                (
                    worker_id,
                    worker_name[:120],
                    provider_type[:48],
                    node_id,
                    gpu_name,
                    float(vram_gb),
                    precision_support[:32],
                    token_hash,
                    now,
                    json.dumps(metadata or {}, sort_keys=True),
                    now,
                    now,
                ),
            )
        return {
            "worker_id": worker_id,
            "worker_name": worker_name,
            "provider_type": provider_type,
            "status": "IDLE",
            "worker_token": raw_token,
            "created_at": now,
        }

    def authenticate_worker(self, worker_id: str, raw_token: str) -> Dict[str, Any]:
        if not raw_token or not raw_token.startswith("gm_wrk_"):
            raise OrchestratorError("Invalid worker bearer token format.", code="WORKER_UNAUTHORIZED", status_code=401)
        presented_hash = _hash_worker_token(raw_token)
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM compute_workers WHERE worker_id = ?", (worker_id,)).fetchone()
            if not row:
                raise OrchestratorError("Unknown compute worker.", code="WORKER_NOT_FOUND", status_code=401)
            worker = dict(row)
            if str(worker.get("status") or "").upper() == "REVOKED":
                raise OrchestratorError("Compute worker has been revoked.", code="WORKER_REVOKED", status_code=403)
            if not hmac.compare_digest(str(worker["token_hash"]), presented_hash):
                raise OrchestratorError("Invalid worker token.", code="WORKER_UNAUTHORIZED", status_code=401)
            return worker

    def revoke_worker(self, worker_id: str) -> Dict[str, Any]:
        """Revoke a worker token, fence its active leases, and release its job for another worker."""
        now = utc_now_iso()
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM compute_workers WHERE worker_id = ?", (worker_id,)).fetchone()
            if not row:
                raise OrchestratorError("Unknown compute worker.", code="WORKER_NOT_FOUND", status_code=404)
            conn.execute(
                "UPDATE compute_workers SET status = 'REVOKED', current_job_id = NULL, updated_at = ? WHERE worker_id = ?",
                (now, worker_id),
            )
            active_leases = conn.execute(
                "SELECT lease_id, job_id FROM training_job_leases WHERE worker_id = ? AND status = 'ACTIVE'",
                (worker_id,),
            ).fetchall()
            for lease_r in active_leases:
                lease = dict(lease_r)
                conn.execute(
                    "UPDATE training_job_leases SET status = 'FENCED', updated_at = ? WHERE lease_id = ?",
                    (now, lease["lease_id"]),
                )
                job_r = conn.execute(
                    "SELECT current_step, status FROM training_jobs WHERE job_id = ?",
                    (lease["job_id"],),
                ).fetchone()
                if job_r and dict(job_r)["status"] == "RUNNING":
                    next_status = "PAUSED_CHECKPOINTED" if int(dict(job_r)["current_step"]) > 0 else "QUEUED"
                    conn.execute(
                        "UPDATE training_jobs SET status = ?, assigned_worker_id = NULL, updated_at = ? WHERE job_id = ?",
                        (next_status, now, lease["job_id"]),
                    )
        return {"worker_id": worker_id, "status": "REVOKED", "fenced_leases": len(active_leases)}

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        """Cancel a training job, fence any active lease, and free its assigned worker."""
        now = utc_now_iso()
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM training_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                raise OrchestratorError(f"Training job '{job_id}' not found.", code="JOB_NOT_FOUND", status_code=404)
            job = dict(row)
            conn.execute(
                "UPDATE training_job_leases SET status = 'FENCED', updated_at = ? WHERE job_id = ? AND status = 'ACTIVE'",
                (now, job_id),
            )
            if job.get("assigned_worker_id"):
                conn.execute(
                    "UPDATE compute_workers SET status = 'IDLE', current_job_id = NULL, updated_at = ? WHERE worker_id = ? AND status != 'REVOKED'",
                    (now, job["assigned_worker_id"]),
                )
            conn.execute(
                "UPDATE training_jobs SET status = 'CANCELLED', assigned_worker_id = NULL, updated_at = ? WHERE job_id = ?",
                (now, job_id),
            )
        return self.get_job(job_id)

    # ------------------------------------------------------------------
    # Job Creation & Lease-Based Sequential Resume
    # ------------------------------------------------------------------

    def create_job(
        self,
        *,
        model_profile: str = "gnnm-opticore-1b",
        target_repo_id: str = "Hoedhud/GNNM_opticore_1b",
        base_checkpoint_ref: Optional[str] = "Hoedhud/GNNM_bumblecore_300m",
        dataset_manifest_sha256: Optional[str] = None,
        dataset_manifest_sig: Optional[Dict[str, Any]] = None,
        target_tokens: int = 50_000_000,
        checkpoint_interval: int = 20,
        max_steps: int = 0,
        created_by: str = "admin",
    ) -> Dict[str, Any]:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO training_jobs (
                    job_id, model_profile, target_repo_id, base_checkpoint_ref,
                    dataset_manifest_sha256, dataset_manifest_sig_json,
                    target_tokens, checkpoint_interval, max_steps,
                    status, current_step, tokens_seen, fencing_token,
                    created_by, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'QUEUED', 0, 0, 0, ?, ?, ?)
                """,
                (
                    job_id,
                    model_profile,
                    target_repo_id,
                    base_checkpoint_ref,
                    dataset_manifest_sha256,
                    json.dumps(dataset_manifest_sig or {}, sort_keys=True),
                    int(target_tokens),
                    max(1, int(checkpoint_interval)),
                    max(0, int(max_steps)),
                    created_by,
                    now,
                    now,
                ),
            )
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> Dict[str, Any]:
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM training_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                raise OrchestratorError(f"Training job '{job_id}' not found.", code="JOB_NOT_FOUND", status_code=404)
            return dict(row)

    def reap_expired_leases(self, *, now_iso: Optional[str] = None) -> int:
        """Expire stale ACTIVE leases and return interrupted jobs to PAUSED_CHECKPOINTED / QUEUED."""
        now = now_iso or utc_now_iso()
        reaped = 0
        with self.transaction() as conn:
            expired_rows = conn.execute(
                "SELECT lease_id, job_id, worker_id FROM training_job_leases WHERE status = 'ACTIVE' AND expires_at < ?",
                (now,),
            ).fetchall()
            for r in expired_rows:
                row = dict(r)
                conn.execute(
                    "UPDATE training_job_leases SET status = 'EXPIRED', updated_at = ? WHERE lease_id = ?",
                    (now, row["lease_id"]),
                )
                conn.execute(
                    "UPDATE compute_workers SET status = 'LOST', current_job_id = NULL, updated_at = ? WHERE worker_id = ?",
                    (now, row["worker_id"]),
                )
                job_row = conn.execute("SELECT current_step, status FROM training_jobs WHERE job_id = ?", (row["job_id"],)).fetchone()
                if job_row and dict(job_row)["status"] == "RUNNING":
                    next_status = "PAUSED_CHECKPOINTED" if int(dict(job_row)["current_step"]) > 0 else "QUEUED"
                    conn.execute(
                        "UPDATE training_jobs SET status = ?, assigned_worker_id = NULL, updated_at = ? WHERE job_id = ?",
                        (next_status, now, row["job_id"]),
                    )
                reaped += 1
        return reaped

    def claim_next_job(
        self,
        worker_id: str,
        *,
        model_profile: Optional[str] = None,
        lease_ttl_seconds: int = 300,
    ) -> Optional[Dict[str, Any]]:
        """Atomically claim the next resumable (PAUSED_CHECKPOINTED) or QUEUED job with a monotonic fencing token."""
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        expires_at = (now_dt + timedelta(seconds=max(30, int(lease_ttl_seconds)))).isoformat()
        self.reap_expired_leases(now_iso=now)

        with self.transaction() as conn:
            worker = conn.execute("SELECT * FROM compute_workers WHERE worker_id = ?", (worker_id,)).fetchone()
            if not worker:
                raise OrchestratorError("Unknown worker.", code="WORKER_NOT_FOUND", status_code=404)

            if model_profile:
                rows = conn.execute(
                    """
                    SELECT * FROM training_jobs
                    WHERE status IN ('PAUSED_CHECKPOINTED', 'QUEUED') AND model_profile = ?
                    ORDER BY CASE WHEN status = 'PAUSED_CHECKPOINTED' THEN 0 ELSE 1 END, created_at ASC
                    LIMIT 1
                    """,
                    (model_profile,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM training_jobs
                    WHERE status IN ('PAUSED_CHECKPOINTED', 'QUEUED')
                    ORDER BY CASE WHEN status = 'PAUSED_CHECKPOINTED' THEN 0 ELSE 1 END, created_at ASC
                    LIMIT 1
                    """
                ).fetchall()
            if not rows:
                return None

            job = dict(rows[0])
            new_fence = int(job["fencing_token"]) + 1
            lease_id = f"lease_{uuid.uuid4().hex[:12]}"

            conn.execute(
                "UPDATE training_job_leases SET status = 'FENCED', updated_at = ? WHERE job_id = ? AND status = 'ACTIVE'",
                (now, job["job_id"]),
            )
            conn.execute(
                """
                INSERT INTO training_job_leases (lease_id, job_id, worker_id, fencing_token, status, expires_at, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'ACTIVE', ?, ?, ?)
                """,
                (lease_id, job["job_id"], worker_id, new_fence, expires_at, now, now),
            )
            conn.execute(
                """
                UPDATE training_jobs
                SET status = 'RUNNING', fencing_token = ?, assigned_worker_id = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (new_fence, worker_id, now, job["job_id"]),
            )
            conn.execute(
                """
                UPDATE compute_workers
                SET status = 'RUNNING', current_job_id = ?, last_heartbeat_at = ?, updated_at = ?
                WHERE worker_id = ?
                """,
                (job["job_id"], now, now, worker_id),
            )

        updated_job = self.get_job(job["job_id"])
        return {
            "job": updated_job,
            "lease": {
                "lease_id": lease_id,
                "fencing_token": new_fence,
                "expires_at": expires_at,
            },
            "resume_from": {
                "step": updated_job["current_step"],
                "tokens_seen": updated_job["tokens_seen"],
                "checkpoint_ref": updated_job["latest_checkpoint_ref"] or updated_job["base_checkpoint_ref"],
                "checkpoint_sha256": updated_job["latest_checkpoint_sha256"],
            },
        }

    def _verify_active_lease_in_tx(
        self,
        conn: Any,
        *,
        worker_id: str,
        job_id: str,
        fencing_token: int,
        now_iso: str,
    ) -> Dict[str, Any]:
        lease_row = conn.execute(
            """
            SELECT * FROM training_job_leases
            WHERE job_id = ? AND worker_id = ? AND status = 'ACTIVE'
            ORDER BY fencing_token DESC LIMIT 1
            """,
            (job_id, worker_id),
        ).fetchone()
        if not lease_row:
            raise LeaseFencedError("No active lease held by this worker for this job.")
        lease = dict(lease_row)
        if int(lease["fencing_token"]) != int(fencing_token):
            raise LeaseFencedError("Stale fencing token; another worker holds a newer lease.")
        if str(lease["expires_at"]) < now_iso:
            raise LeaseFencedError("Worker lease has expired.")
        return lease

    def heartbeat(
        self,
        worker_id: str,
        job_id: str,
        *,
        fencing_token: int,
        lease_ttl_seconds: int = 300,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        expires_at = (now_dt + timedelta(seconds=max(30, int(lease_ttl_seconds)))).isoformat()
        with self.transaction() as conn:
            lease = self._verify_active_lease_in_tx(
                conn, worker_id=worker_id, job_id=job_id, fencing_token=fencing_token, now_iso=now
            )
            conn.execute(
                "UPDATE training_job_leases SET expires_at = ?, updated_at = ? WHERE lease_id = ?",
                (expires_at, now, lease["lease_id"]),
            )
            if telemetry is not None:
                wrow = conn.execute("SELECT metadata_json FROM compute_workers WHERE worker_id = ?", (worker_id,)).fetchone()
                meta = {}
                if wrow:
                    try:
                        meta = json.loads(dict(wrow).get("metadata_json") or "{}")
                    except Exception:
                        meta = {}
                meta["latest_telemetry"] = dict(telemetry)
                meta["latest_telemetry_at"] = now
                conn.execute(
                    "UPDATE compute_workers SET last_heartbeat_at = ?, metadata_json = ?, updated_at = ? WHERE worker_id = ?",
                    (now, json.dumps(meta, sort_keys=True), now, worker_id),
                )
            else:
                conn.execute(
                    "UPDATE compute_workers SET last_heartbeat_at = ?, updated_at = ? WHERE worker_id = ?",
                    (now, now, worker_id),
                )
        return {"ok": True, "lease_id": lease["lease_id"], "expires_at": expires_at, "fencing_token": fencing_token}

    def record_checkpoint_and_metrics(
        self,
        worker_id: str,
        job_id: str,
        *,
        fencing_token: int,
        step: int,
        tokens_seen: int,
        train_loss: Optional[float] = None,
        val_loss: Optional[float] = None,
        lr: Optional[float] = None,
        tokens_per_sec: Optional[float] = None,
        peak_vram_gb: Optional[float] = None,
        checkpoint_ref: Optional[str] = None,
        checkpoint_sha256: Optional[str] = None,
        checkpoint_manifest: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        metric_id = f"met_{uuid.uuid4().hex[:12]}"
        manifest_json = json.dumps(checkpoint_manifest or {}, sort_keys=True)
        with self.transaction() as conn:
            self._verify_active_lease_in_tx(
                conn, worker_id=worker_id, job_id=job_id, fencing_token=fencing_token, now_iso=now
            )
            job_row = conn.execute("SELECT * FROM training_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not job_row:
                raise OrchestratorError("Job not found.", code="JOB_NOT_FOUND", status_code=404)
            job = dict(job_row)
            prev_best = job.get("best_val_loss")
            new_best = prev_best
            if val_loss is not None:
                new_best = float(val_loss) if prev_best is None else min(float(prev_best), float(val_loss))

            conn.execute(
                """
                INSERT INTO training_experiment_metrics (
                    metric_id, job_id, worker_id, fencing_token, step, tokens_seen,
                    train_loss, val_loss, lr, tokens_per_sec, peak_vram_gb,
                    checkpoint_sha256, checkpoint_manifest_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metric_id,
                    job_id,
                    worker_id,
                    int(fencing_token),
                    int(step),
                    int(tokens_seen),
                    train_loss,
                    val_loss,
                    lr,
                    tokens_per_sec,
                    peak_vram_gb,
                    checkpoint_sha256,
                    manifest_json,
                    now,
                ),
            )
            conn.execute(
                """
                UPDATE training_jobs
                SET current_step = ?, tokens_seen = ?, best_val_loss = ?,
                    latest_checkpoint_ref = COALESCE(?, latest_checkpoint_ref),
                    latest_checkpoint_sha256 = COALESCE(?, latest_checkpoint_sha256),
                    latest_checkpoint_manifest_json = ?,
                    updated_at = ?
                WHERE job_id = ?
                """,
                (
                    int(step),
                    int(tokens_seen),
                    new_best,
                    checkpoint_ref,
                    checkpoint_sha256,
                    manifest_json,
                    now,
                    job_id,
                ),
            )
            conn.execute(
                "UPDATE compute_workers SET last_heartbeat_at = ?, updated_at = ? WHERE worker_id = ?",
                (now, now, worker_id),
            )
        return {"metric_id": metric_id, "step": int(step), "tokens_seen": int(tokens_seen), "best_val_loss": new_best}

    def finish_worker_session(
        self,
        worker_id: str,
        job_id: str,
        *,
        fencing_token: int,
        outcome: str = "PAUSED_CHECKPOINTED",
    ) -> Dict[str, Any]:
        norm_outcome = outcome.strip().upper()
        if norm_outcome not in ("PAUSED_CHECKPOINTED", "COMPLETED", "FAILED"):
            raise OrchestratorError("Invalid finish outcome.", code="INVALID_OUTCOME", status_code=400)
        now = utc_now_iso()
        with self.transaction() as conn:
            lease = self._verify_active_lease_in_tx(
                conn, worker_id=worker_id, job_id=job_id, fencing_token=fencing_token, now_iso=now
            )
            conn.execute(
                "UPDATE training_job_leases SET status = 'RELEASED', updated_at = ? WHERE lease_id = ?",
                (now, lease["lease_id"]),
            )
            conn.execute(
                """
                UPDATE training_jobs
                SET status = ?, assigned_worker_id = NULL, updated_at = ?
                WHERE job_id = ?
                """,
                (norm_outcome, now, job_id),
            )
            conn.execute(
                """
                UPDATE compute_workers
                SET status = 'IDLE', current_job_id = NULL, last_heartbeat_at = ?, updated_at = ?
                WHERE worker_id = ?
                """,
                (now, now, worker_id),
            )
        return self.get_job(job_id)

    def list_job_metrics(self, job_id: str, *, limit: int = 100) -> List[Dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM training_experiment_metrics WHERE job_id = ? ORDER BY step ASC LIMIT ?",
                (job_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_worker_observability(self, worker_id: str) -> Dict[str, Any]:
        """Return live observability metrics, heartbeat age, active lease, and recent step telemetry for a worker."""
        self.reap_expired_leases()
        now_dt = datetime.now(timezone.utc)
        with self.transaction() as conn:
            wrow = conn.execute("SELECT * FROM compute_workers WHERE worker_id = ?", (worker_id,)).fetchone()
            if not wrow:
                raise OrchestratorError("Unknown compute worker.", code="WORKER_NOT_FOUND", status_code=404)
            worker = {k: v for k, v in dict(wrow).items() if k != "token_hash"}
            last_hb = worker.get("last_heartbeat_at")
            hb_age = None
            if last_hb:
                try:
                    hb_age = round((now_dt - datetime.fromisoformat(str(last_hb))).total_seconds(), 2)
                except Exception:
                    hb_age = None
            lease_row = conn.execute(
                "SELECT * FROM training_job_leases WHERE worker_id = ? AND status = 'ACTIVE' ORDER BY updated_at DESC LIMIT 1",
                (worker_id,),
            ).fetchone()
            recent_metrics = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM training_experiment_metrics WHERE worker_id = ? ORDER BY created_at DESC LIMIT 20",
                    (worker_id,),
                ).fetchall()
            ]
        meta = {}
        try:
            meta = json.loads(worker.get("metadata_json") or "{}")
        except Exception:
            meta = {}
        return {
            "worker": worker,
            "heartbeat_age_seconds": hb_age,
            "stale_warning": bool(worker.get("status") == "RUNNING" and hb_age is not None and hb_age > 120.0),
            "active_lease": dict(lease_row) if lease_row else None,
            "telemetry": meta.get("latest_telemetry") or {},
            "recent_metrics": recent_metrics,
        }

    def get_overview(self) -> Dict[str, Any]:
        self.reap_expired_leases()
        with self.transaction() as conn:
            workers = [
                {k: v for k, v in dict(r).items() if k != "token_hash"}
                for r in conn.execute("SELECT * FROM compute_workers ORDER BY updated_at DESC LIMIT 50").fetchall()
            ]
            jobs = [dict(r) for r in conn.execute("SELECT * FROM training_jobs ORDER BY updated_at DESC LIMIT 50").fetchall()]
            leases = [
                dict(r)
                for r in conn.execute("SELECT * FROM training_job_leases ORDER BY updated_at DESC LIMIT 50").fetchall()
            ]
        return {
            "workers_total": len(workers),
            "jobs_total": len(jobs),
            "active_leases": sum(1 for l in leases if l["status"] == "ACTIVE"),
            "workers": workers,
            "jobs": jobs,
            "leases": leases,
        }
