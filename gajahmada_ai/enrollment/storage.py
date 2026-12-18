"""
GUNE Phase 2 — Persistent Enrollment & Shared Node Registry Storage.

Supports:
- Shared PostgreSQL (`GAJAHMADA_REGISTRY_DATABASE_URL` or `DATABASE_URL` via `psycopg` with
  thread-safe connection pooling) for multi-instance / Vercel production deployments.
- Shared Transactional SQLite WAL (`GAJAHMADA_REGISTRY_DB_PATH` or `gdpacs.db`) for local,
  single-server, and multi-worker deployments.
- Never uses `/tmp` as permanent source of truth when `GAJAHMADA_REQUIRE_DURABLE_STORAGE=1`.
- Reuses `gdpacs_node_registry` (migration `004`) alongside GUNE enrollment tables (migration `005`)
  so no duplicate Node Registry is created.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from queue import Empty, LifoQueue
import sqlite3
import threading
from urllib.parse import quote, unquote
import uuid
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple


def _normalize_postgres_url(raw_url: str) -> str:
    """Safely percent-encode special characters (such as `@`, `#`, `?`, `/`) inside the password
    portion of a PostgreSQL URI so passwords with `@` or `#` never break host parsing or leak."""
    url = (raw_url or "").strip()
    if not url.startswith(("postgres://", "postgresql://")) or "://" not in url:
        return url
    scheme, rest = url.split("://", 1)
    if "@" not in rest:
        return url
    # Split on the LAST '@' before the host[:port]/db section
    userinfo, host_and_path = rest.rsplit("@", 1)
    if ":" not in userinfo:
        return url
    user, raw_pass = userinfo.split(":", 1)
    enc_user = quote(unquote(user), safe="._-")
    enc_pass = quote(unquote(raw_pass), safe="")
    return f"{scheme}://{enc_user}:{enc_pass}@{host_and_path}"


class GUNEStorageError(RuntimeError):
    """Raised when persistent enrollment storage violates durability, driver, or connection invariants."""

    def __init__(self, message: str, *, code: str = "GUNE_STORAGE_ERROR"):
        super().__init__(message)
        self.code = code


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _translate_qmarks_to_pg(sql: str) -> str:
    """Translate SQLite `?` placeholders to PostgreSQL `%s` outside string literals."""
    out: List[str] = []
    in_str = False
    for ch in sql:
        if ch == "'":
            in_str = not in_str
            out.append(ch)
        elif ch == "?" and not in_str:
            out.append("%s")
        else:
            out.append(ch)
    return "".join(out)


class _PostgresCursorAdapter:
    def __init__(self, cur: Any):
        self._cur = cur

    @property
    def rowcount(self) -> int:
        return int(self._cur.rowcount or 0)

    def fetchone(self) -> Optional[Dict[str, Any]]:
        row = self._cur.fetchone()
        if row is None:
            return None
        cols = [d[0] for d in (self._cur.description or ())]
        return dict(zip(cols, row))

    def fetchall(self) -> List[Dict[str, Any]]:
        rows = self._cur.fetchall() or []
        cols = [d[0] for d in (self._cur.description or ())]
        return [dict(zip(cols, r)) for r in rows]


class _PostgresConnAdapter:
    def __init__(self, raw_conn: Any):
        self._conn = raw_conn

    def execute(self, sql: str, params: Sequence[Any] = ()) -> _PostgresCursorAdapter:
        pg_sql = _translate_qmarks_to_pg(sql)
        cur = self._conn.cursor()
        if params:
            cur.execute(pg_sql, tuple(params))
        else:
            cur.execute(pg_sql)
        return _PostgresCursorAdapter(cur)

    def executescript(self, script: str) -> None:
        cur = self._conn.cursor()
        try:
            from psycopg import sql as _pg_sql

            cur.execute(_pg_sql.SQL(script))
        except Exception:
            cur.execute(script.replace("%", "%%"))

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()


class GUNEPersistentStore:
    """
    Transactional, multi-instance-consistent persistence engine for GUNE & Node Registry.
    """

    def __init__(
        self,
        *,
        db_path: str = "./knowledge_store/gdpacs.db",
        db_url: Optional[str] = None,
        require_durable: Optional[bool] = None,
        pool_size: int = 6,
    ):
        raw_db_url = (
            db_url
            or os.environ.get("GAJAHMADA_REGISTRY_DATABASE_URL", "").strip()
            or os.environ.get("DATABASE_URL", "").strip()
        )
        self.db_url = _normalize_postgres_url(raw_db_url)
        env_db_path = os.environ.get("GAJAHMADA_REGISTRY_DB_PATH", "").strip()
        self.db_path = os.path.abspath(env_db_path or db_path)
        self.is_vercel = os.environ.get("VERCEL", "").strip() == "1"
        self.require_durable = (
            (os.environ.get("GAJAHMADA_REQUIRE_DURABLE_STORAGE", "0").strip() == "1")
            if require_durable is None
            else bool(require_durable)
        )

        self._lock = threading.RLock()
        self._pg_pool: Optional[LifoQueue] = None
        self.backend_type = "sqlite_wal"

        if self.db_url.startswith(("postgres://", "postgresql://")):
            try:
                import psycopg
            except ImportError as exc:
                raise GUNEStorageError(
                    "MISSING_POSTGRES_DRIVER: PostgreSQL URL configured for GUNE/GDPACS registry, "
                    "but `psycopg` (`psycopg[binary]`) is not installed in the runtime.",
                    code="MISSING_POSTGRES_DRIVER",
                ) from exc

            self._psycopg = psycopg
            self._pg_pool = LifoQueue(maxsize=max(2, int(pool_size)))
            self.backend_type = "postgresql_pooled"
        else:
            norm_path = self.db_path.replace("\\", "/")
            is_tmp = norm_path.startswith("/tmp/") or "/tmp/" in norm_path
            if self.require_durable and is_tmp:
                raise GUNEStorageError(
                    "DURABLE_STORAGE_REQUIRED: Durable shared storage required (`GAJAHMADA_REQUIRE_DURABLE_STORAGE=1`), "
                    "but registry path points to ephemeral `/tmp`. Configure `GAJAHMADA_REGISTRY_DATABASE_URL` "
                    "(`postgresql://...`) or a persistent `GAJAHMADA_REGISTRY_DB_PATH`.",
                    code="DURABLE_STORAGE_REQUIRED",
                )
            if self.is_vercel and is_tmp:
                self.backend_type = "sqlite_ephemeral_tmp_warning"

        try:
            self._apply_migrations()
        except GUNEStorageError:
            raise
        except Exception as exc:
            if self.backend_type == "postgresql_pooled":
                raise GUNEStorageError(
                    f"POSTGRES_CONNECTION_FAILED: Unable to connect or migrate PostgreSQL registry: {exc}",
                    code="POSTGRES_CONNECTION_FAILED",
                ) from exc
            raise

    def durability_report(self) -> Dict[str, Any]:
        norm_path = self.db_path.replace("\\", "/")
        is_tmp = norm_path.startswith("/tmp/") or "/tmp/" in norm_path
        return {
            "backend_type": self.backend_type,
            "shared_multi_instance_ready": self.backend_type == "postgresql_pooled" or (not is_tmp),
            "ephemeral_tmp_warning": bool(is_tmp and self.backend_type != "postgresql_pooled"),
            "require_durable_enforced": self.require_durable,
        }

    @contextmanager
    def transaction(self) -> Iterator[Any]:
        """Yield a transactional connection (`BEGIN IMMEDIATE` on SQLite WAL, `BEGIN` on Postgres)."""
        if self.backend_type == "postgresql_pooled" and self._pg_pool is not None:
            raw_conn = None
            try:
                try:
                    raw_conn = self._pg_pool.get_nowait()
                except Empty:
                    raw_conn = self._psycopg.connect(
                        self.db_url,
                        autocommit=False,
                        prepare_threshold=None,
                        connect_timeout=5,
                    )
                adapter = _PostgresConnAdapter(raw_conn)
                try:
                    yield adapter
                    adapter.commit()
                except Exception:
                    adapter.rollback()
                    raise
            finally:
                if raw_conn is not None:
                    try:
                        self._pg_pool.put_nowait(raw_conn)
                    except Exception:
                        raw_conn.close()
            return

        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with self._lock:
            conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA busy_timeout=10000;")
                conn.execute("PRAGMA foreign_keys=ON;")
                conn.execute("BEGIN IMMEDIATE;")
                try:
                    yield conn
                    if conn.in_transaction:
                        conn.execute("COMMIT;")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                    raise
            finally:
                conn.close()

    @contextmanager
    def read_conn(self) -> Iterator[Any]:
        if self.backend_type == "postgresql_pooled" and self._pg_pool is not None:
            with self.transaction() as conn:
                yield conn
            return
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        try:
            yield conn
        finally:
            conn.close()

    def _apply_migrations(self) -> None:
        if self.backend_type == "postgresql_pooled":
            try:
                with self.transaction() as conn:
                    row = conn.execute(
                        "SELECT to_regclass('public.gdpacs_pairing_requests') AS t1, "
                        "to_regclass('public.gune_enrollment_history') AS t2"
                    ).fetchone()
                    if row is not None:
                        t1 = row["t1"] if isinstance(row, dict) else row[0]
                        t2 = row["t2"] if isinstance(row, dict) else row[1]
                        if t1 and t2:
                            return
            except Exception:
                pass
        mig_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "storage",
            "migrations",
        )
        with self.transaction() as conn:
            for fname in (
                "004_gdpacs_pairing_and_credentials.sql",
                "005_gune_universal_node_enrollment.sql",
            ):
                fpath = os.path.join(mig_dir, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    conn.executescript(f.read())

    def append_history(
        self,
        conn: Any,
        *,
        enrollment_id: str,
        node_id: str,
        from_state: Optional[str],
        to_state: str,
        actor_id: str,
        reason: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        prev = conn.execute(
            "SELECT event_hash FROM gune_enrollment_history ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        prev_hash = prev["event_hash"] if prev else ("0" * 64)
        hist_id = f"ghist-{uuid.uuid4().hex[:12]}"
        now_iso = utc_now_iso()
        meta_dict = metadata or {}
        payload = json.dumps(
            {
                "history_id": hist_id,
                "enrollment_id": enrollment_id,
                "node_id": node_id,
                "from_state": from_state,
                "to_state": to_state,
                "actor_id": actor_id,
                "reason": reason,
                "metadata": meta_dict,
                "prev_hash": prev_hash,
                "created_at": now_iso,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        ev_hash = hashlib.sha256(payload).hexdigest()
        conn.execute(
            """
            INSERT INTO gune_enrollment_history (
                history_id, enrollment_id, node_id, from_state, to_state,
                actor_id, reason, metadata_json, prev_hash, event_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                hist_id,
                enrollment_id,
                node_id,
                from_state,
                to_state,
                actor_id,
                reason,
                json.dumps(meta_dict, sort_keys=True),
                prev_hash,
                ev_hash,
                now_iso,
            ),
        )
        return hist_id
