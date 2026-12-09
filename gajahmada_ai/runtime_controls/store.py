"""
Runtime feature control store for U-UAAE and AWI.

Persists the ON/OFF state of each AI processing component in the shared
developer storage (SQLite locally, PostgreSQL/Supabase on Vercel), so every
serverless instance reads the same, latest configuration on every request.

Design rules:
- No in-memory source of truth; every read goes to storage.
- Updates are compare-and-set on `version`, inside one transaction, together
  with the audit row, so a change and its audit record commit atomically.
- If storage cannot be read, `resolve()` returns a fail-safe decision and the
  status is reported as DEGRADED or ERROR. Callers never see a silent "enabled".
"""
from __future__ import annotations

import hashlib
import os
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from gajahmada_ai.enrollment.storage import utc_now_iso

UUAAE_KEY = "uuaae_enabled"
UUUAE_ALIAS_KEY = "uuuae_enabled"
AWI_KEY = "awi_enabled"
CONTROL_KEYS: Tuple[str, ...] = (UUAAE_KEY, AWI_KEY)


def normalize_control_key(key: str) -> str:
    k = str(key or "").strip().lower()
    if k in (UUAAE_KEY, UUUAE_ALIAS_KEY, "uuaae", "uuuae"):
        return UUAAE_KEY
    if k in (AWI_KEY, "awi"):
        return AWI_KEY
    return key

COMPONENT_NAMES = {
    UUAAE_KEY: "Unified Answer Arbitration Engine (U-UAAE)",
    AWI_KEY: "Automatic Web Intelligence (AWI)",
}

# Defaults preserve the behavior that existed before runtime controls.
DEFAULT_ENABLED: Dict[str, bool] = {UUAAE_KEY: True, AWI_KEY: True}

# Fail-safe decision when the store cannot be read.
# U-UAAE stays enforced: arbitration is the safety gate, so skipping it is the riskier default.
# AWI is treated as OFF: no external network acquisition without a confirmed setting.
FAIL_SAFE_ENABLED: Dict[str, bool] = {UUAAE_KEY: True, AWI_KEY: False}

_MAX_CAS_RETRIES = 3


class RuntimeControlError(RuntimeError):
    def __init__(self, message: str, *, code: str, status_code: int = 500):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def _hash_ip(ip: Optional[str]) -> Optional[str]:
    if not ip:
        return None
    return hashlib.sha256(ip.encode("utf-8")).hexdigest()[:12]


@dataclass
class ControlState:
    control_key: str
    enabled: bool
    version: int
    updated_at: Optional[str]
    updated_by: Optional[str]
    reason: Optional[str]
    status: str  # ENABLED | DISABLED | DEGRADED | ERROR
    error_code: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "control_key": self.control_key,
            "component": COMPONENT_NAMES.get(self.control_key, self.control_key),
            "enabled": self.enabled,
            "status": self.status,
            "version": self.version,
            "updated_at": self.updated_at,
            "updated_by": self.updated_by,
            "reason": self.reason,
            "error_code": self.error_code,
        }


class RuntimeControlStore:
    """Reads and atomically updates runtime ON/OFF flags in the shared developer storage."""

    def __init__(self, storage: Any):
        # `storage` must expose transaction() and read_conn() (DeveloperStorage does).
        self._storage = storage
        self._ensure_schema()

    # ── schema & seed ─────────────────────────────────────────────────────
    def _ensure_schema(self) -> None:
        sql_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "storage",
            "migrations",
            "009_runtime_feature_controls.sql",
        )
        with open(sql_path, "r", encoding="utf-8") as fh:
            ddl = fh.read()
        backend = getattr(self._storage, "backend_type", "")
        with self._storage.transaction() as conn:
            if backend == "postgresql_pooled":
                for stmt in (s.strip() for s in ddl.split(";") if s.strip()):
                    conn.execute(stmt)
                # Lock down Supabase PostgREST anon/authenticated roles (parity with 007_supabase_enable_rls.sql)
                for tbl in ("runtime_feature_controls", "runtime_control_audit"):
                    try:
                        conn.execute(f"ALTER TABLE public.{tbl} ENABLE ROW LEVEL SECURITY")
                        conn.execute(f"ALTER TABLE public.{tbl} FORCE ROW LEVEL SECURITY")
                        conn.execute(f"REVOKE ALL ON TABLE public.{tbl} FROM anon, authenticated")
                    except Exception:
                        pass
            else:
                conn.executescript(ddl)
        self._seed_defaults()

    def _seed_defaults(self) -> None:
        now = utc_now_iso()
        for key in CONTROL_KEYS:
            with self._storage.transaction() as conn:
                exists = conn.execute(
                    "SELECT control_key FROM runtime_feature_controls WHERE control_key = ?", (key,)
                ).fetchone()
                if exists:
                    continue
                conn.execute(
                    "INSERT INTO runtime_feature_controls (control_key, enabled, version, updated_at, updated_by, reason) "
                    "VALUES (?, ?, 1, ?, ?, ?)",
                    (key, 1 if DEFAULT_ENABLED[key] else 0, now, "system:default", "initial default"),
                )

    # ── reads ─────────────────────────────────────────────────────────────
    def _read_row(self, key: str) -> Optional[Dict[str, Any]]:
        with self._storage.read_conn() as conn:
            row = conn.execute(
                "SELECT control_key, enabled, version, updated_at, updated_by, reason "
                "FROM runtime_feature_controls WHERE control_key = ?",
                (key,),
            ).fetchone()
        return dict(row) if row else None

    def get_state(self, key: str) -> ControlState:
        """Read the latest state. Never raises: storage failures become DEGRADED/ERROR with fail-safe enabled."""
        norm_key = normalize_control_key(key)
        if norm_key not in CONTROL_KEYS:
            raise RuntimeControlError(f"Unknown control key '{key}'.", code="UNKNOWN_CONTROL", status_code=404)
        key = norm_key
        try:
            row = self._read_row(key)
        except Exception:
            return ControlState(
                control_key=key,
                enabled=FAIL_SAFE_ENABLED[key],
                version=0,
                updated_at=None,
                updated_by=None,
                reason=None,
                status="ERROR",
                error_code="CONTROL_STORE_UNAVAILABLE",
            )
        if row is None:
            return ControlState(
                control_key=key,
                enabled=FAIL_SAFE_ENABLED[key],
                version=0,
                updated_at=None,
                updated_by=None,
                reason=None,
                status="DEGRADED",
                error_code="CONTROL_ROW_MISSING",
            )
        enabled = bool(int(row["enabled"]))
        return ControlState(
            control_key=key,
            enabled=enabled,
            version=int(row["version"]),
            updated_at=row.get("updated_at"),
            updated_by=row.get("updated_by"),
            reason=row.get("reason"),
            status="ENABLED" if enabled else "DISABLED",
        )

    def is_enabled(self, key: str) -> bool:
        """Effective decision for a request. Fail-safe when storage is unavailable."""
        return self.get_state(key).enabled

    def ping(self) -> Dict[str, Any]:
        """Lightweight read-only connectivity check for runtime health reporting."""
        try:
            with self._storage.read_conn() as conn:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM runtime_feature_controls").fetchone()
            cnt = int(row["cnt"] if isinstance(row, dict) else row[0]) if row is not None else 0
            return {"ok": True, "backend": getattr(self._storage, "backend_type", "unknown"), "control_rows": cnt}
        except Exception as exc:
            return {"ok": False, "backend": getattr(self._storage, "backend_type", "unknown"), "error": type(exc).__name__}

    def get_all(self) -> Dict[str, ControlState]:
        return {k: self.get_state(k) for k in CONTROL_KEYS}

    # ── writes ────────────────────────────────────────────────────────────
    def set_enabled(
        self,
        key: str,
        enabled: bool,
        *,
        actor_id: str,
        request_id: str,
        client_ip: Optional[str] = None,
        reason: Optional[str] = None,
        expected_version: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Atomically change a flag and write its audit row in the same transaction.

        Uses compare-and-set on `version`: concurrent writers cannot overwrite each other silently.
        Raises RuntimeControlError(409) if `expected_version` does not match the stored version.
        """
        norm_key = normalize_control_key(key)
        if norm_key not in CONTROL_KEYS:
            raise RuntimeControlError(f"Unknown control key '{key}'.", code="UNKNOWN_CONTROL", status_code=404)
        key = norm_key
        target = 1 if enabled else 0
        for _ in range(_MAX_CAS_RETRIES):
            try:
                with self._storage.transaction() as conn:
                    row = conn.execute(
                        "SELECT enabled, version FROM runtime_feature_controls WHERE control_key = ?", (key,)
                    ).fetchone()
                    if row is None:
                        raise RuntimeControlError("Control row missing.", code="CONTROL_ROW_MISSING", status_code=503)
                    prev_enabled = int(row["enabled"]) if hasattr(row, "keys") else int(row[0])
                    prev_version = int(row["version"]) if hasattr(row, "keys") else int(row[1])
                    if expected_version is not None and int(expected_version) != prev_version:
                        raise RuntimeControlError(
                            f"Version conflict: expected {expected_version}, current {prev_version}.",
                            code="VERSION_CONFLICT",
                            status_code=409,
                        )
                    now = utc_now_iso()
                    cur = conn.execute(
                        "UPDATE runtime_feature_controls SET enabled = ?, version = version + 1, "
                        "updated_at = ?, updated_by = ?, reason = ? "
                        "WHERE control_key = ? AND version = ?",
                        (target, now, actor_id, (reason or "")[:200] or None, key, prev_version),
                    )
                    if getattr(cur, "rowcount", 1) == 0:
                        continue  # lost the race; retry with fresh state
                    conn.execute(
                        "INSERT INTO runtime_control_audit (audit_id, control_key, actor_id, previous_enabled, "
                        "new_enabled, request_id, client_ip_hash, reason, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            f"rca_{uuid.uuid4().hex[:16]}",
                            key,
                            actor_id,
                            prev_enabled,
                            target,
                            request_id,
                            _hash_ip(client_ip),
                            (reason or "")[:200] or None,
                            now,
                        ),
                    )
                    return {
                        "control_key": key,
                        "previous_enabled": bool(prev_enabled),
                        "enabled": bool(target),
                        "version": prev_version + 1,
                        "updated_at": now,
                        "changed": prev_enabled != target,
                    }
            except RuntimeControlError:
                raise
            except Exception as exc:
                raise RuntimeControlError(
                    "Runtime control store is unavailable; no change was applied.",
                    code="CONTROL_STORE_UNAVAILABLE",
                    status_code=503,
                ) from exc
        raise RuntimeControlError(
            "Concurrent update detected; retry the request.", code="VERSION_CONFLICT", status_code=409
        )

    def recent_audit(self, limit: int = 20) -> list:
        try:
            with self._storage.read_conn() as conn:
                rows = conn.execute(
                    "SELECT audit_id, control_key, actor_id, previous_enabled, new_enabled, request_id, "
                    "reason, created_at FROM runtime_control_audit ORDER BY created_at DESC LIMIT ?",
                    (max(1, min(int(limit), 100)),),
                ).fetchall()
            return [dict(r) for r in rows]
        except Exception:
            return []


# ── Per-instance execution telemetry ─────────────────────────────────────────
# Informational only: counts are per serverless instance and reset on cold start.
# Durable configuration never depends on these values.
import threading as _threading  # noqa: E402

_COUNTER_LOCK = _threading.Lock()
_COUNTERS: Dict[str, Any] = {
    "uuaae_arbitrated": 0,
    "uuaae_bypassed": 0,
    "uuaae_last_execution_at": None,
    "awi_invocations": 0,
    "awi_search_count": 0,
    "awi_crawl_count": 0,
    "awi_skipped_disabled": 0,
    "awi_last_execution_at": None,
    "awi_last_successful_execution_at": None,
}


_LAST_AT_FIELD = {
    "uuaae_arbitrated": "uuaae_last_execution_at",
    "uuaae_bypassed": "uuaae_last_execution_at",
    "awi_invocations": "awi_last_execution_at",
    "awi_search_count": "awi_last_execution_at",
    "awi_crawl_count": "awi_last_execution_at",
    "awi_success": "awi_last_successful_execution_at",
}


def bump_counter(name: str, *, timestamp: Optional[str] = None) -> None:
    with _COUNTER_LOCK:
        _COUNTERS[name] = int(_COUNTERS.get(name, 0)) + 1
        last_field = _LAST_AT_FIELD.get(name)
        if last_field and timestamp:
            _COUNTERS[last_field] = timestamp


def counters_snapshot() -> Dict[str, Any]:
    with _COUNTER_LOCK:
        return dict(_COUNTERS)
