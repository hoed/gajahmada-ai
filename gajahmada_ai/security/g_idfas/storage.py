"""
G-IDFAS Persistent Storage (Dual SQLite WAL & Pooled PostgreSQL/Supabase).

Includes retry on PostgreSQL deadlocks (40P01), idempotent event ingestion,
non-permanent threat indicator scoring, and append-only admin security audit.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
from queue import Empty, LifoQueue
import sqlite3
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence
import uuid

from gajahmada_ai.enrollment.storage import (
    _PostgresConnAdapter,
    _normalize_postgres_url,
)
from gajahmada_ai.security.g_idfas.models import (
    INCIDENT_STATUSES,
    NormalizedSecurityEvent,
    SEVERITY_RANK,
    sanitize_metadata,
    utc_now_iso,
)


DEFAULT_SECURITY_RULES: List[Dict[str, Any]] = [
    {
        "rule_id": "WEB_RSC_RCE_CVE_2025_55182",
        "name": "React Server Components RCE (CVE-2025-55182)",
        "category": "WEB_RCE",
        "severity": "CRITICAL",
        "enabled": 1,
        "auto_action": "BLOCK",
        "threshold_count": 1,
        "window_seconds": 300,
        "block_ttl_seconds": 3600,
        "description": "Detects React Server Components / Next-Action / POST / RCE signatures.",
    },
    {
        "rule_id": "WEB_SENSITIVE_FILE_PROBE",
        "name": "Sensitive Configuration & WordPress Probing",
        "category": "SENSITIVE_FILE_PROBING",
        "severity": "HIGH",
        "enabled": 1,
        "auto_action": "BLOCK",
        "threshold_count": 2,
        "window_seconds": 600,
        "block_ttl_seconds": 1800,
        "description": "Detects /wp-config.php, .env, .git, and backup config probing.",
    },
    {
        "rule_id": "WEB_SQLI_ATTEMPT",
        "name": "SQL Injection Signature",
        "category": "SQL_INJECTION",
        "severity": "HIGH",
        "enabled": 1,
        "auto_action": "RATE_LIMIT",
        "threshold_count": 2,
        "window_seconds": 300,
        "block_ttl_seconds": 1800,
        "description": "Detects SQL injection payloads in URL or query parameters.",
    },
    {
        "rule_id": "WEB_PATH_TRAVERSAL",
        "name": "Path Traversal / LFI Attempt",
        "category": "PATH_TRAVERSAL",
        "severity": "HIGH",
        "enabled": 1,
        "auto_action": "BLOCK",
        "threshold_count": 2,
        "window_seconds": 300,
        "block_ttl_seconds": 1800,
        "description": "Detects directory traversal and local file inclusion patterns.",
    },
    {
        "rule_id": "API_BRUTE_FORCE_AUTH",
        "name": "Brute Force / Invalid API Key Abuse",
        "category": "API_AUTH_ABUSE",
        "severity": "HIGH",
        "enabled": 1,
        "auto_action": "RATE_LIMIT",
        "threshold_count": 5,
        "window_seconds": 300,
        "block_ttl_seconds": 900,
        "description": "Detects repeated failed logins or invalid API keys.",
    },
    {
        "rule_id": "NODE_INVALID_PAIRING_OR_SCOPE",
        "name": "Invalid Node Pairing or Scope Escalation",
        "category": "NODE_MESH_PROTECTION",
        "severity": "HIGH",
        "enabled": 1,
        "auto_action": "BLOCK",
        "threshold_count": 2,
        "window_seconds": 600,
        "block_ttl_seconds": 1800,
        "description": "Detects invalid node pairing, credential reuse, or node/model scope mixing.",
    },
    {
        "rule_id": "INFRA_DB_ANOMALY",
        "name": "Database Deadlock / Auth / Schema Anomaly",
        "category": "INFRASTRUCTURE_PROTECTION",
        "severity": "HIGH",
        "enabled": 1,
        "auto_action": "MONITOR",
        "threshold_count": 1,
        "window_seconds": 300,
        "block_ttl_seconds": 0,
        "description": "Detects PostgreSQL deadlocks, DB auth failures, and config exposure.",
    },
]


class GIDFASStorage:
    """Thread-safe, deadlock-resilient persistence layer for G-IDFAS."""

    def __init__(
        self,
        *,
        db_path: str = "./knowledge_store/g_idfas.db",
        db_url: Optional[str] = None,
        pool_size: int = 4,
        require_durable: Optional[bool] = None,
    ):
        raw_url = (
            db_url
            if db_url is not None
            else (
                os.environ.get("GAJAHMADA_REGISTRY_DATABASE_URL", "").strip()
                or os.environ.get("DATABASE_URL", "").strip()
            )
        )
        self.db_url = _normalize_postgres_url(raw_url)
        self.require_durable = (
            bool(require_durable)
            if require_durable is not None
            else (
                os.environ.get("VERCEL", "").strip() == "1"
                or os.environ.get("GAJAHMADA_REQUIRE_DURABLE_STORAGE", "").strip() == "1"
            )
        )
        if os.environ.get("VERCEL") == "1" and not db_path.startswith("/tmp"):
            db_path = "/tmp/g_idfas.db"
        self.db_path = os.path.abspath(db_path)
        self._lock = threading.RLock()
        self._pg_pool: Optional[LifoQueue[Any]] = None
        self._psycopg = None
        self.backend_type = "sqlite_wal"
        self.last_db_error: Optional[str] = None

        if self.db_url.startswith(("postgres://", "postgresql://")):
            try:
                import psycopg

                self._psycopg = psycopg
                self._pg_pool = LifoQueue(maxsize=max(1, pool_size))
                self.backend_type = "postgresql_pooled"
            except Exception as exc:
                self.last_db_error = type(exc).__name__
                self.backend_type = "postgresql_unavailable"
        elif self.require_durable:
            # Production/serverless must never silently use ephemeral /tmp SQLite
            self.backend_type = "postgresql_unavailable"
            self.last_db_error = "POSTGRES_REQUIRED_IN_PRODUCTION"

        self._schema_ready = False
        self._init_schema()
        self._seed_default_rules()

    def _migration_sql_path(self) -> str:
        return os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
                "storage",
                "migrations",
                "014_g_idfas_security.sql",
            )
        )

    @contextmanager
    def transaction(self, *, max_deadlock_retries: int = 3) -> Iterator[Any]:
        if self.backend_type == "postgresql_pooled" and self._psycopg is not None and self._pg_pool is not None:
            attempt = 0
            while True:
                conn = None
                try:
                    conn = self._pg_pool.get_nowait()
                except Empty:
                    conn = self._psycopg.connect(
                        self.db_url,
                        autocommit=False,
                        prepare_threshold=None,
                        connect_timeout=5,
                    )
                try:
                    yield _PostgresConnAdapter(conn)
                    conn.commit()
                    try:
                        self._pg_pool.put_nowait(conn)
                    except Exception:
                        conn.close()
                    return
                except Exception as exc:
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                    try:
                        conn.close()
                    except Exception:
                        pass
                    sqlstate = getattr(exc, "sqlstate", None) or ""
                    if (sqlstate == "40P01" or "deadlock detected" in str(exc).lower()) and attempt < max_deadlock_retries - 1:
                        attempt += 1
                        time.sleep(0.03 * attempt)
                        continue
                    self.last_db_error = type(exc).__name__
                    raise

        if self.backend_type == "postgresql_unavailable":
            raise RuntimeError(f"G-IDFAS PostgreSQL persistence unavailable: {self.last_db_error or 'unconfigured'}")

        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with self._lock:
            conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        if self.backend_type == "postgresql_unavailable":
            return
        # Fast-path for warm/existing PostgreSQL deployments (avoids dozens of DDL + seed round-trips on every serverless cold start)
        if self.backend_type == "postgresql_pooled":
            try:
                with self.transaction() as conn:
                    row = conn.execute("SELECT COUNT(*) AS cnt FROM security_rules").fetchone()
                    if row is not None:
                        cnt = int(row["cnt"] if isinstance(row, dict) else row[0])
                        if cnt >= len(DEFAULT_SECURITY_RULES):
                            self._schema_ready = True
                            self.last_db_error = None
                            return
            except Exception:
                # Table does not exist yet or needs initial migration; fall through to full DDL init.
                pass

        ddl_path = self._migration_sql_path()
        with open(ddl_path, "r", encoding="utf-8") as fh:
            ddl = fh.read()
        try:
            with self.transaction() as conn:
                if self.backend_type == "postgresql_pooled":
                    for stmt in (s.strip() for s in ddl.split(";") if s.strip()):
                        conn.execute(stmt)
                else:
                    conn.executescript(ddl)
            self.last_db_error = None
        except Exception as exc:
            self.last_db_error = type(exc).__name__
            if self.backend_type == "postgresql_pooled":
                # Never silently fall back to ephemeral SQLite when PostgreSQL is configured
                self.backend_type = "postgresql_unavailable"

    def _seed_default_rules(self) -> None:
        if self.backend_type == "postgresql_unavailable" or self._schema_ready:
            return
        now = utc_now_iso()
        with self.transaction() as conn:
            for rule in DEFAULT_SECURITY_RULES:
                exists = conn.execute(
                    "SELECT rule_id FROM security_rules WHERE rule_id = ?",
                    (rule["rule_id"],),
                ).fetchone()
                if not exists:
                    conn.execute(
                        """
                        INSERT INTO security_rules (
                            rule_id, name, category, severity, enabled, auto_action,
                            threshold_count, window_seconds, block_ttl_seconds, description, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rule["rule_id"],
                            rule["name"],
                            rule["category"],
                            rule["severity"],
                            rule["enabled"],
                            rule["auto_action"],
                            rule["threshold_count"],
                            rule["window_seconds"],
                            rule["block_ttl_seconds"],
                            rule["description"],
                            now,
                        ),
                    )

    def health(self) -> Dict[str, Any]:
        if self.backend_type == "postgresql_unavailable":
            return {
                "healthy": False,
                "backend": self.backend_type,
                "total_events": 0,
                "last_error": self.last_db_error or "POSTGRES_UNAVAILABLE",
            }
        try:
            with self.transaction() as conn:
                conn.execute("SELECT 1").fetchone()
                row = conn.execute("SELECT COUNT(*) AS cnt FROM security_events").fetchone()
                total_events = int(dict(row)["cnt"]) if row else 0
            return {
                "healthy": self.last_db_error is None,
                "backend": self.backend_type,
                "total_events": total_events,
                "last_error": self.last_db_error,
            }
        except Exception as exc:
            return {
                "healthy": False,
                "backend": self.backend_type,
                "total_events": 0,
                "last_error": type(exc).__name__,
            }

    def get_rule(self, rule_id: str) -> Optional[Dict[str, Any]]:
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM security_rules WHERE rule_id = ?", (rule_id,)).fetchone()
            return dict(row) if row else None

    def list_rules(self) -> List[Dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute("SELECT * FROM security_rules ORDER BY severity DESC, rule_id ASC").fetchall()
            return [dict(r) for r in rows]

    def update_rule(self, rule_id: str, *, enabled: Optional[bool] = None, auto_action: Optional[str] = None, actor_id: str = "admin") -> Optional[Dict[str, Any]]:
        now = utc_now_iso()
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM security_rules WHERE rule_id = ?", (rule_id,)).fetchone()
            if not row:
                return None
            cur = dict(row)
            new_enabled = cur["enabled"] if enabled is None else (1 if enabled else 0)
            new_action = cur["auto_action"] if auto_action is None else auto_action.upper()
            conn.execute(
                "UPDATE security_rules SET enabled = ?, auto_action = ?, updated_at = ? WHERE rule_id = ?",
                (new_enabled, new_action, now, rule_id),
            )
            self._append_audit_in_tx(
                conn,
                actor_id=actor_id,
                action="RULE_UPDATED",
                target_id=rule_id,
                reason=f"enabled={bool(new_enabled)}, auto_action={new_action}",
                details={"enabled": bool(new_enabled), "auto_action": new_action},
            )
            updated = conn.execute("SELECT * FROM security_rules WHERE rule_id = ?", (rule_id,)).fetchone()
            return dict(updated) if updated else None

    def _append_audit_in_tx(
        self,
        conn: Any,
        *,
        actor_id: str,
        action: str,
        target_id: Optional[str],
        reason: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO admin_security_audit (audit_id, actor_id, action, target_id, reason, details_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"secaud_{uuid.uuid4().hex[:14]}",
                actor_id,
                action,
                target_id,
                reason[:240],
                json.dumps(sanitize_metadata(details)),
                utc_now_iso(),
            ),
        )

    def record_audit(
        self,
        *,
        actor_id: str,
        action: str,
        target_id: Optional[str] = None,
        reason: str = "",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self.transaction() as conn:
            self._append_audit_in_tx(
                conn,
                actor_id=actor_id,
                action=action,
                target_id=target_id,
                reason=reason,
                details=details,
            )

    def ingest_event(self, event: NormalizedSecurityEvent) -> Dict[str, Any]:
        """Idempotently store event, correlate or open incident, and update threat indicator."""
        now = event.timestamp or utc_now_iso()
        with self.transaction() as conn:
            dup = conn.execute(
                "SELECT event_id, incident_id FROM security_events WHERE event_fingerprint = ?",
                (event.event_fingerprint,),
            ).fetchone()
            if dup:
                d = dict(dup)
                return {
                    "duplicate": True,
                    "event_id": d["event_id"],
                    "incident_id": d["incident_id"],
                }

            # Correlate into an active non-closed incident for same IP + category if present
            inc_row = conn.execute(
                """
                SELECT incident_id, severity, event_count, risk_score
                FROM security_incidents
                WHERE source_ip = ? AND category = ? AND status != 'CLOSED'
                ORDER BY updated_at DESC LIMIT 1
                """,
                (event.source_ip, event.category),
            ).fetchone()

            if inc_row:
                inc = dict(inc_row)
                incident_id = inc["incident_id"]
                new_sev = event.severity if SEVERITY_RANK.get(event.severity, 1) > SEVERITY_RANK.get(inc["severity"], 1) else inc["severity"]
                new_risk = max(int(inc["risk_score"] or 0), int(event.risk_score))
                conn.execute(
                    """
                    UPDATE security_incidents
                    SET severity = ?, event_count = event_count + 1, risk_score = ?, updated_at = ?
                    WHERE incident_id = ?
                    """,
                    (new_sev, new_risk, now, incident_id),
                )
            else:
                incident_id = f"inc_{uuid.uuid4().hex[:12]}"
                title = f"{event.category}: {event.rule_id}"
                conn.execute(
                    """
                    INSERT INTO security_incidents (
                        incident_id, title, category, severity, status, source_ip, asn, country,
                        cve_id, rule_id, event_count, risk_score, origin_status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'OPEN', ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                    """,
                    (
                        incident_id,
                        title[:160],
                        event.category,
                        event.severity,
                        event.source_ip,
                        event.asn,
                        event.country,
                        event.cve_id,
                        event.rule_id,
                        int(event.risk_score),
                        event.origin_status,
                        now,
                        now,
                    ),
                )

            event_id = f"secev_{uuid.uuid4().hex[:14]}"
            conn.execute(
                """
                INSERT INTO security_events (
                    event_id, event_fingerprint, ray_id, source, category, cve_id, rule_id,
                    severity, risk_score, action_taken, source_ip, asn, country, target_host,
                    http_method, request_path, user_agent, origin_status, incident_id, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    event.event_fingerprint,
                    event.ray_id,
                    event.source,
                    event.category,
                    event.cve_id,
                    event.rule_id,
                    event.severity,
                    int(event.risk_score),
                    event.firewall_action,
                    event.source_ip,
                    event.asn,
                    event.country,
                    event.target_host,
                    event.http_method,
                    event.request_path,
                    event.user_agent,
                    event.origin_status,
                    incident_id,
                    json.dumps({"reasons": event.risk_reasons, "meta": event.details}),
                    now,
                ),
            )

            conn.execute(
                """
                INSERT INTO incident_evidence (evidence_id, incident_id, event_id, evidence_type, summary, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"ev_{uuid.uuid4().hex[:12]}",
                    incident_id,
                    event_id,
                    event.source,
                    f"{event.http_method} {event.request_path} ({event.rule_id})",
                    json.dumps({"ray_id": event.ray_id, "cve_id": event.cve_id, "reasons": event.risk_reasons}),
                    now,
                ),
            )

            # Update threat indicator (never mark permanently malicious from 1 attempt)
            if event.source_ip and event.source_ip not in ("unknown", ""):
                ind = conn.execute(
                    "SELECT indicator_id, hit_count, is_allowlisted FROM threat_indicators WHERE indicator_type = 'IP' AND indicator_value = ?",
                    (event.source_ip,),
                ).fetchone()
                if ind:
                    ind_d = dict(ind)
                    new_hits = int(ind_d["hit_count"]) + 1
                    rep = "ALLOWLISTED" if ind_d["is_allowlisted"] else ("SUSPICIOUS" if new_hits >= 2 else "OBSERVED")
                    conn.execute(
                        """
                        UPDATE threat_indicators
                        SET hit_count = ?, cumulative_risk = cumulative_risk + ?, reputation_state = ?,
                            last_category = ?, last_country = ?, last_asn = ?, last_seen_at = ?
                        WHERE indicator_id = ?
                        """,
                        (new_hits, int(event.risk_score), rep, event.category, event.country, event.asn, now, ind_d["indicator_id"]),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO threat_indicators (
                            indicator_id, indicator_type, indicator_value, hit_count, cumulative_risk,
                            reputation_state, is_allowlisted, last_category, last_country, last_asn,
                            first_seen_at, last_seen_at
                        ) VALUES (?, 'IP', ?, 1, ?, 'OBSERVED', 0, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"ind_{uuid.uuid4().hex[:12]}",
                            event.source_ip,
                            int(event.risk_score),
                            event.category,
                            event.country,
                            event.asn,
                            now,
                            now,
                        ),
                    )

        return {
            "duplicate": False,
            "event_id": event_id,
            "incident_id": incident_id,
        }

    def is_ip_allowlisted(self, ip: str) -> bool:
        if not ip:
            return False
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT is_allowlisted FROM threat_indicators WHERE indicator_type = 'IP' AND indicator_value = ?",
                (ip,),
            ).fetchone()
            return bool(row and dict(row).get("is_allowlisted"))

    def set_ip_allowlist(self, ip: str, *, allowlisted: bool, actor_id: str, reason: str) -> Dict[str, Any]:
        now = utc_now_iso()
        rep = "ALLOWLISTED" if allowlisted else "OBSERVED"
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT indicator_id FROM threat_indicators WHERE indicator_type = 'IP' AND indicator_value = ?",
                (ip,),
            ).fetchone()
            if row:
                conn.execute(
                    "UPDATE threat_indicators SET is_allowlisted = ?, reputation_state = ?, last_seen_at = ? WHERE indicator_id = ?",
                    (1 if allowlisted else 0, rep, now, dict(row)["indicator_id"]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO threat_indicators (
                        indicator_id, indicator_type, indicator_value, hit_count, cumulative_risk,
                        reputation_state, is_allowlisted, first_seen_at, last_seen_at
                    ) VALUES (?, 'IP', ?, 0, 0, ?, ?, ?, ?)
                    """,
                    (f"ind_{uuid.uuid4().hex[:12]}", ip, rep, 1 if allowlisted else 0, now, now),
                )
            if allowlisted:
                # Roll back any active temporary blocks on this allowlisted IP
                conn.execute(
                    """
                    UPDATE firewall_actions
                    SET status = 'ROLLED_BACK', rollback_by = ?, rollback_reason = ?, updated_at = ?
                    WHERE target_value = ? AND status = 'ACTIVE'
                    """,
                    (actor_id, f"allowlisted: {reason}", now, ip),
                )
            self._append_audit_in_tx(
                conn,
                actor_id=actor_id,
                action="IP_ALLOWLIST_UPDATED",
                target_id=ip,
                reason=reason,
                details={"allowlisted": allowlisted},
            )
        return {"ip": ip, "allowlisted": allowlisted}

    def record_firewall_action(
        self,
        *,
        incident_id: Optional[str],
        target_type: str,
        target_value: str,
        action_type: str,
        provider: str,
        reason: str,
        status: str = "ACTIVE",
        external_rule_id: Optional[str] = None,
        ttl_seconds: int = 900,
        actor_id: str = "g-idfas-auto",
    ) -> Dict[str, Any]:
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        expires_at = (now_dt + timedelta(seconds=ttl_seconds)).isoformat() if ttl_seconds > 0 else None
        action_id = f"fw_{uuid.uuid4().hex[:12]}"
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO firewall_actions (
                    action_id, incident_id, target_type, target_value, action_type, provider,
                    external_rule_id, reason, status, expires_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    action_id,
                    incident_id,
                    target_type,
                    target_value,
                    action_type,
                    provider,
                    external_rule_id,
                    reason[:240],
                    status,
                    expires_at,
                    now,
                    now,
                ),
            )
            self._append_audit_in_tx(
                conn,
                actor_id=actor_id,
                action=f"FIREWALL_{action_type}",
                target_id=target_value,
                reason=reason,
                details={"action_id": action_id, "provider": provider, "status": status},
            )
        return {"action_id": action_id, "status": status, "expires_at": expires_at}

    def rollback_firewall_action(self, action_id: str, *, actor_id: str, reason: str) -> Optional[Dict[str, Any]]:
        now = utc_now_iso()
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM firewall_actions WHERE action_id = ?", (action_id,)).fetchone()
            if not row:
                return None
            cur = dict(row)
            conn.execute(
                """
                UPDATE firewall_actions
                SET status = 'ROLLED_BACK', rollback_by = ?, rollback_reason = ?, updated_at = ?
                WHERE action_id = ?
                """,
                (actor_id, reason[:240], now, action_id),
            )
            self._append_audit_in_tx(
                conn,
                actor_id=actor_id,
                action="FIREWALL_ROLLBACK",
                target_id=action_id,
                reason=reason,
                details={"target_value": cur["target_value"], "provider": cur["provider"]},
            )
            updated = conn.execute("SELECT * FROM firewall_actions WHERE action_id = ?", (action_id,)).fetchone()
            return dict(updated) if updated else None

    def list_expired_firewall_actions(self, *, now_iso: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        cutoff = now_iso or utc_now_iso()
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM firewall_actions
                WHERE status IN ('ACTIVE', 'ROLLBACK_PENDING')
                  AND expires_at IS NOT NULL AND expires_at <= ?
                ORDER BY expires_at ASC LIMIT ?
                """,
                (cutoff, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_firewall_action_status(
        self,
        action_id: str,
        *,
        status: str,
        actor_id: str = "g-idfas-expiry",
        reason: str = "",
        increment_retry: bool = False,
    ) -> Optional[Dict[str, Any]]:
        now = utc_now_iso()
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM firewall_actions WHERE action_id = ?", (action_id,)).fetchone()
            if not row:
                return None
            cur = dict(row)
            retries = int(cur.get("retry_count") or 0) + (1 if increment_retry else 0)
            conn.execute(
                """
                UPDATE firewall_actions
                SET status = ?, retry_count = ?, rollback_by = ?, rollback_reason = ?, updated_at = ?
                WHERE action_id = ?
                """,
                (status, retries, actor_id, reason[:240], now, action_id),
            )
            self._append_audit_in_tx(
                conn,
                actor_id=actor_id,
                action=f"FIREWALL_{status}",
                target_id=action_id,
                reason=reason or f"status={status}",
                details={"target_value": cur["target_value"], "retry_count": retries},
            )
            updated = conn.execute("SELECT * FROM firewall_actions WHERE action_id = ?", (action_id,)).fetchone()
            return dict(updated) if updated else None

    def transition_incident(
        self,
        incident_id: str,
        *,
        new_status: str,
        actor_id: str,
        reason: str = "",
    ) -> Optional[Dict[str, Any]]:
        st = (new_status or "").upper().strip()
        if st not in INCIDENT_STATUSES:
            raise ValueError(f"Invalid incident status: {new_status}")
        now = utc_now_iso()
        closed_at = now if st == "CLOSED" else None
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM security_incidents WHERE incident_id = ?", (incident_id,)).fetchone()
            if not row:
                return None
            conn.execute(
                """
                UPDATE security_incidents
                SET status = ?, resolution_reason = COALESCE(?, resolution_reason),
                    updated_at = ?, closed_at = COALESCE(?, closed_at)
                WHERE incident_id = ?
                """,
                (st, reason or None, now, closed_at, incident_id),
            )
            self._append_audit_in_tx(
                conn,
                actor_id=actor_id,
                action=f"INCIDENT_{st}",
                target_id=incident_id,
                reason=reason or f"transitioned to {st}",
            )
            updated = conn.execute("SELECT * FROM security_incidents WHERE incident_id = ?", (incident_id,)).fetchone()
            return dict(updated) if updated else None

    def is_notification_deduped(self, dedup_key: str, channel: str, cooldown_seconds: int = 300) -> bool:
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=cooldown_seconds)).isoformat()
        with self.transaction() as conn:
            row = conn.execute(
                """
                SELECT notification_id FROM notification_logs
                WHERE dedup_key = ? AND channel = ? AND status = 'SENT' AND created_at >= ?
                LIMIT 1
                """,
                (dedup_key, channel, cutoff),
            ).fetchone()
            return row is not None

    def log_notification(
        self,
        *,
        incident_id: str,
        dedup_key: str,
        channel: str,
        severity: str,
        status: str,
        attempts: int,
        error_message: Optional[str],
        payload: Dict[str, Any],
    ) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO notification_logs (
                    notification_id, incident_id, dedup_key, channel, severity, status,
                    attempts, error_message, payload_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"ntf_{uuid.uuid4().hex[:12]}",
                    incident_id,
                    dedup_key,
                    channel,
                    severity,
                    status,
                    attempts,
                    error_message[:240] if error_message else None,
                    json.dumps(sanitize_metadata(payload)),
                    now,
                    now,
                ),
            )

    def get_overview(self) -> Dict[str, Any]:
        with self.transaction() as conn:
            total_events = int(dict(conn.execute("SELECT COUNT(*) AS c FROM security_events").fetchone())["c"])
            blocked_events = int(
                dict(conn.execute("SELECT COUNT(*) AS c FROM security_events WHERE action_taken = 'BLOCK'").fetchone())["c"]
            )
            critical_incidents = int(
                dict(conn.execute("SELECT COUNT(*) AS c FROM security_incidents WHERE severity = 'CRITICAL' AND status != 'CLOSED'").fetchone())["c"]
            )
            high_risk_events = int(
                dict(conn.execute("SELECT COUNT(*) AS c FROM security_events WHERE severity IN ('HIGH', 'CRITICAL')").fetchone())["c"]
            )
            active_alerts = int(
                dict(conn.execute("SELECT COUNT(*) AS c FROM security_incidents WHERE status IN ('OPEN', 'ESCALATED')").fetchone())["c"]
            )
            suspicious_ips = int(
                dict(conn.execute("SELECT COUNT(*) AS c FROM threat_indicators WHERE indicator_type = 'IP' AND is_allowlisted = 0 AND hit_count >= 2").fetchone())["c"]
            )
        return {
            "total_threats": total_events,
            "blocked_attempts": blocked_events,
            "critical_incidents": critical_incidents,
            "high_risk_events": high_risk_events,
            "active_alerts": active_alerts,
            "suspicious_ips": suspicious_ips,
        }

    def list_events(self, *, limit: int = 100, severity: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.transaction() as conn:
            if severity:
                rows = conn.execute(
                    "SELECT * FROM security_events WHERE severity = ? ORDER BY created_at DESC LIMIT ?",
                    (severity.upper(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM security_events ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def list_incidents(self, *, limit: int = 50, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.transaction() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM security_incidents WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                    (status.upper(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM security_incidents ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_incident_detail(self, incident_id: str) -> Optional[Dict[str, Any]]:
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM security_incidents WHERE incident_id = ?", (incident_id,)).fetchone()
            if not row:
                return None
            ev = conn.execute(
                "SELECT * FROM incident_evidence WHERE incident_id = ? ORDER BY created_at DESC LIMIT 25",
                (incident_id,),
            ).fetchall()
            fw = conn.execute(
                "SELECT * FROM firewall_actions WHERE incident_id = ? ORDER BY created_at DESC LIMIT 20",
                (incident_id,),
            ).fetchall()
            return {
                "incident": dict(row),
                "evidence": [dict(x) for x in ev],
                "firewall_actions": [dict(x) for x in fw],
            }

    def list_threat_indicators(self, *, limit: int = 50) -> List[Dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM threat_indicators ORDER BY cumulative_risk DESC, hit_count DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_audit_logs(self, *, limit: int = 100) -> List[Dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM admin_security_audit ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_firewall_actions(self, *, limit: int = 50) -> List[Dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM firewall_actions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def check_and_record_webhook_replay(self, replay_key: str, *, ttl_seconds: int = 300) -> bool:
        """Atomically check and record a webhook replay nonce in persistent DB.

        Returns True if the nonce is fresh and recorded, False if already seen (replay).
        """
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        expires_at = (now_dt + timedelta(seconds=max(1, int(ttl_seconds)))).isoformat()
        with self.transaction() as conn:
            conn.execute("DELETE FROM webhook_replay_nonces WHERE expires_at < ?", (now,))
            existing = conn.execute(
                "SELECT nonce_key FROM webhook_replay_nonces WHERE nonce_key = ?",
                (replay_key,),
            ).fetchone()
            if existing is not None:
                return False
            conn.execute(
                "INSERT INTO webhook_replay_nonces (nonce_key, expires_at, created_at) VALUES (?, ?, ?)",
                (replay_key, expires_at, now),
            )
            return True
