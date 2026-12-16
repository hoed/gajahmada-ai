"""
P2 — GajahMada AI Shared Health Check Engine (`gajahmada_ai/monitoring/health.py`).

Provides one authoritative, side-effect-free, timeout-isolated health service powering:
- `GET /health/live`  (process liveness only — zero DB/GUNE/GDPACS/external calls)
- `GET /health/ready` (profile-based readiness — HTTP 200 ready / HTTP 503 not_ready)
- `GET /health`       (comprehensive subsystem report — HTTP 200 healthy|degraded / HTTP 503 critical failure)

Standard component statuses:
  healthy | degraded | unavailable | not_configured | unknown
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


class HealthStatus:
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"
    NOT_CONFIGURED = "not_configured"
    UNKNOWN = "unknown"


# Dependency criticality classification (Phase 0/1 Audit)
COMPONENT_CRITICALITY: Dict[str, str] = {
    "application": "critical",
    "configuration": "critical",
    "authentication": "critical",
    "database": "critical",
    "gdpacs": "critical",
    "node_registry": "critical",
    "gune": "important",
    "gip": "important",
    "persistent_storage": "important",
    "inference_runtime": "optional",
    "background_services": "optional",
    "external_dependencies": "optional",
}

# Explicit readiness profiles so optional/non-applicable subsystems never falsely block unrelated traffic
READINESS_PROFILES: Dict[str, Tuple[str, ...]] = {
    "default": ("application", "configuration", "authentication", "database", "gdpacs", "node_registry"),
    "authorization": ("application", "authentication", "database", "gdpacs"),
    "enrollment": ("application", "database", "gdpacs", "gune", "node_registry"),
    "full": (
        "application",
        "configuration",
        "authentication",
        "database",
        "gdpacs",
        "gune",
        "gip",
        "node_registry",
        "persistent_storage",
    ),
}

_SENSITIVE_PATTERN = re.compile(
    r"(?i)(?:postgres(?:ql)?://[^\s]+|bearer\s+\S+|gm_(?:live|test|node|model|service|admin|deploy|sess)_\S+|"
    r"gm-admin-\S+|sb_secret_\S+|password\s*=\s*\S+|secret\s*=\s*\S+|token\s*=\s*\S+|"
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b|"
    r"/(?:home|var|etc|root|usr|tmp)/[^\s'\"]+)"
)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_public_reason(text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    cleaned = _SENSITIVE_PATTERN.sub("[redacted]", str(text).strip())
    return cleaned[:160]


class HealthCheckService:
    """Shared, timeout-bounded, side-effect-free health check engine."""

    def __init__(
        self,
        *,
        runtime_ctx_getter: Callable[[], Dict[str, Any]],
        app_name: str = "GajahMada AI",
        start_time: Optional[float] = None,
        per_check_timeout_sec: float = 2.0,
        cache_ttl_sec: Optional[float] = None,
    ):
        self._ctx_getter = runtime_ctx_getter
        self.app_name = app_name
        self.start_time = start_time if start_time is not None else time.time()
        if os.environ.get("VERCEL", "").strip() == "1" and float(per_check_timeout_sec) == 2.0:
            self.per_check_timeout_sec = 4.0
        else:
            self.per_check_timeout_sec = max(0.05, float(per_check_timeout_sec))
        if cache_ttl_sec is None:
            env_ttl = os.environ.get("GAJAHMADA_HEALTH_CACHE_TTL_SEC", "2.0").strip()
            try:
                self.cache_ttl_sec = max(0.0, float(env_ttl))
            except ValueError:
                self.cache_ttl_sec = 2.0
        else:
            self.cache_ttl_sec = max(0.0, float(cache_ttl_sec))

        self._cache_lock = threading.Lock()
        self._cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

    # ─── 1. Liveness (strictly process-only, zero dependency checks) ─────────
    def check_liveness(self) -> Tuple[int, Dict[str, Any]]:
        return 200, {
            "status": "alive",
            "ok": True,
            "application": self.app_name,
            "timestamp": _utc_iso(),
            "uptime_sec": round(max(0.0, time.time() - self.start_time), 1),
        }

    # ─── Timeout-isolated execution wrapper ──────────────────────────────────
    def _run_check_isolated(
        self,
        name: str,
        fn: Callable[[Dict[str, Any]], Dict[str, Any]],
        ctx: Dict[str, Any],
        *,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        now = time.time()
        if use_cache and self.cache_ttl_sec > 0.0:
            with self._cache_lock:
                cached = self._cache.get(name)
                if cached is not None:
                    ts_cached, result = cached
                    if (now - ts_cached) <= self.cache_ttl_sec:
                        return dict(result)

        t0 = time.perf_counter()
        pool = ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(fn, ctx)
        try:
            res = fut.result(timeout=self.per_check_timeout_sec)
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            out = {
                "status": res.get("status", HealthStatus.UNKNOWN),
                "criticality": COMPONENT_CRITICALITY.get(name, "optional"),
                "latency_ms": lat_ms,
                "checked_at": _utc_iso(),
            }
            if res.get("reason"):
                out["reason"] = _sanitize_public_reason(str(res["reason"]))
            if res.get("details"):
                out["details"] = res["details"]
        except FuturesTimeoutError:
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            out = {
                "status": HealthStatus.UNAVAILABLE,
                "criticality": COMPONENT_CRITICALITY.get(name, "optional"),
                "latency_ms": lat_ms,
                "checked_at": _utc_iso(),
                "reason": f"Health check timed out after {self.per_check_timeout_sec:.2f}s",
            }
        except Exception as exc:
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            out = {
                "status": HealthStatus.UNAVAILABLE,
                "criticality": COMPONENT_CRITICALITY.get(name, "optional"),
                "latency_ms": lat_ms,
                "checked_at": _utc_iso(),
                "reason": _sanitize_public_reason(f"{type(exc).__name__}: check failed"),
            }
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        if use_cache and self.cache_ttl_sec > 0.0:
            with self._cache_lock:
                self._cache[name] = (time.time(), dict(out))
        return out

    def invalidate_cache(self) -> None:
        with self._cache_lock:
            self._cache.clear()

    # ─── Individual real dependency checks (read-only, zero side effects) ────
    def check_application(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        engine = ctx.get("engine")
        identity = ctx.get("identity")
        if engine is not None and identity is not None:
            return {"status": HealthStatus.HEALTHY, "details": {"mode": "serverless" if os.environ.get("VERCEL") == "1" else "full"}}
        return {"status": HealthStatus.UNAVAILABLE, "reason": "Core application engine or node identity not initialized"}

    def check_configuration(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        is_vercel = os.environ.get("VERCEL", "").strip() == "1"
        require_durable = os.environ.get("GAJAHMADA_REQUIRE_DURABLE_STORAGE", "0").strip() == "1"
        has_pg_url = bool(
            os.environ.get("GAJAHMADA_REGISTRY_DATABASE_URL", "").strip()
            or os.environ.get("DATABASE_URL", "").strip()
        )
        if is_vercel and require_durable and not has_pg_url:
            return {
                "status": HealthStatus.UNAVAILABLE,
                "reason": "Durable storage required on serverless runtime, but no PostgreSQL URL configured",
            }
        return {
            "status": HealthStatus.HEALTHY,
            "details": {"runtime": "vercel_serverless" if is_vercel else "standard", "durable_required": require_durable},
        }

    def check_authentication(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        auth_mgr = ctx.get("auth")
        if auth_mgr is None:
            return {"status": HealthStatus.UNAVAILABLE, "reason": "Authentication manager not initialized"}
        has_tokens = bool(getattr(auth_mgr, "_tokens", None))
        if not has_tokens:
            return {"status": HealthStatus.DEGRADED, "reason": "No authentication tokens loaded"}
        return {"status": HealthStatus.HEALTHY}

    def check_database(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        store = ctx.get("gune_registry_store")
        if store is None:
            gune = ctx.get("gune_service")
            store = getattr(gune, "store", None) if gune is not None else None
        if store is None:
            dev_svc = ctx.get("developer_service")
            dev_st = getattr(dev_svc, "storage", None) if dev_svc is not None else None
            store = getattr(dev_st, "_store", None) if dev_st is not None else None

        if store is None:
            has_pg_url = bool(
                os.environ.get("GAJAHMADA_REGISTRY_DATABASE_URL", "").strip()
                or os.environ.get("DATABASE_URL", "").strip()
            )
            if has_pg_url or ctx.get("gdpacs_init_error") or ctx.get("gune_init_error"):
                return {"status": HealthStatus.UNAVAILABLE, "reason": "Database connection failed during initialization"}
            return {"status": HealthStatus.NOT_CONFIGURED, "reason": "Registry database store not initialized"}

        # Lightweight read-only ping (`SELECT 1`) + sanitized Supabase connectivity telemetry (P2)
        t_ping = time.perf_counter()
        tables_ok: Dict[str, bool] = {}
        with store.read_conn() as conn:
            row = conn.execute("SELECT 1 AS ok").fetchone()
            if row is None:
                return {"status": HealthStatus.UNAVAILABLE, "reason": "Database ping returned empty result"}
            for tbl in ("gdpacs_node_registry", "gune_enrollments", "developer_accounts"):
                try:
                    conn.execute(f"SELECT 1 FROM {tbl} LIMIT 1").fetchone()
                    tables_ok[tbl] = True
                except Exception:
                    tables_ok[tbl] = False
        ping_ms = round((time.perf_counter() - t_ping) * 1000.0, 2)
        backend = str(getattr(store, "backend_type", "unknown"))
        db_url_raw = str(getattr(store, "db_url", "") or "").lower()
        if "pooler.supabase.com" in db_url_raw:
            provider = "supabase_ipv4_pooler"
            pool_mode = "transaction_6543" if ":6543" in db_url_raw else ("session_5432" if ":5432" in db_url_raw else "pooled")
        elif "supabase.co" in db_url_raw:
            provider = "supabase_direct"
            pool_mode = "direct"
        elif backend == "postgresql_pooled":
            provider = "postgresql"
            pool_mode = "pooled"
        else:
            provider = "sqlite"
            pool_mode = "local"

        details = {
            "backend": backend,
            "provider": provider,
            "pool_mode": pool_mode,
            "ssl_enforced": "sslmode=require" in db_url_raw or "supabase" in db_url_raw,
            "ping_ms": ping_ms,
            "tables_reachable": tables_ok,
            "supabase_auth_configured": bool(os.environ.get("SUPABASE_URL", "").strip()),
        }
        if backend == "sqlite_ephemeral_tmp_warning":
            return {
                "status": HealthStatus.DEGRADED,
                "reason": "Running on ephemeral serverless SQLite storage",
                "details": details,
            }
        return {"status": HealthStatus.HEALTHY, "details": details}

    def check_gdpacs(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        enabled = os.environ.get("GAJAHMADA_GDPACS_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")
        if not enabled:
            return {"status": HealthStatus.NOT_CONFIGURED, "reason": "GDPACS explicitly disabled by configuration"}
        gdpacs = ctx.get("gdpacs_service")
        if gdpacs is None:
            return {"status": HealthStatus.UNAVAILABLE, "reason": "GDPACS authorization service unavailable"}
        # Fast single-query read-only check on backing store (avoids multi-RTT timeouts across Vercel -> Supabase)
        store = ctx.get("gune_registry_store") or getattr(gdpacs, "store", None) or getattr(gdpacs, "_store", None)
        if store is not None and hasattr(store, "read_conn"):
            try:
                with store.read_conn() as conn:
                    row = conn.execute(
                        "SELECT "
                        "(SELECT COUNT(*) FROM gdpacs_node_registry) AS nodes, "
                        "(SELECT COUNT(*) FROM gdpacs_credentials WHERE status = 'ACTIVE') AS creds"
                    ).fetchone()
                    if isinstance(row, dict):
                        nodes = int(row.get("nodes", 0))
                        creds = int(row.get("creds", 0))
                    else:
                        nodes = int(row[0])
                        creds = int(row[1])
                return {
                    "status": HealthStatus.HEALTHY,
                    "details": {"active_credentials": creds, "registered_nodes": nodes},
                }
            except Exception:
                # Fall through to service status interface if schema differs (e.g. custom/mock service in tests)
                pass
        # Verify real read-only status/store access without mutating state or exposing credentials
        status_fn = getattr(gdpacs, "status_summary", None) or getattr(gdpacs, "status", None)
        if status_fn is None:
            return {"status": HealthStatus.UNAVAILABLE, "reason": "GDPACS service missing status interface"}
        status_data = status_fn()
        if not isinstance(status_data, dict):
            return {"status": HealthStatus.UNAVAILABLE, "reason": "GDPACS status check returned invalid response"}
        return {
            "status": HealthStatus.HEALTHY,
            "details": {
                "active_credentials": int(status_data.get("active_credentials", 0)),
                "registered_nodes": int(status_data.get("registered_nodes", 0)),
            },
        }

    def check_gune(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        enabled = os.environ.get("GAJAHMADA_GDPACS_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")
        if not enabled:
            return {"status": HealthStatus.NOT_CONFIGURED, "reason": "GUNE disabled because GDPACS is disabled"}
        gune = ctx.get("gune_service")
        if gune is None:
            return {"status": HealthStatus.UNAVAILABLE, "reason": "GUNE universal node enrollment service unavailable"}
        # Real read-only check on enrollment store
        with gune.store.read_conn() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM gune_enrollments").fetchone()
            cnt = int(row["cnt"] if isinstance(row, dict) else row[0])
        return {
            "status": HealthStatus.HEALTHY,
            "details": {"backend": gune.store.backend_type, "enrollments_count": cnt},
        }

    def check_node_registry(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        store = ctx.get("gune_registry_store")
        if store is None:
            gune = ctx.get("gune_service")
            store = getattr(gune, "store", None) if gune is not None else None
        if store is None:
            return {"status": HealthStatus.UNAVAILABLE, "reason": "Node registry storage unavailable"}
        with store.read_conn() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM gdpacs_node_registry").fetchone()
            cnt = int(row["cnt"] if isinstance(row, dict) else row[0])
        return {
            "status": HealthStatus.HEALTHY,
            "details": {"backend": getattr(store, "backend_type", "unknown"), "registered_nodes": cnt},
        }

    def check_gip(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        validator = ctx.get("gip_validator")
        if validator is None:
            return {"status": HealthStatus.UNAVAILABLE, "reason": "GIP/2.0 protocol validator not initialized"}
        proto_ver = getattr(validator, "protocol_version", "GIP/2.0")
        return {"status": HealthStatus.HEALTHY, "details": {"protocol": proto_ver}}

    def check_storage(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        memory = ctx.get("memory")
        is_vercel = os.environ.get("VERCEL", "").strip() == "1"
        if memory is None:
            return {"status": HealthStatus.UNAVAILABLE, "reason": "Memory persistence manager not initialized"}
        storage_obj = getattr(memory, "storage", None)
        if storage_obj is not None and hasattr(storage_obj, "health"):
            h = storage_obj.health()
            if isinstance(h, dict) and h.get("status") in ("error", "unavailable"):
                return {"status": HealthStatus.UNAVAILABLE, "reason": "Memory storage backend reported error"}
        if is_vercel:
            store = ctx.get("gune_registry_store")
            if store is None or getattr(store, "backend_type", "") != "postgresql_pooled":
                return {
                    "status": HealthStatus.DEGRADED,
                    "reason": "Serverless runtime without active durable PostgreSQL storage",
                }
        return {"status": HealthStatus.HEALTHY}

    def check_inference_runtime(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        # Report runtime status honestly without loading checkpoints or triggering training
        engine = ctx.get("engine")
        if engine is None:
            return {"status": HealthStatus.UNAVAILABLE, "reason": "Core engine not initialized"}
        cap = engine.capability_status()
        if cap.get("neural_inference_active"):
            return {"status": HealthStatus.HEALTHY, "details": {"neural_inference_active": True}}
        has_remote = bool(
            os.environ.get("GAJAHMADA_INFERENCE_URL", "").strip()
            or os.environ.get("GAJAHMADA_INFERENCE_URL_300M", "").strip()
        )
        if has_remote:
            return {"status": HealthStatus.UNAVAILABLE, "reason": "Configured remote inference runtime is unreachable"}
        return {
            "status": HealthStatus.NOT_CONFIGURED,
            "reason": "No neural inference runtime configured for this control-plane instance",
        }

    def check_background_services(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        if os.environ.get("VERCEL", "").strip() == "1":
            return {
                "status": HealthStatus.NOT_CONFIGURED,
                "reason": "Serverless deployment does not run persistent background workers",
            }
        sched = ctx.get("scheduler")
        if sched is None:
            return {"status": HealthStatus.NOT_CONFIGURED, "reason": "Background scheduler not configured"}
        return {"status": HealthStatus.HEALTHY}

    def check_external_dependencies(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        supa = ctx.get("supabase")
        if supa is None or not getattr(supa, "configured", False):
            return {"status": HealthStatus.NOT_CONFIGURED, "reason": "External Supabase pgvector store not configured"}
        h = supa.health()
        if isinstance(h, dict) and h.get("configured"):
            return {"status": HealthStatus.HEALTHY, "details": {"supabase_configured": True}}
        return {"status": HealthStatus.DEGRADED, "reason": "External Supabase store degraded"}

    def _all_check_map(self) -> Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]:
        return {
            "application": self.check_application,
            "configuration": self.check_configuration,
            "authentication": self.check_authentication,
            "database": self.check_database,
            "gdpacs": self.check_gdpacs,
            "gune": self.check_gune,
            "gip": self.check_gip,
            "node_registry": self.check_node_registry,
            "persistent_storage": self.check_storage,
            "inference_runtime": self.check_inference_runtime,
            "background_services": self.check_background_services,
            "external_dependencies": self.check_external_dependencies,
        }

    # ─── 2. Readiness (profile-based, 200 ready / 503 not_ready) ─────────────
    def check_readiness(self, *, profile: str = "default", use_cache: bool = True) -> Tuple[int, Dict[str, Any]]:
        prof_key = (profile or "default").strip().lower()
        if prof_key not in READINESS_PROFILES:
            prof_key = "default"
        required = READINESS_PROFILES[prof_key]
        ctx = self._ctx_getter()
        check_map = self._all_check_map()

        checks: Dict[str, Dict[str, Any]] = {}
        failed_checks: List[str] = []
        for comp in required:
            res = self._run_check_isolated(comp, check_map[comp], ctx, use_cache=use_cache)
            checks[comp] = res
            # Never treat not_configured, unavailable, degraded, or unknown as ready for required dependencies
            if res["status"] != HealthStatus.HEALTHY:
                failed_checks.append(comp)

        is_ready = len(failed_checks) == 0
        http_status = 200 if is_ready else 503
        body: Dict[str, Any] = {
            "status": "ready" if is_ready else "not_ready",
            "ok": is_ready,
            "profile": prof_key,
            "application": self.app_name,
            "timestamp": _utc_iso(),
            "checks": checks,
        }
        if failed_checks:
            body["failed_checks"] = failed_checks
        return http_status, body

    # ─── 3. Comprehensive Health Report (/health) ────────────────────────────
    def build_health_report(
        self,
        *,
        use_cache: bool = True,
        include_diagnostics: bool = False,
    ) -> Tuple[int, Dict[str, Any]]:
        ctx = self._ctx_getter()
        check_map = self._all_check_map()

        components: Dict[str, Dict[str, Any]] = {}
        for comp_name, fn in check_map.items():
            components[comp_name] = self._run_check_isolated(comp_name, fn, ctx, use_cache=use_cache)

        # Evaluate overall health strictly by criticality
        critical_failed: List[str] = []
        important_failed: List[str] = []
        optional_degraded: List[str] = []

        for name, res in components.items():
            crit = COMPONENT_CRITICALITY.get(name, "optional")
            st = res["status"]
            if crit == "critical":
                if st in (HealthStatus.UNAVAILABLE, HealthStatus.UNKNOWN):
                    critical_failed.append(name)
                elif st == HealthStatus.DEGRADED:
                    important_failed.append(name)
            elif crit == "important":
                if st in (HealthStatus.UNAVAILABLE, HealthStatus.DEGRADED, HealthStatus.UNKNOWN):
                    important_failed.append(name)
            else:
                if st in (HealthStatus.UNAVAILABLE, HealthStatus.DEGRADED):
                    optional_degraded.append(name)

        if critical_failed:
            overall_status = HealthStatus.UNAVAILABLE
            ok = False
            http_status = 503
        elif important_failed:
            overall_status = HealthStatus.DEGRADED
            ok = False
            http_status = 503
        elif optional_degraded:
            overall_status = HealthStatus.DEGRADED
            ok = True
            http_status = 200
        else:
            overall_status = HealthStatus.HEALTHY
            ok = True
            http_status = 200

        # Backward-compatible top-level legacy fields alongside canonical P2 schema
        engine = ctx.get("engine")
        cap = engine.capability_status() if engine else {}
        supa = ctx.get("supabase")
        gdpacs_comp = components["gdpacs"]
        gune_comp = components["gune"]

        report: Dict[str, Any] = {
            "status": overall_status,
            "ok": ok,
            "application": self.app_name,
            "timestamp": _utc_iso(),
            "uptime_sec": round(max(0.0, time.time() - self.start_time), 1),
            "mode": "serverless" if os.environ.get("VERCEL") == "1" else "full",
            "components": components,
            "summary": {
                "critical_failures": critical_failed,
                "important_failures": important_failed,
                "optional_degraded": optional_degraded,
            },
            # Legacy compatibility fields (truthful, never hardcoded)
            "neural_inference_active": bool(cap.get("neural_inference_active", False)),
            "symbolic_reasoning_active": engine is not None,
            "supabase": supa.health() if supa else {"configured": False},
            "gdpacs": {
                "status": "ACTIVE" if gdpacs_comp["status"] == HealthStatus.HEALTHY else gdpacs_comp["status"].upper(),
            },
            "gune": {
                "status": "ACTIVE" if gune_comp["status"] == HealthStatus.HEALTHY else gune_comp["status"].upper(),
                "backend": (gune_comp.get("details") or {}).get("backend"),
            },
        }
        g_idfas = ctx.get("g_idfas")
        if g_idfas is not None:
            try:
                report["g_idfas"] = g_idfas.get_health_status()
            except Exception:
                report["g_idfas"] = {"security_posture": "DEGRADED"}
        if include_diagnostics:
            report["diagnostics"] = {
                "gdpacs_init_error": _sanitize_public_reason(ctx.get("gdpacs_init_error")),
                "gune_init_error": _sanitize_public_reason(ctx.get("gune_init_error")),
                "developer_init_error": _sanitize_public_reason(ctx.get("developer_init_error")),
                "cache_ttl_sec": self.cache_ttl_sec,
                "per_check_timeout_sec": self.per_check_timeout_sec,
            }
        return http_status, report
