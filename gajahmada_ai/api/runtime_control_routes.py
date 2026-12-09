"""
Admin runtime controls for U-UAAE and AWI (`/api/admin/runtime-controls/*`).

Authorization integrates with the existing `AuthManager` (`required_capability="system:admin"`,
supporting `X-API-Key` and `Authorization: Bearer ...` with constant-time validation and
`SecurityAuditLogger` denial logging) as well as authenticated Developer Portal Admin sessions
(`role == "admin"`). Never uses `model:inference` scope and never exposes raw credentials.
"""
from __future__ import annotations

import hashlib
import uuid
from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from gajahmada_ai.api.http_utils import resolve_client_ip
from gajahmada_ai.enrollment.storage import utc_now_iso
from gajahmada_ai.runtime_controls.store import (
    AWI_KEY,
    UUAAE_KEY,
    RuntimeControlError,
    RuntimeControlStore,
    bump_counter,  # noqa: F401
    counters_snapshot,
)


class ToggleRequest(BaseModel):
    enabled: bool
    reason: Optional[str] = Field(default=None, max_length=200)
    expected_version: Optional[int] = Field(default=None, ge=0)


def _request_id(request: Request) -> str:
    rid = getattr(getattr(request, "state", None), "request_id", None)
    return str(rid or f"rc_{uuid.uuid4().hex[:16]}")


def _actor_from_secret(secret: str) -> str:
    return "admin:" + hashlib.sha256(secret.encode("utf-8")).hexdigest()[:8]


def create_runtime_control_router(get_runtime: Callable[[], Dict[str, Any]]) -> APIRouter:
    router = APIRouter(prefix="/api/admin/runtime-controls", tags=["admin", "runtime-controls"])

    def _require_admin(request: Request) -> str:
        rt = get_runtime()
        dev_svc = rt.get("developer_service")
        sess_hdr = request.headers.get("X-Developer-Session") or request.headers.get("Authorization") or ""
        raw_sess = sess_hdr[7:].strip() if sess_hdr.lower().startswith("bearer ") else sess_hdr.strip()
        if raw_sess.startswith("gm_sess_") and dev_svc is not None:
            try:
                user = dev_svc.auth.authenticate_session(raw_sess)
            except Exception as exc:
                raise HTTPException(status_code=401, detail="Invalid or expired admin session.") from exc
            if str(user.get("role", "")).lower() != "admin":
                audit_log = rt.get("audit_logger")
                if audit_log is not None and hasattr(audit_log, "record"):
                    audit_log.record(
                        "ADMIN_ACCESS_DENIED",
                        "WARN",
                        f"user:{user.get('user_id', 'unknown')}",
                        f"{request.method} {request.url.path}",
                        "DENIED",
                        {"reason": "admin_role_required"},
                    )
                raise HTTPException(status_code=403, detail="Admin role required.")
            return f"admin:{user.get('user_id')}"

        auth = rt.get("auth") or rt.get("auth_manager")
        if auth is None:
            raise HTTPException(status_code=503, detail="Authentication manager unavailable.")
        actor = auth.authenticate_request(request, required_capability="system:admin")
        raw_key = (request.headers.get("x-api-key") or "").strip()
        if raw_key:
            return _actor_from_secret(raw_key)
        return str(actor.get("actor") or "admin:authorized")

    def _store() -> Optional[RuntimeControlStore]:
        return get_runtime().get("runtime_control_store")

    def _probe_component_health(key: str, component_obj: Any, state_status: str, enabled: bool) -> str:
        if state_status == "ERROR":
            return "ERROR"
        if state_status == "DEGRADED":
            return "DEGRADED"
        if component_obj is None:
            return "ERROR" if enabled else "DEGRADED"
        if key == UUAAE_KEY:
            has_eng = callable(getattr(component_obj, "arbitrate", None))
            return "HEALTHY" if has_eng else ("ERROR" if enabled else "DEGRADED")
        if key == AWI_KEY:
            try:
                st = component_obj.status()
                providers = st.get("configured_search_providers") or []
                if not providers and enabled:
                    return "DEGRADED"
                return "HEALTHY"
            except Exception:
                return "DEGRADED" if enabled else "HEALTHY"
        return "HEALTHY"

    def _component_view(key: str, component_obj: Any, store: Optional[RuntimeControlStore]) -> Dict[str, Any]:
        if store is None:
            from gajahmada_ai.runtime_controls.store import ControlState, FAIL_SAFE_ENABLED

            state = ControlState(
                control_key=key,
                enabled=FAIL_SAFE_ENABLED[key],
                version=0,
                updated_at=None,
                updated_by=None,
                reason=None,
                status="ERROR",
                error_code="CONTROL_STORE_UNAVAILABLE",
            )
        else:
            state = store.get_state(key)
        view = state.to_dict()
        health = _probe_component_health(key, component_obj, state.status, state.enabled)
        if component_obj is None and state.status not in ("ERROR", "DEGRADED"):
            view["status"] = "INITIALIZING"
        view["health"] = health
        view["last_status_change"] = state.updated_at
        view["last_changed_by"] = state.updated_by
        view["last_change_reason"] = state.reason
        return view

    def _snapshot(rt: Dict[str, Any]) -> Dict[str, Any]:
        store = rt.get("runtime_control_store")
        counters = counters_snapshot()
        uuaae = _component_view(UUAAE_KEY, rt.get("arbitration_engine"), store)
        awi = _component_view(AWI_KEY, rt.get("awi"), store)

        uuaae["arbitration_mode"] = "ARBITRATED" if uuaae["enabled"] else "BYPASSED"
        uuaae["execution_count"] = int(counters["uuaae_arbitrated"]) + int(counters["uuaae_bypassed"])
        uuaae["arbitrated_count"] = int(counters["uuaae_arbitrated"])
        uuaae["bypassed_count"] = int(counters["uuaae_bypassed"])
        uuaae["last_execution"] = counters["uuaae_last_execution_at"]

        awi["search_execution_count"] = int(counters.get("awi_search_count") or counters["awi_invocations"])
        awi["crawling_execution_count"] = int(counters.get("awi_crawl_count", 0))
        awi["invocation_count"] = int(counters["awi_invocations"])
        awi["skipped_while_disabled"] = int(counters["awi_skipped_disabled"])
        awi["last_execution"] = counters["awi_last_execution_at"]
        awi["last_successful_execution"] = counters.get("awi_last_successful_execution_at") or counters.get("awi_last_execution_at")

        overall = "HEALTHY"
        for comp in (uuaae, awi):
            if comp["health"] == "ERROR":
                overall = "ERROR"
                break
            if comp["health"] == "DEGRADED" and overall == "HEALTHY":
                overall = "DEGRADED"

        store_ping = store.ping() if store is not None else {"ok": False, "error": "CONTROL_STORE_UNAVAILABLE"}
        if not store_ping.get("ok") and overall == "HEALTHY":
            overall = "ERROR"

        version = int(uuaae.get("version") or 0) + int(awi.get("version") or 0)
        return {
            "uuaae": uuaae,
            "awi": awi,
            "keys": {
                "uuaae_enabled": bool(uuaae["enabled"]),
                "uuuae_enabled": bool(uuaae["enabled"]),
                "awi_enabled": bool(awi["enabled"]),
            },
            "storage": store_ping,
            "health": overall,
            "configuration_version": version,
            "updated_at": max([t for t in (uuaae.get("updated_at"), awi.get("updated_at")) if t] or [None]),
            "recent_audit": store.recent_audit(limit=10) if store is not None else [],
            "applies": "runtime",
            "note": "Changes apply to the next request on every instance without redeployment.",
            "timestamp": utc_now_iso(),
        }

    @router.get("")
    def get_runtime_controls(request: Request):
        _require_admin(request)
        body = _snapshot(get_runtime())
        body["request_id"] = _request_id(request)
        return body

    @router.get("/health")
    def get_runtime_controls_health(request: Request):
        _require_admin(request)
        snap = _snapshot(get_runtime())
        return {
            "request_id": _request_id(request),
            "timestamp": snap["timestamp"],
            "health": snap["health"],
            "storage": snap["storage"],
            "components": {
                "uuaae": {
                    "status": snap["uuaae"]["status"],
                    "health": snap["uuaae"]["health"],
                    "enabled": snap["uuaae"]["enabled"],
                    "arbitration_mode": snap["uuaae"]["arbitration_mode"],
                },
                "awi": {
                    "status": snap["awi"]["status"],
                    "health": snap["awi"]["health"],
                    "enabled": snap["awi"]["enabled"],
                    "search_execution_count": snap["awi"]["search_execution_count"],
                    "crawling_execution_count": snap["awi"]["crawling_execution_count"],
                },
            },
        }

    @router.get("/audit")
    def get_runtime_controls_audit(request: Request, limit: int = 25):
        _require_admin(request)
        store = _store()
        return {
            "request_id": _request_id(request),
            "timestamp": utc_now_iso(),
            "entries": store.recent_audit(limit=limit) if store is not None else [],
        }

    def _toggle(key: str, body: ToggleRequest, request: Request):
        actor = _require_admin(request)
        store = _store()
        if store is None:
            raise HTTPException(status_code=503, detail="Runtime control store unavailable; no change was applied.")
        rid = _request_id(request)
        try:
            change = store.set_enabled(
                key,
                body.enabled,
                actor_id=actor,
                request_id=rid,
                client_ip=resolve_client_ip(request),
                reason=body.reason,
                expected_version=body.expected_version,
            )
        except RuntimeControlError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"code": exc.code, "message": str(exc), "request_id": rid},
            ) from exc

        rt = get_runtime()
        audit_log = rt.get("audit_logger")
        if audit_log is not None and hasattr(audit_log, "record"):
            audit_log.record(
                "RUNTIME_CONTROL_UPDATED",
                "INFO",
                actor,
                f"PATCH /api/admin/runtime-controls/{'uuaae' if key == UUAAE_KEY else 'awi'}",
                "OK",
                {
                    "control_key": key,
                    "previous_enabled": change["previous_enabled"],
                    "new_enabled": change["enabled"],
                    "version": change["version"],
                    "request_id": rid,
                    "reason": body.reason,
                },
            )

        comp_obj = rt.get("arbitration_engine") if key == UUAAE_KEY else rt.get("awi")
        view = _component_view(key, comp_obj, store)
        return {
            "request_id": rid,
            "timestamp": utc_now_iso(),
            "changed": change["changed"],
            "previous_enabled": change["previous_enabled"],
            "control": view,
            "applies": "runtime",
        }

    @router.patch("/uuaae")
    def patch_uuaae(body: ToggleRequest, request: Request):
        return _toggle(UUAAE_KEY, body, request)

    @router.patch("/uuuae", include_in_schema=False)
    def patch_uuuae_alias(body: ToggleRequest, request: Request):
        return _toggle(UUAAE_KEY, body, request)

    @router.patch("/awi")
    def patch_awi(body: ToggleRequest, request: Request):
        return _toggle(AWI_KEY, body, request)

    return router
