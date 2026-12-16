"""
G-IDFAS Orchestration Engine (DETECT -> CLASSIFY -> BLOCK -> NOTIFY -> RECORD -> INVESTIGATE -> RECOVER).
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from gajahmada_ai.security.g_idfas.cloudflare import CloudflareWAFClient
from gajahmada_ai.security.g_idfas.detection import (
    detect_api_auth_abuse,
    detect_http_request_threats,
    detect_infrastructure_anomaly,
    detect_node_scope_or_pairing_violation,
    normalize_cloudflare_event,
)
from gajahmada_ai.security.g_idfas.models import NormalizedSecurityEvent
from gajahmada_ai.security.g_idfas.notifications import NotificationDispatcher
from gajahmada_ai.security.g_idfas.risk_engine import score_security_event
from gajahmada_ai.security.g_idfas.storage import GIDFASStorage

ROLLOUT_MODES = ("DETECTION_ONLY", "ALERT_ONLY", "CONTROLLED", "FULL")


class GIDFASService:
    """Unified GajahMada Intrusion Detection, Firewall & Real-Time Security Alert System."""

    def __init__(
        self,
        *,
        db_path: str = "./knowledge_store/g_idfas.db",
        db_url: Optional[str] = None,
        cloudflare_client: Optional[CloudflareWAFClient] = None,
        mode: Optional[str] = None,
    ):
        self.storage = GIDFASStorage(db_path=db_path, db_url=db_url)
        self.cloudflare = cloudflare_client or CloudflareWAFClient()
        self.notifier = NotificationDispatcher(self.storage)
        raw_mode = (mode or os.environ.get("GAJAHMADA_GIDFAS_MODE", "ALERT_ONLY")).strip().upper()
        self.mode = raw_mode if raw_mode in ROLLOUT_MODES else "ALERT_ONLY"
        self._last_enforcement_error: Optional[str] = None
        self._detector_healthy: bool = True
        self._last_detector_error: Optional[str] = None
        self._detector_failure_count: int = 0

    def record_detector_failure(self, exc: Exception, *, path: str = "", correlation_id: str = "") -> None:
        self._detector_healthy = False
        self._last_detector_error = f"{type(exc).__name__}"
        self._detector_failure_count += 1
        try:
            self.storage.record_audit(
                actor_id="g-idfas-detector",
                action="DETECTOR_FAILURE",
                target_id=path[:120] or "/",
                reason=f"{type(exc).__name__}: {str(exc)[:140]}",
                details={"correlation_id": correlation_id, "failure_count": self._detector_failure_count},
            )
        except Exception:
            pass

    def process_event(self, event: NormalizedSecurityEvent) -> Dict[str, Any]:
        """Run full G-IDFAS pipeline on any normalized security event."""
        is_allowlisted = self.storage.is_ip_allowlisted(event.source_ip) or event.source_ip in ("127.0.0.1", "::1", "internal")
        rule = self.storage.get_rule(event.rule_id)
        if rule and not rule.get("enabled", 1):
            return {"processed": False, "reason": "RULE_DISABLED", "rule_id": event.rule_id}

        # Lookup prior hits for IP
        prior_hits = 0
        if event.source_ip and event.source_ip not in ("unknown", "internal"):
            inds = [x for x in self.storage.list_threat_indicators(limit=200) if x.get("indicator_value") == event.source_ip]
            if inds:
                prior_hits = int(inds[0].get("hit_count") or 0)

        risk_score, reasons, rec_action = score_security_event(
            event,
            prior_hits_for_ip=prior_hits,
            is_allowlisted=is_allowlisted,
        )
        event.risk_score = risk_score
        event.risk_reasons = reasons

        # Rollout policy gating
        if is_allowlisted:
            effective_action = "ALLOW"
        elif self.mode in ("DETECTION_ONLY", "ALERT_ONLY"):
            effective_action = event.firewall_action if event.source == "cloudflare_waf" else "MONITOR"
        elif self.mode == "CONTROLLED":
            threshold = int((rule or {}).get("threshold_count") or 2)
            effective_hits = max(prior_hits + 1, int(event.details.get("failure_count") or 1))
            effective_action = rec_action if (effective_hits >= threshold or event.severity == "CRITICAL") else "MONITOR"
        else:  # FULL
            effective_action = rec_action

        event.firewall_action = effective_action
        ingested = self.storage.ingest_event(event)
        if ingested.get("duplicate"):
            return {
                "processed": True,
                "duplicate": True,
                "event_id": ingested["event_id"],
                "incident_id": ingested["incident_id"],
                "risk_score": event.risk_score,
                "action": effective_action,
            }

        incident_id = ingested["incident_id"]
        fw_result: Optional[Dict[str, Any]] = None

        # Enforce via Cloudflare only when not already blocked at edge and mode allows enforcement
        should_enforce = (
            not is_allowlisted
            and self.mode in ("CONTROLLED", "FULL")
            and effective_action in ("BLOCK", "CHALLENGE", "RATE_LIMIT")
            and event.source != "cloudflare_waf"
            and event.source_ip not in ("unknown", "internal", "")
        )
        if should_enforce:
            ttl = int((rule or {}).get("block_ttl_seconds") or 900)
            if self.cloudflare.configured:
                ok, cf_rule_id, err = self.cloudflare.enforce_ip_action(
                    ip=event.source_ip,
                    mode=effective_action,
                    notes=f"G-IDFAS {incident_id}: {event.rule_id}",
                )
                if not ok:
                    self._last_enforcement_error = err
                else:
                    self._last_enforcement_error = None
                fw_result = self.storage.record_firewall_action(
                    incident_id=incident_id,
                    target_type="IP",
                    target_value=event.source_ip,
                    action_type=effective_action,
                    provider="cloudflare" if ok else "local",
                    external_rule_id=cf_rule_id,
                    reason=f"{event.rule_id} ({err})" if not ok else event.rule_id,
                    status="ACTIVE" if ok else "FAILED",
                    ttl_seconds=ttl,
                )
            else:
                fw_result = self.storage.record_firewall_action(
                    incident_id=incident_id,
                    target_type="IP",
                    target_value=event.source_ip,
                    action_type=effective_action,
                    provider="local",
                    reason=event.rule_id,
                    status="ACTIVE",
                    ttl_seconds=ttl,
                )

        # Notification dispatch (skip in DETECTION_ONLY)
        if self.mode == "DETECTION_ONLY":
            notif_result = {"dispatched": False, "reason": "DETECTION_ONLY_MODE", "channels": {}}
        else:
            notif_result = self.notifier.dispatch(event, incident_id=incident_id)

        return {
            "processed": True,
            "duplicate": False,
            "event_id": ingested["event_id"],
            "incident_id": incident_id,
            "severity": event.severity,
            "risk_score": event.risk_score,
            "risk_reasons": event.risk_reasons,
            "action": effective_action,
            "firewall": fw_result,
            "notifications": notif_result,
        }

    def inspect_http_request(
        self,
        *,
        method: str,
        path: str,
        query: str = "",
        headers: Optional[Dict[str, str]] = None,
        body_snippet: str = "",
        source_ip: str = "unknown",
        target_host: str = "",
    ) -> Optional[Dict[str, Any]]:
        ev = detect_http_request_threats(
            method=method,
            path=path,
            query=query,
            headers=headers,
            body_snippet=body_snippet,
            source_ip=source_ip,
            target_host=target_host,
        )
        if ev is None:
            return None
        return self.process_event(ev)

    def ingest_cloudflare_events(self, raw_events: List[Dict[str, Any]]) -> Dict[str, Any]:
        results = []
        for raw in raw_events:
            ev = normalize_cloudflare_event(raw)
            results.append(self.process_event(ev))
        return {
            "total": len(results),
            "new": sum(1 for r in results if not r.get("duplicate")),
            "duplicates": sum(1 for r in results if r.get("duplicate")),
            "results": results,
        }

    def sync_cloudflare_events(self, *, limit: int = 50) -> Dict[str, Any]:
        ok, events, err = self.cloudflare.fetch_security_events(limit=limit)
        if not ok:
            return {"ok": False, "error": err, "total": 0}
        summary = self.ingest_cloudflare_events(events)
        summary["ok"] = True
        return summary

    def rollback_firewall_action(self, action_id: str, *, actor_id: str, reason: str) -> Optional[Dict[str, Any]]:
        action = self.storage.rollback_firewall_action(action_id, actor_id=actor_id, reason=reason)
        if action and action.get("provider") == "cloudflare" and action.get("external_rule_id"):
            ok, err = self.cloudflare.remove_ip_rule(str(action["external_rule_id"]), verify_ownership=True)
            if not ok:
                self._last_enforcement_error = err
                return self.storage.mark_firewall_action_status(
                    action_id, status="FAILED", actor_id=actor_id, reason=err, increment_retry=True
                )
        return action

    def cleanup_expired_firewall_actions(self, *, actor_id: str = "g-idfas-expiry") -> Dict[str, Any]:
        """Remove expired temporary firewall rules from Cloudflare & mark DB EXPIRED."""
        expired = self.storage.list_expired_firewall_actions()
        cleaned = 0
        failed = 0
        for act in expired:
            aid = act["action_id"]
            self.storage.mark_firewall_action_status(aid, status="ROLLBACK_PENDING", actor_id=actor_id, reason="ttl_expired")
            if act.get("provider") == "cloudflare" and act.get("external_rule_id"):
                ok, err = self.cloudflare.remove_ip_rule(str(act["external_rule_id"]), verify_ownership=True)
                if not ok:
                    failed += 1
                    self._last_enforcement_error = err
                    self.storage.mark_firewall_action_status(
                        aid, status="FAILED", actor_id=actor_id, reason=err, increment_retry=True
                    )
                    continue
            cleaned += 1
            self.storage.mark_firewall_action_status(aid, status="EXPIRED", actor_id=actor_id, reason="ttl_expired_cleaned")
        return {"checked": len(expired), "expired_cleaned": cleaned, "failed": failed}

    def get_health_status(self) -> Dict[str, Any]:
        """Truthful G-IDFAS security posture across DB, Cloudflare, Notifications, Detection & Enforcement."""
        db_h = self.storage.health()
        cf_h = self.cloudflare.health_check() if self.cloudflare.configured else {"configured": False, "healthy": False}
        notif_h = self.notifier.channel_status()
        overview = self.storage.get_overview() if db_h["healthy"] else {
            "total_threats": 0,
            "blocked_attempts": 0,
            "critical_incidents": 0,
            "high_risk_events": 0,
            "active_alerts": 0,
            "suspicious_ips": 0,
        }

        if not db_h["healthy"]:
            posture = "UNPROTECTED"
        elif not self._detector_healthy:
            posture = "DEGRADED"
        elif overview.get("critical_incidents", 0) > 0:
            posture = "INCIDENT ACTIVE"
        elif self._last_enforcement_error or (cf_h.get("configured") and not cf_h.get("healthy")):
            posture = "DEGRADED"
        else:
            posture = "PROTECTED"

        return {
            "security_posture": posture,
            "mode": self.mode,
            "components": {
                "detection_engine": {
                    "healthy": self._detector_healthy,
                    "mode": self.mode,
                    "last_error": self._last_detector_error,
                    "failure_count": self._detector_failure_count,
                },
                "database": db_h,
                "cloudflare_integration": cf_h,
                "notification_service": notif_h,
                "firewall_enforcement": {
                    "healthy": self._last_enforcement_error is None,
                    "last_error": self._last_enforcement_error,
                },
            },
            "overview": overview,
        }


__all__ = [
    "GIDFASService",
    "detect_api_auth_abuse",
    "detect_http_request_threats",
    "detect_infrastructure_anomaly",
    "detect_node_scope_or_pairing_violation",
]
