"""
G-IDFAS Real-Time Notification Dispatcher (Telegram, Email, Discord, Admin Dashboard).

Features:
- Independent enable/disable per channel
- Zero credential/token/cookie leakage in alert messages
- Deduplication, bounded retry, and dead-letter persistence in `notification_logs`
"""
from __future__ import annotations

from email.message import EmailMessage
import os
import smtplib
from typing import Any, Dict, List, Optional, Tuple

import httpx

from gajahmada_ai.security.g_idfas.models import NormalizedSecurityEvent, redact_sensitive_value
from gajahmada_ai.security.g_idfas.storage import GIDFASStorage


def format_security_alert(
    event: NormalizedSecurityEvent,
    *,
    incident_id: str,
    investigation_status: str = "OPEN",
) -> str:
    """Format the canonical GAJAHMADA SECURITY ALERT message with zero secrets."""
    lines = [
        "GAJAHMADA SECURITY ALERT",
        f"- Incident ID: {incident_id}",
        f"- Severity: {event.severity}",
        f"- Attack Category: {event.category}",
        f"- Source IP: {event.source_ip}",
        f"- ASN: {event.asn or 'N/A'}",
        f"- Country: {event.country or 'N/A'}",
        f"- Target Host: {event.target_host or 'N/A'}",
        f"- HTTP Method: {event.http_method or 'N/A'}",
        f"- Request Path: {redact_sensitive_value(event.request_path, 160) or '/'}",
        f"- Detection Rule: {event.rule_id}",
        f"- CVE ID: {event.cve_id or 'N/A'}",
        f"- Firewall Action: {event.firewall_action}",
        f"- Event Source: {event.source}",
        f"- Timestamp: {event.timestamp}",
        f"- Cloudflare Ray ID: {event.ray_id or 'N/A'}",
        f"- Origin Status: {event.origin_status}",
        f"- Investigation Status: {investigation_status}",
    ]
    return "\n".join(lines)


class NotificationDispatcher:
    """Multi-channel real-time security alert dispatcher."""

    def __init__(
        self,
        storage: GIDFASStorage,
        *,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self.storage = storage
        self._transport = transport
        self.channel_overrides: Dict[str, bool] = {}

    def set_channel_enabled(self, channel: str, enabled: bool) -> None:
        self.channel_overrides[channel.lower().strip()] = bool(enabled)

    def channel_status(self) -> Dict[str, Dict[str, Any]]:
        tg_ok = bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() and os.environ.get("TELEGRAM_CHAT_ID", "").strip())
        em_ok = bool(os.environ.get("SMTP_HOST", "").strip() and os.environ.get("ALERT_EMAIL_TO", "").strip())
        dc_ok = bool(os.environ.get("DISCORD_WEBHOOK_URL", "").strip())
        return {
            "dashboard": {"configured": True, "enabled": self.channel_overrides.get("dashboard", True)},
            "telegram": {"configured": tg_ok, "enabled": self.channel_overrides.get("telegram", tg_ok)},
            "email": {"configured": em_ok, "enabled": self.channel_overrides.get("email", em_ok)},
            "discord": {"configured": dc_ok, "enabled": self.channel_overrides.get("discord", dc_ok)},
        }

    def _send_telegram(self, text: str) -> Tuple[bool, Optional[str]]:
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        if not token or not chat_id:
            return False, "TELEGRAM_NOT_CONFIGURED"
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        with httpx.Client(timeout=5.0, transport=self._transport) as client:
            r = client.post(url, json={"chat_id": chat_id, "text": text})
            if r.status_code == 200:
                return True, None
            return False, f"TELEGRAM_HTTP_{r.status_code}"

    def _send_discord(self, text: str) -> Tuple[bool, Optional[str]]:
        webhook_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
        if not webhook_url:
            return False, "DISCORD_NOT_CONFIGURED"
        with httpx.Client(timeout=5.0, transport=self._transport) as client:
            r = client.post(webhook_url, json={"content": f"```\n{text[:1900]}\n```"})
            if r.status_code in (200, 204):
                return True, None
            return False, f"DISCORD_HTTP_{r.status_code}"

    def _send_email(self, subject: str, text: str) -> Tuple[bool, Optional[str]]:
        host = os.environ.get("SMTP_HOST", "").strip()
        to_addr = os.environ.get("ALERT_EMAIL_TO", "").strip()
        if not host or not to_addr:
            return False, "EMAIL_NOT_CONFIGURED"
        port = int(os.environ.get("SMTP_PORT", "587").strip() or "587")
        user = os.environ.get("SMTP_USER", "").strip()
        pwd = os.environ.get("SMTP_PASSWORD", "").strip()
        from_addr = os.environ.get("ALERT_EMAIL_FROM", user or "security@gajahmada.web.id").strip()

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = from_addr
        msg["To"] = to_addr
        msg.set_content(text)
        with smtplib.SMTP(host, port, timeout=5.0) as smtp:
            if port == 587:
                smtp.starttls()
            if user and pwd:
                smtp.login(user, pwd)
            smtp.send_message(msg)
        return True, None

    def dispatch(
        self,
        event: NormalizedSecurityEvent,
        *,
        incident_id: str,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        """Dispatch alert to enabled channels with deduplication & dead-letter fallback."""
        if event.severity not in ("CRITICAL", "HIGH"):
            return {"dispatched": False, "reason": "BELOW_ALERT_THRESHOLD", "channels": {}}

        alert_text = format_security_alert(event, incident_id=incident_id)
        dedup_key = f"{incident_id}:{event.rule_id}:{event.severity}"
        status_map = self.channel_status()
        results: Dict[str, str] = {}

        # Always record dashboard alert
        if status_map["dashboard"]["enabled"]:
            if not self.storage.is_notification_deduped(dedup_key, "dashboard", cooldown_seconds=120):
                self.storage.log_notification(
                    incident_id=incident_id,
                    dedup_key=dedup_key,
                    channel="dashboard",
                    severity=event.severity,
                    status="SENT",
                    attempts=1,
                    error_message=None,
                    payload={"incident_id": incident_id, "rule_id": event.rule_id},
                )
                results["dashboard"] = "SENT"
            else:
                results["dashboard"] = "DEDUP_SKIPPED"

        for chan in ("telegram", "email", "discord"):
            cfg = status_map[chan]
            if not cfg["enabled"] or not cfg["configured"]:
                results[chan] = "DISABLED"
                continue
            if self.storage.is_notification_deduped(dedup_key, chan, cooldown_seconds=300):
                results[chan] = "DEDUP_SKIPPED"
                continue

            ok = False
            err: Optional[str] = None
            attempts = 0
            for attempt in range(1, max_retries + 1):
                attempts = attempt
                try:
                    if chan == "telegram":
                        ok, err = self._send_telegram(alert_text)
                    elif chan == "discord":
                        ok, err = self._send_discord(alert_text)
                    else:
                        ok, err = self._send_email(f"[G-IDFAS {event.severity}] {event.category}", alert_text)
                    if ok:
                        break
                except Exception as exc:
                    err = type(exc).__name__

            final_status = "SENT" if ok else "DEAD_LETTER"
            self.storage.log_notification(
                incident_id=incident_id,
                dedup_key=dedup_key,
                channel=chan,
                severity=event.severity,
                status=final_status,
                attempts=attempts,
                error_message=err,
                payload={"incident_id": incident_id, "severity": event.severity, "category": event.category},
            )
            results[chan] = final_status

        return {"dispatched": True, "channels": results}
