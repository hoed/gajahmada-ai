"""
G-IDFAS Layer 1 — Official Cloudflare WAF API & Signed Webhook Integration.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx


class CloudflareWAFClient:
    """
    Official Cloudflare v4 API client for Security Events & IP Access Rule enforcement.
    Operates strictly with server-side `CLOUDFLARE_API_TOKEN` & `CLOUDFLARE_ZONE_ID`.
    """

    BASE_URL = "https://api.cloudflare.com/client/v4"

    def __init__(
        self,
        *,
        api_token: Optional[str] = None,
        zone_id: Optional[str] = None,
        webhook_secret: Optional[str] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self.api_token = (api_token if api_token is not None else os.environ.get("CLOUDFLARE_API_TOKEN", "")).strip()
        self.zone_id = (zone_id if zone_id is not None else os.environ.get("CLOUDFLARE_ZONE_ID", "")).strip()
        self.webhook_secret = (
            webhook_secret
            if webhook_secret is not None
            else os.environ.get("CLOUDFLARE_WEBHOOK_SECRET", "")
        ).strip()
        self._transport = transport
        self._seen_webhooks: Dict[str, float] = {}
        self._health_cache: Optional[Tuple[float, Dict[str, Any]]] = None

    @property
    def configured(self) -> bool:
        return bool(self.api_token and self.zone_id)

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }

    def verify_webhook_signature(
        self,
        raw_body: bytes,
        signature_header: Optional[str],
        timestamp_header: Optional[str] = None,
        *,
        max_skew_seconds: int = 300,
        replay_checker: Optional[Callable[[str, int], bool]] = None,
    ) -> Tuple[bool, str]:
        """Fail-closed HMAC-SHA256 webhook verification with mandatory timestamp & replay protection."""
        if not self.webhook_secret:
            return False, "WEBHOOK_SECRET_NOT_CONFIGURED"
        if not signature_header:
            return False, "MISSING_WEBHOOK_SIGNATURE"
        if not timestamp_header:
            return False, "MISSING_WEBHOOK_TIMESTAMP"

        try:
            ts = float(timestamp_header)
        except ValueError:
            return False, "INVALID_WEBHOOK_TIMESTAMP"

        now = time.time()
        if abs(now - ts) > max_skew_seconds:
            return False, "WEBHOOK_TIMESTAMP_EXPIRED"

        sig_val = signature_header.strip()
        if sig_val.lower().startswith("sha256="):
            sig_val = sig_val[7:]

        signed_payload = f"{timestamp_header}.".encode("utf-8") + raw_body
        expected = hmac.new(
            self.webhook_secret.encode("utf-8"),
            signed_payload,
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(expected, sig_val.lower()):
            return False, "INVALID_WEBHOOK_SIGNATURE"

        replay_key = f"{timestamp_header}:{sig_val.lower()}"
        if replay_checker is not None:
            if not replay_checker(replay_key, max_skew_seconds):
                return False, "WEBHOOK_REPLAY_DETECTED"
            return True, "VERIFIED"

        # Fallback in-memory replay protection when no persistent DB checker is provided
        cutoff = now - max_skew_seconds
        for k in [k for k, exp in self._seen_webhooks.items() if exp < cutoff]:
            del self._seen_webhooks[k]
        if replay_key in self._seen_webhooks:
            return False, "WEBHOOK_REPLAY_DETECTED"
        self._seen_webhooks[replay_key] = now
        return True, "OK"

    def health_check(self) -> Dict[str, Any]:
        if not self.configured:
            return {"configured": False, "healthy": False, "reason": "CLOUDFLARE_NOT_CONFIGURED"}
        now = time.time()
        if self._transport is None and self._health_cache is not None and (now - self._health_cache[0]) < 60.0:
            return dict(self._health_cache[1])
        try:
            with httpx.Client(timeout=2.5, transport=self._transport) as client:
                r = client.get(f"{self.BASE_URL}/zones/{self.zone_id}", headers=self._headers())
                if r.status_code == 200 and r.json().get("success"):
                    res = {"configured": True, "healthy": True, "zone_id": self.zone_id[:8] + "..."}
                else:
                    res = {"configured": True, "healthy": False, "reason": f"HTTP_{r.status_code}"}
        except Exception as exc:
            res = {"configured": True, "healthy": False, "reason": type(exc).__name__}
        if self._transport is None:
            self._health_cache = (now, dict(res))
        return res

    def fetch_security_events(self, *, limit: int = 50) -> Tuple[bool, List[Dict[str, Any]], str]:
        """Pull recent firewall/security events via Cloudflare GraphQL Analytics API."""
        if not self.configured:
            return False, [], "CLOUDFLARE_NOT_CONFIGURED"
        query = {
            "query": """
            query($zoneTag: string, $limit: int) {
              viewer {
                zones(filter: {zoneTag: $zoneTag}) {
                  firewallEventsAdaptive(limit: $limit, orderBy: [datetime_DESC]) {
                    rayName
                    datetime
                    action
                    clientIP
                    clientAsn
                    clientCountryName
                    clientRequestHTTPMethodName
                    clientRequestHTTPHost
                    clientRequestPath
                    userAgent
                    ruleId
                    description
                    source
                  }
                }
              }
            }
            """,
            "variables": {"zoneTag": self.zone_id, "limit": max(1, min(limit, 100))},
        }
        try:
            with httpx.Client(timeout=8.0, transport=self._transport) as client:
                r = client.post(f"{self.BASE_URL}/graphql", headers=self._headers(), json=query)
                if r.status_code != 200:
                    return False, [], f"CLOUDFLARE_HTTP_{r.status_code}"
                body = r.json()
                zones = (((body.get("data") or {}).get("viewer") or {}).get("zones") or [])
                events = (zones[0].get("firewallEventsAdaptive") or []) if zones else []
                return True, events, "OK"
        except Exception as exc:
            return False, [], f"CLOUDFLARE_ERR_{type(exc).__name__}"

    def enforce_ip_action(
        self,
        *,
        ip: str,
        mode: str = "block",
        notes: str = "G-IDFAS automated temporary protection",
    ) -> Tuple[bool, Optional[str], str]:
        """Apply an IP Access Rule (block/challenge/js_challenge) on Cloudflare Zone."""
        if not self.configured:
            return False, None, "CLOUDFLARE_NOT_CONFIGURED"
        cf_mode = {"BLOCK": "block", "CHALLENGE": "managed_challenge", "RATE_LIMIT": "managed_challenge"}.get(
            mode.upper(), "block"
        )
        payload = {
            "mode": cf_mode,
            "configuration": {"target": "ip", "value": ip},
            "notes": notes[:200],
        }
        try:
            with httpx.Client(timeout=6.0, transport=self._transport) as client:
                r = client.post(
                    f"{self.BASE_URL}/zones/{self.zone_id}/firewall/access_rules/rules",
                    headers=self._headers(),
                    json=payload,
                )
                data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
                if r.status_code in (200, 201) and data.get("success"):
                    rule_id = str((data.get("result") or {}).get("id") or "")
                    return True, rule_id, "OK"
                return False, None, f"CLOUDFLARE_RULE_HTTP_{r.status_code}"
        except Exception as exc:
            return False, None, f"CLOUDFLARE_ERR_{type(exc).__name__}"

    def remove_ip_rule(self, external_rule_id: str, *, verify_ownership: bool = True) -> Tuple[bool, str]:
        """Rollback a previously created Cloudflare IP Access Rule after verifying G-IDFAS ownership."""
        if not self.configured or not external_rule_id:
            return False, "CLOUDFLARE_NOT_CONFIGURED"
        try:
            with httpx.Client(timeout=6.0, transport=self._transport) as client:
                url = f"{self.BASE_URL}/zones/{self.zone_id}/firewall/access_rules/rules/{external_rule_id}"
                if verify_ownership:
                    chk = client.get(url, headers=self._headers())
                    if chk.status_code == 404:
                        return True, "ALREADY_ABSENT"
                    if chk.status_code != 200:
                        return False, f"CLOUDFLARE_OWNERSHIP_CHECK_HTTP_{chk.status_code}"
                    notes = str(((chk.json().get("result") or {}).get("notes") or ""))
                    if not notes.startswith("G-IDFAS"):
                        return False, "OWNERSHIP_MISMATCH_NOT_GIDFAS"
                r = client.delete(url, headers=self._headers())
                if r.status_code in (200, 404):
                    return True, "OK"
                return False, f"CLOUDFLARE_DELETE_HTTP_{r.status_code}"
        except Exception as exc:
            return False, f"CLOUDFLARE_ERR_{type(exc).__name__}"
