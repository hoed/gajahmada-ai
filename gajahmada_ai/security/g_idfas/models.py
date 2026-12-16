"""
G-IDFAS Normalized Data Models, Severity Policies, and Secret-Safe Redaction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import re
from typing import Any, Dict, List, Optional


SEVERITY_LEVELS = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
SEVERITY_RANK = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
RESPONSE_ACTIONS = ("ALLOW", "MONITOR", "CHALLENGE", "RATE_LIMIT", "BLOCK", "ESCALATE")
INCIDENT_STATUSES = ("OPEN", "ACKNOWLEDGED", "INVESTIGATING", "ESCALATED", "CLOSED")
POSTURE_STATUSES = ("PROTECTED", "DEGRADED", "UNPROTECTED", "INCIDENT ACTIVE")

_SECRET_PATTERNS = (
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]+"),
    re.compile(r"(?i)(gm_(?:live|test|node|model|service|admin|deploy|sess)_)[A-Za-z0-9._\-]+"),
    re.compile(r"(?i)(password|passwd|secret|token|api_key|apikey|cookie|authorization)\s*[:=]\s*[^\s,;\"']+"),
    re.compile(r"(?i)postgres(?:ql)?://[^\s\"']+"),
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def redact_sensitive_value(text: Optional[str], max_len: int = 240) -> str:
    """Strip credentials, tokens, cookies, and DB URLs from any security evidence or alert."""
    if not text:
        return ""
    out = str(text)
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out[:max_len]


def sanitize_metadata(data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a shallow-sanitized metadata dict free of sensitive keys and secrets."""
    if not isinstance(data, dict):
        return {}
    blocked_keys = {
        "password", "passwd", "secret", "token", "api_key", "apikey",
        "authorization", "cookie", "set-cookie", "raw_body", "credential",
    }
    clean: Dict[str, Any] = {}
    for k, v in data.items():
        lk = str(k).lower()
        if any(bk in lk for bk in blocked_keys):
            clean[str(k)] = "[REDACTED]"
        elif isinstance(v, str):
            clean[str(k)] = redact_sensitive_value(v, max_len=320)
        elif isinstance(v, (int, float, bool)) or v is None:
            clean[str(k)] = v
        elif isinstance(v, list):
            clean[str(k)] = [redact_sensitive_value(str(x), max_len=120) for x in v[:10]]
        elif isinstance(v, dict):
            clean[str(k)] = sanitize_metadata(v)
    return clean


@dataclass
class NormalizedSecurityEvent:
    """Unified G-IDFAS security event normalized across Cloudflare, HTTP, Auth, Node & DB."""

    source: str
    category: str
    rule_id: str
    severity: str
    source_ip: str = "unknown"
    asn: str = ""
    country: str = ""
    target_host: str = ""
    http_method: str = ""
    request_path: str = ""
    user_agent: str = ""
    ray_id: str = ""
    cve_id: str = ""
    firewall_action: str = "MONITOR"
    origin_status: str = "NOT_REACHED"
    risk_score: int = 0
    risk_reasons: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=utc_now_iso)
    event_fingerprint: str = ""

    def __post_init__(self) -> None:
        self.severity = (self.severity or "LOW").upper()
        if self.severity not in SEVERITY_RANK:
            self.severity = "LOW"
        self.firewall_action = (self.firewall_action or "MONITOR").upper()
        self.user_agent = redact_sensitive_value(self.user_agent, max_len=200)
        self.request_path = redact_sensitive_value(self.request_path, max_len=300)
        self.details = sanitize_metadata(self.details)
        if not self.event_fingerprint:
            raw = (
                f"{self.source}|{self.ray_id}|{self.source_ip}|{self.http_method}|"
                f"{self.request_path}|{self.rule_id}|{self.cve_id}|{self.timestamp[:16]}"
            )
            self.event_fingerprint = hashlib.sha256(raw.encode("utf-8")).hexdigest()
