"""
G-IDFAS Threat Detection Modules (Web, API, Node/Mesh, Infrastructure, Cloudflare Normalizer).
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Set
from urllib.parse import unquote

from gajahmada_ai.security.g_idfas.models import NormalizedSecurityEvent, utc_now_iso

# ── Web Attack Signatures ─────────────────────────────────────────────────────
_SQLI_PATTERNS = (
    re.compile(r"(?i)(?:\bunion\b\s+\bselect\b|\bor\b\s+1\s*=\s*1|\band\b\s+1\s*=\s*1)"),
    re.compile(r"(?i)(?:sleep\s*\(\s*\d+\s*\)|benchmark\s*\(|waitfor\s+delay|pg_sleep\s*\()"),
    re.compile(r"(?i)(?:information_schema|;\s*drop\s+table|'\s*or\s*'1'\s*=\s*'1)"),
)
_XSS_PATTERNS = (
    re.compile(r"(?i)(?:<script\b|javascript:|onerror\s*=|onload\s*=|<iframe\b)"),
)
_TRAVERSAL_LFI_PATTERNS = (
    re.compile(r"(?i)(?:\.\./|\.\.\\|%2e%2e%2f|%2e%2e/|\.\.%2f|/etc/passwd|/proc/self/environ|php://filter)"),
)
_CMD_INJ_PATTERNS = (
    re.compile(r"(?i)(?:;\s*(?:cat|id|whoami|curl|wget|bash|sh)\b|\$\([^\)]+\)|`[^`]+`)"),
)
_SENSITIVE_PROBE_PATHS = (
    "/wp-config.php",
    "/wp-login.php",
    "/xmlrpc.php",
    "/.env",
    "/.git/config",
    "/.git/head",
    "/config.php",
    "/phpinfo.php",
    "/server-status",
    "/actuator/env",
)

NODE_ONLY_SCOPES: Set[str] = {"node:inference", "node:heartbeat", "node:communication", "node:communicate"}
MODEL_ONLY_SCOPES: Set[str] = {"model:inference", "model:stream", "model:metadata:read"}


_RSC_PAYLOAD_PATTERNS = (
    re.compile(r"(?i)(?:\$ACTION_ID_|react-server-dom|__proto__|constructor\.constructor|child_process)"),
)


def detect_http_request_threats(
    *,
    method: str,
    path: str,
    query: str = "",
    headers: Optional[Dict[str, str]] = None,
    body_snippet: str = "",
    source_ip: str = "unknown",
    target_host: str = "",
    asn: str = "",
    country: str = "",
    ray_id: str = "",
) -> Optional[NormalizedSecurityEvent]:
    """Inspect an HTTP request for Web Attack signatures without touching raw secrets."""
    m = (method or "GET").upper().strip()
    raw_path = unquote(path or "/")
    low_path = raw_path.lower()
    decoded_query = unquote(query or "")
    combined = f"{raw_path}?{decoded_query}" if decoded_query else raw_path
    hdrs = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
    ua = hdrs.get("user-agent", "")

    # 1. React Server Components RCE (CVE-2025-55182) — requires verifiable RSC/Next.js indicators
    rsc_headers = bool(
        hdrs.get("next-action")
        or hdrs.get("rsc")
        or hdrs.get("next-router-state-tree")
        or "text/x-component" in hdrs.get("accept", "").lower()
        or "text/x-component" in hdrs.get("content-type", "").lower()
    )
    rsc_payload = bool(
        body_snippet and any(p.search(body_snippet) for p in _RSC_PAYLOAD_PATTERNS)
    ) or any(p.search(decoded_query) for p in _RSC_PAYLOAD_PATTERNS)

    if rsc_headers or rsc_payload:
        return NormalizedSecurityEvent(
            source="origin_http",
            category="WEB_RCE",
            rule_id="WEB_RSC_RCE_CVE_2025_55182",
            severity="CRITICAL",
            cve_id="CVE-2025-55182",
            source_ip=source_ip,
            asn=asn,
            country=country,
            target_host=target_host,
            http_method=m,
            request_path=raw_path,
            user_agent=ua,
            ray_id=ray_id,
            origin_status="REJECTED_405_NON_REACT_ORIGIN" if (m == "POST" and low_path == "/") else "DETECTED",
            details={
                "rsc_header_present": rsc_headers,
                "rsc_payload_present": rsc_payload,
                "confidence": "HIGH" if (rsc_headers and rsc_payload) else "MEDIUM",
                "classification_reason": "Verifiable RSC/Next-Action header or RSC RCE payload indicator detected.",
                "react_present": False,
            },
        )

    # 2. Sensitive configuration / WordPress probing
    if any(low_path == p or low_path.startswith(p) for p in _SENSITIVE_PROBE_PATHS):
        return NormalizedSecurityEvent(
            source="origin_http",
            category="SENSITIVE_FILE_PROBING",
            rule_id="WEB_SENSITIVE_FILE_PROBE",
            severity="HIGH",
            source_ip=source_ip,
            asn=asn,
            country=country,
            target_host=target_host,
            http_method=m,
            request_path=raw_path,
            user_agent=ua,
            ray_id=ray_id,
            origin_status="REJECTED_404_NOT_FOUND",
        )

    # 3. Path Traversal / LFI
    if any(p.search(combined) for p in _TRAVERSAL_LFI_PATTERNS):
        return NormalizedSecurityEvent(
            source="origin_http",
            category="PATH_TRAVERSAL",
            rule_id="WEB_PATH_TRAVERSAL",
            severity="HIGH",
            source_ip=source_ip,
            asn=asn,
            country=country,
            target_host=target_host,
            http_method=m,
            request_path=raw_path,
            user_agent=ua,
            ray_id=ray_id,
            origin_status="BLOCKED_BY_GIDFAS",
        )

    # 4. SQL Injection
    if any(p.search(combined) for p in _SQLI_PATTERNS):
        return NormalizedSecurityEvent(
            source="origin_http",
            category="SQL_INJECTION",
            rule_id="WEB_SQLI_ATTEMPT",
            severity="HIGH",
            source_ip=source_ip,
            asn=asn,
            country=country,
            target_host=target_host,
            http_method=m,
            request_path=raw_path,
            user_agent=ua,
            ray_id=ray_id,
            origin_status="BLOCKED_BY_GIDFAS",
        )

    # 5. Command Injection / XSS
    if any(p.search(combined) for p in _CMD_INJ_PATTERNS):
        return NormalizedSecurityEvent(
            source="origin_http",
            category="COMMAND_INJECTION",
            rule_id="WEB_CMD_INJECTION",
            severity="CRITICAL",
            source_ip=source_ip,
            asn=asn,
            country=country,
            target_host=target_host,
            http_method=m,
            request_path=raw_path,
            user_agent=ua,
            ray_id=ray_id,
            origin_status="BLOCKED_BY_GIDFAS",
        )

    if any(p.search(combined) for p in _XSS_PATTERNS):
        return NormalizedSecurityEvent(
            source="origin_http",
            category="XSS_ATTEMPT",
            rule_id="WEB_XSS_SIGNATURE",
            severity="MEDIUM",
            source_ip=source_ip,
            asn=asn,
            country=country,
            target_host=target_host,
            http_method=m,
            request_path=raw_path,
            user_agent=ua,
            ray_id=ray_id,
            origin_status="DETECTED",
        )

    return None


def detect_api_auth_abuse(
    *,
    event_type: str,
    source_ip: str,
    path: str,
    method: str = "POST",
    actor_hint: str = "",
    failure_count: int = 1,
) -> NormalizedSecurityEvent:
    """Create normalized API protection event (brute force, invalid API key, scope escalation)."""
    sev = "HIGH" if failure_count >= 3 or event_type in ("SCOPE_ESCALATION", "CREDENTIAL_STUFFING") else "MEDIUM"
    return NormalizedSecurityEvent(
        source="api_gateway",
        category="API_AUTH_ABUSE",
        rule_id="API_BRUTE_FORCE_AUTH",
        severity=sev,
        source_ip=source_ip,
        http_method=method,
        request_path=path,
        origin_status="REJECTED_401_403",
        details={"event_type": event_type, "actor": actor_hint, "failure_count": failure_count},
    )


def detect_node_scope_or_pairing_violation(
    *,
    violation_type: str,
    source_ip: str,
    node_id: str = "",
    presented_scopes: Optional[Iterable[str]] = None,
    required_scope: str = "",
    path: str = "/api/v2/nodes",
) -> NormalizedSecurityEvent:
    """
    Detect unauthorized node enrollment, invalid pairing, credential reuse, or scope mixing.
    Strictly distinguishes `model:inference` from `node:inference`, `node:heartbeat`, `node:communication`.
    """
    scopes = {str(s).strip() for s in (presented_scopes or []) if str(s).strip()}
    scope_mismatch = bool(
        (required_scope in NODE_ONLY_SCOPES and scopes.intersection(MODEL_ONLY_SCOPES) and required_scope not in scopes)
        or (required_scope in MODEL_ONLY_SCOPES and scopes.intersection(NODE_ONLY_SCOPES) and required_scope not in scopes)
    )
    return NormalizedSecurityEvent(
        source="node_mesh",
        category="NODE_MESH_PROTECTION",
        rule_id="NODE_INVALID_PAIRING_OR_SCOPE",
        severity="HIGH",
        source_ip=source_ip,
        http_method="POST",
        request_path=path,
        origin_status="REJECTED_403",
        details={
            "violation_type": violation_type,
            "node_id": node_id,
            "required_scope": required_scope,
            "scope_mismatch_model_vs_node": scope_mismatch,
        },
    )


def detect_infrastructure_anomaly(
    *,
    anomaly_type: str,
    component: str,
    message: str,
    severity: str = "HIGH",
) -> NormalizedSecurityEvent:
    """Create normalized infrastructure protection event (DB deadlock, auth failure, schema conflict)."""
    return NormalizedSecurityEvent(
        source="infrastructure",
        category="INFRASTRUCTURE_PROTECTION",
        rule_id="INFRA_DB_ANOMALY",
        severity=severity,
        source_ip="internal",
        request_path=f"/{component}",
        origin_status=anomaly_type,
        details={"anomaly_type": anomaly_type, "component": component, "summary": message},
    )


def normalize_cloudflare_event(raw: Dict[str, Any]) -> NormalizedSecurityEvent:
    """Normalize a Cloudflare Security Events / WAF webhook payload into G-IDFAS format."""
    rule_desc = str(raw.get("rule") or raw.get("description") or raw.get("detection") or "Cloudflare WAF Event")
    cve_match = re.search(r"(CVE-\d{4}-\d{4,7})", rule_desc, flags=re.IGNORECASE)
    cve_id = str(raw.get("cve_id") or (cve_match.group(1).upper() if cve_match else ""))

    action = str(raw.get("action") or raw.get("firewall_action") or "BLOCK").upper()
    path = str(raw.get("clientRequestPath") or raw.get("request_path") or raw.get("path") or "/")
    method = str(raw.get("clientRequestHTTPMethodName") or raw.get("http_method") or raw.get("method") or "GET").upper()
    ip = str(raw.get("clientIP") or raw.get("source_ip") or raw.get("ip") or "unknown")
    asn = str(raw.get("clientAsn") or raw.get("asn") or "")
    country = str(raw.get("clientCountryName") or raw.get("country") or "")
    host = str(raw.get("clientRequestHTTPHost") or raw.get("target_host") or raw.get("host") or "")
    ua = str(raw.get("userAgent") or raw.get("user_agent") or "")
    ray_id = str(raw.get("rayName") or raw.get("ray_id") or "")
    ts = str(raw.get("datetime") or raw.get("timestamp") or utc_now_iso())

    low_rule = rule_desc.lower()
    if cve_id == "CVE-2025-55182" or "react - rce" in low_rule or "rce" in low_rule:
        category = "WEB_RCE"
        rule_id = "WEB_RSC_RCE_CVE_2025_55182" if "react" in low_rule or cve_id == "CVE-2025-55182" else "WEB_RCE_SIGNATURE"
        severity = "CRITICAL"
    elif "wp-config" in path.lower() or "wordpress" in low_rule or "file inclusion" in low_rule:
        category = "SENSITIVE_FILE_PROBING"
        rule_id = "WEB_SENSITIVE_FILE_PROBE"
        severity = "HIGH"
    elif "sql" in low_rule:
        category = "SQL_INJECTION"
        rule_id = "WEB_SQLI_ATTEMPT"
        severity = "HIGH"
    else:
        category = "WAF_SECURITY_EVENT"
        rule_id = str(raw.get("ruleId") or raw.get("rule_id") or "CF_WAF_MANAGED")
        severity = str(raw.get("severity") or ("HIGH" if action == "BLOCK" else "MEDIUM")).upper()

    origin_status = "BLOCKED_AT_EDGE" if action in ("BLOCK", "MANAGED_CHALLENGE", "JS_CHALLENGE") else "ALLOWED_OR_LOGGED"
    return NormalizedSecurityEvent(
        source="cloudflare_waf",
        category=category,
        rule_id=rule_id,
        severity=severity,
        cve_id=cve_id,
        source_ip=ip,
        asn=asn,
        country=country,
        target_host=host,
        http_method=method,
        request_path=path,
        user_agent=ua,
        ray_id=ray_id,
        firewall_action=action,
        origin_status=origin_status,
        timestamp=ts,
        details={"cf_rule": rule_desc, "cf_source": raw.get("source") or "waf"},
    )
