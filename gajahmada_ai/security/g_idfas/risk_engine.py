"""
G-IDFAS Layer 3 — Explainable Threat Intelligence & Risk Scoring Engine.

Never classifies an event as malicious solely from country, ASN, or a single IP.
Produces a transparent 0..100 risk score and human-readable scoring reasons.
"""
from __future__ import annotations

from typing import List, Tuple

from gajahmada_ai.security.g_idfas.models import NormalizedSecurityEvent, SEVERITY_RANK


def score_security_event(
    event: NormalizedSecurityEvent,
    *,
    prior_hits_for_ip: int = 0,
    is_allowlisted: bool = False,
) -> Tuple[int, List[str], str]:
    """
    Compute explainable risk score (0..100), list of reasons, and recommended response action.
    """
    reasons: List[str] = []
    score = 0

    if is_allowlisted:
        return 0, ["Source IP is explicitly allowlisted (admin/monitoring/active node)."], "ALLOW"

    # 1. Base severity & attack signature weight
    sev_base = {"LOW": 15, "MEDIUM": 40, "HIGH": 65, "CRITICAL": 85}.get(event.severity, 20)
    score += sev_base
    reasons.append(f"Base severity {event.severity} (+{sev_base}) for rule {event.rule_id}")

    # 2. Known critical CVE bonus
    if event.cve_id:
        score += 10
        reasons.append(f"Known CVE signature {event.cve_id} (+10)")

    # 3. Sensitive endpoint / method targeting
    low_path = (event.request_path or "").lower()
    if any(k in low_path for k in ("/admin", "/api/v2/admin", "/wp-config.php", "/.env", "/security")):
        score += 10
        reasons.append(f"High-sensitivity target path {event.request_path} (+10)")

    # 4. Automated scanner User-Agent (corroborating signal only, never sole cause)
    low_ua = (event.user_agent or "").lower()
    if any(tool in low_ua for tool in ("curl/", "sqlmap", "nikto", "nuclei", "masscan", "python-requests")):
        score += 5
        reasons.append("Automated CLI/scanner User-Agent observed (+5)")

    # 5. Historical frequency for same IP (does not rely on ASN/country alone)
    if prior_hits_for_ip >= 3:
        freq_bonus = min(15, prior_hits_for_ip * 3)
        score += freq_bonus
        reasons.append(f"Repeated incident history from source IP ({prior_hits_for_ip} prior hits, +{freq_bonus})")

    score = max(0, min(100, score))

    # Recommended action
    if event.firewall_action == "BLOCK" and event.source == "cloudflare_waf":
        # Already blocked at edge; escalate if CRITICAL
        action = "ESCALATE" if event.severity == "CRITICAL" else "BLOCK"
        reasons.append("Event already enforced at Cloudflare edge; preserve evidence & monitor origin.")
    elif score >= 85 or SEVERITY_RANK.get(event.severity, 1) >= 4:
        action = "BLOCK"
    elif score >= 65:
        action = "RATE_LIMIT" if prior_hits_for_ip < 1 else "BLOCK"
    elif score >= 40:
        action = "CHALLENGE"
    else:
        action = "MONITOR"

    return score, reasons, action
