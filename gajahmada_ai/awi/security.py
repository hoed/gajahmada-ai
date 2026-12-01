"""
Module D — AWI Crawler & Content Security (`security.py`).

Hardens `gajahmada_ai.security.ssrf` for open-web crawling:
- Hop-by-hop redirect SSRF validation (`follow_redirects=False` loop, max redirects)
- Blocks localhost, *.localhost, *.local, *.internal, private CIDRs, NAT64 (64:ff9b::/96), and cloud IMDS
- DNS resolution validation on every hop
- Domain allow/deny policy, MIME type validation, streaming max response size, timeout, rate limiting
- `robots.txt` compliance
- Untrusted-data HTML/prompt-injection sanitization
"""
from __future__ import annotations

import ipaddress
import re
import socket
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx

from gajahmada_ai.security.ssrf import BLOCKED_HOSTNAMES, BLOCKED_PORTS, _check_ip_address

_NAT64_NET = ipaddress.ip_network("64:ff9b::/96")
_ALLOWED_WEB_PORTS = {80, 443}
_ALLOWED_MIME_PREFIXES = ("text/html", "application/xhtml+xml", "text/plain", "application/json")
_DEFAULT_USER_AGENT = "GajahMadaAWI/2.8 (+https://github.com/hoed/gajahmada-ai)"

_PROMPT_INJECTION_PATTERNS = [
    re.compile(r"(?i)\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|prompts?|rules?)\b"),
    re.compile(r"(?i)\b(you\s+are\s+now|act\s+as|system\s+override|developer\s+mode|jailbreak)\b"),
    re.compile(r"(?i)<\s*/?\s*(system|assistant|instruction|tool_call|function_call)\b[^>]*>"),
]


class AWISecurityError(PermissionError):
    """Raised when a URL, redirect, IP, MIME type, size, or policy violates AWI security."""


def validate_web_url(
    url: str,
    *,
    allowed_domains: Optional[Set[str]] = None,
    denied_domains: Optional[Set[str]] = None,
    allowed_ports: Optional[Set[int]] = None,
    resolve_dns: bool = True,
) -> Tuple[bool, str, str]:
    """
    Validate an external web URL against SSRF, private IPs, IMDS, NAT64, ports, and domain policy.
    Returns `(ok, reason, normalized_url)`.
    """
    if not url or not isinstance(url, str):
        return False, "EMPTY_OR_INVALID_URL", ""
    clean = url.strip()
    if len(clean) > 2048:
        return False, "URL_TOO_LONG", ""

    parsed = urlparse(clean)
    if parsed.scheme.lower() not in ("http", "https"):
        return False, f"DISALLOWED_SCHEME:{parsed.scheme}", ""
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return False, "MISSING_HOSTNAME", ""
    if parsed.username or parsed.password:
        return False, "CREDENTIALS_IN_URL_BLOCKED", ""

    if (
        hostname in BLOCKED_HOSTNAMES
        or hostname in ("localhost", "localhost.localdomain", "ip6-localhost")
        or hostname.endswith(".internal")
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
    ):
        return False, f"BLOCKED_HOSTNAME:{hostname}", ""

    if denied_domains and any(hostname == d or hostname.endswith("." + d) for d in denied_domains):
        return False, f"DOMAIN_DENIED:{hostname}", ""
    if allowed_domains and not any(hostname == d or hostname.endswith("." + d) for d in allowed_domains):
        return False, f"DOMAIN_NOT_IN_ALLOWLIST:{hostname}", ""

    try:
        port = parsed.port
    except ValueError:
        return False, "INVALID_PORT", ""
    eff_ports = allowed_ports if allowed_ports is not None else _ALLOWED_WEB_PORTS
    if port is not None:
        if port in BLOCKED_PORTS or port not in eff_ports:
            return False, f"DISALLOWED_PORT:{port}", ""

    def _is_global_safe_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> Tuple[bool, str]:
        if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj in _NAT64_NET:
            return False, "NAT64_IP_BLOCKED"
        return _check_ip_address(ip_obj, allow_local=False)

    try:
        ip_lit = ipaddress.ip_address(hostname)
        ok_ip, err_ip = _is_global_safe_ip(ip_lit)
        if not ok_ip:
            return False, err_ip, ""
    except ValueError:
        if resolve_dns:
            try:
                infos = socket.getaddrinfo(hostname, port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
            except OSError:
                return False, f"DNS_RESOLUTION_FAILED:{hostname}", ""
            if not infos:
                return False, f"DNS_NO_RECORDS:{hostname}", ""
            for info in infos:
                raw_ip = info[4][0].split("%")[0]
                try:
                    ip_obj = ipaddress.ip_address(raw_ip)
                except ValueError:
                    return False, "INVALID_RESOLVED_IP", ""
                ok_ip, err_ip = _is_global_safe_ip(ip_obj)
                if not ok_ip:
                    return False, err_ip, ""

    return True, "OK", clean


class DomainRateLimiter:
    """Thread-safe per-domain rate limiter."""

    def __init__(self, min_interval_seconds: float = 0.25):
        self.min_interval = max(0.0, float(min_interval_seconds))
        self._lock = threading.Lock()
        self._last_seen: Dict[str, float] = {}

    def acquire(self, domain: str) -> None:
        if self.min_interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            prev = self._last_seen.get(domain, 0.0)
            wait = self.min_interval - (now - prev)
            if wait > 0:
                time.sleep(min(wait, 2.0))
            self._last_seen[domain] = time.monotonic()


def sanitize_web_text(text: str) -> str:
    """Neutralize prompt-injection attempts and strip dangerous control markup from web text."""
    if not text:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    for pat in _PROMPT_INJECTION_PATTERNS:
        cleaned = pat.sub("[UNTRUSTED_WEB_TEXT_FILTERED]", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


class RobotsPolicyChecker:
    """Caches and evaluates `robots.txt` per origin without bypassing access controls."""

    def __init__(self, timeout: float = 3.0):
        self.timeout = timeout
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[float, Optional[RobotFileParser]]] = {}

    def is_allowed(self, url: str, user_agent: str = _DEFAULT_USER_AGENT) -> bool:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        now = time.time()
        with self._lock:
            cached = self._cache.get(origin)
            if cached and (now - cached[0]) < 3600.0:
                rp = cached[1]
                return True if rp is None else rp.can_fetch(user_agent, url)

        robots_url = f"{origin}/robots.txt"
        ok_u, _, _ = validate_web_url(robots_url, resolve_dns=True)
        if not ok_u:
            return False

        rp_new: Optional[RobotFileParser] = None
        try:
            with httpx.Client(timeout=self.timeout, follow_redirects=False, headers={"User-Agent": user_agent}) as client:
                resp = client.get(robots_url)
                if resp.status_code == 200 and "text" in resp.headers.get("content-type", "text/plain").lower():
                    rp_new = RobotFileParser()
                    rp_new.parse(resp.text.splitlines()[:500])
        except Exception:
            rp_new = None

        with self._lock:
            self._cache[origin] = (now, rp_new)
        return True if rp_new is None else rp_new.can_fetch(user_agent, url)


def safe_http_get(
    url: str,
    *,
    timeout: float = 6.0,
    max_redirects: int = 4,
    max_bytes: int = 512 * 1024,
    allowed_domains: Optional[Set[str]] = None,
    denied_domains: Optional[Set[str]] = None,
    allowed_mime_prefixes: Tuple[str, ...] = _ALLOWED_MIME_PREFIXES,
    user_agent: str = _DEFAULT_USER_AGENT,
    rate_limiter: Optional[DomainRateLimiter] = None,
    robots_checker: Optional[RobotsPolicyChecker] = None,
    transport: Optional[httpx.BaseTransport] = None,
    resolve_dns: bool = True,
) -> Dict[str, Any]:
    """
    Perform an SSRF-safe HTTP GET with hop-by-hop redirect validation,
    MIME validation, streaming byte limit, and optional robots.txt compliance.
    """
    current_url = url
    visited: Set[str] = set()

    with httpx.Client(
        timeout=timeout,
        follow_redirects=False,
        headers={"User-Agent": user_agent},
        transport=transport,
    ) as client:
        for hop in range(max_redirects + 1):
            ok, reason, norm_url = validate_web_url(
                current_url,
                allowed_domains=allowed_domains,
                denied_domains=denied_domains,
                resolve_dns=resolve_dns,
            )
            if not ok:
                raise AWISecurityError(f"SSRF_OR_POLICY_BLOCKED:{reason}")
            if norm_url in visited:
                raise AWISecurityError("REDIRECT_LOOP_DETECTED")
            visited.add(norm_url)

            if robots_checker is not None and not robots_checker.is_allowed(norm_url, user_agent=user_agent):
                raise AWISecurityError(f"ROBOTS_DISALLOWED:{norm_url}")

            dom = (urlparse(norm_url).hostname or "").lower()
            if rate_limiter is not None:
                rate_limiter.acquire(dom)

            with client.stream("GET", norm_url) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("location", "").strip()
                    if not loc:
                        raise AWISecurityError("EMPTY_REDIRECT_LOCATION")
                    if hop >= max_redirects:
                        raise AWISecurityError("MAX_REDIRECTS_EXCEEDED")
                    current_url = urljoin(norm_url, loc)
                    continue

                if resp.status_code >= 400:
                    raise AWISecurityError(f"HTTP_ERROR:{resp.status_code}")

                ctype = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
                if ctype and not any(ctype.startswith(p) for p in allowed_mime_prefixes):
                    raise AWISecurityError(f"DISALLOWED_MIME_TYPE:{ctype}")

                buf = bytearray()
                for chunk in resp.iter_bytes(chunk_size=16384):
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        break
                raw_bytes = bytes(buf[:max_bytes])
                encoding = resp.encoding or "utf-8"
                return {
                    "url": url,
                    "final_url": norm_url,
                    "status_code": resp.status_code,
                    "content_type": ctype or "text/html",
                    "bytes_read": len(raw_bytes),
                    "truncated": len(buf) > max_bytes,
                    "text": raw_bytes.decode(encoding, errors="replace"),
                }

    raise AWISecurityError("MAX_REDIRECTS_EXCEEDED")
