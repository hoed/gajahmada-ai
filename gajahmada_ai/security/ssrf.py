import ipaddress
import socket
from typing import Optional, Set, Tuple
from urllib.parse import urlparse

BLOCKED_PORTS: Set[int] = {
    21, 22, 23, 25, 53, 110, 111, 135, 139, 143, 389, 445,
    1433, 1521, 2049, 2375, 2379, 3306, 3389, 5432, 5984,
    6379, 7000, 7001, 8500, 9042, 9200, 9300, 11211, 27017,
}

BLOCKED_HOSTNAMES: Set[str] = {
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "instance-data",
    "169.254.169.254",
    "100.100.100.200",
    "fd00:ec2::254",
}

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_AWS_IMDS_V6 = ipaddress.ip_network("fd00:ec2::/32")


def _check_ip_address(
    ip_obj: ipaddress._BaseAddress,
    allow_local: bool,
) -> Tuple[bool, str]:
    """Inspect an IPv4 or IPv6 address (unpacking IPv4-mapped IPv6) against SSRF rules."""
    effective_ip = ip_obj.ipv4_mapped if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped else ip_obj

    if effective_ip.is_link_local or str(effective_ip).startswith("169.254."):
        return False, f"Link-local / cloud metadata IP blocked: {ip_obj}"
    if isinstance(effective_ip, ipaddress.IPv4Address) and effective_ip in _CGNAT_NET:
        return False, f"Carrier-grade NAT / cloud metadata IP blocked: {ip_obj}"
    if isinstance(effective_ip, ipaddress.IPv6Address) and effective_ip in _AWS_IMDS_V6:
        return False, f"Cloud metadata IPv6 blocked: {ip_obj}"
    if effective_ip.is_multicast or effective_ip.is_unspecified:
        return False, f"Multicast or unspecified IP blocked: {ip_obj}"
    if not allow_local and (
        effective_ip.is_loopback or effective_ip.is_private or effective_ip.is_reserved
    ):
        return False, f"Private/loopback IP {ip_obj} blocked in strict external-only mode"
    return True, ""


def validate_peer_url(
    url: str,
    allow_local: bool = True,
    allowed_hosts: Optional[Set[str]] = None,
    resolve_dns: Optional[bool] = None,
) -> Tuple[bool, str]:
    """
    Validate a peer URL against SSRF vectors.
    - Blocks non-HTTP/HTTPS schemes and embedded credentials.
    - Blocks cloud metadata & link-local IPs (including IPv4-mapped IPv6 & CGNAT).
    - Blocks sensitive internal infrastructure ports (PostgreSQL 5432, Redis 6379, SSH 22, etc.).
    - Blocks loopback/private IPs when allow_local=False.
    - Optionally resolves DNS (`resolve_dns=True`, enabled automatically when `allow_local=False`)
      to block domain names resolving to cloud metadata or private internal networks.
    """
    if not url or not isinstance(url, str):
        return False, "Empty or non-string URL"

    clean = url.strip().rstrip("/")
    if len(clean) > 512:
        return False, "URL exceeds maximum length"

    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https"):
        return False, f"Disallowed URL scheme: {parsed.scheme}"

    if not parsed.netloc or not parsed.hostname:
        return False, "Missing hostname in URL"

    if parsed.username or parsed.password:
        return False, "Embedded credentials in URL are forbidden"

    hostname = parsed.hostname.lower().strip().rstrip(".")
    if hostname in BLOCKED_HOSTNAMES or hostname.endswith(".internal"):
        return False, f"Blocked metadata/internal hostname: {hostname}"

    if allowed_hosts and hostname not in allowed_hosts:
        return False, f"Hostname {hostname} not in peer allowlist"

    try:
        port = parsed.port
    except ValueError:
        return False, "Invalid port number"

    if port is not None:
        if port <= 0 or port > 65535:
            return False, f"Port out of range: {port}"
        if port in BLOCKED_PORTS:
            return False, f"Port {port} is restricted (internal service port)"

    ip_obj = None
    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        ok, err = _check_ip_address(ip_obj, allow_local=allow_local)
        if not ok:
            return False, err
    else:
        if not allow_local and hostname in ("localhost", "localhost.localdomain", "ip6-localhost"):
            return False, "Localhost blocked in strict external-only mode"

        should_resolve = (not allow_local) if resolve_dns is None else bool(resolve_dns)
        if should_resolve:
            try:
                infos = socket.getaddrinfo(hostname, port or 80, proto=socket.IPPROTO_TCP)
            except (socket.gaierror, OSError):
                return False, f"Unable to resolve peer hostname: {hostname}"
            if not infos:
                return False, f"No DNS records resolved for peer hostname: {hostname}"
            for family, _type, _proto, _canon, sockaddr in infos:
                raw_ip = sockaddr[0]
                try:
                    resolved_ip = ipaddress.ip_address(raw_ip)
                except ValueError:
                    return False, f"Invalid resolved IP address: {raw_ip}"
                ok, err = _check_ip_address(resolved_ip, allow_local=allow_local)
                if not ok:
                    return False, f"DNS resolved {hostname} -> {err}"

    return True, clean
