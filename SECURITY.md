# Security Policy

## Supported Versions

Security fixes are maintained on the latest `2.6.x` release line on `main`.

| Version | Supported |
| :--- | :---: |
| `2.6.x` | Yes |
| `< 2.6` | No |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues or pull requests.**

Instead, report suspected vulnerabilities privately using **[GitHub Private Vulnerability Reporting](https://github.com/hoed/gajahmada-ai/security/advisories/new)** on this repository.

Include:
1. Affected endpoint, module, or file path.
2. Minimal reproduction steps or proof-of-concept request.
3. Expected impact (authentication bypass, SSRF, cross-scope data exposure, integrity bypass, or DoS).

Reports are triaged within 72 hours. Fixes are verified with regression tests prior to public disclosure.

## Security Architecture Summary

- **Authentication & RBAC (`gajahmada_ai/security/auth.py`):** Constant-time API key verification (`hmac.compare_digest`), 256-bit CSPRNG key generation (`0600` local file permissions), and capability-scoped roles (`admin`, `operator`, `peer`, `reader`).
- **Cryptographic Identity (`gajahmada_ai/security/crypto.py`):** Ed25519 (RFC 8032) node keys generated via OS CSPRNG, dual-signed key rotation certificates, and peer revocation lists.
- **Scoped Memory Isolation (`gajahmada_ai/security/context.py`, `memory/authorization.py`):** Fail-closed `AccessContext` enforcing 9 visibility scopes (`PRIVATE`, `SESSION`, `AGENT`, `ORGANIZATION`, `LOCAL`, `SHARED`, `DISTRIBUTED_SHARED`, `COLLECTIVE`, `PUBLIC`). Unauthenticated `/ai/chat` and `/api/v2/intelligence/ask` calls are read-only and never mutate server memory or the event ledger.
- **Outbound Network & SSRF Protection (`gajahmada_ai/security/ssrf.py`, `network/p2p.py`):** Blocks non-HTTP(S) schemes, embedded credentials, restricted internal service ports, link-local/cloud metadata ranges (IPv4, IPv4-mapped IPv6, CGNAT, IPv6 IMDS), `.internal` hostnames, DNS-resolved private/metadata addresses, and HTTP redirects (`follow_redirects=False`).
- **Rate Limiting & Stream Bounds (`gajahmada_ai/security/rate_limit.py`, `api/http_utils.py`):** Sliding-window per-IP rate limiting with trusted-proxy header awareness and bounded concurrent SSE connections.
