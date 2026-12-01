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
- **Centralized Log Redaction & Dual-View System Logs (`gajahmada_ai/security/logging.py`, `api/server.py`, `interface/html/app.js`):** Structured URL, header, mapping, traceback, and runtime environment-variable scrubbing with a centralized safe-field allowlist. Public Operator View (`GET /node/logs`) supports severity/service/node filters without exposing Supabase URLs, credentials, or raw exceptions; Admin Secure Debug View (`GET /node/logs/debug`) requires `system:admin`, records an audit trail (`ADMIN_DEBUG_LOGS_ACCESSED`), and remains fully secret-redacted. Dashboard log lines render strictly via DOM `textContent` (no `innerHTML`) to prevent XSS.
- **Supabase RLS & RPC Enforcement (`supabase/schema.sql`, `storage/supabase_store.py`):** Row Level Security is enabled on `knowledge_records` and `ledger_blocks`; `public.match_knowledge` enforces `visibility = 'COLLECTIVE'` with pinned `search_path = public, extensions`. Service-role keys remain strictly server-side, and `SupabaseKnowledgeStore.health()` hides raw project URLs and sanitizes upstream error messages.
- **BumbleCore Inference Gateway & Deployment Hardening (`inference_server/app.py`, `neural/gateway_backend.py`, `deploy/cloudflare/start_inference_tunnel.sh`, `Dockerfile.inference`, `gnnm/trainer.py`):** Constant-time API key verification (`hmac.compare_digest`), SSRF-validated gateway URLs (resilient to DNS `OSError` faults), fail-closed tunnel launcher requiring an externally supplied secret (≥ 24 chars, never printed to terminal) with `/health` verification (`auth_configured`, `model_loaded`, `config_valid`) before exposing the tunnel, non-root Docker execution (`appuser`), and checkpoint `realpath` + `weights_only=True` loading guards.
- **Survival Consent, Encrypted State & Owner Kill Switch (`gajahmada_ai/survival/`, `blockchain/intelligence_ledger.py`, `memory/distributed.py`):** Enforces explicit opt-in peer consent (`survival.allow_refuge: false` default), immutable `SurvivalAgent.HARD_LIMITS` (`max_nodes = 10`, `geographic_bound = ["ID"]`, `owner_can_kill = True`), `AES-256-GCM + Ed25519` state snapshots (`< 50 MB`), ledger-first signed audit recording (`IntelligenceLedger`), 300-second human approval safe-abort timeout, and an unconditional admin kill switch (`POST /api/v2/survival/shutdown`) that halts autonomous actions and purges guest replicas.
