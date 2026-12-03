# Security Policy

## Supported Versions

Security fixes are maintained on the latest `2.8.x` release line on `main`.

| Version | Supported |
| :--- | :---: |
| `2.8.x` | Yes |
| `< 2.8` | No |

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
- **Cryptographic Identity & GIP-ID 1.1 (`gajahmada_ai/security/crypto.py`, `eip_crypto.py`, `gip_id.py`, `api/gip_id_routes.py`):** Ed25519 (RFC 8032) node keys generated via OS CSPRNG, dual-signed key rotation certificates, and peer revocation lists; paired with off-chain Universal Wallet Connectivity (MetaMask / EVM SIWE EIP-4361, `personal_sign`, EIP-712, ERC-1271, WalletConnect v2, EIP-6963 browser discovery, mobile deep-link handoff, and backend session verification) implemented in pure-Python Keccak-256 + `secp256k1` (zero seed phrases, zero gas fees, zero extra dependencies), one-time anti-replay nonces, least-privilege roles (`NETWORK_ADMIN` blocked from self-assignment), multi-sig critical operations, and owner-approved model provisioning.
- **Hybrid Bitcoin Identity, BIP-322 & Persistent Federated Learning Hardening (Release 2.8.4, `gajahmada_ai/bitcoin/`, `gajahmada_ai/learning/federated.py`):** Two-layer node ownership (Layer-A Ed25519 signature + explicit `rebind=True` guard; Layer-B production pure-Python BIP-322 Simple verification for `P2WPKH` ECDSA and `P2TR` BIP-340 Schnorr with `P2WSH`/`P2SH` fail-closed), atomic SQLite WAL nonce lifecycle (`CREATED -> PROCESSING -> CONSUMED | FAILED | EXPIRED`), Bitcoin RPC secret/cookie/xprv redaction and CI scanning, plus persistent SQLite WAL Federated Learning with participant quarantine, real checkpoint delta/rollback SHA-256 verification, and Ed25519-signed operator approvals.
- **Universal Unified Answer Arbitration Engine (`gajahmada_ai/arbitration/`, `api/arbitration_routes.py`):** Central non-bypassable final answer authority enforcing prompt-injection isolation on retrieved web/RAG evidence, independent claim verification, sensitive-data redaction, and admin-approved quarantine (`arbitration_feedback.db`) before any feedback enters training datasets.
- **GKDS Dataset Governance (`gajahmada_ai/gnnm/gkds/registry.py`):** Atomic `BEGIN IMMEDIATE` transactions, version-preserving `UPSERT` (`ON CONFLICT DO UPDATE`), hash-chained `gkds_audit_log`, rejection of unverified direct `APPROVED`/`TRAINING_READY`/`RAG_READY` registrations, and terminal `REVOKED` propagation to `gkds_ingested_docs`.
- **Scoped Memory Isolation (`gajahmada_ai/security/context.py`, `memory/authorization.py`):** Fail-closed `AccessContext` enforcing 9 visibility scopes (`PRIVATE`, `SESSION`, `AGENT`, `ORGANIZATION`, `LOCAL`, `SHARED`, `DISTRIBUTED_SHARED`, `COLLECTIVE`, `PUBLIC`). Unauthenticated `/ai/chat` and `/api/v2/intelligence/ask` calls are read-only and never mutate server memory or the event ledger.
- **Outbound Network, AWI Crawler & SSRF Protection (`gajahmada_ai/security/ssrf.py`, `awi/security.py`, `network/p2p.py`):** Blocks non-HTTP(S) schemes, embedded credentials, restricted internal service ports, link-local/cloud metadata ranges (IPv4, IPv4-mapped IPv6, CGNAT, NAT64 `64:ff9b::/96`, IPv6 IMDS), `*.localhost`/`*.local`/`*.internal`, DNS-resolved private/metadata addresses, and performs hop-by-hop redirect validation (`follow_redirects=False`), MIME/size caps, `robots.txt` compliance, and prompt-injection filtering (`[UNTRUSTED_WEB_TEXT_FILTERED]`).
- **Rate Limiting & Stream Bounds (`gajahmada_ai/security/rate_limit.py`, `api/http_utils.py`):** Sliding-window per-IP rate limiting with trusted-proxy header awareness and bounded concurrent SSE connections.
- **Centralized Log Redaction & Dual-View System Logs (`gajahmada_ai/security/logging.py`, `api/server.py`, `interface/html/app.js`):** Structured URL, header, mapping, traceback, and runtime environment-variable scrubbing with a centralized safe-field allowlist (including survival snapshot `encryption_key`, `wrapped_dek_b64`, `ephemeral_pub_b64`, `wrap_nonce_b64`, and `vault_key` redaction). Public Operator View (`GET /node/logs`) supports severity/service/node filters without exposing Supabase URLs, credentials, or raw exceptions; Admin Secure Debug View (`GET /node/logs/debug`) requires `system:admin`, records an audit trail (`ADMIN_DEBUG_LOGS_ACCESSED`), and remains fully secret-redacted. Dashboard log lines render strictly via DOM `textContent` (no `innerHTML`) to prevent XSS.
- **Supabase RLS & RPC Enforcement (`supabase/schema.sql`, `storage/supabase_store.py`):** Row Level Security is enabled on `knowledge_records` and `ledger_blocks`; `public.match_knowledge` enforces `visibility = 'COLLECTIVE'` with pinned `search_path = public, extensions`. Service-role keys remain strictly server-side, and `SupabaseKnowledgeStore.health()` hides raw project URLs and sanitizes upstream error messages.
- **BumbleCore Inference Gateway & Deployment Hardening (`inference_server/app.py`, `neural/gateway_backend.py`, `deploy/cloudflare/start_inference_tunnel.sh`, `Dockerfile.inference`, `gnnm/trainer.py`):** Constant-time API key verification (`hmac.compare_digest`), SSRF-validated gateway URLs (resilient to DNS `OSError` faults), fail-closed tunnel launcher requiring an externally supplied secret (≥ 24 chars, never printed to terminal) with `/health` verification (`auth_configured`, `model_loaded`, `config_valid`) before exposing the tunnel, non-root Docker execution (`appuser`), and checkpoint `realpath` + `weights_only=True` loading guards.
- **Survival Consent, Two-Phase X25519 Transfers & Owner Kill Switch (`gajahmada_ai/survival/`, `blockchain/`, `memory/distributed.py`):** Enforces explicit opt-in peer consent (`survival.allow_refuge: false` default) and `["ID"]` geographic sovereignty at both sender and recipient, immutable `SurvivalAgent.HARD_LIMITS` (`max_nodes = 10`, `owner_can_kill = True`), per-target `X25519-HKDF-SHA256-AES256GCM` key-wrapped snapshots (`< 50 MB`) with Ed25519 signatures, strict pure-JSON anti-code-execution deserialization, encrypted-at-rest `RefugeGuestVault` persistence, single-use `HumanApprovalGateway` approvals (`300s` safe-abort timeout), immediate in-flight kill-switch cancellation/rollback + hard purge (`POST /api/v2/survival/shutdown`), GIP/2.0 replay-protected distributed memory quorum (`min_quorum = 3`), and concurrency-safe atomic PoI `CreditLedger` accounting.
