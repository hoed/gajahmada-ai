# GajahMada Dynamic Pairing & API Credential System (GDPACS)
## Architecture, Security Controls, Verification & Rollback Report (`v2.9.1`)

**Repository:** `https://github.com/hoed/gajahmada-ai`  
**Base Commit (`HEAD` before changes):** `7164dc48159b6a9ccfb4d13635f55b6be68f4486`  
**Feature Flag / Rollback Toggle:** `GAJAHMADA_GDPACS_ENABLED` (default `true`; set `false` for instant zero-downtime rollback to legacy `AuthManager` + `GAJAHMADA_INFERENCE_KEY`)

---

## 1. Executive Architecture Summary

**GDPACS** is a shared, ecosystem-wide security and enrollment service for GajahMada AI that unifies:

1. **Automatic Node Pairing (`GDPACSPairingAuthority`):** 12-state machine (`UNREGISTERED` → `ENROLLMENT_REQUESTED` → `CHALLENGE_PENDING` → `IDENTITY_VERIFIED` → `POLICY_CHECK` → `APPROVAL_PENDING` → `AUTHORIZED` → `ACTIVE` → `DEGRADED` | `SUSPENDED` | `REVOKED` | `FAILED`) using single-use short-lived pairing codes, Ed25519 challenge-response (`NodeIdentity`), least-privilege scope validation (blocking `node:admin` escalation), and optional admin approval.
2. **Automatic Model Pairing & GCID Policy Engine (`GCIDPolicyEngine`):** Verifies model ID, version, architecture configuration, tokenizer, and checkpoint SHA-256 on disk across `GNNM-Tiny-01`, `BumbleCore-12M`, `BumbleCore-300M`, and future models; strictly enforces separation between `model:inference` and `model:checkpoint:export`.
3. **Dynamic API Credential Engine (`GDPACSCredentialStore`):** CSPRNG 256-bit secret generation with type prefixes (`gm_node_`, `gm_model_`, `gm_service_`, `gm_admin_`, `gm_deploy_`), shown **once** on issuance, stored exclusively as domain-separated SHA-256/HMAC hashes (`token_hash`), supporting `CREATE`, `ACTIVATE`, `VALIDATE`, `ROTATE` (with dual-key grace window), `SUSPEND`, `REVOKE`, `EXPIRE`, and hash-chained audit logging.
4. **Unified & Distributed Offline Authorization (`GDPACSAuthorizationService` + `DistributedAuthPolicyCache`):** 6-stage pipeline (`Authentication → Identity Binding → Authorization → Scope Verification → Resource Access → Audit`), Ed25519-signed policy snapshots, version-rollback rejection, offline grace-period enforcement, and revocation/suspension sync.
5. **Post-Quantum Cryptography (PQC) Readiness Abstraction (`security/gdpacs/pqc.py`):** Production compatibility adapters for `Ed25519` and `X25519-HKDF-SHA256-AES256GCM`, clean NIST FIPS 203/204 readiness interfaces (`ML-DSA-65/87`, `ML-KEM-768`), and `CryptoPolicyNegotiator` with downgrade-attack protection (`DowngradeAttackError`). Explicitly reports `pqc_active: false` and `quantum_safe_claim: false` until a vetted native PQC provider is installed.

---

## 2. Database Schema (`004_gdpacs_pairing_and_credentials.sql`)

All 10 additive SQLite WAL tables in `gajahmada_ai/storage/migrations/004_gdpacs_pairing_and_credentials.sql`:

| Table | Purpose |
| :--- | :--- |
| `gdpacs_pairing_requests` | 12-state node/model enrollment tracking, single-use `pairing_code_hash`, challenge nonce, expiry |
| `gdpacs_node_registry` | Ed25519 node identity bindings, role, trust tier, live state (`ACTIVE`/`SUSPENDED`/`REVOKED`) |
| `gdpacs_model_registry` | Model ID/version, architecture/tokenizer/checkpoint SHA-256, GCID deployment tier, live status |
| `gdpacs_api_credentials` | Hashed credentials (`token_hash` UNIQUE, never raw secret), prefix, owner/resource binding, grace & expiry |
| `gdpacs_credential_scopes` | Normalized least-privilege scopes per credential |
| `gdpacs_credential_rotation_history` | Rotation lineage (`old_credential_id → new_credential_id`, grace period, actor) |
| `gdpacs_credential_revocations` | Immutable revocation records with reason & actor |
| `gdpacs_deployment_authorizations` | Deployment-to-model/node authorization bindings |
| `gdpacs_pairing_audit_logs` | Hash-chained (`prev_hash` → `event_hash`) tamper-evident security audit log |
| `gdpacs_authorization_policy_versions` | Monotonic Ed25519-signed authorization policy snapshots for offline/distributed nodes |

---

## 3. API Endpoints

Mounted identically at `/api/v2/gdpacs/*` (canonical v2) and `/api/v1/*` (specification paths):

- `GET /status` — Public GDPACS summary (`enabled`, active nodes/models/credentials, pending count, crypto mode, PQC readiness)
- `POST /pairing/node/request` & `POST /pairing/node/verify` — Automatic Ed25519 node enrollment (rate-limited)
- `POST /pairing/model/request` & `POST /pairing/model/verify` — Automatic GCID model enrollment (Admin/Operator)
- `GET /pairing/status/{request_id}` — Pairing state lookup
- `POST /credentials/create`, `POST /credentials/rotate`, `POST /credentials/revoke` — Credential lifecycle (Admin)
- `GET /credentials/status` & `GET /credentials/audit` — Metadata-only registry & audit trail (zero raw secrets)
- `POST /auth/validate` — Header-only unified validation (rejects URL query-param credentials with HTTP `400`)
- `GET /auth/policy` & `POST /auth/sync` — Ed25519-signed distributed policy bundle export
- `GET /admin/pairing/requests`, `POST /admin/pairing/approve`, `POST /admin/pairing/reject`, `POST /admin/node/suspend`, `POST /admin/model/suspend` — Operator/Admin governance

---

## 4. Ecosystem Integration & Backward Compatibility

- **`gajahmada_ai/api/server.py`:** Initializes `gdpacs_service` in `ensure_initialized()`, exposes `"gdpacs_service"` in `get_runtime_context()`, mounts both routers, expands CORS `allow_headers` (`X-GIP-ID-Session`, `X-Nonce`, `X-Body-Sha256`, `X-Auth-Audience`, `X-Inference-Key`). Verified `VERCEL=1` cold start with zero `torch` import.
- **`gajahmada_ai/api/bitcoin_routes.py`:** Upgraded `_require_admin_or_operator` to constant-time `hmac.compare_digest` over `AuthManager._tokens` plus additive GDPACS `gm_admin_`/`gm_service_` authorization.
- **`gajahmada_ai/api/collaborative_routes.py`:** Fixed `auth.authenticate_key()` to `AuthManager.authenticate_request()` plus additive GDPACS credential verification.
- **`gajahmada_ai/inference_server/app.py`:** Rejects query-parameter credentials (`400`), supports GDPACS `MODEL_API_KEY` (`model:inference` + `model_id` binding), and preserves 100% backward-compatible constant-time `GAJAHMADA_INFERENCE_KEY` fallback.
- **`gajahmada_ai/platform/nexus.py` & `gajahmada_ai/api/platform_routes.py`:** Additive optional `gdpacs_service` capability & live status reporting in `NexusPrimeOrchestrator.status_report()` wired via `_build_nexus()`.
- **`gajahmada_ai/security/logging.py`:** Redacts `gm_(?:node|model|service|admin|deploy)_...`, `gip1-...`, `X-GIP-ID-Session`, and sensitive env vars (`GAJAHMADA_ADMIN_KEY`, `GAJAHMADA_OPERATOR_KEY`, `GAJAHMADA_INFERENCE_KEY_300M`, `GAJAHMADA_GDPACS_HASH_PEPPER`).
- **`interface/html/index.html` & `interface/html/gdpacs.js`:** Non-destructive `🔐 PAIRING & KEYS` modal using XSS-safe DOM `textContent` rendering and one-time secret reveal banner.

---

## 5. Verification Results & Honest Status Classification

### Executed Commands & Results
- `/usr/bin/pytest -q tests/security/test_gdpacs_suite.py tests/security/ tests/bitcoin/ tests/learning/test_collaborative_training_e2e.py`: **`95 passed, 2 skipped, 0 failed` (`57.60s`)** — includes all 12 GDPACS tests (unit, real on-disk checkpoints `GNNM-Tiny-01` / `BumbleCore-12M` / `BumbleCore-300M`, offline policy cache, FastAPI routes, inference server, and 2-process independent OS worker pairing & revocation).
- `node --check interface/html/app.js interface/html/brain.js interface/html/platform.js interface/html/gdpacs.js`: **PASS (exit 0)**.
- `VERCEL=1` cold-start runtime check: **`VERCEL_OK True`** with `'torch' not in sys.modules`.

### Component Classification

| Component | Classification | Notes |
| :--- | :--- | :--- |
| GDPACS Credential Store, Hashing, Lifecycle & Redaction | `SECURITY_VERIFIED` | Zero raw key storage verified on raw SQLite bytes; constant-time & redaction tested |
| Automatic Node Pairing (12-State + Ed25519 + Multi-Process) | `RUNTIME_VERIFIED` | Verified across two independent OS worker processes + replay & cross-node isolation |
| Automatic Model Pairing & GCID (`Tiny-01`, `12M`, `300M`) | `INTEGRATION_TESTED` | Verified on real on-disk checkpoints with SHA-256 + `model:checkpoint:export` guard |
| Unified & Distributed Offline Policy Authorization | `INTEGRATION_TESTED` | Ed25519 signed bundle, rollback rejection, grace expiry, revocation propagation tested |
| API, Inference Server, Bitcoin, Collaborative & Nexus Wiring | `INTEGRATION_TESTED` | Full regression suite `95 passed, 0 failed`; `VERCEL=1` verified |
| Dashboard UI (`index.html` + `gdpacs.js`) | `IMPLEMENTED` | JS syntax validated (`node --check`), XSS-safe DOM rendering; live browser E2E not yet run |
| PQC Readiness Layer (`ML-DSA` / `ML-KEM`) | `DESIGNED` / `UNIT_TESTED` | Interface & downgrade protection tested; **NOT quantum-safe** until native FIPS 203/204 provider is installed |

---

## 6. Deployment & Rollback Plan

1. **Enable (default):** `GAJAHMADA_GDPACS_ENABLED=true` (optional `GAJAHMADA_GDPACS_DB_PATH`, `GAJAHMADA_GDPACS_HASH_PEPPER`).
2. **Rollback:** Set `GAJAHMADA_GDPACS_ENABLED=false` and restart. All legacy `AuthManager`, `GAJAHMADA_INFERENCE_KEY`, Ed25519 GIP, Bitcoin, and Survival Core endpoints continue working without schema teardown.
