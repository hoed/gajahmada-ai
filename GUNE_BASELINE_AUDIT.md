# GUNE — Repository Baseline Audit (`Phase 0`)

**Project:** GajahMada Universal Node Enrollment (GUNE)  
**Baseline Commit SHA:** `1b2065bf4e1cb5ba49c0bfdff8ac26ca1f9c7082`  
**Active Branch:** `main`  
**Enrollment Policy:** `AUTOMATIC` (eligibility-gated, zero blind trust)  
**Contribution Policy:** `ALL — CAPABILITY-BASED`

---

## 1. Existing Implementation Inventory

| Subsystem | Actual Module Path(s) | Current Behavior & State |
| :--- | :--- | :--- |
| **Ed25519 Node Identity** | `gajahmada_ai/security/crypto.py` (`NodeIdentity`) | Generates RFC 8032 Ed25519 keypairs via OS CSPRNG, derives URL-safe Base64 `node_id` from raw 32-byte public key, persists `0600` PEM + `.state.json` rotation/revocation history. Supports `GAJAHMADA_NODE_SEED` only when `allow_env_seed=True`. |
| **GDPACS Credential & Pairing Engine** | `gajahmada_ai/security/gdpacs/{__init__,credentials,pairing,authorization,pqc}.py`, `gajahmada_ai/api/gdpacs_routes.py`, `migrations/004_gdpacs_pairing_and_credentials.sql` | 10-table SQLite WAL store, CSPRNG 256-bit tokens (`gm_node_`, `gm_model_`, `gm_service_`, `gm_admin_`, `gm_deploy_`), domain-separated SHA-256/HMAC `token_hash`, rotation with grace window, revocation, hash-chained audit logs, GCID model policy, and Ed25519-signed policy bundle export. |
| **Node / Peer Discovery Registry** | `gajahmada_ai/network/discovery.py` (`PeerDiscoveryRegistry`, `PeerDescriptor`, `PeerTrustState`) | In-memory trust state machine (`UNKNOWN -> PENDING -> AUTHENTICATED -> TRUSTED -> REVOKED`), capability list filtering, `mark_verified_contact` liveness tracking. Exposed at `GET /api/v2/nodes`, `POST /api/v2/nodes/register` (admin-only), `POST /api/v2/nodes/{node_id}/trust`. |
| **GIP/2.0 Protocol & Transport** | `gajahmada_ai/network/protocol.py` (`GIPMessage`, `GIPProtocolValidator`, `PersistentNonceStore`), `network/transport.py` (`AuthenticatedHTTPTransport`), `network/p2p.py` | 8-type signed `GIP/2.0` message envelope (`GIP-IDENTITY` .. `GIP-SYNC`), `+/-300s` clock-skew window, SQLite WAL `gip_replay_nonces`, SSRF-guarded outbound HTTPS (`validate_peer_url`), inbound dispatch at `POST /api/v2/network/gip`. |
| **GCID & ModelRouter** | `gajahmada_ai/security/gdpacs/pairing.py` (`GCIDPolicyEngine`), `gajahmada_ai/neural/router.py` (`ModelRouter`), `gajahmada_ai/inference_server/app.py` | `GCIDPolicyEngine` separates `model:inference` from `model:checkpoint:export`. `ModelRouter` routes across `gajahmada-native` (disabled when `VERCEL=1`), `bumblecore-gateway`, `bumblecore-300m-gateway`, `onnx`, and `llama.cpp`. |
| **API Auth & Log Redaction** | `gajahmada_ai/security/auth.py` (`AuthManager`), `security/logging.py` (`CentralizedSecurityLogger`), `api/server.py` | Constant-time `hmac.compare_digest` RBAC (`admin`, `operator`, `peer`, `reader`), sliding-window rate limiter, structured secret/header/URL scrubbing. |
| **Database & Migrations** | `gajahmada_ai/storage/postgres.py` (`RelationalMemoryStore`), `storage/supabase_store.py`, `storage/migrations/001..004_*.sql` | `postgres.py` supports `DATABASE_URL` (`postgresql://` via `psycopg`) with SQLite fallback. Migrations `001`–`004` exist; GDPACS currently connects directly to SQLite `gdpacs.db`. |
| **Vercel Configuration** | `vercel.json`, `main.py`, `gajahmada_ai/api/server.py` | `@vercel/python` (`maxLambdaSize: 50mb`, `VERCEL=1`), zero top-level `torch` import. Currently defaults `identity` to `/tmp/node_key.pem` and `storage_dir` to `/tmp/knowledge_store` when `IS_VERCEL=True`. |

---

## 2. Reusable Components (Preserved Without Duplication)

1. **`NodeIdentity` (`security/crypto.py`):** Reused for all Ed25519 key generation, `node_id` derivation, challenge signing/verification, and key rotation certificates.
2. **`GDPACSService` (`security/gdpacs/`):** Reused as the sole credential issuer, hash store, rotation/revocation engine, and scope authorizer.
3. **`PeerDiscoveryRegistry` & `P2PNetwork` (`network/discovery.py`, `network/p2p.py`):** Reused as the live runtime peer & trust registry, hydrated from persistent GUNE/GDPACS storage.
4. **`GIPMessage`, `GIPProtocolValidator`, `PersistentNonceStore`, `AuthenticatedHTTPTransport` (`network/protocol.py`, `network/transport.py`):** Reused for all authenticated node-to-node communication and SSRF protection (`security/ssrf.py`).
5. **`GCIDPolicyEngine` & `ModelRouter`:** Reused unchanged for controlled model access and runtime routing.

---

## 3. Missing Enrollment Functionality (To Be Implemented by GUNE)

1. **Universal Automatic Fork Enrollment Orchestrator:** No self-service enrollment pipeline (`enroll -> challenge -> verify -> capability assessment -> automatic policy -> GDPACS issuance -> Node Registry + GIP registration -> signed receipt`) currently exists; `POST /api/v2/nodes/register` requires pre-existing admin credentials, and `GDPACSPairingAuthority` defaults to manual `APPROVAL_PENDING`.
2. **11-State Persistent GUNE State Machine:** `REQUESTED`, `CHALLENGE_ISSUED`, `IDENTITY_VERIFIED`, `ASSESSMENT_PENDING`, `QUARANTINED`, `ELIGIBLE`, `ACTIVE`, `DEGRADED`, `SUSPENDED`, `REVOKED`, `REJECTED`.
3. **Fork & Deployment Provenance Binding:** Structured capture and verification-tier classification (`DECLARED_FORK`, `METADATA_VERIFIED`, `RUNTIME_IDENTITY_VERIFIED`) for `hoed/gajahmada-ai` forks, `deployment_id`, commit SHA, branch, runtime environment, and protocol versions.
4. **Signed Versioned Capability Manifest (`ALL — CAPABILITY-BASED`):** 7 capability categories (`Gateway`, `Knowledge`, `Inference`, `Compute`, `Training`, `Recovery`, `Blockchain`) with 4 verification tiers (`SELF_REPORTED`, `RUNTIME_VERIFIED`, `HARDWARE_VERIFIED`, `AUTHORIZED`) and anti-spoofing rules (e.g., blocking Vercel serverless deployments from claiming local GPU training).
5. **Vercel Node Adapter:** Serverless-safe Ed25519 private key loading from server-side environment secrets (never `/tmp` as permanent identity, never frontend JS), outbound-only enrollment/heartbeat/polling, bounded execution, and durable job acknowledgement.
6. **Node Lifecycle & `/api/v2/nodes/*` Enrollment API + Dashboard:** Heartbeat health transitions (`ACTIVE <-> DEGRADED`), capability updates, credential renewal/revocation, signed enrollment receipt view, and integrated GUNE dashboard view.

---

## 4. Direct Security & Dependency Gaps Identified (Must Fix in Phases 1–2)

1. **GDPACS Scope Mismatch (`inference_server/app.py:466` & `security/gdpacs/`):**
   - `inference_server/app.py` currently passes `required_scope="model:inference"` for every GDPACS token prefix (`gm_model_`, `gm_node_`, `gm_service_`, `gm_deploy_`). Must resolve scope strictly by credential type and endpoint operation (`MODEL_API_KEY` -> `model:inference`/`model:metadata:read`/`model:stream`/`model:health`; `NODE_API_KEY` -> `node:inference`; `SERVICE_API_KEY` -> `service:inference`; `DEPLOYMENT_API_KEY` -> denied for inference).
   - `GDPACSCredentialStore` must enforce strict namespace isolation so `NODE_API_KEY` only receives `node:*` scopes, `MODEL_API_KEY` only `model:*`, `SERVICE_API_KEY` only `service:*`, `DEPLOYMENT_API_KEY` only `deployment:*`, and `ADMIN_API_KEY` only `admin:*`.
2. **GDPACS Orphan / Unknown Registry Identity Bypass (`security/gdpacs/authorization.py:67-74`):**
   - Currently `if node is not None and node["state"] != "ACTIVE"` allows credentials whose `owner_identity_id` has **no record** (`None`) in `gdpacs_node_registry` or `gdpacs_model_registry`, and does not verify `SERVICE` or `DEPLOYMENT` registry records. Must fail closed (`UNKNOWN_OR_ORPHANED_IDENTITY`) for all 4 resource-bound credential types.
3. **Unsigned Offline Claims (`security/gdpacs/authorization.py:158-184`):**
   - `DistributedAuthPolicyCache.validate_offline()` accepts a raw `cached_credential_claims` dictionary without cryptographic signature verification. Must require an Ed25519-signed claim bundle issued by the trusted authority, checking `issuer_node_id`, signature, `credential_id`, `bound_resource_id`, `scopes`, `expires_at_epoch`, `policy_version`, and revocation freshness.
4. **Client-Supplied `runtime_health_verified` Trust (`security/gdpacs/pairing.py:497`, `api/gdpacs_routes.py:62`):**
   - `verify_model_pairing()` currently trusts a client-supplied `runtime_health_verified: bool`. Must perform server-side health verification of checkpoint files/hashes and optional SSRF-validated `runtime_endpoint` `/health`.
5. **Vercel `/tmp` Ephemerality (`api/server.py:288-297`, `security/crypto.py`):**
   - `/tmp/node_key.pem` and `/tmp/knowledge_store/*.db` reset on Vercel cold starts and deployment replacements. Must support `GAJAHMADA_NODE_PRIVATE_KEY_B64` / `GAJAHMADA_NODE_PRIVATE_KEY_PEM` in `NodeIdentity` (redacted in `security/logging.py`) and shared relational persistence (`DATABASE_URL` PostgreSQL via `psycopg` or configured shared durable DB path `GAJAHMADA_REGISTRY_DB_PATH`) with transactional schema `005_gune_universal_node_enrollment.sql`.
6. **GIP Per-Operation GDPACS Authorization (`api/v2_routes.py:916`):**
   - `POST /api/v2/network/gip` verifies Ed25519 signature + `PeerTrustState.TRUSTED`, but does not yet check the enrolled sender node's GDPACS active status and authorized GUNE capabilities per GIP message operation.

---

## 5. Minimal Implementation Plan (Phases 1–10)

- **Phase 1:** Harden GDPACS (`credentials.py`, `authorization.py`, `pairing.py`, `gdpacs_routes.py`, `inference_server/app.py`) for credential-type-aware scopes, strict active registry binding (`NODE`, `MODEL`, `SERVICE`, `DEPLOYMENT`), Ed25519-signed offline claims, and server-side model health verification.
- **Phase 2:** Add migration `005_gune_universal_node_enrollment.sql` and `gajahmada_ai/enrollment/storage.py` supporting transactional shared SQLite WAL (local/multi-worker/multi-instance) and PostgreSQL (`DATABASE_URL` via `psycopg`) so Node Registry, challenges, capabilities, credentials, and audit history survive restarts and deployment replacements across multiple instances.
- **Phase 3 & 4:** Extend `NodeIdentity` (`security/crypto.py` + `security/logging.py`) for server-side secret-backed identity persistence and rotation continuity; implement `gajahmada_ai/enrollment/protocol.py` & `gajahmada_ai/enrollment/service.py` (challenge-response, deployment/fork provenance tiers, 11-state automatic enrollment engine, idempotent activation, signed enrollment receipt).
- **Phase 5:** Implement `gajahmada_ai/enrollment/capabilities.py` (signed versioned Capability Manifest across 7 categories & 4 verification levels, capability-based scope derivation, anti-spoofing downgrade/quarantine rules).
- **Phase 6 & 7:** Integrate `PeerDiscoveryRegistry` hydration + GDPACS/capability-enforced GIP dispatch (`v2_routes.py`, `enrollment/gip_bridge.py`) and build `gajahmada_ai/enrollment/vercel_adapter.py` (outbound HTTPS enrollment, challenge-response, heartbeat, job polling/ack, credential renewal).
- **Phase 8:** Expose `/api/v2/nodes/{enroll,challenge,verify,status,heartbeat,capabilities,credential/renew,credential/revoke}` in `gajahmada_ai/api/gune_routes.py`, wire into `server.py`, and extend the existing dashboard (`interface/html/index.html` + `gdpacs.js` / `gune.js`).
- **Phase 9 & 10:** Build comprehensive unit/integration/security suite (`tests/enrollment/test_gune_suite.py`) + **Real Multi-Node Independent Process HTTP Enrollment Test** (`tests/enrollment/test_gune_multinode_live.py`: Central + independent Vercel-mode Fork + independent Local/Compute Node), verify full regression suite, and author all 12 GUNE deliverables.
