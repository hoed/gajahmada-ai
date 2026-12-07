# GUNE — Security Model (`GUNE_SECURITY_MODEL.md`)

**Status:** `Implemented`, `Tested`, `Runtime verified`.

## 1. Core Security Invariants

1. **Automatic Enrollment != Blind Trust:** Activation requires valid Ed25519 proof-of-possession, single-use unexpired challenge, compatible versions, valid signed capability manifest, and active registry binding.
2. **Central Key Clone Prevention:** Enrolling with Central's own `node_id` is blocked (`CENTRAL_KEY_CLONE_FORBIDDEN`).
3. **Single-Use Atomic Challenges:** Challenges are consumed inside `BEGIN IMMEDIATE` (SQLite) / `BEGIN` (PostgreSQL) transactions prior to signature validation.
4. **Fork Provenance Tiers:** Fork repository metadata is classified as `DECLARED_FORK` (unverified metadata), `METADATA_VERIFIED` (optional GitHub integration), or `RUNTIME_IDENTITY_VERIFIED` (after Ed25519 proof), and is never treated as proof of node ownership.
5. **Credential-Type-Aware Scopes & Registry Binding:** `NODE_API_KEY`, `MODEL_API_KEY`, `SERVICE_API_KEY`, `DEPLOYMENT_API_KEY`, and `ADMIN_API_KEY` are strictly namespace-isolated and fail closed when their backing registry record is missing or inactive.
6. **Signed Offline Claims:** `DistributedAuthPolicyCache.validate_offline()` rejects raw unsigned dictionaries (`UNSIGNED_OFFLINE_CLAIMS_REJECTED`) and verifies Ed25519 signatures on both the policy snapshot and the credential claims bundle.
7. **SSRF & Secret Hygiene:** `deployment_url` and `central_url` pass `validate_peer_url()`; credentials in URL query params return HTTP `400`; `GAJAHMADA_NODE_PRIVATE_KEY_B64`, `GAJAHMADA_NODE_PRIVATE_KEY_PEM`, `GAJAHMADA_GUNE_NODE_API_KEY`, and `gm_node_*` are scrubbed by `security/logging.py`.
