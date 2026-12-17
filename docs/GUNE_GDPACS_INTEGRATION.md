# GUNE — GDPACS Integration (`GUNE_GDPACS_INTEGRATION.md`)

**Status:** `Implemented`, `Tested`, `Runtime verified`.

## 1. Fixed Direct Dependencies (Phase 1)

1. **Credential-Type-Aware Scope Authorization (`security/gdpacs/credentials.py`, `authorization.py`, `inference_server/app.py`):**
   - `NODE_API_KEY` → `node:*` (`node:heartbeat`, `node:discover`, `node:communication`, `node:inference`, `node:knowledge:read`, `node:knowledge:write`, `node:training:participate`, `node:checkpoint:submit`)
   - `MODEL_API_KEY` → `model:*` (`model:metadata:read`, `model:inference`, `model:stream`, `model:health`)
   - `SERVICE_API_KEY` → `service:*` (`service:communicate`, `service:orchestrate`, `service:knowledge`, `service:inference`)
   - `DEPLOYMENT_API_KEY` → `deployment:*` (`deployment:register`, `deployment:health`, `deployment:update`, `deployment:activate`, `deployment:revoke`) — explicitly denied on inference endpoints (`HTTP 403`).
2. **Fail-Closed Active Registry Binding (`authorization.py:_verify_active_registry_binding`):**
   - Unknown or orphaned `NODE`, `MODEL`, `SERVICE`, or `DEPLOYMENT` identities are denied (`UNKNOWN_OR_ORPHANED_*`).
3. **Signed Offline Claims (`authorization.py:issue_signed_offline_claims` & `DistributedAuthPolicyCache`):**
   - Offline validation requires an Ed25519-signed claim bundle issued by `authority_identity`, rejecting raw dicts (`UNSIGNED_OFFLINE_CLAIMS_REJECTED`), tampered signatures (`INVALID_OFFLINE_CLAIMS_SIGNATURE`), expired grace windows, and revoked credentials.
4. **Server-Side Model Health Verification (`pairing.py:_verify_model_runtime_health_server_side`):**
   - `verify_model_pairing()` never trusts client-supplied `runtime_health_verified`; it verifies on-disk `config.json`, `tokenizer.json`, Safetensors header, live checkpoint SHA-256, and optional SSRF-validated `/health`.
