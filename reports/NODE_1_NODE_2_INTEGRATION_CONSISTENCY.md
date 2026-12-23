# Node 1 / Node 2 Integration Consistency Audit (Node 1 Control Plane Perspective)

**Audited Repository (Node 1):** `/home/hoed/gajahmada` (`https://github.com/hoed/gajahmada-ai`)  
**Audit Date:** 2026-12-23  
**Audit Mode:** STRICT READ-ONLY (zero source code, config, database, credential, training, or deployment modifications)  
**Node 2 Source Availability:** `gajahmada_ai/node_agent/` and `tests/node_agent/test_windows_node_agent.py` are **NOT present** in this Node 1 repository (they reside in the separate Node 2 Windows fork repository). Accordingly, all Node 1 checks below cite exact verified source code, while Node 2-internal code comparisons are marked `UNVERIFIED_ON_NODE_1_HOST` and must be cross-checked directly on the Node 2 repository to produce `reports/NODE_2_NODE_1_INTEGRATION_CONSISTENCY.md`.

---

## 1. Summary of 15 Required Consistency Checks

| # | Check | Status | Exact Node 1 Evidence | Findings / Mismatches |
|---|---|---|---|---|
| 1 | GUNE enrollment request/response schemas | **COMPATIBLE (with caveat)** | `gune_routes.py:30-61`, `service.py:553-926`, `vercel_adapter.py:212-286` | `POST /api/v2/nodes/enroll` returns `{enrollment_id, challenge: {...}}`; `POST /api/v2/nodes/verify` returns `{enrollment_id, node_id, deployment_id, state, authorized_scopes, credential, enrollment_receipt, signed_policy, signed_offline_claims}`. **Mismatch:** `VercelNodeAdapter.enroll_or_resume()` (line 226) hardcodes `"state": "ACTIVE"` when resuming from vault even if the node is still `QUARANTINED` on Node 1. |
| 2 | Challenge & Ed25519 proof verification | **COMPATIBLE** | `service.py:553-655`, `crypto.py`, `vercel_adapter.py:251-265` | Canonical payload via `build_gune_challenge_payload(challenge_id, nonce, expires_at_epoch, node_id, deployment_id, issuer_node_id)` signed with RFC 8032 Ed25519; single-use `consumed=1` nonce with expiration. |
| 3 | Authority pinning & Node 1 identity | **MISMATCH / SECURITY GAP** | `vercel_adapter.py:251-278` | `VercelNodeAdapter` does **not** pin an expected Node 1 `issuer_node_id` and does **not** verify `enrollment_receipt.signature` using Node 1's Ed25519 public key. |
| 4 | Credential issuance & renewal | **COMPATIBLE** | `gune_routes.py:321-337`, `service.py:735-770`, `vercel_adapter.py:355` | One-time raw `gm_node_...` returned only on `/verify` and `/credential/renew` (with configurable `grace_period_sec: 0..3600`). |
| 5 | Authorization scopes & admin approval | **COMPATIBLE (with receipt gap)** | `service.py:660-926,1334-1398`, `gune_routes.py:369-378`, `authorization.py:35-65` | Under `GAJAHMADA_GUNE_REQUIRE_ADMIN_APPROVAL=1`, `/verify` sets `state="QUARANTINED"`, `issued_scopes=["node:heartbeat"]`, `trust_state="PENDING"`, `signed_offline_claims=None`. `POST /api/v2/nodes/approve` promotes to `ACTIVE` and inserts full assessed scopes into `gdpacs_credential_scopes`. **Gap:** `approve_node()` does not re-sign `receipt_json` (remains `"state": "QUARANTINED"` in stored receipt). |
| 6 | Heartbeat request & response | **PARTIAL MISMATCH** | `gune_routes.py:63-68,268-285`, `service.py:956-1047`, `vercel_adapter.py:288-331` | Request requires `{node_id, deployment_id, timestamp, signature}` + optional `health_metrics`. Response returns `{node_id, state, health_status, last_heartbeat_epoch, pending_jobs}`. **Mismatches:** (a) `VercelNodeAdapter` never sends `health_metrics`; (b) `service.py:956` accepts `health_metrics` but never persists it; (c) response key is `"pending_jobs"` even though rows are already transitioned to `LEASED`. |
| 7 | Capability manifest schemas | **COMPATIBLE** | `capabilities.py`, `gune_routes.py:78-80,305-319`, `005_gune_universal_node_enrollment.sql:67-79` | Signed `CapabilityManifest` persisted in `gune_capability_manifests` (`UNIQUE(node_id, capability_version)`), assessed server-side (`SELF_REPORTED` vs `RUNTIME_VERIFIED` vs `HARDWARE_VERIFIED`). |
| 8 | Job dispatch, polling, ack & status | **COMPATIBLE (schema gap)** | `gune_routes.py:287-303,380-412`, `service.py:1018-1045,1279-1332,1400-1420` | Admin enqueues via `POST /api/v2/nodes/jobs` (`QUEUED`); Node polls via `POST /api/v2/nodes/heartbeat` (`LEASED`, 120s); Node submits signed `POST /api/v2/nodes/jobs/ack` (`ACKED`); status queried via `GET /api/v2/nodes/jobs/{job_id}`. **Gap:** no `job_type` allowlist or payload schema validation on `POST /api/v2/nodes/jobs`. |
| 9 | Supported job types & payload schemas | **CRITICAL MISMATCH** | `gune_routes.py:94-99`, `scripts/run_federation_node_agent.py:42-48` | See Section 2 (Critical Job Allowlist Check) below. |
| 10 | Lease expiration & retry behavior | **PARTIAL / RISK** | `service.py:1024,1422-1470`, `gune_routes.py:414-422`, `vercel.json` | `sweep_stale_nodes_and_leases()` requeues expired `LEASED` jobs (`leased_until_epoch < now`) to `QUEUED` and marks silent nodes `DEGRADED`. **Gaps:** (a) no `attempt_count` / `max_attempts` / dead-letter `FAILED` cap (infinite retry loop risk); (b) no Vercel Cron in `vercel.json` triggers `/maintenance/sweep-stale` automatically. |
| 11 | Node Registry persistent storage | **VERIFIED** | `enrollment/storage.py:160-280`, `005_gune_universal_node_enrollment.sql`, `007_supabase_enable_rls.sql` | Pooled PostgreSQL (`psycopg`, `connect_timeout=5`, `prepare_threshold=None` for port `6543`); RLS `FORCE` + `REVOKE ALL FROM anon, authenticated`; fails closed on `/tmp` when `GAJAHMADA_REQUIRE_DURABLE_STORAGE=1`. |
| 12 | Job queue persistence across Vercel cold starts | **VERIFIED (when Postgres configured)** | `005_gune_universal_node_enrollment.sql:131-145`, `service.py:1018-1035` | `gune_serverless_jobs` lives in central Supabase PostgreSQL with `UNIQUE(idempotency_key)` and survives Vercel cold starts. **Risk:** if `GAJAHMADA_REQUIRE_DURABLE_STORAGE` is not `1` and DB fails, `/tmp` SQLite would lose jobs. |
| 13 | Replay protection & signature verification | **VERIFIED** | `service.py:553-620,965-990,1315-1330`, `gune_routes.py:109-120` | Single-use challenge nonces (`consumed=1`); heartbeat `±300s` timestamp skew check + Ed25519 signature; job ack Ed25519 signature + idempotent `ACKED` replay; query-param credentials rejected (`400`). **Note:** Heartbeat does not track per-timestamp nonce replay within the 300s window (idempotent update only, low impact). |
| 14 | Credential revocation & key rotation | **VERIFIED** | `gune_routes.py:321-348`, `service.py:720-765,1200-1275` | `POST /api/v2/nodes/credential/renew` rotates with grace period; `POST /api/v2/nodes/credential/revoke` revokes active credentials and transitions node to `REVOKED`; Ed25519 key rotation supported via `rotation_certificate` + `gune_identity_rotations`. |
| 15 | Windows Agent reconnection & recovery | **PARTIAL** | `scripts/run_federation_node_agent.py`, `vercel_adapter.py:212-230` | `FileBackedVault` persists `NODE_API_KEY` across restarts on Windows disk. **Gap:** If Node 2 restarts while `QUARANTINED`, `enroll_or_resume()` returns `ACTIVE` from vault and subsequent heartbeat fails with `403 NODE_NOT_OPERATIONAL` until Admin approves (agent loop catches and logs warning, then recovers automatically once approved). Node 2's own `gajahmada_ai/node_agent/` recovery is `UNVERIFIED_ON_NODE_1_HOST`. |

---

## 2. Critical Job Allowlist Check

### Observed Job Types
| Job Type | Node 1 Control Plane (`POST /api/v2/nodes/jobs`) | Node 1 Runner (`scripts/run_federation_node_agent.py:42-48`) | Node 2 Worker (Reported) | Compatibility |
|---|---|---|---|---|
| `health_ping` | Accepted (unvalidated string) | **Supported** | **Supported** | **COMPATIBLE** |
| `capability_refresh` | Accepted (unvalidated string) | **Supported** | **NOT SUPPORTED** | **NAMING MISMATCH** |
| `capability_probe` | Accepted (unvalidated string) | **NOT SUPPORTED** | **Supported** | **NAMING MISMATCH** |
| `symbolic_eval` | Accepted (unvalidated string) | **NOT SUPPORTED** | **Supported** | **UNSUPPORTED ON NODE 1 / UNVALIDATED SCHEMA** |

### Authoritative Job Contract Determination
- **Authority Rule:** Node 1 Central Control Plane (`gune_routes.py` + `service.py`) MUST define and enforce the single authoritative `ALLOWED_FEDERATION_JOB_TYPES` enum and strict per-type payload Pydantic schemas before enqueueing into `gune_serverless_jobs`.
- **Naming Mismatch Resolution Required (DO NOT auto-expand without approval):**
  - Unify `capability_refresh` vs `capability_probe` to **one canonical name** (recommended: `capability_probe`, read-only hardware/runtime probe, or `capability_refresh` if triggering `PUT /api/v2/nodes/capabilities`) across BOTH Node 1 and Node 2.
  - Decide explicitly whether `symbolic_eval` belongs in the Phase 1 allowlist: if approved, define a strict deterministic, non-`eval()`, bounded-expression payload schema on Node 1 **before** enabling it (never allow arbitrary Python `eval()`/`exec()`).

---

## 3. Security Verification Checklist

| Security Requirement | Status on Node 1 | Evidence |
|---|---|---|
| Node 2 private key remains local | **VERIFIED BY DESIGN** | `gune_enrollments` stores only `ed25519_pubkey`; `NodeIdentity` generates independent keypair per host (`crypto.py:55-90`). |
| No Node 1 credentials copied to Node 2 | **VERIFIED IN DOCS / MANUAL OPS CHECK** | `.env.example:73-88` separates Node 1 vs Node 2 env vars. Operator must ensure local `/home/hoed/gajahmada/node_key.pem` is never copied to Node 2. |
| Node Agent cannot access Supabase `service_role` | **VERIFIED BY DESIGN** | Node 2 communicates exclusively via outbound HTTPS to `/api/v2/nodes/*`; `007_supabase_enable_rls.sql` revokes `anon`/`authenticated`. |
| Admin approval does not grant unnecessary scopes | **VERIFIED** | `approve_node()` unlocks only server-assessed `authorized_scopes_json` (never client-requested admin/database scopes). |
| Node 2 cannot execute arbitrary shell commands | **VERIFIED IN NODE 1 RUNNER** (`UNVERIFIED_ON_NODE_1_HOST` for Node 2 fork) | `run_federation_node_agent.py:42-48` uses explicit allowlist without `subprocess`/`os.system`. Node 2 `gajahmada_ai/node_agent/` must be verified directly on Node 2 host. |
| Node 2 remains quarantined until authorized | **VERIFIED WHEN ENV SET** | Active when `GAJAHMADA_GUNE_REQUIRE_ADMIN_APPROVAL=1` is set on Node 1 Vercel (`service.py:660-664`). **Risk:** defaults to `"0"` if env var is omitted! |
| Node 1 production & BumbleCore 300M training unaffected | **VERIFIED** | Zero code/config/training/DB modifications made during this audit. |

---

## 4. Production Deployment Blockers & Recommended Corrections

### Production Blockers (Must Fix Before Production Node 2 Rollout)
1. **Unify Job Allowlist & Add Server-Side Validation on Node 1 (`HIGH`):** Enforce an explicit `ALLOWED_FEDERATION_JOB_TYPES` allowlist + strict payload schemas in `POST /api/v2/nodes/jobs` (`gune_routes.py`) and resolve `capability_refresh` vs `capability_probe` (and `symbolic_eval` safety/schema) consistently with Node 2.
2. **Set `GAJAHMADA_GUNE_REQUIRE_ADMIN_APPROVAL=1` & `GAJAHMADA_REQUIRE_DURABLE_STORAGE=1` on Node 1 Vercel (`HIGH`):** Prevents unapproved external nodes from auto-activating and prevents ephemeral `/tmp` fallback.
3. **Add Authority Pinning & Receipt Signature Verification in `VercelNodeAdapter` (`HIGH`):** Validate `chal["issuer_node_id"] == expected_authority_node_id` and verify `enrollment_receipt.signature` with Node 1's pinned Ed25519 public key.
4. **Cross-Audit Node 2 Repository (`HIGH`):** Run the companion read-only audit directly on the Node 2 Windows repository (`gajahmada_ai/node_agent/`, CLI, PowerShell scripts, `tests/node_agent/test_windows_node_agent.py`) to produce `reports/NODE_2_NODE_1_INTEGRATION_CONSISTENCY.md` and verify zero `eval()`/shell execution and exact payload parity.

### Non-Blocking Recommended Hardening
5. **Fix `VercelNodeAdapter.enroll_or_resume()` Vault State (`MEDIUM`):** Query `GET /api/v2/nodes/status/{node_id}` (or persist actual `state` in vault) instead of hardcoding `"state": "ACTIVE"` on vault resume.
6. **Add Job Retry Cap (`attempt_count` / `max_attempts`) + Scheduled Stale Sweep (`MEDIUM`):** Prevent infinite requeue loops in `gune_serverless_jobs` and schedule `POST /api/v2/nodes/maintenance/sweep-stale`.
7. **Persist `health_metrics` & Refresh Receipt on `approve_node()` (`LOW`):** Store heartbeat `health_metrics` in `gune_enrollments` and re-sign `receipt_json` when transitioning `QUARANTINED → ACTIVE`.
