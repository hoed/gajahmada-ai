# GUNE — Enrollment Protocol (`GUNE_ENROLLMENT_PROTOCOL.md`)

**Status:** `Implemented`, `Tested`, `Runtime verified`.

## 1. 11-State Enrollment Machine

`REQUESTED` → `CHALLENGE_ISSUED` → `IDENTITY_VERIFIED` → `ASSESSMENT_PENDING` → (`ELIGIBLE` | `QUARANTINED` | `REJECTED`) → `ACTIVE` → (`DEGRADED` | `SUSPENDED` | `REVOKED`).

- Client-supplied `status="ACTIVE"` is rejected with HTTP `400` (`CLIENT_ACTIVE_STATUS_FORBIDDEN`).
- Every state transition is recorded in hash-chained `gune_enrollment_history`.

## 2. Step-by-Step Handshake

1. **Challenge Request (`POST /api/v2/nodes/enroll`):**
   - Node submits `node_id` (= `ed25519_pubkey`), `deployment_id`, `runtime_environment`, `software_version` (`2.x`), `gip_version` (`GIP/2.0`), `gdpacs_version` (`1.0`/`1.1`), and optional fork metadata (`upstream_repo`, `fork_repo`, `git_commit_sha`, `deployment_url`).
   - Central checks: valid 32-byte Ed25519 key, not Central's own key, not revoked, SSRF-safe `deployment_url`, unique `deployment_id` (same `node_id` with new `deployment_id` is allowed to re-challenge for deployment replacement).
   - Central issues `challenge_id`, 256-bit random `nonce`, `expires_at_epoch` (`+300s`), `issuer_node_id`.
2. **Ed25519 Proof-of-Possession & Activation (`POST /api/v2/nodes/verify`):**
   - Node signs `build_gune_challenge_payload(challenge_id, nonce, expires_at_epoch, node_id, deployment_id, issuer_node_id)` and its `CapabilityManifest`.
   - Central atomically marks the challenge `consumed=1` **before** verifying the Ed25519 signature so failed attempts cannot replay.
   - Central evaluates the Capability Manifest, registers `gdpacs_node_registry` + `gdpacs_deployment_authorizations`, issues a `NODE_API_KEY` via GDPACS (with compensating revocation if final commit fails), registers the GIP peer, transitions the node to `ACTIVE`, and returns a one-time `api_key`, signed `enrollment_receipt`, `signed_policy`, and `signed_offline_claims`.
3. **Key Rotation:**
   - Dual-signed `NodeIdentity.rotate_key()` certificate transfers the enrollment slot to the new `node_id`, revokes the old `node_id` & old `NODE_API_KEY`, and prevents duplicate active nodes.
