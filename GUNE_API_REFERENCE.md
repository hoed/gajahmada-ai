# GUNE — API Reference (`GUNE_API_REFERENCE.md`)

**Status:** `Implemented`, `Tested`, `Runtime verified`.  
**Router:** `gajahmada_ai/api/gune_routes.py` (prefix `/api/v2/nodes`).  
All endpoints forbid credentials in URL query parameters (`HTTP 400 QUERY_PARAM_CREDENTIAL_FORBIDDEN`) and enforce per-IP sliding-window rate limiting (`HTTP 429`).

| Method & Path | Auth | Purpose |
| :--- | :--- | :--- |
| `POST /api/v2/nodes/enroll` & `/challenge` | Public (Ed25519 challenge) | Request automatic fork enrollment; returns `enrollment_id` and single-use `challenge` (`nonce`, `expires_at_epoch`). Rejects `status="ACTIVE"`. |
| `POST /api/v2/nodes/verify` | Ed25519 signature | Verify challenge proof-of-possession + signed `CapabilityManifest`; runs automatic policy, issues one-time `NODE_API_KEY`, registers Node & GIP peer, returns signed `enrollment_receipt`. |
| `GET /api/v2/nodes/status` & `/status/{node_id}` | Admin/Operator or bound `NODE_API_KEY` | Returns node metadata, provenance tier, capabilities, credential status (never raw secret), health, & receipt. |
| `GET /api/v2/nodes/history` | Admin/Operator or bound `NODE_API_KEY` | Returns hash-chained `gune_enrollment_history` events. |
| `POST /api/v2/nodes/heartbeat` | `NODE_API_KEY` (`node:heartbeat`) + Ed25519 sig | Updates `last_heartbeat_epoch`, recovers `DEGRADED -> ACTIVE`, and leases queued `gune_serverless_jobs`. |
| `POST /api/v2/nodes/jobs/ack` | `NODE_API_KEY` (`node:heartbeat`) + Ed25519 sig | Idempotently acknowledges a serverless job. |
| `PUT /api/v2/nodes/capabilities` | `NODE_API_KEY` (`node:heartbeat`) + signed manifest | Updates capabilities (requires higher `capability_version`; downgrades scopes immediately). |
| `POST /api/v2/nodes/credential/renew` | `NODE_API_KEY` (`node:heartbeat`) | Rotates bound `NODE_API_KEY` with configurable grace period and returns new one-time key + signed offline claims. |
| `POST /api/v2/nodes/credential/revoke` | Admin/Operator or bound `NODE_API_KEY` | Revokes node, GDPACS credential, and GIP peer trust; propagates to signed policy. |
| `POST /api/v2/nodes/suspend` | Admin/Operator or bound `NODE_API_KEY` | Suspends node (`SUSPENDED`). |
| `POST /api/v2/nodes/reactivate` | Admin (`system:admin` / `admin:nodes`) | Reactivates a `SUSPENDED` node (`REVOKED` nodes require key rotation). |
