# GUNE — GIP Integration (`GUNE_GIP_INTEGRATION.md`)

**Status:** `Implemented`, `Tested`, `Runtime verified`.

## 1. Peer Registration & Hydration

- Upon automatic activation in `GUNEService.verify_and_activate()`, the enrolled node is persisted in `gune_gip_peers` and registered in `PeerDiscoveryRegistry` (`gajahmada_ai/network/discovery.py`) with `PeerTrustState.TRUSTED` and its `authorized_operations`.
- Across multi-instance deployments or after server restarts, `GUNEService.hydrate_gip_peers()` reloads `gune_gip_peers` into `PeerDiscoveryRegistry`, preserving `REVOKED` states.

## 2. Per-Operation GIP Authorization (`api/v2_routes.py`, `enrollment/service.py`)

`POST /api/v2/network/gip` enforces:
1. `GIPProtocolValidator.validate()` (`GIP/2.0`, `+/-300s` window, Ed25519 signature, persistent `gip_replay_nonces`).
2. `GUNEService.authorize_gip_message()`:
   - Checks node is `ACTIVE` or `DEGRADED`, GIP peer is `TRUSTED` and not revoked, GDPACS credential is `ACTIVE`/`ROTATING` and unexpired, and the sender holds both the required GDPACS scope and GUNE capability operation:
     - `GIP-IDENTITY` → `node:heartbeat` + `gateway:gip`
     - `GIP-DISCOVERY` → `node:discover` + `gateway:discovery`
     - `GIP-CAPABILITY` / `GIP-VERIFY` / `GIP-CONSENSUS` → `node:communication` + `gateway:gip`
     - `GIP-SYNC` / `GIP-KNOWLEDGE` (read) → `node:knowledge:read` + `knowledge:sync`/`knowledge:retrieval`
     - `GIP-KNOWLEDGE` (`action=write|ingest|contribute|publish`) → `node:knowledge:write` + `knowledge:contribute`
     - `GIP-TASK` → `node:inference` + `inference:proxy`
3. **Serverless Mode:** Vercel forks use `communication_mode="OUTBOUND_POLLING"` (outbound HTTPS `POST /api/v2/network/gip` + polling via `POST /api/v2/nodes/heartbeat` and `POST /api/v2/nodes/jobs/ack`).
