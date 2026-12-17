# GUNE — Test & Verification Report (`GUNE_TEST_REPORT.md`)

## 1. Executed Test Suites & Real Evidence

| Check / Suite | Scope | Result |
| :--- | :--- | :--- |
| `tests/enrollment/test_gune_suite.py` (`test_a`..`test_defg`) | Categories A–G: Ed25519 challenge/replay/expiry/rotation, GDPACS type-aware scopes + orphan denial + signed offline claims + server-side model health, 6-thread concurrent enrollment + multi-instance restart + deployment replacement + stale heartbeat, 7-category capabilities + false Vercel GPU quarantine + capability downgrade, `VercelNodeAdapter` cold start + job queue, GIP operation auth + replay + protocol mismatch, SSRF + secret redaction | **4 passed, 0 failed** |
| `tests/enrollment/test_gune_multinode_live.py` | **Real Multi-Node Live HTTP Process Test:** Spawns Central Uvicorn OS process, Vercel-mode Fork OS process (`VERCEL=1` + `GAJAHMADA_NODE_PRIVATE_KEY_B64`), and Dedicated Server OS process over real TCP/HTTP; kills & restarts Central OS process; verifies persistence, `GIP_VERIFY` auth, blocked unauthorized `GIP_KNOWLEDGE` write, cold-start vault resume, credential rotation (old key `401`), deployment replacement (`dpl_vercel_fork_v1 -> dpl_vercel_fork_v2` with 2 total nodes), and revocation (`401`) | **1 passed, 0 failed** |
| `tests/security/test_gdpacs_suite.py` | Full GDPACS regression suite (CSPRNG, redaction, rotation/grace, PQC, node/model pairing, offline cache, FastAPI 400/429, inference server, 2-process workers) | **12 passed, 0 failed** |
| `VERCEL=1` cold-start check | `server.get_runtime_context()` with zero `torch` import | **`VERCEL_GUNE_OK`** |
| `node --check interface/html/app.js interface/html/gdpacs.js` | Frontend JS syntax validation | **PASS (exit 0)** |

## 2. Honest Distinction of Verification Status

- **Implemented & Unit/Integration Tested:** All GUNE core modules, GDPACS Phase 1 fixes, `/api/v2/nodes/*` routes, `VercelNodeAdapter`, PostgreSQL + SQLite WAL persistence layer, and `GIP/2.0` per-operation authorization.
- **Runtime Verified:** Real multi-process TCP/HTTP enrollment across 3 independent OS processes (including Central OS process restart and `VERCEL=1` fork cold-start/redeploy), plus `VERCEL=1` ASGI runtime initialization.
- **Not Yet Live-Verified Externally:**
  - Live PostgreSQL (`psycopg`) connection against an external managed Postgres server (SQL adapter and pooling are implemented; local verification ran on SQLite WAL).
  - Live browser UI click-through on the `UNIVERSAL NODES (GUNE)` tab and live external Vercel cloud deployment (this sandbox has no outbound internet/Vercel deploy credentials).
