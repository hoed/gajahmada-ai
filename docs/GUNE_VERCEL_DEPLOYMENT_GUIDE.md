# GUNE — Vercel Deployment Guide (`GUNE_VERCEL_DEPLOYMENT_GUIDE.md`)

**Status:** `Implemented`, `Tested`, `Runtime verified` (`VERCEL=1` cold start & simulated Vercel fork process).  
**Note:** Live deployment on an external Vercel account is not executed from this offline sandbox; see `GUNE_TEST_REPORT.md` for what was verified.

## 1. Required Server-Side Environment Variables (Vercel Fork Node)

| Variable | Required | Purpose |
| :--- | :---: | :--- |
| `VERCEL` | Yes (`1`) | Enables serverless runtime constraints (zero top-level `torch`, outbound-only GIP) |
| `GAJAHMADA_NODE_PRIVATE_KEY_B64` (or `_PEM`) | Yes | Persistent 32-byte Ed25519 private key in Vercel Project Secrets (never `/tmp`, never `NEXT_PUBLIC_*`) |
| `GAJAHMADA_GUNE_CENTRAL_URL` | Yes | Central GajahMada HTTPS URL |
| `GAJAHMADA_REGISTRY_DATABASE_URL` | Central / Durable | Shared PostgreSQL URL (`postgresql://...`) for multi-instance persistence (`GAJAHMADA_REQUIRE_DURABLE_STORAGE=1`) |
| `GAJAHMADA_GUNE_NODE_API_KEY` | Optional | Issued `gm_node_*` token stored in external vault / encrypted secret store |

## 2. Cold-Start & Deployment Replacement Flow

1. Generate an independent keypair locally (`NodeIdentity(key_path=None).export_private_key_b64()`), never copy Central's key.
2. Store it in Vercel Encrypted Environment Variables (`GAJAHMADA_NODE_PRIVATE_KEY_B64`).
3. `VercelNodeAdapter.enroll_or_resume()` uses `VERCEL_DEPLOYMENT_ID`, `VERCEL_GIT_REPO_OWNER`, and `VERCEL_GIT_COMMIT_SHA` to enroll automatically.
4. When Vercel creates a new deployment (`dpl_v2`), the same `node_id` re-verifies via Ed25519 challenge-response, updates `deployment_id` in-place without duplicating the node, and rotates its `NODE_API_KEY`.
5. Use `send_heartbeat_and_poll_jobs()` in a Vercel Cron or on-demand route to maintain `ACTIVE` liveness and acknowledge queued `gune_serverless_jobs`.
