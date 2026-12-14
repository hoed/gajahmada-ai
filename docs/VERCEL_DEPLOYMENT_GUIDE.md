# GajahMada AI — Vercel Free Deployment Guide

> **Architectural Separation Principle:**
> **Vercel Free** deploys the lightweight GajahMada AI Control Plane, Conversational UI, Brain Observatory (desktop & mobile responsive), Hybrid Knowledge & Scoped Memory API, Survival & PoI status endpoints, and Model Factory analytical estimators (`< 50 MB` Python bundle).
> **PyTorch neural execution (`GNNM-BumbleCore-300M`), GPU training, and FAISS CPU native binaries** run on dedicated local/GPU/Docker infrastructure (`Dockerfile.inference`) and connect optionally over authenticated HTTPS via `RemoteBumbleCoreGatewayBackend`.

---

## 1. Vercel Plan & Serverless Constraints
- **Vercel Hobby (Free)** is intended for personal and non-commercial deployments; upgrade or self-host for commercial workloads.
- **Serverless Constraints Respected:**
- **Lambda Size & Dependencies:** Lambda size kept well under `50 MB` (`requirements.txt` and `requirements-vercel.txt` exclude `torch`, `faiss-cpu`, `llama-cpp-python`, and `ecdsa`; GIP-ID 1.1 Keccak-256 + `secp256k1`, BIP-322 Simple, U-UAAE, and AWI run in pure Python).
  - Fast cold-start initialization (`skip_contradiction_scan=True` during trusted bootstrap seeding and DNS `OSError`-resilient gateway probing complete cold starts in `~1.4–2.5s`, well below the 10-second serverless timeout).
  - Filesystem writes inside `/tmp` are **ephemeral** unless optional external Supabase (`pgvector`) is configured.

---

## 2. Deployment Steps

1. **Connect Repository:** Import `https://github.com/hoed/gajahmada-ai` in the Vercel Dashboard.
2. **Framework Preset:** `Other` (configured automatically via `vercel.json`).
3. **Build Command:** None required (`@vercel/python` `main.py` entry point + `@vercel/static` for `sitemap.xml` and `robots.txt`).
4. **Required Paid Infrastructure:** **None** — runs standalone with Symbolic Reasoning, Conversational Routing, and Offline Reference Facts even when no external database or inference node is attached.

---

## 3. Environment Variables (Server-Side Only)

| Variable | Required? | Purpose |
| :--- | :---: | :--- |
| `VERCEL` | Auto (`1`) | Enables serverless `/tmp` storage paths, disables local PyTorch/FAISS loading, and enforces strict external-only SSRF checks. |
| `GAJAHMADA_ADMIN_API_KEY` | Recommended | Protects admin/operator endpoints (`/node/logs/debug`, `/api/v2/survival/{approve,abort,shutdown}`, `/ai/ingest`, `/node/config`). |
| `GAJAHMADA_NODE_PRIVATE_KEY_B64` | Required for GUNE Fork | Persistent 32-byte Ed25519 private key (URL-safe Base64) for independent Vercel forks enrolling via GUNE without relying on `/tmp`. |
| `GAJAHMADA_GUNE_CENTRAL_URL` | Optional | Central GajahMada HTTPS URL for `VercelNodeAdapter` automatic fork enrollment & heartbeat. |
| `GAJAHMADA_REGISTRY_DATABASE_URL` | Optional (Central) | Shared PostgreSQL URL (`postgresql://...`) for multi-instance GUNE/GDPACS persistence (`GAJAHMADA_REQUIRE_DURABLE_STORAGE=1`). |
| `DATABASE_URL` | Optional (Central) | Fallback PostgreSQL URL used by the registry when `GAJAHMADA_REGISTRY_DATABASE_URL` is unset. **Precedence warning:** the registry resolves `db_url` → `GAJAHMADA_REGISTRY_DATABASE_URL` → `DATABASE_URL` → `db_path`, so an exported `DATABASE_URL` silently overrides `GAJAHMADA_REGISTRY_DB_PATH` and any explicitly passed SQLite path. |
| `GAJAHMADA_DISABLE_DOTENV` | Optional (local/test only) | Set to `1` to skip `.env` loading entirely. The pytest suite sets this automatically so a developer `.env` can never inject production credentials into a test process. |
| `GAJAHMADA_INFERENCE_URL` | Optional | HTTPS URL of your remote `BumbleCore` Inference Node (e.g., Cloudflare Tunnel or Docker GPU server). |
| `GAJAHMADA_INFERENCE_KEY` | Optional | Shared secret (`>= 24` chars) authenticating Vercel to the remote `BumbleCore` Inference Node (never exposed to browsers or logs). |
| `GAJAHMADA_INFERENCE_URL_OPTICORE_1B` | Optional | HTTPS URL of your remote Rust `opticore-engine` node serving `gnnm-opticore-1b`. |
| `GAJAHMADA_INFERENCE_KEY_OPTICORE_1B` | Optional | Shared Bearer secret authenticating Vercel to the `OptiCore-1B` Rust gateway. |
| `GAJAHMADA_INFERENCE_MODE` | Optional | `NATIVE_WITH_KNOWLEDGE` (default hybrid + auto-fallback), `NATIVE_ONLY`, or `EXTERNAL_PROVIDER_DISABLED`. |
| `SUPABASE_URL` | Optional | Project URL for persistent PostgreSQL + `pgvector` collective knowledge & ledger sync (automatically redacted from public logs and `/health`). |
| `SUPABASE_SECRET_KEY` / `SUPABASE_PUBLISHABLE_KEY` | Optional | Server-side Supabase API key (`SUPABASE_SERVICE_ROLE_KEY` also supported; never exposed to client code). |
| `GAJAHMADA_ALLOWED_ORIGINS` | Optional | Comma-separated CORS allowlist (defaults to `localhost:8000`, `127.0.0.1:8000`, `https://gajahmada.vercel.app`). |
| `GAJAHMADA_SSE_PER_IP` / `GAJAHMADA_SSE_MAX` | Optional | Caps concurrent Observatory SSE connections (default: `3` per IP, `50` global). |
| `BRAVE_SEARCH_API_KEY` / `TAVILY_API_KEY` / `SEARXNG_BASE_URL` | Optional | Optional AWI external search providers (AWI also works out-of-the-box with Wikipedia + DuckDuckGo without API keys). |

---

## 4. Runtime Behavior & Auto-Fallback on Vercel
- **Remote BumbleCore Gateway & Circuit Breaker:** When `GAJAHMADA_INFERENCE_URL` and `GAJAHMADA_INFERENCE_KEY` are configured and reachable, Vercel forwards generation to `BumbleCore` and gates output quality via `assess_generation_quality()`. If the local PC/tunnel goes offline or DNS fails, `RemoteBumbleCoreGatewayBackend` trips a 30-second circuit breaker (`_mark_offline()`), automatically falling back to Knowledge/RAG without throwing `500` errors, and lazily reconnects (`maybe_reconnect()`) once the node returns.
- **Centralized Log Redaction:** Operator logs (`GET /node/logs`) strip `SUPABASE_URL`, tokens, headers, and filesystem paths; Admin Secure Debug logs (`GET /node/logs/debug`) require `GAJAHMADA_ADMIN_API_KEY` and record an audit trail.
- **Model Factory & Analytical Presets:** `BumbleCore 300M` release gates and `OPTICORE` / `TITANFORGE` parameter/VRAM calculators run analytically on Vercel Free; PyTorch training remains explicitly disabled in serverless mode.
