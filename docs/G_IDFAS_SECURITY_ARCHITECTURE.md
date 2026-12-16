# G-IDFAS — GajahMada Intrusion Detection, Firewall & Real-Time Security Alert System

**Status:** Implemented (Phase 3 & 4 Validated) · **Rollout Default:** `ALERT_ONLY` (Gradual: `DETECTION_ONLY` → `ALERT_ONLY` → `CONTROLLED` → `FULL`)

---

## 1. Architecture Overview

```
Cloudflare Edge (WAF / Security Events / Signed Webhook)
         │
         ▼
Layer 2: G-IDFAS Event Normalizer (`detection.py`) ◄── Origin HTTP / API / GDPACS / GUNE / DB
         │
         ▼
Layer 3: Explainable Risk Engine (`risk_engine.py`, 0..100 + explicit reasons)
         │
         ├──► PostgreSQL / SQLite WAL Persistence (`014_g_idfas_security.sql`)
         ├──► Layer 4: Automated Response (`cloudflare.py`, TTL-bound + allowlist + rollback)
         └──► Real-Time Notifier (`notifications.py`: Telegram / Email / Discord / Admin UI)
```

---

## 2. Incident Investigation Summary (Incidents A, B, C)

| Incident | Source IP / ASN / Country | Request | Detection | Origin Status |
|---|---|---|---|---|
| **A** | `34.176.237.242` / `396982` / `CL` | `POST /` (3 Ray IDs) | `React - RCE (CVE-2025-55182)` | **NOT VULNERABLE** (`package.json` has no React/Next.js/RSC; FastAPI `POST /` returns `405`) |
| **B** | `35.203.44.64` / `396982` / `CA` | `POST /` (3 Ray IDs) | `React - RCE - CVE-2025-55182` | **NOT VULNERABLE** (Vanilla HTML/JS + FastAPI) |
| **C** | `185.177.72.66` / `211590` / `FR` | `GET /wp-config.php` (`curl/8.7.1`) | `Wordpress - File Inclusion` | **NOT VULNERABLE** (No PHP/WordPress; FastAPI returns `404`) |

---

## 3. Threat Detection Matrix & Firewall Response Policy

| Category | Rule ID | Default Severity | Rollout Enforcement |
|---|---|---|---|
| Web RCE (`CVE-2025-55182`) | `WEB_RSC_RCE_CVE_2025_55182` | `CRITICAL` | `ALERT_ONLY` → `BLOCK` (TTL 3600s) |
| Sensitive File Probing | `WEB_SENSITIVE_FILE_PROBE` | `HIGH` | `ALERT_ONLY` → `BLOCK` after 2 hits (TTL 1800s) |
| SQL Injection | `WEB_SQLI_ATTEMPT` | `HIGH` | `RATE_LIMIT` → `BLOCK` (TTL 1800s) |
| Path Traversal / LFI | `WEB_PATH_TRAVERSAL` | `HIGH` | `BLOCK` after 2 hits (TTL 1800s) |
| API Auth Abuse | `API_BRUTE_FORCE_AUTH` | `HIGH` | `RATE_LIMIT` after 5 hits (TTL 900s) |
| Node / Mesh Scope Mixing | `NODE_INVALID_PAIRING_OR_SCOPE` | `HIGH` | `BLOCK` (`model:inference` ≠ `node:*`) |
| DB / Infra Anomalies | `INFRA_DB_ANOMALY` | `HIGH` | `MONITOR` + Alert |

**Safety Guarantees:** Never blocks entire ASNs or countries from a single event; never marks an IP permanently malicious from 1 hit; preserves explicit Admin/Monitoring/Active-Node allowlist; all temporary blocks carry `expires_at` and support instant rollback via `/api/v2/admin/security/firewall/rollback/{action_id}`.

---

## 4. Environment Variables (Server-Side Only)

| Variable | Purpose | Default |
|---|---|---|
| `GAJAHMADA_GIDFAS_MODE` | `DETECTION_ONLY` \| `ALERT_ONLY` \| `CONTROLLED` \| `FULL` | `ALERT_ONLY` |
| `CLOUDFLARE_API_TOKEN` | Cloudflare API token (Zone Firewall Read/Write) | Unset |
| `CLOUDFLARE_ZONE_ID` | Cloudflare Zone ID | Unset |
| `CLOUDFLARE_WEBHOOK_SECRET` | HMAC-SHA256 secret verifying Cloudflare webhooks | Unset (fail-closed) |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | Real-time Telegram alerts | Unset |
| `SMTP_HOST` / `SMTP_PORT` / `SMTP_USER` / `SMTP_PASSWORD` / `ALERT_EMAIL_TO` | Real-time Email alerts | Unset |
| `DISCORD_WEBHOOK_URL` | Real-time Discord alerts | Unset |

---

## 5. Rollback & Operations Guide

1. **Immediate Mode Downgrade:** Set `GAJAHMADA_GIDFAS_MODE=ALERT_ONLY` or `DETECTION_ONLY` to stop automated blocking while preserving visibility.
2. **Action Rollback:** Use **Admin Console → 🚨 Security Center → Rollback** or `POST /api/v2/admin/security/firewall/rollback/{action_id}` (automatically removes the Cloudflare IP Access Rule if created).
3. **False Positive Allowlist:** `POST /api/v2/admin/security/threats/allowlist` with `{"ip": "...", "allowlisted": true, "reason": "..."}` immediately clears active blocks on that IP.
4. **Health Posture:** `/health` reports `g_idfas.security_posture` as `PROTECTED`, `DEGRADED`, `UNPROTECTED`, or `INCIDENT ACTIVE`.
