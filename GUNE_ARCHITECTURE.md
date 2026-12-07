# GUNE — Architecture (`GUNE_ARCHITECTURE.md`)

**Project:** GajahMada Universal Node Enrollment (GUNE)  
**Enrollment Policy:** `AUTOMATIC` (eligibility-gated; never blind trust)  
**Contribution Policy:** `ALL — CAPABILITY-BASED`  
**Implementation Status:** `Implemented`, `Tested`, `Runtime verified` (multi-process local HTTP/GIP & `VERCEL=1` cold start).

---

## 1. Architectural Role

GUNE (`gajahmada_ai/enrollment/`) is the orchestration layer that enables any independent GajahMada fork (on Vercel, local computers, dedicated servers, GPU servers, or cloud infrastructure) to automatically enroll into the distributed network without replacing existing subsystems:

- **Ed25519 (`gajahmada_ai/security/crypto.py`):** Cryptographic node identity & proof-of-possession.
- **GDPACS (`gajahmada_ai/security/gdpacs/`):** Credential generation, domain-separated hashing, scope enforcement, rotation, revocation, and signed offline policy/claim verification.
- **Node Registry (`gdpacs_node_registry` + `gune_enrollments`):** Authoritative persistent node & deployment registry.
- **GIP (`gajahmada_ai/network/discovery.py`, `protocol.py`, `v2_routes.py`):** Authenticated node-to-node communication.
- **GCID & ModelRouter (`security/gdpacs/pairing.py`, `neural/router.py`):** Controlled model access and runtime routing.

```text
Independent GitHub Fork (Vercel / Local / Server / GPU / Cloud)
        │
        ▼  (Outbound HTTPS / VercelNodeAdapter)
POST /api/v2/nodes/enroll
        │
        ▼  (11-State Machine: REQUESTED -> CHALLENGE_ISSUED)
Single-Use Ed25519 Challenge + Deployment Binding
        │
        ▼  POST /api/v2/nodes/verify
Ed25519 Proof-of-Possession + Signed Capability Manifest Assessment
        │
        ▼  Automatic Eligibility Policy (ELIGIBLE | QUARANTINED | REJECTED)
Transactional Node & Deployment Registry Registration
        │
        ▼  GDPACS NODE_API_KEY Issuance (Shown Once, Hashed in DB)
GIP Peer Registration (PeerDiscoveryRegistry + gune_gip_peers)
        │
        ▼
ACTIVE NODE + Signed Enrollment Receipt + Signed Offline Claims
```

## 2. Module Layout

- `gajahmada_ai/enrollment/__init__.py` — Package exports.
- `gajahmada_ai/enrollment/storage.py` — `GUNEPersistentStore` (SQLite WAL `BEGIN IMMEDIATE` & pooled PostgreSQL via `psycopg` for migration `004` + `005`).
- `gajahmada_ai/enrollment/capabilities.py` — `CapabilityManifest`, `detect_local_capability_manifest`, `CapabilityAssessor`.
- `gajahmada_ai/enrollment/service.py` — `GUNEService` (11-state enrollment, automatic activation with compensating rollback, heartbeat, capability updates, renewal, suspension, revocation, durable serverless job queue).
- `gajahmada_ai/enrollment/vercel_adapter.py` — `VercelNodeAdapter` & `FileBackedVault`.
- `gajahmada_ai/api/gune_routes.py` — `/api/v2/nodes/*` FastAPI endpoints.
- `gajahmada_ai/storage/migrations/005_gune_universal_node_enrollment.sql` — 8 persistent GUNE/service tables.
