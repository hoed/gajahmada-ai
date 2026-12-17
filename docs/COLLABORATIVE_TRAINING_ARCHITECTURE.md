# GAJAHMADA AI — AUTOMATIC COLLABORATIVE TRAINING ARCHITECTURE (`Phase 4`)

**Modules:** `gajahmada_ai/learning/collaborative.py`, `gajahmada_ai/learning/node_agent.py`, `gajahmada_ai/learning/safetensors_aggregation.py`, `gajahmada_ai/api/collaborative_routes.py`, `gajahmada_ai/learning/federated.py`

---

## 1. Architecture Overview

1. **Control Plane vs Compute Plane Separation:**
   - The FastAPI server (`gajahmada_ai/api/server.py`, Vercel-compatible) exposes `/api/v2/collaborative/*` for node registration, round management, signed job claims, heartbeats, and lease reaping.
   - Heavy local training, Safetensors delta computation, and independent validation run on compute nodes (CPU or GPU) via `NodeTrainingAgent` and `CollaborativeTrainingCoordinator`.
2. **Persistent Job Queue (SQLite WAL):**
   - `collab_nodes`, `collab_rounds`, `collab_jobs`, `collab_updates`, `collab_chunk_uploads`, `collab_nonces`, and `collab_audit_log` survive coordinator restarts without relying on ephemeral FastAPI `BackgroundTasks`.
   - Lease timeouts (`reap_expired_leases()`) automatically detect disconnected/crashed nodes and reschedule jobs (`RETRY_PENDING` up to `max_retries`).
3. **Binary Safetensors Transport & 5 Aggregation Strategies:**
   - Updates are computed as binary `.safetensors` deltas (with `.safetensors.gz` gzip compression and chunked upload assembly) rather than JSON float arrays.
   - Supports `fedavg`, `fedprox`, `coordinate_median`, `trimmed_mean`, and `validation_weighted`.
4. **Security, Quarantine & Ledger Integration:**
   - Ed25519 signed jobs (`expires_at_epoch`, `job_nonce`, `coordinator_signature`) and Ed25519 signed node requests (`nonce` replay protection, timestamp window, rate limiting).
   - Unvalidated updates land in `quarantine/` and must pass binary Safetensors structural/NaN/Inf/L2-norm checks + independent validation before moving to `ACCEPTED`.
   - Accepted steps and aggregated model versions are recorded in `ContributionTracker` (`TRAINING_STEPS`) and `AIBlockchain` (`MODEL_VERSION_CHANGED`).
