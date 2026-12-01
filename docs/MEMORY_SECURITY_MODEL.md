# GajahMada AI — Memory Security Model (`MEMORY_SECURITY_MODEL.md`)

## Maturity Classification
- **Canonical Immutable `AccessContext` (`gajahmada_ai/security/context.py`):** **IMPLEMENTED AND TESTED**
- **Direct `MemoryManager.retrieve()` Scope Authorization (`memory/authorization.py`):** **IMPLEMENTED AND TESTED**
- **9 Visibility Scopes (`PRIVATE`, `SESSION`, `AGENT`, `ORGANIZATION`, `LOCAL`, `SHARED`, `DISTRIBUTED_SHARED`, `COLLECTIVE`, `PUBLIC`):** **IMPLEMENTED AND TESTED**
- **Isolated Short-Term Dialogue Memory (`conversation/memory.py`):** **IMPLEMENTED AND TESTED**
- **Quorum Replication & Signed LWW (`memory/distributed.py`) + Encrypted Snapshots (`survival/state.py`):** **IMPLEMENTED AND TESTED**
- **Centralized Secret & PII Log Redaction (`security/logging.py`):** **IMPLEMENTED AND TESTED**

## Enforcement Boundaries
Authorization is enforced at **both** the API layer and directly inside `MemoryManager.retrieve()`, `HybridKnowledgeRetriever.retrieve()`, and `SupabaseKnowledgeStore` (`COLLECTIVE`-filtered `match_knowledge` RPC):
- **Fail-Closed Default:** Missing `AccessContext` never grants access to `PRIVATE`, `SESSION`, `AGENT`, or `ORGANIZATION` records. Unauthenticated `/ai/chat` calls are strictly read-only.
- **Dialogue vs. Persistent Memory Separation:** `ConversationMemoryStore` holds bounded short-term chat turns keyed by `SHA-256(actor | session_id)` in RAM only and never writes user conversations into shared RAG or persistent SQLite tiers.
- **Cross-User / Session / Agent / Org Isolation:** `PRIVATE` requires matching `owner_actor_id`; `SESSION` requires `session_id`; `AGENT` (including `SurvivalMemory` episodes for `survival_agent`) requires `agent_id`; `ORGANIZATION` requires `organization_id` (or `admin`).
- **Distributed Quorum & Snapshot Integrity:** `DistributedMemoryReplicator` verifies SHA-256 content hashes and Ed25519 signatures before resolving Last-Write-Wins conflicts (`min_quorum = 3`); survival snapshots (`StateSerializer`) are compressed, encrypted with `AES-256-GCM`, and signed with Ed25519 (`< 50 MB`).
- **Log Hygiene:** `CentralizedSecurityLogger`, `MEMORY_ACCESS_DENIED` audit records, and `LifecycleObservabilityLogger` scrub private prompts, credentials, and infrastructure URLs while hashing non-role actor IDs.
