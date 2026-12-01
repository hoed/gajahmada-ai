# GajahMada AI — Memory Security Model (`MEMORY_SECURITY_MODEL.md`)

## Maturity Classification
- **Canonical Immutable `AccessContext` (`gajahmada_ai/security/context.py`):** **IMPLEMENTED AND TESTED**
- **Direct `MemoryManager.retrieve()` Scope Authorization (`memory/authorization.py`):** **IMPLEMENTED AND TESTED**
- **9 Visibility Scopes (`PRIVATE`, `SESSION`, `AGENT`, `ORGANIZATION`, `LOCAL`, `SHARED`, `DISTRIBUTED_SHARED`, `COLLECTIVE`, `PUBLIC`):** **IMPLEMENTED AND TESTED**
- **Isolated Short-Term Dialogue Memory (`conversation/memory.py`):** **IMPLEMENTED AND TESTED**
- **GIP/2.0 Quorum Replication, Persistence & Read-After-Write Consistency (`memory/distributed.py`):** **IMPLEMENTED AND MULTI-NODE TESTED**
- **X25519 Recipient-Wrapped Encrypted Snapshots & Encrypted-at-Rest Vault (`survival/state.py`):** **IMPLEMENTED AND MULTI-NODE TESTED**
- **Centralized Secret, URL & Snapshot Key Log Redaction (`security/logging.py`):** **IMPLEMENTED AND TESTED**

## Enforcement Boundaries
Authorization is enforced at **both** the API layer and directly inside `MemoryManager.retrieve()`, `HybridKnowledgeRetriever.retrieve()`, and `SupabaseKnowledgeStore` (`COLLECTIVE`-filtered `match_knowledge` RPC):
- **Fail-Closed Default:** Missing `AccessContext` never grants access to `PRIVATE`, `SESSION`, `AGENT`, or `ORGANIZATION` records. Unauthenticated `/ai/chat` calls are strictly read-only.
- **Dialogue vs. Persistent Memory Separation:** `ConversationMemoryStore` holds bounded short-term chat turns keyed by `SHA-256(actor | session_id)` in RAM only and never writes user conversations into shared RAG or persistent SQLite tiers.
- **Cross-User / Session / Agent / Org Isolation:** `PRIVATE` requires matching `owner_actor_id`; `SESSION` requires `session_id`; `AGENT` (including `SurvivalMemory` episodes for `survival_agent`) requires `agent_id`; `ORGANIZATION` requires `organization_id` (or `admin`).
- **Distributed Quorum & Snapshot Integrity:** `DistributedMemoryReplicator` persists envelopes & replay nonces to SQLite WAL (`distributed_memory.db`), blocks `PRIVATE`/`SESSION`/`AGENT` outbound replication, requires Ed25519 `MEM_REPLICATE_ACK` receipts from distinct non-revoked `TRUSTED` peers (`min_quorum = 3`), enforces read-after-write consistency + deterministic LWW tie-breaking; survival snapshots (`StateSerializer`) wrap per-recipient `AES-256-GCM` keys via `X25519-HKDF-SHA256`, enforce strict pure-JSON anti-code-execution validation, and persist at rest inside encrypted `RefugeGuestVault`.
- **Log Hygiene:** `CentralizedSecurityLogger`, `MEMORY_ACCESS_DENIED` audit records, and `LifecycleObservabilityLogger` scrub private prompts, credentials, infrastructure URLs, and snapshot encryption/wrapped-DEK keys while hashing non-role actor IDs.
