# GajahMada AI — Distributed Knowledge Trust (`DISTRIBUTED_KNOWLEDGE_TRUST.md`)

## Maturity Classification
- **GIP/2.0 Signed Envelopes & SQLite WAL Replay Protection (`gip_replay.db`):** **IMPLEMENTED AND MULTI-NODE TESTED**
- **`PeerTrustState` Lifecycle (`UNKNOWN → PENDING → AUTHENTICATED → TRUSTED → REVOKED`) & Live Contact Verification:** **IMPLEMENTED AND MULTI-NODE TESTED**
- **`SignedKnowledgeEnvelope` & Organization-Level Independence (`network/signed_knowledge.py`):** **IMPLEMENTED AND TESTED**
- **GIP/2.0 Quorum Replication (`memory/distributed.py`), Two-Phase Migration (`survival/agent.py`), & Concurrent PoI Accounting (`blockchain/`):** **IMPLEMENTED AND MULTI-NODE TESTED**
- **WAN `libp2p` QUIC Transport & BFT Replicated Finality:** **PLANNED**

## Trust & Governance Principles
- **Key Ownership ≠ Network Trust ≠ Remote Liveliness:** A valid Ed25519 signature proves cryptographic authorship, NOT refuge consent or peer trust; local peer registration NEVER implies remote availability without a verified GIP/2.0 response (`mark_verified_contact`).
- **Sybil-Resistant Attestation Counting:** Multiple public keys belonging to the same `organization_id` count as **1** independent operator in `count_independent_operators()`.
- **Dual-Side Refuge Consent, Key Wrapping & Geographic Bound:** `PeerConsentConfig` defaults to `allow_refuge: false`; both sender and recipient independently enforce refuge consent, `["ID"]` jurisdiction, resource caps, single-use owner approval, recipient-specific `X25519-HKDF-SHA256-AES256GCM` key wrapping, and unconditional kill switch purge (`POST /api/v2/survival/shutdown`).
- **Honest Ledger Classification & Concurrent PoI Integrity:** `AIBlockchain` Schema v2, `IntelligenceLedger`, and `CreditLedger` form a **tamper-evident hash-chained Ed25519-signed event ledger** (not a public BFT consensus blockchain) with `RLock` concurrency safety, idempotent rewards, atomic anti-double-spend debits, and internal `INTERNAL_POI_COMPUTE_CREDIT` accounting.
