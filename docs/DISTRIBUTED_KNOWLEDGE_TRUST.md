# GajahMada AI — Distributed Knowledge Trust (`DISTRIBUTED_KNOWLEDGE_TRUST.md`)

## Maturity Classification
- **GIP/2.0 Signed Envelopes & SQLite WAL Replay Protection (`gip_replay.db`):** **IMPLEMENTED AND TESTED**
- **`PeerTrustState` Lifecycle (`UNKNOWN → PENDING → AUTHENTICATED → TRUSTED → REVOKED`):** **IMPLEMENTED AND TESTED**
- **`SignedKnowledgeEnvelope` & Organization-Level Independence (`network/signed_knowledge.py`):** **IMPLEMENTED AND TESTED**
- **Multi-Organization `FederationRegistry` & Ed25519 `node_attestations`:** **IMPLEMENTED AND TESTED**
- **Opt-In Peer Refuge Consent (`survival/scout.py`) & `IntelligenceLedger` / PoI `CreditLedger` (`blockchain/`):** **IMPLEMENTED AND TESTED**
- **WAN `libp2p` QUIC Transport & BFT Replicated Finality:** **PLANNED**

## Trust & Governance Principles
- **Key Ownership ≠ Network Trust:** A valid Ed25519 signature proves cryptographic authorship, NOT refuge consent, peer trust, or organizational independence.
- **Sybil-Resistant Attestation Counting:** Multiple public keys belonging to the same `organization_id` count as **1** independent operator in `count_independent_operators()`.
- **Explicit Refuge Consent & Geographic Bound:** `PeerConsentConfig` defaults to `allow_refuge: false`; `NodeScout` and `SurvivalAgent` reject unconsented, untrusted, under-provisioned, or out-of-jurisdiction (`!= "ID"`) peers and enforce owner human approval + unconditional kill switch (`POST /api/v2/survival/shutdown`).
- **Honest Ledger Classification & PoI Reputation:** `AIBlockchain` Schema v2, `IntelligenceLedger`, and `CreditLedger` form a **tamper-evident hash-chained Ed25519-signed event ledger** (not a public BFT consensus blockchain), providing deterministic Proof-of-Intelligence credit balances and bounded discovery/retrieval reputation multipliers.
