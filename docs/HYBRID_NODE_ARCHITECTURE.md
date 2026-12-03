# GajahMada AI — Hybrid Bitcoin Intelligence Network Architecture

## Layered Architecture Diagram

```mermaid
flowchart TB
    subgraph LayerA["Layer A — GajahMada Control Plane (Lightweight / Vercel-Compatible)"]
        API["FastAPI REST Gateway (/ai, /api/v2/*, /api/v2/bitcoin/*)"]
        UI["Responsive Web UI & Dashboard (Graceful Degradation)"]
        AUTH["RBAC + GIP-ID MetaMask SIWE + Centralized Log Redaction"]
    end

    subgraph LayerB["Layer B — Native Intelligence Engine (Isolated from Bitcoin)"]
        GNNM["GNNM / BumbleCore-300M Inference & Gateway"]
        RAG["Hybrid Knowledge (SQLite WAL + FAISS + GKDS + World Facts)"]
        AWI["Automatic Web Intelligence (AWI)"]
        FL["Federated Learning Coordinator (Feature-Flagged)"]
    end

    subgraph LayerC["Layer C — Collective Intelligence Network (Primary Protocol: GIP/2.0)"]
        ED["Ed25519 NodeIdentity (Authoritative Node ID)"]
        GIP["GIP/2.0 Signed Messaging + PersistentNonceStore"]
        DISC["PeerDiscoveryRegistry (Legacy + Optional Bitcoin Metadata)"]
        POI["IntelligenceLedger + CreditLedger (Internal PoI Credits Only)"]
    end

    subgraph LayerD["Layer D — Optional Hybrid Bitcoin Infrastructure (Default: Disabled)"]
        RPC["BitcoinRPCClient (.cookie / rpcauth, Local-Only Default)"]
        MON["BitcoinNodeMonitor (Regtest/Testnet/Mainnet Guard)"]
        IDB["BitcoinIdentityBindingService (BIP-322 / verifymsg <-> Ed25519)"]
        ANC["BitcoinAnchoringService (38B OP_RETURN + ConfirmationTracker)"]
        SET["BitcoinSettlementService (Idempotent Quotes + Tx Verifier)"]
        BTC["External Bitcoin Core Node (Internal Docker Network)"]
    end

    API --> LayerB
    API --> LayerC
    API --> LayerD
    UI --> API
    AUTH --> API
    GIP --> ED
    GIP --> DISC
    IDB -. "Non-Custodial Binding" .-> ED
    DISC -. "Optional Capability Metadata" .-> MON
    ANC --> RPC
    SET --> RPC
    MON --> RPC
    RPC --> BTC
```

## Non-Negotiable Architectural Boundaries

1. **GIP/2.0 vs Bitcoin:** GIP/2.0 carries all node-to-node intelligence, discovery, and memory quorum messages. Bitcoin carries only optional identity references, 38-byte `OP_RETURN` integrity commitments, and external payment settlement verification.
2. **Ed25519 vs Bitcoin Wallet vs EVM SIWE:** Ed25519 (`NodeIdentity`) remains the sole authoritative node identity. Bitcoin wallet bindings (`gajahmada_ai/bitcoin/identity_binding.py`) and MetaMask SIWE (`gajahmada_ai/security/gip_id.py`) are independent, non-custodial adapters.
3. **Internal PoI Credits vs Bitcoin:** `CreditLedger` (`INTERNAL_POI_COMPUTE_CREDIT`) is strictly internal compute accounting and is never represented as redeemable Bitcoin or cryptocurrency.
4. **Off-Chain Sovereignty:** Full model weights, private legal documents, datasets, and sensitive knowledge are never written to Bitcoin.
