# GajahMada AI — Engineering Roadmap (`docs/ROADMAP.md`)

This document tracks **implemented capabilities** versus **gated and future milestones** across the GajahMada AI codebase. For the dedicated Survival Intelligence & Proof-of-Intelligence (PoI) specification, see [docs/SURVIVAL_ROADMAP.md](SURVIVAL_ROADMAP.md).

---

## 1. Implemented & Tested Today (`v2.8.1` — GKDS Governance, Independent Benchmarks, GIP-ID 1.0 & Automatic Web Intelligence)

| Area | Implemented Scope | Current Maturity |
| :--- | :--- | :---: |
| **Core Control Plane & Security** | FastAPI v1/v2 + Observatory/Platform/Survival routes, `AuthManager` RBAC, 9-scope `AccessContext` isolation, centralized log redaction (`security/logging.py`, including snapshot key scrubbing) with Operator & Admin Secure Debug views, DNS/IPv6/`OSError`-resilient SSRF guard, sliding-window rate limiter, Ed25519 `NodeIdentity` (+ X25519 key derivation), & thread-safe `AIBlockchain` event ledger. | **Operational** |
| **Conversational Intelligence** | 10-intent response-strategy router (`conversation/intents.py`), actor/session-isolated dialogue memory with follow-up pronoun/`-nya` resolution, heuristic native output quality gate (`quality.py`), natural-prose `ResponseComposer` with collapsible sources, `fka/prompts.chat` instruction pool (`sft_ready: false`), & curated bilingual SFT seed (`curated_sft_seed.jsonl`). | **Operational** |
| **Hybrid Retrieval & GIP/2.0 Quorum Memory** | SQLite WAL chunk ingestion, `SourceRegistry` SHA-256 lineage, BM25 + optional local `faiss-cpu` / pure-Python fallback, 252 offline reference facts, 5-tier SQLite `MemoryManager`, GIP/2.0 `DistributedMemoryReplicator` (`min_quorum = 3`, signed ACKs, SQLite WAL persistence, replay protection, read-after-write consistency, deterministic LWW), & optional `COLLECTIVE`-scoped Supabase pgvector. | **Operational (Multi-Node Verified)** |
| **Survival Intelligence & PoI Economy (Phases 1–4)** | Deterministic `SelfMonitor` & `ThreatDetector`, two-phase GIP/2.0 migration with `X25519` key wrapping + `AES-256-GCM + Ed25519` (`< 50 MB`) + signed `ACK`/`NACK` + partial rollback, encrypted-at-rest `RefugeGuestVault`, dual-side `NodeScout` consent & `["ID"]` geo checks, single-use `HumanApprovalGateway`, immediate in-flight owner kill switch, concurrency-safe PoI `ContributionTracker` + `CreditLedger`, 9 truthful runtime states, & **3-node multi-process Uvicorn E2E verification**. | **Operational (Multi-Node Verified)** |
| **GNNM Transformer, Native Inference & Gateway** | Custom PyTorch Decoder-Only Transformer (`RMSNorm + RoPE + GQA + SwiGLU`), Byte-Level BPE (`GNNMBPETokenizer`), Phase 1 split-before-tokenizer governed `GNNM-01-Tiny` checkpoint (`984,192` params, `val_loss = 4.11866`, `ppl = 61.477`), `GNNM-01-12M` (`11.24M`), standalone authenticated Inference Server (`Dockerfile.inference`), Sovereign 14-field Distributed Model Registry (`/api/v2/platform/models/distributed`), & Vercel `RemoteBumbleCoreGatewayBackend`. | **Operational (Runtime & Small Scale)** |
| **GKDS Governance, Mixture & Independent Benchmarks** | Atomic `UPSERT` 9-state SQLite WAL `GKDSRegistry` with hash-chained `gkds_audit_log` & `REVOKED` propagation, enforced `max_single_source_share = 0.40` & `separate_rag_corpus=True`, Phase 3 16-source expansion catalog (`expansion.py`), and strictly separated 3-suite independent benchmarks (`independent_benchmark.py`: Native `gnnm-01-tiny`, Held-Out Retrieval `Recall@5=1.0`, and E2E RAG separating `unsupported_claims_rate` from `fabricated_citations_rate`). | **Operational & Verified** |
| **Automatic Web Intelligence (AWI)** | 11-category `AWIQueryRouter` (`INTERNAL_FIRST`, `WEB_SEARCH_REQUIRED`, `HYBRID_INTELLIGENCE`), pluggable search adapters (`Wikipedia`, `DuckDuckGo`, `Brave`, `Tavily`, `SearXNG`), hop-by-hop SSRF-safe crawler, multi-source validator, GNNM evidence fusion, `/api/v2/awi/*`, Command Interface model selector (`GET /ai/models`), & expandable UI source cards. | **Operational & Verified** |
| **GIP-ID 1.0 Wallet Auth & Distributed Registry** | Pure-Python Keccak-256 + `secp256k1` MetaMask SIWE (`EIP-4361`), `personal_sign`, `EIP-712`, `ERC-1271` off-chain auth, independent Ed25519 multi-node binding, least-privilege RBAC, & standalone Ed25519 + owner-approved `DistributedModelRegistry` provisioning. | **Operational & Verified** |
| **HF Dataset Governance & BumbleCore 300M Pipeline** | 13-module `gnnm/data/huggingface/` governance/dedup/mixer stack, streaming pretraining + 4-format SFT (`--init-from`), 7-dim resume, & Safetensors parity export. Initial 60-step (`3,932,160`-token, `val_loss = 8.79296`) experimental checkpoint published at [`Hoedhud/GNNM_bumblecore_300m`](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m). | **Experimental (Early Training)** |
| **GIP/2.0 Peer Messaging** | Ed25519-signed point-to-point HTTPS envelopes with SQLite WAL nonce replay protection, explicit peer trust states (`PENDING` → `TRUSTED` / `REVOKED`), live contact verification (`mark_verified_contact`), and multi-organization knowledge promotion. | **Operational (Authenticated HTTPS)** |

---

## 2. Gated & Future Milestones (Not Yet Completed)

1. **Full-Budget `GNNM-BumbleCore-300M` Convergence (External GPU Compute):**
   - Scale curated 5-domain Hugging Face corpora (`Indonesian`, `Multilingual`, `Reasoning`, `Knowledge`, `Programming`) and run external GPU (`A100` / `H100` / Colab) pretraining from the 60-step checkpoint toward the `3,280,000,000`-token budget, followed by full bilingual SFT and held-out benchmark evaluation.
2. **Phase 5 Learned Survival & Neural Threat Forecasting (`gajahmada_ai/survival/memory.py`):**
   - `AGENT`-scoped episode storage, deterministic recurring-pattern detection, and whitelist-bounded (`<= 24h`) owner-validated goal proposals are active today, while **neural threat prediction remains explicitly locked (`PREREQUISITE_NOT_MET_3_28B_TOKENS`)** until Milestone 1 (`3.28B` tokens) is completed.
3. **Quantized Local CPU Serving (`ONNX` / `GGUF`):**
   - Add turnkey quantized export of converged `BumbleCore` checkpoints so low-RAM CPU hosts can run fast local neural generation without multi-GB fp32 overhead.
4. **Larger Model Families (`OPTICORE` / `TITANFORGE`):**
   - Currently implemented **solely as analytical parameter and VRAM/FLOPs estimators** (`gajahmada_ai/gnnm/resource_estimator.py`); zero trained weights exist and no training is scheduled prior to `BumbleCore 300M` convergence.
5. **WAN Peer Transport & BFT Replicated Consensus:**
   - Upgrade point-to-point HTTPS GIP/2.0 transport to NAT-traversing `libp2p` (QUIC/Noise) and BFT state consensus when multi-organization deployments move beyond trusted HTTPS peer topologies.
