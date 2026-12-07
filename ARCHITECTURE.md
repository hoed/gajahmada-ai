# GajahMada AI — System Architecture (`ARCHITECTURE.md`)

## 1. Design Scope & Honest Runtime Boundaries

GajahMada AI separates its **lightweight Python web control plane** from **heavy PyTorch model training and inference** so the repository runs cleanly on a standard CPU or serverless deployment while connecting seamlessly to local or external GPU infrastructure:

1. **No Mandatory External LLM APIs:** Conversational routing, hybrid document retrieval, 5-tier scoped SQLite memory, deterministic survival monitoring, PoI ledger accounting, and Ed25519 signing run locally without OpenAI, Gemini, or Claude keys.
2. **Transparent Capability & Provenance Reporting:** Endpoints (`/health`, `/ai/chat`, `/api/v2/intelligence/diagnose`, `/api/v2/platform/status`, `/api/v2/survival/status`) report actual runtime state (`neural_inference_active`, `answer_origin`, `native_bumblecore_generated`, and Phase 5 `PREREQUISITE_NOT_MET_3_28B_TOKENS` status) rather than simulating converged neural generation.
3. **Strict Four-Way State Separation:** Short-term dialogue sessions (`ConversationMemoryStore`, in-memory), ingested external documents (`external_knowledge.db`), operational 5-tier memory (`gajahmada_v2.db`), and neural checkpoints (`./models/`) are stored and authorized independently. Live chat requests never mutate model weights, and unauthenticated chat requests never write to server memory, RAG, or the event ledger.
4. **Analytical Presets vs. Trained Checkpoints:** Small `GNNM-01-*` checkpoints train on the **Shared Knowledge Corpus v1.1** (`25,294` validated records across 12 domains, `manifests/v1.1.json`): `GNNM-01-Tiny` (`984,192` params, experimental `GNNM-Tiny-01-GK-v1.0-20M` trained to `20.14M` cumulative tokens, held-out benchmark `ppl 594.3 → 15.2`) and `GNNM-01-12M` (`11.24M` params, experimental [`Hoedhud/GNNM_bumblecore_12m`](https://huggingface.co/Hoedhud/GNNM_bumblecore_12m) with Apache-2.0 Model Card & `LICENSE`, trained on `Tesla T4` GPU to `19.36M` tokens, `val_ppl = 7.733`, held-out benchmark `ppl 1792.5 → 28.66`, served live to Vercel via free Gradio HF Space Gateway `deploy/hf-space/app.py` + `GAJAHMADA_HF_MODEL_REPO`); `GNNM-BumbleCore-300M` (`303,350,784` params) has an active experimental `944`-step (`32,899,072`-token, `val_loss = 5.3303`) checkpoint on Hugging Face; larger presets (`OPTICORE 1B–7B`, `TITANFORGE 30B–120B`) are **analytical parameter and VRAM/FLOPs calculators only** (`resource_estimator.py`).

---

## 2. Conversational, Cognitive & Survival Data Flow

```mermaid
flowchart LR
    REQ["HTTP Request + Credentials"] --> AUTH["AuthManager & AccessContext<br/>(9-Scope Visibility + Log Redactor)"]
    AUTH --> CONV["Conversational Layer<br/>10-Intent Router · Model Selector · Composer"]
    CONV --> PIPE["CognitiveReasoningPipeline<br/>Symbolic Math/Logic · Relevance Gate"]

    PIPE --> AWI["Automatic Web Intelligence (AWI)<br/>Query Router · Search Adapters · SSRF Crawler · Validator"]
    PIPE --> EXT["HybridKnowledgeRetriever (SQLite WAL)<br/>BM25 / Optional Local FAISS + Offline Facts"]
    PIPE --> MEM["MemoryManager & Quorum Replicator<br/>5 Tiers + Optional Supabase pgvector"]
    PIPE --> ROUTER["ModelRouter (Local PyTorch OR<br/>Remote BumbleCore HTTPS Gateway)"]
    AWI --> ROUTER

    ROUTER --> QGATE["Quality Gate & Response Composer<br/>(Natural Prose + Expandable Source Cards)"]
    QGATE --> UUAAE["U-UAAE Universal Arbitration Engine<br/>(Claim Verifier · Contradiction · 6-Dim Calibration · Final Gate)"]

    AUTH --> GIPID["GIP-ID 1.1 Universal Wallet Identity<br/>MetaMask SIWE · WalletConnect v2 · EIP-6963 · Ed25519 Nodes"]
    AUTH --> SURV["SurvivalAgent & PoI Engine<br/>Monitor · Scout · Approval · Kill Switch"]
    SURV --> LED["Signed IntelligenceLedger & CreditLedger<br/>(Hash-Chained · Ed25519 Schema v2)"]
```

### Key Runtime Contracts
- **Universal Unified Answer Arbitration Engine (`gajahmada_ai/arbitration/`):** Serves as the **mandatory, non-bypassable final decision authority** (`enforce_final_answer` + 7-point `verify_response_consistency` + buffered SSE `/api/v2/arbitration/stream`, covering `POST /ai/chat` including `legacy_style`, `POST /api/v2/intelligence/ask`, `POST /api/v2/reasoning`, and `/api/v2/arbitration/*`) across `GNNM-Tiny-01`, `GNNM-BumbleCore-12M`, `GNNM-BumbleCore-300M`, RAG, and AWI — enforcing `ACCEPT`/`REVISE`/`RETRIEVE_MORE`/`ABSTAIN`, fail-closed timeouts/exceptions, prompt-injection isolation, 6-dimensional confidence calibration with zero parameter-count bias, and quarantine-gated learning feedback (`arbitration_feedback.db`).
- **Intent Routing, Model Selection & Conversation Memory (`gajahmada_ai/conversation/`, `neural/router.py`):** Classifies turns into 10 response strategies, resolves follow-up pronouns/`-nya` clitics within actor-isolated sessions, supports selectable Command Interface models (`GET /ai/models`: `auto`, `symbolic-rules`, local GNNM checkpoints, `.gguf`, or `bumblecore-gateway`), gates incoherent early-checkpoint native output (`quality.py`), and separates expandable source cards from natural paragraph responses.
- **Automatic Web Intelligence (`gajahmada_ai/awi/`):** Routes queries across `INTERNAL_FIRST`, `WEB_SEARCH_REQUIRED`, and `HYBRID_INTELLIGENCE`; searches via pluggable adapters (`Wikipedia`, `DuckDuckGo`, `Brave`, `Tavily`, `SearXNG`); crawls with hop-by-hop SSRF/NAT64/MIME/size/`robots.txt` guards; validates source tiers (`Official`, `Government`, `Academic`, `Established News`, `Community`, `Unknown`) & cross-source conflicts; and separates ephemeral TTL evidence from GKDS-governed ingestion.
- **Retrieval Providers & Relevance Gate (`gajahmada_ai/knowledge/`, `cognition/answer_relevance.py`):** Uses `FaissLocalProvider` when `faiss-cpu` is installed locally, falling back to pure-Python `LightweightRetrievalProvider` in minimal/serverless environments, and verifies candidate passages against query focus terms (ignoring question scaffolding such as `"nama"`/`"name"`) before answering.
- **Scoped Authorization & GIP/2.0 Quorum Memory (`gajahmada_ai/security/context.py`, `memory/authorization.py`, `memory/distributed.py`):** Enforces fail-closed access checks across `PRIVATE`, `SESSION`, `AGENT`, `ORGANIZATION`, `LOCAL`, `SHARED`, `DISTRIBUTED_SHARED`, `COLLECTIVE`, and `PUBLIC`, paired with SQLite-persisted GIP/2.0 quorum writes (`min_quorum = 3`, requiring Ed25519 `MEM_REPLICATE_ACK` receipts from distinct non-revoked `TRUSTED` identities), replay-protected `replication_tx_id` logs, read-after-write consistency, and deterministic Ed25519 LWW conflict resolution.

---

## 3. Native `GNNM` Model, Inference Gateway & Dataset Pipeline

- **Transformer & Native Inference (`gajahmada_ai/gnnm/`, `inference_server/`, `neural/gateway_backend.py`):** Pre-Norm RMSNorm, RoPE, Grouped-Query Causal Attention (GQA), SwiGLU, and 32K Byte-Level BPE (`tokenizer.py`), served either in-process (`PyTorchNativeBackend`) or over authenticated HTTPS via `gajahmada_ai.inference_server` and `RemoteBumbleCoreGatewayBackend` (with DNS/HTTP circuit-breaker auto-fallback and 30-second lazy auto-reconnect).
- **Hugging Face Dataset Governance & `prompts.chat` Pool (`gnnm/data/huggingface/`, `conversation/prompts_chat.py`):**
  - **Discovery, License & Registry:** `hub_client.py`, `dataset_discovery.py`, `dataset_downloader.py`, `license_validator.py`, and 9-state SQLite WAL `dataset_registry.py`.
  - **Curation, Mixing & SFT Seed:** `normalizer.py`, `language_classifier.py`, `quality_filter.py`, `deduplicator.py` (SHA-256 + 64-bit SimHash), `token_counter.py`, `dataset_mixer.py`, `dataset_manifest.py`, prompt-only `fka/prompts.chat` instruction analysis (`sft_ready: false`), and curated bilingual ID/EN seed pairs (`datasets/conversational/curated_sft_seed.jsonl`).
- **Training, Recovery, Evaluation & Quality (`gnnm/train.py`, `trainer.py`, `recovery.py`, `evaluation/`, `governance.py`, `quality.py`, `learning/collaborative.py`):** Streaming JSONL pretraining and SFT with `-100` prompt masking, zero-overshoot token accounting, atomic 20-item checkpointing (`exact_resume` / `best_effort_resume` / `weights_only_resume`), O(1) byte-offset stream recovery, standalone 7-suite (`A–G`) `IndependentModelEvaluator`, 22-field source-level `DatasetGovernanceRegistry` with 12-step approval pipeline, persistent SQLite WAL `CollaborativeTrainingCoordinator` + binary Safetensors aggregation (`fedavg`, `fedprox`, `coordinate_median`, `trimmed_mean`, `validation_weighted`), and 12-point quality gate + 11-stage `ModelReleaseLifecycleManager` with mandatory operator approval.

---

## 4. Survival Intelligence, PoI Ledger & Security Controls

- **Unified Training Survival Core & Bitcoin Resilience (`gajahmada_ai/survival/`, `gajahmada_ai/integration/`, `gajahmada_ai/bitcoin/`):** `UnifiedTrainingSurvivalCore` (`survival_core.py`) connects `NodeSurvivalManager`, `TrainingJobScheduler`, `TrainingRecoveryManager`, `DatasetContinuityManager`, and `ModelTrainingAdapterRegistry` (`GNNM-Tiny-01`, `BumbleCore-12M`, `BumbleCore-300M`) with `BitcoinIntegrationBridge` (`bitcoin_bridge.py`). Bitcoin acts strictly as an optional external commitment, BIP-322 wallet-ownership, and settlement layer (`GAJAHMADA_BITCOIN_ENABLED=false` by default) using compact 38-byte `GMA1` `OP_RETURN` anchors (`BC`, `MC`, `DM`, `DG`, `TR`, `AU`, `ER`, `QG`, `RA`, `ML`, `SR`), persistent retry queues with exponential backoff on RPC outage, and chain-reorg invalidation — while local training, collaborative rounds, and checkpoint recovery continue operating normally when Bitcoin Core is offline or disabled.
- **Hardened Survival Migration & Owner Supremacy (`gajahmada_ai/survival/`):** Deterministic `SelfMonitor` and `ThreatDetector` (`NOMINAL`/`WARNING`/`CRITICAL`/`TERMINAL`) paired with two-phase authenticated GIP/2.0 state transfers (`X25519-HKDF-SHA256-AES256GCM` recipient-specific key wrapping + `ZLIB` + `Ed25519`, `< 50 MB`), strict pure-JSON anti-code-execution validation, signed `TRANSFER_ACK`/`NACK` & `COMMIT_ACK` receipts, automatic `SPLIT` partial-failure rollback, encrypted-at-rest `RefugeGuestVault` recovery, dual-side `NodeScout` opt-in (`survival.allow_refuge: true` required) & `["ID"]` geo checks, single-use `HumanApprovalGateway` (`300s` safe-stay timeout), immediate in-flight `hard`/`soft` owner kill switch (`POST /api/v2/survival/shutdown`), and 9 truthful runtime states (`LOCAL_ONLY`..`KILL_SWITCH_ACTIVE` — remote peer availability never inferred from local registration). Phase 5 neural forecasting in `survival/memory.py` remains strictly locked until `BumbleCore-300M` completes its `3.28B`-token budget.
- **Tamper-Evident Ledger & Concurrent PoI Accounting (`gajahmada_ai/blockchain/`):** `AIBlockchain` (Schema v2 canonical JSON + Ed25519 signatures, thread-safe `RLock`) is extended by `IntelligenceLedger`, persistent Ed25519-signed SQLite WAL `ContributionTracker` (unique `contribution_id` + evidence verification), and concurrency-safe `CreditLedger` (idempotent `REWARD_ISSUED`, atomic anti-double-spend `CREDIT_SPENT`, and auditable `REWARD_REVERSED` / `CREDIT_ADJUSTED` events using internal `INTERNAL_POI_COMPUTE_CREDIT` accounting units). *(Explicitly classified as a tamper-evident signed event ledger, not a public BFT consensus chain.)*
- **GUNE Universal Node Enrollment & GDPACS (`gajahmada_ai/enrollment/`, `gajahmada_ai/security/gdpacs/`, `api/gune_routes.py`, `api/gdpacs_routes.py`, `migrations/004_*.sql`, `005_*.sql`):** Automatic, capability-based enrollment for independent GitHub forks (Vercel, local, server, GPU, cloud) reusing Ed25519 `NodeIdentity`, GDPACS credential issuance (`gm_node_`/`gm_model_`/`gm_service_`/`gm_admin_`/`gm_deploy_` with strict namespace & active registry binding), signed 7-category `CapabilityManifest`s with anti-spoofing quarantine, `GUNEPersistentStore` (SQLite WAL & pooled PostgreSQL), `VercelNodeAdapter` (outbound HTTPS + durable vault + job queue), GIP/2.0 per-operation authorization, Ed25519-signed offline policy/claims caching (`DistributedAuthPolicyCache`), PQC readiness interfaces (`ML-DSA`/`ML-KEM`, `quantum_safe_claim: false`), and unified UI modal (`🔐 PAIRING & KEYS` + `UNIVERSAL NODES (GUNE)`).
- **3D Luminous Brain Network & Dashboard (`interface/html/app.js`, `index.html`):** Real-time 3D cortical/cerebellum/brainstem neural visualization on Home & Dashboard that rotates slowly when idle and accelerates with per-node glowing pulses during active inference (`setBrainThinking(true)`).
- **Centralized Log Redaction, Supabase RLS & SSRF Hardening (`gajahmada_ai/security/`):** `CentralizedSecurityLogger` (`logging.py`) scrubs credentials, tokens, DB strings, Supabase URLs, and survival snapshot keys across Operator (`GET /node/logs`) and audited Admin Secure Debug (`GET /node/logs/debug`) views; Dashboard logs render via DOM `textContent` (no `innerHTML`). `supabase/schema.sql` enforces RLS and `visibility = 'COLLECTIVE'` inside `match_knowledge`. `ssrf.py` blocks private/metadata IPs, DNS rebinding, `OSError` resolver faults, and HTTP redirects.

---

## 5. Deployment Modes

| Mode | Persistence | Neural Inference & Training | Intended Use |
| :--- | :--- | :--- | :--- |
| **Local Python / Server** | Local SQLite WAL (`knowledge_store/`) + optional Supabase pgvector | Optional local PyTorch (`GNNM-01-*`, `BumbleCore 300M`) & optional `faiss-cpu` | Development, self-hosted sovereign node, small CPU training |
| **Dedicated Inference Node (Docker / Tunnel)** | Stateless checkpoint mount (`./models:/app/models:ro`, non-root `appuser`) | Authenticated `BumbleCore` Native Inference API (`Dockerfile.inference` + fail-closed Cloudflare Tunnel launcher) | Serving native `BumbleCore` over HTTPS to Vercel or remote clients |
| **External CUDA GPU / Colab** | Google Drive / persistent volume | Full `BumbleCore 300M` streaming pretraining, SFT, & Safetensors export | Model training & checkpoint export ([`notebooks/train_bumblecore_300m_id5_colab.ipynb`](notebooks/train_bumblecore_300m_id5_colab.ipynb)) |
| **Vercel Free Serverless** | Ephemeral `/tmp` SQLite (or optional external Supabase pgvector) | No local `torch`/`faiss` (`<50 MB` bundle); connects optionally to remote BumbleCore Gateway with instant auto-fallback | Public Control Plane, Conversational UI, Brain Observatory, & Survival Status |
