<div align="center">

<img src="interface/html/logo.png" alt="GajahMada AI Logo" width="128" />

# GajahMada AI 2.0

### One Intelligence. Many Forms. — Sovereign Hybrid Knowledge & Native GNNM Platform

*Native GNNM Decoder-Only Transformer (`BUMBLECORE` · `OPTICORE` · `TITANFORGE 70B`) · Hybrid External Knowledge (`FAISS CPU` + `SQLite WAL` + BM25 + Knowledge Graph) · 5-Tier Persistent Memory · 14-Stage Cognitive & Meta-Cognitive Engine · Brain Observatory · Model Factory & Nexus Prime · GIP/2.0 Cryptographic Mesh · Tamper-Evident Local Signed Event Ledger*

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![Tests: 186 Passed](https://img.shields.io/badge/Tests-186%20Passed-brightgreen.svg)](#automated-verification--benchmarks)
[![Release: 2.6](https://img.shields.io/badge/GNNM%20BumbleCore-Release%202.6-cyan.svg)](docs/GNNM_BUMBLECORE_26_FINAL_AUDIT.md)
[![Hugging Face: BumbleCore 300M](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-BumbleCore%20300M-yellow.svg)](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m)
[![Offline First](https://img.shields.io/badge/Mode-Independent%20%26%20Offline--First-orange.svg)](#installation--quick-start)
[![Live Demo](https://img.shields.io/badge/Live-gajahmada.vercel.app-teal.svg)](https://gajahmada.vercel.app/)

[Live Node](https://gajahmada.vercel.app/) · [Hugging Face (`BumbleCore 300M`)](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m) · [Brain Observatory](https://gajahmada.vercel.app/brain) · [Model Factory](https://gajahmada.vercel.app/model-factory) · [Architecture](ARCHITECTURE.md) · [GNNM Blueprint](docs/GNNM_ARCHITECTURE.md) · [HF Dataset Pipeline](docs/GNNM_HF_DATASET_ACQUISITION_GUIDE.md) · [Training Readiness](docs/GNNM_BUMBLECORE_TRAINING_READINESS_REPORT.md) · [BumbleCore 2.6 Audit](docs/GNNM_BUMBLECORE_26_FINAL_AUDIT.md) · [Hybrid Knowledge](docs/HYBRID_KNOWLEDGE_ARCHITECTURE.md) · [Learning Pipeline](docs/GNNM_LEARNING_PIPELINE.md) · [Model Registry](docs/MODEL_REGISTRY_AND_PROMOTION.md) · [Memory Security](docs/MEMORY_SECURITY_MODEL.md) · [Vercel Free Guide](docs/VERCEL_DEPLOYMENT_GUIDE.md)

</div>

---

## Overview

**GajahMada AI** is an open-source, offline-first **Sovereign Independent Intelligence Platform** engineered without mandatory commercial AI APIs (OpenAI, Gemini, or Claude). It enforces a strict separation between **application control-plane deployment** (lightweight, Vercel Free compatible) and **large-scale native model training** (local or external GPU infrastructure, including **TITANFORGE 70B**).

At its core, GajahMada unifies **three logically separated knowledge systems** under an authorization-aware control plane:

| Knowledge System | Storage & Runtime | Update Mechanism | Core Modules |
| :--- | :--- | :--- | :--- |
| **1. Internal Knowledge** | Native **GNNM** Decoder-Only Transformer weights (`BUMBLECORE`, `OPTICORE`, `TITANFORGE`) | Isolated **Knowledge-to-Model Learning Pipeline** (Filter → Dataset → Trainer → 6-Dim Evaluation Gate → Operator Promotion) | `gajahmada_ai/gnnm/`, `gajahmada_ai/learning/`, `gajahmada_ai/neural/` |
| **2. External Knowledge** | Multi-format documents (TXT, MD, HTML, JSON, CSV, DOCX, PDF), Knowledge Graph, & 252 curated offline world/space facts via **FAISS CPU** (local/server) or `LightweightRetrievalProvider` (Vercel Free) + `SQLite WAL` (`external_knowledge.db`) | Instant ingestion & chunking **without retraining** model weights | `gajahmada_ai/knowledge/` (`providers`, `retriever`, `ingestion`, `chunker`, `embedding`, `source_registry`, `world_facts`) |
| **3. Persistent Memory** | 5-tier operational memory (`working`, `semantic`, `episodic`, `procedural`, `collective`) + browser-local `localStorage` / `IndexedDB` | Direct `AccessContext` 9-scope authorization, epistemic quarantine, & cryptographic `node_attestations` | `gajahmada_ai/memory/`, `gajahmada_ai/storage/` |

### Live Web Surface & Control Plane ([gajahmada.vercel.app](https://gajahmada.vercel.app/))

| Surface | Route(s) | Purpose |
| :--- | :--- | :--- |
| **Command Homepage** | `/` · `/chat` | Focus Command Center over fullscreen 3D Network Graph (`/`) and dedicated Sovereign Chat (`/chat`). |
| **Cyberdeck Dashboard** | `/dashboard` · `/ui` | Scrollable 8-panel operational HUD with session-scoped **`🔑 AUTH`**, **`🧠 HYBRID KNOWLEDGE`**, and **`🎓 GNNM LAB`**. |
| **Brain Observatory** | `/brain` · `/brain/{activity,knowledge,memory,reasoning,learning}` | Interactive dark neural observability console connected 100% to live `/api/v2/observatory/*` & bounded SSE `/stream`. |
| **Model Registry & Families** | `/models` · `/models/{bumblecore,opticore,titanforge,neurox,codestrike,knowtron}` | Unified 11-state Model Registry distinguishing architecture specs, verified local checkpoints, and planned specializations. |
| **Model Factory & Training** | `/model-factory` · `/training` · `/benchmarks` | Interactive architecture editor, analytical parameter calculator, GPU/VRAM resource estimator, distributed prep, & benchmark reports. |
| **Nexus Prime & Ops** | `/nexus` · `/knowledge` · `/memory` · `/infrastructure` · `/settings` · `/documentation` | Capability routing, FAISS CPU vs. lightweight provider diagnostics, browser vs. server storage status, & deployment docs. |

---

## Core Architectural Capabilities

1. **Native `GNNM` Architecture, `BumbleCore 300M` (Release 2.6) & `TITANFORGE 70B` Foundation (`gajahmada_ai/gnnm/` — see [GNNM_ARCHITECTURE.md](docs/GNNM_ARCHITECTURE.md) & [GNNM_BUMBLECORE_ARCHITECTURE.md](docs/GNNM_BUMBLECORE_ARCHITECTURE.md)):**
   - Custom PyTorch Decoder-Only Transformer (**Pre-Norm RMSNorm + RoPE + Grouped/Multi-Head Causal Attention + SwiGLU + Gradient Checkpointing + optional weight tying**) paired with lossless heap-indexed Byte-Level BPE (`GNNMBPETokenizer`, training `32,000` merges in seconds in pure Python).
   - Formalized model families: **BUMBLECORE** (`12M`, `100M`, **`300M` = `303,350,784` exact trainable params**), **OPTICORE** (`1B`, `3B`, `7B`), **TITANFORGE** (`30B`, **`70B` = `70,549,512,192` params** Dense + experimental MoE variant, `120B`), and planned specializations (**NEUROX**, **CODESTRIKE**, **KNOWTRON** — never represented as separate trained models without verified artifacts).
   - **BumbleCore 300M Release 2.6 Training Integrity, HF Dataset Acquisition & Hugging Face Checkpoint ([Hoedhud/GNNM_bumblecore_300m](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m) — see [GNNM_HF_DATASET_ACQUISITION_GUIDE.md](docs/GNNM_HF_DATASET_ACQUISITION_GUIDE.md) & [GNNM_BUMBLECORE_TRAINING_READINESS_REPORT.md](docs/GNNM_BUMBLECORE_TRAINING_READINESS_REPORT.md)):** Enforces 7 verifiable engineering pillars — (1) 3-layer **Checkpoint Trust Layer** (`checkpoint_trust.py`: PyTorch tensor/shape/dtype/NaN-Inf inspection + live SHA-256 provenance + Ed25519 signing), (2) **Exact Zero-Overshoot Token Budget**, periodic verified auto-checkpointing (`--save-every`), automatic CUDA T4 `fp16` fallback, cross-stage `--init-from` SFT weight loading, & 7-dimension **Exact Resume** (`trainer.py`), (3) **True Streaming Training Engine** (`streaming_loader.py` supporting pretraining & 4 SFT conversation schemas), (4) **13-Module Hugging Face Dataset Acquisition & Governance Pipeline** (`gajahmada_ai/gnnm/data/huggingface/`: Hub discovery, 6-tier license validation, sealed `ReviewerApprovalEvidence`, 9-state SQLite WAL `HuggingFaceDatasetRegistry`, quality/SimHash dedup, official `GNNMBPETokenizer` accounting, `3.2768B`-token `WeightedDatasetMixer` with 35% dominance cap, & Ed25519 multi-node distributed shard curation), (5) **Dataset Manifest & Split-Leakage Verification** (`dataset_governance.py`, `dataset_manifest.py`), (6) **15-Case Bilingual Independent Benchmark Suite** (`evaluation.py`), and (7) **Zero-Hardcoded Evidence-Based Release Gates A–G** (`gate_evidence.py`) + **Hardened Safetensors/Native HF Export** (`export.py`, `max_logit_diff = 0.0`). An initial GPU-pretrained checkpoint (`global_step = 50`, `3,276,800` Wikipedia ID+EN `CC-BY-SA-4.0` tokens, `val_loss = 9.03479`, `TRAINED_WITH_PROVENANCE`) is published on Hugging Face; because multi-GB weights are not bundled inside Git or Vercel Free, a fresh checkout without `./models/bumblecore-300m/` honestly reports `PRETRAINING_STATUS = NOT_STARTED` (`blocked_at_gate = GATE_C_PRETRAINING_CHECKPOINT_VALIDATED`) until the verified checkpoint is present locally.
   - Pure-Python **Resource Estimator** (`resource_estimator.py`) computing theoretical FP32/BF16/FP16/INT8/INT4 memory, AdamW sharded VRAM, FLOPs, and GPU cluster sizing with zero GPUs, plus **Distributed Training Preparation** (`distributed_prep.py`) for external DDP/FSDP/TP/PP clusters (strictly blocked from executing inside Vercel Free).
   - Verified local CPU checkpoints: `GNNM-01-Tiny` (`918,656` params) and `GNNM-01-12M` (`11,243,520` params). When no weights are loaded, the platform honestly reports `NATIVE MODEL INFERENCE: UNAVAILABLE IN CURRENT RUNTIME`.

2. **Hybrid External Knowledge, Preserved FAISS CPU & Answer Relevance Gate (`gajahmada_ai/knowledge/` & `cognition/` — see [HYBRID_KNOWLEDGE_ARCHITECTURE.md](docs/HYBRID_KNOWLEDGE_ARCHITECTURE.md)):**
   - **FAISS CPU Preserved (`providers.py`):** `FaissLocalProvider` and `FaissArtifactProvider` preserve FAISS CPU `IndexFlatL2` for local/server deployments, while `LightweightRetrievalProvider` provides an honest, non-FAISS pure-Python fallback on Vercel Free (`INCOMPATIBLE_RUNTIME` reported transparently for FAISS on serverless).
   - **10-Step Ingestion & Embedding Governance:** Multi-format ingestion into `SQLite WAL` (`external_knowledge.db`) with `SourceRegistry` SHA-256 lineage, strict encoder compatibility checks, and immutable per-request `TokenBudgetContextBuilder` wrapping retrieved data in `<untrusted_retrieved_data>` delimiters.
   - **Question–Answer Relevance Gate & Curated Offline Fact Base:** `answer_relevance.py` verifies that candidate answers genuinely address question focus terms (ordinals, dates, numbers, qualifiers) before responding, backed by `world_facts.py` (252 stable Indonesia, world, science, and space facts) and honest abstention when data is absent.

3. **14-Stage Cognitive & Meta-Cognitive Engine + Nexus Prime (`gajahmada_ai/cognition/`, `reasoning/`, `platform/nexus.py`):**
   - Combines deterministic `SymbolicReasoner` (AST math & logic), `EvidenceReasoner`, `ContradictionDetector`, `MetacognitiveCritic`, and `MetaCognitiveOrchestrator` (8 meta-cognitive intents querying temporal `LearningEventTracker` history and distinguishing `RETRIEVED`, `STORED`, `VERIFIED`, `TRAINED`, and `INTERNALIZED` knowledge).
   - **Nexus Prime (`platform/nexus.py`)** handles lightweight Vercel-compatible capability routing, provider selection, and task metadata while preserving clean `PLANNED` interfaces for future multi-node distributed orchestration.

4. **Strict-Integrity Learning Pipeline & Unified 11-State Model Registry (`gajahmada_ai/learning/`, `platform/model_factory.py` — see [GNNM_LEARNING_PIPELINE.md](docs/GNNM_LEARNING_PIPELINE.md) & [MODEL_REGISTRY_AND_PROMOTION.md](docs/MODEL_REGISTRY_AND_PROMOTION.md)):**
   - Completely decoupled from live chat and ingestion. `TrainingKnowledgeFilter` rejects unverified, disputed, unlicensed, or injection-tainted records; `KnowledgeToModelPipeline` enforces strict P0 statuses (`CHECKPOINT_MISSING`, `TRAINING_NOT_EXECUTED`, `CHECKPOINT_INVALID`, `EVALUATION_FAILED`, `APPROVED`); `ModelEvaluationGate` (`gm-eval-v2.1`) runs 6-dimension + leakage gates; `GNNMModelRegistry` performs live SHA-256 verification and atomic `ModelRouter` promotion/rollback.
   - Unified Platform Registry tracks all 11 lifecycle states (`PLANNED` → `PRODUCTION` / `DEPRECATED`), reconciled against actual on-disk artifacts.

5. **Security Hardening, Edge Protection & Tamper-Evident Ledger (`gajahmada_ai/security/`, `api/http_utils.py`, `blockchain/` — see [MEMORY_SECURITY_MODEL.md](docs/MEMORY_SECURITY_MODEL.md) & [SECURITY_AUDIT.md](docs/SECURITY_AUDIT.md)):**
   - **Canonical `AccessContext` & 9-Scope Memory Isolation:** Fail-closed authorization across `PRIVATE`, `SESSION`, `AGENT`, `ORGANIZATION`, `LOCAL`, `SHARED`, `DISTRIBUTED_SHARED`, `COLLECTIVE`, and `PUBLIC`.
   - **Zero Cross-User Leakage & Anti-Poisoning:** Anonymous `/ai/chat` never writes into shared legacy RAG (`docs.json`); `/knowledge/stats`, `/knowledge/search`, `/node/config`, and `/node/logs` redact private/sensitive fields for non-admins; `/ai/embedding` bounds unauthenticated input (`4096` chars).
   - **Edge & Cryptographic Controls:** Trusted-proxy IP resolution (`http_utils.py`), auto-pruning `SlidingWindowRateLimiter`, bounded SSE streams (`3`/IP, `50` global), fail-closed Ed25519 `NodeIdentity` (`0600`), SQLite WAL GIP/2.0 replay guard, and tamper-evident Schema v2 local signed event ledger.

---

## System Architecture

```mermaid
flowchart TD
    UI["Web Control Plane & Brain Observatory<br/>(/ · /chat · /dashboard · /brain/* · /models/* · /model-factory · /nexus)"]
    UI --> NX["Nexus Prime Orchestrator & FastAPI Control Plane<br/>(Trusted-Proxy Rate Limit · AccessContext · Bounded SSE)"]

    NX --> COG["14-Stage Cognitive & Meta-Cognitive Pipeline<br/>Intent · Relevance Gate · Symbolic · Evidence · Critic"]
    NX --> MF["Model Factory & Unified 11-State Registry<br/>BUMBLECORE · OPTICORE · TITANFORGE 70B · Resource Estimator"]

    COG --> HKC["HybridKnowledgeController & GNNMKnowledgeAdapter<br/>KnowledgeAccessPolicy · TokenBudgetContextBuilder"]
    HKC --> PROV["RetrievalProviderRegistry<br/>FaissLocalProvider (Local/Server) · LightweightRetrievalProvider (Vercel)"]
    HKC --> MEM["5-Tier MemoryManager + Optional Supabase pgvector<br/>+ Browser localStorage / IndexedDB"]
    HKC --> MR["ModelRouter -> PyTorchNativeBackend (Local/External)<br/>(Honest UNAVAILABLE Banner on Vercel Free)"]

    subgraph ISOLATED["Offline / External GPU Training Plane (Never Executed on Vercel Free)"]
        FILT["TrainingKnowledgeFilter"] --> DSB["KnowledgeDatasetBuilder (Pretrain / SFT)"]
        DSB --> TRN["KnowledgeToModelPipeline & DistributedPrep (FSDP/TP/PP)"]
        TRN --> GATE["6-Dim EvaluationGate"] --> REG["GNNMModelRegistry (SHA-256 + Atomic Rollback)"]
    end

    COG --> SEC["Sovereign Foundation<br/>Ed25519 NodeIdentity · GIP/2.0 (SQLite WAL Replay) · Signed Event Ledger"]
```

### Meta-Cognitive vs. Factual Query Orchestration

```mermaid
flowchart LR
    UQ["User Query + AccessContext"] --> IC["IntentClassifier"]
    IC --> CHK{"Meta-Cognitive Query?"}

    CHK -->|"YES (8 Meta Intents)"| TR["LearningEventTracker<br/>Temporal Query (SQLite WAL)"]
    TR --> KS["5-State Knowledge Inspection<br/>RETRIEVED · STORED · VERIFIED · TRAINED · INTERNALIZED"]
    KS --> MS["MetaCognitiveOrchestrator<br/>Honest Synthesis (No RAG Override)"]

    CHK -->|"NO (Factual / Math / Logic)"| HK["HybridKnowledgeController<br/>FAISS / BM25 + KG + Memory + World Facts"]
    HK --> RG["Answer Relevance Gate & Immutable TokenBudgetContext"]
    RG --> MR["ModelRouter + 14-Stage Cognitive Pipeline"]
```

### Model Governance & Promotion Lifecycle

```mermaid
stateDiagram-v2
    [*] --> PLANNED
    PLANNED --> ARCHITECTURE_DESIGNED
    ARCHITECTURE_DESIGNED --> CONFIGURATION_VALIDATED
    CONFIGURATION_VALIDATED --> DATASET_PREPARATION
    DATASET_PREPARATION --> READY_FOR_TRAINING
    READY_FOR_TRAINING --> TRAINING : External / Local PyTorch Runtime Only
    TRAINING --> TRAINING_COMPLETED : Real Training + SHA-256 + Smoke Check OK
    TRAINING_COMPLETED --> EVALUATION : 6-Dim ModelEvaluationGate (gm-eval-v2.1)
    EVALUATION --> APPROVED : All Gates Passed (No Leakage / Regression)
    APPROVED --> PRODUCTION : Operator Approved + Atomic Runtime Switch
    PRODUCTION --> DEPRECATED : Superseded / Controlled Rollback
```

### Repository Structure

```text
gajahmada/
├── main.py                              # ASGI entry point (Localhost Uvicorn & Vercel Free)
├── config.yaml                          # Node, bootstrap peer, & native GNNM configuration
├── configs/bumblecore_300m.yaml         # Canonical BumbleCore 300M Release 2.6 config (3.2768B token budget)
├── configs/bumblecore_dataset_mix.yaml  # Canonical 5-category HF dataset mix (30% ID, 25% Multi, 20% Know, 15% Reas, 10% Code)
├── vercel.json                          # Vercel Free routing (@vercel/python + @vercel/static)
├── requirements.txt                     # Lightweight Vercel-compatible dependencies (<50MB; zero torch/FAISS)
├── requirements-local.txt               # Optional local runtime packages (faiss-cpu, torch, etc.)
├── ARCHITECTURE.md                      # Cohesive system, hybrid knowledge, & security architecture
├── docs/
│   ├── VERCEL_DEPLOYMENT_GUIDE.md       # Complete Vercel Free deployment & Hobby plan guide
│   ├── GNNM_ARCHITECTURE.md             # GNNM families (BUMBLECORE/OPTICORE/TITANFORGE 70B)
│   ├── GNNM_BUMBLECORE_ARCHITECTURE.md  # BumbleCore 300M exact 303.35M spec & Release 2.6 modules
│   ├── GNNM_HF_DATASET_ACQUISITION_GUIDE.md # 13-module Hugging Face dataset acquisition, governance & mixer guide
│   ├── GNNM_BUMBLECORE_TRAINING_READINESS_REPORT.md # Release 2.6 20-point readiness & external GPU execution plan
│   ├── GNNM_BUMBLECORE_DATA_GOVERNANCE.md # Strict dataset separation, SQLite WAL streaming, & manifest verification
│   ├── GNNM_BUMBLECORE_TRAINING_GUIDE.md  # Preflight, smoke validation, full GPU pretraining/SFT, & export parity
│   ├── GNNM_BUMBLECORE_26_EVALUATION.md   # 3-level evaluation & 15-case bilingual independent benchmark suite
│   ├── GNNM_BUMBLECORE_26_HUGGINGFACE.md  # Hardened HF export, Model Card validation, & recursive safety scan
│   ├── GNNM_BUMBLECORE_26_FINAL_AUDIT.md  # Release 2.6 Training Integrity Hardening audit & test evidence
│   ├── GNNM_BUMBLECORE_26_RELEASE_CHECKLIST.md # Release 2.6 remediation checklist (Gates A-G)
│   ├── HYBRID_KNOWLEDGE_ARCHITECTURE.md # Three-system hybrid knowledge, FAISS providers, & relevance gate
│   ├── MODEL_REGISTRY_AND_PROMOTION.md  # Unified 11-state registry, SHA-256 checks, & atomic rollback
│   ├── GNNM_LEARNING_PIPELINE.md        # Strict P0 training integrity & checkpoint validation
│   ├── MEMORY_SECURITY_MODEL.md         # Canonical AccessContext & 9-scope direct authorization
│   ├── EMBEDDING_ARCHITECTURE.md        # Hash/heuristic/learned embedding governance & migration
│   ├── EVALUATION_FRAMEWORK.md          # 6-dimension EvaluationGate (gm-eval-v2.1) & leakage checks
│   ├── DISTRIBUTED_KNOWLEDGE_TRUST.md   # SignedKnowledgeEnvelope & org-level independence
│   ├── GIP_2_0_RFC.md                   # Formal GIP/2.0 wire protocol specification
│   ├── BENCHMARK_REPORT.json            # Reproducible Stages 1-5 benchmark report
│   └── SECURITY_AUDIT.md                # Security controls & remediation matrix
├── gajahmada_ai/
│   ├── gnnm/                            # Transformer (RMSNorm/RoPE/GQA/SwiGLU/GC), BPE, exact-budget trainer, resource_estimator, distributed_prep
│   │   ├── bumblecore/                  # Release 2.6: architecture, checkpoint_trust, streaming_loader, dataset_governance, evaluation, export, gate_evidence
│   │   └── data/huggingface/            # 13-module HF acquisition, license governance, 9-state registry, quality/dedup, BPE counter, mixer & shard pipeline
│   ├── platform/                        # Unified Model Registry / Model Factory (model_factory.py) & Nexus Prime (nexus.py)
│   ├── knowledge/                       # HybridKnowledgeController, providers.py (FAISS CPU + fallback), retriever, ingestion, world_facts
│   ├── learning/                        # TrainingKnowledgeFilter, DatasetBuilder, TrainingPipeline, EvaluationGate, ModelRegistry, Events
│   ├── memory/ & storage/               # 5-tier MemoryManager, 9-scope Authorization, SQLite WAL, optional Supabase pgvector
│   ├── neural/                          # ModelRouter, PyTorchNativeBackend, OnnxBackend
│   ├── cognition/ & reasoning/          # 14-stage CognitiveReasoningPipeline, answer_relevance, MetaCognitiveOrchestrator, Symbolic/Evidence
│   ├── agents/ & execution/             # Planner, Researcher, Analyst, Verifier, Bounded Scheduler
│   ├── network/ & blockchain/           # GIP/2.0 (SQLite WAL replay), FederationRegistry, QuorumConsensus, Schema v2 Signed Event Ledger
│   ├── security/                        # AccessContext, AuthManager, NodeIdentity (0600 Ed25519), RateLimiter, Observability
│   └── api/                             # server.py, v2_routes.py, observatory_routes.py, platform_routes.py, http_utils.py
├── interface/html/                      # Homepage (/), Cyberdeck (/dashboard), Brain Observatory (/brain*), Platform Pages (platform.html/js)
├── notebooks/                           # Ready-to-run Google Colab GPU training & HF release notebook (train_bumblecore_300m_colab.ipynb)
├── scripts/ & sdk/                      # Dataset prep, cloud GPU runner, fail-closed HF release CLI, GIP stress harness, benchmarks, & Python SDK
└── tests/                               # 186 Automated Tests (+ 6 PyTorch acceptance suites in .venv312) across gnnm, platform, security, knowledge, cognition, memory, learning, network, integration
```

---

## Installation & Quick Start

### Prerequisites

| Requirement | Minimum | Recommended |
| :--- | :--- | :--- |
| **OS** | Linux, macOS, or Windows 10/11 | Ubuntu 22.04+ / Debian / macOS |
| **Python** | Python `3.10+` | Python `3.12` (for prebuilt PyTorch & FAISS CPU wheels) |
| **RAM / Disk** | 2 GB RAM · 500 MB free disk | 8 GB+ RAM · 2 GB+ disk (for local GNNM checkpoints) |

### Step 1 — Clone & Standard Offline Install (Zero External APIs)

```bash
git clone https://github.com/hoed/gajahmada-ai.git
cd gajahmada-ai

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

# Launch the sovereign node (default port 8000)
./run.sh                         # Windows: run.bat
```

Open in your browser:
- **Homepage:** `http://localhost:8000/` · **Chat:** `http://localhost:8000/chat`
- **Cyberdeck Dashboard:** `http://localhost:8000/dashboard`
- **Brain Observatory:** `http://localhost:8000/brain` (and `/brain/{activity,knowledge,memory,reasoning,learning}`)
- **Model Registry & Model Factory:** `http://localhost:8000/models` · `http://localhost:8000/model-factory`
- **Nexus Prime & Docs:** `http://localhost:8000/nexus` · `http://localhost:8000/docs`

### Step 2 — Optional Local PyTorch (`GNNM`) & `FAISS CPU` Runtime

```bash
uv venv --python 3.12 .venv312
uv pip install --python .venv312/bin/python -r requirements.txt
uv pip install --python .venv312/bin/python torch --index-url https://download.pytorch.org/whl/cpu
# Optional local FAISS CPU vector search:
uv pip install --python .venv312/bin/python faiss-cpu numpy

# Train a verified local GNNM checkpoint from scratch:
.venv312/bin/python scripts/train_gnnm.py --preset GNNM-01-Tiny --steps 80 --sft-steps 40
```

### Step 3 — Operator Authentication (`🔑 AUTH`) & Optional Environment Variables

On first boot, a 256-bit admin key is saved to `knowledge_store/admin_api.key` (`0600`). Paste it into **`🔑 AUTH`** in the web header (stored only in browser `sessionStorage`) or pass `-H "X-API-Key: <key>"` via API. See `.env.example` for optional `SUPABASE_*`, `GAJAHMADA_ALLOWED_ORIGINS`, `GAJAHMADA_TRUST_PROXY`, and `GM_*` feature flags.

### Step 4 — Optional Serverless Deployment (Vercel Free)

See **[docs/VERCEL_DEPLOYMENT_GUIDE.md](docs/VERCEL_DEPLOYMENT_GUIDE.md)** for full instructions, environment variables, storage persistence notices, and the **Vercel Hobby personal/non-commercial plan** requirement.

---

## REST API Surface

| Surface | Key Endpoints | Auth | Purpose |
| :--- | :--- | :---: | :--- |
| **Platform Control Plane** | `GET /api/v2/platform/{status,models,models/{family},bumblecore,providers,nexus,benchmarks}`, `GET /api/v2/platform/factory/{estimator,distributed-plan}`, `POST /api/v2/platform/factory/validate` | Public | Vercel runtime status, unified 11-state Model Registry, BumbleCore 300M Release 2.6 evidence-based gates & actual telemetry, TITANFORGE 70B estimator, FAISS provider status, & Nexus Prime. |
| **Brain Observatory** | `GET /api/v2/observatory/{overview,brain,cognition,knowledge/graph,memory,learning,datasets,models,agents,nodes,events,stream}` & `GET /api/v2/observatory/requests/{id}/trace` | Scope / RBAC | Real-time subsystem & HF dataset governance telemetry (zero `HF_TOKEN` exposure), paginated KG & 9-scope memory, bounded SSE stream, & RBAC-gated traces. |
| **Intelligence & Memory** | `GET /api/v2/intelligence/diagnose`, `POST /api/v2/intelligence/ask`, `GET/POST /api/v2/memory`, `GET /api/v2/reasoning` | Matrix / **Required** | 14-stage hybrid cognitive reasoning, 5-tier persistent memory, & epistemic traces. |
| **Hybrid Knowledge** | `POST /api/v2/knowledge/{ingest,hybrid-search,promote/{id}}`, `GET /api/v2/knowledge/sources` | Matrix / **Required** | 10-step SQLite WAL ingestion, authorized hybrid search, source registry, & attestation promotion. |
| **Learning & Registry** | `GET /api/v2/learning/registry`, `POST /api/v2/learning/{train,promote/{ver},rollback}` | **Required** | Isolated GNNM training pipeline, 6-dim evaluation gate, & atomic checkpoint promotion/rollback. |
| **Mesh, Agents & Legacy v1** | `/api/v2/network/gip`, `/api/v2/federation`, `/api/v2/agents`, `/ai/chat`, `/knowledge/{stats,search}`, `/node/{info,config,logs,chain}` | RBAC / Redacted | GIP/2.0 cryptographic mesh, bounded agents, & backward-compatible v1 endpoints with anonymous redaction. |

---

## Automated Verification & Benchmarks

```bash
python3 -m pytest -q
python3 scripts/run_ecosystem_benchmarks.py
```

| Test Suite | Coverage | Location | Result |
| :--- | :--- | :--- | :---: |
| **GNNM BumbleCore 300M Release 2.6 & HF Dataset Pipeline (52 + 6 PyTorch)** | Checkpoint Trust Layer, zero-overshoot exact token budget, true streaming engine, 13-module HF dataset discovery/license/registry/quality/dedup/BPE-counter/mixer/distributed-shard pipeline, cross-stage `--init-from` 4-format SFT, 7-dim exact resume, 15-case bilingual benchmark, Release Gates A–G, HF export parity, & Vercel Free / `HF_TOKEN` redaction guards. | `tests/gnnm/` | ✅ **PASSED** |
| **Platform, Model Factory & TITANFORGE 70B (30)** | Dense (`70,549,512,192`) & MoE exact param accounting, 5-precision Resource Estimator, Distributed Prep Vercel guard, FAISS CPU vs. Lightweight fallback, 11-state Registry, Nexus Prime, simulated `VERCEL=1` mode, & all 24 HTML routes. | `tests/platform/` | ✅ **PASSED** |
| **Security, Edge Hardening & Audit Rounds 1–3 (35)** | Zero anonymous RAG poisoning/leakage, redacted `/node/config` & `/node/logs`, bounded `/ai/embedding`, trusted-proxy IP resolution, rate-limit pruning, SSE caps, 9-scope `AccessContext`, signing oracle removal, persistent replay guard, & ledger recovery. | `tests/security/` | ✅ **PASSED** |
| **Hybrid Knowledge & World Facts (22)** | Chunker, offline embeddings + migration, token-budget context & injection defense, SQLite WAL persistence, 252 curated world/space facts, & GSC sitemap validation. | `tests/knowledge/` | ✅ **PASSED** |
| **Cognitive, Relevance Gate, Meta-Cognitive & Memory (17)** | 14-stage pipeline, Stage 2 neural-off 100%, question–answer relevance gate, 8 meta-cognitive temporal intents, & 5-tier memory persistence/versioning. | `tests/cognition/`, `tests/memory/` | ✅ **PASSED** |
| **Core, GNNM Native Model & Learning Pipeline (14)** | Offline boot, analytical param counts, lossless BPE, SFT masking, `TrainingKnowledgeFilter`, `ModelEvaluationGate`, & `GNNMModelRegistry` promotion/rollback. | `tests/unit/`, `tests/learning/` | ✅ **PASSED** |
| **Brain Observatory, API Compat, SDK, GIP & Benchmarks (16)** | `/brain` UI & `/api/v2/observatory/*` RBAC/pagination, 2/3/10/100-node GIP stress & federation, official Python SDK, & live benchmarks. | `tests/integration/`, `tests/network/`, `tests/benchmarks/` | ✅ **PASSED** |

**Total:** **186 passed, 0 failed, 7 skipped** (`python3 -m pytest -q` on Python 3.14 without `torch`), plus **all 6 PyTorch acceptance suites passing in `.venv312`** (`test_checkpoint_trust_layer.py`, `test_exact_token_budget.py`, `test_streaming_training_engine.py`, `test_exact_resume_reproducibility.py`, `test_hf_export_hardening.py`, `test_hf_dataset_batch6_training_integration.py`) and clean `node --check` on `brain.js` and `platform.js`.

### Verified GNNM Training Loss Progression (From-Scratch CPU Runs)

```mermaid
xychart-beta
    title "GNNM Pretrain & SFT Loss Progression (docs/BENCHMARK_REPORT.json)"
    x-axis ["Pretrain Start", "Pretrain End", "SFT End"]
    y-axis "Cross-Entropy Loss" 3.0 --> 8.0
    line "GNNM-01-Tiny (918K)" [6.27, 5.21, 3.92]
    line "GNNM-01-12M (11.24M)" [7.44, 7.12, 6.84]
```

### Verified Ecosystem Benchmark Latency (`docs/BENCHMARK_REPORT.json`)

```mermaid
xychart-beta
    title "Measured Subsystem & Multi-Node GIP Latency (ms)"
    x-axis ["Neural-Off S2", "3-Node GIP", "10-Node GIP", "100-Node Quorum", "SDK Round-Trip"]
    y-axis "Elapsed Time (ms)" 0 --> 350
    bar [111.2, 122.9, 298.8, 41.0, 299.7]
```

---

## Roadmap & Future Infrastructure

- **Operational Today (Verified):** Native `GNNM-01-Tiny` & `GNNM-01-12M` local checkpoints, **GNNM BumbleCore 300M (`303,350,784` params)** Release 2.6 hardened GPU training pipeline & initial verified Hugging Face checkpoint ([Hoedhud/GNNM_bumblecore_300m](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m)), 14-stage Cognitive + Meta-Cognitive Engine, Hybrid Knowledge (`FAISS CPU` local + `LightweightRetrievalProvider` Vercel), 5-Tier Memory, Brain Observatory, Model Factory & `TITANFORGE 70B` analytical software foundation, Nexus Prime lightweight routing, GIP/2.0 mesh, and Official Python SDK.
- **Ongoing & Planned External GPU Compute (Separated from Vercel Free):** Continued `3.2768B`-token pretraining convergence, SFT stage, and Gate E held-out benchmark progression for `BumbleCore 300M` via `--resume auto`, plus external multi-GPU FSDP/TP/PP training clusters for `OPTICORE` (`1B–7B`) and `TITANFORGE` (`30B / 70B / 120B+`), dedicated native GNNM inference serving, permanent multi-node GIP/2.0 federation, and federated learning.

---

## Contributing & License

Contributions, security audits, multilingual corpora, and benchmark PRs are welcome at **[github.com/hoed/gajahmada-ai](https://github.com/hoed/gajahmada-ai)**. Licensed under the **[MIT License](LICENSE)**.
