<div align="center">

<img src="interface/html/logo.png" alt="GajahMada AI Logo" width="112" />

# GajahMada AI

**Sovereign Hybrid Knowledge, Conversational Intelligence, Survival Layer & Experimental `GNNM` Transformer**

[![CI & Security Checks](https://github.com/hoed/gajahmada-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/hoed/gajahmada-ai/actions/workflows/ci.yml)
[![Release: v2.7.0](https://img.shields.io/badge/Release-v2.7.0-cyan.svg)](CHANGELOG.md)
[![Tests: 285 Passed](https://img.shields.io/badge/Tests-285%20Passed-brightgreen.svg)](#verification--test-suite)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)
[![Hugging Face: BumbleCore 300M (Experimental)](https://img.shields.io/badge/%F0%9F%A4%97%20HF-BumbleCore%20300M%20(Exp)-yellow.svg)](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m)

[Live Control-Plane Demo](https://gajahmada.vercel.app/) · [Whitepaper](docs/WHITEPAPER.md) · [Architecture](ARCHITECTURE.md) · [Conversational Intelligence](docs/CONVERSATIONAL_INTELLIGENCE.md) · [Survival & PoI Roadmap](docs/SURVIVAL_ROADMAP.md) · [Native Inference](docs/GNNM_BUMBLECORE_NATIVE_INFERENCE.md) · [Changelog](CHANGELOG.md) · [Security Policy](SECURITY.md) · [Vercel Guide](docs/VERCEL_DEPLOYMENT_GUIDE.md)

</div>

---

## Overview & Current Implementation Scope

**GajahMada AI** is an open-source sovereign AI research and engineering platform built without mandatory third-party LLM APIs (OpenAI, Gemini, or Claude). Because it combines a lightweight FastAPI control plane, deterministic cognitive/survival subsystems, and an experimental from-scratch PyTorch Transformer (`GNNM`), the table below states plainly **what runs out-of-the-box today**, **what requires local PyTorch / external GPUs**, and **what remains analytical-only or gated**:

| Status Tier | Capabilities | Notes & Limitations |
| :--- | :--- | :--- |
| **1. Runs Out-of-the-Box Today**<br>(`pip install -r requirements.txt`) | • FastAPI REST API + Responsive Web UI (`/`, `/chat`, `/dashboard`, `/brain` Observatory)<br>• **Conversational Intelligence (`conversation/`):** 10-intent routing, session/history follow-up resolution, native output quality gate, & natural-prose composer with collapsible sources<br>• **Hybrid Knowledge & Scoped Quorum Memory:** AST `SymbolicReasoner`, SQLite WAL chunk retrieval, 252 offline facts (`world_facts.py`), 5-tier `MemoryManager` (9-scope RBAC), real GIP/2.0 quorum `DistributedMemoryReplicator` (`min_quorum = 3`, SQLite persistence, read-after-write consistency), & optional Supabase pgvector (`COLLECTIVE`-scoped RPC)<br>• **Hardened Survival Intelligence & PoI Economy (`survival/`, `blockchain/`):** Real two-phase GIP/2.0 state migration with `X25519` key wrapping + `AES-256-GCM + Ed25519` + signed ACK/NACK & rollback, dual-side `NodeScout` consent & `["ID"]` geo checks, single-use `HumanApprovalGateway`, immediate in-flight owner kill switch, concurrency-safe PoI `ContributionTracker` + `CreditLedger` (`INTERNAL_POI_COMPUTE_CREDIT`), & 9 truthful runtime states (`LOCAL_ONLY`..`KILL_SWITCH_ACTIVE`)<br>• **Security & Dataset Governance:** Centralized log redaction (`security/logging.py`) including snapshot key scrubbing, Operator & Admin Secure Debug views, Ed25519 GIP/2.0 peer messaging, & 13-module HF dataset governance + `fka/prompts.chat` pool tooling | Runs on standard CPU (`<50 MB` dependency footprint). Does **not** bundle neural LLM weights; when no local checkpoint or remote BumbleCore gateway is active, the API reports `neural_inference_active: false` and answers honestly from retrieved evidence, symbolic math/logic, or curated facts. Distributed multi-node survival & quorum memory run over authenticated HTTPS GIP/2.0 (`Remote availability` verified only from live signed responses). |
| **2. Experimental / Requires Local PyTorch or External GPU** | • Custom PyTorch Decoder-Only Transformer (`GNNMTransformer`: Pre-Norm RMSNorm, RoPE, GQA, SwiGLU) + 32K Byte-Level BPE (`GNNMBPETokenizer`)<br>• Standalone BumbleCore Native Inference Server (`gajahmada_ai/inference_server/`, non-root `Dockerfile.inference`) + Vercel Remote HTTPS Gateway (`bumblecore-gateway`) with circuit-breaker auto-fallback & 30s auto-reconnect<br>• Small local CPU smoke/reference runs (`GNNM-01-Tiny` 918K–984K params, `GNNM-01-12M` 11.24M params)<br>• **`GNNM-BumbleCore-300M` (`303,350,784` params):** Reproducible streaming pretraining + 4-format SFT pipeline & Google Colab GPU notebook<br>• Optional local `faiss-cpu` vector search (`FaissLocalProvider`) | The published [`Hoedhud/GNNM_bumblecore_300m`](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m) artifact is an **early experimental checkpoint (`global_step = 60`, `3,932,160` tokens, `val_loss = 8.79296` — ~0.12% of the `3.28B` target budget)** verifying inference/export pipeline integrity, **not** a converged conversational model. In `NATIVE_WITH_KNOWLEDGE` mode, incoherent early-checkpoint generations are gated by `assess_generation_quality()`. |
| **3. Analytical Calculators / Gated Milestones / Planned** | • Model Factory parameter & VRAM/FLOPs calculators (`OPTICORE 1B–7B`, `TITANFORGE 30B–120B` presets)<br>• Live Vercel Free control plane ([`gajahmada.vercel.app`](https://gajahmada.vercel.app/))<br>• **Phase 5 Neural Threat Prediction (`survival/memory.py`):** Explicitly locked (`PREREQUISITE_NOT_MET_3_28B_TOKENS`) until `BumbleCore-300M` completes its full `3.28B`-token training budget<br>• Future NAT-traversing WAN transport (`libp2p`) & BFT state consensus | **`OPTICORE` and `TITANFORGE` have zero trained weights** — they exist solely as analytical hardware-sizing estimators (`resource_estimator.py`). On Vercel Free, `/tmp` storage is ephemeral unless optional Supabase is configured, and local PyTorch/FAISS/training are disabled by design. |

---

## Architecture Summary

```mermaid
flowchart TD
    UI["Web Control Plane & Observatory<br/>(/ · /chat · /dashboard · /brain)"] --> API["FastAPI Control Plane<br/>(Rate Limit · RBAC · SSRF Guard · Log Redaction)"]

    API --> CONV["Conversational Layer<br/>10-Intent Router · Session Memory · Quality Gate · Composer"]
    API --> SURV["Survival & PoI Layer<br/>SelfMonitor · ThreatDetector · SurvivalAgent · Kill Switch"]

    CONV --> COG["Hybrid Reasoning Pipeline<br/>Symbolic Math/Logic · Relevance Gate · Evidence Scoring"]
    COG --> HK["External Knowledge (SQLite WAL)<br/>Document Chunks · BM25 / Optional FAISS · Offline Facts"]
    COG --> MEM["5-Tier Scoped Memory & Quorum Replicator<br/>9 Visibility Scopes · Optional Supabase pgvector"]
    COG --> MR["Native BumbleCore Backend<br/>Local PyTorch OR Remote HTTPS Gateway (Auto-Fallback)"]

    SURV --> LED["Signed IntelligenceLedger & PoI CreditLedger<br/>(Hash-Chained · Ed25519 Envelope Signatures)"]

    subgraph GPU["Offline / External GPU Training Workflow (Separate from Web Runtime)"]
        HF["HF Dataset Governance & prompts.chat Pool<br/>(gajahmada_ai/gnnm/data/huggingface/)"] --> TRN["Streaming Pretraining & SFT<br/>(gajahmada_ai/gnnm/train.py)"]
        TRN --> EXP["Checkpoint Verification & Safetensors Export<br/>(scripts/release_bumblecore_300m_hf.py)"]
    end
```

### Core Subsystems
1. **Conversational Intelligence (`gajahmada_ai/conversation/`):** Routes user messages across 10 conversational intents, maintains actor/session-isolated short-term dialogue memory with follow-up resolution (`session_id` + stateless `history`), gates incoherent early-checkpoint native outputs, and composes natural prose with collapsible source citations. See [docs/CONVERSATIONAL_INTELLIGENCE.md](docs/CONVERSATIONAL_INTELLIGENCE.md).
2. **Hybrid Retrieval, Scoped Memory & GIP/2.0 Quorum Replication (`gajahmada_ai/knowledge/`, `gajahmada_ai/memory/`):** Separates ingested external documents (`external_knowledge.db`), operational 5-tier memory (`gajahmada_v2.db`), and SQLite-persisted quorum replication (`distributed_memory.db` over authenticated GIP/2.0 with replay-protected `replication_tx_id`, read-after-write consistency, dynamic revocation checks, and Ed25519 LWW). Enforces fail-closed 9-scope visibility rules and `COLLECTIVE`-scoped Supabase pgvector RPC queries. Unauthenticated chat queries are strictly read-only.
3. **BumbleCore Native Inference & Dataset Pipeline (`gajahmada_ai/gnnm/`, `gajahmada_ai/inference_server/`, `gajahmada_ai/neural/`):** Implements `GNNMTransformer`, heap-indexed 32K Byte-Level BPE (`tokenizer.py`), standalone authenticated Inference API + non-root Docker container (`Dockerfile.inference`), Vercel remote gateway with DNS/HTTP auto-fallback & auto-reconnect (`gateway_backend.py`), and a 13-module Hugging Face dataset curation/governance stack (`data/huggingface/`). See [docs/GNNM_BUMBLECORE_NATIVE_INFERENCE.md](docs/GNNM_BUMBLECORE_NATIVE_INFERENCE.md).
4. **Hardened Survival Intelligence & PoI Accounting (`gajahmada_ai/survival/`, `gajahmada_ai/blockchain/`):** Deterministic `SelfMonitor` & `ThreatDetector`, two-phase GIP/2.0 state migration with `X25519` recipient key wrapping + `AES-256-GCM` + `Ed25519` (`<50 MB`), signed `ACK`/`NACK` & partial-failure rollback, encrypted-at-rest `RefugeGuestVault`, dual-side `NodeScout` consent (`allow_refuge`) & `["ID"]` geo enforcement, single-use `HumanApprovalGateway` (`300s` timeout), immediate in-flight kill switch (`hard`/`soft`), persistent concurrency-safe `ContributionTracker` + atomic `CreditLedger` (`INTERNAL_POI_COMPUTE_CREDIT`), and 9 truthful runtime states (`LOCAL_ONLY`..`KILL_SWITCH_ACTIVE`). See [docs/SURVIVAL_ROADMAP.md](docs/SURVIVAL_ROADMAP.md).
5. **Security, Centralized Log Redaction & Peer Messaging (`gajahmada_ai/security/`, `gajahmada_ai/network/`):** Constant-time API key auth, centralized structured log redaction (`logging.py`) scrubbing secrets, URLs, and snapshot keys across Operator & audited Admin Debug views, XSS-safe DOM log rendering, CSPRNG Ed25519 node keys (`0600`), DNS/IPv6/`OSError`-resilient SSRF protection, verified live peer tracking (`mark_verified_contact`), and SQLite WAL replay protection for signed GIP/2.0 messages. See [SECURITY.md](SECURITY.md).

---

## Repository Structure

```text
gajahmada/
├── main.py                              # ASGI entry point (Local Uvicorn & Vercel Free)
├── config.yaml                          # Node, network, AI, & Peer Consent (survival) config
├── configs/
│   ├── bumblecore_300m.yaml             # BumbleCore 300M training config (303.35M params)
│   └── bumblecore_dataset_mix.yaml      # 5-category HF dataset mix weights
├── gajahmada_ai/
│   ├── api/                             # FastAPI routes (server, v2, observatory, platform, survival)
│   ├── blockchain/                      # AIBlockchain, IntelligenceLedger, PoI ContributionTracker & CreditLedger
│   ├── cognition/ & reasoning/          # Query pipeline, answer relevance gate, symbolic math/logic, evidence scoring
│   ├── conversation/                    # 10-intent router, session memory, native quality gate, composer, prompts.chat & eval
│   ├── gnnm/                            # Custom PyTorch Transformer, BPE tokenizer, inference runtime, trainer, & estimator
│   │   ├── bumblecore/                  # Checkpoint verification, streaming loaders, evaluation, & Safetensors export
│   │   └── data/huggingface/            # 13-module HF discovery, license validator, registry, quality/dedup, & mixer
│   ├── inference_server/                # Standalone authenticated BumbleCore Native Inference FastAPI service
│   ├── knowledge/                       # Document chunker, SQLite WAL retriever, optional FAISS provider, & offline facts
│   ├── learning/                        # Isolated local checkpoint training & evaluation gate
│   ├── memory/ & storage/               # 5-tier SQLite memory, 9-scope RBAC, quorum replicator, & optional Supabase client
│   ├── network/                         # Signed GIP/2.0 HTTPS messaging, peer trust registry, & SSRF-guarded P2P
│   ├── security/                        # AuthManager, AccessContext, CentralizedSecurityLogger, Ed25519, SSRF, & rate limit
│   └── survival/                        # SelfMonitor, ThreatDetector, StateSerializer, NodeScout, SurvivalAgent, & Kill Switch
├── datasets/conversational/             # Curated bilingual ID/EN SFT seed dataset with provenance & license metadata
├── deploy/ & Dockerfile.inference       # Fail-closed Cloudflare Tunnel launcher & non-root Docker inference container
├── interface/html/                      # Responsive static web UI (/chat, /dashboard, /brain, /model-factory)
├── notebooks/                           # Google Colab GPU training & HF export notebook
├── scripts/ & sdk/                      # Dataset prep, conversational eval, HF release CLIs, benchmarks, & Python SDK
├── docs/                                # Synchronized technical reference & roadmap guides
└── tests/                               # Automated pytest suite (unit, security, conversational, survival, & PyTorch)
```

---

## Quick Start

### 1. Local Control Plane (No GPU Required)

```bash
git clone https://github.com/hoed/gajahmada-ai.git
cd gajahmada-ai

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

./run.sh                         # Starts FastAPI on http://localhost:8000
```

On first start, a random 256-bit admin API key is generated at `knowledge_store/admin_api.key` (`0600`). Pass `-H "X-API-Key: <key>"` or enter it via **`🔑 AUTH`** in the web UI (`sessionStorage` only) to access operator and admin endpoints.

### 2. Optional Local PyTorch (`GNNM`) & Standalone Native Inference Node

```bash
uv venv --python 3.12 .venv312
uv pip install --python .venv312/bin/python -r requirements.txt
uv pip install --python .venv312/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv312/bin/python faiss-cpu safetensors

# Train a small local CPU reference checkpoint (~15 seconds smoke run):
.venv312/bin/python scripts/train_gnnm.py --preset GNNM-01-Tiny --steps 80 --sft-steps 40

# Or train with a local .txt / .md / .jsonl corpus directory (e.g., Markdown RAG corpus):
.venv312/bin/python scripts/train_gnnm.py \
  --preset GNNM-01-Tiny --corpus-dir datasets/hf_knowledge_base_md_for_rag_1 \
  --vocab-size 1024 --seq-len 128 --steps 600 --sft-steps 80 --batch-size 16 \
  --output ./models/gnnm-01-tiny

# Run the authenticated BumbleCore Native Inference API locally (or expose to Vercel via Cloudflare Tunnel):
export GAJAHMADA_INFERENCE_KEY="$(openssl rand -base64 32)"
.venv312/bin/python scripts/run_bumblecore_inference_server.py --host 127.0.0.1 --port 8090
# Or: ./deploy/cloudflare/start_inference_tunnel.sh
```

For `GNNM-BumbleCore-300M` (`303.35M` params) dataset curation, external GPU pretraining, SFT, and Hugging Face export, see [docs/GNNM_HF_DATASET_ACQUISITION_GUIDE.md](docs/GNNM_HF_DATASET_ACQUISITION_GUIDE.md) and [notebooks/train_bumblecore_300m_colab.ipynb](notebooks/train_bumblecore_300m_colab.ipynb).

---

## Key API Endpoints

| Area | Endpoints | Auth | Description |
| :--- | :--- | :---: | :--- |
| **Chat & Reasoning** | `POST /ai/chat`, `POST /api/v2/intelligence/ask`, `GET /api/v2/intelligence/diagnose` | Public (Read-Only) / Operator | Intent-routed conversational answering (`session_id`, `history`, `response_style`, `sources`); unauthenticated calls never mutate server state. |
| **Knowledge & Memory** | `POST /api/v2/knowledge/{ingest,hybrid-search,promote/{id}}`, `GET/POST /api/v2/memory`, `POST /api/v2/memory/replicate`, `GET /api/v2/memory/replicated/{id}` | Scoped RBAC | Document ingestion, scoped hybrid search, multi-attestation promotion, & authenticated GIP/2.0 quorum memory replication. |
| **Survival & PoI Ledger** | `GET /api/v2/survival/{status,health-history,peers}`, `POST /api/v2/survival/{assess,approve,abort,recover,shutdown,peers/profile}`, `GET/POST /api/v2/blockchain/{contributions,contributions/submit,ledger,credits/*}` | Public (Status) / Operator / Admin | Two-phase X25519/Ed25519 migration, replica recovery, consent evaluation, single-use approvals, owner kill switch, & concurrency-safe PoI accounting. |
| **Observatory & Platform** | `GET /api/v2/observatory/{overview,cognition,memory,learning,datasets,nodes}`, `GET /api/v2/platform/{status,models,models/distributed,gkds,bumblecore,factory/estimator}`, `POST /api/v2/platform/models/distributed/{advertise,discover}` | Scoped RBAC / Redacted | Live runtime status, GKDS dataset governance reports, Ed25519 distributed model discovery, & analytical model resource estimator. |
| **Telemetry & Logs** | `GET /node/logs` (Operator View), `GET /node/logs/debug` (Secure Debug View), `DELETE /node/logs` | Public (Sanitized) / Admin | Centralized secret-redacted logs with severity/service/node filters; admin debug view records audit trail. |
| **Network & System** | `POST /api/v2/network/gip`, `POST /api/v2/nodes/register`, `GET /api/v2/system/health` | Operator / Signed GIP | Signed GIP/2.0 message handler, SSRF-validated peer registration, & health diagnostics. |

---

## Verification & Test Suite

```bash
python3 -m pytest -q
```

- **Standard CI Suite (`.github/workflows/ci.yml`):** Pure-Python + FastAPI suite covering core cognition/memory, GKDS dataset governance & training integrity, native RAG citation grounding, 560-question held-out benchmark coverage, Distributed Model Registry & Vercel compatibility, 44 conversational intelligence tests, 53+ security hardening/redaction tests, Survival Migration + GIP/2.0 Quorum Memory + Concurrent PoI Economy + 9-State Observability tests, and a **3-node isolated multi-process Uvicorn E2E suite**.
- **Local PyTorch Suite (`.venv312`):** Dedicated PyTorch suites verifying checkpoint tensor/SHA-256 validation, native inference server & gateway auto-fallback, exact token-budget stopping, streaming loaders, 7-dimension checkpoint resume, Safetensors export parity (`max_logit_diff = 0.0`), and pretraining → SFT `--init-from` integration.

---

## Documentation Index

- [ARCHITECTURE.md](ARCHITECTURE.md) — System design, data flows, survival/PoI integration, and runtime boundaries
- [CHANGELOG.md](CHANGELOG.md) — Versioned release history
- [SECURITY.md](SECURITY.md) — Vulnerability disclosure policy, log redaction, and security controls
- [docs/WHITEPAPER.md](docs/WHITEPAPER.md) — Bilingual (EN/ID) architectural whitepaper
- [docs/CONVERSATIONAL_INTELLIGENCE.md](docs/CONVERSATIONAL_INTELLIGENCE.md) — Intent routing, conversation memory, quality gate, & `prompts.chat` integration
- [docs/SURVIVAL_ROADMAP.md](docs/SURVIVAL_ROADMAP.md) & [docs/ROADMAP.md](docs/ROADMAP.md) — Survival Intelligence, PoI Blockchain economy, & engineering maturity roadmap
- [docs/GNNM_BUMBLECORE_NATIVE_INFERENCE.md](docs/GNNM_BUMBLECORE_NATIVE_INFERENCE.md) — Native inference runtime, standalone API, Vercel gateway, & Docker deployment
- [docs/GNNM_ARCHITECTURE.md](docs/GNNM_ARCHITECTURE.md) & [docs/GNNM_BUMBLECORE_ARCHITECTURE.md](docs/GNNM_BUMBLECORE_ARCHITECTURE.md) — `GNNM` Transformer specification
- [docs/GNNM_KNOWLEDGE_DATASET_STANDARD.md](docs/GNNM_KNOWLEDGE_DATASET_STANDARD.md) & [docs/GKDS_DATASET_REGISTRY_AND_PROVENANCE.md](docs/GKDS_DATASET_REGISTRY_AND_PROVENANCE.md) — GNNM Knowledge Dataset Standard (GKDS v2.8), license/provenance registry, & quality audits
- [docs/TRAINING_INTEGRITY_REPORT.md](docs/TRAINING_INTEGRITY_REPORT.md), [docs/RAG_INTEGRATION_ARCHITECTURE.md](docs/RAG_INTEGRATION_ARCHITECTURE.md), & [docs/NEXT_STAGE_BUMBLECORE_RECOMMENDATIONS.md](docs/NEXT_STAGE_BUMBLECORE_RECOMMENDATIONS.md) — Phase 1 training integrity, RAG grounding, distributed model registry, & BumbleCore roadmap
- [docs/model_readiness_report.md](docs/model_readiness_report.md) & [docs/benchmark.json](docs/benchmark.json) — 560-question held-out benchmark report & vocabulary ablation results
- [docs/GNNM_HF_DATASET_ACQUISITION_GUIDE.md](docs/GNNM_HF_DATASET_ACQUISITION_GUIDE.md) — Hugging Face dataset governance, filtering, & weighted mixing
- [docs/GNNM_BUMBLECORE_TRAINING_READINESS_REPORT.md](docs/GNNM_BUMBLECORE_TRAINING_READINESS_REPORT.md) — BumbleCore 300M validation matrix & external GPU compute requirements
- [docs/HYBRID_KNOWLEDGE_ARCHITECTURE.md](docs/HYBRID_KNOWLEDGE_ARCHITECTURE.md), [docs/MEMORY_SECURITY_MODEL.md](docs/MEMORY_SECURITY_MODEL.md), & [docs/DISTRIBUTED_KNOWLEDGE_TRUST.md](docs/DISTRIBUTED_KNOWLEDGE_TRUST.md) — Retrieval, 9-scope memory isolation, & federated trust
- [docs/VERCEL_DEPLOYMENT_GUIDE.md](docs/VERCEL_DEPLOYMENT_GUIDE.md) — Serverless control-plane deployment & remote inference gateway guide

## License

Licensed under the [MIT License](LICENSE).
