<div align="center">

<img src="interface/html/logo.png" alt="GajahMada AI Logo" width="112" />

# GajahMada AI

**Local-First Hybrid Retrieval, Scoped Memory & Experimental From-Scratch Transformer (`GNNM`)**

[![CI & Security Checks](https://github.com/hoed/gajahmada-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/hoed/gajahmada-ai/actions/workflows/ci.yml)
[![Release: v2.6.0](https://img.shields.io/badge/Release-v2.6.0-cyan.svg)](CHANGELOG.md)
[![Tests: 192 Passed](https://img.shields.io/badge/Tests-192%20Passed-brightgreen.svg)](#verification--test-suite)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)
[![Hugging Face: BumbleCore 300M (Experimental)](https://img.shields.io/badge/%F0%9F%A4%97%20HF-BumbleCore%20300M%20(Exp)-yellow.svg)](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m)

[Live Control-Plane Demo](https://gajahmada.vercel.app/) · [Whitepaper](docs/WHITEPAPER.md) · [Architecture](ARCHITECTURE.md) · [Native Inference](docs/GNNM_BUMBLECORE_NATIVE_INFERENCE.md) · [Changelog](CHANGELOG.md) · [Security Policy](SECURITY.md) · [HF Dataset Pipeline](docs/GNNM_HF_DATASET_ACQUISITION_GUIDE.md) · [Training Readiness](docs/GNNM_BUMBLECORE_TRAINING_READINESS_REPORT.md) · [Vercel Guide](docs/VERCEL_DEPLOYMENT_GUIDE.md)

</div>

---

## Overview & Current Implementation Scope

**GajahMada AI** is an open-source research and engineering codebase built without mandatory third-party LLM APIs (OpenAI, Gemini, or Claude). Because it combines a lightweight FastAPI web control plane with an experimental from-scratch PyTorch Transformer (`GNNM`), the table below states plainly **what runs out-of-the-box today**, **what requires local PyTorch / external GPUs**, and **what is analytical-only or planned**:

| Status Tier | Capabilities | Notes & Limitations |
| :--- | :--- | :--- |
| **1. Runs Out-of-the-Box Today**<br>(`pip install -r requirements.txt`) | • FastAPI REST API + Web UI (`/`, `/chat`, `/dashboard`, `/brain` Observatory)<br>• Deterministic AST math/logic evaluator (`SymbolicReasoner`), SQLite WAL document ingestion, BM25/vector hybrid search, & 252 offline reference facts (`world_facts.py`)<br>• 5-tier SQLite persistent memory with 9-scope `AccessContext` RBAC<br>• Ed25519 node identity, signed GIP/2.0 HTTPS peer messaging, & local signed event ledger<br>• 13-module Hugging Face dataset governance, license/quality filter, SimHash deduplicator, BPE token counter, & weighted dataset mixer | Runs on standard CPU (`<50 MB` dependency footprint). Does **not** include bundled neural LLM weights; when no checkpoint is loaded, the API reports `neural_inference_active: false` and answers only from retrieved documents, symbolic math/logic, or curated facts. |
| **2. Experimental / Requires Local PyTorch or External GPU** | • Custom PyTorch Decoder-Only Transformer (`GNNMTransformer`: Pre-Norm RMSNorm, RoPE, GQA, SwiGLU) + Byte-Level BPE (`GNNMBPETokenizer`)<br>• Small local CPU smoke/reference runs (`GNNM-01-Tiny` 918K params, `GNNM-01-12M` 11.24M params)<br>• **`GNNM-BumbleCore-300M` (`303,350,784` params):** Reproducible streaming pretraining + 4-format SFT pipeline & Google Colab GPU notebook<br>• Optional local `faiss-cpu` vector search (`FaissLocalProvider`) | The published [`Hoedhud/GNNM_bumblecore_300m`](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m) artifact is an **early experimental checkpoint (`global_step = 60`, `3,932,160` tokens, `val_loss = 8.79296` — ~0.12% of the `3.28B` target budget)** verifying pipeline integrity & Safetensors parity, **not** a converged general-purpose model. |
| **3. Analytical Calculators / Serverless Limits / Planned** | • Model Factory parameter & VRAM/FLOPs calculators (`OPTICORE 1B–7B`, `TITANFORGE 30B–120B` presets)<br>• Live Vercel Free demo ([`gajahmada.vercel.app`](https://gajahmada.vercel.app/))<br>• Future multi-node WAN transport (`libp2p`) & BFT consensus | **`OPTICORE` and `TITANFORGE` have zero trained weights** — they exist solely as analytical configuration & hardware-sizing estimators (`resource_estimator.py`). On Vercel Free, storage in `/tmp` is ephemeral unless optional Supabase is configured, and PyTorch/FAISS/training are disabled by design. |

---

## Architecture Summary

```mermaid
flowchart TD
    UI["Web Control Plane & Observatory<br/>(/ · /chat · /dashboard · /brain)"] --> API["FastAPI Control Plane<br/>(Rate Limit · RBAC AccessContext · SSRF Guard)"]

    API --> COG["Hybrid Query Pipeline<br/>Symbolic Math/Logic · Relevance Gate · Evidence Scoring"]
    COG --> HK["External Knowledge (SQLite WAL)<br/>Document Chunks · BM25 / Optional Local FAISS · Offline Facts"]
    COG --> MEM["Scoped Persistent Memory (SQLite WAL)<br/>9 Visibility Scopes · Optional Supabase pgvector"]
    COG --> MR["Optional Local GNNM Backend<br/>(Inactive by Default Unless Checkpoint Placed in ./models)"]

    subgraph GPU["Offline / External GPU Training Workflow (Separate from Web Runtime)"]
        HF["HF Dataset Governance & Mixer<br/>(gajahmada_ai/gnnm/data/huggingface/)"] --> TRN["Streaming Pretraining & SFT<br/>(gajahmada_ai/gnnm/train.py)"]
        TRN --> EXP["Checkpoint Verification & Safetensors Export<br/>(scripts/release_bumblecore_300m_hf.py)"]
    end
```

### Core Subsystems
1. **Hybrid Retrieval & Scoped Memory (`gajahmada_ai/knowledge/`, `gajahmada_ai/memory/`):** Separates ingested external documents (`external_knowledge.db`), operational 5-tier memory (`gajahmada_v2.db`), and optional model weights. Enforces fail-closed 9-scope visibility rules (`PRIVATE`, `SESSION`, `AGENT`, `ORGANIZATION`, `LOCAL`, `SHARED`, `DISTRIBUTED_SHARED`, `COLLECTIVE`, `PUBLIC`). Unauthenticated chat queries are strictly read-only.
2. **GNNM Transformer & Dataset Pipeline (`gajahmada_ai/gnnm/`):** Implements `GNNMTransformer`, heap-indexed 32K Byte-Level BPE (`tokenizer.py`), streaming JSONL loaders, exact token-budget accounting, 7-dimension checkpoint resume, cross-stage `--init-from` SFT weight loading, and a 13-module Hugging Face dataset curation/governance stack (`data/huggingface/`).
3. **Security & Peer Messaging (`gajahmada_ai/security/`, `gajahmada_ai/network/`, `gajahmada_ai/blockchain/`):** Constant-time API key auth (`X-API-Key` / `Bearer`), CSPRNG Ed25519 node keys (`0600`), DNS/IPv6-aware SSRF & redirect protection, SQLite WAL replay protection for signed GIP/2.0 messages, and a hash-chained local signed event ledger. See [SECURITY.md](SECURITY.md).

---

## Repository Structure

```text
gajahmada/
├── main.py                              # ASGI entry point (Local Uvicorn & Vercel Free)
├── configs/
│   ├── bumblecore_300m.yaml             # BumbleCore 300M training config (303.35M params)
│   └── bumblecore_dataset_mix.yaml      # 5-category HF dataset mix weights
├── gajahmada_ai/
│   ├── api/                             # FastAPI routes (server.py, v2_routes.py, observatory_routes.py, platform_routes.py)
│   ├── cognition/ & reasoning/          # Query pipeline, answer relevance gate, symbolic math/logic, evidence scoring
│   ├── gnnm/                            # Custom PyTorch Transformer, BPE tokenizer, trainer, & resource estimator
│   │   ├── bumblecore/                  # Checkpoint verification, streaming loaders, evaluation, & Safetensors export
│   │   └── data/huggingface/            # 13-module HF discovery, license validator, registry, quality/dedup, & mixer
│   ├── knowledge/                       # Document chunker, SQLite WAL retriever, optional FAISS provider, & offline facts
│   ├── learning/                        # Isolated local checkpoint training & evaluation gate
│   ├── memory/ & storage/               # 5-tier SQLite memory, 9-scope authorization, & optional Supabase client
│   ├── network/ & blockchain/           # Signed GIP/2.0 HTTPS messaging, SSRF-guarded P2P, & local signed event ledger
│   └── security/                        # AuthManager, AccessContext, Ed25519 NodeIdentity, SSRF guard, & rate limiter
├── interface/html/                      # Static web UI (/chat, /dashboard, /brain, /model-factory)
├── notebooks/                           # Google Colab GPU training & HF export notebook
├── scripts/ & sdk/                      # Dataset prep, HF release/card sync CLIs, benchmarks, & Python SDK
├── docs/                                # Focused technical reference guides
└── tests/                               # Automated pytest suite + PyTorch training/export tests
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

On first start, a random 256-bit admin API key is generated at `knowledge_store/admin_api.key` (`0600`). Pass `-H "X-API-Key: <key>"` or enter it via **`🔑 AUTH`** in the web UI (`sessionStorage` only) to access operator endpoints.

### 2. Optional Local PyTorch (`GNNM`) & `FAISS CPU` Setup

```bash
uv venv --python 3.12 .venv312
uv pip install --python .venv312/bin/python -r requirements.txt
uv pip install --python .venv312/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv312/bin/python faiss-cpu safetensors

# Train a small local CPU reference checkpoint (~15 seconds):
.venv312/bin/python scripts/train_gnnm.py --preset GNNM-01-Tiny --steps 80 --sft-steps 40
```

For `GNNM-BumbleCore-300M` (`303.35M` params) dataset curation, GPU pretraining, SFT, and Hugging Face export, see [docs/GNNM_HF_DATASET_ACQUISITION_GUIDE.md](docs/GNNM_HF_DATASET_ACQUISITION_GUIDE.md) and [notebooks/train_bumblecore_300m_colab.ipynb](notebooks/train_bumblecore_300m_colab.ipynb).

---

## Key API Endpoints

| Area | Endpoints | Auth | Description |
| :--- | :--- | :---: | :--- |
| **Chat & Reasoning** | `POST /ai/chat`, `POST /api/v2/intelligence/ask`, `GET /api/v2/intelligence/diagnose` | Public (Read-Only) / Operator | Hybrid symbolic + retrieval answering; unauthenticated calls never mutate server state. |
| **Knowledge & Memory** | `POST /api/v2/knowledge/{ingest,hybrid-search,promote/{id}}`, `GET/POST /api/v2/memory` | Scoped RBAC | Document ingestion, scoped hybrid search, and multi-attestation knowledge promotion. |
| **Observatory & Platform** | `GET /api/v2/observatory/{overview,cognition,memory,learning,datasets,nodes}`, `GET /api/v2/platform/{status,models,bumblecore,factory/estimator}` | Scoped RBAC / Redacted | Live runtime status, HF dataset registry metrics, & analytical model resource estimator. |
| **Network & System** | `POST /api/v2/network/gip`, `POST /api/v2/nodes/register`, `GET /api/v2/system/health` | Operator / Signed GIP | Signed GIP/2.0 message handler, SSRF-validated peer registration, & health diagnostics. |

---

## Verification & Test Suite

```bash
python3 -m pytest -q
```

- **Standard CI Suite (`.github/workflows/ci.yml`):** **192 passed, 0 failed, 7 skipped** (runs on every push/PR alongside `node --check`, `pip-audit` OSV dependency scanning, and secret pattern checks).
- **Local PyTorch Suite (`.venv312`):** 6 dedicated PyTorch suites verifying checkpoint tensor/SHA-256 validation, exact token-budget stopping, streaming loaders, 7-dimension checkpoint resume, Safetensors export parity (`max_logit_diff = 0.0`), and pretraining → SFT `--init-from` integration.

---

## Documentation Index

- [ARCHITECTURE.md](ARCHITECTURE.md) — System design, data flows, and runtime boundaries
- [CHANGELOG.md](CHANGELOG.md) — Versioned release history
- [SECURITY.md](SECURITY.md) — Vulnerability disclosure policy and security controls
- [docs/GNNM_ARCHITECTURE.md](docs/GNNM_ARCHITECTURE.md) & [docs/GNNM_BUMBLECORE_ARCHITECTURE.md](docs/GNNM_BUMBLECORE_ARCHITECTURE.md) — `GNNM` Transformer specification
- [docs/GNNM_HF_DATASET_ACQUISITION_GUIDE.md](docs/GNNM_HF_DATASET_ACQUISITION_GUIDE.md) — Hugging Face dataset governance, filtering, & weighted mixing
- [docs/GNNM_BUMBLECORE_TRAINING_READINESS_REPORT.md](docs/GNNM_BUMBLECORE_TRAINING_READINESS_REPORT.md) — BumbleCore 300M validation matrix & external GPU compute requirements
- [docs/HYBRID_KNOWLEDGE_ARCHITECTURE.md](docs/HYBRID_KNOWLEDGE_ARCHITECTURE.md) & [docs/MEMORY_SECURITY_MODEL.md](docs/MEMORY_SECURITY_MODEL.md) — Retrieval & 9-scope memory isolation
- [docs/VERCEL_DEPLOYMENT_GUIDE.md](docs/VERCEL_DEPLOYMENT_GUIDE.md) — Serverless control-plane deployment constraints

## License

Licensed under the [MIT License](LICENSE).
