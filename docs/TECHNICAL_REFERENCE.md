# Technical Reference (moved from README)

> This document preserves the full long-form technical README as it stood before the
> product-focused README rewrite (2026-12-11). It is the canonical on-repo home for the
> detailed capability matrix, architecture diagram, repository structure, operations
> guide, API endpoint table, and test-suite description. New readers should start at
> [README.md](../README.md).

---
<div align="center">

<img src="interface/html/logo.png" alt="GajahMada AI Logo" width="112" />

# GajahMada AI

**Sovereign Hybrid Knowledge, Conversational Intelligence, Survival Layer & Experimental `GNNM` Transformer**

[![CI & Security Checks](https://github.com/hoed/gajahmada-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/hoed/gajahmada-ai/actions/workflows/ci.yml)
[![Release: v2.9.1](https://img.shields.io/badge/Release-v2.9.1-cyan.svg)](CHANGELOG.md)
[![Tests: 484 Passed](https://img.shields.io/badge/Tests-484%20Passed-brightgreen.svg)](#verification--test-suite)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Docs: CC BY 4.0](https://img.shields.io/badge/Docs-CC%20BY%204.0-lightgrey.svg)](LICENSE-DOCS)
[![Hugging Face: BumbleCore 300M (Experimental)](https://img.shields.io/badge/%F0%9F%A4%97%20HF-BumbleCore%20300M%20(Exp)-yellow.svg)](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m)

[Live Control-Plane Demo](https://gajahmada.vercel.app/) · [Whitepaper](docs/WHITEPAPER.md) · [Architecture](ARCHITECTURE.md) · [GUNE Enrollment Guide](GUNE_NODE_OPERATOR_GUIDE.md) · [GDPACS Report](GDPACS_ARCHITECTURE_AND_REPORT.md) · [Security Report 2.8.4](docs/RELEASE_2_8_4_SECURITY_REPORT.md) · [Conversational Intelligence](docs/CONVERSATIONAL_INTELLIGENCE.md) · [Survival & PoI Roadmap](docs/SURVIVAL_ROADMAP.md) · [Native Inference](docs/GNNM_BUMBLECORE_NATIVE_INFERENCE.md) · [Changelog](CHANGELOG.md) · [Security Policy](SECURITY.md) · [Vercel Guide](docs/VERCEL_DEPLOYMENT_GUIDE.md)

</div>

---

## Overview & Current Implementation Scope

**GajahMada AI** is an open-source sovereign AI research and engineering platform built without mandatory third-party LLM APIs (OpenAI, Gemini, or Claude). Because it combines a lightweight FastAPI control plane, deterministic cognitive/survival subsystems, and an experimental from-scratch PyTorch Transformer (`GNNM`), the table below states plainly **what runs out-of-the-box today**, **what requires local PyTorch / external GPUs**, and **what remains analytical-only or gated**:

| Status Tier | Capabilities | Notes & Limitations |
| :--- | :--- | :--- |
| **1. Runs Out-of-the-Box Today**<br>(`pip install -r requirements.txt`) | • FastAPI REST API + Responsive Web UI (`/`, `/chat`, `/dashboard`, `/brain` Observatory, `/settings`) with **Command Interface Model Selector** (`GET /ai/models`) across Home, Dashboard, Dialog, and `/chat`<br>• **Automatic Web Intelligence (`awi/`):** 11-category Intelligent Query Router (`INTERNAL_FIRST`, `WEB_SEARCH_REQUIRED`, `HYBRID_INTELLIGENCE`), pluggable search adapters (Wikipedia, DuckDuckGo, plus optional Brave, Tavily, SearXNG), hop-by-hop SSRF-guarded crawler, source tier validator (`Official`/`Government`/`Academic`/`News`/`Community`), GNNM evidence fusion, & expandable source cards<br>• **Conversational Intelligence (`conversation/`):** 10-intent routing, session/history follow-up resolution, native output quality gate, & natural-prose composer with collapsible sources<br>• **Hybrid Knowledge, GKDS & Scoped Quorum Memory:** AST `SymbolicReasoner`, SQLite WAL chunk retrieval, 252 offline facts (`world_facts.py`), 9-state `GKDSRegistry` (`UPSERT`, hash-chained `gkds_audit_log`, revocation propagation), 5-tier `MemoryManager` (9-scope RBAC), GIP/2.0 quorum `DistributedMemoryReplicator` (`min_quorum = 3`), & optional Supabase pgvector<br>• **GIP-ID 1.1 Universal Wallet Auth & Survival/PoI (`security/gip_id.py`, `survival/`, `blockchain/`):** MetaMask SIWE (`EIP-4361`, `personal_sign`, `EIP-712`, `ERC-1271`), WalletConnect v2, & EIP-6963 browser wallet discovery via pure-Python Keccak-256 + `secp256k1` (zero gas fees, zero extra dependencies), multi-node Ed25519 binding, least-privilege RBAC, owner-approved model provisioning, X25519/AES-256-GCM survival migration, & PoI `CreditLedger`<br>• **Universal Unified Answer Arbitration Engine (U-UAAE, `arbitration/`):** Shared final decision authority (`ACCEPT`/`REVISE`/`RETRIEVE_MORE`/`ABSTAIN`) across `GNNM-Tiny-01`, `BumbleCore-12M`, `BumbleCore-300M`, RAG, and AWI with independent claim verification, contradiction detection, 6-dim confidence calibration, and quarantine-gated feedback<br>• **Security & Dataset Governance:** Centralized log redaction (`security/logging.py`), Operator & Admin Secure Debug views, Ed25519 GIP/2.0 peer messaging, & 13-module HF dataset governance + Phase 3 GKDS expansion catalog | Runs on standard CPU (`<50 MB` dependency footprint, zero extra packages beyond `requirements.txt`). Does **not** bundle neural LLM weights; when no local checkpoint or remote BumbleCore gateway is active, the API reports `neural_inference_active: false` and answers honestly via AWI web verification, retrieved evidence, symbolic math/logic, or curated facts. |
| **2. Experimental / Requires Local PyTorch or External GPU** | • Custom PyTorch Decoder-Only Transformer (`GNNMTransformer`: Pre-Norm RMSNorm, RoPE, GQA, SwiGLU) + 32K Byte-Level BPE (`GNNMBPETokenizer`)<br>• Standalone BumbleCore Native Inference Server (`gajahmada_ai/inference_server/`, non-root `Dockerfile.inference`) + Vercel Remote HTTPS Gateway (`bumblecore-gateway`) with circuit-breaker auto-fallback & 30s auto-reconnect<br>• Small local CPU runs & **Release GK 1.1 Shared Knowledge Corpus (`25,294` validated records, `12` domains, `70.3%` ID / `29.7%` EN, `manifests/v1.1.json`, 0% leakage):** `GNNM-Tiny-01` (`984K` params, experimental `GNNM-Tiny-01-GK-v1.0-20M` trained to `20.14M` cumulative tokens, benchmark `ppl 594.3 → 15.2`, `0` regression) & `GNNM-BumbleCore-12M` (`11.24M` params, published [`Hoedhud/GNNM_bumblecore_12m`](https://huggingface.co/Hoedhud/GNNM_bumblecore_12m) with Apache-2.0 Model Card & `LICENSE`, trained on `Tesla T4` GPU to `19.36M` tokens, `val_ppl = 7.733`, benchmark `ppl 1792.5 → 28.66`, `0` regression; live on Vercel via free Gradio HF Space Gateway [`Hoedhud/gajahmada-bumblecore-12m-gateway`](https://huggingface.co/spaces/Hoedhud/gajahmada-bumblecore-12m-gateway) using `deploy/hf-space/app.py` + `GAJAHMADA_HF_MODEL_REPO`)<br>• **`GNNM-BumbleCore-300M` (`303,350,784` params):** Reproducible streaming pretraining + 4-format SFT pipeline, local GPU runner (`train_bumblecore_local.bat`), & Google Colab GPU notebooks<br>• Optional local `faiss-cpu` vector search (`FaissLocalProvider`) | The published [`Hoedhud/GNNM_bumblecore_300m`](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m) artifact is an **active experimental checkpoint (`global_step = 944`, `32,899,072` tokens, `val_loss = 5.3303` — ~1.00% of the `3.28B` target budget, continuing via 27-stream 5-category + specialized domain mix in `scripts/train_bumblecore_300m_local.py` & `notebooks/train_bumblecore_300m_5cat_colab.ipynb`)**, **not** yet a converged conversational model. In `NATIVE_WITH_KNOWLEDGE` mode, incoherent early-checkpoint generations are gated by `assess_generation_quality()`. |
| **3. Analytical Calculators / Gated Milestones / Planned** | • Model Factory parameter & VRAM/FLOPs calculators (`OPTICORE 1B–7B`, `TITANFORGE 30B–120B` presets)<br>• Live Vercel Free control plane ([`gajahmada.vercel.app`](https://gajahmada.vercel.app/))<br>• **Phase 5 Neural Threat Prediction (`survival/memory.py`):** Explicitly locked (`PREREQUISITE_NOT_MET_3_28B_TOKENS`) until `BumbleCore-300M` completes its full `3.28B`-token training budget<br>• Future NAT-traversing WAN transport (`libp2p`) & BFT state consensus | **`OPTICORE` and `TITANFORGE` have zero trained weights** — they exist solely as analytical hardware-sizing estimators (`resource_estimator.py`). On Vercel Free, `/tmp` storage is ephemeral unless optional Supabase is configured, and local PyTorch/FAISS/training are disabled by design. |

---

## Architecture Summary

```mermaid
flowchart TD
    UI["Web Control Plane & Observatory<br/>(/ · /chat · /dashboard · /brain)"] --> API["FastAPI Control Plane<br/>(Rate Limit · RBAC · SSRF Guard · Log Redaction)"]

    API --> CONV["Conversational Layer<br/>10-Intent Router · Model Selector · Composer"]
    API --> AWI["Automatic Web Intelligence (AWI)<br/>Query Router · Search Adapters · SSRF Crawler · Validator"]
    API --> GIPID["GIP-ID 1.1 Universal Wallet Auth<br/>MetaMask SIWE · WalletConnect v2 · EIP-6963 · Ed25519 Nodes"]
    API --> SURV["Survival & PoI Layer<br/>SelfMonitor · ThreatDetector · SurvivalAgent · Kill Switch"]

    CONV --> COG["Hybrid Reasoning Pipeline<br/>Symbolic Math/Logic · Relevance Gate · Evidence Fusion"]
    AWI --> COG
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
5. **Security, GUNE Universal Node Enrollment, GDPACS, Log Redaction & Peer Messaging (`gajahmada_ai/enrollment/`, `gajahmada_ai/security/`, `gajahmada_ai/network/`):** Constant-time API key auth (`AuthManager`), unified **GDPACS** credential authority (`security/gdpacs/`, `api/gdpacs_routes.py`), and **GUNE Universal Node Enrollment** (`enrollment/`, `api/gune_routes.py` — automatic Ed25519 challenge-response fork enrollment, signed 7-category Capability Manifests, `VercelNodeAdapter`, shared SQLite WAL / PostgreSQL persistence, & per-operation GIP/2.0 authorization), centralized structured log redaction (`logging.py`), XSS-safe DOM rendering, and **3D Luminous Brain Network** visualization (`interface/html/app.js` + `gdpacs.js`). See [SECURITY.md](SECURITY.md), [GDPACS_ARCHITECTURE_AND_REPORT.md](GDPACS_ARCHITECTURE_AND_REPORT.md), and [GUNE_ARCHITECTURE.md](GUNE_ARCHITECTURE.md).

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
│   ├── api/                             # FastAPI routes (server, v2, observatory, platform, survival, awi, gip-id, bitcoin, collaborative, gdpacs, gune)
│   ├── awi/                             # Automatic Web Intelligence (router, search, crawler, security, validator, fusion)
│   ├── blockchain/                      # AIBlockchain, IntelligenceLedger, PoI ContributionTracker & CreditLedger
│   ├── cognition/ & reasoning/          # Query pipeline, answer relevance gate, symbolic math/logic, evidence scoring
│   ├── conversation/                    # 10-intent router, session memory, native quality gate, composer, prompts.chat & eval
│   ├── enrollment/                      # GUNE Universal Node Enrollment (storage, capabilities, service, VercelNodeAdapter)
│   ├── gnnm/                            # Custom PyTorch Transformer, BPE tokenizer, inference runtime, trainer, & estimator
│   │   ├── bumblecore/                  # Checkpoint verification, O(1) streaming loaders, evaluation, & Safetensors export
│   │   ├── evaluation/                  # Standalone 7-suite (A-G) IndependentModelEvaluator & split decontamination
│   │   ├── gkds/                        # GKDS 9-state registry, quality gate, mixture compliance, expansion & 3-suite benchmarks
│   │   ├── data/huggingface/            # 13-module HF discovery, license validator, registry, quality/dedup, & mixer
│   │   ├── recovery.py                  # 20-item atomic checkpointing & exact/best-effort/weights-only resume
│   │   ├── governance.py                # 22-field source-level DatasetGovernanceRegistry & 12-step approval pipeline
│   │   └── quality.py                   # 12-point Quality Gate, 7-dim regression comparator, & 11-stage release lifecycle
│   ├── integration/                     # UnifiedTrainingSurvivalCore, ModelTrainingAdapterRegistry, & BitcoinIntegrationBridge
│   ├── inference_server/                # Standalone authenticated BumbleCore Native Inference FastAPI service
│   ├── knowledge/                       # Document chunker, SQLite WAL retriever, optional FAISS provider, & offline facts
│   ├── learning/                        # CollaborativeTrainingCoordinator, NodeTrainingAgent, Safetensors aggregation, & local eval gate
│   ├── memory/ & storage/               # 5-tier SQLite memory, 9-scope RBAC, quorum replicator, & optional Supabase client
│   ├── network/                         # Signed GIP/2.0 HTTPS messaging, peer trust registry, & SSRF-guarded P2P
│   ├── security/                        # AuthManager, AccessContext, GDPACS (pairing/credentials/authz/pqc), GIP-ID 1.1, Ed25519, SSRF, & log redaction
│   └── survival/                        # SelfMonitor, ThreatDetector, StateSerializer, NodeScout, SurvivalAgent, & Kill Switch
├── datasets/conversational/             # Curated bilingual ID/EN SFT seed dataset with provenance & license metadata
├── deploy/ & Dockerfile.inference       # Fail-closed Cloudflare Tunnel launcher & non-root Docker inference container
├── interface/html/                      # Responsive static web UI (/chat, /dashboard, /brain, /model-factory)
├── notebooks/                           # Google Colab GPU training & HF export notebook
├── scripts/ & sdk/                      # Dataset prep, conversational eval, HF release CLIs, benchmarks, one-off maintenance SQL, & Python SDK
├── docs/                                # Synchronized technical reference & roadmap guides
└── tests/                               # Automated pytest suite (99 modules; live-DB isolation guards in tests/conftest.py)
```

---

## Complete Installation & Operations Guide

### 1. Download & Environment Setup

**Prerequisites:** Python `3.12+` (recommended), `git`, and optionally `uv` or `docker` for local PyTorch/GPU nodes.

```bash
# 1. Clone repository
git clone https://github.com/hoed/gajahmada-ai.git
cd gajahmada-ai

# 2. Create environment configuration (optional — edit only the keys you need)
cp .env.example .env

# 3. Create virtual environment & install core dependencies (<50 MB, CPU-only)
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run Control Plane & Authenticate (`🔑 AUTH` & `🦊 WALLET`)

```bash
./run.sh                         # Starts FastAPI on http://localhost:8000
# Or directly with Uvicorn:
uvicorn main:app --host 0.0.0.0 --port 8000
```

- Open **`http://localhost:8000/`** (Home Command Interface), **`/dashboard`** (Full 8-Panel Cyberdeck), **`/chat`**, **`/brain`** (Observatory), or **`/settings`**.
- **Admin API Key:** On first start, a 256-bit key is generated at `knowledge_store/admin_api.key` (`0600`). Pass `-H "X-API-Key: <key>"` or enter it via **`🔑 AUTH`** in the UI (`sessionStorage` only).
- **Crypto Wallet Auth (GIP-ID 1.1):** Click **`🦊 WALLET`** in the top bar (or `/settings`) to connect via MetaMask / EIP-6963 browser extensions or WalletConnect v2 (set `GAJAHMADA_WALLETCONNECT_PROJECT_ID` in `.env` for QR pairing & mobile app handoff). Authentication uses off-chain SIWE (`EIP-4361`) with **zero gas fees** and **no seed phrase**.

---

### 3. Node Connection & Universal Node Enrollment (GUNE, GIP-ID & Remote Inference)

#### A. Automatic Fork / Node Enrollment via GUNE (`POST /api/v2/nodes/enroll` → `verify`)
Any independent GitHub fork (Vercel, local computer, dedicated server, GPU server, or cloud node) can automatically enroll into the GajahMada network:

1. **Generate an independent Ed25519 identity** (never copy Central's private key):
   - **Local / Server / GPU:** `NodeIdentity(key_path="./node_key.pem")` creates a `0600` PEM key automatically.
   - **Vercel Serverless Fork:** Generate once locally (`python3 -c "from gajahmada_ai.security.crypto import NodeIdentity; print(NodeIdentity(key_path=None).export_private_key_b64())"`) and store in Vercel Encrypted Environment Variables as `GAJAHMADA_NODE_PRIVATE_KEY_B64` (never `/tmp`, never `NEXT_PUBLIC_*`).
2. **Run Automatic Enrollment** (or generate the command directly in the UI via **`🔐 PAIRING & KEYS` → `UNIVERSAL NODES (GUNE)` → `+ Tambah Node Enrollment Baru`**):
   ```python
   from gajahmada_ai.enrollment import FileBackedVault, VercelNodeAdapter
   from gajahmada_ai.security.crypto import NodeIdentity

   identity = NodeIdentity(key_path=None, allow_env_key_secret=True)  # or key_path="./node_key.pem"
   adapter = VercelNodeAdapter(
       central_url="https://gajahmada.vercel.app",  # or your Central node URL
       identity=identity,
       vault=FileBackedVault("./knowledge_store/gune_vault.json"),
       deployment_id="my-fork-dpl-01",
       fork_repo="your-org/gajahmada-ai",
       runtime_environment="vercel",  # vercel | local | server | gpu_server | cloud
   )
   receipt = adapter.enroll_or_resume()
   # Keeps node ACTIVE and polls durable serverless jobs:
   adapter.send_heartbeat_and_poll_jobs()
   ```
3. **Verify & Manage in Dashboard UI:** Open **`🔐 PAIRING & KEYS` → `UNIVERSAL NODES (GUNE)`** to inspect enrollment status, provenance tier, authorized capabilities, signed enrollment receipt, history, or perform key rotation (`↻ ROTATE KEY`), `SUSPEND`, and `✕ REVOKE`.

#### B. Manual Admin Peer Registration (GIP/2.0 HTTPS Mesh)
```bash
export ADMIN_KEY="$(cat knowledge_store/admin_api.key)"

# Register a remote peer node (SSRF-validated)
curl -X POST http://localhost:8000/api/v2/nodes/register \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $ADMIN_KEY" \
  -d '{"node_id":"peer-node-02","endpoint":"https://peer2.example.com","role":"peer"}'

# Check connected peers & node identity
curl http://localhost:8000/node/info
curl http://localhost:8000/node/peers
```

#### C. Bind Node Identity to Your Wallet (GIP-ID 1.1 Multi-Node)
1. Click **`🦊 WALLET`** → connect MetaMask / WalletConnect → complete SIWE signature.
2. In the **GIP-ID Modal**, enter your `node_id` (e.g. `node-a1`), your node's independent **Ed25519 public key** (from `GET /node/info`), choose a least-privilege role (`NODE_OWNER`, `NODE_OPERATOR`, `VALIDATOR`, `CONTRIBUTOR`, `OBSERVER`), and click **`+ REGISTER NODE`**.
3. One wallet can own and manage multiple independent nodes (including key rotation and revocation).

#### D. Connect Local GPU/CPU Node to Vercel Control Plane
```bash
export GAJAHMADA_INFERENCE_KEY="$(openssl rand -base64 32)"
.venv312/bin/python scripts/run_bumblecore_inference_server.py --host 127.0.0.1 --port 8090

# Expose securely over HTTPS via Cloudflare Tunnel:
./deploy/cloudflare/start_inference_tunnel.sh
```
Set `GAJAHMADA_INFERENCE_URL` (tunnel HTTPS URL) and `GAJAHMADA_INFERENCE_KEY` in Vercel Environment Variables so `gajahmada.vercel.app` routes native generation to your node.

---

### 4. Install Models & Manage Agents

#### A. Install Optional PyTorch / FAISS / Safetensors Runtime
```bash
uv venv --python 3.12 .venv312
uv pip install --python .venv312/bin/python -r requirements.txt
uv pip install --python .venv312/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv312/bin/python faiss-cpu safetensors
```

#### B. Install & Activate Models in Command Interface
- **Local GNNM Checkpoints:** Place verified checkpoint folders (`model.pt` or `model.safetensors` + `config.json` + `tokenizer.json`) inside `./models/` (e.g., `./models/gnnm-01-tiny/`, `./models/gnnm-01-12m/`), or download from Hugging Face (`Hoedhud/GNNM_bumblecore_300m`).
- **Optional Local GGUF Models:** Place `.gguf` files in `./models/` (requires `pip install llama-cpp-python` on local hosts).
- **Verify & Select:** Call `GET /ai/models` or choose directly from the **Model Selector dropdown** in Command Interface (Home, Dashboard, Dialog, and `/chat`). Every selectable model (`auto`, `symbolic-rules`, GNNM checkpoints, gateway) has **AWI** enabled automatically.
- **Distributed Model Discovery & Provisioning:** Advertise/discover signed checkpoints via `POST /api/v2/platform/models/distributed/{advertise,discover}` (provisioning requires explicit owner approval under `HYBRID` / `MANUAL` policy).

#### C. Inspect & Run Autonomous Agents (`Planner`, `Researcher`, `Analyst`, `Verifier`)
```bash
# List available cognitive agents and scheduled tasks
curl -H "X-API-Key: $ADMIN_KEY" http://localhost:8000/api/v2/agents/status

# Run a multi-agent task through the cognitive pipeline
curl -X POST http://localhost:8000/api/v2/agents/run \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $ADMIN_KEY" \
  -d '{"objective":"Analisis ringkas perkembangan AI open-source Indonesia"}'
```

---

### 5. Training Models (`GNNM-01-Tiny`, GKDS & `BumbleCore-300M`)

```bash
# 1. Quick CPU smoke training (~15 seconds)
.venv312/bin/python scripts/train_gnnm.py --preset GNNM-01-Tiny --steps 80 --sft-steps 40

# 2. Train GNNM-01-Tiny on a local corpus directory (.txt / .md / .jsonl)
.venv312/bin/python scripts/train_gnnm.py \
  --preset GNNM-01-Tiny --corpus-dir datasets/hf_knowledge_base_md_for_rag_1 \
  --vocab-size 1024 --seq-len 128 --steps 600 --sft-steps 80 --batch-size 16 \
  --output ./models/gnnm-01-tiny

# 3. Run full GKDS-governed split-before-tokenizer training & benchmark pipeline
.venv312/bin/python scripts/run_gnnm_28_pipeline.py

# 4. External CUDA GPU training for BumbleCore-300M (303.35M params)
bash scripts/train_bumblecore_300m_gpu.sh
```

For Google Colab GPU training & Hugging Face export, see [notebooks/train_bumblecore_300m_colab.ipynb](notebooks/train_bumblecore_300m_colab.ipynb) and [docs/GNNM_HF_DATASET_ACQUISITION_GUIDE.md](docs/GNNM_HF_DATASET_ACQUISITION_GUIDE.md).

---

### 6. Knowledge Ingestion, RAG & AWI Web Intelligence

- **Via Command Interface UI:**
  - Use **`+ RAG`** modal or slash commands: `/ingest <teks pengetahuan>`, `/search <kueri>`, `/crawl <topik>`.
  - Ask any real-time or open-domain question directly; **AWI** automatically routes between `INTERNAL_FIRST`, `WEB_SEARCH_REQUIRED`, and `HYBRID_INTELLIGENCE` and displays expandable source cards.
- **Via REST API:**
```bash
# Ingest verified text into 384-d RAG & Hybrid Knowledge store
curl -X POST http://localhost:8000/api/v2/knowledge/ingest \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $ADMIN_KEY" \
  -d '{"title":"Dokumentasi Internal","content":"GajahMada AI menggunakan arsitektur GNNM dan GKDS.","visibility_policy":"COLLECTIVE"}'

# Hybrid search (BM25 + Vector + Knowledge Graph)
curl -X POST http://localhost:8000/api/v2/knowledge/hybrid-search \
  -H "Content-Type: application/json" \
  -d '{"query":"arsitektur GNNM GKDS","top_k":5}'

# Direct AWI web search & source verification
curl -X POST http://localhost:8000/api/v2/awi/search \
  -H "Content-Type: application/json" \
  -d '{"query":"Siapa presiden Rusia saat ini?","max_results":4}'
```
- **Optional Persistent Cloud Storage (Supabase):** Run [`supabase/schema.sql`](supabase/schema.sql) and [`gajahmada_ai/storage/migrations/002_gip_id_sessions.sql`](gajahmada_ai/storage/migrations/002_gip_id_sessions.sql) in Supabase SQL Editor, then configure `SUPABASE_URL` and `SUPABASE_SECRET_KEY` in `.env`.

---

## Key API Endpoints

| Area | Endpoints | Auth | Description |
| :--- | :--- | :---: | :--- |
| **Chat, Models & AWI** | `GET /ai/models`, `POST /ai/chat`, `POST /api/v2/awi/{search,crawl,verify}`, `GET /api/v2/awi/{sources,status}`, `POST /api/v2/intelligence/ask`, `GET /api/v2/intelligence/diagnose` | Public (Read-Only) / Operator | Selectable model routing (`auto`, `symbolic-rules`, GNNM checkpoints, gateway) with AWI web search, hop-by-hop SSRF crawling, source validation, & cited answers. |
| **Hosted API & Developer Portal** | `GET /developer`, `POST /v1/models/gnnm-bumblecore-300m/chat/completions`, `GET /v1/models/gnnm-bumblecore-300m`, `POST /v1/chat/completions`, `GET /v1/{models,usage,account}`, `POST /api/v2/developer/keys` | Developer API Key (`gm_live_*` / `gm_test_*`) / Session | OpenAI-compatible Hosted API with per-key `allowed_models`, isolated 300M/12M/20M inference secrets, actual token metering, Free/Subscription/PAYG billing, & Admin Global Model Intelligence ([docs/DEVELOPER_API_GUIDE.md](docs/DEVELOPER_API_GUIDE.md)). |
| **GIP-ID 1.1 Wallet Auth** | `GET /api/v2/gip-id/config`, `GET/POST /api/v2/gip-id/nonce`, `POST /api/v2/gip-id/verify`, `GET/POST /api/v2/gip-id/session`, `POST /api/v2/gip-id/logout`, `GET/POST /api/v2/gip-id/nodes*`, `POST /api/v2/gip-id/compromise`, `GET /api/v2/gip-id/audit` | Wallet SIWE / WCv2 / EIP-6963 | Universal off-chain EVM wallet authentication (MetaMask, WalletConnect v2, EIP-6963, mobile deep-links), independent Ed25519 multi-node binding, key rotation, revocation, multi-sig transfer, & owner-approved provisioning. |
| **U-UAAE Arbitration** | `GET /api/v2/arbitration/{status,models}`, `POST /api/v2/arbitration/arbitrate`, `GET /api/v2/arbitration/feedback/summary`, `POST /api/v2/arbitration/feedback/approve` | Public / Admin RBAC | Universal answer verification & final decision authority (`ACCEPT`/`REVISE`/`RETRIEVE_MORE`/`ABSTAIN`) across `GNNM-Tiny-01`, `BumbleCore-12M`, `BumbleCore-300M`, RAG, and AWI. |
| **Knowledge & Memory** | `POST /api/v2/knowledge/{ingest,hybrid-search,promote/{id}}`, `GET/POST /api/v2/memory`, `POST /api/v2/memory/replicate`, `GET /api/v2/memory/replicated/{id}` | Scoped RBAC | Document ingestion, scoped hybrid search, multi-attestation promotion, & authenticated GIP/2.0 quorum memory replication. |
| **Survival, Bitcoin & PoI** | `GET /api/v2/survival/{status,health-history,peers}`, `POST /api/v2/survival/{assess,approve,abort,recover,shutdown,peers/profile}`, `GET/POST /api/v2/bitcoin/{status,network,node/health,wallet/status,peers,identity/*,anchoring*,settlement/*,bridge/status}`, `GET/POST /api/v2/blockchain/{contributions,contributions/submit,ledger,credits/*}` | Public (Status) / Operator / Admin | Two-phase X25519/Ed25519 survival migration, `UnifiedTrainingSurvivalCore`, `BitcoinIntegrationBridge` (`OP_RETURN` anchor queue, BIP-322 identity, settlement), & concurrency-safe PoI accounting. |
| **Observatory & Platform** | `GET /api/v2/observatory/{overview,cognition,memory,learning,datasets,nodes}`, `GET /api/v2/platform/{status,models,models/distributed,gkds,bumblecore,factory/estimator}`, `POST /api/v2/platform/models/distributed/{advertise,discover}` | Scoped RBAC / Redacted | Live runtime status, GKDS dataset governance reports, Ed25519 distributed model discovery, & analytical model resource estimator. |
| **Telemetry & Logs** | `GET /node/logs` (Operator View), `GET /node/logs/debug` (Secure Debug View), `DELETE /node/logs` | Public (Sanitized) / Admin | Centralized secret-redacted logs with severity/service/node filters; admin debug view records audit trail. |
| **Network & System** | `POST /api/v2/network/gip`, `POST /api/v2/nodes/register`, `GET /api/v2/system/health` | Operator / Signed GIP | Signed GIP/2.0 message handler, SSRF-validated peer registration, & health diagnostics. |
| **Collaborative Training** | `POST /api/v2/collaborative/nodes/register`, `POST /api/v2/collaborative/rounds`, `POST /api/v2/collaborative/jobs/{claim,heartbeat}`, `GET /api/v2/collaborative/rounds/{id}`, `POST /api/v2/collaborative/rounds/{id}/reap` | Ed25519 Node / Operator | Persistent SQLite WAL collaborative training coordinator, hardware-aware scheduling, lease reaping, & Safetensors delta exchange. |

---

## Verification & Test Suite

```bash
python3 -m pytest -q
```

**Current verified result:** `484 passed, 27 skipped, 0 failed` (99 test modules), reproduced twice consecutively.

- **Standard CI Suite (`.github/workflows/ci.yml`):** Pure-Python + FastAPI suite covering core cognition/memory, U-UAAE 17-scenario arbitration & 1,000-question Indonesian benchmark, Release 2.8.4 P0 Bitcoin/BIP-322/FL hardening, AWI router/crawler/SSRF/validator/fusion, GIP-ID 1.1 Universal Wallet SIWE/EIP-712/ERC-1271/WalletConnect/multi-node tests, GKDS governance/mixture/independent benchmarks, Command Interface model selection, Distributed Model Registry & Vercel compatibility, conversational intelligence, security hardening/redaction, Survival Migration + GIP/2.0 Quorum Memory + PoI Economy, and a **3-node isolated multi-process Uvicorn E2E suite**.
- **Local PyTorch Suite (`.venv312`):** Dedicated PyTorch suites verifying checkpoint tensor/SHA-256 validation, independent 3-suite evaluation (`docs/INDEPENDENT_BENCHMARK_REPORT_2_8_1.json`), native inference server & gateway auto-fallback, exact token-budget stopping, streaming loaders, 7-dimension checkpoint resume, Safetensors export parity (`max_logit_diff = 0.0`), and pretraining → SFT `--init-from` integration.

### Test Isolation & Live-Infrastructure Guarantees

The suite **never** touches live infrastructure. `tests/conftest.py` disables `.env` autoloading
(`GAJAHMADA_DISABLE_DOTENV=1`), strips ambient registry configuration, redirects
`GAJAHMADA_DATA_DIR` to a throwaway directory, and fails fast if anything tries to reach an ambient
PostgreSQL URL. Every test uses its own `tmp_path` database.

This matters because `GUNEPersistentStore` resolves its backend as
`db_url` → `GAJAHMADA_REGISTRY_DATABASE_URL` → `DATABASE_URL` → `db_path`, so an ambient URL
silently overrides an explicitly passed temporary path. If your shell or `.env` exports
`DATABASE_URL`, unset it before running the suite; a guard fixture will refuse to run rather than
connect to it.

- Keep local secrets owner-readable only: `chmod 600 .env` (`knowledge_store/admin_api.key` is already written `0600`).
- Full background, failure analysis, and cleanup procedure: **[docs/TEST_ENVIRONMENT_ISOLATION.md](docs/TEST_ENVIRONMENT_ISOLATION.md)**.


---

## Documentation Index

- [ARCHITECTURE.md](ARCHITECTURE.md) — System design, data flows, survival/PoI integration, and runtime boundaries
- [CHANGELOG.md](CHANGELOG.md) — Versioned release history
- [TRAINING_SYSTEM_BASELINE.md](TRAINING_SYSTEM_BASELINE.md) & [MIGRATION_NOTES.md](MIGRATION_NOTES.md) — Release 2.9 Phase 0 baseline audit & backward-compatible migration notes
- [TRAINING_RECOVERY_SPEC.md](TRAINING_RECOVERY_SPEC.md) — 20-item atomic checkpointing, O(1) stream recovery, & `exact_resume` / `best_effort_resume` / `weights_only_resume`
- [MODEL_EVALUATION_PROTOCOL.md](MODEL_EVALUATION_PROTOCOL.md) & [MODEL_EVALUATION_REPORT.md](MODEL_EVALUATION_REPORT.md) — Standalone 7-suite (A–G) evaluation engine, decontamination, & real checkpoint benchmarks
- [DATASET_LICENSE_GOVERNANCE.md](DATASET_LICENSE_GOVERNANCE.md) & [DATASET_GOVERNANCE_REPORT.md](DATASET_GOVERNANCE_REPORT.md) — 22-field source-level dataset registry, 12-step approval pipeline, & checkpoint lineage
- [COLLABORATIVE_TRAINING_ARCHITECTURE.md](COLLABORATIVE_TRAINING_ARCHITECTURE.md) & [COLLABORATIVE_TRAINING_REPORT.md](COLLABORATIVE_TRAINING_REPORT.md) — Persistent collaborative training coordinator, `NodeTrainingAgent`, & binary Safetensors aggregation
- [PRODUCTION_MODEL_QUALITY.md](PRODUCTION_MODEL_QUALITY.md) & [PRODUCTION_MODEL_QUALITY_REPORT.md](PRODUCTION_MODEL_QUALITY_REPORT.md) — 12-point quality gate, 11-stage release lifecycle, & honest `NOT ESTABLISHED` status for `BumbleCore-300M`
- [SURVIVAL_BITCOIN_INTEGRATION_REPORT.md](SURVIVAL_BITCOIN_INTEGRATION_REPORT.md) — Unified Training Survival Core × Bitcoin Resilience integration architecture, Regtest lifecycle, & readiness assessment
- [SECURITY.md](SECURITY.md) — Vulnerability disclosure policy, log redaction, and security controls
- [docs/TEST_ENVIRONMENT_ISOLATION.md](docs/TEST_ENVIRONMENT_ISOLATION.md) — Test/live-database isolation guarantees, failure analysis, & registry cleanup procedure
- [docs/WHITEPAPER.md](docs/WHITEPAPER.md) — Bilingual (EN/ID) architectural whitepaper
- [docs/CONVERSATIONAL_INTELLIGENCE.md](docs/CONVERSATIONAL_INTELLIGENCE.md) — Intent routing, conversation memory, quality gate, & `prompts.chat` integration
- [docs/SURVIVAL_ROADMAP.md](docs/SURVIVAL_ROADMAP.md) & [docs/ROADMAP.md](docs/ROADMAP.md) — Survival Intelligence, PoI Blockchain economy, & engineering maturity roadmap
- [docs/U_UAAE_ARCHITECTURE_AND_BENCHMARK_REPORT.md](docs/U_UAAE_ARCHITECTURE_AND_BENCHMARK_REPORT.md), [docs/training/RELEASE_GK_1_1_REPORT.md](docs/training/RELEASE_GK_1_1_REPORT.md), & [docs/RELEASE_2_8_4_SECURITY_REPORT.md](docs/RELEASE_2_8_4_SECURITY_REPORT.md) — Mandatory U-UAAE Final Authority, Release GK 1.1 Shared Corpus (`25,294` records) & real checkpoint evaluations, & Release 2.8.4 P0 security report
- [docs/GNNM_BUMBLECORE_NATIVE_INFERENCE.md](docs/GNNM_BUMBLECORE_NATIVE_INFERENCE.md) — Native inference runtime, standalone API, Vercel gateway, & Docker deployment
- [docs/GNNM_ARCHITECTURE.md](docs/GNNM_ARCHITECTURE.md) & [docs/GNNM_BUMBLECORE_ARCHITECTURE.md](docs/GNNM_BUMBLECORE_ARCHITECTURE.md) — `GNNM` Transformer specification
- [docs/INDEPENDENT_BENCHMARK_REPORT_2_8_1.json](docs/INDEPENDENT_BENCHMARK_REPORT_2_8_1.json) & [docs/RELEASE_2_8_2_TEST_REPORT.md](docs/RELEASE_2_8_2_TEST_REPORT.md) — Independent 3-suite benchmark results & Release 2.8.2 test verification report
- [docs/AWI_IMPLEMENTATION_PLAN.md](docs/AWI_IMPLEMENTATION_PLAN.md) & [docs/RELEASE_2_8_2_IMPLEMENTATION_PLAN.md](docs/RELEASE_2_8_2_IMPLEMENTATION_PLAN.md) — Automatic Web Intelligence (AWI) & Release 2.8.2 implementation plans
- [docs/GNNM_KNOWLEDGE_DATASET_STANDARD.md](docs/GNNM_KNOWLEDGE_DATASET_STANDARD.md) & [docs/GKDS_DATASET_REGISTRY_AND_PROVENANCE.md](docs/GKDS_DATASET_REGISTRY_AND_PROVENANCE.md) — GNNM Knowledge Dataset Standard (GKDS v2.8.1), license/provenance registry, & quality audits
- [docs/TRAINING_INTEGRITY_REPORT.md](docs/TRAINING_INTEGRITY_REPORT.md) & [docs/RAG_INTEGRATION_ARCHITECTURE.md](docs/RAG_INTEGRATION_ARCHITECTURE.md) — Phase 1 training integrity, RAG grounding, distributed model registry, & `BumbleCore` roadmap
- [docs/model_readiness_report.md](docs/model_readiness_report.md) & [docs/benchmark.json](docs/benchmark.json) — 560-question held-out benchmark report & vocabulary ablation results
- [docs/GNNM_HF_DATASET_ACQUISITION_GUIDE.md](docs/GNNM_HF_DATASET_ACQUISITION_GUIDE.md) — Hugging Face dataset governance, filtering, & weighted mixing
- [docs/GNNM_BUMBLECORE_TRAINING_READINESS_REPORT.md](docs/GNNM_BUMBLECORE_TRAINING_READINESS_REPORT.md) — BumbleCore 300M validation matrix & external GPU compute requirements
- [docs/HYBRID_KNOWLEDGE_ARCHITECTURE.md](docs/HYBRID_KNOWLEDGE_ARCHITECTURE.md), [docs/MEMORY_SECURITY_MODEL.md](docs/MEMORY_SECURITY_MODEL.md), & [docs/DISTRIBUTED_KNOWLEDGE_TRUST.md](docs/DISTRIBUTED_KNOWLEDGE_TRUST.md) — Retrieval, 9-scope memory isolation, & federated trust
- [docs/VERCEL_DEPLOYMENT_GUIDE.md](docs/VERCEL_DEPLOYMENT_GUIDE.md) — Serverless control-plane deployment & remote inference gateway guide
- [docs/BITCOIN_INTEGRATION.md](docs/BITCOIN_INTEGRATION.md), [docs/HYBRID_NODE_ARCHITECTURE.md](docs/HYBRID_NODE_ARCHITECTURE.md), & [docs/DEPLOYMENT_PROFILES.md](docs/DEPLOYMENT_PROFILES.md) — Optional Hybrid Bitcoin Core connector, non-custodial identity binding, `OP_RETURN` anchoring, settlement, & Docker Profiles A–E

## Our Team

**GajahMada Research & Engineering — Team**

- Hoed
- Ronald Chandra
- Yunan Nasution

## License & Legal Disclaimer

- **Source Code:** [Apache License 2.0](LICENSE) ([NOTICE](NOTICE)).
- **Docs & Whitepaper:** [CC BY 4.0](LICENSE-DOCS).
- **Datasets:** Public statutes (**CC0 1.0**), curated GajahMada datasets (**CC BY 4.0**), upstream corpora per registry ([datasets/LICENSE-DATA.md](datasets/LICENSE-DATA.md)).

> **Legal Disclaimer:** Outputs from GajahMada AI (GNNM/BumbleCore, RAG, AWI) are for **informational and research reference only**, **do not constitute legal advice** (*bukan nasihat hukum resmi*), and do not create an attorney-client relationship. Always verify laws and regulations with official government sources or licensed legal counsel.
