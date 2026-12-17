<div align="center">

<img src="interface/html/logo.png" alt="GajahMada AI Logo" width="112" />

# GajahMada AI

**A decentralized Hybrid AI platform from Indonesia — local AI models, federated knowledge, web intelligence, and sovereign identity on a node you host yourself.**

[![CI & Security Checks](https://github.com/hoed/gajahmada-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/hoed/gajahmada-ai/actions/workflows/ci.yml)
[![Release: v3.1.0](https://img.shields.io/badge/Release-v3.1.0-cyan.svg)](CHANGELOG.md)
[![Tests: 484 Passed](https://img.shields.io/badge/Tests-484%20Passed-brightgreen.svg)](docs/TECHNICAL_REFERENCE.md#verification--test-suite)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Docs: CC BY 4.0](https://img.shields.io/badge/Docs-CC%20BY%204.0-lightgrey.svg)](LICENSE-DOCS)
[![Hugging Face: BumbleCore 300M (Experimental)](https://img.shields.io/badge/%F0%9F%A4%97%20HF-BumbleCore%20300M%20(Exp)-yellow.svg)](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m)

[Live Demo](https://gajahmada.web.id/) · [Quick Start](#quick-start) · [Features](docs/FEATURES.md) · [Benchmark](#benchmark) · [Architecture](#architecture) · [Roadmap](#roadmap) · [Contributing](#contributing)

</div>

---

## 1. What is GajahMada AI

GajahMada AI is a decentralized Hybrid AI platform from Indonesia that combines **local AI models**, **federated knowledge**, **web intelligence**, and **sovereign identity** — all running on nodes you own, with no mandatory dependence on foreign LLM APIs.

In one sentence: **AI whose data stays in Indonesia, whose models can run locally, and whose knowledge can be shared across nodes under your control.**

## 2. Why Indonesia needs this

- **Foreign AI dependence** — critical services should not go down when overseas connectivity degrades or prices change unilaterally.
- **Inference cost** — small local models plus retrieval let many use cases run on commodity CPUs/GPUs instead of unbounded cloud bills.
- **Data sovereignty** — government, university, and corporate data does not need to leave the country to be useful to AI.
- **Indonesian language** — the training and evaluation pipelines are built for Indonesian corpora (mC4-ID, Indonesian newspapers, Indonesian Wikipedia, etc.), not translated as an afterthought.
- **Local knowledge federation** — each institution keeps its own data and shares only what it allows, via quorum replication and per-scope visibility controls.

## 3. Key features

- ✅ **Hybrid AI** — chat + API combining a local model, ingested documents, and web verification with source citations.
- ✅ **Federated Knowledge** — ingest once, hybrid search (keyword + vector + knowledge graph), with dataset licensing and provenance recorded per source.
- ✅ **Sovereign Identity (GIP-ID)** — gas-free wallet login with multi-node binding.
- ✅ **Local Models (BumbleCore & OptiCore-1B Rust Engine)** — a from-scratch Transformer family (`12M`, `20M`, `300M`) plus a lightweight Rust `opticore-engine` inference server (`OptiCore-1B`, `1.057B` params) with function-preserving weight upcycling from `BumbleCore-300M`.
- ✅ **Resilience Layer** — monitoring, failover, state migration, and kill switch (“Survival” in code names: `gajahmada_ai/survival/`).

Feature details (plain language + technical links): [docs/FEATURES.md](docs/FEATURES.md).

## 4. What makes it different

| Centralized AI services | GajahMada AI |
|---|---|
| Centralized cloud | Federated — nodes you own |
| Closed models | Open source (Apache-2.0) |
| External control | Sovereign — data and keys in the operator's hands |
| Shared memory | Scoped memory (RBAC) |
| Vendor dependency | Self-hosted, no mandatory foreign LLM API |

## 5. Project status

```text
✅ Core platform (API, web UI, chat, observatory)
✅ Web intelligence + RAG + scoped memory
✅ Wallet identity (GIP-ID) + quorum replication
✅ Dataset governance + independent evaluation
✅ BumbleCore-12M & Tiny-01 published on Hugging Face + live gateway
✅ OptiCore-1B Rust inference engine (`rust/opticore-engine`, fail-closed auth) + 300M→1B weight upcycling + Independent HF Space template (`deploy/hf-space-opticore-1b/`)
✅ Multi-Compute Training Orchestrator (monotonic fencing leases, Colab & Windows 11 workers, Admin UI) + GQSA PQC agility & signed artifact manifests (`Ed25519` + PQC-ready interface)
✅ P0 Security Hardening (G-IDFAS persistent webhook replay protection, production session pepper enforcement, fail-closed Rust inference auth)

⚠️ BumbleCore-300M in training (experimental checkpoint, resuming from step 8,230)
⚠️ Collaborative training / distributed consensus

🚧 Mobile node
🚧 Federation marketplace
```

## 6. Quick Start

Requires Python 3.12+. Minimal example — run the local control plane:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000/chat
```

BumbleCore-300M training (repo policy: local training **Windows + NVIDIA GPU only**, everything else **Google Colab only**):

```powershell
# Windows (PowerShell) — one shot: checks GPU, prepares venv, installs CUDA torch, runs + auto-uploads
.\scripts\train_bumblecore_300m_windows.ps1
```

```text
# Google Colab — open and Run all:
notebooks/colab_train_bumblecore_300m.ipynb
```

Full operations guide (installation, node enrollment, ingestion, APIs, etc.):
[docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md).

## 7. Use cases

- **Government** — local AI for public services; sensitive data never leaves the country.
- **Universities** — knowledge federation across campuses; each keeps its own data.
- **Communities** — nodes sharing data with recorded contributions (Proof-of-Intelligence).
- **Enterprise** — internal hybrid AI: internal documents + local models + web verification, all on your own infrastructure.

## 8. Benchmark

Honest numbers, all from measured checkpoints (not general capability claims):

| Model | Parameters | Training data | Measured result |
|---|---|---|---|
| BumbleCore-12M | 11.24M | 19.36M tokens (Tesla T4) | validation perplexity **7.73**; benchmark ppl 1792.5 → **28.66**, 0 regressions |
| BumbleCore-300M | 303.35M | 247.6M tokens (step 7,496) | validation loss **4.18** (ppl ≈ 65.5), independently verified on a disjoint held-out corpus (Δ 7.2e-4); **experimental checkpoint, not converged** |
| GNNM-Tiny-01 | 0.98M | 20.14M tokens (CPU) | benchmark ppl 594.3 → **15.2**, 0 regressions |

Sources: [docs/MODEL_EVALUATION_REPORT.md](docs/MODEL_EVALUATION_REPORT.md),
[docs/BENCHMARK_REPORT.json](docs/BENCHMARK_REPORT.json),
[reports/BUMBLECORE_300M_HF_CHECKPOINT_AUDIT.md](reports/BUMBLECORE_300M_HF_CHECKPOINT_AUDIT.md).
No MMLU/ARC/TruthfulQA scores yet — they will be added once the 300M converges.

## 9. Architecture

<div align="center">
  <img src="docs/assets/gajahmada-platform-architecture.jpg" alt="GajahMada AI — Complete Sovereign AI Platform Architecture" width="100%" />
</div>

The simplest flow first:

```text
User
 ↓
GajahMada Node (control plane + web UI)
 ↓
Knowledge (documents + scoped memory)
 ↓
AI Model (local BumbleCore / gateway / symbolic)
 ↓
Federated Network (quorum replication across nodes)
```

The detailed 20-component diagram, full capability matrix, repository structure, and endpoint table moved to:
**[docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md)** ·
[ARCHITECTURE.md](ARCHITECTURE.md) ·
[docs/WHITEPAPER.md](docs/WHITEPAPER.md).

## 10. Documentation

- [docs/FEATURES.md](docs/FEATURES.md) — plain-language feature overview
- [docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md) — full technical reference (moved from the old README)
- [docs/OPTICORE_1B_RUST_GUIDE.md](docs/OPTICORE_1B_RUST_GUIDE.md) — OptiCore-1B Rust engine, upcycling, & HF Space guide
- [docs/GNNM_BUMBLECORE_TRAINING_GUIDE.md](docs/GNNM_BUMBLECORE_TRAINING_GUIDE.md) — training guide
- [docs/MODEL_EVALUATION_PROTOCOL.md](docs/MODEL_EVALUATION_PROTOCOL.md) / [docs/MODEL_EVALUATION_REPORT.md](docs/MODEL_EVALUATION_REPORT.md) — evaluation
- [docs/DATASET_LICENSE_GOVERNANCE.md](docs/DATASET_LICENSE_GOVERNANCE.md) — dataset governance
- [docs/G_IDFAS_SECURITY_ARCHITECTURE.md](docs/G_IDFAS_SECURITY_ARCHITECTURE.md) — G-IDFAS intrusion detection & firewall architecture
- [SECURITY.md](SECURITY.md) — security policy
- [CHANGELOG.md](CHANGELOG.md) — release history

## 11. Roadmap

- Finish BumbleCore-300M training (3.28B token target) → converged model + standard benchmark scores (MMLU/ARC/TruthfulQA).
- The 1B–120B model calculators (OPTICORE/TITANFORGE) remain **analytical estimators** — not headlines until real weights exist.
- Cross-node collaborative training, mobile node, federation marketplace.
- Details: [docs/ROADMAP.md](docs/ROADMAP.md), [docs/SURVIVAL_ROADMAP.md](docs/SURVIVAL_ROADMAP.md).

## 12. Contributing

- Read [SECURITY.md](SECURITY.md) before touching auth/keys/logs.
- Never commit secrets: `chmod 600 .env`; tests never touch live infrastructure (`tests/conftest.py`).
- This repo's commit convention uses the `Assisted-by: Cindy (https://cindy.app)` trailer for AI-assisted changes.
- Quick test: `python3 -m pytest -q`.

## Our Team

**GajahMada Research & Engineering**

- Hoed
- Ronald Chandra
- Yunan Nasution

## License & Legal Disclaimer

- **Source Code:** [Apache License 2.0](LICENSE) ([NOTICE](NOTICE)).
- **Docs & Whitepaper:** [CC BY 4.0](LICENSE-DOCS).
- **Datasets:** Public statutes (**CC0 1.0**), curated GajahMada datasets (**CC BY 4.0**), upstream corpora per registry ([datasets/LICENSE-DATA.md](datasets/LICENSE-DATA.md)).

> **Legal Disclaimer:** Outputs from GajahMada AI (BumbleCore, RAG, web intelligence) are for **informational and research reference only**, **do not constitute legal advice**, and do not create an attorney-client relationship. Always verify laws and regulations with official government sources or licensed legal counsel.
