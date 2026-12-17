# GajahMada AI — Feature Overview

> Plain-language companion to the product README. Every item here links to the
> technical source of truth. Code paths keep their existing internal names;
> this page describes what each part does for a new reader.

## What GajahMada AI does

- **Hybrid AI answers** — chat UI and API that combine a local model, retrieved
  documents, and live web verification with cited sources.
  (`gajahmada_ai/conversation/`, `gajahmada_ai/awi/`, `gajahmada_ai/cognition/`)
- **Federated knowledge** — ingest once, retrieve with hybrid search (keyword +
  vector + knowledge graph), with dataset licensing and provenance tracked per
  source. (`gajahmada_ai/knowledge/`, `gajahmada_ai/gnnm/data/huggingface/`,
  `gajahmada_ai/gnnm/governance.py`)
- **Sovereign identity** — wallet login (GIP-ID) with multi-node key binding,
  no gas fees, no extra dependencies.
  (`gajahmada_ai/security/gip_id.py`)
- **Local models (BumbleCore & OptiCore-1B)** — from-scratch Transformer family (`12M`, `20M`, `300M`) plus `OptiCore-1B` (`1.057B` params) with native Rust Candle serving (`rust/opticore-engine`), independent HF Space (`deploy/hf-space-opticore-1b/`), and Multi-Compute Training Orchestrator (`gajahmada_ai/learning/orchestrator.py`, `scripts/train_opticore_1b_windows.ps1`, `scripts/colab_train_opticore_1b.py`).
- **Security & PQC Readiness (G-IDFAS & GQSA)** — intrusion detection, persistent Cloudflare webhook replay protection, and Ed25519 + PQC-ready signed artifact manifests (`gajahmada_ai/security/g_idfas/`, `gajahmada_ai/security/gdpacs/pqc.py`).
- **Resilience layer** — monitoring, failover, state migration, and kill
  switch (“Survival” in code: `gajahmada_ai/survival/`).

## Capability map (today)

| Area | What runs today | Needs GPU / external | Planned or gated |
| :--- | :--- | :--- | :--- |
| Chat, web UI, APIs | FastAPI control plane, `/chat`, `/dashboard`, `/brain` observatory, model selector | — | — |
| Answers with evidence | Web intelligence routing, source validation, cited prose | — | — |
| Knowledge & memory | Document ingestion, hybrid search, scoped memory, quorum replication | Optional vector search (`faiss-cpu`), optional cloud DB | — |
| Identity & security | Wallet login, RBAC, log redaction, signed peer messaging | — | — |
| Local models | CPU smoke runs, published BumbleCore-12M checkpoint + gateway | BumbleCore-300M training (external GPU) | Larger model sizes are analytical estimators only |
| Data governance | License registry, approval pipeline, split-before-tokenizer benchmarks | — | — |
| Resilience | Health monitoring, recovery, migration, kill switch | — | Threat-prediction milestone (gated on training budget) |

## Model status

- **OptiCore-1B (Rust Engine)** — `1,057,581,056` params (`vocab_size=32,000`, `d_model=2048`, `22 layers`, `GQA 4:1`, `SwiGLU`), served via lightweight native Rust `rust/opticore-engine` and initialized via function-preserving weight upcycling from `BumbleCore-300M` ([docs/OPTICORE_1B_RUST_GUIDE.md](OPTICORE_1B_RUST_GUIDE.md)).
- **BumbleCore-12M** — 11.24M params, published on Hugging Face
  ([Hoedhud/GNNM_bumblecore_12m](https://huggingface.co/Hoedhud/GNNM_bumblecore_12m)),
  live via gateway. Experimental research checkpoint.
- **BumbleCore-300M** — 303,350,784 params, active experimental checkpoint
  (step 7,496, validation loss ≈ 4.18). Not a converged conversational model.
  See [reports/BUMBLECORE_300M_HF_CHECKPOINT_AUDIT.md](../reports/BUMBLECORE_300M_HF_CHECKPOINT_AUDIT.md).
- **GNNM-Tiny-01** — sub-million-param research model for CPU experiments.

## Where the details live

- Full technical matrix, architecture, ops guide, API table:
  [docs/TECHNICAL_REFERENCE.md](TECHNICAL_REFERENCE.md)
- Architecture: [ARCHITECTURE.md](../ARCHITECTURE.md) ·
  Whitepaper: [docs/WHITEPAPER.md](WHITEPAPER.md) ·
  Training: [docs/GNNM_BUMBLECORE_TRAINING_GUIDE.md](GNNM_BUMBLECORE_TRAINING_GUIDE.md) ·
  Evaluation: [MODEL_EVALUATION_REPORT.md](../MODEL_EVALUATION_REPORT.md)
