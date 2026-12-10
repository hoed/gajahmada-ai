---
language:
- id
- en
- ms
- jv
- su
library_name: gajahmada-gnnm
license: apache-2.0
pipeline_tag: text-generation
tags:
- gajahmada
- gajahmada-gnnm
- bumblecore
- custom-transformer
- indonesian
- multilingual
- sovereign-ai
- experimental
---

# GNNM-BumbleCore-300M

### GajahMada Native Neural Model · Release 2.9.1

**A lightweight, from-scratch decoder-only Transformer developed for the GajahMada AI sovereign and distributed intelligence ecosystem.**

[Hugging Face Model](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m) · [Source Repository](https://github.com/hoed/gajahmada-ai) · [GajahMada Control Plane](https://gajahmada.vercel.app)

> **Release note — 2.9.1:** This release aligns the model card and ecosystem integration documentation with the GajahMada AI architecture (including GUNE, GDPACS, Unified Survival Core, and 3D Brain Network observability). Training checkpoint metrics below are **automatically synchronized** from the published `artifact_manifest.json` training provenance whenever a checkpoint is exported or synced.

---

## Model Specifications

| Field | Description |
| :--- | :--- |
| Model name | `GNNM-BumbleCore-300M` |
| Model family | GajahMada Neural Network Model (GNNM) |
| Model-card release | `2.9.1` |
| Architecture | Custom decoder-only Transformer |
| Trainable parameters | `303,350,784` (`303.35M`) |
| Layers | `24` |
| Hidden dimension | `1,024` |
| Attention | Grouped-Query Attention (`16` query heads / `4` KV heads) |
| Feed-forward dimension | `2,816` |
| Normalization | Pre-Norm RMSNorm |
| Positional encoding | RoPE |
| MLP | SwiGLU |
| Vocabulary | `32,000` (`gnnm-bpe-v1`, lossless byte-level BPE) |
| Context length | `2,048` tokens |
| Published artifacts | Safetensors (`model.safetensors`) and native PyTorch (`model.pt`) |
| Intended ecosystem | GajahMada AI |
| Model license | Apache-2.0 |

**Architecture compatibility:** BumbleCore uses a custom native GNNM implementation (**NOT** standard Hugging Face `transformers` AutoModel format). Use the GajahMada inference implementation and the matching tokenizer/configuration.

## Position in the GajahMada AI Ecosystem

```mermaid
flowchart TD
    USER["User / Application"] --> GM["GajahMada AI Control Plane"]
    GM --> CONV["Conversation & Model Router"]
    CONV --> ARB["Answer Quality / Arbitration Layer"]
    ARB --> INF["BumbleCore Native Inference"]
    INF --> MODEL["GNNM-BumbleCore-300M<br/>303.35M parameters"]

    GM --> AWI["AWI<br/>Web search, crawl & source validation"]
    GM --> KNOW["Hybrid Knowledge & RAG<br/>SQLite / BM25 / optional FAISS"]
    GM --> MEM["Five-Tier Persistent Memory<br/>Scoped access & provenance"]

    AWI --> ARB
    KNOW --> ARB
    MEM --> ARB

    GM --> GIP["GIP/2.0<br/>Authenticated node communication"]
    GM --> ENROLL["GUNE + GDPACS<br/>Node enrollment & authorization"]
    GIP --> NODES["Authorized GajahMada Nodes"]
    ENROLL --> NODES
```

### Ecosystem Integration Status

| GajahMada component | Relationship to BumbleCore | Status / qualification |
| :--- | :--- | :--- |
| GNNM Transformer | Native model architecture and inference | Experimental |
| BumbleCore Inference Server | Serves model inference outside the control-plane runtime | Experimental; requires compatible local/GPU host |
| Remote HTTPS Gateway | Connects GajahMada control plane to a remote inference host | Integration available; deployment configuration required |
| Conversation & model router | Selects model/runtime and manages conversational flow | Platform integration |
| AWI | Retrieves and validates external web evidence | GajahMada service; not contained in model weights |
| Hybrid Knowledge / RAG | Supplies retrieved documents and factual context | GajahMada service; optional FAISS, SQLite/BM25 retrieval |
| Five-Tier Memory | Provides scoped persistent memory and knowledge context | GajahMada service; access policies apply |
| GIP/2.0 | Authenticated communication between nodes | Protocol integration |
| GDPACS | Credential, access-control and authorization services | Platform security integration |
| GUNE | Universal Node Enrollment for independently operated nodes and forks | Enrollment integration; policy-controlled |
| Collaborative training | Coordinates distributed training-related work | Experimental / partial |
| Survival / PoI | GajahMada continuity, contribution accounting and recovery services | Experimental / gated |
| Bitcoin integration | Optional anchoring / identity / settlement integration | Optional and gated; not required for inference |

## Model Architecture

```mermaid
flowchart TD
    A["Input text"] --> B["GNNM-BPE Tokenizer<br/>32,000 vocabulary"]
    B --> C["Token Embedding"]
    C --> D["24 × Transformer Decoder Blocks"]
    subgraph BLOCK["Each decoder block"]
      E["Pre-Norm RMSNorm"] --> F["RoPE + Grouped-Query Attention<br/>16 Q heads / 4 KV heads"]
      F --> G["Residual connection"]
      G --> H["Pre-Norm RMSNorm"]
      H --> I["SwiGLU Feed-Forward<br/>dimension 2,816"]
      I --> J["Residual connection"]
    end
    D --> K["Final RMSNorm"]
    K --> L["Language Modeling Head"]
    L --> M["Next-token logits / generation"]
```

## Training & Evaluation Status

- **Training Status:** `TRAINED_WITH_PROVENANCE`
- **Training Provenance:** Status: `TRAINED_WITH_PROVENANCE` | Stage: `pretraining` | Global step: `7,421` (last session steps: `1,825`) | Tokens processed: `245,137,408` / `3,276,800,000` (`7.48%`) | Validation loss: `4.18924`.
- **Evaluation Status:** No production benchmark results attached yet.

![Live Training Checkpoint Progress](assets/training_progress.svg)

| Metric | Published value |
| :--- | :--- |
| Training stage | `pretraining` |
| Global step | `7,421` |
| Last session steps | `1,825` |
| Tokens processed | `245,137,408` |
| Target token budget | `3,276,800,000` |
| Approximate target-budget progress | `7.48%` |
| Validation loss | `4.18924` |
| Checkpoint SHA-256 | `d53e075d1596502b7c1e526592f3c138f55cbe92c9f4164ea7d610786828c91b` |
| Last provenance sync | `2026-12-10T15:49:35.469948+00:00` |
| Production benchmark | Not attached / not established |

**Important:** These values describe the published training provenance, not proof of convergence or production readiness. Validation loss is meaningful only alongside the dataset split, tokenizer, evaluation procedure, and checkpoint identity.

### Training Workflow

```mermaid
flowchart LR
    A["Dataset discovery"] --> B["License & provenance review"]
    B --> C["Quality filtering / PII handling"]
    C --> D["Deduplication & split validation"]
    D --> E["Streaming pretraining"]
    E --> F["Checkpoint + recovery metadata"]
    F --> G["Validation & independent evaluation"]
    G --> H["Safetensors export"]
    H --> I["Auto-synced Model Card / HF release"]
```

### Target Corpus Mix

![Target Pretraining Corpus Mix](assets/corpus_mix_chart.svg)

| Corpus category | Target share |
| :--- | ---: |
| Indonesian (`id`) | 40% |
| Multilingual (`en` / `ms` / `jv` / `su`) | 20% |
| Logical and mathematical reasoning | 15% |
| Encyclopedia and factual knowledge | 15% |
| Programming (`python` / `js` / `ts` / `c++` / `sql`) | 10% |
| **Total (3.2768B token budget, 55% source cap)** | **100%** |

## Limitations

- A 303.35M-parameter model is a lightweight research model, not a frontier-scale general-purpose model; the current training budget is not yet complete.
- Early or intermediate checkpoints may produce incoherent, repetitive, incomplete, or factually incorrect outputs.
- RAG, AWI, persistent memory, node networking, wallet authentication, and Bitcoin-related functions belong to the GajahMada platform, not to the standalone model weights.
- No production benchmark, independent security certification, or production-readiness certification is claimed here.

## Loading Locally

```python
from gajahmada_ai.gnnm.inference import GNNMInferenceEngine

engine = GNNMInferenceEngine("./models/bumblecore-300m-export")
result = engine.generate("Apa itu Sumpah Palapa?", max_new_tokens=64)
print(result)
```

### Deployment Pattern

```mermaid
flowchart TD
    A["GajahMada UI / API"] --> B["Model Router"]
    B --> C{"Native inference available?"}
    C -->|Yes| D["Authenticated HTTPS Gateway"]
    D --> E["BumbleCore Inference Host<br/>CPU / GPU"]
    E --> F["GNNM-BumbleCore-300M"]
    C -->|No| G["Transparent fallback<br/>AWI / RAG / symbolic reasoning"]
```

### Hosted API & Native Authentication

GNNM-BumbleCore-300M is served on the GajahMada Hosted API (`gnnm-bumblecore-300m`) with two-layer authentication and strict credential isolation:

- **Dedicated Endpoints:** `POST /v1/models/gnnm-bumblecore-300m/chat/completions` and `GET /v1/models/gnnm-bumblecore-300m` (in addition to `POST /v1/chat/completions` and `GET /v1/models`).
- **External Developer Auth:** Bearer API Keys (`gm_live_*` / `gm_test_*`) managed in `/developer`, supporting per-key model permissions (`allowed_models`), key rotation, revocation, expiration, rate limiting, and Free / Monthly Subscription / Pay-As-You-Go billing.
- **Internal Inference Auth & Isolation:** Uses dedicated `GAJAHMADA_INFERENCE_URL_300M` and `GAJAHMADA_INFERENCE_KEY_300M` server-to-server secrets, isolated from BumbleCore 12M and GNNM-Tiny-01 (20M) deployments.

## Security, Governance & Supporting Team

- Keep inference credentials and node private keys out of source code, public logs, and client-side environment variables; use least-privilege GUNE + GDPACS node capabilities.
- **Supporting Team (GNNM Research & Engineering):** Hoed · Ronald Chandra · Yunan Nasution.

## Licensing and Distribution

- **Model & Code License:** [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
- **Documentation & Whitepaper:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Legal Disclaimer:** Outputs are provided for technical research reference only and do not constitute legal advice.

## References

- [BumbleCore 300M — Hugging Face](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m)
- [GajahMada AI — GitHub](https://github.com/hoed/gajahmada-ai)
- [Hugging Face Model Cards Documentation](https://huggingface.co/docs/hub/en/model-cards)
