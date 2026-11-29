---
license: mit
language:
  - id
  - en
  - ms
  - jv
  - su
library_name: gajahmada-gnnm
tags:
  - gajahmada
  - gnnm
  - bumblecore
  - custom-transformer
  - indonesian
  - multilingual
---

# GNNM-BumbleCore-300M (`Hoedhud/GNNM_bumblecore_300m`)

**Full Name:** GajahMada GNNM BumbleCore 300M (Release 2.6)  
**Source Repository:** [github.com/hoed/gajahmada-ai](https://github.com/hoed/gajahmada-ai) · **Live Control Plane:** [gajahmada.vercel.app](https://gajahmada.vercel.app/)  
**Architecture:** Custom Native GNNM Decoder-Only Transformer (`Pre-Norm RMSNorm + RoPE + GQA + SwiGLU + Gradient Checkpointing`, **NOT** standard Hugging Face `transformers` AutoModel format — load with `gajahmada_ai.gnnm.inference.GNNMInferenceEngine`).

## Model Specifications
- **Exact Trainable Parameters:** `303,350,784` (`303.35M`)
- **Layers / Hidden / Heads (Q:KV) / FFN:** `24` / `1024` / `16:4` / `2816`
- **Vocabulary Size / Context Length:** `32,000` (`gnnm-bpe-v1` lossless byte-level BPE) / `2048`
- **Artifact Formats:** `model.safetensors` + native `model.pt` (`max_logit_diff = 0.0` verified parity; excludes optimizer state)

## Dataset Governance & Corpus Mix (Release 2.6)
Curated through the 13-module **GNNM Hugging Face Dataset Acquisition & Governance Pipeline** (`gajahmada_ai/gnnm/data/huggingface/`):
- **Fail-Closed Governance:** 6-tier license classification, sealed `ReviewerApprovalEvidence`, 9-state SQLite WAL `HuggingFaceDatasetRegistry` (`READY_FOR_TRAINING` gate), Unicode NFC + PII redaction, quality filtering, and SHA-256 + 64-bit SimHash cross-split deduplication.
- **Target Pretraining Mix (`3,276,800,000` tokens, 55% single-source dominance cap):** Indonesian (`40%`), Multilingual EN/MS/JV/SU (`20%`), Logical & Mathematical Reasoning (`15%`), Encyclopedia & Factual Knowledge (`15%`), and Programming Python/JS/TS/C++/SQL (`10%`).
- **4-Format SFT Support:** `instruction/response`, `question/answer`, multi-turn `messages`, and ShareGPT `conversations` with `-100` prompt target masking.

## Training & Evaluation Status
- **Training Status:** `TRAINED_WITH_PROVENANCE`
- **Training Provenance:** Status: `TRAINED_WITH_PROVENANCE` | Stage: `pretraining` | Global step: `60` (last session steps: `30`) | Tokens processed: `3,932,160` / `3,276,800,000` target budget | Validation loss: `8.79296`.
- **Evaluation Status:** No production benchmark results attached yet.

## Limitations
- A 300M-parameter model is a lightweight sovereign foundation milestone, not a frontier general-intelligence model; pretraining convergence toward the full `3,276,800,000`-token budget is ongoing via exact-state GPU resume (`--resume auto`).
- Verify factual claims against GajahMada's Hybrid Knowledge Architecture (`FAISS CPU` + `SQLite WAL` + Knowledge Graph).

## Loading Locally
```python
from gajahmada_ai.gnnm.inference import GNNMInferenceEngine
engine = GNNMInferenceEngine("./models/bumblecore-300m-export")
print(engine.generate("Apa itu Sumpah Palapa?", max_new_tokens=64))
```
