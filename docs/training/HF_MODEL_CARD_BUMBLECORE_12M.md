---
license: apache-2.0
language:
  - id
  - en
library_name: gajahmada-gnnm
pipeline_tag: text-generation
tags:
  - gajahmada
  - gnnm
  - bumblecore
  - custom-transformer
  - indonesian
  - multilingual
  - general-knowledge
  - rmsnorm
  - rope
  - swiglu
datasets:
  - wikimedia/wikipedia
---

# GNNM-BumbleCore-12M (`BumbleCore-12M-GK-v1.1`)

**GNNM-BumbleCore-12M-GK-v1.1** is a compact, from-scratch **11.24M-parameter** bilingual (Indonesian & English) Decoder-Only Transformer built natively for **GajahMada AI** (`GNNMTransformer`: Pre-Norm RMSNorm + RoPE + Multi-Head Causal Self-Attention + SwiGLU) with a native Byte-Level BPE tokenizer (`GNNMBPETokenizer`).

> **Status:** Active **experimental checkpoint (`BumbleCore-12M-GK-v1.1`, `release_metadata.json`: `10,000` CPT+SFT steps / `4,793,037` fine-tuning tokens; family validated on the 1,000-question `GK Benchmark v1.1`)** — **not** a standalone factual oracle. In production, it runs behind GajahMada AI's **Universal Unified Answer Arbitration Engine (U-UAAE)** + **Hybrid RAG / Automatic Web Intelligence (AWI)**.
>
> **Token-free promotion:** Token usage through the hosted GajahMada AI API (`gnnm-bumblecore-12m`) is free until **January 11, 2027 (inclusive, UTC)**. Subscription, model-access, request-rate, and quota rules continue to apply per plan and API key.

---

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Model ID** | `GNNM-01-12M` (`BumbleCore-12M-GK-v1.1` / Hosted API: `gnnm-bumblecore-12m`) |
| **Architecture** | Custom PyTorch `GNNMTransformer` (Pre-Norm RMSNorm, RoPE, MHA, SwiGLU, Tied Embeddings) |
| **Exact Parameters** | `11,243,520` |
| **Hidden Size (`d_model`)** | `384` |
| **Layers (`n_layers`)** | `6` |
| **Attention Heads (`n_heads` / `n_kv_heads`)** | `6` / `6` (`head_dim = 64`) |
| **Feed-Forward (`d_ff`)** | `1,024` (SwiGLU) |
| **Context Window (`max_seq_len`)** | `512` |
| **Tokenizer** | Native Byte-Level BPE (`GNNMBPETokenizer`, `vocab_size = 1,619`) |
| **Weights Format** | PyTorch (`model.pt`, FP32, ~45 MB) |
| **Model SHA-256** | `624934579943aba1b366789f784542cb712594419218571d1509e1fb3e6ba939` |
| **Tokenizer SHA-256** | `bbe62059ee06e1e6f348425c5d5fad788a321ba621c82c1fdd3e40aaae3a0014` |
| **Model License** | **Apache License 2.0** (`LICENSE`) |
| **Source Repository** | [github.com/hoed/gajahmada-ai](https://github.com/hoed/gajahmada-ai) |

> **Note:** Native GNNM checkpoints use custom `GNNMTransformer` tensor names and are loaded through `gajahmada_ai.gnnm.inference.BumbleCoreInferenceRuntime` (not Hugging Face `AutoModelForCausalLM`).

---

## Training Details (`Release GK 1.1`)

### Shared Knowledge Corpus `v1.1`
- **Total Validated Records:** `25,294` across all `12` general knowledge domains (zero low-quality synthetic filler; fail-fast on source error).
- **Canonical Splits (`90% / 5% / 5%`, group-aware):** `train: 22,718` · `validation: 1,202` · `test: 1,374`
- **Leakage & Contradiction Audit:** `disputed_in_train = 0`, `group_overlap = 0`, `benchmark_v1_1_overlap = 0`
- **Language Distribution:** Indonesian (`id`): `17,788` (`70.3%`) · English (`en`): `7,506` (`29.7%`)
- **Source & License Provenance:**
  - `wikimedia/wikipedia` (`20231101.id` & `20231101.en`): `25,000` records — **CC-BY-SA-4.0**
  - `gajahmada_curated_gk_v1`: `294` records — **Apache-2.0**

### Active Checkpoint Provenance (`release_metadata.json` in this repository)
- **Dataset Manifest:** `1.1` (SHA-256 `c028c7161ca8ef16351c61b439e8284976c9bdd6cfc3f87cd489347831995c91`)
- **Stage 1 — Continued Pretraining (CPT):** `4,000` steps, `lr = 5e-4`, `batch_size = 2`, `grad_accum = 4`, `seq_len = 256`, `weight_decay = 0.02`, `grad_clip = 1.0` → train loss `6.67678 → 2.36425`, `val_loss = 4.26599`
- **Stage 2 — Supervised Fine-Tuning (SFT):** `6,000` steps, `lr = 2e-4` → train loss `3.82039 → 2.78898`, **`best_val_loss = 3.78485`** (`best_val_perplexity = 44.029`, baseline `val_loss = 6.57156`)
- **Published Checkpoint Totals:** `global_step = 10,000` · `tokens_seen = 4,793,037` · `model_sha256 = 624934579943aba1b366789f784542cb712594419218571d1509e1fb3e6ba939`

### Earlier Tesla T4 Run Reference (`19,362,806` tokens, SHA-256 `013e19a1badfe259...`)
- **Hardware:** NVIDIA `Tesla T4` (`14.56 GB VRAM`, Google Colab)
- **Stage 1 (CPT, `4,000` steps, `batch_size = 12`, `seq_len = 512`):** train loss `7.44451 → 2.00987`, `val_loss = 2.40291`
- **Stage 2 (SFT, `800` steps):** train loss `2.46931 → 1.99858`, `val_loss = 2.04544` (`best_val_perplexity = 7.733`)
- **Total Tokens Processed:** `19,362,806` tokens (`21,769.5 tokens/sec`, duration `889.45s`)

---

## Evaluation (`GNNM-GK-Benchmark-v1.1`, Real Checkpoint Inference)

Evaluated on the independent held-out 1,000-question **GNNM GK Benchmark v1.1** (7 suites: static knowledge, temporal knowledge, Indonesian language, English language, reasoning, hallucination resistance, abstention; zero overlap with training data):

| Metric | Baseline (`gnnm-01-12m`) | `BumbleCore-12M-GK-v1.1` | Delta |
| :--- | :---: | :---: | :---: |
| **Validation CE Loss / PPL** | `7.52295` / `1850.0` | **`2.04544` / `7.733`** | `-5.478` |
| **Benchmark CE Loss (1,000 Q)** | `7.49138` | **`3.35551`** | `-4.136` |
| **Benchmark Perplexity** | `1792.524` | **`28.66`** | **62.5× better** |
| **Real Generation Accuracy (105 Q)** | `0.00%` | **`4.76%`** (`static 13.33%`, `hallucination_resist 20.0%`) | `+4.76 pp` |
| **Hallucination Rate** | `100.0%` | **`95.24%`** | `-4.76 pp` |
| **Abstention Accuracy** | `0.00%` | `0.00%` | `0.00 pp` |

---

## Usage (Native GajahMada Inference Runtime)

```bash
pip install torch git+https://github.com/hoed/gajahmada-ai.git
```

```python
from gajahmada_ai.gnnm.inference import (
    BumbleCoreInferenceRuntime,
    download_hf_checkpoint,
)

ckpt_dir = download_hf_checkpoint("Hoedhud/GNNM_bumblecore_12m")
runtime = BumbleCoreInferenceRuntime(checkpoint_dir=ckpt_dir, device="auto")

out = runtime.generate(
    prompt="Apa ibu kota Indonesia?",
    max_new_tokens=64,
    temperature=0.3,
)
print(out.text)
```

### Serving via BumbleCore Inference Gateway (for Vercel / Remote Control Plane)

```bash
GAJAHMADA_INFERENCE_KEY="your-secret-key-min-24-chars" \
GAJAHMADA_HF_MODEL_REPO="Hoedhud/GNNM_bumblecore_12m" \
python3 scripts/run_bumblecore_inference_server.py --host 0.0.0.0 --port 8090
```

Live Space Gateway example: [Hoedhud/gajahmada-bumblecore-12m-gateway](https://huggingface.co/spaces/Hoedhud/gajahmada-bumblecore-12m-gateway)

### Hosted API & Credential Isolation (GajahMada Developer Portal)

- **Hosted API Model ID:** `gnnm-bumblecore-12m` via `POST /v1/chat/completions` and `GET /v1/models`
- **External Auth:** Developer Bearer API Key (`gm_live_*` / `gm_test_*`) with optional per-key `allowed_models` restriction, rate limiting, and usage metering.
- **Independent Deployment:** Configured strictly via `GAJAHMADA_INFERENCE_URL_12M` and `GAJAHMADA_INFERENCE_KEY_12M`, isolated from `gnnm-bumblecore-20m` and `gnnm-bumblecore-300m` credentials.

---

## Limitations & Responsible Use

- **Small Capacity & Early Token Budget:** At `11.24M` parameters and `19.36M` training tokens (~8.6% of the `~225M`-token Chinchilla budget for 11.2M params), standalone open-ended factual recall is limited (`4.76%`) and hallucination rate without retrieval is high (`95.24%`).
- **Required Production Guardrails:** Do not deploy as a standalone medical, legal, financial, or factual oracle. Always pair with GajahMada AI's **U-UAAE** verification layer and **Hybrid RAG / AWI** grounding.

---

## License & Attribution

- **Model Weights & Code:** Licensed under the **[Apache License, Version 2.0](LICENSE)**.
- **Dataset Attribution:** Includes knowledge derived from Wikipedia (`wikimedia/wikipedia`, `20231101.id` and `20231101.en`), licensed under **CC-BY-SA-4.0**, and `gajahmada_curated_gk_v1` (**Apache-2.0**).
