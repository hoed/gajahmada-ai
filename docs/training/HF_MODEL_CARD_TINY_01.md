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
  - tiny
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

# GNNM-Tiny-01 (`GNNM-Tiny-01-GK-v1.1` / `20M`)

**GNNM-Tiny-01-GK-v1.1** is an ultra-compact, from-scratch **984K-parameter** bilingual (Indonesian & English) Decoder-Only Transformer built natively for **GajahMada AI** (`GNNMTransformer`: Pre-Norm RMSNorm + RoPE + MHA + SwiGLU) with a native Byte-Level BPE tokenizer (`GNNMBPETokenizer`).

> **Status:** Active **experimental checkpoint (`v1.0` `20,138,391` pretraining tokens + `v1.1` `1,610,249` CPT+SFT fine-tuning tokens = `21,748,640` cumulative tokens)**. Remains gated behind **GajahMada U-UAAE + Hybrid RAG / AWI** in production (not a standalone factual oracle).
>
> **Token-free promotion:** Token usage through the hosted GajahMada AI API (`gnnm-bumblecore-20m`) is free until **January 11, 2027 (inclusive, UTC)**. Subscription, model-access, request-rate, and quota rules continue to apply per plan and API key.

---

## Model Specifications

| Property | Value |
| :--- | :--- |
| **Model ID** | `GNNM-01-Tiny` (`GNNM-Tiny-01-GK-v1.1` / Hosted API: `gnnm-bumblecore-20m`) |
| **Exact Parameters** | `984,192` |
| **Architecture** | `d_model = 128`, `n_layers = 4`, `n_heads = 4`, `d_ff = 384`, `max_seq_len = 256`, Tied Embeddings |
| **Tokenizer** | Native Byte-Level BPE (`vocab_size = 1,024`) |
| **Weights Size** | `3.95 MB` (`model.pt`, FP32) |
| **Model SHA-256** | `bd4665f9867fad1d17ae5dce7c11812a307ba903454cc0dfc78a3fb8fc982012` |
| **Tokenizer SHA-256** | `8637db8357b5f24f47942c23fbde010e3426ea7e912465cad944f4fab8361d60` |
| **License** | **Apache License 2.0** (`LICENSE`) |
| **Source Repository** | [github.com/hoed/gajahmada-ai](https://github.com/hoed/gajahmada-ai) |

---

## Training & Independent Evaluation

### Active Checkpoint (`v1.1` CPT + SFT on top of `v1.0`, `release_metadata.json`)
- **Base Checkpoint:** `GNNM-Tiny-01-GK-v1.0` (`20,138,391` tokens, SHA-256 `7e5bc2ea9ca1befa...`)
- **Fine-Tuning Run (`v1.1`, `dataset_manifest_version = tiny_v1`):** `2,200` steps (`200` CPT @ `lr = 8e-4` + `2,000` SFT @ `lr = 3e-4`), `1,610,249` tokens seen (`seq_len = 256`, `batch_size = 4`, `grad_accum = 2`)
- **Validation Metrics (`v1.1` held-out split):** `baseline_val_loss = 3.28444` → **`best_val_loss = 2.6997`** (`best_val_perplexity = 14.875`, SFT train loss `2.05618 → 1.19739`)

### Base `v1.0` Pretraining & `GK Benchmark v1.1` Reference
- **Base Tokens Trained (`v1.0`):** `20,138,391` (`global_step = 9,677`, `val_loss = 1.39521`, `val_ppl = 4.036`)
- **1,000-Question `GK Benchmark v1.1` (`v1.0` Real Checkpoint Inference):**
  - `benchmark_ce_loss`: `6.38734` → **`2.72233`** (`-3.665`)
  - `benchmark_perplexity`: `594.274` → **`15.216`** (**39× better**, zero regression)
  - `overall_accuracy` (gen): `0.00%` → `2.86%` (`static_knowledge: 20.0%`)

---

## Usage (Native GajahMada Inference Runtime)

```python
from gajahmada_ai.gnnm.inference import BumbleCoreInferenceRuntime, download_hf_checkpoint

ckpt_dir = download_hf_checkpoint("Hoedhud/GNNM_tiny_01")
runtime = BumbleCoreInferenceRuntime(checkpoint_dir=ckpt_dir, device="cpu")
print(runtime.generate("Apa ibu kota Indonesia?", max_new_tokens=48).text)
```

### Hosted API & Credential Isolation (GajahMada Developer Portal)

- **Hosted API Model ID:** `gnnm-bumblecore-20m` via `POST /v1/chat/completions` and `GET /v1/models`
- **External Auth:** Developer Bearer API Key (`gm_live_*` / `gm_test_*`) with optional per-key `allowed_models` restriction, rate limiting, and usage metering.
- **Independent Deployment:** Configured strictly via `GAJAHMADA_INFERENCE_URL_20M` and `GAJAHMADA_INFERENCE_KEY_20M`, isolated from `gnnm-bumblecore-12m` and `gnnm-bumblecore-300m` credentials.

---

## License & Attribution

- **Model Weights & Code:** [Apache License 2.0](LICENSE).
- **Training Sources:** `wikimedia/wikipedia` (`20231101.id` 65% + `20231101.en` 20%, **CC-BY-SA-4.0**) + GajahMada curated corpus (15%, **Apache-2.0**).
