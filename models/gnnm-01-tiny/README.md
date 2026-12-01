---
license: mit
language:
  - id
  - en
library_name: gajahmada-gnnm
tags:
  - gajahmada
  - gnnm
  - experimental-tiny
  - rag-hybrid
---

# GNNM-01-Tiny (`GNNM-Tiny-01` Experimental Native Model)

> **Status Classification:** `EXPERIMENTAL_TINY_MODEL` (`TRAINED_WITH_PROVENANCE`).
> With **984,192 parameters**, `GNNM-Tiny-01` is **NOT** a general-purpose production conversational LLM and cannot internally memorize large encyclopedic coverage. GajahMada AI pairs it with the **Hybrid Knowledge Engine** (`FAISS` / `SQLite WAL` / `BM25` + `HybridKnowledgeController` + `GNNMKnowledgeAdapter`) for grounded factual responses.

## Architecture & Vocabulary
- **Architecture:** Custom PyTorch Decoder-Only Transformer (`RMSNorm` + `RoPE` + `SwiGLU`, Causal Attention)
- **Layers / Hidden / Heads / FFN / Max Seq Len:** `4` / `128` / `4:4` / `384` / `256`
- **Exact Parameters:** `984,192`
- **Tokenizer:** `GNNMBPETokenizer` (Byte-Level BPE, `vocab_size=1024`, trained strictly on `train` split only)

## Provenance & Training Integrity (Phase 1 & 5)
- **Run ID:** `gnnm-tiny-train-20261201193922` (`mode=train`)
- **Git Commit:** `0c255dbf121494e3bc0504ae2ce2a2abfce7aa7f`
- **Model SHA-256:** `bb2290350229177878c50534d784e8b66091aab40b07ac1838347c613cbeb2ae`
- **Tokenizer SHA-256:** `0dd6555babf56bea9b26214d88d44a561129fd3e5a55fbaf82e844753ad55f5a`
- **Config SHA-256:** `fb2b70430bbf4e860889a21e482fe90bf0095f8d37907ed10fe3f821b1060ab9`
- **Corpus Hash:** `dbfcafb2f754c1bc3084dbb46efc69d765b8eda3b61fa518ee7313f412769362` (`split_leakage_clean=True`, `tokenizer_leakage_clean=True`)
- **Steps / Tokens Consumed:** Pretrain `360` steps + SFT `80` steps = `440` global steps, `592,384` non-padding tokens
- **Validation Loss / Perplexity:** `4.11866` / `61.477`

## Benchmark & Evaluation Summary
Overall Score: `0.8964` across `560` held-out questions.

## Known Limitations & Safe Use
1. **Tiny Capacity (~1M Params):** Open-ended generation without RAG context exhibits tiny-model fluency limits.
2. **Grounded Answers Only:** For factual, legal, national Indonesian (BPS/JDIH/BMKG/BRIN), or current information, route through `GNNMKnowledgeAdapter` with `grounded_mode=True`.
3. **Tokenizer Versioning:** Changing `vocab_size` breaks weight shape compatibility; any alternative vocabulary experiment must be exported to a separately versioned artifact directory.
