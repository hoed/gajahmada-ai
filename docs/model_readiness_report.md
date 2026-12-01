# GajahMada AI — GNNM 2.8 Model Readiness & Benchmark Report

> **Classification:** `EXPERIMENTAL_TINY_MODEL` (`TRAINED_WITH_PROVENANCE` · Hybrid RAG Verified · **NOT** a general-purpose standalone conversational LLM).

## 1. Training Integrity & Checkpoint Provenance
- **Model:** `GNNM-01-Tiny` (`984,192` params, `vocab_size=1024`, `seq_len=128`)
- **Run ID / Git Commit:** `gnnm-tiny-train-20261201193922` / `0c255dbf121494e3bc0504ae2ce2a2abfce7aa7f`
- **Steps / Tokens Consumed:** `440` global steps (`592,384` tokens consumed)
- **Checkpoint SHA-256:** `bb2290350229177878c50534d784e8b66091aab40b07ac1838347c613cbeb2ae`
- **Tokenizer SHA-256:** `0dd6555babf56bea9b26214d88d44a561129fd3e5a55fbaf82e844753ad55f5a` (`tokenizer_trained_on_split=train_only`)
- **Split Leakage Clean:** `True` · **Held-Out Benchmark Leakage Clean:** `True`

## 2. Standalone Native Model vs. Hybrid RAG System Summary
| Metric | Standalone `GNNM-01-Tiny` | Hybrid RAG (`GNNMKnowledgeAdapter` + Retrieval) |
| :--- | :---: | :---: |
| Validation Loss / Perplexity | `4.11866` / `61.477` | N/A (Grounded Retrieval) |
| Overall Accuracy | `0.0` (`28` sampled) | **`0.8964`** (`560` questions) |
| Indonesian / English Accuracy | Measured per sample below | `0.8836` / `0.9104` |
| Retrieval Recall@5 / Precision@5 / MRR | — | `0.9135` / `0.1827` / `0.9016` |
| Grounded Accuracy / Citation Correctness | — | `0.8682` / `1.0` |
| Unsupported Claim / Hallucination Rate | — | `0.1036` / `0.0` |
| Mean Latency / Speed / Process RSS | `33.25 ms` / `162.88 tok/s` / `557.29 MB` | `39.629 ms` |

## 3. Per-Category Breakdown Across All 14 Evaluation Categories
| Category | Total | Hybrid Acc | Recall@5 | MRR | Citation Acc | Hallucination Rate | Native Sampled Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `indonesian_general_knowledge` | 40 | 0.925 | 1.0 | 0.9708 | 1.0 | 0.0 | 0.0 |
| `english_general_knowledge` | 40 | 1.0 | 0.975 | 0.975 | 1.0 | 0.0 | 0.0 |
| `indonesian_history_geography` | 40 | 0.9 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| `indonesian_government_institutions` | 40 | 0.9 | 0.9 | 0.9 | 1.0 | 0.0 | 0.0 |
| `science_technology` | 40 | 0.9 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| `mathematics` | 40 | 1.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 |
| `programming` | 40 | 0.625 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| `reading_comprehension` | 40 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| `conversational_followup` | 40 | 0.5 | 1.0 | 0.875 | 1.0 | 0.0 | 0.0 |
| `instruction_following` | 40 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| `factual_qa` | 40 | 0.8 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| `evidence_grounded_generation` | 40 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| `unknown_answer_handling` | 40 | 1.0 | N/A | N/A | 1.0 | 0.0 | 0.0 |
| `multilingual_understanding` | 40 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |

## 4. Vocabulary Size Ablation (`1024` vs `2048` vs `4096`)
Increasing vocabulary size reduces tokens needed per Indonesian/English document (higher bytes/token) at a linear embedding parameter cost (`(V - 1024) * 128` params for `GNNM-01-Tiny`). Because `1,024` merges yield modest compression on mixed Indonesian/English technical prose (~2.1–2.4 bytes/token), **next-stage GPU BumbleCore runs should target `vocab_size = 8192–32000` in a separately versioned artifact** while keeping `GNNM-01-Tiny` at `1024` for backward checkpoint compatibility.

| Actual Vocab | Parameters | ID Bytes/Tok | EN Bytes/Tok | Val Loss (40 steps) | Val PPL |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1024` | 984,192 | 1.951 | 2.679 | 5.96897 | 391.102 |
| `2048` | 1,115,264 | 2.759 | 3.417 | 6.46247 | 640.644 |
| `4096` | 1,377,408 | 4.444 | 4.052 | 6.91496 | 1007.233 |

## 5. Production Readiness Verdict
- **GNNM-01-Tiny Standalone Conversational Chat:** **NOT PRODUCTION READY** (984K capacity constraint).
- **GNNM 2.8 Hybrid RAG + Grounding + Distributed Registry Pipeline:** **OPERATIONAL & VERIFIED**.
