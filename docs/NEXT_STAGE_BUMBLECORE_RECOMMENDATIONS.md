# GajahMada AI — Next-Stage BumbleCore Training Recommendations

Based on observed empirical findings from **GNNM 2.8** (`GNNM-01-Tiny`, vocabulary ablation, and the 560-question held-out benchmark in [`docs/benchmark.json`](benchmark.json)), the following next steps govern progression toward larger native BumbleCore models (`BumbleCore-12M`, `100M`, `300M`).

---

## 1. Vocabulary & Tokenizer Upgrade (Separately Versioned)
- **Observed Trade-Off:** On Indonesian prose, increasing BPE vocabulary from `1,024` to `4,096` improved tokenization compression from `1.951` to `4.444` bytes/token (`+127.8%`), fitting more than double the context into the same sequence window.
- **Recommendation:** Keep `./models/gnnm-01-tiny` at `vocab_size = 1024` for backward checkpoint compatibility, while targeting **`vocab_size = 16,384`–`32,000`** for GPU runs (`BumbleCore-100M` / `300M`) in separately versioned artifact directories (`models/bumblecore-300m-v2/`).

---

## 2. Dataset Expansion Using the Verified GKDS Gate
- **Prioritize Clean Approved Subsets (Never Bulk-Ingest Raw Web):**
  1. Ingest screened Indonesian & English Wikipedia dumps (`CC-BY-SA-4.0`) + `Wikidata` (`CC0-1.0`) into the **RAG External Knowledge** store first, using curated clean extracts for `20% ID / 15% EN` pretraining shares.
  2. Ingest filtered `FineWeb-Edu` (`ODC-By-1.0`) only after passing `GKDSQualityGate` (spam/PII/toxicity + SimHash near-dup filtering) for the `30%` general text share.
  3. Expand Indonesian multi-turn SFT via curated bilingual dialogues + `Aya` / `TyDi QA` Indonesian slices (normalized to `GKDSFactualQARecord` with strict non-overlap checks against `datasets/benchmarks/gkds_heldout_benchmark_560.jsonl`).
  4. Connect official Indonesian portals (`BPS`, `data.go.id`, `JDIH`, `BRIN`, `BMKG`, `BIG`, `Kemdikbud`) primarily to the **External Knowledge RAG** layer (`RAG_READY`) rather than memorizing volatile statistics inside model weights.

---

## 3. Engineering Targets Highlighted by the 560-Question Benchmark
1. **Multi-Turn Coreference in `GNNMKnowledgeAdapter`:** `conversational_followup` scored `0.5` accuracy (with `1.0` Recall@5) because follow-up pronouns weren't rewritten via `ConversationMemoryStore` before invoking retrieval; wire resolved antecedents into `HybridKnowledgeController.query()`.
2. **Programming Symbolic/Exact Token Matching:** `programming` scored `0.625` due to strict matching on short symbols (`O(log n)`, `dict`, `lambda`); improve exact identifier/backtick preservation in extraction & SFT programming templates.
3. **External GPU Training Target:** Resume `GNNM-BumbleCore-300M` (`303.35M` params) on NVIDIA A100/H100 (or T4/Colab for incremental milestones) toward full `3.28B` token budget before unlocking Phase 5 neural threat forecasting.
