# GAJAHMADA AI — INDEPENDENT MODEL EVALUATION PROTOCOL (`Phase 2`)

**Evaluator Version:** `2.9.0`  
**Modules:** `gajahmada_ai/gnnm/evaluation/` (`dataset_separation.py`, `suites.py`, `engine.py`), `gajahmada_ai/learning/training_pipeline.py`, `gajahmada_ai/gnnm/bumblecore/gate_evidence.py`, `scripts/train_bumblecore_300m_local.py`

---

## 1. Dataset Separation & Decontamination Rules

1. **Strict 3-Way Split:** `train`, `validation`, and `test` splits are partitioned prior to training (`split_and_decontaminate_records()`).
2. **No Training-Mixer Validation Leakage:**
   - `scripts/train_bumblecore_300m_local.py` uses `build_disjoint_validation_sequences()` from a separate held-out file and registers all validation SHA-256 hashes in `MultiCategoryStreamingMixer.forbidden_doc_hashes` so training streams skip any overlapping document.
   - `gajahmada_ai/learning/training_pipeline.py` partitions a strictly disjoint tail validation split (`val_split`) rather than evaluating on `pairs[:4]`.
3. **3-Layer Decontamination (`verify_split_disjointness()`):**
   - Exact normalized SHA-256 deduplication (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`).
   - 64-bit SimHash near-duplicate clustering (`Hamming <= 3`).
   - Word 8-gram overlap removal.
4. **Immutable Evaluation Manifest:** Captures `dataset_source`, `dataset_version`, `sample_ids`, `split_assignment`, `license`, `sha256`, `timestamp`, `preprocessing_version`, and `tier` (`dev` vs `holdout`).

---

## 2. Benchmark Suites (A–G) & Metric Definitions

All 7 suites are evaluated across separated `dev` (12 items) and `holdout` (20 items) tiers:

- **A. Indonesian Language:** grammar, comprehension, vocabulary, summarization, instruction following.
- **B. English & Multilingual:** comprehension, EN↔ID translation, cross-lingual reasoning.
- **C. General Knowledge:** geography, history, science, technology, government, economics.
- **D. Reasoning:** logical, multi-step, numerical, causal, false-premise detection.
- **E. Mathematics:** arithmetic, algebra, word problems, basic statistics.
- **F. Programming:** code understanding, code generation, debugging, syntax/logic (`Pass@1` executed in AST + restricted sandbox).
- **G. Hallucination & Calibration:** unknown-answer handling, unsupported claims, confidence calibration, contradictory evidence, abstention precision & recall.

Every metric is reported with explicit **numerator**, **denominator**, **definition**, and complete sample accounting (`total_samples`, `executed_samples`, `skipped_samples`, `failed_samples`, `valid_outputs`, `invalid_outputs`). Every report binds to the live `checkpoint_sha256`, `manifest.sha256`, `evaluator_version`, and hardware/PyTorch metadata, and persists to JSON, Markdown, and SQLite WAL `evaluation_history.db`.
