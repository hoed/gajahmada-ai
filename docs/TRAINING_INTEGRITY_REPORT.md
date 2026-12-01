# GajahMada AI — Phase 1 Training Integrity & Provenance Report (v2.8)

**Implementation:** [`gajahmada_ai/gnnm/integrity.py`](../gajahmada_ai/gnnm/integrity.py), [`gajahmada_ai/gnnm/dataset.py`](../gajahmada_ai/gnnm/dataset.py), [`gajahmada_ai/gnnm/trainer.py`](../gajahmada_ai/gnnm/trainer.py) · **Pipeline:** [`scripts/run_gnnm_28_pipeline.py`](../scripts/run_gnnm_28_pipeline.py)

---

## 1. Phase 1 Training Integrity Verification Checklist

| Requirement | Implementation & Observed Evidence | Status |
| :--- | :--- | :---: |
| **1. Doc-level split BEFORE tokenizer training** | `GNNMCorpusBuilder.split_documents()` partitions `895` unique docs (`train=700`, `validation=96`, `test=99`) prior to calling `GNNMBPETokenizer.train()`. | **VERIFIED** |
| **2. Tokenizer trained exclusively on `train` split** | `run_governed_gnnm_training()` passes `[d["text"] for d in splits["train"]]` only; recorded in `dataset_manifest.json` (`tokenizer_trained_on_split="train_only"`, `tokenizer_leakage_clean=true`). | **VERIFIED** |
| **3. Prevent document & near-duplicate leakage** | `split_documents()` clusters SimHash matches (`Hamming <= 3`) within the same split; `verify_no_split_leakage()` confirms `0` exact and `0` near-duplicate cross-split overlaps. | **VERIFIED** |
| **4. Record hashes, provenance & Git commit** | `run_metadata.json`, `dataset_manifest.json`, and `artifact_manifest.json` record split hashes, `combined_corpus_sha256`, `tokenizer_sha256`, `config_sha256`, `model_pt_sha256`, `model_safetensors_sha256`, and `git_commit`. | **VERIFIED** |
| **5. Record exact tokens, steps & duration** | Optimizer accounts non-padding `tokens_consumed` (`592,384` total), `global_step=440` (`360` pretrain + `80` SFT), and `duration_sec` separated from `validation_tokens`. | **VERIFIED** |
| **6. Checkpoint resume & reproducibility** | `save_resumable_checkpoint()` persists `trainer_state.pt` (optimizer, LR, cursor, RNG, provenance hashes). Automated tests verify identical `seed=123` loss trajectories and clean resume step progression. | **VERIFIED** |
| **7. Separate smoke from real training** | `mode="smoke"` marks `smoke_mode=True` (`SMOKE_TEST_ONLY`), whereas `mode="train"` records `TRAINED_WITH_PROVENANCE`. Cross-mode silent resume is blocked unless overridden. | **VERIFIED** |
| **8–9. Configurable mixture & token contributions** | `GKDSMixtureProfile` orders training documents and `compute_dataset_token_contributions()` records exact token counts per source and category inside `dataset_manifest.json`. | **VERIFIED** |
| **10. Incremental ingestion without duplicates** | `GKDSRegistry.record_incremental_document()` tracks `(dataset_name, doc_hash)` in SQLite WAL, skipping previously seen hashes deterministically. | **VERIFIED** |

---

## 2. Governed `GNNM-01-Tiny` Reference Training Results (`models/gnnm-01-tiny/`)
- **Parameters:** `984,192` (`vocab_size=1024`, `d_model=128`, `n_layers=4`, `n_heads=4`, `d_ff=384`, `max_seq_len=256`, `seq_len=128` run setting).
- **Pretraining (`360` steps, `batch_size=12`, `seed=42`):** `initial_loss = 6.9493` → `final_loss = 3.8083`, `tokens_processed = 552,960`.
- **Validation (held-out `validation` split):** **`val_loss = 4.11866`**, **`perplexity = 61.477`**.
- **SFT (`80` steps on single & multi-turn bilingual conversations):** `loss = 4.6913` → **`0.2108`** (`global_step = 440`, cumulative `tokens_consumed = 592,384`).
- **Strict Reload Parity:** `BumbleCoreInferenceRuntime('./models/gnnm-01-tiny', strict_integrity=True)` loads `model.safetensors` (`sha256: d26c8d10832a1568...`) with `training_status = "TRAINED_WITH_PROVENANCE"`.

---

## 3. Vocabulary Size Experiment (`1,024` vs `2,048` vs `4,096`)
Executed on identical `train`/`validation` splits (`seq_len=128`, `40` CPU steps, `seed=42`):

| Target Vocab | Merges Learned | Parameters | Parameter Delta vs 1024 | Indonesian Bytes/Token | English Bytes/Token | Val Loss (40 steps) | Val Perplexity |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1024` | `761` | `984,192` | baseline | `1.951` | `2.679` | `5.96897` | `391.102` |
| `2048` | `1785` | `1,115,264` | `+131,072` (`+13.3%`) | `2.759` | `3.417` | `6.46247` | `640.644` |
| `4096` | `3833` | `1,377,408` | `+393,216` (`+40.0%`) | **`4.444`** | **`4.052`** | `6.91496` | `1007.233` |

**Interpretation:** Larger vocabularies dramatically improve Indonesian (`1.951 → 4.444` B/tok, `+127.8%` compression) and English (`2.679 → 4.052` B/tok, `+51.3%`) sequence efficiency, fitting ~2x more factual text per context window, at the cost of higher softmax sample complexity under short 40-step tiny runs. `models/gnnm-01-tiny` intentionally preserves `vocab_size=1024` so existing artifacts remain compatible; future GPU runs scaling `BumbleCore-12M+` / `300M` use `vocab_size >= 8192–32000` in **separately versioned artifact directories**.
