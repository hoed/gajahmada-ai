# GajahMada GNNM BumbleCore 300M — Release 2.6 Final Audit & Live GPU Verification Report

**Audit Date:** 2026-11-29  
**Release:** `2.6` — Training Integrity & Data Quality *(Batches 1–9 Hardening + Live Tesla T4 GPU & Hugging Face Verification)*  
**Published Hugging Face Checkpoint:** **[Hoedhud/GNNM_bumblecore_300m](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m)** (`TRAINED_WITH_PROVENANCE`, initial 50-step / `3,276,800`-token milestone of the `3,276,800,000`-token full budget)  
**Git / Vercel Control-Plane Status:** `PRETRAINING_STATUS = NOT_STARTED` when `./models/bumblecore-300m/` is not staged locally *(multi-GB weights are intentionally excluded from Git and Vercel Free)*

---

## 1. Six Hardened Training Integrity Pillars (Batches 1–9)

| Pillar | Modules | Hardening Implemented | Verification |
| :--- | :--- | :--- | :---: |
| **1. Checkpoint Trust Layer** | `bumblecore/checkpoint_trust.py`, `train.py` | 3-layer verification: magic-byte + `torch.load(weights_only=True)` + exact tensor key/shape/dtype/param-count/finite (`NaN`/`Inf`) check; live source-file SHA-256 verification (`model.pt`, `config.json`, `tokenizer.json`, `dataset_manifest.json`); Ed25519 manifest signing & verification via `NodeIdentity`. | ✅ 10/10 PyTorch + Live 303.35M GPU |
| **2. Exact Token Budget, Fast BPE & Reproducible Resume** | `tokenizer.py`, `trainer.py`, `train.py` | Heap-indexed word-frequency Byte-Level BPE (`32,000` vocab in `77.7s`); automatic CUDA `bf16 → fp16 + GradScaler` fallback; periodic verified auto-checkpointing (`--save-every`); zero-overshoot `target_tokens` stopping via tail-padding + `-100` masking; 7-dimension exact resume (`EXACT_STATE_RESTORED` verified live across Colab sessions!). | ✅ 7+7 PyTorch + Live Resume `step 20 → 50` |
| **3. True Streaming Training Engine** | `bumblecore/streaming_loader.py`, `trainer.py`, `train.py` | `StreamingPretrainDataset` & `StreamingSFTDataset` stream JSONL line-by-line with lazy tokenization, streaming sequence packing, bounded shuffle buffer, `skip_sequences` cursor resume (`cursor=640`), and RSS/throughput telemetry (`ram_delta_mb=797.36` on `404.7 MB` `train.jsonl`). | ✅ PyTorch + Live GPU Stream |
| **4. Dataset Manifest Verification** | `bumblecore/dataset_governance.py`, `scripts/prepare_bumblecore_dataset.py` | Enriched `DatasetManifest`, `_resolve_safe_split_path()` (blocks absolute paths, `../` traversal, symlink escapes), mandatory `split_hashes`, `TOKEN_COUNT_MISMATCH`, `DOCUMENT_ID_COLLISION`, cross-split `DOCUMENT_LEAKAGE`/`SOURCE_LEAKAGE`, & SQLite WAL `BoundedStreamingPreprocessor`. | ✅ 10/10 + 100K Wikipedia ID+EN (`CC-BY-SA-4.0`) |
| **5. Independent Benchmark Suite** | `bumblecore/evaluation.py` | 15-case bilingual (ID/EN) `INDEPENDENT_BENCHMARK_CASES` disjoint from seed corpus; objective metrics (`normalized_exact`, `token_f1 >= 0.45` with zero keyword fallback, `numerical_exact`, `json_valid`, `abstention`, `safety_forbidden`); `compute_benchmark_dataset_sha256()`; `check_benchmark_training_leakage()` (`BENCHMARK_LEAKAGE_DETECTED`); `measure_output_stability()`. | ✅ Benchmark suite passed |
| **6. Evidence-Based Release Gates A–G & HF Export Hardening** | `bumblecore/gate_evidence.py`, `bumblecore/export.py`, `scripts/release_bumblecore_300m_hf.py`, `platform_routes.py`, `brain.js`, `vercel.json` | Zero hardcoded booleans on Gates A–G; hardened HF export rejects untrained/smoke live uploads, `NaN` weights, and forged Model Cards; verifies tensor/dtype/logit/Safetensors parity (`max_logit_diff = 0.0` on live 303.35M export!). Brain Observatory displays honest `actual_telemetry`. | ✅ Gates A–G + Live HF Upload Verified |

---

## 2. Live Tesla T4 GPU Pretraining & Export Telemetry (2026-11-28)
- **Run ID:** `bc-pretraining-20261128134501-b1a986` (`stage: "pretraining"`, `smoke_mode: false`)
- **Dataset:** Curated Wikimedia Wikipedia ID+EN (`CC-BY-SA-4.0`, `approval_status: "approved"`, `train.jsonl = 404.7 MB`, `dataset_manifest_sha256 = 94ca678efb15...`)
- **Exact Trainable Parameters:** **`303,350,784`** (`vocab_size = 32,000`, `tokenizer_sha256 = b16159c5dfdb...`)
- **Exact Cross-Session Resume:** Restored `global_step = 20` (`tokens_consumed = 1,310,720`, `dataset_cursor = 640`, `resume_mode = "EXACT_STATE_RESTORED"`, `mismatches = []`) and advanced to **`global_step = 50`** (`tokens_consumed = 3,276,800`, `validation_tokens = 139,264` strictly separated).
- **Measured Loss Progression:** `10.5538` (step 1) → `9.7509` (step 21) → `9.5767` (step 30) → `9.3426` (step 40) → **`9.2940`** (step 50); held-out **`val_loss = 9.03479`** (`status: "COMPUTED"`).
- **Export & Safetensors Parity:** `model.pt` (`1,213,467,595` bytes) & `model.safetensors` (`1,344,496,944` bytes) verified with `parity_verified: true`, `safetensors_parity: true`, **`max_logit_diff: 0.0`**, `bundle_valid: true`, published to [Hoedhud/GNNM_bumblecore_300m](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m).

---

## 3. Automated Repository Test Results
- **Full Repository Regression (`python3 -m pytest -q`, Python 3.14, no `torch`):** **166 passed, 0 failed, 6 skipped**.
- **PyTorch Acceptance Suites (`.venv312`, `torch 2.15.0+cpu`):** All **5 suites passed** (`test_checkpoint_trust_layer.py`, `test_exact_token_budget.py`, `test_streaming_training_engine.py`, `test_exact_resume_reproducibility.py`, `test_hf_export_hardening.py`).
- **Frontend Syntax & Vercel Free Compliance:** `node --check interface/html/brain.js` **PASSED**; `requirements.txt` contains zero PyTorch/CUDA/FAISS packages (`maxLambdaSize: 50mb`).
