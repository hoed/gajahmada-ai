# GNNM Model Training Audit — Phase 0 Report
## `GNNM-Tiny-01` & `BumbleCore-12M` (Shared Knowledge Training v1.0)

**Audit Date:** 2026-12-03  
**Repository:** `hoed/gajahmada-ai`  
**Runtime Verified:** `.venv312/bin/python` (`torch 2.15.0+cpu`, `CUDA available: False`)

---

## 1. Existing Model & Checkpoint Inventory (Verified Against Disk & PyTorch)

| Property | `GNNM-Tiny-01` (`models/gnnm-01-tiny/`) | `BumbleCore-12M` (`models/gnnm-01-12m/`) |
| :--- | :--- | :--- |
| **Canonical Name** | `GNNM-01-Tiny` | `GNNM-01-12M` |
| **Architecture** | `GNNMTransformer` (Pre-Norm RMSNorm, RoPE, MHA, SwiGLU, tied embeddings) | `GNNMTransformer` (Pre-Norm RMSNorm, RoPE, MHA, SwiGLU, tied embeddings) |
| **Actual Parameter Count** | **`984,192`** | **`11,243,520`** |
| **Dimensions** | `d_model=128`, `n_layers=4`, `n_heads=4`, `n_kv_heads=4`, `d_ff=384` | `d_model=384`, `n_layers=6`, `n_heads=6`, `n_kv_heads=6`, `d_ff=1024` |
| **Context Length (`max_seq_len`)** | `256` | `512` |
| **Tokenizer & Vocab Size** | `GNNMBPETokenizer` (`vocab_size = 1,024`, `tokenizer.json` 26 KB) | `GNNMBPETokenizer` (`vocab_size = 1,619`, `tokenizer.json` 46 KB) |
| **Checkpoint Artifacts** | `model.pt` (3.8 MB), `model.safetensors` (4.3 MB), `trainer_state.pt` (7.6 MB), `artifact_manifest.json`, `dataset_manifest.json`, `metrics.json` | `model.pt` (43 MB), `config.json`, `metrics.json`, `tokenizer.json` *(no `trainer_state.pt`, no `model.safetensors`)* |
| **Prior Training State** | `global_step = 440` (360 pretrain + 80 SFT), `592,384` tokens, `val_loss = 4.11866`, `ppl = 61.477` | `global_step = 18` (12 pretrain + 6 SFT), `val_loss = 7.29394`, `ppl = 1,471.363` *(undertrained smoke checkpoint)* |
| **`load_state_dict` Parity** | **`missing = 0, unexpected = 0`** | **`missing = 0, unexpected = 0`** |
| **CPT / SFT Readiness** | **READY** for both CPT (weight-init or resume) & SFT using existing `1024`-vocab tokenizer | **READY for `--init-from` weight-init CPT + SFT** with fresh AdamW optimizer/scheduler *(no `trainer_state.pt` for optimizer resume)* |

---

## 2. Existing Training, Registry & Inference Pipeline Map

- **Model & Tokenizer Core (DO NOT REPLACE):**
  - `gajahmada_ai/gnnm/model.py` (`GNNMTransformer`)
  - `gajahmada_ai/gnnm/config.py` (`GNNMConfig`)
  - `gajahmada_ai/gnnm/tokenizer.py` (`GNNMBPETokenizer`)
  - `gajahmada_ai/gnnm/trainer.py` (`GNNMTrainer` — AdamW, cosine LR, gradient clipping, atomic checkpointing, SFT `-100` prompt masking)
  - `gajahmada_ai/gnnm/train.py`, `scripts/train_gnnm.py`, `scripts/train_gnnm_01_tiny.py`
  - `gajahmada_ai/gnnm/inference.py` (`GNNMInferenceRuntime`)
  - `gajahmada_ai/gnnm/integrity.py`, `gajahmada_ai/gnnm/gkds/` (dataset registry & quality gates)
- **Registry, Routing & Final Authority (KEEP INTACT):**
  - `gajahmada_ai/learning/model_registry.py` (`GNNMModelRegistry`), `gajahmada_ai/learning/training_pipeline.py` (`KnowledgeToModelPipeline`)
  - `gajahmada_ai/arbitration/` (`UniversalModelRegistry`, `GNNMTiny01Adapter`, `BumbleCore12MAdapter`, `UniversalArbitrationEngine`, `enforce_final_answer`)
  - `gajahmada_ai/awi/`, `gajahmada_ai/knowledge/`, `gajahmada_ai/memory/`, `gajahmada_ai/network/` (GIP/2.0)

---

## 3. Hardware Audit (Verified Host Environment)

| Resource | Measured Value | Training Implication |
| :--- | :--- | :--- |
| **CPU** | `4` cores | Viable for `GNNM-Tiny-01` (984K) local CPT+SFT and `BumbleCore-12M` (11.24M) bounded CPU CPT+SFT verification runs. |
| **RAM / Swap** | `7.6 GiB` RAM (`4.6 GiB` free) + `14 GiB` swap | Sufficient for FP32 Tiny-01 (~150 MB peak) and 12M (~600 MB peak with small micro-batch `batch_size=2..4` + gradient accumulation). |
| **Disk** | `75 GiB` available (`/home/hoed/gajahmada`) | Ample for canonical corpus, splits, manifests, and versioned checkpoints (`GNNM-Tiny-01-GK-v1.0`, `BumbleCore-12M-GK-v1.0`). |
| **GPU / CUDA** | `NVIDIA GeForce 940M (2048 MiB)` + `torch 2.15.0+cpu` (`CUDA: False`) | Local execution runs in **CPU FP32** (no AMP/BF16 on CPU). Full multi-epoch large-scale 12M training should use external CUDA GPU (`T4`/`L4`/`A100`). |
| **Serverless Guard** | `VERCEL=1` blocks local PyTorch | Training is strictly forbidden on Vercel Free; Vercel remains control plane/UI only. |

---

## 4. Blocking Issues & Technical Risks

1. **Divergent Tokenizers (`1024` vs `1619`):** `Tiny-01` and `12M` have different vocab sizes and embedding matrices. **Mitigation:** Never alter either tokenizer or embedding size; store `GNNM General Knowledge Corpus v1.0` as canonical UTF-8 JSONL and tokenize per-model at training time using each model's locked `tokenizer.json`.
2. **`BumbleCore-12M` Undertrained Baseline & Missing `trainer_state.pt`:** `models/gnnm-01-12m/` only ran 12 pretrain steps (`ppl = 1,471.36`) and lacks `trainer_state.pt`. **Mitigation:** Initialize `BumbleCore-12M-GK-v1.0` from `models/gnnm-01-12m/model.pt` weights with a fresh AdamW optimizer and cosine warmup schedule (CPT first, then SFT), writing to an isolated release directory (`models/bumblecore-12m-gk-v1.0/`) so production `models/gnnm-01-12m/` is never overwritten.
3. **CPU Throughput Ceiling:** Local CPU runs at ~8.5K tok/s on Tiny-01 and ~1.5K–3K tok/s on 12M. **Mitigation:** Adaptive hardware inspection (`hardware.py`) automatically scales batch size, grad accumulation, and sequence length for CPU vs CUDA GPU, and reports realistic ETA before training.
4. **Data Leakage & License Contamination:** Mixing unverified/incompatible HF datasets or random line splits risks test leakage and license violations. **Mitigation:** Mandatory license allowlist + quarantine directory + entity/source group-aware 90/5/5 split + exact/near-duplicate leakage detector.

---

## 5. Recommended Initial Training Configurations (CPU-Safe & GPU-Ready)

| Parameter | `GNNM-Tiny-01-GK-v1.0` | `BumbleCore-12M-GK-v1.0` |
| :--- | :--- | :--- |
| **Init Checkpoint (Read-Only)** | `models/gnnm-01-tiny/model.pt` | `models/gnnm-01-12m/model.pt` |
| **Output Release Dir** | `models/gnnm-tiny-01-gk-v1.0/` | `models/bumblecore-12m-gk-v1.0/` |
| **Sequence Length** | `128` (CPU) / `256` (GPU, max `256`) | `256` (CPU) / `512` (GPU, max `512`) |
| **Micro Batch × Grad Accum** | `4 × 2` (eff. 8) | `2 × 4` (eff. 8) |
| **CPT LR / SFT LR** | `8e-4` / `3e-4` (cosine + 10% warmup) | `5e-4` / `2e-4` (cosine + 10% warmup) |
| **Weight Decay / Grad Clip** | `0.01` / `1.0` | `0.02` / `1.0` |
| **Precision** | `fp32` (CPU) / `bf16` (CUDA) | `fp32` (CPU) / `bf16` (CUDA) |
| **Curriculum Emphasis** | Compact high-quality facts, ID+EN basics, concise QA, calibrated uncertainty | Full Tiny-01 curriculum + expanded passages, concept explanation, comparison, multi-step reasoning |
