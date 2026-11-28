# GajahMada GNNM BumbleCore 300M — Resource Plan, Preflight & Measured GPU Telemetry (Release 2.6)

**Model Configuration:** `configs/bumblecore_300m.yaml`  
**Exact Trainable Parameters:** `303,350,784` (`303.35M`, Dense Decoder-Only Transformer: 24 layers, `d_model=1024`, GQA 16:4, SwiGLU `d_ff=2816`, `vocab_size=32,000`, `max_seq_len=2,048`, tied embeddings).

---

## 1. Analytical Resource Estimates (`THEORETICAL_ANALYTICAL_ESTIMATE`)

| Resource Component | Analytical Estimate (Mixed Precision + AdamW) |
| :--- | :---: |
| **Weights (BF16 / FP16)** | `0.565 GB` |
| **Gradients (BF16 / FP16)** | `0.565 GB` |
| **AdamW Optimizer States (FP32 master + m + v)** | `3.390 GB` |
| **Activations (`micro_batch=2`, `seq_len=2048`, Gradient Checkpointing ON)** | `~0.442 GB` |
| **Total Training VRAM (with CUDA allocator & workspace headroom)** | **`~5.0–9.0 GB`** |
| **Supported Single-GPU Targets** | **Tesla T4 (`15 GB`, auto `fp16` fallback if needed) · RTX 4090 / L4 (`24 GB`) · A10G / A100 / H100 (`24–80 GB`)** |
| **Inference-Only Export Artifact (`model.pt` / `model.safetensors`)** | `1.21 GB` (`model.pt`) / `1.34 GB` (`model.safetensors`, cloned tied head) |
| **Configured Full Token Budget (`2 × 16 × 2048 × 50,000`)** | **`3,276,800,000 tokens` (`65,536 tokens/step`)** |
| **Chinchilla-Optimal Reference (`20 × N`, theoretical)** | `~6.07 Billion tokens (reference only — NOT the configured YAML budget)` |

---

## 2. Verified Runtime Environments

### A. External Cloud GPU — Google Colab Tesla T4 (`MEASURED_GPU_RUN`, 2026-11-28)
- **GPU / VRAM / System RAM:** `Tesla T4` (`14.56 GB` VRAM) · `12.67 GB` system RAM (`10.67 GB` available) · `108.66 GB` free disk.
- **Tokenizer Training (`32,000` vocab on 2,000 Wikipedia ID+EN docs):** **`77.7s`** (heap-indexed `GNNMBPETokenizer`).
- **Streaming Loader RAM Delta (`404.7 MB` `train.jsonl`):** **`+797.36 MB`** (`initial_ram_mb: 650.87 → peak_ram_mb: 1448.23` via `StreamingPretrainDataset`).
- **Measured Step Throughput:** **`~95–104s / optimizer step`** (`65,536` tokens/step, `796 tokens/sec`), auto-checkpointing every `5` steps (`--save-every 5`) with verified `EXACT_STATE_RESTORED` across sessions.

### B. Local Development Host & Vercel Free Control Plane
- **CPU-Only Host (`.venv312`, `CUDA: False`):** Preflight returns **`BLOCKED_INSUFFICIENT_RESOURCES`** (`GPU_REQUIRED_FOR_FULL_TRAINING`) for full 300M pretraining while supporting `--smoke` validation, analytical estimation, and unit/acceptance testing.
- **Vercel Free (`VERCEL=1`):** Preflight returns **`VERCEL_FREE_FORBIDDEN`** (training is strictly disabled on serverless; control plane & Release Gate inspection remain live under 50 MB).

## 3. Running Preflight
```bash
.venv312/bin/python -m gajahmada_ai.gnnm.train --config configs/bumblecore_300m.yaml --stage pretraining --preflight
```
