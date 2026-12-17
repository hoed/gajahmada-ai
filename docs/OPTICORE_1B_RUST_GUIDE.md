# GajahMada 3.1 — OptiCore-1B Rust Engine, Training Orchestrator & HF Space Guide

**OptiCore-1B (`gnnm-opticore-1b`)** is the 1.06B-parameter GNNM foundation tier introduced in GajahMada 3.0 and hardened in **GajahMada 3.1**. It combines:
1. A lightweight native **Rust inference & HTTP serving engine** (`rust/opticore-engine/`, built on `candle-core` + `candle-nn` + `axum` with zero-copy `mmap` `safetensors` and fail-closed Bearer authentication).
2. **Function-preserving weight upcycling** (`scripts/upcycle_bumblecore_to_opticore_1b.py`) from `GNNM-BumbleCore-300M`, keeping 100% `GNNMBPETokenizer` (`vocab_size=32000`) compatibility.
3. **Multi-Compute Training Orchestrator** (`gajahmada_ai/learning/orchestrator.py`, `scripts/train_opticore_1b_windows.ps1`, `scripts/colab_train_opticore_1b.py`) with monotonic fencing leases and Ed25519/GQSA-ready signed checkpoint manifests.
4. **Independent Hugging Face Docker Space** (`deploy/hf-space-opticore-1b/`) and full integration with GajahMada's `ModelRouter`, Developer Portal (`/v1/models/gnnm-opticore-1b/chat/completions`), U-UAAE Arbitration, AWI, GDPACS, and Vercel Control Plane.

---

## 1. Architecture Comparison

| Parameter | `BUMBLECORE-300M` | `OPTICORE-1B` |
|---|---:|---:|
| Exact Parameters | `303,350,784` | `1,057,581,056` |
| `vocab_size` | `32,000` | `32,000` (shared tokenizer) |
| `d_model` | `1,024` | `2,048` |
| `n_layers` | `24` | `22` |
| `n_heads` / `n_kv_heads` | `16` / `4` | `16` / `4` |
| `d_ff` (SwiGLU) | `2,816` | `5,632` |
| `max_seq_len` | `2,048` | `4,096` |
| Runtime | PyTorch / Gateway | Rust `opticore-engine` |

---

## 2. Build the Rust Engine

```bash
cargo test --manifest-path rust/opticore-engine/Cargo.toml
cargo build --release --manifest-path rust/opticore-engine/Cargo.toml
# Optional CUDA build on GPU servers:
# cargo build --release --features cuda --manifest-path rust/opticore-engine/Cargo.toml
```

---

## 3. Windows 11 Training & BumbleCore-300M Weight Upcycling

OptiCore-1B (`1,057,581,056` parameters) requires **≥ 12 GB VRAM** (16–24 GB recommended, e.g. RTX 3060 12GB / 4080 / 3090 / 4090) for full-parameter training with `gradient_checkpointing` + `AdamW8bit`.

On **Windows 11 PowerShell**:

```powershell
# 1. Verify GPU VRAM & smoke test (safe, zero HF upload)
.\scripts\train_opticore_1b_windows.ps1 -SmokeTest
.\scripts\train_opticore_1b_windows.ps1 -HardwareCheck

# 2. Run governed continued pretraining (auto-upcycles from Hoedhud/GNNM_bumblecore_300m
#    without modifying 300M, saves checkpoints/opticore-1b/, and uploads to Hoedhud/GNNM_opticore_1b)
.\scripts\train_opticore_1b_windows.ps1 -TargetTokens 50000000 -PushEverySteps 20
```

Manual Python upcycling (if needed standalone):

```bash
python scripts/upcycle_bumblecore_to_opticore_1b.py \
  --source-dir ./models/bumblecore-300m-export \
  --output-dir ./models/opticore-1b-init \
  --precision bf16
```

---

## 4. Run the Rust Inference Gateway & Connect to Vercel

```bash
GAJAHMADA_INFERENCE_KEY_OPTICORE_1B="your-server-secret" \
./rust/opticore-engine/target/release/opticore-engine \
  --model-dir ./models/opticore-1b-init \
  --host 0.0.0.0 \
  --port 8091
```

On Vercel (or your local GajahMada Control Plane), set:
- `GAJAHMADA_INFERENCE_URL_OPTICORE_1B=https://your-opticore-node-domain`
- `GAJAHMADA_INFERENCE_KEY_OPTICORE_1B=your-server-secret`

Vercel stays well below its `50 MB` Python bundle limit (`rust/` is excluded via `.vercelignore`) and routes `gnnm-opticore-1b` requests over authenticated HTTPS to the Rust server.
