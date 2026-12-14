# GajahMada 3.0 — OptiCore-1B Rust Engine & BumbleCore-300M Adaptation Guide

**OptiCore-1B (`gnnm-opticore-1b`)** is the 1.06B-parameter GNNM foundation tier introduced in **GajahMada 3.0**. It combines:
1. A lightweight native **Rust inference & HTTP serving engine** (`rust/opticore-engine/`, built on `candle-core` + `candle-nn` + `axum` with zero-copy `mmap` `safetensors`).
2. **Function-preserving weight upcycling** (`scripts/upcycle_bumblecore_to_opticore_1b.py`) from `GNNM-BumbleCore-300M`, keeping 100% `GNNMBPETokenizer` (`vocab_size=32000`) compatibility.
3. **Full additive integration** with GajahMada's `ModelRouter`, Developer Portal (`/v1/models/gnnm-opticore-1b/chat/completions`), U-UAAE Arbitration, AWI, GDPACS, and Vercel Control Plane.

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

## 3. Upcycle BumbleCore-300M Weights to OptiCore-1B

```bash
python scripts/upcycle_bumblecore_to_opticore_1b.py \
  --source-dir ./models/bumblecore-300m-export \
  --output-dir ./models/opticore-1b-init \
  --precision bf16
```

This generates `model.safetensors`, `config.json`, `tokenizer.json`, and `release_metadata.json` ready for both Rust inference and continued GPU training/distillation.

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
