# GajahMada AI — BumbleCore Native Inference Architecture & Deployment Guide

> **Release Scope:** Preserves GajahMada AI **Release 2.6**. Inference readiness and API parity verify technical execution only — they do **not** imply that an experimental or early-stage checkpoint is converged for general-purpose production chat.

---

## 1. Native Inference Architecture

GajahMada AI separates the lightweight web control plane from heavy neural compute:

```text
Browser / Client
      │  (HTTPS, never sees GAJAHMADA_INFERENCE_KEY)
      ▼
Vercel Control Plane (main.py / FastAPI)
  ├── Static UI (/chat, /dashboard, /brain, /model-factory)
  ├── GNNM Knowledge & Scoped Memory (SQLite WAL / Supabase pgvector)
  ├── CognitiveReasoningPipeline & ModelRouter
  │     ├── NATIVE_ONLY / NATIVE_WITH_KNOWLEDGE / EXTERNAL_PROVIDER_DISABLED
  │     └── RemoteBumbleCoreGatewayBackend (SSRF-guarded HTTPS)
  │
  │  X-API-Key: <GAJAHMADA_INFERENCE_KEY>
  ▼
Dedicated Inference Node (Local GPU / Server / Docker)
  └── gajahmada_ai/inference_server/app.py (FastAPI)
        ├── GET  /health
        ├── GET  /v1/models
        ├── POST /v1/generate
        └── POST /v1/chat/completions
              │
              ▼
        BumbleCoreInferenceRuntime (gajahmada_ai/gnnm/inference.py)
          ├── GNNMTransformer (Pre-Norm RMSNorm, RoPE, GQA, SwiGLU)
          └── GNNMBPETokenizer (tokenizer.json, SHA-256 & vocab parity verified)
```

### Separation of Responsibilities
- **Vercel Free (`VERCEL=1`)**: Runs only control-plane dependencies (`requirements.txt`, `<50 MB`). Never imports or bundles `torch`, `cuda`, or `faiss-cpu` (`BumbleCoreInferenceRuntime` explicitly refuses local weight loading when `VERCEL=1`).
- **BumbleCore Inference Node**: Runs `scripts/run_bumblecore_inference_server.py` locally or inside `Dockerfile.inference` on CPU or NVIDIA CUDA GPU.
- **GNNM Knowledge & Memory**: Modular retrieval (`ExternalKnowledgeController`, SQLite WAL, optional local `faiss-cpu`, `KnowledgeGraph`, `MemoryService`) feeds `CognitiveReasoningPipeline` and `HybridInferenceCombiner`.

---

## 2. Inference Modes & Model Independence

Configured via `GAJAHMADA_INFERENCE_MODE` (see `gajahmada_ai/neural/independence.py`):

| Mode | Retrieval | Generation Source | Behavior When Native Model Unavailable |
| :--- | :--- | :--- | :--- |
| `NATIVE_ONLY` | Bypassed | Native BumbleCore exclusively | Returns explicit `NATIVE_MODEL_UNAVAILABLE` (`verification_status="UNVERIFIED"`), **zero** fallback to external APIs or heuristic synthesizers |
| `NATIVE_WITH_KNOWLEDGE` *(default)* | Enabled (FAISS / Knowledge Graph / Memory) | Native BumbleCore conditioned on retrieved context | Combines verified evidence when native weights are absent |
| `EXTERNAL_PROVIDER_DISABLED` | Enabled | Local / Native only | Blocks external LLM providers |

Every execution records an audit entry (`record_inference_audit`) containing `model_id`, `checkpoint_hash`, `inference_node`, `mode`, and `processing_time_ms`.

---

## 3. Checkpoint & Tokenizer Requirements

A valid native checkpoint directory (e.g. `./models/gnnm-01-tiny` or `./models/bumblecore-300m-export`) must contain:
1. `config.json` — Valid `GNNMConfig` / `BumbleCoreConfig` JSON (`vocab_size`, `d_model`, `n_layers`, `n_heads`, `n_kv_heads`, `d_ff`, `max_seq_len`).
2. `model.safetensors` **or** `model.pt` — Compatible state dictionary (loaded with `weights_only=True` fallback for `.pt`, preferring `safetensors` when installed).
3. `tokenizer.json` — Matching `GNNMBPETokenizer` artifact.

### Runtime Verification Checks (`BumbleCoreInferenceRuntime`)
- **Tokenizer presence:** Missing `tokenizer.json` raises `CheckpointTokenizerMissingError`.
- **Vocabulary parity:** `config.vocab_size == tokenizer.vocab_size == tok_embeddings.shape[0] == lm_head.shape[0]`, otherwise raises `VocabularyMismatchError`.
- **Integrity & provenance:** Computes SHA-256 digests of weight and tokenizer files and checks tensor finiteness (no `NaN`/`Inf`), raising `CheckpointIntegrityError` on corruption.

---

## 4. Environment Variables

| Variable | Where Set | Description | Default |
| :--- | :--- | :--- | :--- |
| `GAJAHMADA_INFERENCE_URL` | Vercel / Control Plane | Base URL of the dedicated BumbleCore Inference Node | unset |
| `GAJAHMADA_INFERENCE_KEY` | Both Control Plane & Node | Shared secret key for `X-API-Key` / `Bearer` auth (server-side only, never exposed to client JS) | unset |
| `GAJAHMADA_INFERENCE_MODE` | Control Plane & Node | `NATIVE_ONLY`, `NATIVE_WITH_KNOWLEDGE`, or `EXTERNAL_PROVIDER_DISABLED` | `NATIVE_WITH_KNOWLEDGE` |
| `GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR` | Inference Node | Path to checkpoint directory | auto-discovered from `./models/*` |
| `GAJAHMADA_INFERENCE_HOST` | Inference Node | Bind host | `0.0.0.0` |
| `GAJAHMADA_INFERENCE_PORT` | Inference Node | Bind port | `8090` |
| `GAJAHMADA_INFERENCE_DEVICE` | Inference Node | `auto`, `cpu`, or `cuda` | `auto` |
| `GAJAHMADA_INFERENCE_PRECISION` | Inference Node | `auto`, `fp32`, `bf16`, or `fp16` | `auto` |
| `GAJAHMADA_INFERENCE_TIMEOUT_S` | Inference Node | Per-request generation timeout in seconds | `30` |
| `GAJAHMADA_INFERENCE_RATE_LIMIT` | Inference Node | Requests per minute per client IP | `60` |

---

## 5. Deployment Guides

### 5.1 Local CPU / GPU Deployment & Quick Retraining
```bash
# Optional: retrain GNNM-01-Tiny locally on CPU with a .txt / .md / .jsonl corpus directory
.venv312/bin/python scripts/train_gnnm.py \
  --preset GNNM-01-Tiny --corpus-dir datasets/hf_knowledge_base_md_for_rag_1 \
  --vocab-size 1024 --seq-len 128 --steps 600 --sft-steps 80 --batch-size 16 \
  --output ./models/gnnm-01-tiny

export GAJAHMADA_INFERENCE_KEY="replace-with-strong-secret-key"
export GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR="./models/gnnm-01-tiny"
export GAJAHMADA_INFERENCE_DEVICE="auto"   # uses cuda if available, else cpu

.venv312/bin/python scripts/run_bumblecore_inference_server.py --host 0.0.0.0 --port 8090
```

Alternatively, to start the local inference server and expose it over an authenticated Cloudflare Tunnel in one step (auto-falling back to `./models/gnnm-01-tiny` when `GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR` is unset):
```bash
export GAJAHMADA_INFERENCE_KEY="$(openssl rand -base64 32)"
./deploy/cloudflare/start_inference_tunnel.sh
```

### 5.2 Docker Deployment (`Dockerfile.inference` & `docker-compose.inference.yml`)

**CPU Inference Node:**
```bash
export GAJAHMADA_INFERENCE_KEY="replace-with-strong-secret-key"
export BUMBLECORE_CHECKPOINT_NAME="gnnm-01-tiny"
docker compose -f docker-compose.inference.yml up --build -d bumblecore-inference
```

**NVIDIA GPU Inference Node:**
```bash
export GAJAHMADA_INFERENCE_KEY="replace-with-strong-secret-key"
export BUMBLECORE_CHECKPOINT_NAME="bumblecore-300m-export"
docker compose -f docker-compose.inference.yml --profile gpu up --build -d bumblecore-inference-gpu
```

### 5.3 Vercel Control-Plane Connection
1. Expose your inference node over HTTPS (reverse proxy / tunnel / cloud VM).
2. In Vercel Project Settings -> **Environment Variables**, set:
   - `GAJAHMADA_INFERENCE_URL` = `https://your-inference-node.example.com`
   - `GAJAHMADA_INFERENCE_KEY` = `<same secret key as inference node>`
   - `GAJAHMADA_INFERENCE_MODE` = `NATIVE_WITH_KNOWLEDGE` (or `NATIVE_ONLY`)
3. Deploy Vercel using `requirements.txt` (`<50 MB`, zero `torch`/`CUDA`/`faiss`).
4. Verify connectivity via `GET /api/v2/platform/status` (`gateway_connected: true`).

---

## 6. Inference API Reference

All `/v1/*` routes require `X-API-Key: <GAJAHMADA_INFERENCE_KEY>` or `Authorization: Bearer <GAJAHMADA_INFERENCE_KEY>`.

### `GET /health`
Returns node health, `model_loaded` status, active `model_id`, `checkpoint_sha256`, and CPU/RAM/GPU telemetry.

### `GET /v1/models`
Returns OpenAI-compatible model metadata (`object: "list"`, `data: [...]`) including `training_status`, `device`, and `precision`.

### `POST /v1/generate`
Raw prompt generation supporting `prompt`, `max_new_tokens`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `stop`, `seed`, and `stream` (SSE).

### `POST /v1/chat/completions`
Chat-formatted generation supporting `messages` (`role`, `content`), sampling parameters, and `stream: true` (`text/event-stream` with `data: [DONE]`).

**Structured Error Codes:**
- `401 AUTHENTICATION_FAILED` — Invalid or missing inference key.
- `429 RATE_LIMIT_EXCEEDED` — Per-IP rate limit exceeded.
- `503 MODEL_UNAVAILABLE` — No valid checkpoint loaded.
- `504 INFERENCE_TIMEOUT` — Generation exceeded `GAJAHMADA_INFERENCE_TIMEOUT_S`.

---

## 7. Measured Benchmark (Local Session Reference)

Measured directly on this host (`CPU`, `fp32`, `seed=42`, `max_new_tokens=16`, prompt `<|user|> Siapa kamu?\n<|assistant|>`) against the refreshed `./models/gnnm-01-tiny` checkpoint (`vocab_size=1024`, `984,192` parameters, trained `600` pretrain + `80` SFT steps / `1,262,460` tokens over `datasets/hf_knowledge_base_md_for_rag_1`, `val_loss=4.48763`, `perplexity=88.911`):

| Metric | Measured Value |
| :--- | :--- |
| Model ID | `GNNM-01-Tiny` (`984,192` params; `training_status` reports `UNTRAINED_OR_RANDOM_INIT` unless `run_metadata.json` is attached) |
| Device / Precision | `cpu` / `fp32` |
| Checkpoint Load Latency | `62.37 ms` |
| Generation Latency (`16` tokens) | `71.66 ms` |
| Throughput | `223.28 tok/s` |

> **Note:** `GNNM-01-Tiny` (`~0.98M` parameters) is a lightweight CPU reference checkpoint for pipeline and tunnel verification — not a converged conversational LLM. On CUDA GPUs, throughput scales substantially higher with `bf16`/`fp16` autocast; exact GPU throughput depends on GPU SKU and sequence length.

---

## 8. Troubleshooting

- **`503 MODEL_UNAVAILABLE`**: Verify `GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR` points to a directory with `config.json`, `tokenizer.json`, and `model.safetensors` or `model.pt`.
- **`CheckpointTokenizerMissingError`**: Ensure `tokenizer.json` was exported alongside the model weights.
- **`VocabularyMismatchError`**: Re-verify `config.json` `vocab_size` matches `tokenizer.json` and the embedding tensor rows.
- **`Vercel bundle size / import error`**: Confirm `requirements.txt` contains no `torch`, `cuda`, or `faiss-cpu` entries and that `VERCEL=1` routes through `RemoteBumbleCoreGatewayBackend`.
