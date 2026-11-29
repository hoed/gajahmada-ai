# GajahMada AI — System Architecture (`ARCHITECTURE.md`)

## 1. Design Scope & Honest Runtime Boundaries

GajahMada AI separates its **lightweight Python web control plane** from **heavy PyTorch model training and inference** so the repository can run locally on a laptop CPU or as a serverless demo while supporting external GPU workflows for custom Transformer experiments:

1. **No Mandatory External LLM APIs:** Core query handling, document retrieval, scoped SQLite memory, and cryptographic signing run locally without OpenAI, Gemini, or Claude keys.
2. **Transparent Capability Reporting:** Endpoints (`/health`, `/api/v2/intelligence/diagnose`, `/api/v2/platform/status`) report actual runtime state (`neural_inference_active: false` when no model checkpoint is present on disk, rather than simulating neural generation).
3. **Strict State Separation:** Ingested documents (`external_knowledge.db`), operational 5-tier memory (`gajahmada_v2.db`), and neural checkpoints (`./models/`) are stored and authorized independently. Live chat requests never modify model weights, and unauthenticated chat requests never write to server memory or the event ledger.
4. **Analytical Presets vs. Trained Checkpoints:** Small `GNNM-01-*` checkpoints can be trained locally on CPU; `GNNM-BumbleCore-300M` (`303,350,784` parameters) has a verified GPU training/export pipeline and an early experimental 60-step (`3,932,160`-token) checkpoint on Hugging Face; larger presets (`OPTICORE 1B–7B`, `TITANFORGE 30B–120B`) are **analytical parameter and VRAM/FLOPs calculators only** (`resource_estimator.py`).

---

## 2. Data & Query Flow

```mermaid
flowchart LR
    REQ["HTTP Request + Credentials"] --> AUTH["AuthManager & AccessContext<br/>(9-Scope Visibility Policy)"]
    AUTH --> PIPE["CognitiveReasoningPipeline<br/>Intent · Symbolic Math/Logic · Relevance Gate"]

    PIPE --> EXT["HybridKnowledgeRetriever (SQLite WAL)<br/>BM25 / Optional Local FAISS + Offline Facts"]
    PIPE --> MEM["MemoryManager (SQLite WAL)<br/>Working · Semantic · Episodic · Procedural · Collective"]
    PIPE --> ROUTER["ModelRouter (Optional Local PyTorch / ONNX)"]

    EXT --> CTX["TokenBudgetContextBuilder<br/>(<untrusted_retrieved_data> Delimiters)"]
    MEM --> CTX
    CTX --> PIPE
```

### Key Runtime Contracts
- **Retrieval Providers (`gajahmada_ai/knowledge/providers.py`):** Uses `FaissLocalProvider` when `faiss-cpu` is installed locally, falling back automatically to pure-Python `LightweightRetrievalProvider` in minimal/serverless environments.
- **Answer Relevance Gate (`gajahmada_ai/cognition/answer_relevance.py`):** Checks candidate passages against query focus terms (ordinals, dates, numbers, named entities) and abstains cleanly when no relevant evidence exists.
- **Scoped Authorization (`gajahmada_ai/security/context.py`, `memory/authorization.py`):** Enforces fail-closed access checks across `PRIVATE`, `SESSION`, `AGENT`, `ORGANIZATION`, `LOCAL`, `SHARED`, `DISTRIBUTED_SHARED`, `COLLECTIVE`, and `PUBLIC`. Unauthenticated callers have `organization_id`, `agent_id`, and `session_id` headers stripped automatically.

---

## 3. Native `GNNM` Model & Dataset Pipeline (`gajahmada_ai/gnnm/`)

- **Transformer Architecture (`model.py`, `config.py`):** Pre-Norm RMSNorm, Rotary Positional Embeddings (RoPE), Grouped-Query Causal Attention (GQA), SwiGLU feed-forward layers, and optional gradient checkpointing, paired with a heap-indexed Byte-Level BPE tokenizer (`tokenizer.py`).
- **Hugging Face Dataset Governance (`data/huggingface/`):**
  - **Discovery & Download:** `hub_client.py`, `dataset_discovery.py`, and `dataset_downloader.py` inspect Hub metadata and stream splits with HTTP `Range` resume.
  - **License & Lifecycle Gate:** `license_validator.py` and SQLite WAL `dataset_registry.py` enforce 6 license categories, sealed `ReviewerApprovalEvidence`, and a 9-state lifecycle (`DISCOVERED` → `READY_FOR_TRAINING`).
  - **Curation & Mixing:** `normalizer.py` (NFC, PII redaction, 4 SFT conversation schemas), `language_classifier.py`, `quality_filter.py`, `deduplicator.py` (SHA-256 + 64-bit SimHash), `token_counter.py`, `dataset_mixer.py` (`configs/bumblecore_dataset_mix.yaml`), `dataset_manifest.py`, and `dataset_pipeline.py`.
- **Training, Resume & Export (`train.py`, `trainer.py`, `bumblecore/`):**
  - Streaming JSONL pretraining and 4-format SFT with `-100` prompt masking, zero-overshoot token accounting, periodic checkpointing (`--save-every`), 7-dimension exact resume, and cross-stage `--init-from` weight initialization.
  - `checkpoint_trust.py` and `export.py` verify tensor shapes, finite values, SHA-256 provenance, and PyTorch ↔ Safetensors logit parity (`max_logit_diff = 0.0`) prior to Hugging Face upload.

---

## 4. Security & Peer Protocol Controls

- **API Authentication & Rate Limiting (`security/auth.py`, `security/rate_limit.py`, `api/http_utils.py`):** Constant-time token checks, 256-bit random admin keys (`0600`), sliding-window IP rate limiting with trusted-proxy resolution, and bounded concurrent SSE streams.
- **SSRF & Outbound P2P Hardening (`security/ssrf.py`, `network/p2p.py`):** Rejects non-HTTP(S) schemes, credentials in URLs, restricted internal ports, link-local/cloud metadata IPs (including IPv4-mapped IPv6, CGNAT, and AWS IPv6 IMDS), `.internal` hostnames, DNS A/AAAA records resolving to private/metadata ranges, and HTTP redirects (`follow_redirects=False`). Peer endpoint URLs are redacted for unauthenticated callers.
- **Knowledge Promotion & Audit Ledger (`api/v2_routes.py`, `blockchain/chain.py`):** `POST /api/v2/knowledge/promote/{record_id}` blocks `PRIVATE`/`SESSION`/`AGENT` records and requires >= 2 Ed25519 attestations from distinct trusted nodes and distinct federated organizations before granting `INDEPENDENTLY_VERIFIED`. State transitions are recorded in a hash-chained Ed25519-signed local JSON ledger.

---

## 5. Deployment Modes

| Mode | Persistence | Neural Inference & Training | Intended Use |
| :--- | :--- | :--- | :--- |
| **Local Python / Server** | Local SQLite WAL (`knowledge_store/`) + optional PostgreSQL / Supabase | Optional local PyTorch (`GNNM-01-*`, `BumbleCore 300M`) & optional `faiss-cpu` | Development, self-hosted knowledge node, small CPU training |
| **External CUDA GPU / Colab** | Google Drive / persistent volume | Full `BumbleCore 300M` streaming pretraining, SFT, & Safetensors export | Model training & checkpoint export ([`notebooks/train_bumblecore_300m_colab.ipynb`](notebooks/train_bumblecore_300m_colab.ipynb)) |
| **Vercel Free Serverless** | Ephemeral `/tmp` SQLite (or optional external Supabase) | **Disabled by design** (`<50 MB` bundle; no `torch`/`faiss`/`datasets`) | Lightweight public UI, Observatory inspection, & analytical estimators |
