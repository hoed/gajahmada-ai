# Changelog

All notable changes to **GajahMada AI** are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [2.6.0] - 2026-11-29

### Added
- **Hugging Face Dataset Acquisition & Governance (`gajahmada_ai/gnnm/data/huggingface/`):**
  - Hub search & dataset card inspection (`hub_client.py`, `dataset_discovery.py`), resumable HTTP `Range` streaming downloader (`dataset_downloader.py`), 6-tier license validator (`license_validator.py`), and 9-state SQLite WAL dataset registry (`dataset_registry.py`).
  - Streaming text & 4-schema SFT normalization (`normalizer.py`), deterministic language/code classifier (`language_classifier.py`), quality filter (`quality_filter.py`), and SQLite WAL SHA-256 + 64-bit SimHash deduplicator (`deduplicator.py`).
  - Official `GNNMBPETokenizer` token accounting (`token_counter.py`), configurable multi-category corpus mixer (`dataset_mixer.py`, `configs/bumblecore_dataset_mix.yaml`), manifest verification (`dataset_manifest.py`), and single/multi-node shard curation (`dataset_pipeline.py`).
- **BumbleCore 300M Training & Export Tooling (`gajahmada_ai/gnnm/bumblecore/`):**
  - 303.35M-parameter Decoder-Only Transformer configuration (`configs/bumblecore_300m.yaml`), heap-indexed 32K Byte-Level BPE training (`tokenizer.py`), periodic checkpointing (`--save-every`), exact resume (`trainer.py`), cross-stage `--init-from` SFT weight loading (`train.py`), PyTorch/Safetensors export parity verification (`export.py`), and HF Model Card sync CLI (`scripts/sync_bumblecore_hf_card.py`).
  - Published experimental initial GPU checkpoint (`step 60`, `3,932,160` Wikipedia ID+EN tokens, `val_loss = 8.79296`) to [`Hoedhud/GNNM_bumblecore_300m`](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m) with reproducible Google Colab notebook (`notebooks/train_bumblecore_300m_colab.ipynb`).
- **Observatory & CI Hygiene:**
  - Added `/api/v2/observatory/datasets` telemetry endpoint, GitHub Actions CI + `pip-audit` OSV dependency scanning + secret scanning (`.github/workflows/ci.yml`), Dependabot configuration (`.github/dependabot.yml`), and `SECURITY.md`.

### Changed
- Enforced strictly read-only execution on unauthenticated `POST /ai/chat` (matching `/api/v2/intelligence/ask`), preventing unauthenticated memory, working-buffer, or ledger writes.
- Extended SSRF validation (`ssrf.py`, `p2p.py`) with DNS A/AAAA inspection, IPv4-mapped IPv6 unpacking, CGNAT/IMDSv6 blocks, and `follow_redirects=False` on P2P HTTP clients.
- Restricted `POST /api/v2/knowledge/promote/{record_id}` to block `SESSION`/`AGENT` promotion and require distinct organizations across federated `node_attestations`.
- Redacted internal peer endpoint URLs on unauthenticated network status routes and simplified public documentation (`README.md`, `ARCHITECTURE.md`) to distinguish active runtime capabilities from analytical/experimental components.

---

## [2.5.0] - 2026-11-26

### Added
- Hybrid external knowledge retrieval (`gajahmada_ai/knowledge/`): SQLite WAL chunk ingestion, `SourceRegistry` lineage, `FaissLocalProvider` (optional local `faiss-cpu`) + `LightweightRetrievalProvider` fallback, curated offline fact base (`world_facts.py`), and question–answer relevance gate (`answer_relevance.py`).
- Brain Observatory UI (`/brain`) and `/api/v2/observatory/*` inspection routes with RBAC redaction and bounded SSE streaming.
- Analytical parameter calculator and VRAM/FLOPs resource estimator (`resource_estimator.py`) for GNNM model presets.

---

## [2.0.0] - 2026-11-24

### Added
- From-scratch PyTorch `GNNMTransformer` (`RMSNorm + RoPE + GQA + SwiGLU`) and lossless Byte-Level BPE (`GNNMBPETokenizer`), with small local CPU reference checkpoints (`GNNM-01-Tiny` 918K params, `GNNM-01-12M` 11.24M params).
- Symbolic AST math/logic reasoner, evidence scorer, contradiction detector, 5-tier SQLite persistent memory (`MemoryManager`), and 9-scope `MemoryAuthorizationService`.
- Ed25519 `NodeIdentity`, signed GIP/2.0 peer messaging with SQLite WAL replay protection, hash-chained local signed event ledger, and Python SDK (`sdk/gajahmada_sdk/`).
