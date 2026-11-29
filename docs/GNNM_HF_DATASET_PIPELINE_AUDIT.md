# GajahMada AI — GNNM Hugging Face Dataset Acquisition & Governance Pipeline
## BATCH 1 Technical Audit & Architecture Mapping (Release 2.6)

**Audit Date:** 2026-11-29  
**Active Branch & Commit:** `main @ bd97ff8` (clean working tree)  
**Target Model:** `GNNM-BumbleCore-300M` (`303,350,784` exact trainable parameters, `vocab_size=32,000`, `max_seq_len=2,048`, `target_tokens=3,276,800,000`, Release `2.6` identity preserved)

---

## 1. Existing Repository Components & Reuse Mapping

To avoid duplicate implementations and preserve full backward compatibility, the new package **`gajahmada_ai/gnnm/data/huggingface/`** will reuse and compose existing verified modules:

| Existing Module | Verified Capabilities Present | Planned Reuse / Integration |
| :--- | :--- | :--- |
| `gajahmada_ai/gnnm/tokenizer.py` (`GNNMBPETokenizer`) | Native pure-Python lossless Byte-Level BPE (`32,000` vocab, fast heap-indexed training, chunk cache, chat special tokens). | Used directly by `token_counter.py`, `dataset_mixer.py`, and `dataset_pipeline.py`. Never replaced by external HF tokenizers or word-count heuristics. |
| `gajahmada_ai/gnnm/bumblecore/data_pipeline.py` | `redact_pii()`, `detect_language()`, `compute_quality_score()`, `pack_multiturn_sft_pairs()` (`-100` non-assistant target masking), `validate_gnnm_tokenizer()`. | Reused by `normalizer.py`, `quality_filter.py`, and `language_classifier.py` (extended for regional languages & code without breaking existing callers). |
| `gajahmada_ai/gnnm/bumblecore/dataset_governance.py` | `BoundedStreamingPreprocessor` (SQLite WAL `fingerprints.db`, 64-bit `_simhash64` + 4×16-bit LSH bands, `source_doc_id` split pinning), `_resolve_safe_split_path()`, `validate_dataset_and_manifest()`, `validate_sft_dataset()`. | Core hashing/LSH/path-safety primitives reused in `deduplicator.py` & `dataset_manifest.py`; output manifests remain 100% compatible with `train.py` governance checks. |
| `gajahmada_ai/gnnm/bumblecore/streaming_loader.py` | `StreamingPretrainDataset` & `StreamingSFTDataset` (lazy tokenization, bounded shuffle buffer, `skip_sequences` cursor, RSS telemetry). | Consumes mixed/validated JSONL corpora directly during pretraining and SFT without full-RAM loading. |
| `gajahmada_ai/gnnm/bumblecore/checkpoint_trust.py` | `compute_tokenizer_sha256()`, `canonical_json_sha256()`, Ed25519 `NodeIdentity` signing/verification. | Reused in `dataset_manifest.py` and distributed shard verification so tokenizer & manifest hashes match `checkpoint_trust.py` bit-for-bit. |
| `gajahmada_ai/gnnm/trainer.py` | Exact zero-overshoot `target_tokens` accounting (`raw_input_tokens`, `valid_training_tokens`, `loss_bearing_target_tokens`, `tokens_consumed`, `validation_tokens`). | `token_counter.py` implements identical definitions so offline dataset token counts match `GNNMTrainer` consumption exactly. |
| `gajahmada_ai/security/crypto.py` & `network/` | Ed25519 `NodeIdentity`, signed `GIPMessage`, `SovereignPeerNode`. | Reused in Batch 5 for signed shard manifests, duplicate-shard rejection, and coordinator verification. |

---

## 2. Gaps & Technical Issues Identified During Live Code Audit

### A. Real SFT Initialization Bugs Found in `gajahmada_ai/gnnm/train.py` (Section 12)
1. **Tokenizer Inheritance Bug (`train.py:230`):**
   - `resolved_tok_path = tokenizer_path or (os.path.join(out_dir, "tokenizer.json") if resume != "none" else None)`
   - On the first SFT run (`--stage sft --resume ./models/bumblecore-300m/pretraining`), `out_dir` is `./models/bumblecore-300m/sft` (which does not have `tokenizer.json` yet). Instead of loading `./models/bumblecore-300m/pretraining/tokenizer.json` (`vocab_size=32,000`), `train.py` instantiates a default 263-token `GNNMBPETokenizer()`, breaking `303.35M` checkpoint compatibility!
2. **Pretraining Optimizer & Dataset Cursor Bleed into SFT (`train.py:320-329`):**
   - Passing `--resume ./models/bumblecore-300m/pretraining` into `--stage sft` calls `trainer.resume_from_checkpoint(...)` with the **SFT** `dataset_manifest_sha256`, which immediately raises `ValueError: DATASET_MANIFEST_HASH_MISMATCH`.
   - Worse, if `--allow-resume-mismatch` is passed, `resume_from_checkpoint()` loads pretraining's `optimizer_state_dict`, `global_step`, `tokens_consumed`, and `dataset_cursor` (skipping SFT records!), violating Section 12 (*fresh SFT optimizer/scheduler, separate SFT provenance, not treated as a resume of the pretraining dataset*).
   - **Remediation Planned (Batch 6):** Introduce explicit `--init-from <pretraining_ckpt_dir>` (and auto-detect cross-stage `pretraining → sft` initialization) that verifies the pretrained checkpoint via `verify_trusted_checkpoint()`, loads **only** pretrained model weights + locked pretrained `tokenizer.json`, starts SFT with a fresh AdamW optimizer/scheduler at `step=0, cursor=0, tokens=0`, and records `pretrained_base_checkpoint_sha256` in SFT `run_metadata.json`.

### B. Missing Hugging Face Acquisition, Governance, Mixing & Shard Modules
1. **HF Discovery & Resumable Streaming Download (`Batch 2`):** Need `hub_client.py` (using lightweight `httpx` already in `requirements.txt` for Vercel-safe metadata/discovery, never exposing `HF_TOKEN` to frontend) and `dataset_downloader.py` (supporting `datasets.load_dataset(..., streaming=True)` on worker nodes + resumable shard/row cursors on disk).
2. **9-State Dataset Registry & 6-Tier License Engine (`Batch 3`):** Need `dataset_registry.py` (`DISCOVERED`, `PENDING_REVIEW`, `APPROVED`, `REJECTED`, `DOWNLOADING`, `PROCESSING`, `VALIDATED`, `READY_FOR_TRAINING`, `ARCHIVED` — enforcing `READY_FOR_TRAINING` gate) and `license_validator.py` (`PERMISSIVE`, `ATTRIBUTION_REQUIRED`, `NON_COMMERCIAL`, `RESEARCH_ONLY`, `RESTRICTED`, `UNKNOWN`, manual reviewer approval evidence, commercial-corpus protection, attribution retention).
3. **Expanded Quality, Encoding/HTML Normalization, Multi-Dataset Dedup & Language/Code Classifier (`Batch 3`):** Need mojibake/broken-encoding detection, HTML tag/entity stripping, repeated-char spam detection, multi-format SFT normalization (`instruction/response`, `question/answer`, `messages`), ID/EN/MS/JV/SU + programming language classification, and cross-dataset SQLite WAL deduplication + split-leakage detection.
4. **Exact BumbleCore Token Counter & Reproducible Weighted Dataset Mixer (`Batch 4`):** Need `token_counter.py` aligned 1:1 with `GNNMTrainer` and `dataset_mixer.py` supporting category weights (e.g., ID 40% / Multilingual 20% / Reasoning 15% / Knowledge 15% / Programming 10%), dominance caps, seeded deterministic sampling, disjoint `train/validation/test` mixing, and honest actual-vs-target token distribution reporting.
5. **Cryptographic Dataset Manifest, Resumable Processing Cursor & Distributed Node Sharding (`Batch 5`):** Need `dataset_manifest.py` + `dataset_pipeline.py` with checkpointable processing cursors and Ed25519-signed worker shard manifests + coordinator duplicate-shard/hash verification.
6. **Observatory Telemetry & Vercel Boundary (`Batch 7`):** Expose dataset lifecycle counts, category/language distributions, quality scores, and 3.2768B token budget progress in Brain Observatory while strictly distinguishing *discovered*, *downloaded*, *processed*, *approved*, and *actually consumed in training* — with zero `torch`/`datasets`/`faiss` added to Vercel `requirements.txt`.

---

## 3. Planned Package Structure (`gajahmada_ai/gnnm/data/huggingface/`)

```text
gajahmada_ai/gnnm/data/
├── __init__.py
└── huggingface/
    ├── __init__.py
    ├── hub_client.py            # Batch 2: HF Hub REST API client (httpx, server-side HF_TOKEN only)
    ├── dataset_discovery.py     # Batch 2: Search, card/split/column/version/size inspection, 5 categories
    ├── dataset_downloader.py    # Batch 2: Selective download & true streaming with resumable cursor
    ├── dataset_registry.py      # Batch 3: Persistent SQLite/JSON 9-state dataset lifecycle registry
    ├── license_validator.py     # Batch 3: 6-tier license classifier, commercial guard, manual approval proof
    ├── normalizer.py            # Batch 3: UTF-8/HTML cleaning, PII redaction, Pretrain & 4-format SFT normalizer
    ├── language_classifier.py   # Batch 3: ID, EN, MS, JV, SU & programming language classifier
    ├── quality_filter.py        # Batch 3: Configurable structural/spam/noise/length/conversation auditor + stats
    ├── deduplicator.py          # Batch 3: SQLite WAL exact SHA-256 + 64-bit SimHash (within/cross-dataset & split leakage)
    ├── token_counter.py         # Batch 4: Official GNNMBPETokenizer exact raw/valid/loss-bearing/val accounting
    ├── dataset_mixer.py         # Batch 4: Seeded weighted multi-category mixer, dominance cap, actual distribution report
    ├── dataset_manifest.py      # Batch 5: Immutable HF revision, SHA-256 content/tokenizer hashes, approval verification
    └── dataset_pipeline.py      # Batch 5: Resumable streaming orchestrator + distributed node shard worker/coordinator
```
