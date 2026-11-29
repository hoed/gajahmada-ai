# GajahMada AI — GNNM Hugging Face Dataset Acquisition & Governance Guide

**Target Model:** `GNNM-BumbleCore-300M` (`303,350,784` exact trainable parameters)  
**Release Identity:** `Release 2.6` (Preserved — Zero Version Inflation)  
**Target Pretraining Token Budget:** `3,276,800,000` non-padding optimizer-consumed tokens  
**Package Path:** `gajahmada_ai/gnnm/data/huggingface/`

---

## 1. Architectural Purpose & Sovereign Separation

The **GNNM Hugging Face Dataset Acquisition & Governance Pipeline** provides a fail-closed, auditable, streaming-first data engineering stack for acquiring, inspecting, licensing, filtering, deduplicating, tokenizing, mixing, and verifying public Hugging Face Hub corpora before any record is permitted to touch `GNNMTrainer`.

Every module enforces four core platform invariants:

1. **Strict Release 2.6 & Architecture Preservation:** Neither the canonical `GNNM-BumbleCore-300M` architecture (`d_model=1024`, `n_layers=24`, `n_heads=16`, `n_kv_heads=4`, `d_ff=2816`, `vocab_size=32000`, `max_seq_len=2048` → `303,350,784` params) nor the official `GNNMBPETokenizer` is altered.
2. **Vercel Free Control-Plane Isolation:** Heavy dataset downloads, full corpus curation, and GPU training are strictly blocked when `VERCEL=1`. The web control plane (`https://gajahmada.vercel.app`) exposes read-only governance metadata via `/api/v2/observatory/datasets` using `/tmp/hf_dataset_registry.db` (`EPHEMERAL_VERCEL_TMP`) without adding `torch`, `datasets`, `faiss`, or `CUDA` binaries to `requirements.txt`.
3. **Server-Only `HF_TOKEN` Security:** `HuggingFaceHubClient` reads `HF_TOKEN` exclusively from server-side environment variables, strips it from `__repr__()`, and exposes only `{ "authenticated": bool }` via `public_status()`.
4. **Fail-Closed `READY_FOR_TRAINING` Gate:** Discovered, unreviewed, unlicensed, non-commercial (in commercial mode), or unvalidated datasets cannot enter `WeightedDatasetMixer` or `gajahmada_ai/gnnm/train.py`.

---

## 2. End-to-End Pipeline Architecture

```mermaid
flowchart TD
    HUB["1. HuggingFaceHubClient & DatasetDiscoveryEngine<br/>(Keyword / Language / Category Search · Card, Split, Column & Revision Audit)"]
    REG["2. HuggingFaceDatasetRegistry (SQLite WAL)<br/>9-State Lifecycle: DISCOVERED -> PENDING_REVIEW -> APPROVED / REJECTED"]
    LIC["3. DatasetLicenseValidator + ReviewerApprovalEvidence<br/>(6 License Tiers · Commercial Guard · Attribution Lock · Optional Ed25519 Seal)"]
    DL["4. SelectiveDatasetDownloader<br/>(HTTP Range Byte Resume · Bounded-Memory Streaming Cursor)"]
    CUR["5. Streaming Curation Engine<br/>TextNormalizer / SFTFormatNormalizer -> LanguageClassifier -> DataQualityEngine -> SQLiteStreamingDeduplicator"]
    TOK["6. BumbleCoreTokenCounter<br/>(Official GNNMBPETokenizer · Exact Raw / Valid / Loss-Bearing / Validation Tokens)"]
    MAN["7. HFDatasetManifestBuilder & Verifier<br/>(Content SHA-256 · Split Hashes · Tokenizer Hash · Ed25519 Signature)"]
    MIX["8. WeightedDatasetMixer (configs/bumblecore_dataset_mix.yaml)<br/>(3.2768B Budget · 35% Dominance Cap · Zero Cross-Split Leakage)"]
    TRN["9. GNNMTrainer (Pretraining & 4-Format SFT)<br/>(--init-from Weight-Only Load · Actual Consumed Token Reporting)"]

    HUB --> REG
    LIC --> REG
    REG -->|"APPROVED"| DL --> CUR --> TOK --> MAN
    MAN -->|"READY_FOR_TRAINING"| MIX --> TRN
    TRN -->|"record_actual_training_consumption()"| REG
```

---

## 3. Module Reference (`gajahmada_ai/gnnm/data/huggingface/`)

| Module | Primary Classes / Functions | Engineering Responsibility |
| :--- | :--- | :--- |
| `hub_client.py` | `HuggingFaceHubClient`, `validate_repo_id`, `validate_revision` | Pure-`httpx` Hub API client with strict `org/repo` & revision regex guards, retry/backoff, HTTP `Range` streaming, and zero-leakage `public_status()`. |
| `dataset_discovery.py` | `DatasetCategory`, `DatasetInspectionReport`, `DatasetDiscoveryEngine` | Searches & inspects datasets across 5 canonical categories (`indonesian_language`, `multilingual`, `reasoning`, `programming`, `knowledge`), auditing dataset card, splits, columns, row counts, byte size, and `version_changed` drift without downloading bulk shards. |
| `dataset_downloader.py` | `DownloadCursor`, `SelectiveDatasetDownloader` | Selective split/column download, HTTP `Range` byte-offset resume, bounded-memory JSONL/Parquet streaming (`stream_to_jsonl_resumable`), persistent row cursors, and hard `VERCEL=1` execution guard. |
| `license_validator.py` | `LicenseCategory`, `ReviewerApprovalEvidence`, `DatasetLicenseValidator` | Classifies licenses into 6 governance tiers (`permissive`, `attribution_required`, `non_commercial`, `research_only`, `restricted`, `unknown`), blocks `non_commercial`/`research_only`/`restricted` in commercial corpora, routes missing licenses to `REQUIRES_REVIEW`, preserves source attribution, and verifies SHA-256 / Ed25519 `ReviewerApprovalEvidence`. |
| `dataset_registry.py` | `DatasetStatus`, `HuggingFaceDatasetRegistry` | Transactional SQLite WAL registry enforcing valid state transitions across `DISCOVERED`, `PENDING_REVIEW`, `APPROVED`, `REJECTED`, `DOWNLOADING`, `PROCESSING`, `VALIDATED`, `READY_FOR_TRAINING`, and `ARCHIVED`, while separating `ready_training_tokens` from `actually_consumed_in_training_tokens`. |
| `normalizer.py` | `TextNormalizer`, `SFTFormatNormalizer` | Repairs mojibake/broken UTF-8, strips HTML/script boilerplate, normalizes Unicode `NFC`, redacts PII via `gajahmada_ai.gnnm.bumblecore.dataset_governance.redact_pii`, and canonicalizes 4 SFT schemas (`instruction/response`, `question/answer`, multi-turn `messages`, and ShareGPT `conversations`). |
| `language_classifier.py` | `LanguageClassifier` | Deterministic offline lexical/structural classifier distinguishing `id`, `en`, `ms`, `jv`, `su`, `mixed`, and programming languages (`python`, `javascript`, `typescript`, `cpp`, `sql`). |
| `quality_filter.py` | `QualityFilterConfig`, `QualityAuditStats`, `DataQualityEngine` | Rejects empty text, broken encoding, HTML/JS residue, spam, repeated characters, low-information text, malformed turns, invalid instruction-response pairs, and language mismatches, emitting full before/after audit ratios. |
| `deduplicator.py` | `SQLiteStreamingDeduplicator` | Bounded-RAM SQLite WAL exact SHA-256 + 64-bit SimHash (`4 × 16-bit` LSH bands) deduplicator enforcing within-dataset, cross-dataset, and strict `train`/`validation`/`test` cross-split leakage blocking. |
| `token_counter.py` | `BumbleCoreTokenCounter` | Wraps the official `GNNMBPETokenizer` (locking `vocab_size` & `tokenizer_sha256`) to compute exact `raw_input_tokens`, `valid_training_tokens`, `loss_bearing_target_tokens` (`labels != -100`), `validation_tokens`, and zero-overshoot packed sequence budgets matching `GNNMTrainer` 1:1. |
| `dataset_mixer.py` | `DatasetMixConfig`, `MixDatasetSource`, `WeightedDatasetMixer` | Combines multiple `READY_FOR_TRAINING` datasets using `configs/bumblecore_dataset_mix.yaml` weights, enforces `max_single_dataset_share` (`0.55`), isolates `train`/`validation`/`test` splits, and emits a verified composite manifest reporting both `configured_weights` and `actual_token_share`. |
| `dataset_manifest.py` | `HFDatasetManifestBuilder`, `verify_hf_dataset_manifest` | Builds & verifies tamper-evident `dataset_manifest.json` artifacts binding `source_repository`, `revision`, `license`, `ReviewerApprovalEvidence`, `filtering_rules`, `dedup_stats`, `tokenizer_hash`, `content_hash`, live split SHA-256s, and optional Ed25519 `NodeIdentity` signatures. |
| `dataset_pipeline.py` | `HuggingFaceDatasetPipeline`, `DistributedDatasetShardWorker`, `DistributedDatasetCoordinator` | Resumable single-node streaming orchestrator plus optional multi-node Ed25519-signed `ShardManifest` worker/coordinator pipeline verifying cross-node `shard_content_hash` parity and rejecting duplicate, overlapping, tampered, or revoked-node shards. |

---

## 4. Governance Rules & 9-State Lifecycle

```mermaid
stateDiagram-v2
    [*] --> DISCOVERED : register_discovered()
    [*] --> REJECTED : Restricted / Commercial-Blocked License
    DISCOVERED --> PENDING_REVIEW : submit_for_review()
    PENDING_REVIEW --> APPROVED : Verified ReviewerApprovalEvidence
    PENDING_REVIEW --> REJECTED : Manual / Policy Rejection
    APPROVED --> DOWNLOADING : SelectiveDatasetDownloader
    DOWNLOADING --> PROCESSING : HuggingFaceDatasetPipeline
    APPROVED --> PROCESSING : DistributedDatasetCoordinator
    PROCESSING --> VALIDATED : Quality + Dedup + Token Audit + Manifest Verified
    VALIDATED --> READY_FOR_TRAINING : mark_ready_for_training()
    READY_FOR_TRAINING --> ARCHIVED : Superseded Corpus
```

### Mandatory License Policy
- **Permissive (`MIT`, `Apache-2.0`, `BSD`, `CC0-1.0`, `Unlicense`):** Eligible for commercial corpus after `ReviewerApprovalEvidence` records source URL, revision, and attribution notice.
- **Attribution Required (`CC-BY-4.0`, `CC-BY-SA-4.0`, `ODC-By`, `MPL-2.0`):** Eligible when non-empty `attribution_text` explicitly cites the upstream repository (`repository` substring enforced).
- **Unknown / Unspecified:** Automatically routed to `REQUIRES_REVIEW`; never assumed permissive.
- **Non-Commercial (`CC-BY-NC*`), Research-Only (`RAIL-Research`), & Restricted (`CC-BY-ND*`, `GPL-3.0`, `AGPL-3.0`, `Proprietary`):** Automatically blocked from commercial production corpora (`REJECTED`).

---

## 5. Canonical Token Mix (`configs/bumblecore_dataset_mix.yaml`)

| Domain Category | Target Weight | Target Tokens (`3.2768B` Total) | Primary Languages / Formats |
| :--- | :---: | :---: | :--- |
| **`indonesian_language`** | `40.0%` | `1,310,720,000` | Formal & conversational Bahasa Indonesia (`id`) |
| **`multilingual`** | `20.0%` | `655,360,000` | English (`en`), Melayu (`ms`), Jawa (`jv`), Sunda (`su`) |
| **`reasoning`** | `15.0%` | `491,520,000` | Logic, mathematics, step-by-step problem solving, instruction following |
| **`knowledge`** | `15.0%` | `491,520,000` | Encyclopedia, science, history, geography, education |
| **`programming`** | `10.0%` | `327,680,000` | Python, JavaScript, TypeScript, C/C++, SQL |

**Dominance Guard:** `max_single_dataset_share: 0.55` prevents any single upstream repository from exceeding 55% of the mixed training token budget unless explicitly reconfigured.

---

## 6. Operational CLI & Python Workflow

### Step 1 — Discover, Review, Approve, & Curate a Dataset
```python
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.gnnm.data.huggingface import (
    DatasetCategory,
    HuggingFaceDatasetPipeline,
    HuggingFaceDatasetRegistry,
    ReviewerApprovalEvidence,
)

registry = HuggingFaceDatasetRegistry("knowledge_store/hf_dataset_registry.db")
registry.register_discovered(
    dataset_id="wiki-id-20231101",
    repository="wikimedia/wikipedia",
    revision="20231101.id",
    category=DatasetCategory.INDONESIAN_LANGUAGE.value,
    languages=["id"],
    raw_license="cc-by-sa-4.0",
)

approval = ReviewerApprovalEvidence(
    dataset_id="wiki-id-20231101",
    repository="wikimedia/wikipedia",
    reviewed_revision="20231101.id",
    reviewed_license="CC-BY-SA-4.0",
    reviewer_id="operator-hoed",
    decision="APPROVED",
    rationale="Verified CC-BY-SA-4.0 Wikimedia dump card & clean encyclopedia prose.",
    attribution_text="Source: https://huggingface.co/datasets/wikimedia/wikipedia (CC-BY-SA-4.0)",
    commercial_use_intended=True,
).seal()
registry.approve_dataset("wiki-id-20231101", approval)

tokenizer = GNNMBPETokenizer.load("models/bumblecore-300m/pretraining/tokenizer.json")
pipeline = HuggingFaceDatasetPipeline(registry=registry, tokenizer=tokenizer)
result = pipeline.process_approved_dataset(
    dataset_id="wiki-id-20231101",
    raw_jsonl_paths=["data/raw/wiki_id_stream.jsonl"],
    output_dir="data/curated/wiki-id-20231101",
    stage="pretraining",
    expected_languages=["id"],
)
# Automatically validates manifest & transitions dataset to READY_FOR_TRAINING
```

### Step 2 — Pretraining & Cross-Stage SFT Execution (`gajahmada_ai/gnnm/train.py`)
```bash
# Pretraining with HF manifest + READY_FOR_TRAINING registry verification
.venv312/bin/python -m gajahmada_ai.gnnm.train \
  --config configs/bumblecore_300m.yaml \
  --stage pretraining \
  --dataset-dir data/mixed_bumblecore_300m \
  --registry-db knowledge_store/hf_dataset_registry.db \
  --save-every 25 \
  --resume auto

# Supervised Fine-Tuning (SFT) initializing weights + locked 32K tokenizer from pretraining
# (Supports instruction/response, question/answer, messages, and ShareGPT conversations)
.venv312/bin/python -m gajahmada_ai.gnnm.train \
  --config configs/bumblecore_300m.yaml \
  --stage sft \
  --dataset-dir data/curated_sft \
  --init-from models/bumblecore-300m/pretraining \
  --registry-db knowledge_store/hf_dataset_registry.db \
  --save-every 25
```

---

## 7. Brain Observatory & Epistemic Telemetry

- `GET /api/v2/observatory/datasets` and `/brain/learning` display real-time SQLite WAL metrics from `HuggingFaceDatasetRegistry`.
- **Epistemic Separation:** `lifecycle_breakdown` explicitly separates `discovered`, `downloaded`, `processed`, `approved`, and `actually_consumed_in_training`. A dataset registered as `DISCOVERED` or even `READY_FOR_TRAINING` reports `actually_used_in_training: false` (`consumed_training_tokens = 0`) until `GNNMTrainer` completes real optimization steps and records consumption via `record_actual_training_consumption()`.
