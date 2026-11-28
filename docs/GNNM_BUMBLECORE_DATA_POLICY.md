# GajahMada GNNM BumbleCore 300M — Data Governance & Licensing Policy (Release 2.6)

See also the technical verification specification in [GNNM_BUMBLECORE_DATA_GOVERNANCE.md](file:///home/hoed/gajahmada/docs/GNNM_BUMBLECORE_DATA_GOVERNANCE.md).

## 1. Core Principles
1. **No Implicit Public-Web License Assumption:** Publicly accessible web pages are **not** automatically licensed for model training or weight redistribution. Every corpus source must declare an explicit approved SPDX license (`MIT`, `Apache-2.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `CC0-1.0`, `BSD-3-Clause`, `BSD-2-Clause`, `MPL-2.0`, `ODC-By-1.0`) and `approval_status: "approved"` in `dataset_manifest.json`.
2. **Strict Seed Exclusion from Production Runs:** Built-in seed text is restricted exclusively to `--smoke` tests and unit tests. Full pretraining and full SFT reject missing or unapproved external datasets (`DATASET_GOVERNANCE_FAILED`).
3. **No Private Data Publication & PII Redaction:** Private user conversations, internal node keys, API keys, and unconsented personal data are strictly excluded. Preprocessing scans and redacts emails, Indonesian phone numbers, 16-digit IDs (NIK), and API key prefixes (`sk-`, `gm-admin-`, `ghp_`, `hf_`).
4. **Zero Cross-Split Document & Source Leakage:** Splits (`90% train / 5% validation / 5% test`) are pinned deterministically by `source_doc_id` / `source_url` / `document_hash` inside an on-disk SQLite WAL index (`BoundedStreamingPreprocessor`) and re-verified against live SHA-256 `split_hashes` before training starts.
5. **Pretraining vs. SFT Separation:** Pretraining corpora and multi-turn SFT instruction datasets use separate directories, manifests, validators (`validate_dataset_and_manifest` vs. `validate_sft_dataset`), and checkpoints.

## 2. Required Document & Manifest Metadata
- **Per-Record JSONL Fields:** `document_hash` (SHA-256), `source_doc_id`, `language` (`id`, `en`, `mixed`), `quality_score`, `token_count`, `split`, `text`.
- **Dataset Manifest (`dataset_manifest.json`):** `dataset_id`, `dataset_version`, `dataset_description`, `source_name`, `source_url`, `license`, `language`, `language_distribution`, `created_at`, `approval_status`, `approval_evidence`, `document_count`, `token_count`, `split_hashes`, and `manifest_checksum`.
