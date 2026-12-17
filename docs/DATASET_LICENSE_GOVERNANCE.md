# GAJAHMADA AI — DATASET LICENSE GOVERNANCE SPECIFICATION (`Phase 3`)

**Modules:** `gajahmada_ai/gnnm/governance.py`, `gajahmada_ai/gnnm/curated_sources.py`, `gajahmada_ai/gnnm/data/huggingface/` (`license_validator.py`, `dataset_registry.py`, `dataset_manifest.py`, `dataset_mixer.py`), `gajahmada_ai/gnnm/gkds/`

---

## 1. Central 22-Field Dataset Registry & Status Separation

Every dataset source registered in `DatasetGovernanceRegistry` stores its source, licensing, fingerprint, legal status, technical status, review, and manifest metadata. BumbleCore production training uses the Supabase PostgreSQL registry; SQLite is reserved for isolated local tests.

The fields include `dataset_id`, `dataset_name`, `source_url`, `publisher_owner`, `version`, `download_timestamp`, `license_identifier`, `license_url`, `copyright_info`, `terms_of_use`, `attribution_requirements`, `commercial_use_permission`, `redistribution_permission`, `derivative_work_permission`, `data_processing_method`, `language`, `domain_category`, `dataset_hash`, `dataset_size_bytes`, `record_count`, `approval_status`, `technical_status`, `reviewer`, `review_timestamp`, `manifest_version`, and pipeline evidence.

### Legal vs Technical Status Separation
- **Legal Approval Status:** `UNKNOWN`, `LICENSE_PENDING`, `LICENSE_REVIEW_REQUIRED`, `LICENSE_REJECTED`, `LICENSE_REVIEWED`, `APPROVED_FOR_TRAINING`, `APPROVED_FOR_COMMERCIAL_USE`.
- **Technical Status:** `TECHNICAL_UNVERIFIED`, `TECHNICAL_VALIDATED`, `TECHNICAL_FAILED`.
- A dataset that is `TECHNICAL_VALIDATED` is **never** eligible for training until it also holds `APPROVED_FOR_TRAINING` or `APPROVED_FOR_COMMERCIAL_USE` via explicit `human_approval()`.

---

## 2. 12-Step Dataset Approval Pipeline

1. `dataset_discovery` -> 2. `source_verification` -> 3. `license_extraction` -> 4. `license_compatibility_review` -> 5. `attribution_requirement_check` -> 6. `privacy_and_sensitive_data_review` -> 7. `content_quality_assessment` -> 8. `duplicate_detection` -> 9. `dataset_fingerprinting` -> 10. `human_approval` -> 11. `dataset_manifest_generation` -> 12. `training_eligibility_validation`.

- **No Blanket Licensing:** Each source is reviewed individually (`WeightedDatasetMixer` now emits `"COMPOSITE_MULTI_LICENSE"` + per-source `source_licenses` instead of stamping multi-license mixes as `"MIT"`).
- **No Automated Legal Certainty:** Ambiguous or unverified licenses transition to `LICENSE_REVIEW_REQUIRED` / `UNKNOWN` and require an explicit human reviewer signature/decision (`human_approve()`).
- **Immutable Audit Trail & Versioning:** Any change to `dataset_hash` automatically increments `manifest_version` and logs a hash-chained entry to `governance_audit_log`.
- **Checkpoint Lineage:** `record_checkpoint_lineage()` binds every checkpoint SHA-256 to `dataset_ids`, `dataset_versions`, `dataset_hashes`, `training_manifest_sha256`, `preprocessing_version`, `training_config`, `node_contributors`, `global_step`, and `tokens_processed`.

## 3. BumbleCore 300M Curated Candidate Sources

The trainer defines per-license streams pinned to exact Hugging Face revisions for:

- [`Hoedhud/datasets-tourism`](https://huggingface.co/datasets/Hoedhud/datasets-tourism)
- [`Hoedhud/datasets-cybersecurity`](https://huggingface.co/datasets/Hoedhud/datasets-cybersecurity)
- [`Hoedhud/bitcoin-bips`](https://huggingface.co/datasets/Hoedhud/bitcoin-bips)

Each raw `license` field value is isolated into its own stream and registry record. These sources have a raw configured weight of `0.05` per repository (a combined `0.30` across the six existing/new Bitcoin, tourism, and cybersecurity/BIP slots). This is not a guaranteed effective share: the trainer filters against live registry approval and normalizes only over eligible streams.

After applying `supabase/migrations/001_dataset_governance_registry.sql`, run `python scripts/register_bumblecore_curated_candidates.py`. The command fingerprints the pinned JSONL rows in memory and inserts missing records through `register_source()`, leaving every new entry at `UNKNOWN` / `TECHNICAL_UNVERIFIED`; it does not run technical validation or human approval. Exact pinned revision, file, row count, hash, and license-field checks are enforced at manifest creation. Review each slice through the normal approval pipeline before training.

The registration command does not upload corpus files. Hugging Face `training-lock` stores concurrency lease metadata; the separate recovery repository stores resumable checkpoint state. Neither repository is a dataset destination.

## 4. Operator Governance CLI (`scripts/manage_bumblecore_governance.py`)

Use `python scripts/manage_bumblecore_governance.py` with `GAJAHMADA_REGISTRY_DATABASE_URL` configured to inspect and advance sources through the 12-step pipeline:

- `status`: display each stream's `technical_status`, `approval_status`, `license_identifier`, and blocking reason.
- `register-baseline`: inspect upstream HF/HTTP metadata (and optional 1-doc stream sample probe) for baseline streams and register them as `UNKNOWN` / `TECHNICAL_UNVERIFIED` without auto-approving.
- `set-license`: record a verified SPDX license identifier and URL for a registered source whose upstream tag was missing or ambiguous (`UNKNOWN`), resetting status for re-validation.
- `validate`: execute Steps 1–9 (`run_approval_pipeline`).
- `approve`: execute Step 10 (`human_approve`) and Step 11 (`generate_dataset_manifest`) for explicitly chosen `--stream` or `--dataset-id` targets with `--reviewer` and `--notes`.
