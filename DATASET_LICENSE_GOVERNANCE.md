# GAJAHMADA AI — DATASET LICENSE GOVERNANCE SPECIFICATION (`Phase 3`)

**Modules:** `gajahmada_ai/gnnm/governance.py`, `gajahmada_ai/gnnm/data/huggingface/` (`license_validator.py`, `dataset_registry.py`, `dataset_manifest.py`, `dataset_mixer.py`), `gajahmada_ai/gnnm/gkds/`

---

## 1. Central 22-Field Dataset Registry & Status Separation

Every dataset source registered in `DatasetGovernanceRegistry` (`dataset_governance.db`, SQLite WAL) stores all 22 required metadata fields:
`dataset_id`, `dataset_name`, `source_url`, `publisher_owner`, `version`, `download_timestamp`, `license_identifier`, `license_url`, `copyright_info`, `terms_of_use`, `attribution_requirements`, `commercial_use_permission`, `redistribution_permission`, `derivative_work_permission`, `data_processing_method`, `language`, `domain_category`, `dataset_hash`, `dataset_size_bytes`, `record_count`, `approval_status`, `reviewer`, `review_timestamp`.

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
