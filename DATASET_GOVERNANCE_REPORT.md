# GAJAHMADA AI — DATASET GOVERNANCE REPORT (`Phase 3`)

**Audit & Remediation Date:** `2026-12-06`  
**Registry Engine:** `gajahmada_ai.gnnm.governance.DatasetGovernanceRegistry`

---

## 1. Active Repository Findings & Remediations

| Dataset / Stream | Previous Status | Audited Finding | Remediated Status |
|---|---|---|---|
| `datasets/gkds/gkds_curated_corpus.jsonl` | `TRAINING_READY` (`MIT`) | Verified curated bilingual corpus (`52` docs) | `APPROVED_FOR_COMMERCIAL_USE` (`MIT`) |
| `datasets/hf_knowledge_base_md_for_rag_1/` | `TRAINING_READY` (`MIT`) | Verified local technical markdown (`71` docs) | `APPROVED_FOR_COMMERCIAL_USE` (`MIT`) |
| `datasets/sft_local_id_en_v1/` | Blanket `"Apache-2.0"` | Mixed 12 HF sources including `CC-BY-SA-4.0` (`squad_v2`), unverified community repos, and verbatim copyrighted book text (*Web Application Hacker's Handbook 2e*) | **`LICENSE_REJECTED`** (quarantined; excluded from approved training) |
| `scripts/train_bumblecore_300m_local.py` (27 streams) | Ungated streaming | `13` streams had verified permissive/open licenses (`ODC-By-1.0`, `MIT`, `Apache-2.0`, `CC-BY-4.0`, `CC-BY-SA-3.0`); `13` community/news/crypto/CVE streams lacked verified SPDX license; `offsec_cve` flagged for copyrighted book excerpts | `filter_approved_stream_keys()` restricts default runs to the `13` verified streams and blocks `offsec_cve` + unreviewed sources |
| `WeightedDatasetMixer` (`dataset_mixer.py`) | Relabeled multi-license mixes as `"MIT"` | Lost upstream license obligations on composite mixes | Emits `"COMPOSITE_MULTI_LICENSE"` + per-source `source_licenses` + `tokenizer_hash` |

---

## 2. Hard Gate Verification

- `assert_training_eligible()` blocks `UNKNOWN`, `LICENSE_PENDING`, `LICENSE_REVIEW_REQUIRED`, `LICENSE_REJECTED`, and `TECHNICAL_FAILED` datasets before training starts.
- Every blocked attempt is recorded in `governance_audit_log`.
- `record_checkpoint_lineage()` traces every checkpoint SHA-256 back to exact dataset IDs, versions, hashes, and contributors.
