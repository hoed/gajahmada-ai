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
| `scripts/train_bumblecore_300m_local.py` | Previously used a static allowlist | Static license decisions were not a live runtime governance gate | Every stream now maps to a source in the canonical PostgreSQL registry; live registry status, technical evidence, human approval, and audit events gate training. Unregistered and unapproved streams fail closed. |
| BumbleCore curated topic candidates | Not previously registered | Dataset cards contain row-level license labels and mixed/ambiguous terms | Tourism, cybersecurity, and BIPs are pinned and split by exact row license. Candidates are registered `UNKNOWN` / `TECHNICAL_UNVERIFIED`; they are not approved or treated as data used by the published checkpoint. |
| `WeightedDatasetMixer` (`dataset_mixer.py`) | Relabeled multi-license mixes as `"MIT"` | Lost upstream license obligations on composite mixes | Emits `"COMPOSITE_MULTI_LICENSE"` + per-source `source_licenses` + `tokenizer_hash` |

---

## 2. Hard Gate Verification

- `assert_training_eligible()` blocks `UNKNOWN`, `LICENSE_PENDING`, `LICENSE_REVIEW_REQUIRED`, `LICENSE_REJECTED`, and `TECHNICAL_FAILED` datasets before training starts.
- Every blocked attempt is recorded in `governance_audit_log`.
- `record_checkpoint_lineage()` traces every checkpoint SHA-256 back to exact dataset IDs, versions, hashes, and contributors.
