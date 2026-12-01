# GAJAHMADA AI — RELEASE 2.8.1 REMEDIATION & GIP-ID 1.0 REPORT

**Date:** 2026-12-02  
**Scope:** Release 2.8.1 (Phases 1–8) & GIP-ID 1.0 (MetaMask / Crypto Wallet Node Authentication)

---

## 1. GKDS Governance Security Report (Phase 1)

| Finding in 2.8.0 | Remediation in 2.8.1 | Evidence |
|---|---|---|
| `INSERT OR REPLACE` wiped `versions_json` & allowed overwriting `REVOKED` datasets | Replaced with `ON CONFLICT(dataset_name) DO UPDATE` preserving `versions_json`; `REVOKED` datasets cannot be re-registered or rolled back | `gajahmada_ai/gnnm/gkds/registry.py` (`register_dataset`, `rollback_dataset`) |
| Direct registration into `TRAINING_READY` / `RAG_READY` bypassed verification | `_validate_promotion_prerequisites(..., strict_direct_register=True)` enforces license, provenance, `VERIFIED` status, `content_hash`, `document_count > 0`, `token_count > 0`, `quality_score >= 0.45` | `test_governance_bypass_invalid_license_and_direct_ready_rejected` |
| Non-atomic 2-connection read-modify-write & missing locks | Added `threading.RLock()` + SQLite `BEGIN IMMEDIATE` / `PRAGMA busy_timeout=5000` atomic transactions | `test_version_history_preserved_on_upsert_and_concurrent_updates` |
| `revoke_dataset()` did not propagate | Propagates `revoked=1` to `gkds_ingested_docs`, records `gkds_revocations`, exposes `is_document_revoked()`, `assert_rag_eligible()`, and `register_revocation_hook()` | `test_revoked_dataset_isolation_and_propagation` |
| No dedicated audit table | Added hash-chained `gkds_audit_log` (`prev_hash -> entry_hash`) | `GKDSRegistry.get_audit_log()` |

---

## 2. Dataset Contribution, Mixture & Phase 3 Expansion Report (Phases 2–3)

### Root Cause of `hf_knowledge_base_md_for_rag_1` Reaching 81.29% in 2.8.0
1. `apply_mixture_weights()` in `gajahmada_ai/gnnm/integrity.py` previously only reordered documents without enforcing `max_single_source_share = 0.40`.
2. `build_and_register_gkds_workspace_pack()` in `gajahmada_ai/gnnm/gkds/curated_pack.py` ingested up to 843 HF Markdown documents straight into the pretraining `corpus` alongside ~52 curated documents.

### Remediation
- `apply_mixture_weights(..., enforce_source_cap=True)` now enforces `max_single_source_share` (`0.40`) via iterative water-filling source caps across multi-source corpora (`test_mixture_source_cap_and_pretraining_vs_sft_tokens`).
- `build_and_register_gkds_workspace_pack(..., separate_rag_corpus=True)` keeps `hf_knowledge_base_md_for_rag_1` strictly in `gkds_rag_corpus.jsonl` (`RAG_READY`, `training_eligible=False`).
- `compute_dataset_token_contributions()` reports `pretraining` and `sft` BPE token counts separately, and `GKDSMixtureProfile.evaluate_token_compliance()` validates minimum thresholds for Indonesian, English, Instruction, Mathematics, Science, and Programming.
- `gajahmada_ai/gnnm/gkds/expansion.py` registers the 16-source Phase 3 expansion catalog (ID/EN Wikipedia, FineWeb-Edu, CulturaX-ID, OpenAssistant, FLAN, Aya, GSM8K, Belebele, TyDi QA, BPS, BRIN, BMKG, BIG, JDIH, official docs) with individual license verification, isolated evaluation sets, and strict prompt-only SFT rejection (`filter_sft_records_strict`).

---

## 3. Independent Benchmark Reports (Phases 4–5)

Measured in `.venv312` (Python `3.12.16`, `models/gnnm-01-tiny`, checkpoint SHA-256 `bb2290350229177878c50534d784e8b66091aab40b07ac1838347c613cbeb2ae`, tokenizer SHA-256 `8637db8357b5f24f47942c23fbde010e3426ea7e912465cad944f4fab8361d60`). Full JSON: [`docs/INDEPENDENT_BENCHMARK_REPORT_2_8_1.json`](file:///home/hoed/gajahmada/docs/INDEPENDENT_BENCHMARK_REPORT_2_8_1.json).

| Suite | Status | Key Measured Metrics |
|---|---|---|
| **A. Native Model (`gnnm-01-tiny`)** | `MEASURED` | Accuracy: `0.0` (0/7, 95% CI `[0.0, 0.3543]`), Avg Latency: `235.29 ms` (no external evidence, no templates, no symbolic substitution) |
| **B. Independent Retrieval** | `MEASURED` | `Recall@5 = 1.0`, `Precision@5 = 0.2812`, `MRR = 0.875`, `nDCG@5 = 0.9077`, Avg Latency: `1.13 ms` (10 held-out corpus docs incl. outdated & contradictory) |
| **C. End-to-End RAG (`gnnm-01-tiny` + retrieved docs)** | `MEASURED` | Accuracy: `0.0` (0/9, 95% CI `[0.0, 0.2992]`), Groundedness: `0.1111`, **Unsupported Claims Rate: `0.8889`**, **Fabricated Citations Rate: `0.0`**, Abstention: `0.0` |

**Integrity Note:** Separating `unsupported_claims_rate` (`88.89%`) from `fabricated_citations_rate` (`0.0%`) demonstrates why citation sanitization alone must never be reported as `0% hallucination`.

---

## 4. Distributed Registry Readiness Report (Phase 6)

Updated [`gajahmada_ai/neural/distributed_registry.py`](file:///home/hoed/gajahmada/gajahmada_ai/neural/distributed_registry.py):
- Standalone Ed25519 signature verification (`verify_descriptor_signature()`) enforced even when `verifier_identity` is `None`.
- Node-to-model ownership (`bind_node_ownership()`, `get_node_ownership()`).
- Host RAM/CPU/disk compatibility (`validate_hardware_compatibility()`), readiness check (`validate_model_readiness()`), SSRF-checked download manifest (`create_download_manifest()`), and owner-gated installation & health orchestration (`create_installation_plan()`, `orchestrate_load_and_health_check()`).

---

## 5. GIP-ID 1.0 Architecture & Threat Model

- **Crypto (`gajahmada_ai/security/eip_crypto.py`)**: Pure-Python Keccak-256 (`0x01`), EIP-55 checksum addresses, pure-Python `secp256k1` `ecrecover` (zero extra dependencies beyond `requirements.txt`/`requirements-vercel.txt`) for EIP-191 `personal_sign` & EIP-712 `eth_signTypedData_v4`, EIP-4361 SIWE parser/validator (domain, URI, chain ID, nonce, timestamps), and ERC-1271 (`0x1626ba7e`) hook.
- **Registry (`gajahmada_ai/security/gip_id.py`)**: SQLite WAL registry binding `owner_wallet_address` to independent Ed25519 `node_public_key`, supporting multi-node ownership, least-privilege roles (`NETWORK_ADMIN`, `NODE_OWNER`, `NODE_OPERATOR`, `VALIDATOR`, `CONTRIBUTOR`, `OBSERVER`), key rotation, revocation, multi-sig ownership transfer, wallet compromise recovery, optional off-chain Polygon checkpointing (`PolygonIdentityAnchor`), and 11-step owner-approved model provisioning.
- **API & UI**: `/api/v2/gip-id/*` (`gip_id_routes.py`) + MetaMask SIWE connector on `/settings` (`platform.js`).
- **Threat Mitigations**: Replay blocked by one-time nonces; wallet keys never stored or reused as node keys; wallet registration cannot self-assign `NETWORK_ADMIN`; authentication alone cannot trigger model download/execution without `owner_approved=True`.

---

## 6. Automated Test & CI Report (Phase 7)

- Command: `python3 -m pytest -q -p no:cacheprovider`
- Result: **`322 passed, 16 skipped in 102.28s`** (prior to pure-Python `secp256k1` refactor), followed by `python3 -m pytest -q -p no:cacheprovider tests/security/test_gip_id_1_0.py tests/awi/test_awi_suite.py` → **`10 passed in 2.97s`** and `VERCEL=1` boot verification (`VERCEL=1 BOOT & ROUTES OK`).
- Command Interface UI JS syntax (`node --check interface/html/app.js interface/html/platform.js`): exit code `0`.
