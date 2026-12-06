# GAJAHMADA AI — TRAINING SYSTEM BASELINE AUDIT (`Phase 0`)

**Project:** GajahMada AI  
**Model Family:** GNNM / BumbleCore  
**Target Model:** `GNNM-BumbleCore-300M` (`303,350,784` unique trainable parameters)  
**Baseline Branch:** `main`  
**Baseline Commit (`HEAD`):** `74eef89b1a2fd4d1fa4236c11d21cc01ceb01828`  
**Working Tree Status at Audit:** Clean (`git status --short` empty)  
**Audit Timestamp:** `2026-12-06T17:50:00+07:00`

---

## 1. Executive Baseline Status

| Critical Area | Baseline Status | Primary Evidence |
|---|---|---|
| 1. Automatic Collaborative Training | **INCOMPLETE** | `FederatedLearningCoordinator` (`gajahmada_ai/learning/federated.py`) has zero HTTP routes, uses JSON float lists (`weight_deltas_json`) instead of binary `safetensors`, lacks autonomous node agent, and is disconnected from `gajahmada_ai/gnnm/contribution/` (which relies on ephemeral FastAPI `BackgroundTasks` and trusts contributor-reported `val_loss`). |
| 2. Training-State Recovery | **INCOMPLETE** | `GNNMTrainer` (`gajahmada_ai/gnnm/trainer.py`) writes metadata non-atomically in-place without directory-level staging/fsync/manifest retention, falls back to unsafe pickle for RNG tuples under `weights_only=True`, lacks O(1) stream/packer state recovery, and `scripts/train_bumblecore_300m_local.py` skips optimizer/scheduler/GradScaler/RNG/stream checkpointing entirely. |
| 3. Independent Model Evaluation | **NEEDS CORRECTION** | `scripts/train_bumblecore_300m_local.py:811` samples `val_seqs` directly from the live training `CategoryTokenPacker`; `gajahmada_ai/learning/training_pipeline.py:191,210` evaluates perplexity on `pairs[:4]` (training data); `gate_evidence.py:260,316,399` has broken key lookups (`checkpoint_sha256` vs `checkpoint_hash`, `safety_pass_rate` vs `score`); `benchmark_v1_1.py` generates on only 3.5% (35/1000) items with naive substring matching. |
| 4. Dataset License Governance | **NEEDS CORRECTION** | `scripts/prepare_bumblecore_sft_local.py` & `datasets/sft_local_id_en_v1/` apply a blanket `"Apache-2.0"` label across 12 HF sources (including `CC-BY-SA-4.0` `squad_v2` and unverified community uploads containing verbatim copyrighted book excerpts); `scripts/train_bumblecore_300m_local.py` streams 23 HF datasets without license/registry enforcement; `WeightedDatasetMixer` (`dataset_mixer.py:312`) stamps multi-license mixes as `"MIT"`. |
| 5. Production Model Quality | **NOT ESTABLISHED** | `BumbleCore-300M` on-disk export (`models/bumblecore-300m-card-sync`) is at `global_step=60` (`3.93M` tokens, `val_loss=8.79296`) and HF Hub card status is at `global_step=944` (`32.90M` tokens = `1.00%` of `3.2768B` token budget, `val_loss=5.3303`). Five fragmented model registries coexist with divergent lifecycle states; no independent 7-suite benchmark report exists for `BumbleCore-300M`. |

---

## 2. Repository & Environment Inventory

### 2.1 Guidance & Architecture Files Checked
- `AGENTS.md`, `CLAUDE.md`, `CONTEXT.md`: **Not present** anywhere in the repository (`/` or `.internal/` or `.github/`).
- Core documentation audited: `ARCHITECTURE.md`, `README.md`, `SECURITY.md`, `CHANGELOG.md`, `docs/TRAINING_INTEGRITY_REPORT.md`, `docs/GNNM_BUMBLECORE_TRAINING_READINESS_REPORT.md`, `docs/GKDS_DATASET_REGISTRY_AND_PROVENANCE.md`, `docs/GNNM_BUMBLECORE_DATA_GOVERNANCE.md`, `docs/training/GNNM_DATASET_LICENSE_POLICY.md`, `docs/MODEL_REGISTRY_AND_PROMOTION.md`, `docs/EVALUATION_FRAMEWORK.md`, and `.internal/BUMBLECORE_NATIVE_INFERENCE_DEPENDENCY_MAP.md`.

### 2.2 Runtime Environments & CI
- **Control-Plane / Web Environment (`/usr/bin/python3` & `.venv`, Python 3.14):** `fastapi`, `uvicorn`, `pydantic`, `cryptography`, `httpx`, `PyYAML`, `psutil`, `pytest`. Mirrors Vercel Serverless (`VERCEL="1"`, `<50 MB` bundle, no `torch`).
- **ML / Training & Evaluation Environment (`.venv312`, Python 3.12.16):** `torch 2.15.0+cpu` (`cuda: False` on this Linux host), `safetensors`, `numpy`, `cryptography`, `PyYAML`, `psutil`, `fastapi`.
- **GitHub Actions CI (`.github/workflows/ci.yml`):**
  1. `test-and-lint`: Python 3.12 on `ubuntu-latest`, installs `requirements.txt` + `pytest` (no `torch`), runs `pytest -q` and `node --check` on `interface/html/{app,brain,platform}.js`.
  2. `dependency-and-secret-scan`: `pip-audit -r requirements.txt` + regex secret scan across `git ls-files`.
- **Baseline Test Execution (`/usr/bin/pytest -q` at `74eef89`):**
  - **Total collected:** `414` tests
  - **Passed:** `396`
  - **Skipped:** `17` (tests gated on `HAS_TORCH`)
  - **Failed locally:** `1` (`tests/knowledge/test_hybrid_knowledge_architecture.py::test_v2_hybrid_knowledge_api_endpoints_and_rbac`, caused by pre-existing untracked local `knowledge_store/` duplicate document state on disk; passes in clean GitHub Actions CI).

### 2.3 On-Disk Checkpoints (`models/`)
1. `models/bumblecore-300m-card-sync/`: `303,350,784` params (`vocab_size=32000`, `d_model=1024`, `n_layers=24`, `n_heads=16`, `n_kv_heads=4`, `d_ff=2816`, `max_seq_len=2048`, `tie_embeddings=True`). Contains `model.safetensors` (`1.3 GB`), `config.json`, `tokenizer.json`, `generation_config.json`, `artifact_manifest.json` (`global_step=60`, `3,932,160` tokens, `val_loss=8.79296`), `README.md`. No `trainer_state.pt` or `model.pt`.
2. `models/bumblecore-12m-gk-v1.0/`: `11,243,520` params (`global_step=12`, `2,216` tokens, `best_val_loss=5.66031`), `model.pt`, `config.json`, `tokenizer.json`, `release_metadata.json`, stub `trainer_state.pt` (3 keys only).
3. `models/gnnm-01-12m/`: `11,243,520` params (18 CPU steps, `val_loss=7.29394`), `model.pt`, `config.json`, `tokenizer.json`, `metrics.json`.
4. `models/gnnm-tiny-01-gk-v1.0/`: `984,192` params (`global_step=9,677`, `20,138,391` tokens, `best_val_loss=1.39521`), `model.pt`, `config.json`, `tokenizer.json`, `release_metadata.json`, stub `trainer_state.pt`.
5. `models/gnnm-01-tiny/`: `984,192` params (`global_step=440`, `592,384` tokens, `val_loss=4.11866`), full `model.pt`, `model.safetensors`, `trainer_state.pt`, `dataset_manifest.json`, `run_metadata.json`, `artifact_manifest.json`.
6. `models/qwen2.5-1.5b-instruct-q4_k_m.gguf`: External GGUF reference binary (`1.12 GB`).

### 2.4 On-Disk Datasets (`datasets/`)
- `datasets/gkds/`: Curated bilingual corpus (`gkds_curated_corpus.jsonl`, `factual_qa.jsonl`, `indonesian_instructions.jsonl`, `indonesian_national_knowledge.jsonl`).
- `datasets/hf_knowledge_base_md_for_rag_1/`: 71 Markdown technical documents (`MIT`).
- `datasets/benchmarks/`: `gkds_heldout_benchmark_560.jsonl` (`560` items) and `gnnm_gk_benchmark_v1_1.jsonl` (`1,000` items).
- `datasets/sft_local_id_en_v1/`: `train.jsonl` (`1,118` rows), `validation.jsonl` (`62` rows), `test.jsonl` (`62` rows), `dataset_manifest.json` — **flagged for license & copyright governance remediation** (contains unverified third-party sources and copyrighted book text under a blanket `"Apache-2.0"` manifest label).

---

## 3. End-to-End Subsystem Relationship Map

```
[Dataset Sources (GKDS / HF / Local)]
        │
        ▼ (Area 4: Dataset Registry + Source License Review + Approval Pipeline)
[Versioned Dataset Manifest (train / validation / test strictly disjoint)]
        │
        ├──► [Local / Node Training: GNNMTrainer & Streaming Loader] ◄──► [Area 2: Atomic Checkpoint + Exact Recovery]
        │            │
        │            ▼ (Area 1: Signed Safetensors Update / Shard Upload)
        │    [Collaborative Training Coordinator (SQLite WAL Persistent Queue)]
        │            │
        │            ▼ (Quarantine -> Signature/Hash/Arch/NaN Check -> Independent Validation -> Aggregation)
        │    [Aggregated Candidate Checkpoint + PoI ContributionTracker / AIBlockchain Audit]
        │
        ▼ (Area 3: Standalone Independent Evaluation Engine — Suites A..G)
[Reproducible Evaluation Report (JSON + Markdown + SHA-256 Lineage)]
        │
        ▼ (Area 5: 12-Point Quality Gate + Regression Comparator + 11-Stage Lifecycle + Operator Approval)
[Model Release Management -> Staging -> Production Inference (Native / HF ZeroGPU Gateway / U-UAAE)]
```

---

## 4. Detailed Gap Analysis by Critical Area

### 4.1 Area 1 — Automatic Collaborative Training (`INCOMPLETE`)
- **Existing Foundation:**
  - `gajahmada_ai/learning/federated.py` (`FederatedLearningCoordinator` with SQLite WAL tables `fl_participants`, `fl_rounds`, `fl_updates`, `fl_promotions`, `fl_audit_log`).
  - `gajahmada_ai/gnnm/contribution/` (`ContributionConfig`, `ContributionStorage`, `ContributionVerifier`, `run_contribution_pipeline`) + `gajahmada_ai/api/contribution_routes.py` + `scripts/contribute_checkpoint.py`.
  - `gajahmada_ai/security/crypto.py` (`NodeIdentity` Ed25519), `gajahmada_ai/blockchain/contribution.py` (`ContributionTracker`), `gajahmada_ai/blockchain/intelligence_ledger.py` (`IntelligenceLedger`).
- **Critical Gaps:**
  1. No autonomous **Node Training Agent** capable of hardware probing (CPU/GPU/RAM/VRAM/disk), Ed25519 registration, signed job fetching, local training execution, signed binary Safetensors update generation, and heartbeat/progress/error reporting.
  2. `FederatedLearningCoordinator` has **zero HTTP API endpoints** and stores updates as JSON float arrays (`weight_deltas_json`), which cannot scale to `303,350,784` parameters.
  3. `contribution_routes.py` relies on FastAPI `BackgroundTasks` without persistent crash recovery or lease expiration, trusts contributor-reported `val_loss`, and auto-pushes without independent evaluation.
  4. Missing aggregation strategies (`FedAvg` sample/validation-weighted, `FedProx` proximal term $\mu$, vectorized `Coordinate Median` and configurable `Trimmed Mean` directly over binary Safetensors).
  5. Security gaps in `FederatedLearningCoordinator.submit_update()`: unregistered nodes (`part is None`) bypass quarantine when `eligible_node_ids` is empty, and `signable_payload()` lacks `nonce`, `timestamp`, and job expiration.

### 4.2 Area 2 — Training-State Recovery (`INCOMPLETE`)
- **Existing Foundation:**
  - `GNNMTrainer.save_resumable_checkpoint()` & `resume_from_checkpoint()` (`gajahmada_ai/gnnm/trainer.py`) saving 17 state items in `trainer_state.pt`.
- **Critical Gaps:**
  1. Missing items from the 20-item complete checkpoint specification: explicit vocabulary metadata snapshot, mid-gradient-accumulation micro-step state (grad tensors + micro-step offset), exact dataset stream byte/doc offsets + packer residual token buffer + sampler/DataLoader state, base checkpoint SHA-256, model architecture fingerprint, and explicit checkpoint schema version + UTC timestamp.
  2. Non-atomic checkpoint directory writes: `config.json`, `tokenizer.json`, `metrics.json`, and `run_metadata.json` are overwritten in-place without directory-level temp staging, `fsync`, per-file SHA-256 `checkpoint_manifest.json`, N-checkpoint retention, or automatic fallback to the previous valid checkpoint when the latest is interrupted/corrupt.
  3. `trainer_state.pt` embeds Python/NumPy RNG tuples that fail `torch.load(..., weights_only=True)` and trigger unsafe pickle fallback.
  4. Resume modes need explicit canonical contract (`exact_resume`, `best_effort_resume`, `weights_only_resume`) with strict verification of hash, architecture, tokenizer, optimizer, dataset manifest, `global_step`, and exact LR continuity.
  5. `scripts/train_bumblecore_300m_local.py` bypasses `trainer_state.pt` completely, resetting AdamW and LR warmup on every restart.

### 4.3 Area 3 — Independent Model Evaluation (`NEEDS CORRECTION`)
- **Existing Foundation:**
  - `gajahmada_ai/gnnm/bumblecore/evaluation.py`, `gajahmada_ai/gnnm/shared_knowledge/benchmark_v1_1.py`, `gajahmada_ai/gnnm/gkds/benchmark.py`, `gajahmada_ai/gnnm/gkds/independent_benchmark.py`, `gajahmada_ai/learning/evaluation_gate.py`.
- **Critical Gaps:**
  1. Active validation contamination in `scripts/train_bumblecore_300m_local.py:811` (draws `val_seqs` from the training `CategoryTokenPacker`) and `gajahmada_ai/learning/training_pipeline.py:191,210` (evaluates perplexity on `pairs[:4]` of the training split).
  2. Missing unified, standalone **Independent Evaluation Engine** covering all **7 required Benchmark Suites (A–G)**:
     - A. Indonesian Language (grammar, comprehension, vocabulary, summarization, instruction following)
     - B. English & Multilingual (comprehension, translation, cross-lingual reasoning)
     - C. General Knowledge (geography, history, science, technology, government, economics)
     - D. Reasoning (logical, multi-step, numerical, causal, false-premise detection)
     - E. Mathematics (arithmetic, algebra, word problems, basic statistics)
     - F. Programming (code understanding, code generation, debugging, syntax & logic verification with real `Pass@1` sandboxed execution)
     - G. Hallucination & Calibration (unknown-answer handling, unsupported claims, confidence calibration, contradictory evidence, abstention precision/recall)
  3. Missing complete denominator-backed accounting (`total_samples`, `executed_samples`, `skipped_samples`, `failed_samples`, `valid_outputs`, `invalid_outputs`) and separation between `dev` benchmark and `holdout` test manifest with exact + SimHash/n-gram decontamination.
  4. Key mismatches in `bumblecore/gate_evidence.py` (`checkpoint_sha256` vs `checkpoint_hash`; `safety_pass_rate` vs `score`).

### 4.4 Area 4 — Dataset License Governance (`NEEDS CORRECTION`)
- **Existing Foundation:**
  - `gajahmada_ai/gnnm/data/huggingface/` (`dataset_registry.py`, `license_validator.py`, `dataset_manifest.py`, `deduplicator.py`) and `gajahmada_ai/gnnm/gkds/` (`standard.py`, `registry.py`, `quality.py`).
- **Critical Gaps:**
  1. Missing unified **22-field Dataset Registry** schema enforcing distinct source-level legal statuses (`UNKNOWN`, `LICENSE_PENDING`, `LICENSE_REVIEW_REQUIRED`, `LICENSE_REJECTED`, `LICENSE_REVIEWED`, `APPROVED_FOR_TRAINING`, `APPROVED_FOR_COMMERCIAL_USE`) strictly separated from technical validation status.
  2. Missing enforceable **12-step Dataset Approval Pipeline** with mandatory human-approval gate for legally ambiguous sources and persistent audit trail.
  3. Blanket `"Apache-2.0"` mislabeling and unapproved/contaminated rows in `datasets/sft_local_id_en_v1/` and `scripts/prepare_bumblecore_sft_local.py`, unguarded 27-stream loading in `scripts/train_bumblecore_300m_local.py`, and `"MIT"` relabeling bug in `WeightedDatasetMixer`.
  4. Missing end-to-end **Checkpoint-to-Dataset Lineage** binding every saved/collaborative checkpoint to exact dataset IDs, versions, hashes, preprocessing version, and contributor nodes.

### 4.5 Area 5 — Production Model Quality (`NOT ESTABLISHED`)
- **Existing Foundation:**
  - `gajahmada_ai/learning/model_registry.py`, `gajahmada_ai/platform/model_factory.py`, `gajahmada_ai/gnnm/bumblecore/checkpoint_trust.py`, `gate_evidence.py`, `export.py`.
- **Critical Gaps:**
  1. Missing unified **12-Point Model Quality Gate** with explicit pass/fail thresholds across integrity, architecture, tokenizer, independent validation, holdout test benchmark, hallucination, instruction-following, safety, latency, memory/resource, regression, and dataset provenance.
  2. Missing canonical **11-Stage Release Lifecycle** (`TRAINING`, `TRAINING_COMPLETE`, `EVALUATION_PENDING`, `EVALUATION_FAILED`, `EVALUATION_PASSED`, `RELEASE_CANDIDATE`, `STAGING`, `PRODUCTION_APPROVED`, `PRODUCTION`, `DEPRECATED`, `ROLLED_BACK`) enforcing operator approval before `PRODUCTION` and blocking `DEVELOPMENT -> APPROVED` or `TRAINING_COMPLETE -> PRODUCTION` shortcuts.
  3. `checkpoint_trust.py`, `GNNMModelRegistry`, and `model_factory.py` fail on `model.safetensors`-only checkpoints; `UniversalModelAdapter.load()` (`gajahmada_ai/arbitration/model_adapter.py:67`) has an `ImportError` (`GNNMInferenceRuntime` vs `BumbleCoreInferenceRuntime`).
  4. Missing automated multi-dimension **Model Regression Comparator** (accuracy, reasoning, language, hallucination, latency, resource, catastrophic forgetting) blocking regressed checkpoints without explicit operator override.

---

## 5. Regression Risks & Mitigation Strategy

1. **Vercel `<50 MB` Serverless Constraint (`VERCEL="1"`):**
   - *Risk:* Top-level `import torch`, `import numpy`, or `import safetensors` would break Vercel deployment and Python 3.14 control-plane tests.
   - *Mitigation:* Enforce lazy `importlib.import_module(...)` / `HAS_TORCH` guards and pure-Python binary Safetensors header/tensor readers & writers where `torch` is absent; preserve `VERCEL="1"` guards on heavy compute endpoints.
2. **Existing API & Test Backward Compatibility (`396` passing tests):**
   - *Risk:* Breaking existing `/api/v2/learning/*`, `/api/v2/platform/*`, `/api/v2/model/contribute*`, or `FederatedLearningCoordinator` method signatures.
   - *Mitigation:* Extend existing classes and schemas additively with default-safe parameters and feature flags; keep legacy JSON delta tests passing while adding binary Safetensors transport as the canonical path for multi-million-parameter models.
3. **Stateful Local Storage Collision (`knowledge_store/` & `data/`):**
   - *Risk:* Tests mutating default on-disk `knowledge_store/` registries (`gnnm_model_registry.json` test pollution observed at audit).
   - *Mitigation:* Isolate all unit/integration/failure tests to `tmp_path` fixtures and sanitize any polluted runtime state.

---

## 6. Ordered Implementation Plan (Phases 1–5)

1. **Phase 1 — Training Integrity (`Training-State Recovery`):** Build atomic checkpoint directory manager + 20-item state serializer (`weights_only=True` safe) + O(1) resumable dataset/packer stream state + explicit `exact_resume` / `best_effort_resume` / `weights_only_resume` modes in `GNNMTrainer`, `train.py`, and `scripts/train_bumblecore_300m_local.py`; verify deterministic 10-step uninterrupted vs 5+5 resumed parity.
2. **Phase 2 — Independent Model Evaluation:** Decontaminate train/validation/test splits, fix validation leakage in `train_bumblecore_300m_local.py` & `training_pipeline.py`, fix `gate_evidence.py` key bugs, implement the 7-suite (A–G) standalone `IndependentModelEvaluator` with full sample/denominator accounting, execute real checkpoint inference in `.venv312`, and generate `MODEL_EVALUATION_PROTOCOL.md` & `MODEL_EVALUATION_REPORT.md`.
3. **Phase 3 — Dataset License Governance:** Implement the unified 22-field source-level `DatasetGovernanceRegistry` + 12-step approval pipeline + checkpoint-to-dataset lineage, quarantine unverified/contaminated sources in `sft_local_id_en_v1` & `train_bumblecore_300m_local.py`, fix `WeightedDatasetMixer` composite licensing, enforce hard training eligibility gates, and generate `DATASET_LICENSE_GOVERNANCE.md` & `DATASET_GOVERNANCE_REPORT.md`.
4. **Phase 4 — Automatic Collaborative Training:** Unify `FederatedLearningCoordinator` & contribution storage behind a crash-safe SQLite WAL persistent job queue, add HTTP coordinator routes, build the autonomous `NodeTrainingAgent` (Ed25519 auth, hardware probe, CPU/GPU local training, chunked/sharded binary Safetensors delta & checkpoint exchange, heartbeats), implement `FedAvg`, `FedProx`, `Coordinate Median`, `Trimmed Mean`, and validation-weighted aggregation with quarantine & independent verification + `ContributionTracker`/`AIBlockchain` audit, run multi-process recovery/restart tests, and generate `COLLABORATIVE_TRAINING_ARCHITECTURE.md` & `COLLABORATIVE_TRAINING_REPORT.md`.
5. **Phase 5 — Production Model Quality:** Implement the 12-point `ModelQualityGate`, 11-stage `ModelReleaseLifecycle` with mandatory cryptographic/RBAC operator approval, multi-dimension regression comparator, Safetensors checkpoint support across registries, and `UniversalModelAdapter` fix; generate `PRODUCTION_MODEL_QUALITY.md`, `PRODUCTION_MODEL_QUALITY_REPORT.md`, migration notes, and run full test suites across both Python environments.
