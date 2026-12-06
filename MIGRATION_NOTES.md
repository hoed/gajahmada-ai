# GAJAHMADA AI — MIGRATION NOTES (`Release 2.9`)

## 1. Backward Compatibility Guarantees
- All existing `/api/v1/*`, `/api/v2/*`, `/ai/chat`, `/api/v2/model/contribute*`, and `GNNMTrainer` / `FederatedLearningCoordinator` APIs remain backward compatible.
- `VERCEL="1"` serverless constraints are preserved: `torch`, `numpy`, and `safetensors` are never imported at module top-level in control-plane modules.

## 2. Key Additions & Behavioral Upgrades
1. **Training-State Recovery (`gajahmada_ai/gnnm/recovery.py`, `trainer.py`, `streaming_loader.py`):**
   - `save_resumable_checkpoint()` now writes atomic staged snapshots under `<ckpt_dir>/_snapshots/step_XXXXXXXX/` with `checkpoint_manifest.json` and `stream_state.json`, while keeping flat root files synced for legacy callers.
   - `trainer_state.pt` RNG states are serialized as JSON-safe primitives (`python_mt19937_v1`, `numpy_mt19937_v1`) so `torch.load(..., weights_only=True)` succeeds cleanly.
   - Use `trainer.exact_resume()`, `trainer.best_effort_resume()`, or `trainer.weights_only_resume()` explicitly.
2. **Independent Evaluation (`gajahmada_ai/gnnm/evaluation/`):**
   - `scripts/train_bumblecore_300m_local.py` now uses `build_disjoint_validation_sequences()` and `MultiCategoryStreamingMixer.forbidden_doc_hashes` to prevent validation leakage.
   - `gajahmada_ai/learning/training_pipeline.py` splits a disjoint tail `val_split` instead of evaluating on `pairs[:4]`.
3. **Dataset License Governance (`gajahmada_ai/gnnm/governance.py`):**
   - `scripts/train_bumblecore_300m_local.py` filters streams through `filter_approved_stream_keys()` by default (pass `--allow-unapproved-streams` only for non-production research).
   - `WeightedDatasetMixer` emits `"COMPOSITE_MULTI_LICENSE"` + per-source `source_licenses` instead of relabeling multi-license mixes as `"MIT"`.
4. **Automatic Collaborative Training (`gajahmada_ai/learning/collaborative.py`, `node_agent.py`, `safetensors_aggregation.py`, `api/collaborative_routes.py`):**
   - Mounted `/api/v2/collaborative/*` routes in `gajahmada_ai/api/server.py` backed by SQLite WAL `collaborative_training.db`.
5. **Production Model Quality (`gajahmada_ai/gnnm/quality.py`, `arbitration/model_adapter.py`, `learning/model_registry.py`):**
   - Fixed `UniversalModelAdapter.load()` to import `BumbleCoreInferenceRuntime` instead of non-existent `GNNMInferenceRuntime`.
   - Updated `compute_checkpoint_checksum()` to accept `model.safetensors` as well as `model.pt`.
