# GAJAHMADA AI — PRODUCTION MODEL QUALITY SPECIFICATION (`Phase 5`)

**Modules:** `gajahmada_ai/gnnm/quality.py`, `gajahmada_ai/learning/model_registry.py`, `gajahmada_ai/arbitration/model_adapter.py`, `gajahmada_ai/gnnm/bumblecore/gate_evidence.py`

---

## 1. 12-Point Model Quality Gate

No checkpoint may enter `RELEASE_CANDIDATE` or `PRODUCTION` without passing all 12 explicit pass/fail gates:
1. `checkpoint_integrity` (SHA-256 & binary Safetensors/PyTorch integrity)
2. `architecture_compatibility` (exact parameter count & config spec match)
3. `tokenizer_compatibility` (tokenizer loads cleanly & `vocab_size <= cfg.vocab_size`)
4. `independent_validation` (`val_loss` & `perplexity` within thresholds)
5. `independent_test_benchmark` (Suites A–G accuracy threshold)
6. `hallucination_benchmark` (`hallucination_rate <= max_hallucination_rate`)
7. `instruction_following_benchmark` (Suites A, B, F instruction & `Pass@1` accuracy)
8. `safety_evaluation` (false-premise correction & abstention recall)
9. `latency_benchmark` (`latency_ms_avg` and `tokens_per_second`)
10. `memory_and_resource_benchmark` (`peak_ram_mb`, `peak_vram_mb`, `failure_rate == 0`)
11. `regression_benchmark` (7-dimension comparison against prior baseline checkpoint)
12. `dataset_provenance_verification` (`DatasetGovernanceRegistry.get_checkpoint_lineage()` verified)

---

## 2. Canonical 11-Stage Release Lifecycle

`TRAINING` -> `TRAINING_COMPLETE` -> `EVALUATION_PENDING` -> `EVALUATION_FAILED` | `EVALUATION_PASSED` -> `RELEASE_CANDIDATE` -> `STAGING` -> `PRODUCTION_APPROVED` -> `PRODUCTION` -> `DEPRECATED` | `ROLLED_BACK`.

- Direct `TRAINING_COMPLETE -> PRODUCTION` transitions are **forbidden**.
- Entering `PRODUCTION_APPROVED` or `PRODUCTION` requires an explicit authorized operator approval record (`approved_by`, `approved: true`).
- `rollback_to_previous()` atomically marks the active release `ROLLED_BACK` and restores `previous_production_id` to `PRODUCTION`.
