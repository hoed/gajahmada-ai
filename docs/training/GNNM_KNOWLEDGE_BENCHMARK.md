# GNNM General Knowledge Benchmark (`v1.1` — `1,000` Independent Questions)

- **Implementation:** `gajahmada_ai/gnnm/shared_knowledge/benchmark_v1_1.py` (with base evaluator in `benchmark.py`)
- **Exported Artifact:** `datasets/benchmarks/gnnm_gk_benchmark_v1_1.jsonl` (`sha256: c3d3f63812806840811a2f0d02aa373e4c7cb9e0f94982cb7a15332ff2065859`)
- **Independence Guarantee:** Verified `0` overlap with `datasets/gnnm_general_knowledge/train/train_v1.1.jsonl`.
- **7 Separated Benchmark Suites (`1,000` total):**
  1. `static_knowledge` (`250`)
  2. `temporal_knowledge` (`100`, snapshot-dated `2026-12-03`)
  3. `indonesian_language` (`150`)
  4. `english_language` (`150`)
  5. `reasoning` (`150`)
  6. `hallucination_resistance` (`100`)
  7. `abstention` (`100`)
- **Real Checkpoint Inference Only:** `scripts/evaluate_gk_v1_1.py` evaluates real PyTorch checkpoints via `GNNMInferenceEngine` (zero simulated predictions) and writes `datasets/gnnm_general_knowledge/reports/real_checkpoint_eval_v1_1.json`. See `docs/training/RELEASE_GK_1_1_REPORT.md` for verified numbers.
