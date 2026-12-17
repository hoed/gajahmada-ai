# OptiCore-1B Resilience Dataset v0.1.0

## Files
- `opticore1b_resilience_train.jsonl`: 46 synthetic continued-pretraining text records.
- `opticore1b_resilience_eval.jsonl`: 12 held-out question/expected-answer evaluation records (never mixed into training).
- `MANIFEST.json`: schemas, scope, provenance, license (`CC0-1.0`), and SHA-256 hashes.

## Integration with OptiCore-1B Trainer
- Integrated into `scripts/train_opticore_1b_local.py` under stream key `opticore_resilience_seed` (`category="knowledge"`, `weight=0.03`, `dataset_id="local://opticore_1b_resilience_seed_v0_1_0"`).
- Enforces `MANIFEST.json` SHA-256 verification before yielding training rows and requires `APPROVED_FOR_TRAINING` status in `DatasetGovernanceRegistry(require_postgres=True)`.
