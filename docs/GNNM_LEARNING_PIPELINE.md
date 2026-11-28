# GajahMada AI — GNNM Learning Pipeline (`GNNM_LEARNING_PIPELINE.md`)

## Maturity Classification
- **Training Knowledge Filter (`TrainingKnowledgeFilter`):** **IMPLEMENTED AND TESTED**
- **Continued Pretraining & SFT Dataset Separation (`KnowledgeDatasetBuilder` & `dataset_governance.py`):** **IMPLEMENTED AND TESTED**
- **Strict P0 Training Integrity & Checkpoint Trust Layer (`checkpoint_trust.py`, `training_pipeline.py`):** **IMPLEMENTED AND TESTED**
- **Isolated Checkpoint Copy + Real PyTorch `GNNMTrainer` Execution:** **IMPLEMENTED AND TESTED** *(verified locally on CPU in `.venv312` and on Tesla T4 GPU for `GNNM-BumbleCore-300M`)*
- **Single-GPU 300M Streaming Pretraining & HF Export ([Hoedhud/GNNM_bumblecore_300m](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m)):** **OPERATIONAL (INITIAL 50-STEP MILESTONE PUBLISHED; FULL 3.2768B CONVERGENCE ONGOING)**
- **Multi-Node Distributed GPU Pretraining (1B–70B+):** **PLANNED** *(analytical estimator & DDP/FSDP/TP/PP prep verified)*

## Strict Training Integrity Rules (`gajahmada_ai/learning/training_pipeline.py` & `gnnm/bumblecore/`)
1. Ingestion and normal chat **never** trigger training or modify model weights.
2. Full pretraining and SFT **never** substitute built-in seed data; missing or unapproved external manifests fail closed (`DATASET_GOVERNANCE_FAILED`).
3. A candidate can enter `EVALUATING` / release **only** when:
   - Base and candidate checkpoints pass PyTorch structural & SHA-256 verification (`verify_trusted_checkpoint` / `compute_checkpoint_checksum`) with zero `NaN`/`Inf` tensors.
   - Approved, filtered dataset has `item_count > 0` and zero cross-split document/source leakage.
   - PyTorch (`HAS_TORCH`) is installed and `GNNMTrainer` completes with finite loss and exact token accounting (`tokens_consumed` separated from `validation_tokens`).
   - Candidate checkpoint loads cleanly for deterministic inference and passes export parity (`max_logit_diff <= 1e-6`).
4. Missing PyTorch returns `TRAINING_NOT_EXECUTED` — never `APPROVED`.
5. Every run records parent/source SHA-256 hashes, `config_sha256`, `dataset_manifest_sha256`, `tokenizer_sha256`, `checkpoint_sha256`, `actual_steps`, `actual_tokens_processed`, `validation_metrics`, and optional Ed25519 manifest signature.
