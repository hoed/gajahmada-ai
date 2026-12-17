# GAJAHMADA AI — TRAINING-STATE RECOVERY SPECIFICATION (`Phase 1`)

**Version:** `2.0.0`  
**Modules:** `gajahmada_ai/gnnm/recovery.py`, `gajahmada_ai/gnnm/trainer.py`, `gajahmada_ai/gnnm/train.py`, `gajahmada_ai/gnnm/bumblecore/streaming_loader.py`, `scripts/train_bumblecore_300m_local.py`  
**Status:** Implemented and verified against deterministic 10-step recovery and failure-mode tests.

---

## 1. Complete 20-Item Checkpoint Contract (`CHECKPOINT_SCHEMA_VERSION = "2.0.0"`)

A checkpoint is only marked `"exact_resumable": true` in `checkpoint_manifest.json` when **all 20 items** are captured, `fsync`-ed, SHA-256 verified, and the active stream/dataloader reports `restorable = true`:

1. **Model `state_dict`** (`model.pt` + optional `model.safetensors`).
2. **Model configuration** (`config.json`).
3. **Tokenizer files and configuration** (`tokenizer.json`, `tokenizer_config.json`).
4. **Vocabulary metadata** (`vocab_metadata.json`, including `vocab_sha256` and special token IDs).
5. **Optimizer state** (`optimizer_state_dict` in `trainer_state.pt`).
6. **Scheduler state** (`base_lr`, `min_lr_ratio`, `warmup_steps`, `total_steps`, `last_lr`, `step_index`).
7. **Mixed-precision `GradScaler` state** (`grad_scaler.enabled`, `grad_scaler.state_dict`).
8. **Global step** (`global_step`).
9. **Epoch / stream position** (`epoch`, `dataset_cursor`).
10. **Tokens processed** (`raw_input_tokens`, `valid_training_tokens`, `loss_bearing_target_tokens`, `tokens_consumed`, `validation_tokens`).
11. **Gradient accumulation state** (`gradient_accumulation_state` + `accumulated_grads` when interrupted mid-accumulation).
12. **RNG states** (`weights_only=True`-safe `python_mt19937_v1`, `numpy_mt19937_v1`, `torch_cpu`, `torch_cuda_all`).
13. **Dataset stream offsets** (`stream_state.json`: `byte_offset`, `line_index`, `file_size_bytes`, `file_head_tail_sha256`, `residual_token_buffer`).
14. **Sampler state** (`seed`, `shuffle_buffer_size`, `shuffle_rng_state`, `buffered_pairs`).
15. **DataLoader state** (`dataloader_state.restorable`, `mode`, `num_workers`).
16. **Training configuration** (`training_config` snapshot in `trainer_state.pt`).
17. **Dataset manifest hash** (`dataset_manifest_sha256`).
18. **Base checkpoint hash** (`base_checkpoint_sha256`).
19. **Model architecture fingerprint** (`spec_sha256` + `full_sha256` over tensor layout).
20. **Checkpoint version & timestamp** (`checkpoint_schema_version`, `created_at` UTC ISO-8601).

---

## 2. Atomic Checkpoint Protocol (`AtomicCheckpointManager`)

1. Clean any leftover `.staging_*.tmp` directories from prior crashed runs.
2. Write every artifact into `_snapshots/.staging_step_<N>_<pid>_<nonce>.tmp/` using temp-file + `flush()` + `os.fsync()`.
3. Compute SHA-256 and byte sizes for every file and write `checkpoint_manifest.json` with `manifest_body_sha256`.
4. Atomically promote `.staging_*` to `_snapshots/step_<08d>/` via `os.replace()`.
5. Atomically sync verified files to the flat checkpoint root and update `latest_checkpoint.json` for backward compatibility.
6. Prune verified snapshots older than `keep_last_n` (default `3`). Never overwrite a previously valid snapshot before the new one is verified.
7. On resume, `resolve_recoverable_checkpoint(allow_fallback=True)` verifies `root_dir` first; if corrupt or incomplete, it automatically falls back to the newest verified snapshot in `_snapshots/`.

---

## 3. Explicit Resume Modes

| Mode | Method | Behavior | When Allowed |
|---|---|---|---|
| `exact_resume` | `GNNMTrainer.exact_resume(...)` | Restores all 20 items (`model`, `optimizer`, `scheduler`, `GradScaler`, `RNG`, `stream_state`, `mid-accum grads`). **Fails closed** on any hash/config/arch/tokenizer/environment drift or missing state. | Identical architecture, tokenizer, dataset manifest, target budget, and hardware/precision environment. |
| `best_effort_resume` | `GNNMTrainer.best_effort_resume(...)` | Restores maximum available state across environment/precision/PyTorch drift, partial missing non-critical state, or snapshot fallback. Explicitly records `limitations` and `environment_warnings`. | Cross-hardware/precision resume or recovery after partial drift (`exact_resumable=False`). |
| `weights_only_resume` | `GNNMTrainer.weights_only_resume(...)` | Loads verified model weights only; initializes fresh optimizer, scheduler, RNG, and resets `global_step = 0`, `tokens_consumed = 0`, `dataset_cursor = 0`. **Never** reports `exact_resume`. | `pretraining -> sft` transition or intentional restart from weights. |

---

## 4. Documented Limitations

- **Cross-hardware / cross-precision non-determinism:** Moving from CPU to CUDA, FP32 to BF16/FP16, or changing `torch` version causes `exact_resume` to fail closed and requires `best_effort_resume` (cuBLAS/cuDNN floating-point rounding differs across GPU architectures).
- **Custom external iterators:** Any caller passing a plain Python generator that does not implement `get_recovery_state()` / `load_recovery_state()` sets `dataloader_state.restorable = False` and falls back to `dataset_cursor` skipping (`exact_resumable = False`).
