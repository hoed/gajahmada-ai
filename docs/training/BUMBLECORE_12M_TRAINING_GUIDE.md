# BumbleCore-12M Training Guide (`BumbleCore-12M-GK-v1.0`)

- **Base Checkpoint (Read-Only):** `models/gnnm-01-12m/` (`11,243,520` params, `vocab_size = 1619`, `max_seq_len = 512`)
- **Config:** `configs/bumblecore_12m_gk_v1.yaml`
- **Curriculum:** Full Tiny-01 knowledge + expanded contextual passages, concept explanations, comparisons, multi-step reasoning, and uncertainty handling.
- **Note on Optimizer Init:** Because `models/gnnm-01-12m/` has no `trainer_state.pt` and only 12 prior pretrain steps, CPT initializes weights via `--init-from` with a fresh AdamW optimizer and cosine LR schedule.
- **Command:**
```bash
.venv312/bin/python scripts/train_gnnm_shared_knowledge.py \
  --model gnnm-01-12m \
  --cpt-steps 8 --sft-steps 8
```
- **Rollback:** Original `models/gnnm-01-12m/` remains untouched; revert registry pointer to `./models/gnnm-01-12m/` at any time.
