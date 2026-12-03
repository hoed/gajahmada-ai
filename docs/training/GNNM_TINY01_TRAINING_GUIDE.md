# GNNM-Tiny-01 Training Guide (`GNNM-Tiny-01-GK-v1.0`)

- **Base Checkpoint (Read-Only):** `models/gnnm-01-tiny/` (`984,192` params, `vocab_size = 1024`, `max_seq_len = 256`)
- **Config:** `configs/gnnm_tiny01_gk_v1.yaml`
- **Curriculum:** Compact high-quality general knowledge (ID+EN basics, geography, history, science, math, concise QA, calibrated uncertainty).
- **Command:**
```bash
.venv312/bin/python scripts/train_gnnm_shared_knowledge.py \
  --model gnnm-01-tiny \
  --cpt-steps 16 --sft-steps 16
```
- **Rollback:** Original production checkpoint `models/gnnm-01-tiny/` is NEVER overwritten. To roll back, point the model registry / router back to `./models/gnnm-01-tiny/` and remove or deactivate `./models/gnnm-tiny-01-gk-v1.0/`.
