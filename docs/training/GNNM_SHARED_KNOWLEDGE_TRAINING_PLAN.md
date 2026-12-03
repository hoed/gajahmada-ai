# GNNM Shared Knowledge Training Plan (`v1.0`)

## 1. Unified Strategy
Both `GNNM-Tiny-01` (`984,192` params) and `BumbleCore-12M` (`11,243,520` params) train on **one canonical `GNNM General Knowledge Corpus v1.0`** (`datasets/gnnm_general_knowledge/manifests/v1.0.json`) with identical group-aware `90% / 5% / 5%` splits (`train` / `validation` / `test`), while applying **model-specific curricula, sequence lengths, and learning rates** tailored to each model's capacity.

## 2. Phased Execution Roadmap
1. **Phase 0 (Completed):** Hardware, architecture, tokenizer, and checkpoint audit (`docs/training/GNNM_MODEL_TRAINING_AUDIT.md`).
2. **Phase 1–2 (Dataset Infrastructure & Corpus v1.0):** 12-domain canonical schema, modular connectors, license allowlist & quarantine, deterministic cleaning/dedup/PII/contradiction filters, entity-grouped leak-free 90/5/5 split, and SHA-256 manifest `v1.0.json`.
3. **Phase 3 (`GNNM-Tiny-01-GK-v1.0`):** Baseline benchmark → CPT → SFT → atomic checkpoint save (`models/gnnm-tiny-01-gk-v1.0/`) → post-training benchmark.
4. **Phase 4 (`BumbleCore-12M-GK-v1.0`):** Baseline benchmark → `--init-from` CPT → SFT → atomic checkpoint save (`models/bumblecore-12m-gk-v1.0/`) → post-training benchmark.
5. **Phase 5 (Comparative Evaluation):** Tiny-01 vs BumbleCore-12M, before vs after training, per-domain accuracy, hallucination & abstention metrics.
6. **Phase 6 (Controlled Integration & Rollback):** Register versioned artifacts without overwriting legacy production checkpoints; preserve U-UAAE as mandatory final authority; provide one-command rollback.
