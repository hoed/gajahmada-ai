# GNNM Shared Knowledge Training Plan (`v1.1`)

## 1. Unified Strategy
Both `GNNM-Tiny-01` (`984,192` params) and `BumbleCore-12M` (`11,243,520` params) train on **one canonical `GNNM General Knowledge Corpus v1.1`** (`datasets/gnnm_general_knowledge/manifests/v1.1.json`, `25,294` validated records, `0` disputed in train, `0` benchmark overlap) with identical group-aware `90% / 5% / 5%` splits (`train` / `validation` / `test`), while applying **model-specific curricula, sequence lengths, and learning rates** tailored to each model's capacity.

## 2. Phased Execution Status
1. **Phase 0 (Completed):** Hardware, architecture, tokenizer, and checkpoint audit (`docs/training/GNNM_MODEL_TRAINING_AUDIT.md`).
2. **Phase 1–2 / Release GK 1.1 P0–P2 (Completed):** Fixed `1,446` false-positive contradiction flags (`→ 0`), excluded `DISPUTED` from train, expanded to `25,294` validated real records (`70.3%` ID / `29.7%` EN, `CC-BY-SA-4.0` + `Apache-2.0`), and generated `manifests/v1.1.json`.
3. **Phase 3 / GK 1.1 P3–P4 (Completed — Experimental Baseline):** Trained `GNNM-Tiny-01-GK-v1.0-20M` (`20.14M` cumulative tokens, held-out `GK Benchmark v1.1` `ppl 594.3 → 15.2`, `0` regression vs `Original-Tiny-01`; kept experimental without standalone promotion).
4. **Phase 4 / GK 1.1 P5 (GPU Milestone Published & Live on Vercel Gateway):** Trained `BumbleCore-12M-GK-v1.1` on `Tesla T4` GPU (`4,000` CPT + `800` SFT steps, `19,362,806` tokens, `val_ppl = 7.733`, held-out `GK Benchmark v1.1` `ppl 1792.5 → 28.66`, `0` regression), published to `Hoedhud/GNNM_bumblecore_12m` (with Apache-2.0 Model Card & `LICENSE`), and deployed live to Vercel via the free Gradio HF Space Gateway (`deploy/hf-space/app.py` → `Hoedhud/gajahmada-bumblecore-12m-gateway`, `GAJAHMADA_HF_MODEL_REPO`).
5. **Phase 5–6 (Controlled Integration & Rollback):** Original `models/gnnm-01-tiny/` and `models/gnnm-01-12m/` checkpoints remain untouched; U-UAAE remains the mandatory non-bypassable final answer authority.
