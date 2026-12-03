# GNNM Shared Knowledge Training v1.0 — Comparative Evaluation & Rollback Report

**Evaluation Date:** 2026-12-03  
**Shared Corpus Manifest:** `datasets/gnnm_general_knowledge/manifests/v1.0.json` (`sha256: 118dd3b55bfbb6d1240b5760b883d0ed313e62e9eb0f49233e211964d772e37e`)  
**Hardware:** 4-core CPU (`torch 2.15.0+cpu`, FP32, `CUDA: False`)  
**Production Safety:** Original `models/gnnm-01-tiny/` and `models/gnnm-01-12m/` checkpoints were **NOT modified or overwritten**.

---

## 1. Before vs. After Validation Loss (Shared Corpus v1.0 Validation Split)

| Model Release | Parameters | Vocab Size (Locked) | Global Steps (CPT + SFT) | Cumulative Tokens | Baseline Val Loss | Post-CPT Val Loss | Best Post-SFT Val Loss | Delta Val Loss | Best Perplexity | Duration (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GNNM-Tiny-01-GK-v1.0-20M`** | `984,192` | `1,024` | `9,677` (`9,477 + 200`) | **`20,138,391`** (`100.7%` of 20M) | `6.08944` | `2.50560` (best) | **`1.39521`** | **`-4.69423`** | **`4.036`** | `3,099.87s` (`51.7m`) |
| **`BumbleCore-12M-GK-v1.0`** *(CPU smoke)* | `11,243,520` | `1,619` | `12` (`6 + 6`) | `~52,000` | `6.64396` | `5.82847` | **`5.66031`** | **`-0.98365`** | `287.238` | `6.44s` |

---

## 2. Honest Production Readiness Verdict (Part 16 Epistemic Honesty)

- **Infrastructure, Corpus v1.0, Manifest, License Policy, Leakage Check, CPT/SFT Pipeline, Atomic Checkpoints, Benchmark Evaluator & Regression Tests:** **COMPLETE & VERIFIED** (`5/5` PyTorch tests + `29/29` U-UAAE tests passing).
- **Full-Scale General Knowledge Convergence (`>= 75%`–`85%` target benchmark accuracy):** **INCOMPLETE / PENDING FULL GPU TRAINING BUDGET** — the local CPU runs above prove end-to-end training reproducibility, real loss reduction (`-1.99` on Tiny-01 and `-0.98` on 12M), and checkpoint reloadability, but reaching the long-horizon `>= 75%`–`85%` standalone general-knowledge benchmark targets requires scaling the shared corpus (Wikipedia/Wikidata/OpenStax/HF license-approved dumps) and running full multi-epoch training on external CUDA GPU (`T4`/`L4`/`A100`).
- **Production Default Policy:** Neither `GNNM-Tiny-01-GK-v1.0` nor `BumbleCore-12M-GK-v1.0` replaces the default production checkpoint until full GPU training meets benchmark acceptance thresholds. U-UAAE remains the mandatory final answer authority.

---

## 3. Rollback Procedure
1. Original base checkpoints remain intact at `./models/gnnm-01-tiny/` and `./models/gnnm-01-12m/`.
2. Each release directory records `rollback_checkpoint_dir` inside `release_metadata.json`.
3. To roll back, point `UniversalModelRegistry` / `ModelRouter` back to `./models/gnnm-01-tiny/` or `./models/gnnm-01-12m/` and remove `./models/gnnm-tiny-01-gk-v1.0/` or `./models/bumblecore-12m-gk-v1.0/`.
