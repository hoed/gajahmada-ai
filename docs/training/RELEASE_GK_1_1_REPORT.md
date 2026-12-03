# GajahMada AI — Release GK 1.1 Report
## Shared Knowledge Corpus Expansion (`v1.1`) & Real Checkpoint Validation

**Report Date:** 2026-12-03  
**Target Models:** `GNNM-Tiny-01` (`984,192` params) & `BumbleCore-12M` (`11,243,520` params)  
**Shared Corpus Manifest:** `datasets/gnnm_general_knowledge/manifests/v1.1.json` (`sha256: c028c7161ca8ef16351c61b439e8284976c9bdd6cfc3f87cd489347831995c91`)  
**Independent Benchmark:** `datasets/benchmarks/gnnm_gk_benchmark_v1_1.jsonl` (`1,000` questions, `sha256: c3d3f63812806840811a2f0d02aa373e4c7cb9e0f94982cb7a15332ff2065859`)

---

## 1. P0 — Corpus Quality Audit & Contradiction Resolution
- **Original v1.0 Defect:** `1,446` contradiction flags (`127` records falsely marked `DISPUTED` out of `294`).
- **Root Cause Found:**
  1. `1,445` false positives in copula attribute checking (`"Ibu kota Indonesia adalah Jakarta"` vs `"Ibu kota Afghanistan adalah Kabul"` matched generic tokens `{"ibu", "kota"}` without requiring identical entity identity).
  2. `1` numeric false positive comparing distinct physical measurements (`jarak` vs `diameter` of the Moon).
- **Fixes Implemented:**
  - Updated `gajahmada_ai/arbitration/contradiction_detector.py` with entity-identity matching (`_GENERIC_ATTRIBUTE_NOUNS`) and physical measurement attribute separation (`_MEASUREMENT_ATTRS`).
  - Updated `gajahmada_ai/gnnm/shared_knowledge/quality_pipeline.py` so any genuinely `DISPUTED` record is routed to `quarantine/` (`CONTRADICTION_DISPUTED`) and **excluded from `train`** (`disputed_in_train = 0`).
- **Post-Fix Audit Result:** `294` curated records → **`0` false-positive contradictions**, **`0` `DISPUTED` records in training**.

---

## 2. P1 & P2 — True Shared Knowledge Corpus `v1.1` (`25,294` Validated Records)

| Metric | Value |
| :--- | :--- |
| **Total Validated Records** | **`25,294`** (zero low-quality synthetic filler; fail-fast on source error, zero silent fallback) |
| **Canonical Splits (`90% / 5% / 5%` group-aware)** | `train: 22,718` (`89.8%`) · `validation: 1,202` (`4.8%`) · `test: 1,374` (`5.4%`) |
| **Leakage Audit** | `group_overlap = 0`, `question_overlap = 0`, `benchmark_v1_1_overlap = 0` |
| **Language Distribution** | **Indonesian (`id`): `17,788` (`70.3%`)** · **English (`en`): `7,506` (`29.7%`)** |
| **License Inventory (100% Allowlisted)** | `CC-BY-SA-4.0`: `25,000` (`wikimedia/wikipedia:20231101.{id,en}`) · `Apache-2.0`: `294` (`gajahmada_curated_gk_v1`) |
| **Domains Covered** | **`12 / 12`:** `everyday_general_knowledge (7,559)`, `history (3,829)`, `geography (3,630)`, `language_and_linguistics (2,759)`, `government_and_civics (2,373)`, `science (1,171)`, `economics (986)`, `society_and_culture (862)`, `technology_and_computing (745)`, `general_health_education (664)`, `mathematics (563)`, `logical_and_analytical_reasoning (153)` |

---

## 3. P3 & P4 — Real Checkpoint Evaluation on 1,000-Question GK Benchmark v1.1
All evaluations below ran **real PyTorch checkpoint inference** (`real_checkpoint_inference: true`, zero simulated predictions; full JSON in `datasets/gnnm_general_knowledge/reports/real_checkpoint_eval_v1_1.json`):

| Checkpoint | Params | Vocab | Benchmark CE Loss | Benchmark Perplexity | Real Gen Accuracy | Static Suite Acc | Answer Relevance | Hallucination Rate | Abstention Acc | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Original-Tiny-01`** (`models/gnnm-01-tiny`) | `984,192` | `1,024` | `6.38734` | `594.274` | `0.00%` | `0.0%` | `0.000` | `100.0%` | `0.0%` | Baseline |
| **`Tiny-01-GK-v1.0-20M`** (`models/gnnm-tiny-01-gk-v1.0`) | `984,192` | `1,024` | **`2.72233`** (**-3.665**) | **`15.216`** (**39× better**) | **`2.86%`** | **`20.0%`** | `0.022` | `97.14%` | `0.0%` | **No Regression / Keep Experimental** (do NOT promote as standalone factual model) |
| **`Baseline-BumbleCore-12M`** (`models/gnnm-01-12m`) | `11,243,520` | `1,619` | `6.71471` | `824.445` | `0.00%` | `0.0%` | `0.000` | `100.0%` | `0.0%` | Baseline (Ready for Full GPU CPT+SFT on v1.1) |

### Key Analytical Finding
- `Tiny-01-GK-v1.0-20M` achieved a massive **39× perplexity improvement** (`594.3 → 15.2`) with **zero regression** over `Original-Tiny-01`, proving that 20M-token streaming CPT+SFT works cleanly.
- However, standalone factual accuracy (`2.86%`) confirms that a `984K`-parameter model cannot reliably store broad encyclopedic facts standalone — it must remain **experimental** and gated behind **U-UAAE + RAG + AWI**.

---

## 4. P5 — `BumbleCore-12M` Full Training Readiness (GPU Pipeline)
- **Status:** Baseline benchmark recorded (`CE loss = 6.71471`, `ppl = 824.445`), Shared Corpus `v1.1` validated (`25,294` records, `manifests/v1.1.json`), and GPU notebook created at `notebooks/train_bumblecore_12m_gk_v1_1_colab.ipynb`.
- **Why Not Full-Trained on Local CPU:** Local host runs `torch 2.15.0+cpu` (`~344–1,200 tok/s` for 12M); reaching the Chinchilla `225M`-token target on CPU would require `~52–180 hours`, whereas Colab T4/L4/A100 completes `225M` tokens in **`~1.5–3 hours`** using the exact same `v1.1.json` manifest and SHA-256 hash.
- **Rollback Safety:** `models/gnnm-01-tiny/`, `models/gnnm-tiny-01-gk-v1.0/`, and `models/gnnm-01-12m/` are all preserved untouched.
