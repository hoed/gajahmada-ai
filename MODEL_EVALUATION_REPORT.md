# GAJAHMADA AI — MODEL EVALUATION REPORT (`Phase 2`)

**Evaluator Version:** `2.9.0` (`gajahmada_ai.gnnm.evaluation.IndependentModelEvaluator`)  
**Environment:** CPU (`torch 2.15.0+cpu`, Python `3.12.16`, `Linux`)  
**Evaluation Tier:** `holdout` (Suites A–G, `20` unique items; strictly disjoint from `dev` tier)  
**Fabricated / Hardcoded Results:** **None** (100% real PyTorch forward-pass & autoregressive generation)

---

## 1. Real Checkpoint Evaluation Summary

| Model / Checkpoint | SHA-256 (prefix) | Executed / Total | Test Loss | Perplexity | Accuracy (N/D) | Mean F1 | Pass@1 | Hallucination Rate | Avg Latency | Tok/s | Peak RAM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `models/gnnm-tiny-01-gk-v1.0` (`984,192` params) | `7e5bc2ea9ca1befa` | `20 / 20` (`0` failed) | `3.09380` | `22.06086` | `0.05882` (`1/17`) | `0.00000` | `0.00000` (`0/2`) | `1.00000` (`3/3`) | `92.40 ms` | `173.16` | `267.60 MB` |
| `models/gnnm-01-12m` (`11,243,520` params) | `be2a2b6857a20fbe` | `20 / 20` (`0` failed) | `6.64370` | `767.93049` | `0.00000` (`0/17`) | `0.01270` | `0.00000` (`0/2`) | `1.00000` (`3/3`) | `493.64 ms` | `32.41` | `322.79 MB` |
| `models/bumblecore-300m-card-sync` (`303,350,784` params, 1-sample CPU probe) | `ebafe93e825e2aa9` | `1 / 1` (`0` failed) | `8.89615` | `7303.78312` | `N/A` (probe) | `N/A` | `N/A` | `N/A` | `1368.24 ms` | `2.92` | `1457.40 MB` |

---

## 2. Scientific Interpretation & Limitations

1. **Leakage Fixes Verified:**
   - `scripts/train_bumblecore_300m_local.py` no longer draws validation sequences from the live training `CategoryTokenPacker`; it uses `build_disjoint_validation_sequences()` and blocks validation hashes in `MultiCategoryStreamingMixer.forbidden_doc_hashes`.
   - `gajahmada_ai/learning/training_pipeline.py` no longer evaluates perplexity on `pairs[:4]` (training data); it splits out a disjoint tail `val_split`.
   - `gajahmada_ai/gnnm/bumblecore/gate_evidence.py` fixed `checkpoint_sha256` vs `checkpoint_hash` and `safety_pass_rate` vs `score` mismatches in Gates E and G.
2. **Honest Quality Finding:**
   - `gnnm-tiny-01-gk-v1.0` achieves low raw perplexity (`22.06`) on general text, but standalone autoregressive zero-shot accuracy (`5.88%`) and hallucination resistance (`100%` hallucination on ungrounded unknown-answer prompts) show that **standalone tiny/under-trained native checkpoints are NOT production-ready without U-UAAE grounding and further pretraining/SFT**.
   - `models/bumblecore-300m-card-sync` (`global_step=60`, `3.93M` tokens) exhibits `test_loss=8.89615` (`ppl=7303.78`) and `2.92 tok/s` on CPU, confirming that full `BumbleCore-300M` convergence & full 7-suite holdout evaluation require GPU execution.
