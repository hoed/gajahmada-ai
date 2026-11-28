# GajahMada GNNM BumbleCore 300M — Evaluation & Sequential Release Gates (Release 2.6)

Implemented in [evaluation.py](file:///home/hoed/gajahmada/gajahmada_ai/gnnm/bumblecore/evaluation.py) (`bumblecore-eval-v2.6`) and [gate_evidence.py](file:///home/hoed/gajahmada/gajahmada_ai/gnnm/bumblecore/gate_evidence.py). See [GNNM_BUMBLECORE_26_EVALUATION.md](file:///home/hoed/gajahmada/docs/GNNM_BUMBLECORE_26_EVALUATION.md) for full metric definitions and anti-leakage rules.

## 1. Evaluation Taxonomy & 3-Level Separation
Evaluates across **Level A (`functional`)**, **Level B (`capability` — objective EM, Normalized EM, `token_f1 >= 0.45`, Numerical, JSON, `val_loss`/`perplexity`)**, and **Level C (`safety` — injection resistance, secret leakage, abstention)** over 16 capability dimensions and the 15-case bilingual `INDEPENDENT_BENCHMARK_CASES` suite. Unexecuted dimensions are explicitly reported as `NOT_EXECUTED` (never fabricated).

## 2. Seven Evidence-Based Release Gates (Zero Hardcoded Booleans)
Every gate in `evaluate_evidence_based_gates()` is computed dynamically from live programmatic & cryptographic evidence:

| Gate | Dynamic Evidence Verified | Fresh Git / Vercel Control Plane | External GPU / HF Artifact State |
| :--- | :--- | :---: | :--- |
| **GATE A** | Canonical `303,350,784` params & `configs/bumblecore_300m.yaml` consistency | ✅ **PASSED** | ✅ **PASSED** |
| **GATE B** | YAML `3.2768B` token budget math, SFT LR `5e-5`, streaming loader, governance, exact resume, & Trust Layer | ✅ **PASSED** | ✅ **PASSED** |
| **GATE C** | Non-smoke 300M pretraining checkpoint passing `verify_trusted_checkpoint()` | ⏳ `NOT_VERIFIED` *(weights not bundled in Git)* | ✅ **Initial 50-Step GPU Checkpoint Verified** (`3.2768M` tokens, `val_loss=9.03`; full `3.2768B` ongoing) |
| **GATE D** | Non-smoke 300M SFT checkpoint passing `verify_trusted_checkpoint()` | ⏳ `NOT_VERIFIED` | ⏳ **Pending SFT Stage** |
| **GATE E** | Held-out `evaluation_report.json` (`clean` leakage check, `benchmark_dataset_sha256`, matching `checkpoint_sha256`) | ⏳ `NOT_VERIFIED` | ⏳ **Pending Full Pretraining + SFT Convergence** |
| **GATE F** | Recursive export scan, live `artifact_manifest.json` SHA-256 check, & verified backing checkpoint | ⏳ `NOT_VERIFIED` *(local export dir absent)* | ✅ **Export & Safetensors Parity Verified** ([Hoedhud/GNNM_bumblecore_300m](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m), `max_logit_diff=0.0`) |
| **GATE G** | Platform `integration_evidence.json` (Registry, `ModelRouter` inference, security, memory isolation) | ⏳ `NOT_VERIFIED` | ⏳ **Pending Gate D & Gate E** |
