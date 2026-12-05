# GajahMada AI — BumbleCore 300M Training Readiness Report (Release 2.6)

**Report Date:** `2026-11-29`  
**Target Model:** `GNNM-BumbleCore-300M` (`303,350,784` exact trainable parameters)  
**Release Identity:** `Release 2.6`  
**Published Initial Checkpoint (Release 2.6):** [`https://huggingface.co/Hoedhud/GNNM_bumblecore_300m`](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m) (`global_step = 60`, `3,932,160` tokens, `val_loss = 8.79296`)  
**Latest Continuation Checkpoint (Release 2.8.4+):** `global_step = 944`, `32,899,072` tokens (`~1.00%` of target), `val_loss = 5.3303` (exported `2026-12-05T12:51:53Z`; local & Colab continuation via `scripts/train_bumblecore_300m_local.py` & `notebooks/train_bumblecore_300m_5cat_colab.ipynb`)  
**Full Pretraining Target:** `3,276,800,000` non-padding optimizer-consumed tokens (`50,000` steps × `65,536` tokens/step)

---

## 1. Executive Readiness Verdict

| Dimension | Status | Evidence |
| :--- | :---: | :--- |
| **Model Architecture (`303,350,784` params)** | **READY & VERIFIED** | Gate A dynamic verification (`verify_architecture_evidence()`); `configs/bumblecore_300m.yaml` matches analytical formula 1:1. |
| **Official `GNNMBPETokenizer` (`32,000` vocab)** | **READY & VERIFIED** | Heap-indexed word-frequency BPE (`tokenizer.py`), locked `tokenizer_sha256` across dataset counter, manifest, pretraining, and SFT. |
| **HF Dataset Acquisition & Governance Pipeline** | **READY & VERIFIED** | All 13 modules in `gajahmada_ai/gnnm/data/huggingface/` implemented & tested across Batches 1–7 (`hub_client` through `dataset_pipeline`). |
| **Streaming Pretraining & 4-Format SFT Engine** | **READY & VERIFIED** | Bounded-RAM streaming (`StreamingPretrainDataset`, `StreamingSFTDataset`), zero-overshoot token accounting, 7-dim exact resume, & cross-stage `--init-from` SFT weight loading. |
| **Distributed Multi-Node Shard Curation** | **READY & VERIFIED** | Ed25519-signed `ShardManifest`, cross-node `shard_content_hash` parity check, and duplicate/overlap/revoked-node rejection (`dataset_pipeline.py`). |
| **Observatory & Vercel Free Control Plane** | **READY & VERIFIED** | `/api/v2/observatory/datasets`, `/brain/learning` UI panel, zero `HF_TOKEN` exposure, `/tmp` fallback on `VERCEL=1`, <50 MB bundle hygiene. |
| **Initial Live GPU Run & HF Export Parity** | **EXECUTED (60 STEPS)** | Verified on Tesla T4 (`3,932,160` tokens, `EXACT_STATE_RESTORED` across sessions, `loss: 10.5538 → 9.0992`, `val_loss: 8.79296`, `perplexity: 6,587.68`, `max_logit_diff = 0.0`). |
| **Full `3.2768B`-Token Pretraining + SFT Convergence** | **INFRASTRUCTURE READY — PENDING EXTERNAL GPU HOURS** | Software pipeline is 100% ready; full `3,276,800,000`-token execution (`~0.12%` completed so far) requires external multi-GPU compute (`A100` / `H100` / `L40S`). |

> [!IMPORTANT]
> **Epistemic Honesty Notice:** Having a verified dataset acquisition pipeline, `READY_FOR_TRAINING` manifests, and an initial 50-step checkpoint on Hugging Face does **not** mean full `3.2768B` pretraining is finished. Both `gate_evidence.py` and `/api/v2/observatory/datasets` report exact `actually_consumed_in_training_tokens` separately from prepared corpus tokens and never simulate full-scale training completion.

---

## 2. Section 16 Validation Matrix (20 Mandatory Engineering Checks)

| # | Validation Area | Automated Test Suite | Result |
| :---: | :--- | :--- | :---: |
| 1 | Hugging Face Hub discovery & non-destructive card inspection | `tests/gnnm/test_hf_dataset_batch2_integration.py` | **PASSED** |
| 2 | License classification (6 tiers) & commercial corpus blocking | `tests/gnnm/test_hf_dataset_batch3_governance_quality.py` | **PASSED** |
| 3 | Unknown/unlicensed dataset auto-routed to `REQUIRES_REVIEW` | `tests/gnnm/test_hf_dataset_batch3_governance_quality.py` | **PASSED** |
| 4 | Manual `ReviewerApprovalEvidence` SHA-256 & Ed25519 verification | `tests/gnnm/test_hf_dataset_batch3_governance_quality.py` | **PASSED** |
| 5 | Selective split/column download & HTTP `Range` byte resume | `tests/gnnm/test_hf_dataset_batch2_integration.py` | **PASSED** |
| 6 | Bounded-memory streaming ingestion & interrupted cursor recovery | `tests/gnnm/test_hf_dataset_batch2_integration.py` | **PASSED** |
| 7 | Quality filtering (empty, mojibake, HTML, spam, repetition, low-info) | `tests/gnnm/test_hf_dataset_batch3_governance_quality.py` | **PASSED** |
| 8 | SQLite WAL exact SHA-256 + 64-bit SimHash near-duplicate removal | `tests/gnnm/test_hf_dataset_batch3_governance_quality.py` | **PASSED** |
| 9 | Language & code classification (`id`, `en`, `ms`, `jv`, `su`, 5 code langs) | `tests/gnnm/test_hf_dataset_batch3_governance_quality.py` | **PASSED** |
| 10 | Unicode NFC, PII redaction, & 4-format SFT conversation normalization | `tests/gnnm/test_hf_dataset_batch3_governance_quality.py` | **PASSED** |
| 11 | Official `GNNMBPETokenizer` exact/loss-bearing/zero-overshoot token count | `tests/gnnm/test_hf_dataset_batch4_tokens_mixer.py` | **PASSED** |
| 12 | Weighted dataset mixing (`3.2768B` YAML) & 55% single-source cap | `tests/gnnm/test_hf_dataset_batch4_tokens_mixer.py` | **PASSED** |
| 13 | Cross-split (`train`/`validation`/`test`) leakage rejection | `tests/gnnm/test_hf_dataset_batch3_governance_quality.py` & `batch4` | **PASSED** |
| 14 | Tamper-evident `dataset_manifest.json` SHA-256 & Ed25519 verification | `tests/gnnm/test_hf_dataset_batch5_manifest_distributed.py` | **PASSED** |
| 15 | Interrupted curation pipeline checkpoint & cursor resume | `tests/gnnm/test_hf_dataset_batch5_manifest_distributed.py` | **PASSED** |
| 16 | Pretraining integration with `READY_FOR_TRAINING` registry gate | `tests/gnnm/test_hf_dataset_batch6_training_integration.py` (`.venv312`) | **PASSED** |
| 17 | Cross-stage SFT weight-only init (`--init-from`) & `-100` prompt masking | `tests/gnnm/test_hf_dataset_batch6_training_integration.py` (`.venv312`) | **PASSED** |
| 18 | Multi-node distributed shard signing, parity check, & revoked-node block | `tests/gnnm/test_hf_dataset_batch5_manifest_distributed.py` | **PASSED** |
| 19 | Observatory dataset telemetry & zero `HF_TOKEN` secret exposure | `tests/gnnm/test_hf_dataset_batch7_observatory_gates.py` | **PASSED** |
| 20 | Vercel Free (`VERCEL=1`) `/tmp` fallback & <50 MB dependency hygiene | `tests/gnnm/test_hf_dataset_batch7_observatory_gates.py` | **PASSED** |

---

## 3. SFT Pipeline Defects Resolved in Release 2.6 Hardening

During Batch 1 & Batch 6 engineering audits of `gajahmada_ai/gnnm/train.py`, `trainer.py`, `dataset_governance.py`, and `streaming_loader.py`, three real cross-stage SFT blockers were discovered and resolved with end-to-end PyTorch regression coverage:

1. **Tokenizer Inheritance Lock (`Bug SFT-1`):** Starting `--stage sft` without an existing SFT checkpoint previously instantiated an untrained 260-token base byte vocabulary instead of inheriting the locked `32,000`-vocab `tokenizer.json` from `--init-from` (`models/bumblecore-300m/pretraining`). Fixed so SFT strictly loads and SHA-256-verifies the pretrained tokenizer.
2. **Cross-Stage Weight Initialization (`Bug SFT-2`):** Using `--resume` across stages failed closed on `dataset_manifest_sha256` mismatch and carried pretraining AdamW momentum/cursor state into SFT. Added `GNNMTrainer.initialize_weights_from_checkpoint()` (`--init-from` / automatic detection from sibling `../pretraining`) to verify pretrained weights via `verify_trusted_checkpoint()` while starting fresh SFT optimizer, cosine LR schedule, and dataset cursor (`global_step = 0`), recording `initialized_from_pretraining` provenance.
3. **Stage-Specific Token Budget (`Bug SFT-3`):** `train.py` previously read `raw_cfg["training"]["target_tokens"]` even during `--stage sft`, causing SFT runs with custom `sft.target_tokens` to inherit the pretraining token budget. Fixed to read `tr_cfg.get("target_tokens")` for the active stage.

---

## 4. External GPU Compute Plan for Full `3,276,800,000`-Token Convergence

| Hardware Tier | Precision | Throughput (Est.) | Wall-Clock for `3.2768B` Tokens (`~6.0e18` FLOPs) | Recommended Role |
| :--- | :---: | :---: | :---: | :--- |
| **1× Tesla T4 (16 GB, Colab Free)** | `fp16 + GradScaler` | `~800` tok/s | Multi-week (session-resumable via `--resume auto`) | Smoke validation, pipeline verification, incremental checkpoints |
| **1× NVIDIA A100 (80 GB) / H100 (80 GB)** | `bf16` | `35,000 – 85,000` tok/s | `~11 – 26` hours | Single-node full `50,000`-step pretraining + SFT |
| **4× / 8× A100 / H100 (DDP / FSDP)** | `bf16` | `140,000 – 550,000` tok/s | `~1.7 – 6.5` hours | Production full-budget pretraining, ablations, & Gate E evaluation |

### Pre-Launch Checklist Before Full GPU Run
1. Populate and approve all 5 domain categories in `knowledge_store/hf_dataset_registry.db` (`status == READY_FOR_TRAINING`).
2. Run `WeightedDatasetMixer` with `configs/bumblecore_dataset_mix.yaml` to materialize the `3,276,800,000`-token mixed corpus and verify zero cross-split leakage against the 15-case Gate E benchmark (`evaluation.py`).
3. Execute `scripts/train_bumblecore_300m_gpu.sh` (or `python -m gajahmada_ai.gnnm.train --stage pretraining --resume auto --save-every 250`) on external CUDA GPUs, followed by `--stage sft --init-from models/bumblecore-300m/pretraining`, Gate A–G verification, and `scripts/release_bumblecore_300m_hf.py`.
