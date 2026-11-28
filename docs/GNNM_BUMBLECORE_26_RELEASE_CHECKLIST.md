# GajahMada GNNM BumbleCore 300M — Release 2.6 Remediation & Hardening Checklist

- [x] **1. Full pretraining rejects seed-only data** (`DATASET_GOVERNANCE_FAILED` when `--dataset` missing/unapproved).
- [x] **2. Full SFT rejects seed-only data** (`validate_sft_dataset` enforces external dataset, manifest, approved license, & minimum examples).
- [x] **3. Hardened dataset manifest verification** (schema fields, `manifest_checksum`, path-traversal & symlink escape protection, mandatory live `split_hashes`, `TOKEN_COUNT_MISMATCH`, `DOCUMENT_ID_COLLISION`).
- [x] **4. Zero split leakage & true streaming engine** (`BoundedStreamingPreprocessor` + `StreamingPretrainDataset` / `StreamingSFTDataset` verified live on `404.7 MB` Wikipedia ID+EN `CC-BY-SA-4.0` corpus with `ram_delta_mb = 797.36`).
- [x] **5. Exact zero-overshoot token budget** (tail-padding + `-100` target masking ensures `tokens_consumed == target_tokens`; validation tokens excluded; silent budget mutation rejected on resume).
- [x] **6. Config consistency** (`2 × 16 × 2048 × 50,000 = 3,276,800,000` tokens in `configs/bumblecore_300m.yaml`, dynamically verified by Gate B).
- [x] **7. Fast heap-indexed BPE & tokenizer lock before model instantiation** (`32,000` vocab trained in `77.7s` in pure Python; config rebuilt & validated against locked vocab + `tokenizer_sha256`).
- [x] **8. SFT learning rate respects YAML (`5e-5`)** (no hidden override).
- [x] **9. 7-dimension exact training resume & periodic auto-checkpointing** (`--save-every` + `EXACT_STATE_RESTORED` verified live across Colab GPU sessions from `step 20 → 50`).
- [x] **10. Checkpoint Trust Layer** (PyTorch `weights_only=True` tensor/shape/dtype/param-count/NaN-Inf inspection + live source SHA-256 provenance + Ed25519 manifest signing).
- [x] **11. Independent 15-case bilingual benchmark suite** (`functional`/`capability`/`safety`, strict objective `token_f1 >= 0.45` without keyword fallback, `benchmark_dataset_sha256`, `BENCHMARK_LEAKAGE_DETECTED`, & output stability).
- [x] **12. Hardened HF export, Safetensors parity & live Hugging Face release** (`max_logit_diff = 0.0` verified on `303,350,784` params and published at [Hoedhud/GNNM_bumblecore_300m](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m)).
- [x] **13. Zero-hardcoded Evidence-Based Release Gates A–G** (computed dynamically; fresh Git/Vercel checkouts without local 300M binaries honestly report `PRETRAINING_STATUS = NOT_STARTED`).
- [x] **14. Brain Observatory & Vercel Free compliance** (`/api/v2/platform/bumblecore` exposes honest `actual_telemetry`, `brain.js` renders live values with zero fabricated progress, `requirements.txt` free of torch/CUDA/FAISS).
