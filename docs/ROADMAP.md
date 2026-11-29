# GajahMada AI — Engineering Roadmap (`docs/ROADMAP.md`)

This document tracks **implemented capabilities** versus **ongoing and future work** so contributors and reviewers have an accurate picture of project maturity.

---

## 1. Implemented & Tested Today (`v2.6.0`)

| Area | Implemented Scope | Current Maturity |
| :--- | :--- | :---: |
| **Core Control Plane & Security** | FastAPI v1/v2 + Observatory routes, `AuthManager` RBAC, 9-scope `AccessContext` memory isolation, DNS/IPv6-aware SSRF & redirect protection, sliding-window rate limiter, Ed25519 `NodeIdentity`, & local signed event ledger. | **Operational** |
| **Hybrid Retrieval & Memory** | SQLite WAL document chunk ingestion, `SourceRegistry` SHA-256 lineage, BM25 + optional local `faiss-cpu` (`FaissLocalProvider`) / pure-Python fallback, 252 offline reference facts, & 5-tier SQLite memory. | **Operational** |
| **GNNM Transformer & Small CPU Checkpoints** | Custom PyTorch Decoder-Only Transformer (`RMSNorm + RoPE + GQA + SwiGLU`), heap-indexed Byte-Level BPE (`GNNMBPETokenizer`), & local CPU reference runs (`GNNM-01-Tiny` 918K, `GNNM-01-12M` 11.24M). | **Operational (Research Scale)** |
| **HF Dataset Governance & Mixer** | 13-module `gajahmada_ai/gnnm/data/huggingface/` pipeline: Hub inspection, HTTP `Range` streaming, 6-tier license validation, 9-state SQLite WAL registry, quality/SimHash dedup, BPE token counter, & weighted mixer (`configs/bumblecore_dataset_mix.yaml`). | **Operational** |
| **BumbleCore 300M Training & Export Pipeline** | `303,350,784`-parameter config, bounded-memory streaming pretraining + 4-format SFT (`--init-from`), periodic checkpointing, 7-dim exact resume, Safetensors parity export, & Colab GPU workflow. Initial 60-step (`3.93M`-token, `val_loss = 8.79296`) checkpoint published at [`Hoedhud/GNNM_bumblecore_300m`](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m). | **Experimental (Early Training)** |
| **GIP/2.0 Peer Messaging** | Ed25519-signed point-to-point HTTPS envelopes with SQLite WAL nonce replay protection, explicit peer trust states (`PENDING` → `TRUSTED` / `REVOKED`), and multi-attestation knowledge promotion. | **Prototype (HTTPS Transport)** |

---

## 2. In Progress & Future Milestones (Not Yet Completed)

1. **Full-Budget `GNNM-BumbleCore-300M` Convergence (External GPU Compute):**
   - Scale curated 5-domain Hugging Face corpora (`Indonesian`, `Multilingual`, `Reasoning`, `Knowledge`, `Programming`) and run multi-GPU (`A100` / `H100`) pretraining from the initial 50-step checkpoint toward the `3,276,800,000`-token budget, followed by full SFT and held-out benchmark evaluation.
2. **Quantized Local CPU Serving (`ONNX` / `GGUF`):**
   - Add turnkey quantized export and automatic single-command download of converged `BumbleCore` weights so local installations have out-of-the-box neural generation without manual checkpoint staging.
3. **Larger Model Families (`OPTICORE` / `TITANFORGE`):**
   - Currently implemented **solely as analytical parameter and VRAM/FLOPs estimators** (`gajahmada_ai/gnnm/resource_estimator.py`). Actual multi-billion-parameter training requires dedicated multi-node GPU clusters and is not scheduled until `BumbleCore 300M` reaches full convergence.
4. **WAN Peer Transport & Replicated Consensus:**
   - Replace point-to-point HTTPS peer calls with NAT-traversing `libp2p` transport and established BFT state replication if multi-operator federation moves beyond single-cluster deployments.
