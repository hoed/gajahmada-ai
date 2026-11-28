# GajahMada GNNM BumbleCore 300M — Training, Auto-Resume & Hugging Face Release Guide (Release 2.6)

All commands below match the actual repository modules and have been verified end-to-end on both CPU (`--smoke`) and Tesla T4 GPU (`303,350,784` exact trainable parameters, published at **[Hoedhud/GNNM_bumblecore_300m](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m)**).

## 1. Environment Setup (Local PyTorch in `.venv312`)
```bash
uv venv --python 3.12 .venv312
uv pip install --python .venv312/bin/python -r requirements.txt
uv pip install --python .venv312/bin/python torch --index-url https://download.pytorch.org/whl/cpu
```
*(For NVIDIA GPU hosts, install CUDA PyTorch via `/whl/cu124` plus `safetensors` and `huggingface_hub`.)*

## 2. Resource Preflight (Does NOT Launch Training)
```bash
.venv312/bin/python -m gajahmada_ai.gnnm.train \
  --config configs/bumblecore_300m.yaml \
  --stage pretraining \
  --preflight
```

## 3. CPU Smoke Validation (Pretraining, Exact Resume & SFT)
Built-in seed corpus is permitted **strictly** when `--smoke` is set:
```bash
# Smoke Pretraining
.venv312/bin/python -m gajahmada_ai.gnnm.train \
  --config configs/bumblecore_300m.yaml \
  --stage pretraining --smoke --steps 4

# Exact Resume Smoke Pretraining (restores weights, optimizer, scheduler, cursor, tokens, RNGs)
.venv312/bin/python -m gajahmada_ai.gnnm.train \
  --config configs/bumblecore_300m.yaml \
  --stage pretraining --smoke --resume auto --steps 2

# Separate Multi-Turn SFT Stage (uses configured YAML sft.lr = 5e-5)
.venv312/bin/python -m gajahmada_ai.gnnm.train \
  --config configs/bumblecore_300m.yaml \
  --stage sft --smoke --steps 4
```

## 4. Full 300M GPU Pretraining & SFT (Colab T4/L4/A100 · RunPod · Dedicated GPU ≥ 15–24 GB VRAM)
Requires a validated dataset directory containing `dataset_manifest.json` (`approval_status == "approved"`, approved license, verified `split_hashes`, zero cross-split leakage). `GNNMTrainer` automatically falls back from `bf16` to `fp16 + GradScaler` when a GPU lacks native BF16 support, streams JSONL line-by-line via `StreamingPretrainDataset`, enforces zero-overshoot `target_tokens` (`3,276,800,000`), and flushes verified checkpoints periodically (`--save-every`).

### 4A. Prepare & Verify Dataset Manifest (Bounded-Memory SQLite WAL Streaming)
```bash
python3 scripts/prepare_bumblecore_dataset.py \
  --input /workspace/data/raw_id_en.jsonl \
  --output-dir /workspace/data/pretrain_v1 \
  --dataset-id bumblecore-id-en-v1 \
  --source-name wikimedia-id-en \
  --license CC-BY-SA-4.0 \
  --approval-status approved
```

### 4B. End-to-End Cloud GPU Runner (Preflight → Pretraining → Optional SFT → HF Dry-Run)
```bash
PRETRAIN_DATASET_DIR=/workspace/data/pretrain_v1 \
SFT_DATASET_DIR=/workspace/data/sft_v1 \
HF_REPO_ID=Hoedhud/GNNM_bumblecore_300m \
bash scripts/train_bumblecore_300m_gpu.sh
```

### 4C. Google Colab GPU Notebook (Google Drive Persistence + Incremental `--resume auto`)
Open [notebooks/train_bumblecore_300m_colab.ipynb](file:///home/hoed/gajahmada/notebooks/train_bumblecore_300m_colab.ipynb) in Google Colab (`Runtime → Change runtime type → GPU`). The notebook curates Wikipedia ID+EN (`CC-BY-SA-4.0`) on local `/content` SSD, persists checkpoints to Google Drive every 5 steps (`--save-every 5`), resumes seamlessly across sessions (`EXACT_STATE_RESTORED`), verifies Safetensors parity, and publishes to `Hoedhud/GNNM_bumblecore_300m`.

## 5. Fail-Closed Hugging Face Verification & Release CLI
```bash
# 1. Dry-run (Checkpoint Trust + inference export + Safetensors parity + Model Card audit — NO upload)
python3 scripts/release_bumblecore_300m_hf.py \
  --checkpoint-dir ./models/bumblecore-300m/pretraining \
  --stage pretraining \
  --export-dir ./models/bumblecore-300m-export \
  --repo-id Hoedhud/GNNM_bumblecore_300m

# 2. Live Upload (requires HF_TOKEN and explicit --confirm-upload)
HF_TOKEN=hf_xxx python3 scripts/release_bumblecore_300m_hf.py \
  --checkpoint-dir ./models/bumblecore-300m/pretraining \
  --stage pretraining \
  --export-dir ./models/bumblecore-300m-export \
  --repo-id Hoedhud/GNNM_bumblecore_300m \
  --confirm-upload --public
```
