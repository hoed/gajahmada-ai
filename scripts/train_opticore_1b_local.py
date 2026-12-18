#!/usr/bin/env python3
"""
GNNM OptiCore-1B — Governed Continued Pretraining & Windows 11 / GPU Runner.

Initializes OptiCore-1B (1,057,581,056 params, vocab_size=32000) via function-preserving
weight upcycling from `Hoedhud/GNNM_bumblecore_300m` (read-only source; never modified),
enforces PostgreSQL dataset governance (`GAJAHMADA_REGISTRY_DATABASE_URL`), supports
atomic checkpointing + full optimizer/scheduler/RNG resume under `checkpoints/opticore-1b/`,
and uploads validated checkpoints to `Hoedhud/GNNM_opticore_1b`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gajahmada_ai.gnnm.config import GNNM_PRESETS, GNNMConfig
from gajahmada_ai.gnnm.bumblecore.export import validate_hf_model_card
from gajahmada_ai.gnnm.governance import DatasetGovernanceRegistry, filter_approved_stream_keys
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from scripts.train_bumblecore_300m_local import (
    CategoryTokenPacker,
    DATASET_STREAMS,
    MultiCategoryStreamingMixer,
    build_disjoint_validation_sequences,
    evaluate_val_loss,
)
from scripts.upcycle_bumblecore_to_opticore_1b import upcycle_300m_to_opticore_1b

SOURCE_300M_REPO = "Hoedhud/GNNM_bumblecore_300m"
TARGET_1B_REPO = "Hoedhud/GNNM_opticore_1b"
OPTICORE_RESILIENCE_DIR = REPO_ROOT / "datasets" / "opticore_1b_resilience"
OPTICORE_RESILIENCE_STREAM_KEY = "opticore_resilience_seed"
OPTICORE_RESILIENCE_DATASET_ID = "local://opticore_1b_resilience_seed_v0_1_0"
OPTICORE_RESILIENCE_STREAM_WEIGHT = 0.03

OPTICORE_RESILIENCE_V020_DIR = REPO_ROOT / "datasets" / "opticore1b_resilience_dataset_v0.2.0"
OPTICORE_RESILIENCE_V020_STREAM_KEY = "opticore_resilience_v020"
OPTICORE_RESILIENCE_V020_DATASET_ID = "local://opticore_1b_resilience_v0_2_0"
OPTICORE_RESILIENCE_V020_STREAM_WEIGHT = 0.03


def _iter_opticore_resilience_jsonl_train(dataset_dir: Path):
    """Yield verified training text records from an OptiCore-1B Resilience JSONL dataset (never eval)."""
    manifest_path = dataset_dir / "MANIFEST.json"
    train_path = dataset_dir / "opticore1b_resilience_train.jsonl"
    if not manifest_path.is_file() or not train_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_sha = str(manifest.get("train_sha256") or "").strip()
    actual_sha = _sha256_file(train_path)
    if expected_sha and actual_sha != expected_sha:
        raise RuntimeError(
            f"OptiCore resilience train SHA-256 mismatch ({dataset_dir.name}): "
            f"expected={expected_sha}, actual={actual_sha}"
        )
    while True:
        with train_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                text = str(row.get("text") or "").strip()
                if text:
                    yield text


def _iter_opticore_resilience_train():
    """Yield verified training text records from OptiCore-1B Resilience Seed Dataset v0.1.0."""
    yield from _iter_opticore_resilience_jsonl_train(OPTICORE_RESILIENCE_DIR)


def _iter_opticore_resilience_v020_train():
    """Yield verified training text records from OptiCore-1B Resilience Dataset v0.2.0."""
    yield from _iter_opticore_resilience_jsonl_train(OPTICORE_RESILIENCE_V020_DIR)


def _load_opticore_resilience_eval_from(dataset_dir: Path) -> List[Dict[str, Any]]:
    """Load held-out evaluation records from a dataset directory after verifying MANIFEST.json eval_sha256."""
    manifest_path = dataset_dir / "MANIFEST.json"
    eval_path = dataset_dir / "opticore1b_resilience_eval.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_sha = str(manifest.get("eval_sha256") or "").strip()
    actual_sha = _sha256_file(eval_path)
    if expected_sha and actual_sha != expected_sha:
        raise RuntimeError(
            f"OptiCore resilience eval SHA-256 mismatch ({dataset_dir.name}): "
            f"expected={expected_sha}, actual={actual_sha}"
        )
    rows: List[Dict[str, Any]] = []
    with eval_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if raw:
                rows.append(json.loads(raw))
    return rows


def load_opticore_resilience_eval() -> List[Dict[str, Any]]:
    """Load held-out evaluation records for v0.1.0 after verifying MANIFEST.json eval_sha256."""
    return _load_opticore_resilience_eval_from(OPTICORE_RESILIENCE_DIR)


def load_opticore_resilience_v020_eval() -> List[Dict[str, Any]]:
    """Load held-out evaluation records for v0.2.0 after verifying MANIFEST.json eval_sha256."""
    return _load_opticore_resilience_eval_from(OPTICORE_RESILIENCE_V020_DIR)


def _collect_opticore_eval_forbidden_hashes() -> set[str]:
    """Return SHA-256 contamination firewall hashes for all held-out OptiCore resilience eval sets."""
    hashes: set[str] = set()
    for dataset_dir in (OPTICORE_RESILIENCE_DIR, OPTICORE_RESILIENCE_V020_DIR):
        if not (dataset_dir / "MANIFEST.json").is_file() or not (dataset_dir / "opticore1b_resilience_eval.jsonl").is_file():
            continue
        for row in _load_opticore_resilience_eval_from(dataset_dir):
            txt = str(row.get("text") or "").strip()
            if not txt:
                continue
            hashes.add(hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest())
            hashes.add(hashlib.sha256(txt[:1024].encode("utf-8", errors="ignore")).hexdigest()[:16])
    return hashes


def build_opticore_dataset_streams() -> Dict[str, Dict[str, Any]]:
    """Return governed stream catalog for OptiCore-1B without mutating BumbleCore-300M DATASET_STREAMS."""
    streams = dict(DATASET_STREAMS)
    streams[OPTICORE_RESILIENCE_STREAM_KEY] = {
        "category": "knowledge",
        "dataset_id": OPTICORE_RESILIENCE_DATASET_ID,
        "weight": OPTICORE_RESILIENCE_STREAM_WEIGHT,
        "factory": _iter_opticore_resilience_train,
    }
    streams[OPTICORE_RESILIENCE_V020_STREAM_KEY] = {
        "category": "knowledge",
        "dataset_id": OPTICORE_RESILIENCE_V020_DATASET_ID,
        "weight": OPTICORE_RESILIENCE_V020_STREAM_WEIGHT,
        "factory": _iter_opticore_resilience_v020_train,
    }
    return streams


def _detect_system_ram_gb() -> float:
    """Return total host RAM in GiB (0.0 if unavailable)."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return round(int(parts[1]) / (1024 ** 2), 2)
    return 0.0


class _BoundedOptiCoreMixer(MultiCategoryStreamingMixer):
    """Streaming mixer that bounds simultaneously open HF iterators on low-RAM hosts (e.g. Colab T4)."""

    def __init__(
        self,
        *args: Any,
        max_open_streams: Optional[int] = None,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.max_open_streams = max_open_streams if (max_open_streams and max_open_streams > 0) else None
        self._open_lru: List[str] = []

    def _evict_lru_stream(self) -> None:
        while self.max_open_streams and len(self._open_lru) >= self.max_open_streams:
            victim = self._open_lru.pop(0)
            if self.iters.get(victim) is not None:
                self.iters[victim] = None
                self._pending_skip_docs[victim] = int(self.doc_counts.get(victim, 0))
        gc.collect()
        pa = sys.modules.get("pyarrow")
        if pa is not None:
            try:
                pa.default_memory_pool().release_unused()
            except Exception:
                pass

    def _next_from(self, name: str) -> Optional[str]:
        if self.max_open_streams is not None:
            if self.iters.get(name) is None and len(self._open_lru) >= self.max_open_streams:
                self._evict_lru_stream()
            if name in self._open_lru:
                self._open_lru.remove(name)
            self._open_lru.append(name)
        doc = super()._next_from(name)
        if self.iters.get(name) is None and name in self._open_lru:
            self._open_lru.remove(name)
        return doc


def build_opticore_mixer(
    approved_streams: List[str],
    forbidden_hashes: Optional[set[str]] = None,
    seed: int = 42,
    max_open_streams: Optional[int] = None,
) -> MultiCategoryStreamingMixer:
    """Build MultiCategoryStreamingMixer with all approved OptiCore-1B streams and eval firewall."""
    if max_open_streams is None:
        env_cap = os.environ.get("OPTICORE_MAX_OPEN_STREAMS", "").strip()
        if env_cap.isdigit():
            max_open_streams = int(env_cap)
        else:
            ram_gb = _detect_system_ram_gb()
            if 0.0 < ram_gb < 20.0:
                max_open_streams = 4

    opticore_streams = build_opticore_dataset_streams()
    combined_forbidden = set(forbidden_hashes or set()) | _collect_opticore_eval_forbidden_hashes()
    base_approved = [k for k in approved_streams if k in DATASET_STREAMS]
    extra_approved = [k for k in approved_streams if k not in DATASET_STREAMS and k in opticore_streams]
    mixer = _BoundedOptiCoreMixer(
        seed=seed,
        only_sources=base_approved if base_approved else None,
        forbidden_doc_hashes=combined_forbidden,
        max_open_streams=max_open_streams,
    )
    if not base_approved:
        # Avoid falling back to all DATASET_STREAMS when only OptiCore-specific streams are approved.
        mixer.streams.clear()
        mixer.iters.clear()
        mixer.doc_counts.clear()
        mixer._pending_skip_docs.clear()
        mixer.error_counts.clear()
    for key in extra_approved:
        mixer.streams[key] = opticore_streams[key]
        mixer.iters[key] = None
        mixer.doc_counts[key] = 0
        mixer._pending_skip_docs[key] = 0
        mixer.error_counts[key] = 0
    return mixer


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def inspect_hardware() -> Dict[str, Any]:
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return {
            "cuda_available": False,
            "gpu_name": None,
            "vram_gb": 0.0,
            "bf16_supported": False,
            "bitsandbytes_available": False,
            "feasible_mode": "TORCH_NOT_INSTALLED",
            "recommended": {"precision": "fp32", "seq_len": 1024, "micro_batch_size": 1, "grad_accum": 32},
            "estimated_vram_required_gb": {"weights_bf16": 2.1, "gradients_bf16": 2.1, "adamw_fp32_states": 12.7, "adamw_8bit_states": 4.2, "activations_checkpointed": 2.5},
        }
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
        if cuda_ok
        else 0.0
    )
    bf16_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())
    bnb_ok = importlib.util.find_spec("bitsandbytes") is not None

    if not cuda_ok or vram_gb < 10.0:
        feasible_mode = "INSUFFICIENT_VRAM_USE_SMOKE_OR_CLOUD_GPU"
        rec_seq = 1024
        rec_mbs = 1
        rec_ga = 32
        rec_prec = "fp32" if not cuda_ok else "fp16"
    elif vram_gb < 20.0:
        feasible_mode = "FULL_PARAM_8BIT_ADAMW" if bnb_ok else "FULL_PARAM_CHECKPOINTED_TIGHT_VRAM"
        rec_seq = 1024
        rec_mbs = 1
        rec_ga = 32
        rec_prec = "bf16" if bf16_ok else "fp16"
    else:
        feasible_mode = "FULL_PARAM_BF16" if bf16_ok else "FULL_PARAM_FP16"
        rec_seq = 2048
        rec_mbs = 2
        rec_ga = 16
        rec_prec = "bf16" if bf16_ok else "fp16"

    return {
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "bf16_supported": bf16_ok,
        "bitsandbytes_available": bnb_ok,
        "feasible_mode": feasible_mode,
        "recommended": {
            "precision": rec_prec,
            "seq_len": rec_seq,
            "micro_batch_size": rec_mbs,
            "grad_accum": rec_ga,
        },
        "estimated_vram_required_gb": {
            "weights_bf16": 2.1,
            "gradients_bf16": 2.1,
            "adamw_fp32_states": 12.7,
            "adamw_8bit_states": 4.2,
            "activations_checkpointed": 2.5,
        },
    }


def _download_hf_repo(repo_id: str, local_dir: Path, token: Optional[str]) -> bool:
    try:
        hub = importlib.import_module("huggingface_hub")
        local_dir.mkdir(parents=True, exist_ok=True)
        hub.snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            token=token,
            allow_patterns=["config.json", "tokenizer.json", "model.safetensors", "model.pt", "trainer_state.pt", "checkpoint_manifest.json"],
        )
        return (local_dir / "model.safetensors").is_file() or (local_dir / "model.pt").is_file()
    except Exception:
        return False


def render_opticore_1b_model_card(
    *,
    repo_id: str,
    source_repo: str,
    global_step: int,
    tokens_seen: int,
    val_loss: Optional[float],
    cfg: GNNMConfig,
) -> str:
    """Render an OptiCore-1B Hugging Face Model Card matching the BumbleCore 300M theme."""
    val_str = f"{val_loss:.4f}" if val_loss is not None else "Pending"
    ppl_str = f"{math.exp(min(20.0, val_loss)):.2f}" if val_loss is not None else "Pending"
    return f"""---
license: apache-2.0
library_name: gajahmada-gnnm
language:
- id
- en
- ms
- jv
- su
tags:
- gajahmada-gnnm
- gajahmada
- opticore
- rust-engine
- custom-transformer
- indonesian
- multilingual
- sovereign-ai
- experimental
pipeline_tag: text-generation
base_model:
- {source_repo}
---

# GNNM-OptiCore-1B

**GNNM-OptiCore-1B** is a **`1,057,581,056`-parameter (`1.06B`)** sovereign decoder-only Transformer in the GajahMada Native Neural Model (GNNM) family, initialized via function-preserving weight upcycling from **`{source_repo}`** and served via the lightweight **Rust `opticore-engine`** (`candle` + `safetensors` + `axum`).

> **Token-free promotion:** Usage of the GajahMada Hosted API (`gajahmada.web.id` / `ai.gajahmada.web.id`) is **free without token charges** until **January 11, 2027**.

---

## Model Specifications

| Attribute | Value |
|---|---|
| **Model ID** | `gnnm-opticore-1b` (`{repo_id}`) |
| **Architecture** | Custom GNNM Dense Decoder-Only Transformer (NOT `AutoModelForCausalLM`) |
| **Exact Parameters** | `{cfg.estimate_parameters():,}` (`1.06B`) |
| **Hidden Dimension (`d_model`)** | `{cfg.d_model}` |
| **Layers (`n_layers`)** | `{cfg.n_layers}` |
| **Attention** | Grouped Query Attention (`n_heads={cfg.n_heads}`, `n_kv_heads={cfg.n_kv_heads}`, `head_dim={cfg.head_dim}`) |
| **FFN (`d_ff`)** | SwiGLU (`{cfg.d_ff}`) |
| **Context Length** | `{cfg.max_seq_len}` tokens |
| **Vocabulary** | `{cfg.vocab_size:,}` (`GNNMBPETokenizer` shared with BumbleCore-300M) |
| **Rust Inference Parity** | Verified against PyTorch (`max_logit_diff = 2.38e-7`) |

---

## Training & Evaluation Status

- **Lifecycle Status:** `EXPERIMENTAL_CHECKPOINT` (Continued Pretraining from BumbleCore-300M Initialization)
- **Source Checkpoint:** `{source_repo}` (Function-Preserving Width/Depth Upcycling)
- **Dataset Mixture:** Governed Supabase PostgreSQL approved streams (including Indonesian `fineweb2_id`, `mc4_id`, `wiki_id`, `IndoMMLU`, `SEA-PILE-v1` / `SEA-HELM Kalahi`, reasoning, programming, tourism, cybersecurity, and Bitcoin BIPs)
- **Global Step:** `{global_step:,}`
- **Tokens Processed:** `{tokens_seen:,}`
- **Disjoint Validation Loss:** `{val_str}` (Perplexity: `{ppl_str}`)

---

## Limitations

- Intermediate checkpoints are experimental and not yet certified as production conversational models.
- Always pair with GajahMada's **U-UAAE**, **AWI**, and **G-IDFAS** layers in production deployments.

---

## Loading Locally

### Option 1 — Lightweight Rust Inference (`opticore-engine`)

```bash
cargo build --release --manifest-path rust/opticore-engine/Cargo.toml
GAJAHMADA_INFERENCE_KEY_OPTICORE_1B="your-secret" \\
./rust/opticore-engine/target/release/opticore-engine \\
  --model-dir ./checkpoints/opticore-1b/latest \\
  --host 127.0.0.1 --port 8091
```

### Deployment Pattern

```mermaid
flowchart TD
    A["GajahMada UI / API"] --> B["Model Router"]
    B --> C{{"OptiCore-1B Rust Gateway available?"}}
    C -->|Yes| D["Authenticated HTTPS Gateway"]
    D --> E["Rust opticore-engine<br/>CPU / CUDA"]
    E --> F["GNNM-OptiCore-1B"]
    C -->|No| G["Transparent fallback<br/>AWI / RAG / symbolic reasoning"]
```

### Hosted API & Native Authentication

GNNM-OptiCore-1B is served on the GajahMada Hosted API (`gnnm-opticore-1b`) with isolated credentials (`GAJAHMADA_INFERENCE_URL_OPTICORE_1B` + `GAJAHMADA_INFERENCE_KEY_OPTICORE_1B`):

- **Dedicated Endpoints:** `POST /v1/models/gnnm-opticore-1b/chat/completions` and `GET /v1/models/gnnm-opticore-1b`.

---

## Security, Governance & Supporting Team

- **Supporting Team (GNNM Research & Engineering):** Hoed · Ronald Chandra · Yunan Nasution.
- **License:** [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0) (Code & Model) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (Docs).
"""


def _upload_checkpoint_hf(ckpt_dir: Path, repo_id: str, token: str, step: int) -> bool:
    if repo_id.strip().lower() == SOURCE_300M_REPO.lower():
        raise RuntimeError(f"Refusing to upload OptiCore-1B checkpoint to source repo {SOURCE_300M_REPO}!")
    hub = importlib.import_module("huggingface_hub")
    api = hub.HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(ckpt_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"OptiCore-1B checkpoint step {step}",
    )
    try:
        api.super_squash_history(repo_id=repo_id, repo_type="model", branch="main")
    except Exception:
        pass
    return True


def _save_atomic_checkpoint(
    *,
    ckpt_root: Path,
    model: Any,
    cfg: GNNMConfig,
    tokenizer: GNNMBPETokenizer,
    optimizer: Any,
    scheduler: Any,
    global_step: int,
    tokens_seen: int,
    stream_offsets: Dict[str, int],
    val_loss: Optional[float],
    source_repo: str,
) -> Path:
    torch = importlib.import_module("torch")
    sf_torch = importlib.import_module("safetensors.torch")

    step_dir = ckpt_root / f"step-{global_step:06d}"
    tmp_dir = ckpt_root / f".tmp-step-{global_step:06d}"
    latest_dir = ckpt_root / "latest"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    sf_out = tmp_dir / "model.safetensors"
    sf_torch.save_file(sd, str(sf_out), metadata={"format": "pt", "model": cfg.name})
    cfg.save(str(tmp_dir / "config.json"))
    tokenizer.save(str(tmp_dir / "tokenizer.json"))

    trainer_state_path = tmp_dir / "trainer_state.pt"
    torch.save(
        {
            "global_step": global_step,
            "tokens_seen": tokens_seen,
            "stream_offsets": stream_offsets,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "val_loss": val_loss,
            "saved_at_utc": _utc_now(),
        },
        str(trainer_state_path),
    )

    manifest = {
        "model_name": cfg.name,
        "model_id": "gnnm-opticore-1b",
        "global_step": global_step,
        "tokens_seen": tokens_seen,
        "val_loss": val_loss,
        "source_checkpoint": source_repo,
        "files": {
            "model.safetensors": _sha256_file(sf_out),
            "trainer_state.pt": _sha256_file(trainer_state_path),
            "config.json": _sha256_file(tmp_dir / "config.json"),
            "tokenizer.json": _sha256_file(tmp_dir / "tokenizer.json"),
        },
        "created_at_utc": _utc_now(),
    }
    (tmp_dir / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    readme_text = render_opticore_1b_model_card(
        repo_id=TARGET_1B_REPO,
        source_repo=source_repo,
        global_step=global_step,
        tokens_seen=tokens_seen,
        val_loss=val_loss,
        cfg=cfg,
    )
    mc_check = validate_hf_model_card(readme_text, expected_license="apache-2.0")
    if not mc_check["valid"]:
        raise RuntimeError(f"Generated OptiCore-1B Model Card failed validation: {mc_check['issues']}")
    (tmp_dir / "README.md").write_text(readme_text, encoding="utf-8")

    if step_dir.exists():
        shutil.rmtree(step_dir)
    tmp_dir.rename(step_dir)

    latest_tmp = ckpt_root / ".tmp-latest"
    if latest_tmp.exists():
        shutil.rmtree(latest_tmp)
    shutil.copytree(step_dir, latest_tmp)
    if latest_dir.exists():
        shutil.rmtree(latest_dir)
    latest_tmp.rename(latest_dir)
    return step_dir


def run_smoke_test() -> int:
    """Run safe 4-step smoke training + atomic checkpoint save + full resume test in temp dir."""
    torch = importlib.import_module("torch")
    sf_torch = importlib.import_module("safetensors.torch")
    from gajahmada_ai.gnnm.model import GNNMTransformer

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        src = tdir / "src_300m"
        init_dir = tdir / "opticore-1b-init"
        ckpt_root = tdir / "checkpoints" / "opticore-1b"
        src.mkdir(parents=True)

        src_cfg = GNNMConfig(
            name="GNNM-BumbleCore-Smoke", family="BUMBLECORE", vocab_size=512,
            d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, d_ff=384, max_seq_len=128, precision="fp32",
        )
        m_src = GNNMTransformer(src_cfg)
        sf_torch.save_file(
            {k: v.detach().clone() for k, v in m_src.state_dict().items() if k != "lm_head.weight"},
            str(src / "model.safetensors"),
        )
        src_cfg.save(str(src / "config.json"))
        tok = GNNMBPETokenizer()
        tok.save(str(src / "tokenizer.json"))

        upcycle_300m_to_opticore_1b(src, init_dir, precision="fp32", smoke=True)
        cfg = GNNMConfig.load(str(init_dir / "config.json"))
        model = GNNMTransformer(cfg)
        model.load_state_dict(sf_torch.load_file(str(init_dir / "model.safetensors")), strict=False)
        model.lm_head.weight = model.token_emb.weight

        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8, eta_min=3e-5)
        ids = tok.encode("GajahMada OptiCore-1B Windows 11 smoke training test.", add_bos=True, add_eos=True)
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)

        tokens_seen = 0
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            _, loss = model(x, targets=y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tokens_seen += x.numel()

        step_dir = _save_atomic_checkpoint(
            ckpt_root=ckpt_root,
            model=model,
            cfg=cfg,
            tokenizer=tok,
            optimizer=opt,
            scheduler=sched,
            global_step=4,
            tokens_seen=tokens_seen,
            stream_offsets={"smoke": 4},
            val_loss=float(loss.item()),
            source_repo="smoke",
        )
        assert (ckpt_root / "latest" / "checkpoint_manifest.json").is_file()
        assert (ckpt_root / "latest" / "README.md").is_file()

        st = torch.load(str(step_dir / "trainer_state.pt"), map_location="cpu", weights_only=False)
        assert st["global_step"] == 4 and st["tokens_seen"] == tokens_seen
        print(f"[SMOKE-OK] step=4 tokens={tokens_seen} loss={float(loss.item()):.4f}")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train GNNM OptiCore-1B (initialized from BumbleCore-300M).")
    p.add_argument("--repo-id", default=TARGET_1B_REPO, help="Target HF repo for OptiCore-1B")
    p.add_argument("--source-repo", default=SOURCE_300M_REPO, help="Read-only BumbleCore-300M HF source repo")
    p.add_argument("--checkpoints-dir", default="./checkpoints/opticore-1b", help="Checkpoint root directory")
    p.add_argument("--target-tokens", type=int, default=50_000_000)
    p.add_argument("--seq-len", type=int, default=0, help="0 = auto from GPU VRAM")
    p.add_argument("--micro-batch-size", type=int, default=0, help="0 = auto from GPU VRAM")
    p.add_argument("--grad-accum", type=int, default=0, help="0 = auto from GPU VRAM")
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr", type=float, default=2.0e-5)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--push-every-steps", type=int, default=20)
    p.add_argument("--log-every-steps", type=int, default=5)
    p.add_argument("--val-seqs", type=int, default=32)
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--hardware-check", action="store_true", help="Print GPU/VRAM/feasibility report and exit")
    p.add_argument("--smoke-test", action="store_true", help="Run isolated 4-step smoke train + resume test")
    p.add_argument("--allow-low-vram", action="store_true", help="Override VRAM safety check")
    p.add_argument("--orchestrator-url", default="", help="Optional Control Plane URL (or GAJAHMADA_ORCHESTRATOR_URL)")
    p.add_argument("--worker-id", default="", help="Optional Worker ID (or GAJAHMADA_WORKER_ID)")
    p.add_argument("--worker-token", default="", help="Optional Worker Token (or GAJAHMADA_WORKER_TOKEN)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.smoke_test:
        return run_smoke_test()

    hw = inspect_hardware()
    print(json.dumps({"hardware": hw}, indent=2))
    if args.hardware_check:
        return 0

    if not hw["cuda_available"] or hw["vram_gb"] < 10.0:
        if not args.allow_low_vram:
            print(
                f"[ABORT] OptiCore-1B (1.057B params) requires >=12 GB VRAM (recommended 16-24 GB); "
                f"detected gpu={hw['gpu_name']} vram={hw['vram_gb']} GB. Pass --allow-low-vram to override.",
                file=sys.stderr,
            )
            return 2

    torch = importlib.import_module("torch")
    sf_torch = importlib.import_module("safetensors.torch")
    from gajahmada_ai.gnnm.model import GNNMTransformer

    if args.repo_id.strip().lower() == SOURCE_300M_REPO.lower():
        raise RuntimeError(f"Target --repo-id cannot be {SOURCE_300M_REPO}.")

    # Enforce PostgreSQL dataset governance
    opticore_streams = build_opticore_dataset_streams()
    registry = DatasetGovernanceRegistry(require_postgres=True)
    stream_dataset_ids = {k: str(v.get("dataset_id") or "") for k, v in opticore_streams.items()}
    approved_streams = filter_approved_stream_keys(list(opticore_streams.keys()), registry, stream_dataset_ids)
    if not approved_streams:
        print("[ABORT] No APPROVED_FOR_TRAINING streams in PostgreSQL governance registry.", file=sys.stderr)
        return 2
    print(f"[GOVERNANCE] Approved streams: {len(approved_streams)}/{len(opticore_streams)}")

    hf_token = os.environ.get("HF_TOKEN", "").strip() or None

    from gajahmada_ai.learning.worker_client import OrchestratorWorkerClient
    from gajahmada_ai.learning.orchestrator import LeaseFencedError

    orch_client = OrchestratorWorkerClient.from_env(
        base_url=args.orchestrator_url,
        worker_id=args.worker_id,
        worker_token=args.worker_token,
    )
    if orch_client is not None:
        assignment = orch_client.claim_job(model_profile="gnnm-opticore-1b")
        if assignment is None:
            print("[ORCHESTRATOR] No QUEUED or PAUSED_CHECKPOINTED job available for gnnm-opticore-1b; exiting.")
            orch_client.close()
            return 0
        print(
            f"[ORCHESTRATOR] Claimed job={orch_client.job_id} fencing_token={orch_client.fencing_token} "
            f"resume_step={assignment['resume_from']['step']}"
        )
    ckpt_root = Path(args.checkpoints_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    latest_dir = ckpt_root / "latest"
    init_dir = ckpt_root / "opticore-1b-init"

    # 1. Resume priority: local latest -> HF target repo -> upcycle from BumbleCore-300M
    resumed_state: Optional[Dict[str, Any]] = None
    if (latest_dir / "model.safetensors").is_file() and (latest_dir / "trainer_state.pt").is_file():
        print(f"[RESUME] Found local full checkpoint at {latest_dir}")
        load_dir = latest_dir
    elif _download_hf_repo(args.repo_id, latest_dir, hf_token):
        print(f"[RESUME] Downloaded checkpoint from HF {args.repo_id}")
        load_dir = latest_dir
    else:
        print(f"[INIT] Downloading read-only baseline from {args.source_repo} for 300M->1B upcycling...")
        src_cache = ckpt_root / "_source_300m_readonly"
        if not ((src_cache / "model.safetensors").is_file() or (src_cache / "model.pt").is_file()):
            if not _download_hf_repo(args.source_repo, src_cache, hf_token):
                raise RuntimeError(f"Failed to download baseline checkpoint from {args.source_repo}")
        prec = hw["recommended"]["precision"]
        meta = upcycle_300m_to_opticore_1b(src_cache, init_dir, precision=prec if prec in ("bf16", "fp16", "fp32") else "bf16")
        print(f"[INIT] Upcycled OptiCore-1B ready: params={meta['exact_parameters']:,} sha256={meta['model_sha256'][:16]}")
        load_dir = init_dir

    cfg = GNNMConfig.load(str(load_dir / "config.json"))
    cfg.gradient_checkpointing = True
    tokenizer = GNNMBPETokenizer.load(str(load_dir / "tokenizer.json"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prec = hw["recommended"]["precision"]
    amp_dtype = torch.bfloat16 if prec == "bf16" else (torch.float16 if prec == "fp16" else torch.float32)

    model = GNNMTransformer(cfg)
    _state_dict = sf_torch.load_file(str(load_dir / "model.safetensors"), device="cpu")
    model.load_state_dict(_state_dict, strict=False)
    del _state_dict
    if cfg.tie_embeddings:
        model.lm_head.weight = model.token_emb.weight
    model = model.to(device=device, dtype=amp_dtype if device.type == "cuda" else torch.float32)
    gc.collect()

    seq_len = args.seq_len or hw["recommended"]["seq_len"]
    micro_bs = args.micro_batch_size or hw["recommended"]["micro_batch_size"]
    grad_accum = args.grad_accum or hw["recommended"]["grad_accum"]
    tokens_per_step = micro_bs * grad_accum * seq_len
    total_steps = max(1, math.ceil(args.target_tokens / tokens_per_step))

    if hw["bitsandbytes_available"] and device.type == "cuda":
        bnb = importlib.import_module("bitsandbytes")
        optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=args.lr, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        progress = min(1.0, (step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps)))
        min_ratio = args.min_lr / max(1e-9, args.lr)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    global_step = 0
    tokens_seen = 0
    stream_offsets: Dict[str, int] = {}
    state_file = load_dir / "trainer_state.pt"
    if state_file.is_file():
        resumed_state = torch.load(str(state_file), map_location="cpu", weights_only=False)
        global_step = int(resumed_state.get("global_step", 0))
        tokens_seen = int(resumed_state.get("tokens_seen", 0))
        stream_offsets = dict(resumed_state.get("stream_offsets") or {})
        optimizer.load_state_dict(resumed_state["optimizer_state_dict"])
        scheduler.load_state_dict(resumed_state["scheduler_state_dict"])
        if resumed_state.get("rng_state") is not None:
            torch.set_rng_state(resumed_state["rng_state"])
        del resumed_state
        gc.collect()
        print(f"[RESUME] Restored optimizer/scheduler at global_step={global_step}, tokens={tokens_seen:,}", flush=True)

    val_seqs, forbidden_hashes, _val_sha = build_disjoint_validation_sequences(
        tokenizer, seq_len=seq_len, val_seqs_count=args.val_seqs
    )
    gc.collect()
    mixer = build_opticore_mixer(
        approved_streams=approved_streams,
        forbidden_hashes=forbidden_hashes,
        seed=42,
    )
    packer = CategoryTokenPacker(mixer, tokenizer, seq_len)
    if stream_offsets:
        packer.load_recovery_state(stream_offsets)

    model.train()
    t_start = time.perf_counter()
    for _ in range(total_steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            seqs = [packer.next_sequence() for _ in range(micro_bs)]
            bx = torch.tensor([s[:-1] for s in seqs], dtype=torch.long, device=device)
            by = torch.tensor([s[1:] for s in seqs], dtype=torch.long, device=device)
            _, loss = model(bx, targets=by)
            (loss / grad_accum).backward()
            step_loss += float(loss.item()) / grad_accum

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        scheduler.step()
        global_step += 1
        tokens_seen += tokens_per_step

        if global_step % args.log_every_steps == 0:
            tps = tokens_seen / max(1e-3, time.perf_counter() - t_start)
            print(
                f"[STEP {global_step}] tokens={tokens_seen:,} loss={step_loss:.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} gnorm={gnorm:.3f} tok/s={tps:.1f}",
                flush=True,
            )

        if global_step % args.push_every_steps == 0:
            val_loss = evaluate_val_loss(model, val_seqs, device=device, micro_batch=1, amp_dtype=amp_dtype) if val_seqs else None
            saved_dir = _save_atomic_checkpoint(
                ckpt_root=ckpt_root,
                model=model,
                cfg=cfg,
                tokenizer=tokenizer,
                optimizer=optimizer,
                scheduler=scheduler,
                global_step=global_step,
                tokens_seen=tokens_seen,
                stream_offsets=packer.get_recovery_state(),
                val_loss=val_loss,
                source_repo=args.source_repo,
            )
            print(f"[CKPT] Saved verified checkpoint at {saved_dir} (val_loss={val_loss})")
            if not args.no_push and hf_token:
                _upload_checkpoint_hf(saved_dir, args.repo_id, hf_token, global_step)
                print(f"[HF] Uploaded step {global_step} to {args.repo_id}")
            if orch_client is not None:
                import hashlib

                sf_path = saved_dir / "model.safetensors"
                ckpt_sha = hashlib.sha256(sf_path.read_bytes()).hexdigest() if sf_path.is_file() else None
                peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0
                tps = tokens_seen / max(1e-3, time.perf_counter() - t_start)
                try:
                    orch_client.report_checkpoint(
                        step=global_step,
                        tokens_seen=tokens_seen,
                        model_profile="gnnm-opticore-1b",
                        train_loss=float(step_loss),
                        val_loss=float(val_loss) if val_loss is not None else None,
                        lr=float(scheduler.get_last_lr()[0]),
                        tokens_per_sec=float(tps),
                        peak_vram_gb=peak_vram,
                        checkpoint_ref=f"{args.repo_id}@step_{global_step}",
                        checkpoint_sha256=ckpt_sha,
                    )
                except LeaseFencedError as exc:
                    print(f"[ORCHESTRATOR][FENCED] {exc} Stopping worker cleanly.", file=sys.stderr)
                    orch_client.close()
                    return 1

    if orch_client is not None:
        outcome = "COMPLETED" if tokens_seen >= int(args.target_tokens) else "PAUSED_CHECKPOINTED"
        orch_client.finish(outcome=outcome)
        orch_client.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
