"""
GajahMada GNNM BumbleCore — Checkpoint Export, Parity Verification & Hugging Face Prep (Batch 8 Hardened).

- Keeps lightweight public inference artifacts separate from resumable `trainer_state.pt`.
- Supports `safetensors` export when installed + native `model.pt` (`custom_gnnm_native`).
- Never falsely labels custom GNNM checkpoints as Hugging Face `transformers`-compatible.
- Never labels untrained, random-init, or smoke checkpoints as pretrained production models.
- Validates config/tokenizer/generation_config consistency, tensor finiteness, Model Card schema,
  and strict export/import parity (tensor names, shapes, dtypes, numerical values, deterministic logits).
- Enforces recursive safety scan & allowlist manifest; NEVER uploads automatically.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import hashlib
import importlib
import json
import os
import re
import shutil
from typing import Any, Dict, List, Optional

from gajahmada_ai.gnnm.config import GNNMConfig
from gajahmada_ai.gnnm.model import GNNMTransformer, HAS_TORCH, torch
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer


def _torch_load_cpu_mmap(path: str) -> Any:
    assert torch is not None
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except (TypeError, RuntimeError):
        return torch.load(path, map_location="cpu", weights_only=True)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_safetensors() -> bool:
    try:
        importlib.import_module("safetensors.torch")
        return True
    except Exception:
        return False


def classify_training_status(training_metadata: Optional[Dict[str, Any]]) -> str:
    """Classify checkpoint training status honestly — never claims pretrained without proof."""
    if not training_metadata or not isinstance(training_metadata, dict):
        return "UNTRAINED_OR_RANDOM_INIT"
    if training_metadata.get("smoke_mode") is True:
        return "SMOKE_TEST_ONLY"
    steps = int(training_metadata.get("actual_steps") or 0)
    tokens = int(training_metadata.get("actual_tokens_processed") or 0)
    if steps <= 0 or tokens <= 0:
        return "UNTRAINED_OR_RANDOM_INIT"
    return "TRAINED_WITH_PROVENANCE"


TARGET_PRETRAINING_TOKENS = 3_276_800_000


def generate_hf_model_card_charts(
    cfg: GNNMConfig,
    *,
    training_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, bytes]:
    """Generate clean dark-themed SVG charts for Hugging Face Model Card visualization."""
    params = cfg.estimate_parameters()
    meta = training_metadata or {}
    toks = int(meta.get("actual_tokens_processed") or 0)
    gstep = int(meta.get("global_step") or meta.get("actual_steps") or 0)
    stage = str(meta.get("stage") or "pretraining").upper()
    val_m = meta.get("validation_metrics") or {}
    val_loss = val_m.get("val_loss", meta.get("val_loss"))
    val_loss_str = f"{float(val_loss):.5f}" if val_loss is not None else "N/A"
    pct = min(100.0, (toks / TARGET_PRETRAINING_TOKENS) * 100.0) if toks > 0 else 0.0
    bar_w = max(8.0, round(660.0 * (pct / 100.0), 1)) if toks > 0 else 0.0

    progress_svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="760" height="210" viewBox="0 0 760 210">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#07111a"/>
      <stop offset="100%" stop-color="#0b1d2e"/>
    </linearGradient>
    <linearGradient id="bar" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#06b6d4"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
  </defs>
  <rect width="760" height="210" rx="14" fill="url(#bg)" stroke="#1e3a5f" stroke-width="1.5"/>
  <text x="28" y="34" fill="#e0f7ff" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="16" font-weight="700">GNNM-BumbleCore-300M — Live Training Checkpoint Progress</text>
  <text x="28" y="56" fill="#94a3b8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="12">Stage: {stage} · Auto-synced from checkpoint provenance</text>

  <rect x="28" y="76" width="162" height="58" rx="8" fill="#0f2438" stroke="#1e4976"/>
  <text x="40" y="96" fill="#7dd3fc" font-family="sans-serif" font-size="11">TOKENS PROCESSED</text>
  <text x="40" y="120" fill="#ffffff" font-family="ui-monospace,monospace" font-size="16" font-weight="700">{toks:,}</text>

  <rect x="206" y="76" width="162" height="58" rx="8" fill="#0f2438" stroke="#1e4976"/>
  <text x="218" y="96" fill="#7dd3fc" font-family="sans-serif" font-size="11">TARGET BUDGET</text>
  <text x="218" y="120" fill="#ffffff" font-family="ui-monospace,monospace" font-size="16" font-weight="700">3,276,800,000</text>

  <rect x="384" y="76" width="162" height="58" rx="8" fill="#0f2438" stroke="#1e4976"/>
  <text x="396" y="96" fill="#7dd3fc" font-family="sans-serif" font-size="11">GLOBAL STEP</text>
  <text x="396" y="120" fill="#ffffff" font-family="ui-monospace,monospace" font-size="16" font-weight="700">{gstep:,}</text>

  <rect x="562" y="76" width="170" height="58" rx="8" fill="#0f2438" stroke="#1e4976"/>
  <text x="574" y="96" fill="#7dd3fc" font-family="sans-serif" font-size="11">VALIDATION LOSS</text>
  <text x="574" y="120" fill="#6ee7b7" font-family="ui-monospace,monospace" font-size="16" font-weight="700">{val_loss_str}</text>

  <text x="28" y="158" fill="#cbd5e1" font-family="ui-monospace,monospace" font-size="12">Target Token Budget Completion: {pct:.2f}% ({toks:,} / 3,276,800,000)</text>
  <rect x="28" y="168" width="660" height="18" rx="9" fill="#0f172a" stroke="#334155"/>
  <rect x="28" y="168" width="{bar_w}" height="18" rx="9" fill="url(#bar)"/>
  <text x="698" y="182" fill="#38bdf8" font-family="ui-monospace,monospace" font-size="12" font-weight="700">{pct:.2f}%</text>
</svg>
"""

    corpus_svg = """<svg xmlns="http://www.w3.org/2000/svg" width="760" height="252" viewBox="0 0 760 252">
  <rect width="760" height="252" rx="14" fill="#07111a" stroke="#1e3a5f" stroke-width="1.5"/>
  <text x="28" y="34" fill="#e0f7ff" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="15" font-weight="700">Configured raw weights (normalized only across eligible streams)</text>

  <text x="28" y="70" fill="#e2e8f0" font-family="sans-serif" font-size="12">Indonesian</text>
  <rect x="270" y="56" width="420" height="16" rx="4" fill="#0f172a"/>
  <rect x="270" y="56" width="110" height="16" rx="4" fill="#06b6d4"/>
  <text x="386" y="69" fill="#67e8f9" font-family="ui-monospace,monospace" font-size="11" font-weight="700">26.2%</text>

  <text x="28" y="99" fill="#e2e8f0" font-family="sans-serif" font-size="12">Multilingual</text>
  <rect x="270" y="85" width="420" height="16" rx="4" fill="#0f172a"/>
  <rect x="270" y="85" width="52" height="16" rx="4" fill="#38bdf8"/>
  <text x="328" y="98" fill="#7dd3fc" font-family="ui-monospace,monospace" font-size="11" font-weight="700">12.3%</text>

  <text x="28" y="128" fill="#e2e8f0" font-family="sans-serif" font-size="12">Reasoning</text>
  <rect x="270" y="114" width="420" height="16" rx="4" fill="#0f172a"/>
  <rect x="270" y="114" width="42" height="16" rx="4" fill="#818cf8"/>
  <text x="318" y="127" fill="#a5b4fc" font-family="ui-monospace,monospace" font-size="11" font-weight="700">10.0%</text>

  <text x="28" y="157" fill="#e2e8f0" font-family="sans-serif" font-size="12">Knowledge</text>
  <rect x="270" y="143" width="420" height="16" rx="4" fill="#0f172a"/>
  <rect x="270" y="143" width="152" height="16" rx="4" fill="#10b981"/>
  <text x="428" y="156" fill="#6ee7b7" font-family="ui-monospace,monospace" font-size="11" font-weight="700">36.2%</text>

  <text x="28" y="186" fill="#e2e8f0" font-family="sans-serif" font-size="12">Programming</text>
  <rect x="270" y="172" width="420" height="16" rx="4" fill="#0f172a"/>
  <rect x="270" y="172" width="32" height="16" rx="4" fill="#f59e0b"/>
  <text x="308" y="185" fill="#fcd34d" font-family="ui-monospace,monospace" font-size="11" font-weight="700">7.7%</text>

  <text x="28" y="215" fill="#e2e8f0" font-family="sans-serif" font-size="12">Tourism</text>
  <rect x="270" y="201" width="420" height="16" rx="4" fill="#0f172a"/>
  <rect x="270" y="201" width="32" height="16" rx="4" fill="#e879f9"/>
  <text x="308" y="214" fill="#f0abfc" font-family="ui-monospace,monospace" font-size="11" font-weight="700">7.7%</text>
</svg>
"""

    assets: Dict[str, bytes] = {
        "assets/training_progress.svg": progress_svg.encode("utf-8"),
        "assets/corpus_mix_chart.svg": corpus_svg.encode("utf-8"),
    }
    landscape_src = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "docs", "assets", "bumblecore_300m_llm_landscape.jpg")
    )
    if os.path.isfile(landscape_src):
        with open(landscape_src, "rb") as lf:
            assets["assets/bumblecore_300m_llm_landscape.jpg"] = lf.read()
    return assets


def generate_hf_model_card(
    cfg: GNNMConfig,
    repo_id: str = "Hoedhud/GNNM_bumblecore_300m",
    training_metadata: Optional[Dict[str, Any]] = None,
    benchmark_report: Optional[Dict[str, Any]] = None,
    include_chart_images: bool = True,
) -> str:
    """Generate the Release 2.9.1 Hugging Face README.md model card with live checkpoint provenance, charts, and diagrams."""
    params = cfg.estimate_parameters()
    training_status = classify_training_status(training_metadata)

    if training_status == "TRAINED_WITH_PROVENANCE" and training_metadata:
        stage_lbl = str(training_metadata.get("stage", "pretraining"))
        actual_steps = int(training_metadata.get("actual_steps") or 0)
        global_step = int(training_metadata.get("global_step") or actual_steps)
        toks = int(training_metadata.get("actual_tokens_processed") or 0)
        pct = min(100.0, (toks / TARGET_PRETRAINING_TOKENS) * 100.0)
        val_m = training_metadata.get("validation_metrics") or {}
        val_loss = val_m.get("val_loss", training_metadata.get("val_loss"))
        val_str = f"`{float(val_loss):.5f}`" if val_loss is not None else "N/A"
        ckpt_sha = str(training_metadata.get("source_checkpoint_sha256") or "N/A")
        synced_at = str(training_metadata.get("exported_at") or "N/A")
        rec_meta = training_metadata.get("latest_recovery_checkpoint") or {}
        rec_step = int(rec_meta.get("global_step") or 0) if isinstance(rec_meta, dict) else 0
        rec_row = ""
        rec_note = ""
        if rec_step > global_step:
            rec_toks = int(rec_meta.get("actual_tokens_processed") or 0)
            rec_pct = min(100.0, (rec_toks / TARGET_PRETRAINING_TOKENS) * 100.0)
            rec_vl = rec_meta.get("val_loss")
            rec_vl_str = f"`{float(rec_vl):.5f}`" if rec_vl is not None else "N/A"
            rec_row = (
                f"\n| Latest recovery checkpoint (`{repo_id}-recovery`) | "
                f"Step `{rec_step:,}` · `{rec_toks:,}` tokens (`{rec_pct:.2f}%`) · val_loss {rec_vl_str} |"
            )
            rec_note = (
                f" *(Latest verified training recovery snapshot: step `{rec_step:,}`, "
                f"`{rec_toks:,}` tokens, val_loss {rec_vl_str}; promotes to public inference weights on next GPU export.)*"
            )
        train_summary = (
            f"Status: `{training_status}` | Stage: `{stage_lbl}` | "
            f"Global step: `{global_step:,}` (last session steps: `{actual_steps:,}`) | "
            f"Tokens processed: `{toks:,}` / `3,276,800,000` (`{pct:.2f}%`) | Validation loss: {val_str}.{rec_note}"
        )
        provenance_table = f"""| Metric | Published value |
| :--- | :--- |
| Training stage | `{stage_lbl}` |
| Global step | `{global_step:,}` |
| Last session steps | `{actual_steps:,}` |
| Tokens processed | `{toks:,}` |
| Target token budget | `3,276,800,000` |
| Approximate target-budget progress | `{pct:.2f}%` |
| Validation loss | {val_str} |
| Checkpoint SHA-256 | `{ckpt_sha}` |
| Last provenance sync | `{synced_at}` |{rec_row}
| Production benchmark | Not attached / not established |"""
    elif training_status == "SMOKE_TEST_ONLY" and training_metadata:
        toks = int(training_metadata.get("actual_tokens_processed") or 0)
        actual_steps = int(training_metadata.get("actual_steps") or 0)
        train_summary = (
            f"Status: `{training_status}` (NOT a production pretrained model) | "
            f"Smoke steps: `{actual_steps}`, Smoke tokens: `{toks}`."
        )
        provenance_table = f"| Status | `{training_status}` (smoke test only, `{toks}` tokens) |"
    else:
        train_summary = (
            f"Status: `{training_status}` — architecture/untrained weights only; "
            "NOT pretrained on production data."
        )
        provenance_table = f"| Status | `{training_status}` (architecture/untrained weights only; NOT pretrained) |"

    eval_summary = (
        f"Overall local held-out score: `{benchmark_report.get('overall_score')}` "
        f"({benchmark_report.get('actual_sample_count')} samples, `{benchmark_report.get('benchmark_version')}`)."
        if benchmark_report
        else "No production benchmark results attached yet."
    )

    landscape_src = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "docs", "assets", "bumblecore_300m_llm_landscape.jpg")
    )
    landscape_block = (
        "\n![GNNM-BumbleCore-300M in the Global LLM Landscape](assets/bumblecore_300m_llm_landscape.jpg)\n"
        if include_chart_images and os.path.isfile(landscape_src)
        else ""
    )
    charts_block = (
        "\n![Live Training Checkpoint Progress](assets/training_progress.svg)\n"
        if include_chart_images
        else ""
    )
    corpus_chart_block = (
        "\n![Target Pretraining Corpus Mix](assets/corpus_mix_chart.svg)\n"
        if include_chart_images
        else ""
    )
    training_datasets = (training_metadata or {}).get("training_datasets") or []
    dataset_section = ""
    dataset_ids = list(dict.fromkeys(
        str(dataset.get("hf_repo_id") or dataset.get("dataset_id") or "").strip()
        for dataset in training_datasets
        if str(dataset.get("hf_repo_id") or dataset.get("dataset_id") or "").strip()
        and str(dataset.get("source_url") or "").startswith("https://huggingface.co/datasets/")
    ))
    dataset_frontmatter = (
        "datasets:\n" + "".join(f"- {dataset_id}\n" for dataset_id in dataset_ids)
        if training_status == "TRAINED_WITH_PROVENANCE" and dataset_ids
        else ""
    )
    if training_status == "TRAINED_WITH_PROVENANCE" and training_datasets:
        dataset_rows = []
        for dataset in training_datasets:
            dataset_id = str(dataset.get("hf_repo_id") or dataset.get("dataset_id") or "").strip()
            if not dataset_id:
                continue
            config = str(dataset.get("config") or "default")
            tokens = dataset.get("tokens_processed")
            tokens_display = f"{int(tokens):,}" if tokens is not None else "Not recorded"
            weight = float(dataset.get("sampling_weight") or 0.0)
            effective_weight = float(dataset.get("effective_sampling_weight") or 0.0)
            category = str(dataset.get("category") or "other").replace("_", " ").title()
            stream = str(dataset.get("stream") or dataset_id)
            dataset_url = str(dataset.get("source_url") or f"https://huggingface.co/datasets/{dataset_id}")
            dataset_rows.append(
                f"| {category} | [`{dataset_id}`]({dataset_url}) | `{config}` | "
                f"`{weight:.2f}` | `{effective_weight:.1%}` | {tokens_display} | `{stream}` |"
            )
        if dataset_rows:
            dataset_section = (
                "\n### Training Datasets Used\n\n"
                "Sources below are the registry-approved pretraining streams used by the training mixer. "
                "Effective share is normalized across approved streams. Per-source token counts are shown only when "
                "the checkpoint provenance records them.\n\n"
                "| Category | Dataset | Subset | Raw weight | Effective share | Tokens processed | Stream |\n"
                "| :--- | :--- | :--- | ---: | ---: | ---: | :--- |\n"
                + "\n".join(dataset_rows)
                + "\n"
            )

    candidate_sources_section = """### Candidate Datasets Under Governance Review

These are configured candidate sources, **not sources used for the published checkpoint above**. Every license slice remains blocked from training until its registry record passes technical validation and receives documented human approval. The raw candidate slot is `0.05` per repository; runtime shares depend on which streams are approved.

| Candidate source | Pinned revision | Scope / license evidence |
| :--- | :--- | :--- |
| [Hoedhud/datasets-tourism](https://huggingface.co/datasets/Hoedhud/datasets-tourism) | `90d82ef05f0c048d5d43838b5d0623ba16a68d7c` | Row-level `CC-BY-4.0` and `CC-BY-SA-4.0 (Wikivoyage Contributors)` slices; pending registry review |
| [Hoedhud/datasets-cybersecurity](https://huggingface.co/datasets/Hoedhud/datasets-cybersecurity) | `ad1a50ddf6de80f60473324db57f9bc705533377` | Mixed reference-framework / MITRE ATT&CK terms; each row-license slice requires review |
| [Hoedhud/bitcoin-bips](https://huggingface.co/datasets/Hoedhud/bitcoin-bips) | `9441b98d1ebcf452f8c6b7a97a3f4641511bd3fd` | Per-BIP license slices; compound, public-domain, and unspecified labels require source-level review |

"""

    return f"""---
language:
- id
- en
- ms
- jv
- su
{dataset_frontmatter}\
library_name: gajahmada-gnnm
license: apache-2.0
pipeline_tag: text-generation
tags:
- gajahmada
- gajahmada-gnnm
- bumblecore
- custom-transformer
- indonesian
- multilingual
- sovereign-ai
- experimental
---

# {cfg.name}

### GajahMada Native Neural Model · Release 2.9.1

**A lightweight, from-scratch decoder-only Transformer developed for the GajahMada AI sovereign and distributed intelligence ecosystem.**

[Hugging Face Model](https://huggingface.co/{repo_id}) · [Source Repository](https://github.com/hoed/gajahmada-ai) · [GajahMada Control Plane](https://gajahmada.vercel.app)

> **Release note — 2.9.1:** This release aligns the model card and ecosystem integration documentation with the GajahMada AI architecture (including GUNE, GDPACS, Unified Survival Core, and 3D Brain Network observability). Training checkpoint metrics below are **automatically synchronized** from the published `artifact_manifest.json` training provenance whenever a checkpoint is exported or synced.
>
> **Token-free promotion:** Token usage through the hosted GajahMada AI API is free until **January 11, 2027 (inclusive, UTC)**. Subscription, model-access, request-rate, and quota rules continue to apply per plan and API key.
{landscape_block}
---

## Model Specifications

| Field | Description |
| :--- | :--- |
| Model name | `{cfg.name}` |
| Model family | GajahMada Neural Network Model (GNNM) |
| Model-card release | `2.9.1` |
| Architecture | Custom decoder-only Transformer |
| Trainable parameters | `{params:,}` (`{params / 1e6:.2f}M`) |
| Layers | `{cfg.n_layers}` |
| Hidden dimension | `{cfg.d_model:,}` |
| Attention | Grouped-Query Attention (`{cfg.n_heads}` query heads / `{cfg.n_kv_heads}` KV heads) |
| Feed-forward dimension | `{cfg.d_ff:,}` |
| Normalization | Pre-Norm RMSNorm |
| Positional encoding | RoPE |
| MLP | SwiGLU |
| Vocabulary | `{cfg.vocab_size:,}` (`gnnm-bpe-v1`, lossless byte-level BPE) |
| Context length | `{cfg.max_seq_len:,}` tokens |
| Published artifacts | Safetensors (`model.safetensors`) and native PyTorch (`model.pt`) |
| Intended ecosystem | GajahMada AI |
| Model license | Apache-2.0 |

**Architecture compatibility:** BumbleCore uses a custom native GNNM implementation (**NOT** standard Hugging Face `transformers` AutoModel format). Use the GajahMada inference implementation and the matching tokenizer/configuration.

## Position in the GajahMada AI Ecosystem

```mermaid
flowchart TD
    USER["User / Application"] --> GM["GajahMada AI Control Plane"]
    GM --> CONV["Conversation & Model Router"]
    CONV --> ARB["Answer Quality / Arbitration Layer"]
    ARB --> INF["BumbleCore Native Inference"]
    INF --> MODEL["GNNM-BumbleCore-300M<br/>303.35M parameters"]

    GM --> AWI["AWI<br/>Web search, crawl & source validation"]
    GM --> KNOW["Hybrid Knowledge & RAG<br/>SQLite / BM25 / optional FAISS"]
    GM --> MEM["Five-Tier Persistent Memory<br/>Scoped access & provenance"]

    AWI --> ARB
    KNOW --> ARB
    MEM --> ARB

    GM --> GIP["GIP/2.0<br/>Authenticated node communication"]
    GM --> ENROLL["GUNE + GDPACS<br/>Node enrollment & authorization"]
    GIP --> NODES["Authorized GajahMada Nodes"]
    ENROLL --> NODES
```

### Ecosystem Integration Status

| GajahMada component | Relationship to BumbleCore | Status / qualification |
| :--- | :--- | :--- |
| GNNM Transformer | Native model architecture and inference | Experimental |
| BumbleCore Inference Server | Serves model inference outside the control-plane runtime | Experimental; requires compatible local/GPU host |
| Remote HTTPS Gateway | Connects GajahMada control plane to a remote inference host | Integration available; deployment configuration required |
| Conversation & model router | Selects model/runtime and manages conversational flow | Platform integration |
| AWI | Retrieves and validates external web evidence | GajahMada service; not contained in model weights |
| Hybrid Knowledge / RAG | Supplies retrieved documents and factual context | GajahMada service; optional FAISS, SQLite/BM25 retrieval |
| Five-Tier Memory | Provides scoped persistent memory and knowledge context | GajahMada service; access policies apply |
| GIP/2.0 | Authenticated communication between nodes | Protocol integration |
| GDPACS | Credential, access-control and authorization services | Platform security integration |
| GUNE | Universal Node Enrollment for independently operated nodes and forks | Enrollment integration; policy-controlled |
| Collaborative training | Coordinates distributed training-related work | Experimental / partial |
| Survival / PoI | GajahMada continuity, contribution accounting and recovery services | Experimental / gated |
| Bitcoin integration | Optional anchoring / identity / settlement integration | Optional and gated; not required for inference |

## Model Architecture

```mermaid
flowchart TD
    A["Input text"] --> B["GNNM-BPE Tokenizer<br/>32,000 vocabulary"]
    B --> C["Token Embedding"]
    C --> D["24 × Transformer Decoder Blocks"]
    subgraph BLOCK["Each decoder block"]
      E["Pre-Norm RMSNorm"] --> F["RoPE + Grouped-Query Attention<br/>16 Q heads / 4 KV heads"]
      F --> G["Residual connection"]
      G --> H["Pre-Norm RMSNorm"]
      H --> I["SwiGLU Feed-Forward<br/>dimension 2,816"]
      I --> J["Residual connection"]
    end
    D --> K["Final RMSNorm"]
    K --> L["Language Modeling Head"]
    L --> M["Next-token logits / generation"]
```

## Training & Evaluation Status

- **Training Status:** `{training_status}`
- **Training Provenance:** {train_summary}
- **Evaluation Status:** {eval_summary}
{charts_block}
{provenance_table}

**Important:** These values describe the published training provenance, not proof of convergence or production readiness. Validation loss is meaningful only alongside the dataset split, tokenizer, evaluation procedure, and checkpoint identity.

### Training Workflow

```mermaid
flowchart LR
    A["Dataset discovery"] --> B["License & provenance review"]
    B --> C["Quality filtering / PII handling"]
    C --> D["Deduplication & split validation"]
    D --> E["Streaming pretraining"]
    E --> F["Checkpoint + recovery metadata"]
    F --> G["Validation & independent evaluation"]
    G --> H["Safetensors export"]
    H --> I["Auto-synced Model Card / HF release"]
```

### Configured Raw Stream Weights
{corpus_chart_block}
Raw weights are sampling weights, not percentages of batches. The stream mixer normalizes weights over eligible streams only.

| Corpus category | Raw weight | Normalized share if all configured streams are eligible |
| :--- | ---: | ---: |
| Indonesian (`id`) | 0.34 | 26.2% |
| Multilingual (`en` / `ms` / `jv` / `su`) | 0.16 | 12.3% |
| Logical and mathematical reasoning | 0.13 | 10.0% |
| Knowledge, including Bitcoin and cybersecurity | 0.47 | 36.2% |
| Programming (`python` / `js` / `ts` / `c++` / `sql`) | 0.10 | 7.7% |
| Tourism | 0.10 | 7.7% |
| **Total configured weight** | **1.30** | **100%** |

The six Bitcoin, tourism, and cybersecurity/BIP source slots together have a raw weight of `0.30` (23.1% if every configured stream is eligible). The actual effective mix is determined by registry-approved streams and recorded in each checkpoint's provenance; this current configuration does not retroactively describe the published checkpoint.

{candidate_sources_section}
{dataset_section}
## Limitations

- A 303.35M-parameter model is a lightweight research model, not a frontier-scale general-purpose model; the current training budget is not yet complete.
- Early or intermediate checkpoints may produce incoherent, repetitive, incomplete, or factually incorrect outputs.
- RAG, AWI, persistent memory, node networking, wallet authentication, and Bitcoin-related functions belong to the GajahMada platform, not to the standalone model weights.
- No production benchmark, independent security certification, or production-readiness certification is claimed here.

## Loading Locally

```python
from gajahmada_ai.gnnm.inference import GNNMInferenceEngine

engine = GNNMInferenceEngine("./models/bumblecore-300m-export")
result = engine.generate("Apa itu Sumpah Palapa?", max_new_tokens=64)
print(result)
```

### Deployment Pattern

```mermaid
flowchart TD
    A["GajahMada UI / API"] --> B["Model Router"]
    B --> C{{"Native inference available?"}}
    C -->|Yes| D["Authenticated HTTPS Gateway"]
    D --> E["BumbleCore Inference Host<br/>CPU / GPU"]
    E --> F["GNNM-BumbleCore-300M"]
    C -->|No| G["Transparent fallback<br/>AWI / RAG / symbolic reasoning"]
```

### Hosted API & Native Authentication

GNNM-BumbleCore-300M is served on the GajahMada Hosted API (`gnnm-bumblecore-300m`) with two-layer authentication and strict credential isolation:

- **Dedicated Endpoints:** `POST /v1/models/gnnm-bumblecore-300m/chat/completions` and `GET /v1/models/gnnm-bumblecore-300m` (in addition to `POST /v1/chat/completions` and `GET /v1/models`).
- **External Developer Auth:** Bearer API Keys (`gm_live_*` / `gm_test_*`) managed in `/developer`, supporting per-key model permissions (`allowed_models`), key rotation, revocation, expiration, rate limiting, and Free / Monthly Subscription / Pay-As-You-Go billing.
- **Internal Inference Auth & Isolation:** Uses dedicated `GAJAHMADA_INFERENCE_URL_300M` and `GAJAHMADA_INFERENCE_KEY_300M` server-to-server secrets, isolated from BumbleCore 12M and GNNM-Tiny-01 (20M) deployments.

## Security, Governance & Supporting Team

- Keep inference credentials and node private keys out of source code, public logs, and client-side environment variables; use least-privilege GUNE + GDPACS node capabilities.
- **Supporting Team (GNNM Research & Engineering):** Hoed · Ronald Chandra · Yunan Nasution.

## Licensing and Distribution

- **Model & Code License:** [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
- **Documentation & Whitepaper:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Legal Disclaimer:** Outputs are provided for technical research reference only and do not constitute legal advice.

## References

- [BumbleCore 300M — Hugging Face](https://huggingface.co/{repo_id})
- [GajahMada AI — GitHub](https://github.com/hoed/gajahmada-ai)
- [Hugging Face Model Cards Documentation](https://huggingface.co/docs/hub/en/model-cards)
"""


REQUIRED_MODEL_CARD_SECTIONS = (
    "## Model Specifications",
    "## Training & Evaluation Status",
    "## Limitations",
    "## Loading Locally",
)


def validate_hf_model_card(
    readme_text: str,
    expected_license: str = "apache-2.0",
    expected_training_status: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate Hugging Face Model Card frontmatter, license, required sections, and honest status labeling."""
    issues: List[str] = []
    if not readme_text or not readme_text.strip():
        return {"valid": False, "issues": ["MODEL_CARD_EMPTY"]}

    fm_match = re.match(r"^---\s*\n(.*?)\n---\s*\n", readme_text, flags=re.DOTALL)
    if not fm_match:
        issues.append("MODEL_CARD_FRONTMATTER_MISSING")
        frontmatter = ""
    else:
        frontmatter = fm_match.group(1)

    if frontmatter:
        lic_match = re.search(r"^\s*license\s*:\s*([^\n#]+)", frontmatter, flags=re.MULTILINE)
        if not lic_match:
            issues.append("MODEL_CARD_LICENSE_MISSING")
        else:
            found_lic = lic_match.group(1).strip().strip("'\"").lower()
            if expected_license and found_lic != expected_license.lower():
                issues.append(f"MODEL_CARD_LICENSE_MISMATCH: expected={expected_license}, got={found_lic}")
        if "library_name: gajahmada-gnnm" not in frontmatter:
            issues.append("MODEL_CARD_LIBRARY_NAME_INVALID")

    for section in REQUIRED_MODEL_CARD_SECTIONS:
        if section not in readme_text:
            issues.append(f"MODEL_CARD_SECTION_MISSING: {section}")

    if "AutoModelForCausalLM" in readme_text and "NOT" not in readme_text:
        issues.append("MODEL_CARD_FALSE_TRANSFORMERS_COMPATIBILITY_CLAIM")

    if expected_training_status and expected_training_status != "TRAINED_WITH_PROVENANCE":
        if "TRAINED_WITH_PROVENANCE" in readme_text:
            issues.append("MODEL_CARD_FALSE_PRETRAINED_CLAIM")

    return {"valid": len(issues) == 0, "issues": issues}


def export_inference_artifact(
    source_checkpoint_dir: str,
    export_dir: str,
    repo_id: str = "GajahMada/GNNM-BumbleCore-300M",
    training_metadata: Optional[Dict[str, Any]] = None,
    benchmark_report: Optional[Dict[str, Any]] = None,
    require_trained: bool = False,
) -> Dict[str, Any]:
    """Export lightweight public inference artifact (excludes trainer_state.pt / optimizer)."""
    if not HAS_TORCH:
        raise ImportError("PyTorch (`torch`) is required to export GNNM checkpoints.")

    cfg_path = os.path.join(source_checkpoint_dir, "config.json")
    tok_path = os.path.join(source_checkpoint_dir, "tokenizer.json")
    src_pt_path = os.path.join(source_checkpoint_dir, "model.pt")

    cfg = GNNMConfig.load(cfg_path)
    tok = GNNMBPETokenizer.load(tok_path)

    # Enforce config <-> tokenizer consistency before export
    if int(cfg.vocab_size) != int(tok.vocab_size):
        raise ValueError(
            f"CONFIG_TOKENIZER_VOCAB_MISMATCH: config.vocab_size={cfg.vocab_size} != tokenizer.vocab_size={tok.vocab_size}"
        )

    # Auto-load run_metadata.json if present and caller did not pass explicit metadata
    if training_metadata is None:
        meta_path = os.path.join(source_checkpoint_dir, "run_metadata.json")
        if os.path.isfile(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                training_metadata = json.load(f)

    training_status = classify_training_status(training_metadata)
    if require_trained and training_status != "TRAINED_WITH_PROVENANCE":
        raise ValueError(
            f"REFUSING_EXPORT_UNTRAINED_OR_SMOKE_CHECKPOINT: status={training_status}"
        )

    state_dict = _torch_load_cpu_mmap(src_pt_path)
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("INVALID_SOURCE_STATE_DICT: expected non-empty tensor dict.")

    # Reject non-finite weights before export
    for k, v in state_dict.items():
        if not torch.is_tensor(v):
            raise ValueError(f"NON_TENSOR_STATE_DICT_ENTRY: {k}")
        if v.is_floating_point() and not bool(torch.isfinite(v).all()):
            raise ValueError(f"NON_FINITE_TENSOR_IN_EXPORT_SOURCE: {k}")

    os.makedirs(export_dir, exist_ok=True)
    cfg.save(os.path.join(export_dir, "config.json"))
    tok.save(os.path.join(export_dir, "tokenizer.json"))

    gen_cfg = {
        "max_new_tokens": 128,
        "temperature": 0.7,
        "top_k": 40,
        "repetition_penalty": 1.15,
        "bos_token_id": tok.bos_id,
        "eos_token_id": tok.eos_id,
        "pad_token_id": tok.pad_id,
    }
    with open(os.path.join(export_dir, "generation_config.json"), "w", encoding="utf-8") as f:
        json.dump(gen_cfg, f, indent=2)

    # Stream-copy validated source model.pt instead of re-pickling 1.35 GB in RAM
    pt_path = os.path.join(export_dir, "model.pt")
    if os.path.abspath(src_pt_path) != os.path.abspath(pt_path):
        shutil.copyfile(src_pt_path, pt_path)
    exported_files = ["config.json", "tokenizer.json", "generation_config.json", "model.pt"]

    safetensors_used = False
    if _has_safetensors():
        st_mod = importlib.import_module("safetensors.torch")
        # Clone ONLY tensors that share storage (tied embeddings) so safetensors accepts them
        seen_ptrs: set = set()
        clean_sd = {}
        for k, v in state_dict.items():
            ptr = v.untyped_storage().data_ptr()
            if ptr in seen_ptrs or not v.is_contiguous():
                clean_sd[k] = v.clone().contiguous()
            else:
                clean_sd[k] = v
            seen_ptrs.add(ptr)
        st_path = os.path.join(export_dir, "model.safetensors")
        st_mod.save_file(clean_sd, st_path)
        del clean_sd
        exported_files.append("model.safetensors")
        safetensors_used = True

    del state_dict
    gc.collect()

    card_path = os.path.join(export_dir, "README.md")
    source_sha = _sha256_file(src_pt_path)
    exported_at = datetime.now(timezone.utc).isoformat()
    enriched_meta = dict(training_metadata or {})
    enriched_meta.setdefault("source_checkpoint_sha256", source_sha)
    enriched_meta.setdefault("exported_at", exported_at)
    card_text = generate_hf_model_card(
        cfg,
        repo_id=repo_id,
        training_metadata=enriched_meta,
        benchmark_report=benchmark_report,
        include_chart_images=True,
    )
    with open(card_path, "w", encoding="utf-8") as f:
        f.write(card_text)
    exported_files.append("README.md")

    for rel_asset, asset_bytes in generate_hf_model_card_charts(cfg, training_metadata=enriched_meta).items():
        asset_full = os.path.join(export_dir, rel_asset)
        os.makedirs(os.path.dirname(asset_full), exist_ok=True)
        with open(asset_full, "wb") as af:
            af.write(asset_bytes)
        exported_files.append(rel_asset)

    hashes = {fn: _sha256_file(os.path.join(export_dir, fn)) for fn in exported_files}
    val_metrics = (training_metadata or {}).get("validation_metrics") or {}
    manifest = {
        "format": "custom_gnnm_native",
        "release": "bumblecore-2.8.3",
        "transformers_auto_compatible": False,
        "safetensors_exported": safetensors_used,
        "exported_at": exported_at,
        "model_name": cfg.name,
        "exact_parameters": cfg.estimate_parameters(),
        "repo_id": repo_id,
        "training_status": training_status,
        "training_provenance": {
            "stage": (training_metadata or {}).get("stage", "pretraining"),
            "actual_steps": int((training_metadata or {}).get("actual_steps") or 0),
            "global_step": int(
                (training_metadata or {}).get("global_step")
                or (training_metadata or {}).get("actual_steps")
                or 0
            ),
            "actual_tokens_processed": int((training_metadata or {}).get("actual_tokens_processed") or 0),
            "val_loss": val_metrics.get("val_loss"),
            "dataset_manifest_sha256": (training_metadata or {}).get("dataset_manifest_sha256"),
            "tokenizer_sha256": (training_metadata or {}).get("tokenizer_sha256"),
            "training_datasets": (training_metadata or {}).get("training_datasets"),
        },
        "source_checkpoint_sha256": source_sha,
        "config_tokenizer_consistent": True,
        "excludes_optimizer_state": True,
        "files_sha256": hashes,
    }
    with open(os.path.join(export_dir, "artifact_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def verify_export_import_parity(source_dir: str, export_dir: str) -> Dict[str, Any]:
    """Reload source & exported checkpoints and verify exact tensor names, shapes, dtypes, values & deterministic outputs."""
    if not HAS_TORCH:
        raise ImportError("PyTorch (`torch`) is required to verify export/import parity.")

    cfg_a = GNNMConfig.load(os.path.join(source_dir, "config.json"))
    cfg_b = GNNMConfig.load(os.path.join(export_dir, "config.json"))
    tok_a = GNNMBPETokenizer.load(os.path.join(source_dir, "tokenizer.json"))
    tok_b = GNNMBPETokenizer.load(os.path.join(export_dir, "tokenizer.json"))

    sd_a = torch.load(os.path.join(source_dir, "model.pt"), map_location="cpu", weights_only=True)
    sd_b = torch.load(os.path.join(export_dir, "model.pt"), map_location="cpu", weights_only=True)

    shapes_match = set(sd_a.keys()) == set(sd_b.keys()) and all(
        tuple(sd_a[k].shape) == tuple(sd_b[k].shape) for k in sd_a
    )
    dtypes_match = set(sd_a.keys()) == set(sd_b.keys()) and all(
        sd_a[k].dtype == sd_b[k].dtype for k in sd_a
    )
    values_match = shapes_match and all(
        bool(torch.allclose(sd_a[k].float(), sd_b[k].float(), atol=1e-6)) for k in sd_a
    )

    m_a = GNNMTransformer(cfg_a)
    m_b = GNNMTransformer(cfg_b)
    m_a.load_state_dict(sd_a)
    m_b.load_state_dict(sd_b)
    m_a.eval()
    m_b.eval()

    sample_ids = tok_a.encode("GajahMada BumbleCore", add_bos=True)[: cfg_a.max_seq_len]
    tok_match = sample_ids == tok_b.encode("GajahMada BumbleCore", add_bos=True)[: cfg_b.max_seq_len]
    x = torch.tensor([sample_ids], dtype=torch.long)
    with torch.no_grad():
        out_a, _ = m_a(x)
        out_b, _ = m_b(x)
    max_logit_diff = float((out_a - out_b).abs().max().item())
    outputs_finite = bool(torch.isfinite(out_a).all() and torch.isfinite(out_b).all())
    outputs_match = outputs_finite and bool(torch.allclose(out_a, out_b, atol=1e-6))

    # Also verify Safetensors reload parity if model.safetensors was exported and library is available
    safetensors_checked = False
    safetensors_parity = None
    st_path = os.path.join(export_dir, "model.safetensors")
    if os.path.isfile(st_path) and _has_safetensors():
        safetensors_checked = True
        st_mod = importlib.import_module("safetensors.torch")
        sd_st = st_mod.load_file(st_path, device="cpu")
        st_shapes = set(sd_a.keys()) == set(sd_st.keys()) and all(
            tuple(sd_a[k].shape) == tuple(sd_st[k].shape)
            and sd_a[k].dtype == sd_st[k].dtype
            and torch.allclose(sd_a[k].float(), sd_st[k].float(), atol=1e-6)
            for k in sd_a
        )
        m_st = GNNMTransformer(cfg_b)
        m_st.load_state_dict(sd_st)
        m_st.eval()
        with torch.no_grad():
            out_st, _ = m_st(x)
        safetensors_parity = (
            st_shapes
            and bool(torch.isfinite(out_st).all())
            and bool(torch.allclose(out_a, out_st, atol=1e-6))
        )

    all_ok = (
        shapes_match
        and dtypes_match
        and values_match
        and tok_match
        and outputs_match
        and (cfg_a.to_dict() == cfg_b.to_dict())
    )
    if safetensors_checked:
        all_ok = all_ok and bool(safetensors_parity)

    return {
        "parity_verified": all_ok,
        "shapes_match": shapes_match,
        "dtypes_match": dtypes_match,
        "values_match": values_match,
        "tokenizer_match": tok_match,
        "config_match": cfg_a.to_dict() == cfg_b.to_dict(),
        "deterministic_outputs_match": outputs_match,
        "max_logit_diff": max_logit_diff,
        "safetensors_checked": safetensors_checked,
        "safetensors_parity": safetensors_parity,
    }


def verify_export_tensor_parity_lowmem(source_dir: str, export_dir: str) -> Dict[str, Any]:
    """Verify export parity without instantiating model copies.

    This is the checkpoint-path parity check: it compares the source state dict
    with the exported artifact one tensor at a time. Peak memory is roughly one
    state dict plus one tensor, instead of the two state dicts and three model
    copies used by verify_export_import_parity.
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch (torch) is required to verify export/import parity.")

    cfg_a = GNNMConfig.load(os.path.join(source_dir, "config.json"))
    cfg_b = GNNMConfig.load(os.path.join(export_dir, "config.json"))
    tok_a = GNNMBPETokenizer.load(os.path.join(source_dir, "tokenizer.json"))
    tok_b = GNNMBPETokenizer.load(os.path.join(export_dir, "tokenizer.json"))

    sample_text = "GajahMada BumbleCore"
    tokenizer_match = (
        int(tok_a.vocab_size) == int(tok_b.vocab_size)
        and int(tok_a.bos_id) == int(tok_b.bos_id)
        and int(tok_a.eos_id) == int(tok_b.eos_id)
        and int(tok_a.pad_id) == int(tok_b.pad_id)
        and tok_a.encode(sample_text, add_bos=True)[: cfg_a.max_seq_len]
        == tok_b.encode(sample_text, add_bos=True)[: cfg_b.max_seq_len]
    )
    config_match = cfg_a.to_dict() == cfg_b.to_dict()

    source_pt = os.path.join(source_dir, "model.pt")
    if not os.path.isfile(source_pt):
        raise FileNotFoundError(f"Source checkpoint weights not found: {source_pt}")

    sd_source = _torch_load_cpu_mmap(source_pt)
    if not isinstance(sd_source, dict) or not sd_source:
        raise ValueError("INVALID_SOURCE_STATE_DICT: expected non-empty tensor dict.")

    export_pt = os.path.join(export_dir, "model.pt")
    export_st = os.path.join(export_dir, "model.safetensors")
    if not os.path.isfile(export_pt) and not os.path.isfile(export_st):
        raise FileNotFoundError(
            f"Exported weights not found in {export_dir}: expected model.pt or model.safetensors"
        )

    keys_match = True
    shapes_match = True
    dtypes_match = True
    values_match = True
    mismatched_tensors: List[str] = []
    checked_tensors = 0

    def _compare_tensor(name: str, exported: Any) -> None:
        nonlocal keys_match, shapes_match, dtypes_match, values_match, checked_tensors
        source = sd_source.get(name)
        if source is None:
            keys_match = False
            if name not in mismatched_tensors:
                mismatched_tensors.append(name)
            return
        if tuple(source.shape) != tuple(exported.shape):
            shapes_match = False
            mismatched_tensors.append(name)
            return
        if source.dtype != exported.dtype:
            dtypes_match = False
            mismatched_tensors.append(name)
            return
        if not bool(torch.equal(source, exported)):
            values_match = False
            mismatched_tensors.append(name)
            return
        checked_tensors += 1

    safetensors_checked = False
    safetensors_parity: Optional[bool] = None
    if os.path.isfile(export_st) and _has_safetensors():
        safetensors_checked = True
        safe_open = importlib.import_module("safetensors").safe_open
        with safe_open(export_st, framework="pt", device="cpu") as f:
            exported_keys = set(f.keys())
            keys_match = keys_match and (exported_keys == set(sd_source.keys()))
            for name in sd_source:
                if name not in exported_keys:
                    keys_match = False
                    mismatched_tensors.append(name)
                    continue
                tensor = f.get_tensor(name)
                _compare_tensor(name, tensor)
                del tensor
        safetensors_parity = bool(keys_match and shapes_match and dtypes_match and values_match)
    # model.pt is also published to the Hub, so it must be verified even when safetensors exists.
    if os.path.isfile(export_pt):
        sd_export = _torch_load_cpu_mmap(export_pt)
        if not isinstance(sd_export, dict) or not sd_export:
            raise ValueError("INVALID_EXPORT_STATE_DICT: expected non-empty tensor dict.")
        keys_match = keys_match and (set(sd_source.keys()) == set(sd_export.keys()))
        for name, tensor in sd_export.items():
            _compare_tensor(name, tensor)
        del sd_export
    tensor_count = len(sd_source)
    del sd_source
    gc.collect()

    parity_verified = bool(
        keys_match
        and shapes_match
        and dtypes_match
        and values_match
        and tokenizer_match
        and config_match
        and (not safetensors_checked or bool(safetensors_parity))
    )
    return {
        "parity_verified": parity_verified,
        "mode": "lowmem_tensor_equality",
        "tensor_count": tensor_count,
        "checked_tensors": checked_tensors,
        "keys_match": keys_match,
        "shapes_match": shapes_match,
        "dtypes_match": dtypes_match,
        "values_match": values_match,
        "tokenizer_match": tokenizer_match,
        "config_match": config_match,
        "deterministic_outputs_match": None,
        "max_logit_diff": None,
        "safetensors_checked": safetensors_checked,
        "safetensors_parity": safetensors_parity,
        "mismatched_tensors": mismatched_tensors[:20],
    }


RELEASE_ARTIFACT_ALLOWLIST = {
    "config.json",
    "tokenizer.json",
    "generation_config.json",
    "model.pt",
    "model.safetensors",
    "README.md",
    "artifact_manifest.json",
    "LICENSE",
    "assets/training_progress.svg",
    "assets/corpus_mix_chart.svg",
    "assets/bumblecore_300m_llm_landscape.jpg",
}

FORBIDDEN_UPLOAD_PATTERNS = (
    "trainer_state.pt",
    ".env",
    "node_key.pem",
    "admin_api.key",
    ".pem",
    ".key",
    ".db",
    ".sqlite",
    ".log",
    "fingerprints.db",
)


def scan_export_directory_recursive(export_dir: str) -> Dict[str, Any]:
    """
    Recursively inspect every file and symlink under `export_dir` against an explicit
    release allowlist and forbidden-file policy. Returns an auditable upload manifest.
    """
    if not os.path.isdir(export_dir):
        return {"safe": False, "violations": [f"Export directory not found: {export_dir}"], "manifest": []}

    violations: List[str] = []
    manifest: List[Dict[str, Any]] = []

    for root, dirs, files in os.walk(export_dir, followlinks=False):
        # Reject unexpected symlinks on both directories and files
        for d in dirs:
            full_d = os.path.join(root, d)
            if os.path.islink(full_d):
                violations.append(f"SYMLINK_FORBIDDEN: {os.path.relpath(full_d, export_dir)}")
        for fn in sorted(files):
            full_p = os.path.join(root, fn)
            rel_p = os.path.relpath(full_p, export_dir).replace("\\", "/")
            if os.path.islink(full_p):
                violations.append(f"SYMLINK_FORBIDDEN: {rel_p}")
                continue
            lower = rel_p.lower()
            if any(pat in lower for pat in FORBIDDEN_UPLOAD_PATTERNS):
                violations.append(f"FORBIDDEN_SENSITIVE_FILE: {rel_p}")
                continue
            if rel_p not in RELEASE_ARTIFACT_ALLOWLIST:
                violations.append(f"UNAPPROVED_ARTIFACT_NOT_IN_ALLOWLIST: {rel_p}")
                continue
            manifest.append({
                "relative_path": rel_p,
                "size_bytes": os.path.getsize(full_p),
                "sha256": _sha256_file(full_p),
                "artifact_type": os.path.splitext(fn)[1].lstrip(".") or "text",
                "included": True,
            })

    return {
        "safe": len(violations) == 0 and len(manifest) > 0,
        "violations": violations,
        "manifest": manifest,
    }


def validate_export_bundle(export_dir: str, expected_license: str = "apache-2.0") -> Dict[str, Any]:
    """
    Comprehensive pre-upload bundle validation:
    - Recursive safety scan & allowlist enforcement
    - artifact_manifest.json live SHA-256 verification
    - config.json <-> tokenizer.json <-> generation_config.json consistency
    - README.md Model Card schema, license, and honest status check
    """
    scan = scan_export_directory_recursive(export_dir)
    issues: List[str] = []
    if not scan["safe"]:
        issues.extend(scan["violations"])

    manifest: Optional[Dict[str, Any]] = None
    manifest_path = os.path.join(export_dir, "artifact_manifest.json")
    if not os.path.isfile(manifest_path):
        issues.append("ARTIFACT_MANIFEST_MISSING")
    else:
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception as exc:
            issues.append(f"ARTIFACT_MANIFEST_UNREADABLE: {exc}")

    if manifest is not None:
        if manifest.get("excludes_optimizer_state") is not True:
            issues.append("OPTIMIZER_STATE_EXCLUSION_UNVERIFIED")
        files_sha = manifest.get("files_sha256") or {}
        for rel_fn, expected_sha in files_sha.items():
            full_p = os.path.join(export_dir, rel_fn)
            if not os.path.isfile(full_p):
                issues.append(f"MANIFEST_FILE_MISSING: {rel_fn}")
            elif _sha256_file(full_p) != expected_sha:
                issues.append(f"MANIFEST_FILE_HASH_MISMATCH: {rel_fn}")

    # Config / tokenizer / generation_config consistency
    cfg_path = os.path.join(export_dir, "config.json")
    tok_path = os.path.join(export_dir, "tokenizer.json")
    gen_path = os.path.join(export_dir, "generation_config.json")
    if os.path.isfile(cfg_path) and os.path.isfile(tok_path):
        try:
            cfg = GNNMConfig.load(cfg_path)
            tok = GNNMBPETokenizer.load(tok_path)
            if int(cfg.vocab_size) != int(tok.vocab_size):
                issues.append(
                    f"CONFIG_TOKENIZER_VOCAB_MISMATCH: config={cfg.vocab_size} tokenizer={tok.vocab_size}"
                )
            if os.path.isfile(gen_path):
                with open(gen_path, "r", encoding="utf-8") as f:
                    gcfg = json.load(f)
                if (
                    gcfg.get("bos_token_id") != tok.bos_id
                    or gcfg.get("eos_token_id") != tok.eos_id
                    or gcfg.get("pad_token_id") != tok.pad_id
                ):
                    issues.append("GENERATION_CONFIG_SPECIAL_TOKENS_MISMATCH")
        except Exception as exc:
            issues.append(f"CONFIG_OR_TOKENIZER_INVALID: {exc}")
    else:
        issues.append("CONFIG_OR_TOKENIZER_MISSING")

    # Model card validation
    card_path = os.path.join(export_dir, "README.md")
    if not os.path.isfile(card_path):
        issues.append("MODEL_CARD_MISSING")
    else:
        with open(card_path, "r", encoding="utf-8") as f:
            card_res = validate_hf_model_card(
                f.read(),
                expected_license=expected_license,
                expected_training_status=(manifest or {}).get("training_status"),
            )
        if not card_res["valid"]:
            issues.extend(card_res["issues"])

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "training_status": (manifest or {}).get("training_status", "UNKNOWN"),
        "scan": scan,
    }


def prepare_hf_upload(
    export_dir: str,
    repo_id: str = "GajahMada/GNNM-BumbleCore-300M",
    private: bool = True,
    dry_run: bool = True,
    confirm_upload: bool = False,
    allow_untrained: bool = False,
) -> Dict[str, Any]:
    """
    Optional Hugging Face upload preparation with recursive safety scan & allowlist.
    NEVER uploads automatically — requires explicit confirm_upload=True, dry_run=False, and HF_TOKEN.
    Live upload additionally requires full bundle validation and trained provenance unless allow_untrained=True.
    """
    scan = scan_export_directory_recursive(export_dir)
    if not scan["safe"]:
        raise ValueError(f"Refusing upload due to recursive safety / forbidden artifact violations: {scan['violations']}")

    files = [m["relative_path"] for m in scan["manifest"]]
    if dry_run or not confirm_upload:
        return {
            "status": "DRY_RUN_ONLY",
            "uploaded": False,
            "repo_id": repo_id,
            "private": private,
            "files_ready": files,
            "upload_manifest": scan["manifest"],
            "note": "Explicit user authorization (dry_run=False, confirm_upload=True, HF_TOKEN) required to upload.",
        }

    bundle = validate_export_bundle(export_dir)
    if not bundle["valid"]:
        raise ValueError(f"Refusing live upload due to bundle validation issues: {bundle['issues']}")
    if not allow_untrained and bundle["training_status"] != "TRAINED_WITH_PROVENANCE":
        raise ValueError(
            f"Refusing live upload of untrained/smoke model (training_status={bundle['training_status']})."
        )

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        return {"status": "MISSING_HF_TOKEN", "uploaded": False, "repo_id": repo_id, "upload_manifest": scan["manifest"]}

    hf_hub = importlib.import_module("huggingface_hub")
    api = hf_hub.HfApi(token=token)
    api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=export_dir, repo_id=repo_id, repo_type="model")
    return {"status": "UPLOADED", "uploaded": True, "repo_id": repo_id, "private": private, "files": files, "upload_manifest": scan["manifest"]}
