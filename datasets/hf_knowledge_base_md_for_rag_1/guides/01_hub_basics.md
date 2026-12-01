# Hub basics — Models, Datasets, Spaces (and what to check before you use anything)

**Goal:** Understand what the Hugging Face Hub is, how its asset types relate, and what you should check before copying a model into a project.

**Last reviewed:** 2026-03-04

---

## How this chapter fits

Most learning and building in the HF ecosystem starts the same way: you land on a Hub repo, skim the card, and decide **how** you will use it (try in browser, call an API, or run locally). This chapter gives you a simple mental model of the Hub so that later chapters can stay practical.

If you are deciding *which* model to try, jump to [02 Model discovery & evaluation](./02_model_discovery_and_eval.md). If you already picked a model and want to run it, go to [04 Run inference](./04_run_inference.md). If you get stuck on file types (GGUF vs safetensors), read [03 Weights & formats](./03_weights_and_formats.md).

---

## How to scan a model repo in ~60 seconds

When you open a model page, try this order:

1. **Model card (README)**: intended use, limitations, prompt format, license.
2. **Files and versions**: what formats exist (single file vs folder, GGUF vs safetensors, quantized variants).
3. **Inference widget / “Use this model”**: fastest way to sanity-check behavior.
4. **Tags & metadata**: task type, supported libraries, and whether it’s gated.

This habit prevents most “it doesn’t work” mistakes before you write any code.

---

## Start here (official entry points)

- Hub docs: [Hub documentation](https://huggingface.co/docs/hub/en/index)
- Docs portal (jump to any product/library): [Hugging Face Docs](https://huggingface.co/docs)

The Hub is Git-based. That is why you see commits, tags, and a “Files and versions” view.

---

## The three core Hub objects (and how they connect)

### Models (what you run)

A model page is more than weights: it includes a model card, license, intended use, and often usage snippets.

- Browse models: [Models on the Hub](https://huggingface.co/docs/hub/en/models)
- Read model cards: [Model cards](https://huggingface.co/docs/hub/en/model-cards)
- Quick try in browser (if available): [Model widgets](https://huggingface.co/docs/hub/en/models-widgets)

### Datasets (what you train/evaluate on)

Dataset pages mirror model pages: files + a dataset card + versioning.

- Browse datasets: [Datasets on the Hub](https://huggingface.co/docs/hub/en/datasets)
- Read dataset cards: [Dataset cards](https://huggingface.co/docs/hub/en/datasets-cards)

### Spaces (what you share as a demo)

Spaces are hosted apps (Gradio, Streamlit, static, Docker). They connect “assets” (models/datasets) to a runnable UI.

- Overview: [Spaces overview](https://huggingface.co/docs/hub/en/spaces-overview)
- Full docs index: [Spaces docs](https://huggingface.co/docs/hub/en/spaces)
- README YAML config: [Spaces config reference](https://huggingface.co/docs/hub/en/spaces-config-reference)

---

## The two “trust checks” beginners should always do

### 1) License & intended use (model card)

Before you download or deploy, read:
- [Model cards](https://huggingface.co/docs/hub/en/model-cards)

### 2) Security basics (tokens, secrets)

Keep guidance minimal and link out:
- Tokens: [User access tokens](https://huggingface.co/docs/hub/en/security-tokens)
- Secrets scanning: [Secrets scanning](https://huggingface.co/docs/hub/en/security-secrets)
- Security overview: [Security](https://huggingface.co/docs/hub/en/security)

---

## Where formats fit (preview)

Many external tools consume Hub weights directly. The common formats are:
- `safetensors` (Python-first workflows): [Safetensors docs](https://huggingface.co/docs/safetensors/en/index)
- `GGUF` (lightweight local runtimes): [GGUF on the Hub](https://huggingface.co/docs/hub/en/gguf)

For the practical “what do I download and why”, jump to:
- [Weights & formats](./03_weights_and_formats.md)


---

## Support & community

- Status: [Hugging Face Status](https://status.huggingface.co/)
- Forums: [Hugging Face Forums](https://discuss.huggingface.co/)
- Docs home: [Hugging Face Docs](https://huggingface.co/docs)
- Changelog: [Hugging Face Changelog](https://huggingface.co/changelog)
- Support: [Hugging Face Support](https://huggingface.co/support)
- Discord: [Hugging Face Discord](https://discord.com/invite/hugging-face-879548962464493619)
- Specialized communities/resources (optional): see [09 Learn Paths](./09_learn_paths.md)


> **Version drift note:** The HF ecosystem changes quickly (Transformers/Gradio/Spaces runtimes and inference backends). This guide avoids pinning exact versions. If you hit mismatches, check official release and migration notes first.
>
> - [Transformers MIGRATION_GUIDE_V5.md](https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md)
> - [Transformers releases](https://github.com/huggingface/transformers/releases)
> - [Spaces Dev Mode](https://huggingface.co/docs/hub/en/spaces-dev-mode)

