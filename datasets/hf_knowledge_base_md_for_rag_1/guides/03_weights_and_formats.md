# Weights & formats — safetensors vs GGUF (and “single file vs folder”)

**Goal:** Know what to download from a model repo, why there are multiple files/variants, and which runtime each format targets.

**Last reviewed:** 2026-03-04

---

## How this chapter fits

The same model can appear in many “packagings”: full precision vs quantized, Python-first vs local-first, single-file checkpoints vs pipeline folders. If you download the wrong file, the runtime won’t load it—and the error messages are often unhelpful. This chapter gives you a quick “format map” so you can confidently pick the right artifact.

You’ll use this chapter most often after [02 Model discovery & evaluation](./02_model_discovery_and_eval.md) (when the shortlist is decided) and before [04 Run inference](./04_run_inference.md) (when you actually run something).

---

## A quick way to decide what you need

When you look at a repo’s “Files and versions”, ask:

- **Am I running in Python?** → you likely want `safetensors` (Transformers/Diffusers workflows).
- **Am I running in a lightweight local runtime / desktop app?** → you likely want `GGUF` (llama.cpp ecosystem).
- **Is this a diffusion pipeline?** → you might need a folder (configs + multiple files), not just one checkpoint.
- **Do I see multiple quant files?** → pick one that matches your RAM/VRAM budget; smaller quant is easier to run, but can reduce quality.

This is intentionally a “good enough first pass”—for edge cases, the model card is the source of truth.

---

## The simplest mental model

- The Hub is a registry: model cards + versions + files.
- A runtime is an executor: it loads a specific file format and serves inference.

Formats exist because different executors optimize for different constraints (training vs serving vs CPU vs GPU).

---

## safetensors (Python-first)

`safetensors` is a safe, fast tensor format widely used across HF Python libraries.

- Official docs: [Safetensors docs](https://huggingface.co/docs/safetensors/en/index)

Typical when you use:
- Transformers / PEFT / TRL / Accelerate: [Transformers docs](https://huggingface.co/docs/transformers/en/index)

---

## GGUF (lightweight local inference)

GGUF is commonly used by llama.cpp-style runtimes and many desktop apps.

- HF overview: [GGUF on the Hub](https://huggingface.co/docs/hub/en/gguf)
- Browse GGUF models: [Models filtered by GGUF](https://huggingface.co/models?library=gguf)
- Run with llama.cpp: [GGUF usage with llama.cpp](https://huggingface.co/docs/hub/en/gguf-llamacpp)
- Ollama integration: [Use Ollama with any GGUF model on the Hub](https://huggingface.co/docs/hub/en/ollama)

External deep dive (optional):
- Upstream runtime: [llama.cpp GitHub](https://github.com/ggml-org/llama.cpp)

---

## “Single file” vs “folder of files”

You will often see two packaging styles:

### Single files
- Common for: local runtimes, GUI tools, “drop-in weights”
- Typical extensions: `.safetensors`, `.ckpt`, `.gguf`

### Folders
- Common for: pipeline-style libraries (especially diffusion pipelines), configs, multiple components
- Example: Diffusers pipelines often use folders with configs and multiple weight files

If you’re in diffusion land, see:
- [Multimodal generation](./08_multimodal_generation.md)

---

## Quantization (why there are many GGUF files)

Many GGUF repos publish multiple quantization levels (trade quality for speed/memory).
As a beginner, treat them as “pre-made performance presets” and start from the runtime’s recommended defaults.

(Details vary by runtime; prefer the runtime docs over unofficial summaries.)

---

## Quick decision table

- “I’m using Python libraries” → prefer `safetensors` → [Run inference](./04_run_inference.md)
- “I’m using Ollama / llama.cpp / desktop apps” → prefer `GGUF` → [Run inference](./04_run_inference.md)
- “I’m using ComfyUI or diffusion GUIs” → usually `.safetensors` checkpoints/components → [Multimodal generation](./08_multimodal_generation.md)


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

