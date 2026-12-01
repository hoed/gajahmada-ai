# Learn paths — courses, cookbook, and “what to study next”

**Goal:** Give a link-first “menu” of structured learning paths so readers can pick a track after they’ve done first inference.

**Last reviewed:** 2026-03-04

---

## How this chapter fits

The earlier chapters aim to get you to a concrete “first success” (pick a model → run it → understand the ecosystem map). This chapter is the next step: choose a structured track so that your learning doesn’t fragment across random links.

A simple way to use this page is: pick one primary track for 1–2 weeks, then come back and add a second track when you hit a real need (agents, diffusion, evaluation, etc.).

---

## One hub page that lists most courses

Start here and pick what matches your goal:
- [Hugging Face Learn](https://huggingface.co/learn)

---

## Recommended tracks (beginner-friendly)

### LLM basics + HF ecosystem workflow
- Start: [LLM Course (Chapter 0/1)](https://huggingface.co/learn/llm-course/en/chapter0/1)

### Practical recipes (copy, run, adapt)
- Index: [Open-Source AI Cookbook](https://huggingface.co/learn/cookbook/en/index)
- Source repo (for issues/updates): [huggingface/cookbook](https://github.com/huggingface/cookbook)

### Agents (tool use, multi-step)
- Landing: [Agents Course](https://huggingface.co/agents-course)
- Material: [AI Agents Course introduction](https://huggingface.co/learn/agents-course/en/unit0/introduction)

### Diffusion / image generation
- Start: [Diffusion Course (unit 0)](https://huggingface.co/learn/diffusion-course/en/unit0/1)

---

## Optional: external training tracks (only if you prefer structured platforms)

- Coursera (HF-branded): [Selecting the Right LLM with Hugging Face](https://www.coursera.org/learn/selecting-the-right-llm-with-hugging-face)

---

## How to choose a track quickly

- “I want to understand the ecosystem and do text inference” → LLM Course
- “I want runnable notebooks and practical glue code” → Cookbook
- “I want tool-using assistants” → Agents Course
- “I want images/video/audio generation” → Diffusion Course

If you’re unsure which models to start with before learning deeply:
- [Model discovery & evaluation](./02_model_discovery_and_eval.md)


---

## Specialized communities (optional)

If you want help quickly, pick the community based on **what you are doing**:

- HF product/platform questions (Hub / Spaces / Providers / Endpoints): start with [Hugging Face Forums](https://discuss.huggingface.co/) and then [Hugging Face Discord](https://discord.com/invite/hugging-face-879548962464493619).
- AI for Science collaboration and coordination (benchmarks, open challenges, scientific ML): [Hugging Science org page](https://huggingface.co/hugging-science) → [Hugging Science Discord](https://discord.com/invite/VYkdEVjJ5J).
- Fine-tuning performance workflows with Unsloth: [Unsloth Docs](https://unsloth.ai/docs) → [Unsloth Discord](https://discord.com/invite/unsloth).
- Robotics workflows with LeRobot (datasets/models/training/deployment): [LeRobot docs](https://huggingface.co/docs/lerobot/en/index) → [LeRobot Discord](https://discord.com/invite/s3KuuzsPFb).

Rule of thumb: check official docs first, then forums, then specialized Discords for project-specific questions.

---

## Specialized knowledge hubs (optional)

These are third-party “how-to” libraries that can complement HF docs, especially for text-to-image workflows. Use them as practical references, then validate settings in your own environment.

### Civitai (text-to-image community knowledge base)

Civitai is widely used for T2I workflow tips (prompts, samplers, LoRA usage, checkpoint selection). It can be especially useful if you’re working in GUI tools (ComfyUI / WebUIs).

- Article library (tips & guides): [Civitai Articles](https://civitai.com/articles)
- Model browser (checkpoints/LoRAs; always review licenses): [Civitai Models](https://civitai.com/models)

Practical safety note: community sites may include NSFW content or mixed licensing. Use content filters and always check the license/usage terms before reuse.


## Support & community

- Status: [Hugging Face Status](https://status.huggingface.co/)
- Forums: [Hugging Face Forums](https://discuss.huggingface.co/)
- Docs home: [Hugging Face Docs](https://huggingface.co/docs)
- Changelog: [Hugging Face Changelog](https://huggingface.co/changelog)
- Support: [Hugging Face Support](https://huggingface.co/support)
- Discord: [Hugging Face Discord](https://discord.com/invite/hugging-face-879548962464493619)


> **Version drift note:** The HF ecosystem changes quickly (Transformers/Gradio/Spaces runtimes and inference backends). This guide avoids pinning exact versions. If you hit mismatches, check official release and migration notes first.
>
> - [Transformers MIGRATION_GUIDE_V5.md](https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md)
> - [Transformers releases](https://github.com/huggingface/transformers/releases)
> - [Spaces Dev Mode](https://huggingface.co/docs/hub/en/spaces-dev-mode)

