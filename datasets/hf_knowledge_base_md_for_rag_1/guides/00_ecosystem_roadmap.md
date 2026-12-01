# Hugging Face ecosystem — How to start learning GenAI / ML (link‑first roadmap)

**Goal:** For first-time Hugging Face (HF) site visitors who are Python beginners (or non-coders), this folder gets you from “I don’t know what HF offers” to “I can pick a model, run inference (browser/API/local), and choose a next step (Spaces demo, RAG, fine‑tuning, evaluation).”

**Last reviewed:** 2026-03-04

---

## How to use this folder

Each Markdown file is designed to be **standalone** (it contains enough context to read it in isolation).  
This roadmap also includes **relative links** so you can navigate offline in one folder.

1. [01) Hub basics](./01_hub_basics.md)
2. [02) Model discovery & evaluation](./02_model_discovery_and_eval.md)
3. [03) Weights & formats (safetensors / GGUF / single-file vs folders)](./03_weights_and_formats.md)
4. [04) Run inference (widgets / Providers / local)](./04_run_inference.md)
5. [05) Deploy & ops (Spaces + Endpoints + troubleshooting)](./05_deploy_and_ops.md)
6. [06) Training & fine‑tuning](./06_training_and_finetune.md)
7. [07) Knowledge systems (RAG / embeddings / agents / evaluation)](./07_knowledge_systems.md)
8. [08) Multimodal generation (Diffusers + GUI ecosystem)](./08_multimodal_generation.md)
9. [09) Learn paths (courses, cookbook, “next steps”)](./09_learn_paths.md)

---

## The map in one paragraph

The HF Hub is where you **discover and version** assets: models, datasets, and demo apps called Spaces ([Hub docs](https://huggingface.co/docs/hub/en/index)).  
From there, you typically do two loops:

- **Discovery loop:** shortlist models using leaderboards and model cards → confirm license, formats, and constraints ([Leaderboards docs](https://huggingface.co/docs/leaderboards/en/index), [Model cards](https://huggingface.co/docs/hub/en/model-cards)).
- **Execution loop:** try quickly in the browser → call an API (Providers) → run locally (vLLM/Ollama/llama.cpp) → deploy (Spaces/Endpoints) as needed.

If you’re stuck on “which model should I try”, start with the Space search pages:
- [Spaces search: leaderboard (Trending)](https://huggingface.co/spaces?search=leaderboard&sort=trending)
- [Spaces filter: leaderboard tag](https://huggingface.co/spaces?filter=leaderboard)

---

## Suggested first week path (lightweight)

1. Learn the Hub mental model: [Hub basics](./01_hub_basics.md)
2. Learn how to shortlist models without guessing: [Model discovery & evaluation](./02_model_discovery_and_eval.md)
3. Understand formats so downloads make sense: [Weights & formats](./03_weights_and_formats.md)
4. Run one model end-to-end (browser → API or local): [Run inference](./04_run_inference.md)
5. Pick one “project-shaped” next step:
   - “I want a clickable demo” → [Deploy & ops](./05_deploy_and_ops.md)
   - “I want to improve a model” → [Training & fine‑tuning](./06_training_and_finetune.md)
   - “I want answers from my docs” → [Knowledge systems](./07_knowledge_systems.md)
   - “I want images/video/audio” → [Multimodal generation](./08_multimodal_generation.md)
6. When you want a structured learning track: [Learn paths](./09_learn_paths.md)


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

