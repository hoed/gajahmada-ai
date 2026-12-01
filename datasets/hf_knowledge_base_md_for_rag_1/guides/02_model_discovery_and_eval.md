# Model discovery & evaluation — leaderboards → model cards → shortlist

**Goal:** Learn a repeatable way to go from “I need a model good at X” to a small shortlist you can actually try, without guessing.

**Last reviewed:** 2026-03-04

---

## How this chapter fits

Beginners often get stuck before they even run anything: there are too many models, names are confusing, and “best” depends on your task. This chapter is a practical shortcut: use leaderboards as a **shortlisting tool**, then validate by reading model cards and doing a quick test run.

If you don’t yet understand how to read a repo page, start with [01 Hub basics](./01_hub_basics.md). If the shortlist includes GGUF or multiple weight variants and you don’t know what to download, read [03 Weights & formats](./03_weights_and_formats.md). When you’re ready to try candidates, move to [04 Run inference](./04_run_inference.md).

---

## What to record for each candidate (so you don’t lose context)

When you shortlist 2–3 models, keep a tiny note like:

- Model repo (exact name + revision/tag if given)
- Which leaderboard / metric led you to it (and what “good” meant)
- Prompt format / chat template assumptions
- Which weight file you tried (especially for GGUF quant levels)
- Where you ran it (browser / Providers / local)

This makes later debugging and comparisons much easier.

---

## The core loop

1. Pick an evaluation lens (chat preference? benchmarks? embeddings? safety? speed?).
2. Find candidates (often via Spaces leaderboards).
3. Map the candidate → HF model repo, then read the model card + license + file formats.
4. Try quickly (browser / Providers / local) before committing.

---

## Find leaderboards on Hugging Face (fast)

Start with official guidance:
- Leaderboards overview: [Leaderboards and Evaluations](https://huggingface.co/docs/leaderboards/en/index)
- How to choose the right leaderboard: [Finding the best leaderboard for your use case](https://huggingface.co/docs/leaderboards/en/leaderboards/finding_page)
- Curated hub: [Leaderboards and benchmarks collection](https://huggingface.co/collections/clefourrier/leaderboards-and-benchmarks)
- Aggregator UI: [OpenEvals — Find a leaderboard](https://huggingface.co/spaces/OpenEvals/find-a-leaderboard)

Then browse what’s active via Spaces search:
- [Spaces search: leaderboard (Trending)](https://huggingface.co/spaces?search=leaderboard&sort=trending)
- [Spaces filter: leaderboard tag](https://huggingface.co/spaces?filter=leaderboard)

---

## A “starter pack” of common leaderboards (examples)

Pick the category that matches your task:

- Open-weight text LLMs: [Open LLM Leaderboard](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard)
- Human preference (arena): [Arena Leaderboard](https://huggingface.co/spaces/lmarena-ai/arena-leaderboard)
- Embeddings for retrieval/RAG: [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
- Code LLMs: [BigCode models leaderboard](https://huggingface.co/spaces/bigcode/bigcode-models-leaderboard)
- Speech recognition: [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard)
- Vision-language (VLM): [Open VLM Leaderboard](https://huggingface.co/spaces/opencompass/open_vlm_leaderboard)

---

## Move from “leaderboard score” to “usable model”

### Step A: open the model repo and read the contract
- [Model cards](https://huggingface.co/docs/hub/en/model-cards)
- [Downloading models](https://huggingface.co/docs/hub/en/models-downloading)

### Step B: choose a file format that matches your runtime
- `safetensors` (Python-first): [Safetensors docs](https://huggingface.co/docs/safetensors/en/index)
- `GGUF` (local runtimes): [GGUF on the Hub](https://huggingface.co/docs/hub/en/gguf)

If formats confuse you, read:
- [Weights & formats](./03_weights_and_formats.md)

### Step C: validate prompt/chat formatting
Many “bad results” are really “wrong chat template”.

- Transformers chat templates: [Chat templates](https://huggingface.co/docs/transformers/en/chat_templating)

---

## Common gotchas

- Different leaderboards measure different things. Treat them as a shortlist generator, not truth.
- Some Spaces may error at runtime, but the Space repo (Files tab) often still documents methodology and datasets.
- Scores can shift with eval harness changes; check the leaderboard’s README and links.

Next: once you have 1–3 candidates, run them:
- [Run inference](./04_run_inference.md)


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

