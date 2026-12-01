# Training & fine‑tuning — a safe ladder (AutoTrain → PEFT → TRL → Accelerate)

**Goal:** Provide a “next step ladder” after inference: from no-code/low-code to controlled training, with links to official docs.

**Last reviewed:** 2026-03-04

---

## How this chapter fits

Training and fine-tuning are powerful, but they are not always the first or cheapest way to get what you want. This chapter frames fine-tuning as one option in a broader toolbox: sometimes **better prompting**, **RAG**, or **a different base model** gets you to “good enough” faster.

If you’re still selecting a base model, see [02 Model discovery & evaluation](./02_model_discovery_and_eval.md). If you’re building a system that should answer from your own documents, you may want [07 Knowledge systems](./07_knowledge_systems.md) before you commit to training.

---

## A practical ladder (so you don’t over-commit)

A common, low-risk progression:

1. Start with an existing instruction-tuned model (no training).
2. Add retrieval (RAG) if your knowledge changes or is private.
3. Use PEFT/LoRA if you need style/format/behavior shifts without full retraining.
4. Consider full fine-tuning only when you have stable data, clear evaluation, and real constraints.

This ladder is a guideline—projects differ.

---

## The ladder (pick the first rung that fits)

1. **AutoTrain** (fast start, less control)  
2. **PEFT** (LoRA/adapters; practical fine-tuning)  
3. **TRL** (instruction tuning / preference tuning workflows)  
4. **Accelerate** (training infrastructure glue)

---

## AutoTrain (start here if you want the fastest path)

- AutoTrain docs: [AutoTrain](https://huggingface.co/docs/autotrain/index)

---

## PEFT (parameter-efficient fine-tuning)

- PEFT docs: [PEFT](https://huggingface.co/docs/peft/index)

---

## TRL (training recipes for alignment-style workflows)

- TRL docs: [TRL](https://huggingface.co/docs/trl/index)

---

## Accelerate (training launcher + multi-GPU plumbing)

- Accelerate docs: [Accelerate](https://huggingface.co/docs/accelerate/index)

---

## Data and evaluation pointers (keep it practical)

- Datasets library: [Datasets](https://huggingface.co/docs/datasets/index)
- Evaluate library: [Evaluate](https://huggingface.co/docs/evaluate/en/index)
- Leaderboards for “which model to start from”: [Leaderboards docs](https://huggingface.co/docs/leaderboards/en/index)

Next: if your goal is “answers from my documents”, you may not need fine-tuning first:
- [Knowledge systems](./07_knowledge_systems.md)


---

## Specialized community (optional): Unsloth

If you use Unsloth for fine-tuning (and its export helpers for local inference), this is the fastest place to get project-specific help:
- Docs: [Unsloth Docs](https://unsloth.ai/docs)
- Discord: [Unsloth Discord](https://discord.com/invite/unsloth)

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

