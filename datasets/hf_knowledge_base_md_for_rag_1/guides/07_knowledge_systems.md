# Knowledge systems — RAG, embeddings, agents, evaluation (link‑first)

**Goal:** Learn how “knowledge” workflows differ from fine‑tuning: instead of changing weights, you connect models to external data and tools.

**Last reviewed:** 2026-03-04

---

## How this chapter fits

“Knowledge systems” are the layer above a base model: embeddings, retrieval, reranking, tool use, and evaluation. This is where many real applications live, because it lets you build systems that stay accurate as your data changes.

If you mainly want to change the model’s behavior (tone, style, output format), start with [06 Training & fine-tune](./06_training_and_finetune.md). If you just want to run inference, see [04 Run inference](./04_run_inference.md). If you’re choosing an embedding model, leaderboards in [02 Model discovery & evaluation](./02_model_discovery_and_eval.md) are often the fastest way to shortlist.

---

## RAG vs fine-tuning (a simple rule)

- If the problem is “the model doesn’t know my up-to-date/private facts” → RAG is usually the first move.
- If the problem is “the model knows the facts but responds the wrong way” → fine-tuning or prompt/format changes may help.

Many successful systems do both: RAG for knowledge, PEFT for style/behavior.

---

## The mental model

- Fine‑tuning changes a model’s weights.
- RAG/agents connect a model to **retrieval** (documents) and/or **tools** (APIs), often without changing weights.

---

## RAG (retrieval-augmented generation)

Start with the HF overview and practical recipes:
- Cookbook index: [Open-Source AI Cookbook](https://huggingface.co/learn/cookbook/en/index)

If you need embeddings evaluation/discovery:
- Embeddings leaderboard: [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard)

---

## Agents (tool use, multi-step flows)

- Agents course (landing): [Agents Course](https://huggingface.co/agents-course)
- Course material (unit 0): [AI Agents Course introduction](https://huggingface.co/learn/agents-course/en/unit0/introduction)

---

## Evaluation (make “better” measurable)

- Evaluate library: [Evaluate](https://huggingface.co/docs/evaluate/en/index)
- Leaderboards overview (to find evaluation Spaces): [Leaderboards and Evaluations](https://huggingface.co/docs/leaderboards/en/index)

---

## When to stop and deploy

Once you have a workflow that works locally, deploy a demo or an API:
- [Deploy & ops](./05_deploy_and_ops.md)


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

