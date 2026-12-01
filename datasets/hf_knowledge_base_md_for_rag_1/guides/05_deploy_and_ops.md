# Deploy & ops — Spaces + Endpoints (plus troubleshooting “life hacks”)

**Goal:** Know when to deploy a Space vs an Endpoint, and have a reliable troubleshooting checklist when things break.

**Last reviewed:** 2026-03-04

---

## How this chapter fits

“Deploy” can mean two different things: **sharing a demo** and **serving a stable API**. HF supports both, but the simplest choice depends on your goal and constraints (cost, reliability, privacy, org policies). This chapter explains the decision points and gives you a practical troubleshooting frame.

If your focus is only “run a model somewhere”, read [04 Run inference](./04_run_inference.md) first. If you want to fine-tune instead of deploy, jump to [06 Training & fine-tune](./06_training_and_finetune.md).

---

## Deploy choice in one minute

- If you want a clickable demo with a UI → **Spaces** (quick share, fast iteration).
- If you want a managed, dedicated production API → **Inference Endpoints**.
- If you want serverless API calls without deploying hardware → **Inference Providers** (often used *instead of* deployment early on).

When cost/quotas/security is involved, keep your guidance link-first and follow official pages.

---

## Two deployment products, two typical motivations

### Spaces (host a demo app)

Spaces are best when you want a runnable UI, fast iteration, and a shareable link.

- Overview: [Spaces overview](https://huggingface.co/docs/hub/en/spaces-overview)
- Docs index: [Spaces docs](https://huggingface.co/docs/hub/en/spaces)
- Config reference (README YAML): [Spaces config reference](https://huggingface.co/docs/hub/en/spaces-config-reference)
- Faster iteration: [Spaces Dev Mode](https://huggingface.co/docs/hub/en/spaces-dev-mode)

### Inference Endpoints (dedicated managed deployment)

Endpoints are best when you need predictable ops, stable capacity, networking/security requirements, or production SLAs.

- Overview: [Inference Endpoints](https://huggingface.co/docs/inference-endpoints/en/index)
- About: [About Endpoints](https://huggingface.co/docs/inference-endpoints/en/about)

If you manage endpoints via Python:
- [Manage Endpoints with huggingface_hub](https://huggingface.co/docs/huggingface_hub/en/guides/inference_endpoints)

Billing and quotas are sensitive—link out:
- [Inference Endpoints pricing](https://huggingface.co/docs/inference-endpoints/en/pricing)

---

## Troubleshooting frame (use this every time)

### Bucket 1: Build
- Dependencies failing to install
- Missing system libs
- “works locally, fails in Space build logs”

### Bucket 2: Runtime
- Exceptions after startup
- Out-of-memory (RAM/VRAM)
- CUDA/library mismatches

### Bucket 3: HTTP/API
- Schema mismatch (wrong request format)
- Timeouts, 429 rate limits, 5xx errors
- Incorrect auth tokens

### Bucket 4: Platform
- Widespread regressions
- Outages or degraded performance

Start checks:
- Platform status: [Hugging Face Status](https://status.huggingface.co/)
- Changelog (recent changes): [Hugging Face Changelog](https://huggingface.co/changelog)
- Forums (someone probably hit it already): [Hugging Face Forums](https://discuss.huggingface.co/)

---

## “Life hacks” Q&A (link-first)

### Q1) My Space built, but the app crashes immediately.
Check the build logs vs runtime logs and classify it into Build vs Runtime first:
- [Spaces docs](https://huggingface.co/docs/hub/en/spaces)

### Q2) I get 401/403 errors from an API call.
Confirm token scope and whether the model is gated:
- Tokens: [User access tokens](https://huggingface.co/docs/hub/en/security-tokens)
- Gated models: [Gated models](https://huggingface.co/docs/hub/en/models-gated)

### Q3) I hit 429/rate limits or timeouts.
Treat it as an API design and quota problem; use official pricing/quota docs:
- Providers: [Inference Providers pricing](https://huggingface.co/docs/inference-providers/en/pricing)
- Endpoints: [Inference Endpoints pricing](https://huggingface.co/docs/inference-endpoints/en/pricing)

### Q4) I want one switch to route between Providers, Endpoints, and local servers.
Use a client that supports different base URLs and keep a stable request schema:
- Providers schema: [Chat completion](https://huggingface.co/docs/inference-providers/tasks/chat-completion)
- Local servers often expose OpenAI-compatible routes (vLLM/Ollama/llama.cpp): see [Run inference](./04_run_inference.md)

---

## Security notes (keep minimal; link out)

- Security overview: [Security](https://huggingface.co/docs/hub/en/security)
- Secrets scanning: [Secrets scanning](https://huggingface.co/docs/hub/en/security-secrets)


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

