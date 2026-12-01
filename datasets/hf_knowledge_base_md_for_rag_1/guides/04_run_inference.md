# Run inference — browser widgets, Providers API, or local runtimes

**Goal:** Make “first inference” succeed quickly, then understand when to switch paths (API vs local vs deployment).

**Last reviewed:** 2026-03-04

---

## How this chapter fits

Once you have a candidate model, the next question is “where should I run it right now?” This chapter groups inference into three beginner-friendly lanes:

- **Browser** (widgets) for instant feedback
- **API** (Inference Providers) for a real integration without managing servers
- **Local** (vLLM / Ollama / GGUF via llama.cpp) for offline/privacy/dev workflows

If you are still choosing a model, start with [02 Model discovery & evaluation](./02_model_discovery_and_eval.md). If you’re confused about which file to download, read [03 Weights & formats](./03_weights_and_formats.md). If you want to share or operate inference, continue to [05 Deploy & ops](./05_deploy_and_ops.md).

---

## A beginner-friendly progression (recommended)

A path that avoids most early frustration:

1. Try the model in a widget (if available) to verify “this is the right model family”.
2. Call it through Providers for a minimal API integration.
3. Move to local servers only when you need offline, privacy, or repeatable dev latency.
4. Use Endpoints / Spaces when you need sharing, reliability, or production operations.

You can stop at any step—this is not a strict ladder.

---

## Three ways to run a model (in increasing control)

1. **Browser widgets** (fastest try)  
2. **Inference Providers** (serverless API; no servers)  
3. **Local runtimes** (your machine; privacy/offline; OpenAI-compatible servers)

---

## 1) Browser widgets (fast sanity check)

- What widgets are: [Model widgets](https://huggingface.co/docs/hub/en/models-widgets)
- Inference on model pages: [Models inference](https://huggingface.co/docs/hub/en/models-inference)

Use this when you’re still choosing a model.

---

## 2) Inference Providers (serverless API)

Providers are the default “first real API” path because you can call a model without running servers.

- Overview: [Inference Providers](https://huggingface.co/docs/inference-providers/en/index)
- First call: [First API call](https://huggingface.co/docs/inference-providers/guides/first-api-call)
- Task schemas (request formats): [Tasks index](https://huggingface.co/docs/inference-providers/tasks/index)
- Chat task schema: [Chat completion](https://huggingface.co/docs/inference-providers/tasks/chat-completion)

Billing/quota details change frequently—use official pricing pages:
- [Inference Providers pricing](https://huggingface.co/docs/inference-providers/en/pricing)

---

## 3) Local runtimes (vLLM / Ollama / GGUF via llama.cpp)

Local is useful for:
- offline or privacy-sensitive development,
- predictable dev latency,
- running a local OpenAI-style endpoint for your tools.

### vLLM (OpenAI-compatible server)
- Docs: [vLLM OpenAI-compatible server](https://docs.vllm.ai/en/stable/serving/openai_compatible_server/)

### Ollama (local runtime; OpenAI compatibility)
- Docs: [Ollama documentation](https://docs.ollama.com/)
- OpenAI compatibility: [Ollama OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility)
- Hub integration notes: [Use Ollama with any GGUF model on the Hub](https://huggingface.co/docs/hub/en/ollama)

### GGUF + llama.cpp ecosystem
- HF overview: [GGUF on the Hub](https://huggingface.co/docs/hub/en/gguf)
- Run with llama.cpp: [GGUF usage with llama.cpp](https://huggingface.co/docs/hub/en/gguf-llamacpp)

If you want managed hosting for GGUF, Endpoints can deploy a llama.cpp engine:
- [llama.cpp engine (Inference Endpoints)](https://huggingface.co/docs/inference-endpoints/en/engines/llama_cpp)

---

## Chat formatting note (important)

If your outputs look “weird”, confirm you are using the intended chat template:
- [Chat templates (Transformers)](https://huggingface.co/docs/transformers/en/chat_templating)

---

## Optional: minimal Python-first path (keep it tiny)

If you want a single official “Python entry point”, start with the Hub client docs and then follow their inference guides:
- [huggingface_hub guides](https://huggingface.co/docs/huggingface_hub/en/guides/overview)
- Inference guide: [Run Inference](https://huggingface.co/docs/huggingface_hub/en/guides/inference)

(Keep code version-agnostic; avoid pinning exact package versions.)

Next: when you want a shareable demo or production deployment:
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

