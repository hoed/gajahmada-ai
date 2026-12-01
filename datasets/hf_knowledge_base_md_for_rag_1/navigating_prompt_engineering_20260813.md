# Navigating Prompt Engineering

## How to read a fast-moving ecosystem of guides, papers, tools, and model-specific advice

Prompt engineering is useful, but the surrounding field changes too quickly for any single list of “best practices” to stay universally correct.

> **Scope note:** this guide focuses on prompting for language models, multimodal language models, and agent systems. It does not try to cover image-, video-, music-, or voice-generation prompting as separate creative disciplines, although multimodal inputs inside LLM systems are included.

A technique can be valid for one model family, become unnecessary on another, interact with a chat template or tool interface, or be superseded by a stronger mechanism such as structured output, retrieval, code execution, or an evaluation harness.

The goal of this guide is therefore **not** to provide one perfect prompt template. It is to help you answer a more durable question:

> **When you find prompt-engineering advice, how should you decide what it means, how current it is, how far it probably transfers, and what to read or test next?**

The default workflow is:

```text
current official docs
        ↓
broad guide / taxonomy
        ↓
primary paper or implementation
        ↓
small task-specific eval
        ↓
keep / adapt / discard
```

A resource can be valuable even when it is no longer current as a recipe. Older material can still be useful for vocabulary, history, mechanisms, and hypothesis generation.

---

## How to use this guide

This guide has three reading layers:

1. **Find the right shelf:** identify whether your problem is prompting, evaluation, context, tools, output control, model behavior, or security.
2. **Choose the right source:** use current vendor documentation for current behavior, surveys for taxonomy, repositories for implementation, and Awesome lists for discovery.
3. **Verify on your system:** treat model-specific advice as a hypothesis until it survives your own task, model, version, and runtime.

If you are completely new, do not start by reading every technique. Use the beginner quickstart below, then learn evaluation early.

### Fast reading paths

| If you want to... | Read first |
|---|---|
| Improve a prompt you are using today | Sections 1, 2, 4, and 5 |
| Learn prompt engineering from scratch | Beginner quickstart below, then Sections 1, 5, and 20; use Section 12 later for technique history |
| Decide whether a prompt tip is outdated | Sections 2, 4, 10, and 11 |
| Build a reliable LLM application | Sections 5, 6, 7, and 8 |
| Build an agent | Sections 6, 7, 8, and 9 |
| Compare multiple model families | Sections 4, 10, and 11 |
| Study prompting as a research topic | Sections 10, 11, 13, and 14 |
| Find more resources when you do not know the vocabulary yet | Sections 3 and 15 |
| Turn prompting into a professional skill set | Sections 5, 6, 12, and 16; Section 16 is optional career context |

### Beginner quickstart

If you are starting from zero, the goal is not to memorize a catalog of prompt tricks. Learn one small loop:

```text
state the task clearly
        ↓
try representative examples
        ↓
observe the failures
        ↓
change the correct layer
        ↓
run the same examples again
```

#### First, know where you are prompting

The available control surface depends on the environment.

| Environment | What you usually control | What to remember |
|---|---|---|
| Consumer chat app | User messages, attachments, sometimes product-level tools/settings | Hidden system instructions and runtime behavior may be outside your control |
| API application | System/developer/user messages, parameters, schemas, tools, state policy | You own more of the interface and must test it as a system |
| Local/open-weight model | Weights, tokenizer, chat template, generation settings, serving runtime | Correct model-specific formatting can matter as much as visible wording |
| Agent framework | Messages plus tools, permissions, memory/state, orchestration, retries | The prompt is only one control surface inside a larger policy loop |

These are not quality levels. They are different experimental surfaces.

#### Start with an explicit job, not a magic template

A compact scaffold is enough:

```text
Task: What should be done?
Context: What information is necessary?
Constraints: What must or must not happen?
Output: What form should the result take?
```

Use only the fields you need. The labels are not magic keywords; their value is that they make missing assumptions visible.

#### Build a tiny eval before polishing the prose

Start with roughly 10–20 cases if that is all you have. Expand toward a more representative 20–50+ case set as the task becomes real.

Include a mix of:

- ordinary inputs;
- edge cases;
- ambiguous or incomplete inputs;
- cases that previously failed;
- inputs that resemble the real deployment distribution.

Do not tune only on examples you keep rereading while editing the prompt.

#### Worked example: support-ticket classification

Suppose the task is to classify a support ticket into `billing`, `account`, `bug`, or `other`.

A weak starting prompt might be:

```text
Classify this support ticket.
```

A better baseline makes the actual decision contract visible:

```text
Task: Classify the support ticket into exactly one label.
Labels: billing, account, bug, other.
Decision rule: Use other only when none of the first three labels fits.
Output: Return only the label.

Ticket:
{{ticket}}
```

Now run the same small case set.

If the model confuses two labels, improve the task definition or add discriminating examples. If the model knows the right label but occasionally emits invalid JSON, move that reliability problem to structured output or validation instead of endlessly rewording the instruction. If the ticket depends on account history the model never receives, retrieve the missing data. If the task remains beyond the model's capability, test a different model or consider post-training.

This one loop already teaches the durable part of prompting:

> **specify → measure → diagnose → change the correct lever → measure again**

### Operating principle

Treat a deployed prompting setup as more than a prompt string:

```text
task
+ model family and version
+ system/developer instructions
+ chat template / protocol
+ context
+ tool definitions
+ structured-output constraints
+ runtime / harness
+ evaluation method
= observed behavior
```

A useful prompt can transfer across systems. A **guarantee** usually does not.

---

## Scope and non-goals

This guide covers:

- language-model and agent-system prompting, including multimodal inputs to language models;
- how to choose among prompt-engineering guides;
- how to judge freshness and portability;
- current official prompting documentation from major model providers;
- cross-model learning resources and surveys;
- evaluation, regression testing, and prompt comparison;
- context engineering, RAG, tools, agents, and state;
- structured output and constrained generation;
- automatic prompt optimization;
- prompt sensitivity and robustness;
- human-in-the-loop prompting and workflow knowledge;
- security and prompt injection;
- discovery resources such as Awesome lists;
- adjacent professional roles.

This guide does **not** establish:

- a complete guide to creative prompting for standalone image, video, music, or speech-generation models;
- one universal prompt template;
- one universally best prompting technique;
- that a technique demonstrated on one model transfers to every model;
- that a higher benchmark score implies a better prompt for your application;
- that an LLM judge is an objective oracle;
- that prompt engineering can replace retrieval, validation, permissions, testing, or domain expertise;
- that an agent framework is necessary for a task that plain code or a simple prompt chain can solve.

---

# 1. Start by identifying the layer of the problem

When an LLM system fails, the first useful question is often not “How should I rewrite the prompt?”

Ask **what failed**.

| Failure | First place to look |
|---|---|
| The instruction is ambiguous | Prompt wording, examples, constraints |
| The model lacks current or supplied knowledge | Search, RAG, retrieval, supplied evidence |
| The output must match an exact machine contract | Structured output, grammar, schema, validator |
| Arithmetic or deterministic transformation is unreliable | Calculator, code execution, deterministic tool |
| The wrong tool is selected | Tool description, schema, routing, trace |
| Tool arguments are malformed | Tool schema, parser, model-specific protocol |
| Information is lost over many turns | Context/state management |
| The task drifts over a long session | Progress artifacts, handoff, stopping criteria |
| The model cannot reliably perform the task | Model choice, decomposition, post-training |
| The same prompt varies more than expected across runs | Sampling/decoding settings, model alias/version, nondeterminism, runtime |
| You cannot tell whether a change improved anything | Build the evaluation first |
| The system follows malicious instructions in retrieved data | Trust boundaries, prompt-injection defenses, permissions |

A compact rule:

> **Do not keep rewriting the prompt when the failure belongs to another layer.**

Useful examples of this shift include:

- [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
- [Google Gemini Structured Outputs](https://ai.google.dev/gemini-api/docs/structured-output)
- [Hugging Face Structured Outputs with Inference Providers](https://huggingface.co/docs/inference-providers/guides/structured-output)
- [Mistral Structured Outputs](https://docs.mistral.ai/studio-api/conversations/structured-output)

These mechanisms move part of the reliability problem from “please follow this format” into a machine-checkable contract.

---

## When prompting is not the next lever

Prompting is one optimization lever, not the owner of every failure.

| Problem | Often better next lever |
|---|---|
| Missing or changing knowledge | Retrieval, search, database/API access |
| Exact machine-readable format | Structured output, grammar, schema, validator |
| Arithmetic or deterministic transformation | Code, calculator, deterministic software |
| Persistent capability ceiling | Better-suited model, decomposition, post-training/fine-tuning |
| Stable domain behavior needed across many inputs | Fine-tuning/post-training may be worth evaluating |
| Security or permission boundary | Application controls, sandboxing, approvals, policy enforcement |

Useful adjacent maps:

- [OpenAI Model Optimization](https://developers.openai.com/api/docs/guides/model-optimization) — separates evals, prompt engineering, and fine-tuning as different levers.
- [Hugging Face Fine-tuning](https://huggingface.co/docs/transformers/training) — general training/fine-tuning entry point.
- [Meta Llama Fine-tuning](https://www.llama.com/docs/how-to-guides/fine-tuning/) — an example of moving repeated task-specific behavior from prompts into weights.

A useful rule is:

> **If the prompt is compensating for a missing capability, missing data, or missing system guarantee, ask whether that problem belongs somewhere else.**

# 2. Read prompting advice by source type

Different sources answer different questions.

| Source type | Best use | Typical shelf life | Main limitation |
|---|---|---:|---|
| Current vendor/model documentation | What this model/API expects now | Short to medium | Often model-specific |
| Migration guide / release notes | What changed between versions, defaults, or APIs | Very short to short | Easy to miss; may assume prior-version knowledge |
| Model card / tokenizer / chat-template docs | Exact interface and capability assumptions | Medium | May not explain general principles |
| Maintained cross-model guide | Vocabulary and learning path | Medium | Can contain examples from older generations |
| Survey / systematic review | Taxonomy, history, evidence map | Long | Weak as a current model recipe |
| Original paper | What was actually tested | Long | Often narrow models/tasks |
| GitHub repository | Implementation and current issues | Medium | Behavior can move quickly |
| Issue / discussion | Edge cases and failure reports | Short | Anecdotal unless reproduced |
| Awesome list | Discovery and vocabulary | Medium | Curation is not evidence |
| Blog/forum post | Practical clues and emerging patterns | Short | Quality and generality vary |
| Your eval suite | Decision for your actual system | As current as you keep it | Only covers what you test |

## A practical source ladder

When a claim matters, descend the ladder:

```text
"Someone says X works"
        ↓
What model/version/task?
        ↓
Current official documentation?
        ↓
Migration guide / release notes if versions changed?
        ↓
Original paper / repository / implementation?
        ↓
Known issues or contradictory evidence?
        ↓
Can I run a small representative eval?
```

Do not demand the same kind of evidence for every purpose.

A community post can be excellent for **discovering a failure mode**.  
It is weaker evidence for **a universal causal claim**.

An old survey can be excellent for **taxonomy**.  
It is weaker evidence for **how to prompt the newest reasoning model**.


### Evidence labels used in this guide

When evidence weight could be confused, read sources using four rough labels:

- **Current official** — current provider/model documentation, release notes, migration guides, standards.
- **Foundational** — older primary work that established a concept or research line.
- **Emerging research** — recent preprint, new benchmark, or limited experimental result that is useful but not yet a universal recipe.
- **Implementation clue** — repository, issue, trace, or discussion that reveals what systems do in practice.

A recent preprint should usually enter the **source map** before it enters the beginner path. Promote it into a general rule only when the claim is replicated, mechanism-backed, supported across materially different systems, or independently aligned with current primary documentation.

---

# 3. Broad learning maps and discovery resources

These are useful when you do not yet know what terms to search for.

## Broad guides

- [DAIR.AI Prompt Engineering Guide](https://www.promptingguide.ai/) — broad practical map of prompting techniques, papers, applications, and newer context/agent material.
- [DAIR.AI Prompt Engineering Guide on GitHub](https://github.com/dair-ai/prompt-engineering-guide) — source repository and navigation.
- [Hugging Face Prompt Engineering](https://huggingface.co/docs/transformers/en/tasks/prompting) — practical prompting with modern instruction-tuned models and chat templates.
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course) — foundation-model basics, tokenization, generation, fine-tuning, and ecosystem concepts.
- [Hugging Face Agents Course](https://huggingface.co/learn/agents-course) — agent loops, tools, frameworks, observability, and evaluation.
- [Hugging Face Context Course](https://huggingface.co/learn/context-course) — context management, Skills, MCP, hooks, agent loops, and long-running context concerns.

## Awesome lists

Use these as **indexes**, not authorities.

- [Awesome Prompt Engineering](https://github.com/promptslab/awesome-prompt-engineering)
- [Awesome Context Engineering](https://github.com/Meirtz/Awesome-Context-Engineering)
- [Awesome Evals](https://github.com/benchflow-ai/awesome-evals)
- [GitHub Prompt Engineering topic](https://github.com/topics/prompt-engineering)

A good discovery workflow is:

```text
Awesome list
    ↓
unknown technique / project / term
    ↓
official docs or original repo
    ↓
paper / benchmark / issues
    ↓
your own test
```

---

# 4. Current model-provider guidance

If you are using a particular model **today**, start with that provider's current documentation before applying a generic prompt recipe.

This matters because prompting guidance can differ between model families and even between generations from the same provider.

For volatile provider-specific behavior, pair usage documentation with **release notes, changelogs, migration guides, or deprecation notices**. Current docs explain how to use the system; change logs explain why an older recipe may have stopped being current.

## OpenAI

Start with:

- [Prompting](https://developers.openai.com/api/docs/guides/prompting)
- [Prompt engineering](https://developers.openai.com/api/docs/guides/prompt-engineering)
- [Model guidance](https://developers.openai.com/api/docs/guides/latest-model)
- [Reasoning models](https://developers.openai.com/api/docs/guides/reasoning)
- [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
- [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)
- [Model optimization](https://developers.openai.com/api/docs/guides/model-optimization)
- [Changelog](https://developers.openai.com/api/docs/changelog)
- [Deprecations](https://developers.openai.com/api/docs/deprecations)

Historical or model-family-specific material can still be useful:

- [GPT-4.1 Prompting Guide](https://developers.openai.com/cookbook/examples/gpt4-1_prompting_guide)

The important lesson is not that one guide is “right” and another is “wrong.” They may be describing **different model classes**.

For example, reasoning-model guidance may recommend simpler/direct prompts where an older non-reasoning model guide recommended more explicit planning scaffolds.

## Anthropic

Useful current sources include:

- [Prompt engineering overview](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview)
- [Prompting best practices](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices)
- [Model migration guide](https://platform.claude.com/docs/en/about-claude/models/migration-guide)
- [Release notes](https://platform.claude.com/docs/en/release-notes/overview)
- [Building Effective AI Agents](https://www.anthropic.com/engineering/building-effective-agents)
- [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- [Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents)
- [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- [Equipping agents for the real world with Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)
- [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)
- [Code execution with MCP](https://www.anthropic.com/engineering/code-execution-with-mcp)
- [Advanced tool use](https://www.anthropic.com/engineering/advanced-tool-use)

These sources are particularly useful for seeing how prompt engineering expands into **context, tools, evaluation, and harness design**.

## Google Gemini

Useful current sources include:

- [Prompt design strategies](https://ai.google.dev/gemini-api/docs/prompting-strategies)
- [What's new in Gemini 3.5 Flash](https://ai.google.dev/gemini-api/docs/whats-new-gemini-3.5)
- [Models and version aliases](https://ai.google.dev/gemini-api/docs/models)
- [Release notes](https://ai.google.dev/gemini-api/docs/changelog)
- [Thinking](https://ai.google.dev/gemini-api/docs/thinking)
- [Function calling](https://ai.google.dev/gemini-api/docs/function-calling)
- [Structured outputs](https://ai.google.dev/gemini-api/docs/structured-output)
- [Tools](https://ai.google.dev/gemini-api/docs/tools)

The Gemini documentation explicitly treats prompt guidance as **iterative starting points**, not timeless recipes.

## Mistral

Useful sources include:

- [Prompting](https://docs.mistral.ai/studio-api/conversations/chat-completion/prompting)
- [Chat completions](https://docs.mistral.ai/studio-api/conversations/chat-completion)
- [Function calling](https://docs.mistral.ai/studio-api/conversations/function-calling)
- [Structured outputs](https://docs.mistral.ai/studio-api/conversations/structured-output)
- [Agents](https://docs.mistral.ai/studio-api/agents/introduction)
- [Mistral Cookbooks](https://docs.mistral.ai/resources/cookbooks)
- [Tokenization deep dive](https://docs.mistral.ai/resources/cookbooks/concept-deep-dive-tokenization-readme)
- [Release notes](https://docs.mistral.ai/resources/release-notes)

The tokenization material is useful when you want to understand how control tokens, templates, and tool-calling formats become part of observable model behavior.

## DeepSeek

Useful sources include:

- [DeepSeek API documentation](https://api-docs.deepseek.com/)
- [Models & Pricing](https://api-docs.deepseek.com/quick_start/pricing)
- [Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode/)
- [JSON Output](https://api-docs.deepseek.com/guides/json_mode/)
- [Responses API](https://api-docs.deepseek.com/guides/responses_api)
- [Change Log](https://api-docs.deepseek.com/updates)

DeepSeek's current API is a particularly useful migration example. Model aliases can move to newer dated revisions, older model names can be retired, and OpenAI- or Anthropic-compatible endpoints can still differ in supported parameters and state semantics. Check the current model table and compatibility notes instead of assuming that an older recipe or a familiar SDK defines the behavior.

## Qwen

For Qwen, model-family and agent/tool guidance is often distributed across model cards, blogs, and Qwen Code documentation.

Useful starting points:

- [Qwen3: Think Deeper, Act Faster](https://qwenlm.github.io/blog/qwen3/)
- [Qwen Code documentation](https://qwenlm.github.io/qwen-code-docs/en/)
- [Qwen Code model providers](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/model-providers/)
- [Qwen Code MCP servers](https://qwenlm.github.io/qwen-code-docs/en/developers/tools/mcp-server/)
- [Qwen Code updates](https://qwenlm.github.io/qwen-code-docs/en/blog/updates/)

When using open-weight models through Hugging Face, also check the exact model's tokenizer, `config.json`, and chat template instead of assuming a family-wide protocol.

## Gemma and open-weight protocol examples

Open-weight models make an important point unusually visible: **the model interface is part of the prompt**.

Useful current examples:

- [Gemma 4 Prompt Formatting](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4)
- [Function calling with Gemma 4](https://ai.google.dev/gemma/docs/capabilities/text/function-calling-gemma4)
- [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- [Hugging Face Chat Templates](https://huggingface.co/docs/transformers/chat_templating)

Gemma 4 uses explicit control tokens for roles, reasoning, and function-calling structure. The practical lesson is broader than Gemma: when a model expects a particular template or protocol, manually copying the visible text of a prompt may not reproduce the same input.

For open-weight work, inspect the exact revision of:

```text
model weights
+ tokenizer
+ chat template
+ generation configuration
+ tool-calling / response parser
+ serving runtime
```

A family name alone is often not enough to define the interface.


## Meta Llama

Useful current sources include:

- [Llama model cards and prompt formats](https://www.llama.com/docs/model-cards-and-prompt-formats/)
- [Llama 4 prompt format](https://www.llama.com/docs/model-cards-and-prompt-formats/llama4/)
- [Versioning, updates, and migration](https://www.llama.com/docs/deployment/versioning/)
- [Fine-tuning](https://www.llama.com/docs/how-to-guides/fine-tuning/)

Llama is useful in this map because open-weight deployments expose model-family prompt formats, multilingual and multimodal capabilities, tool-calling conventions, and migration concerns that hosted chat interfaces can hide.

## Cohere

Useful current sources include:

- [Text Generation Tutorial](https://docs.cohere.com/docs/text-generation-tutorial)
- [Tool use overview](https://docs.cohere.com/docs/tool-use-overview)
- [Structured Outputs](https://docs.cohere.com/docs/structured-outputs)
- [OpenAI compatibility API](https://docs.cohere.com/docs/compatibility-api)
- [Release notes](https://docs.cohere.com/changelog)

Cohere is a useful example of why API generation, tool use, and structured output should be read together rather than treated as independent prompt tricks.

## xAI

Useful current sources include:

- [Generate Text](https://docs.x.ai/developers/model-capabilities/text/generate-text)
- [Reasoning](https://docs.x.ai/developers/model-capabilities/text/reasoning)
- [Function Calling](https://docs.x.ai/developers/tools/function-calling)
- [Structured Outputs](https://docs.x.ai/developers/model-capabilities/text/structured-outputs)
- [Responses API vs. Chat Completions](https://docs.x.ai/developers/model-capabilities/text/comparison)
- [Release notes](https://docs.x.ai/developers/release-notes)

xAI's current documentation is a useful reminder that the API itself can carry state, tool semantics, and typed output behavior. An OpenAI-compatible surface can make integration easier without making two model families behaviorally interchangeable.

---

# 5. Evaluation: the skill that keeps prompting honest

If you learn one thing immediately after basic prompting, learn evaluation.

A prompt can look cleaner and produce a nicer demonstration while silently regressing edge cases.

## Useful evaluation resources

### Practical guides

- [OpenAI Evaluation Best Practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)
- [Anthropic: Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- [Hugging Face: LLM-as-a-Judge Cookbook](https://huggingface.co/learn/cookbook/llm_judge)
- [LangSmith Evaluation](https://docs.langchain.com/langsmith/evaluation)
- [LangSmith: Evaluate a complex agent](https://docs.langchain.com/langsmith/evaluate-complex-agent)

### Open-source evaluation frameworks

- [Promptfoo](https://github.com/promptfoo/promptfoo) — compare prompts/models, build regressions, red-team applications.
- [Inspect AI](https://inspect.aisi.org.uk/) — evaluation framework from the UK AI Security Institute and Meridian Labs; supports coding, agents, reasoning, behavior, multimodal tasks, and model-graded evals.
- [Inspect AI on GitHub](https://github.com/UKGovernmentBEIS/inspect_ai)
- [Inspect Evals](https://github.com/UKGovernmentBEIS/inspect_evals)
- [Hugging Face Lighteval](https://huggingface.co/docs/lighteval/en/index)
- [Hugging Face Lighteval GitHub](https://github.com/huggingface/lighteval)
- [EleutherAI LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)

## What to evaluate

For a simple prompt:

| Dimension | Question |
|---|---|
| Task success | Did it actually do the task? |
| Factuality | Are claims supported? |
| Format | Does it satisfy the contract? |
| Robustness | Does harmless wording variation break it? |
| Consistency | Does repeated execution remain acceptable? |
| Cost | How many tokens/tool calls? |
| Latency | Is it fast enough? |
| Human usefulness | Is it useful to the target user? |

For an agent, add:

- tool selection;
- tool arguments;
- stopping behavior;
- recovery from tool failures;
- redundant exploration;
- permission boundaries;
- handoffs;
- context growth;
- final state changes.

### Treat an eval score as an estimate, not an engraved property

A benchmark score is produced by a sample, a prompt/protocol, a grader, a model/runtime configuration, and often stochastic generation. Small score differences can be much less stable than they look.

Useful references:

- [NIST AI 800-3: Expanding the AI Evaluation Toolbox with Statistical Models](https://www.nist.gov/publications/expanding-ai-evaluation-toolbox-statistical-models) — formalizes evaluation assumptions and measurement targets, including variance and item difficulty.
- [Brittlebench](https://arxiv.org/abs/2603.13285) — reports that semantics-preserving prompt perturbations can materially change absolute scores and model rankings.
- [When Benchmarks Age](https://arxiv.org/abs/2510.07238) — shows that factuality benchmark labels can themselves become stale as the world changes.

For decisions that depend on small differences, look beyond one point estimate:

- inspect per-case failures;
- repeat runs when generation is variable;
- report uncertainty, confidence intervals, or at least observed spread when practical;
- distinguish statistical difference from operational importance;
- re-check labels whose truth can change over time.

A leaderboard number is evidence about a tested configuration under a protocol, not a timeless scalar attached to a model.

### Citation checks are measurements too

A retrieved source or attached citation is not automatically evidence that the nearby claim is supported. Citation attribution has its own failure modes, and the verifier used to judge citation support can change the measured error rate.

Recent research such as [Evaluating and Guarding Citation Faithfulness in Agentic Scientific Synthesis](https://arxiv.org/abs/2607.20527) is useful here because it treats citation verification itself as an instrument that needs validation.

A practical chain is:

```text
source discovered
→ source fetched/read
→ claim located or derived
→ citation attached
→ citation-support check
```

Do not collapse those stages into “has a citation.”

### Choose the unit of evaluation before interpreting a score

For a plain language task, evaluating the model and prompt may be enough. For an agent, the measured unit is often closer to:

```text
model
+ prompt and system instructions
+ tool surface
+ context/state policy
+ harness/control loop
+ environment
+ inference and retry budget
+ evaluator
= observed agent performance
```

Do not silently attribute an end-to-end system result to the base model. If you want to compare models, hold as many non-model variables fixed as practical. If you want to compare products or complete agents, report the configuration as the evaluated unit.

Recent diagnostic work such as [Harness-Bench](https://arxiv.org/abs/2605.27922) finds substantial variation across model–harness pairings and argues for reporting capability at the configuration level. Treat such 2026 benchmark work as emerging evidence, but the practical lesson is already useful: **decide what system you are actually measuring before drawing causal conclusions from the score**.

## Minimal prompt-regression loop

```text
representative cases
      ↓
baseline prompt
      ↓
run and save outputs
      ↓
label failures
      ↓
change one variable
      ↓
rerun same cases
      ↓
compare gains and regressions
```

Avoid optimizing only on examples you used to invent the prompt. Keep a holdout or at least a set of cases you did not inspect during every edit.

---

## Build eval cases from the task, not from the prompt

A useful eval set is not just a pile of convenient examples. It should represent the decisions the deployed system will actually face.

Include, where relevant:

- common/ordinary cases;
- edge cases and rare but costly failures;
- ambiguous or underspecified inputs;
- cases with missing or conflicting evidence;
- known historical failures;
- realistic language/style variation;
- cases held out from prompt development;
- time-sensitive cases whose labels may need future maintenance.

For small experiments, 20–50 well-chosen cases can already reveal regressions. For production claims, scale the set and sampling strategy to the real risk and input distribution.

The important distinction is:

> **Representative cases test the task. Convenient cases test your demo.**

# 6. Context engineering: when the prompt stops being the whole input

A modern LLM often receives far more than one user message.

The model may see:

- system and developer instructions;
- conversation history;
- retrieved documents;
- tool descriptions;
- tool results;
- memory;
- state summaries;
- files;
- task metadata;
- previous decisions;
- handoff artifacts.

Useful sources:

- [Anthropic: Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- [Hugging Face Context Course](https://huggingface.co/learn/context-course)
- [Hugging Face: The Agentic Loop Deep Dive](https://huggingface.co/learn/context-course/unit6/agent-loop)
- [A Survey of Context Engineering for Large Language Models](https://arxiv.org/abs/2507.13334)
- [Awesome Context Engineering](https://github.com/Meirtz/Awesome-Context-Engineering)

A useful progression is:

```text
one-shot
   → prompt design

multi-turn
   → context management

long-running
   → state, compaction, persistence, handoff

agentic
   → tools, observations, traces, permissions
```

## Context is not the same as “put everything in the window”

A larger context window does not guarantee better use of information.

Useful background:

- [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)

In practice, often prefer:

- retrieval;
- selective file loading;
- summaries with provenance;
- structured state;
- progress notes;
- compact handoffs;
- explicit deletion of stale context.

## Search is evidence acquisition, not adjudication

Search is extremely useful for freshness, discovery, documentation, repositories, papers, issues, and public reports. It does not turn retrieved text into truth automatically.

Keep these stages separate:

```text
discover
→ fetch / render
→ inspect
→ date/version check
→ compare evidence
→ verify the claim
```

A failure at one stage does not imply failure at the others.

| Observation | What it does **not** prove |
|---|---|
| No search result | That the information does not exist |
| Search snippet exists | That the current page can be fetched or rendered |
| Fetch failed | That the source is false or nonexistent |
| 403 / permission failure | That repeated retries will help |
| 429 / rate limit | That the source is permanently unavailable |
| JavaScript shell / partial HTML | That the visible browser page contains no more information |
| CAPTCHA / bot challenge | That bypassing the site's access control is appropriate |
| Retrieved evidence | That the evidence is current, independent, or correct |

Google documents crawling, rendering, and indexing as distinct stages for JavaScript sites; see [JavaScript SEO basics](https://developers.google.com/search/docs/crawling-indexing/javascript/javascript-seo-basics). HTTP semantics also distinguish authorization failures and temporary rate limits; for `429 Too Many Requests`, servers may provide `Retry-After` guidance ([RFC 6585 §4](https://datatracker.ietf.org/doc/html/rfc6585#section-4)).

Practical fallbacks include:

1. try the canonical page or a stable alternate representation such as raw text, repository source, API docs, release notes, or a PDF;
2. use an allowed browser/manual path when rendering is necessary;
3. respect authentication, robots/access controls, rate limits, and retry guidance;
4. look for independent authoritative sources if one representation is unavailable;
5. if the evidence remains inaccessible, label the gap rather than converting it into a factual conclusion.

### More search is not always more evidence

Search can improve answer accuracy while still becoming counterproductive. [Over-Searching in Search-Augmented Large Language Models](https://arxiv.org/abs/2601.05503) reports unnecessary search, noisy-retrieval effects, and poorer abstention on unanswerable queries. Research on [agentic abstention](https://arxiv.org/abs/2606.28733) similarly treats “when to stop acting” as a sequential reliability problem.

Use a stopping rule based on information gain rather than search count alone:

> What new evidence, distinction, or test could the next search add — and what result would change the decision?

Also remember that retrieval can surface **conflicting or outdated evidence**. Retrieval increases the evidence available to the system; it does not adjudicate timestamps, source authority, causal relevance, or contradictions for you.

## Production note: prompt layout can affect cost and latency through caching

This is a production concern, not a beginner prerequisite. Context placement can have an economic effect even when semantics are unchanged. Current provider caching systems reuse repeated prompt prefixes, so stable material placed before rapidly changing material can improve cache reuse.

- [OpenAI Prompt Caching](https://developers.openai.com/api/docs/guides/prompt-caching) documents exact-prefix caching and explicit cache breakpoints for GPT-5.6-and-later families.
- [Anthropic Prompt Caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) similarly caches prompt prefixes with provider-specific breakpoints and lifetimes.

Do not turn this into a universal “always put static text first” prompt rule. **Semantic quality and caching economics are different objectives.** Measure both, and re-check provider/version-specific caching behavior during migrations.

## The effective prompt can be multimodal

Modern systems may receive more than text:

```text
instructions
+ text
+ images / screenshots
+ PDFs
+ audio / video
+ tool descriptions and results
+ state
= effective model input
```

For example, the [Gemini API image-understanding guide](https://ai.google.dev/gemini-api/docs/image-understanding) explicitly treats text, image, audio, and video as multimodal prompting inputs.

This changes both evaluation and security. A visually embedded instruction, a screenshot, a PDF annotation, or UI state can influence behavior even when the text prompt is unchanged. When multimodal inputs matter, record them as part of the experiment and treat untrusted media as another instruction-injection surface.

## Context can create local conventions

A token, label, number, tuple, or short alias can acquire useful meaning from the surrounding demonstrations or earlier turns. That does **not** show that the symbol has the same intrinsic control meaning in a fresh context, in another model, or at another point on a numerical scale.

In-context-learning research explicitly studies arbitrary and remapped labels, including numeric symbols. Useful starting points include:

- [Label Words as Local Task Vectors in In-Context Learning](https://arxiv.org/abs/2406.16007)
- [Localizing Task Recognition and Task Learning in In-Context Learning](https://arxiv.org/abs/2509.24164)

A practical control set for a supposed compact “control code” is:

```text
defined mapping in context
vs.
fresh context with the code alone
vs.
reversed mapping
vs.
arbitrary non-numeric aliases
```

If only the first condition works, the safer interpretation is **context-grounded shorthand**, not a native model parameter or calibrated internal axis.

## Context order is a protocol variable

Context is a sequence, not an unordered database. Premise order, demonstration order, evidence arrival, and revisiting can change what the model does.

Useful references include:

- [Premise Order Matters in Reasoning with Large Language Models](https://proceedings.mlr.press/v235/chen24i.html)
- [Order Matters: Rethinking Prompt Construction in In-Context Learning](https://arxiv.org/abs/2511.09700)

Do not turn this into a new superstition such as “always put X first.” Instead, when order could matter, test a few controlled variants: shuffle, reverse, move critical evidence, or re-present evidence after an intervening step.

## Updating memory is not the same as repairing state

Long-running systems can retrieve a newer fact and still continue reasoning from an older premise elsewhere. A correction may need to invalidate or regenerate dependent summaries, decisions, plans, or cached state.

Two useful 2026 research directions are:

- [STALE: Can LLM Agents Know When Their Memories Are No Longer Valid?](https://arxiv.org/abs/2605.06527)
- [Self-Correcting Long-Horizon Search Agents via Tree-Structured Memory](https://arxiv.org/abs/2608.10676)

These are emerging research, not universal production recipes. The durable design question is simpler:

> **When evidence changes, what downstream state depended on it, and how will that state be revised, invalidated, or re-verified?**

## A handoff is a state contract, not a transcript

For work that spans context windows, sessions, agents, or people, copying the entire conversation is rarely the most useful recovery strategy. A better handoff makes the **current executable state** easy to reconstruct.

A compact handoff often needs: 

- the current goal and scope;
- the authoritative current artifact, branch, or state pointer;
- what is completed and what evidence supports it;
- what remains uncertain, untested, or explicitly not started;
- the next action — or an explicit decision gate when no next action has been selected;
- model, runtime, data, or artifact revisions when exact identity matters;
- stop conditions and important “do not automatically do this” boundaries;
- a short read order, with deeper logs or archives loaded only when needed.

Two distinctions prevent many continuity errors:

> **Presence is not status.** A file, candidate, experiment, or old summary being present does not make it current, validated, promoted, or recommended.

> **Conversation memory is not the same as application state.** Chat history, tool/runtime state, durable project state, and evidence archives may need different persistence and retrieval rules.

Anthropic's long-running-agent work uses progress artifacts and structured handoffs across fresh context windows, while the OpenAI Agents SDK separately exposes session history and serializable run/application state. These are implementation-specific examples of a broader principle: decide explicitly **what must survive a context turnover, which artifact is authoritative, and what should be retrieved only on demand**.

Useful sources:

- [Anthropic: Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
- [Anthropic: Harness design for long-running application development](https://www.anthropic.com/engineering/harness-design-long-running-apps)
- [OpenAI Agents SDK: Sessions](https://openai.github.io/openai-agents-python/sessions/)
- [OpenAI Agents SDK: Context management](https://openai.github.io/openai-agents-python/context/)

---

# 7. Tools and agents: prompting becomes action selection

Once a model can act, prompting affects more than prose.

An instruction can influence:

- whether the model searches;
- which tool it selects;
- how many times it retries;
- what arguments it sends;
- whether it delegates;
- whether it stops.

Useful sources:

- [Anthropic: Building Effective AI Agents](https://www.anthropic.com/engineering/building-effective-agents)
- [Anthropic: Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents)
- [Hugging Face Agents Course](https://huggingface.co/learn/agents-course)
- [Hugging Face: Introduction to Agentic Frameworks](https://huggingface.co/learn/agents-course/unit2/introduction)
- [Google Gemini Function Calling](https://ai.google.dev/gemini-api/docs/function-calling)
- [Mistral Function Calling](https://docs.mistral.ai/studio-api/conversations/function-calling)
- [DeepSeek Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode/)
- [Qwen Code MCP servers](https://qwenlm.github.io/qwen-code-docs/en/developers/tools/mcp-server/)

## Multi-agent verification: protect independence before coupling

Adding more agents does not automatically create independent verification. Agents can share model lineage, evidence, prompts, retrieved sources, and social/contextual biases.

When multiple agents are being used for reliability rather than simple parallel throughput, consider:

- obtaining independent first judgments before agents see each other;
- routing genuinely different evidence or tools when diversity is useful;
- preserving dissent instead of overwriting it with the final consensus;
- comparing arguments before exposing identity or status when identity is not task-relevant;
- using disagreement as a trigger for stronger verification, not merely another round of voting;
- recording which agents or sources were actually independent.

Current evidence is still task- and protocol-dependent. Two useful references are [Anthropic's 2026 study of emerging multi-agent failure patterns](https://www.anthropic.com/research/multiagent-systems) and the ACL 2026 paper [When Identity Skews Debate](https://aclanthology.org/2026.acl-long.650/), which reports identity-driven bias in multi-agent debate and studies anonymization as a mitigation. [Minority Sentinel](https://arxiv.org/abs/2606.29270) is a newer preprint exploring when majority voting can suppress a correct minority under correlated errors.

The general lesson is not “always use debate.” It is:

> **Count independent epistemic channels, not just agent instances.**

## Start simple

A useful decision tree:

```text
Can one prompt solve it reliably?
├─ yes → stop
└─ no
   ↓
Can deterministic code solve the weak part?
├─ yes → use code/tool
└─ no
   ↓
Can a fixed workflow solve it?
├─ yes → use a workflow
└─ no
   ↓
Does the task genuinely require dynamic decisions?
├─ yes → consider an agent
└─ no → keep the simpler system
```

Agent frameworks are useful abstractions when the workflow is genuinely dynamic. They are not automatically an upgrade over plain code.

---

# 8. Structured output, constrained generation, and typed interfaces

If downstream software needs a contract, prefer enforcement mechanisms over increasingly emphatic prose.

## Provider mechanisms

- [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
- [Google Gemini Structured Outputs](https://ai.google.dev/gemini-api/docs/structured-output)
- [Hugging Face Structured Outputs](https://huggingface.co/docs/inference-providers/guides/structured-output)
- [Mistral Structured Outputs](https://docs.mistral.ai/studio-api/conversations/structured-output)

## Open-source libraries

- [Guidance](https://github.com/guidance-ai/guidance) — interleave generation, control flow, and constrained generation.
- [Outlines](https://github.com/dottxt-ai/outlines) — structured generation with regex, JSON schema, grammars, and model backends.
- [Instructor](https://github.com/567-labs/instructor) — typed structured extraction with validation/retries around model APIs.
- [LMQL](https://github.com/eth-sri/lmql) — programming language for constrained and controlled LLM interaction.
- [DSPy](https://github.com/stanfordnlp/dspy) — declarative LM programs with optimizable prompts/weights.

A useful separation:

```text
semantic correctness
≠ syntactic validity
≠ schema validity
≠ safe execution
```

Structured output can guarantee a shape while the contents are still wrong.

---

# 9. Security: prompt injection is not solved by a stronger system prompt

As LLMs gain retrieval, tools, memory, and write/execute permissions, prompt injection becomes a system-security problem.

Useful sources:

- [OWASP LLM Prompt Injection Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)
- [OWASP GenAI LLM Top 10](https://genai.owasp.org/)
- [OWASP Top 10 for Agentic Applications](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/)
- [OWASP AI Agent Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html)
- [OWASP Agentic Skills Top 10](https://owasp.org/www-project-agentic-skills-top-10/)
- [MCP Security Best Practices](https://modelcontextprotocol.io/specification/draft/basic/security_best_practices)
- [Systematic Study of Memory Poisoning Attacks](https://arxiv.org/abs/2606.04329)
- [Sleeper Memory Poisoning](https://arxiv.org/abs/2605.15338)
- [MCP Tools specification](https://modelcontextprotocol.io/specification/latest/server/tools)

Security questions belong outside ordinary prompt optimization:

- What data is trusted?
- What instructions are authoritative?
- What resources can a tool access?
- What requires approval?
- What is validated before execution?
- Can retrieved text change permissions?
- Can a model output reach a shell, browser, database, or filesystem?
- What is logged and auditable?

Do not treat “ignore malicious instructions” as a complete security boundary.

---

## Sensitive data, retention, and logging are separate boundaries

Prompt quality does not answer whether data should be sent to a model or tool in the first place.

Before supplying confidential data, personal data, credentials, customer records, or proprietary documents, check the **current product/API policy and your own organizational requirements** for:

- storage and retention;
- training/data-use policy;
- logs and traces;
- prompt caching or persisted conversation state;
- files and hosted execution environments;
- third-party tools, connectors, and MCP servers;
- deletion and residency requirements.

Useful current examples:

- [OpenAI: Data controls in the OpenAI platform](https://developers.openai.com/api/docs/guides/your-data)
- [Anthropic: API and data retention](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention)

Provider policies can change and differ by endpoint, feature, account agreement, and deployment mode. Treat data governance as a separate system boundary, not as a prompt-writing problem.

## Persistent memory writes are privileged state changes

Long-term memory creates a write boundary as well as a retrieval boundary. Untrusted content that is summarized into durable memory can influence later sessions after the original source is gone.

Recent 2026 research such as [A Systematic Study of Memory Poisoning Attacks in LLM Agents](https://arxiv.org/abs/2606.04329) and [Sleeper Memory Poisoning in LLM Agents](https://arxiv.org/abs/2605.15338) explores this persistent attack surface. Treat these papers as emerging evidence, but the engineering boundary is already clear:

- preserve provenance for durable memory writes;
- separate observations from trusted policy/preferences;
- validate or gate high-impact memory updates;
- make deletion, correction, and invalidation possible;
- do not let one untrusted retrieved page silently become durable authority.

> **Treat persistent memory writes as privileged state changes, not ordinary summarization.**

# 10. Prompt portability: principles, family-specific guidance, and recipes

A useful hierarchy:

```text
general principle
      ↓
cross-model empirical heuristic
      ↓
model-family guidance
      ↓
model/version-specific recipe
      ↓
anecdotal prompt trick
```

Examples of relatively portable principles:

- make the task clear;
- provide necessary information;
- state important constraints;
- define success;
- evaluate on representative inputs.

Examples that require more caution:

- “always use this persona”;
- “always ask for chain of thought”;
- “always use exactly N examples”;
- “always put the instruction at this exact position”;
- “this delimiter is universally best”;
- “this framework is optimal across vendors.”

## A small timeline of advice that changed meaning

For future-dated platform changes, distinguish **announced/scheduled** changes from features that are **already removed**. Re-check the provider's current deprecation page before acting on a deadline.

Some of the most dangerous old advice was not foolish when written. It was **correct for a different model, API, or product state**.

| Period | Once-reasonable reading | What changed / what to check now |
|---|---|---|
| 2022-era prompting | Explicit chain-of-thought prompting was a major technique for eliciting multi-step reasoning. | Current reasoning-model guidance may prefer simple task instructions and discourage generic “think step by step” prompting. |
| Earlier non-reasoning agent guidance | Explicit planning/reflection scaffolds could be important. | Newer model families may internalize more planning/action policy; migration guides should be checked instead of copying old scaffolds. |
| Earlier provider prompt-management workflows | Provider-hosted reusable prompt objects could be a current production mechanism. | OpenAI announced deprecation of reusable prompt objects on June 3, 2026; `v1/prompts` is scheduled to shut down on November 30, 2026. |
| Earlier OpenAI Evals product workflows | The hosted Evals platform was a current evaluation path. | OpenAI's Evals platform is scheduled to become read-only on October 31, 2026 and shut down on November 30, 2026. |
| Static factual benchmarks | A gold answer could often be treated as fixed indefinitely. | Some factual labels age as the world changes; time-sensitive benchmarks need date-aware maintenance. |

See [OpenAI Deprecations](https://developers.openai.com/api/docs/deprecations), current provider migration guides, and [When Benchmarks Age](https://arxiv.org/abs/2510.07238).

The lesson is not “ignore old material.” It is:

> **A historically correct recipe can become a taxonomy/history source after its target system changes.**

## Language choice is a portability variable

Do not assume that English is always the best instruction language, or that a prompt validated in one language transfers unchanged to another.

Multilingual capability varies by model family, language, task, and training distribution. Some models explicitly document supported languages; for example, the [Llama 4 model card and prompt format](https://www.llama.com/docs/model-cards-and-prompt-formats/llama4/) lists its supported multilingual set. Research benchmarks such as [Multi-IF](https://huggingface.co/papers/2410.15553) show that multilingual and multi-turn instruction following remains a distinct evaluation problem.

For multilingual applications, test:

- instruction language;
- input language;
- requested output language;
- mixed-language or code-switched cases;
- terminology that should remain untranslated;
- language adherence under long or multi-turn contexts.

Treat language choice as another model/task variable to evaluate, not as a prestige hierarchy between languages.

## Cross-model testing

For a practical notion of portability, test across materially different model families and tasks.

A useful panel might include:

- OpenAI;
- Claude;
- Gemini;
- one or more open-weight families such as Qwen, DeepSeek, Mistral, Llama, or Gemma.

You do not need identical surface syntax everywhere.

A stronger definition of practical portability is:

> **The same design principle works across different model families, with a thin model-specific adapter where necessary.**

## Treat model migration as a new experiment

Do not assume that a prompt tuned for model version A should be copied unchanged to model version B.

A migration can change:

- instruction-following style;
- reasoning defaults or effort controls;
- verbosity and tone;
- tool-use behavior;
- chat or control tokens;
- supported sampling parameters;
- context-management behavior;
- built-in agentic scaffolding;
- API defaults and response structure.

Current provider documentation gives concrete examples. OpenAI's model guidance recommends testing reasoning settings on representative tasks when moving between current GPT generations. Anthropic's migration guidance explicitly recommends reviewing prompts and harnesses because newer Claude generations can change literalness, progress narration, delegation, effort behavior, and supported API parameters. Google's current Gemini migration guidance similarly warns that prompt patterns tuned for earlier generations may need revision when model behavior changes.

A safer migration loop is:

```text
pin old model + prompt + harness
        ↓
run representative baseline
        ↓
swap only the model/version
        ↓
measure regressions and new behavior
        ↓
remove obsolete scaffolding
        ↓
add only what the new model still needs
```

Useful current sources:

- [OpenAI Model Guidance](https://developers.openai.com/api/docs/guides/latest-model)
- [Anthropic Model Migration Guide](https://platform.claude.com/docs/en/about-claude/models/migration-guide)
- [Google: What's new in Gemini 3.5 Flash](https://ai.google.dev/gemini-api/docs/whats-new-gemini-3.5)

This is one of the clearest reasons to treat prompt recipes as **versioned dependencies**, not permanent application logic.

---

# 11. Prompt sensitivity and robustness

Prompt sensitivity is real, but interpreting it requires care.

Useful research:

- [A Prompt Sensitivity Index for Large Language Models](https://arxiv.org/abs/2410.02185)
- [Understanding the Prompt Sensitivity](https://arxiv.org/abs/2604.18389)
- [Brittlebench: Quantifying LLM robustness via prompt variants](https://arxiv.org/abs/2603.13285)
- [Say It Another Way: Auditing LLMs with User-Grounded Paraphrases](https://arxiv.org/abs/2505.03563)
- [Flaw or Artifact? Rethinking Prompt Sensitivity](https://arxiv.org/abs/2509.01790)
- [Paraphrase Types Elicit Prompt Engineering Capabilities](https://arxiv.org/abs/2406.19898)

Important control:

> Apparent prompt sensitivity can come from both **model behavior** and **evaluation artifacts**.

Rigid exact-match graders can exaggerate differences when semantically equivalent answers are phrased differently.

Therefore test:

- semantic quality;
- format validity;
- robustness to realistic user phrasing;
- repeated runs;
- different model families;
- different graders when the task is subjective.

---

# 12. Foundational prompting techniques: learn the ideas, not the mythology

This is **not** the first-stop section for writing your first prompt; use the beginner quickstart near the top of the guide for that. This section is a map of historically important technique families and research vocabulary.

Many named techniques remain useful vocabulary.

Historical and foundational papers include:

- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) — **Foundational**; in-context learning at GPT-3 scale.
- [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903) — **Foundational**
- [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) — **Foundational**
- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) — **Foundational**
- [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601) — **Foundational**
- [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366) — **Foundational**

These are valuable because they explain important ideas and research lineages.

They should not automatically be read as:

> “Use this exact technique with every current model.”

For current production use, check whether the model provider now recommends, modifies, internalizes, or discourages the old prompting recipe.

---

# 13. Surveys and taxonomies

Surveys are often the best way to learn vocabulary and see adjacent research.

Useful starting points:

- [The Prompt Report: A Systematic Survey of Prompting Techniques](https://arxiv.org/abs/2406.06608)
- [The Prompt Report website](https://trigaten.github.io/Prompt_Survey_Site/)
- [A Systematic Survey of Prompt Engineering in Large Language Models](https://arxiv.org/abs/2402.07927)
- [A Survey of Automatic Prompt Engineering: An Optimization Perspective](https://arxiv.org/abs/2502.11560)
- [A Systematic Survey of Automatic Prompt Optimization](https://arxiv.org/abs/2502.16923)
- [A Survey of Context Engineering for Large Language Models](https://arxiv.org/abs/2507.13334)

Use a survey to ask:

- What terms exist?
- What technique families exist?
- What papers should I read next?
- What models and benchmarks were used?
- What limitations were known at publication?

Do **not** assume its practical recommendations remain optimal for the newest model release.

---

# 14. Automatic prompt optimization

Once you have examples and a metric, prompt optimization can become an optimization problem rather than manual wording search.

Useful resources:

- [DSPy](https://github.com/stanfordnlp/dspy)
- [DSPy Optimizers](https://github.com/stanfordnlp/dspy/blob/main/docs/docs/learn/optimization/optimizers.md)
- [GEPA overview in DSPy](https://github.com/stanfordnlp/dspy/blob/main/docs/docs/api/optimizers/GEPA/overview.md)
- [GEPA repository](https://github.com/gepa-ai/gepa)
- [Hugging Face DSPy/GEPA Cookbook](https://huggingface.co/learn/cookbook/dspy_gepa)
- [A Survey of Automatic Prompt Engineering](https://arxiv.org/abs/2502.11560)
- [A Systematic Survey of Automatic Prompt Optimization](https://arxiv.org/abs/2502.16923)

The key shift is:

```text
manual prompt craft
        ↓
task examples + metric
        ↓
search / optimize prompt or program
        ↓
validate on held-out cases
```

This does not remove human judgment.

It moves human judgment toward:

- defining the right metric;
- building representative data;
- choosing constraints;
- detecting overfitting;
- deciding what errors matter.

A bad objective can produce a very efficiently optimized bad system.

---

# 15. Human-in-the-loop prompting and workflow knowledge

Multi-turn prompting can be understood as a lightweight human-in-the-loop control process:

```text
human instruction
      ↓
model output
      ↓
human observes
      ↓
clarify / correct / verify / redirect
      ↓
model continues
```

Relevant research includes:

- [iPrOp: Interactive Prompt Optimization for Large Language Models with a Human in the Loop](https://arxiv.org/abs/2412.12644)
- [From Prompt Engineering to Prompt Science With Human in the Loop](https://arxiv.org/abs/2401.04122)
- [LLM A*: Human in the Loop Large Language Models Enabled A* Search for Robotics](https://arxiv.org/abs/2312.01797)

This perspective helps separate several skills:

| Skill | Main question |
|---|---|
| Domain knowledge | Is this claim/result plausible? |
| Workflow knowledge | What should happen next? |
| Prompting skill | How should I communicate the next instruction? |
| Agent/system literacy | Should the model, tool, code, or human do it? |
| Evaluation skill | Did the intervention actually help? |

As systems become more agentic, **workflow knowledge becomes increasingly important**.

Knowing the correct answer is different from knowing:

- when to search;
- when to run a test;
- when to escalate;
- when to stop;
- what evidence is sufficient;
- what can safely be automated.

---

# 16. Career map: prompting is often one skill inside a broader role

> **Optional reference:** this section is career context, not the core technical learning path. Job titles change faster than the underlying skills.

If you are learning prompt engineering as a career skill, do not search only for the title **Prompt Engineer**.

Useful adjacent role labels include:

| Interest | Search terms |
|---|---|
| Prompt/model behavior and experiments | Applied AI Engineer, Model Performance, Evals |
| Tools, state, runtimes, agent loops | Agent Engineer, AI Systems Engineer |
| Real business workflows | Forward Deployed Engineer, AI Deployment Engineer |
| System design and integration | Applied AI Architect, Solutions Architect |
| Retrieval and knowledge | Retrieval Engineer, RAG Engineer, Knowledge/Context roles |
| Human interaction | Conversation Designer, AI UX |
| Model behavior itself | Post-training, Model Behavior, Human Data |
| Trust boundaries | Agent Security, AI Safety, Safeguards |

A useful job-market study:

- [Prompt Engineer: Analyzing Hard and Soft Skill Requirements in the AI Job Market](https://arxiv.org/abs/2506.00058)

The durable career bundle is usually broader than prompt wording:

```text
domain knowledge
+ workflow understanding
+ LLM/model literacy
+ evaluation
+ context/state
+ tools/agents
+ verification
```

---

# 17. A “guide to the guides” checklist

Before trusting a prompting guide, answer:

## Freshness

- When was it published or last updated?
- Which model/version is it about?
- Is the API or framework still current?
- Is the guide describing a legacy model family?
- Is there a migration guide?
- Can the benchmark labels or factual ground truth themselves become stale?

## Evidence

- Is this official documentation, a paper, a benchmark, a repo, or an anecdote?
- What task was tested?
- What metric was used?
- Were multiple runs performed?
- Were multiple model families tested?
- Is the evaluator itself robust?
- Are negative results reported?
- Is the score stable enough to support the claimed difference, or is uncertainty unreported?
- If citations are used, was citation support actually checked rather than inferred from citation presence?

## Scope

- Is the claim about:
  - wording,
  - examples,
  - context,
  - retrieval,
  - tools,
  - structured output,
  - agent behavior,
  - or the whole system?

## Reproducibility

Record at least:

```text
model/version/revision or snapshot
prompt
system/developer instructions
chat template/protocol
API/runtime version and compatibility layer
generation settings
tools/harness
data
metric/grader
number of runs
retrieved source snapshots / dates when facts can change
multimodal inputs when used
```

For a long-running or agentic workflow, also record the active state or handoff schema, artifact revisions, and the resume/compaction policy when they can change the result.

The prompt string alone may not be enough to reproduce the behavior. Exact repeated output is also not guaranteed: some hosted APIs are non-deterministic by default, and local GPU/runtime backends can have their own determinism characteristics. OpenAI documents outputs as non-deterministic by default with `seed` providing only mostly reproducible behavior; PyTorch likewise documents backend-dependent reproducibility limits. When variation matters, report a distribution or repeated-run behavior rather than presenting one completion as the deterministic result.

## Portability

Ask:

> Is this a general principle, a cross-model heuristic, a family-specific recommendation, or a one-model recipe?

---

# 18. Common traps

## Trap: collecting templates instead of building an eval

A library of prompt templates can be useful inspiration.

It does not tell you whether your application improved.

**Better:** keep a small regression suite.

---

## Trap: rewriting the prompt when the problem is missing knowledge

If the answer depends on current/private information, add retrieval or search.

**Read:**

- [Anthropic Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)
- [Hugging Face Context Course](https://huggingface.co/learn/context-course)

---

## Trap: rewriting the prompt when the problem is output validity

Use schema/grammar constraints when available.

**Read:**

- [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
- [Google Structured Outputs](https://ai.google.dev/gemini-api/docs/structured-output)
- [Hugging Face Structured Outputs](https://huggingface.co/docs/inference-providers/guides/structured-output)

---

## Trap: assuming role prompting creates expertise

A persona can change behavior or style, but “You are an expert” does not supply missing domain knowledge or guarantee correct reasoning.

Use role prompting when the **interaction style, scope, or responsibility** is useful. Verify substantive claims independently.

---

## Trap: treating chain-of-thought as a universal switch

CoT is historically important and can help in some settings.

Current reasoning models may already internalize reasoning behavior and may be best prompted differently.

**Read both:**

- [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903)
- [OpenAI Reasoning Best Practices](https://developers.openai.com/api/docs/guides/reasoning-best-practices)

The contrast is itself educational.

---

## Trap: trusting a benchmark without the scaffold

Agent benchmarks often measure:

```text
model + prompt + tools + harness + budget
```

not the model alone.

Read benchmark methodology, tool interfaces, attempt counts, and token budgets before comparing scores.

**Read:**

- [Harness-Bench](https://arxiv.org/abs/2605.27922)
- [OpenAI: Harness engineering](https://openai.com/index/harness-engineering/)

---

## Trap: assuming a compact numeric code is a native control knob

If a prompt defines `0`, `1`, a tuple, or an arbitrary alias and the model later follows it, that can be ordinary in-context binding.

Before calling it a calibrated scalar, latent vector, or native model control, test:

- fresh context with no definition;
- reversed definitions;
- arbitrary aliases;
- intermediate values;
- repeated tasks and model families.

Context-defined shorthand can be useful without having intrinsic semantics.

---

## Trap: fixing one memory record and assuming the system is corrected

A new fact can coexist with stale downstream summaries, plans, assumptions, or cached decisions.

When state matters, ask what depends on the corrected item and whether those descendants need invalidation or re-verification.

**Read:**

- [STALE](https://arxiv.org/abs/2605.06527) — **Emerging research**
- [ReTree](https://arxiv.org/abs/2608.10676) — **Emerging research**

---

## Trap: treating majority vote as independent verification

Three agents that share the same model, evidence, and conversation can make correlated mistakes.

Preserve independent first answers and evidence provenance when verification is the goal.

**Read:**

- [Anthropic: Patterns and problems in emerging multiagent systems](https://www.anthropic.com/research/multiagent-systems)
- [When Identity Skews Debate](https://aclanthology.org/2026.acl-long.650/)

---

## Trap: treating an LLM judge as a neutral oracle

LLM judges can be useful, especially for subjective tasks.

But their prompt, model, rubric, ordering, and calibration matter.

**Read:**

- [Hugging Face LLM-as-a-Judge Cookbook](https://huggingface.co/learn/cookbook/llm_judge)
- [Anthropic Evals for AI Agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)

Calibrate against human-labeled examples when the decision matters.

---

## Trap: treating self-reported confidence as calibrated uncertainty

A model saying “90% confident” or “I am unsure” can be useful evidence about behavior, but it is not automatically a calibrated probability of correctness. Prompt format and the available abstention options can change what the model reports.

Use confidence as one signal among others. For important decisions, calibrate it on representative cases or route uncertainty to external evidence, tests, or human review.

---

## Trap: assuming an agent framework is necessary

If the workflow is fixed, plain code may be clearer and safer.

**Read:**

- [Hugging Face: Introduction to Agentic Frameworks](https://huggingface.co/learn/agents-course/unit2/introduction)
- [Anthropic: Building Effective AI Agents](https://www.anthropic.com/engineering/building-effective-agents)

---

## Trap: assuming API compatibility means prompt compatibility

Two providers or runtimes may expose similar request fields while using different models, templates, tool protocols, hidden defaults, or state semantics.

API compatibility is valuable for integration. It is **not evidence that the same prompt, parameters, or agent scaffold will behave the same way**.

When moving across a compatibility layer, re-check:

- role handling;
- tool schemas and tool-result formatting;
- reasoning controls;
- structured-output support;
- stateful vs. stateless behavior;
- unsupported or remapped parameters;
- tokenizer/chat-template behavior for open-weight models.

Then rerun the same eval suite.

**Read:**

- [xAI: Responses API vs. Chat Completions](https://docs.x.ai/developers/model-capabilities/text/comparison)
- [Cohere: OpenAI compatibility API](https://docs.cohere.com/docs/compatibility-api)
- [Hugging Face Chat Templates](https://huggingface.co/docs/transformers/chat_templating)
- [Gemma 4 Prompt Formatting](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4)

---

# 19. Research depth: when prompting becomes a scientific question

For practical work, a recipe can be valuable even if its underlying mechanism is unknown.

If you want a **general scientific claim**, the bar is higher.

Suppose a technique works across five models.

Possible explanations include:

- architecture;
- autoregressive training objective;
- shared pretraining data;
- instruction tuning;
- post-training;
- common chat conventions;
- tokenizer effects;
- evaluator artifacts;
- runtime implementation.

A strong general claim should distinguish as many of these as practical.

Useful background:

- [Instruction Tuning for Large Language Models: A Survey](https://arxiv.org/abs/2308.10792)
- [A Prompt Sensitivity Index for Large Language Models](https://arxiv.org/abs/2410.02185)
- [A Survey of Context Engineering for Large Language Models](https://arxiv.org/abs/2507.13334)
- [Beyond Semantic Organization: Memory as Execution State Management for Long-Horizon Agents](https://arxiv.org/abs/2606.06090) — emerging research on preserving execution-state dependencies rather than retrieving history only by semantic similarity.
- [ESAA-Conversational](https://arxiv.org/abs/2606.23752) — an emerging event-sourced approach that projects conversation history into separate handoff, state, decision, and task views.
- [Turning Interaction History into Execution State](https://arxiv.org/abs/2608.00808) — recent work that maintains an explicit execution ledger instead of asking the model to reconstruct current state from raw interaction history.

These are recent research examples, not current universal recipes. They are useful because they make the **state continuity vs. generic memory/retrieval** distinction explicit.

A useful distinction:

> **If you do not investigate why an effect transfers, you may have a useful recipe without yet having a universal law.**

That is fine in engineering. Just label it correctly.

---

# 20. A compact learning route

If the resource map feels too large, use this sequence.

### Step 1 — Learn the basics

Read:

- [Hugging Face Prompt Engineering](https://huggingface.co/docs/transformers/en/tasks/prompting)
- [DAIR.AI Prompt Engineering Guide](https://www.promptingguide.ai/)

Practice:

- clear task;
- constraints;
- examples;
- output format.

### Step 2 — Learn evaluation immediately

Read:

- [OpenAI Evaluation Best Practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)
- [Anthropic Evals for AI Agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)

Build an initial representative set (often 20–50 cases for a small project), including ordinary inputs, edge cases, ambiguity, known failures, and at least some cases you did not use to tune the prompt.

### Step 3 — Learn enough model internals to explain visible behavior

Read:

- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course)
- [Hugging Face Chat Templates](https://huggingface.co/docs/transformers/chat_templating)
- [Hugging Face Response Parsing](https://huggingface.co/docs/transformers/chat_response_parsing)

Learn:

- tokenization;
- context;
- chat templates;
- roles;
- sampling;
- instruct vs. base models;
- tool/function calling.

### Step 4 — Learn to move reliability outside the prompt

Read:

- structured output documentation;
- retrieval/context material;
- tool/function-calling documentation.

### Step 5 — Learn agents only when the task needs agents

Read:

- [Hugging Face Agents Course](https://huggingface.co/learn/agents-course)
- [Anthropic Building Effective AI Agents](https://www.anthropic.com/engineering/building-effective-agents)

### Step 6 — Learn optimization and research methods if needed

Read:

- [The Prompt Report](https://arxiv.org/abs/2406.06608)
- [DSPy](https://github.com/stanfordnlp/dspy)
- [Automatic Prompt Engineering Survey](https://arxiv.org/abs/2502.11560)

---

# 21. Source map by problem

This section is intentionally link-dense. The main text keeps only the links needed to explain a decision; use this source map when you want the wider bibliography.

## Prompt basics

[OpenAI Prompt Engineering](https://developers.openai.com/api/docs/guides/prompt-engineering) · [Anthropic Prompt Engineering Overview](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview) · [Google Prompt Design Strategies](https://ai.google.dev/gemini-api/docs/prompting-strategies)
[Mistral Prompting](https://docs.mistral.ai/studio-api/conversations/chat-completion/prompting) · [Hugging Face Prompt Engineering](https://huggingface.co/docs/transformers/en/tasks/prompting) · [DAIR.AI Prompt Engineering Guide](https://www.promptingguide.ai/)

## Model-specific behavior

[OpenAI Model Guidance](https://developers.openai.com/api/docs/guides/latest-model) · [OpenAI Reasoning Models](https://developers.openai.com/api/docs/guides/reasoning) · [Anthropic Prompting Best Practices](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices)
[Anthropic Model Migration Guide](https://platform.claude.com/docs/en/about-claude/models/migration-guide) · [Google: What's new in Gemini 3.5 Flash](https://ai.google.dev/gemini-api/docs/whats-new-gemini-3.5) · [Gemma 4 Prompt Formatting](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4)
[DeepSeek Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode/) · [Qwen3 Blog](https://qwenlm.github.io/blog/qwen3/) · [Cohere Text Generation Tutorial](https://docs.cohere.com/docs/text-generation-tutorial)
[xAI Reasoning](https://docs.x.ai/developers/model-capabilities/text/reasoning) · [Hugging Face Chat Templates](https://huggingface.co/docs/transformers/chat_templating) · [Meta Llama prompt formats](https://www.llama.com/docs/model-cards-and-prompt-formats/)

## Migration and release drift

[OpenAI Model Guidance](https://developers.openai.com/api/docs/guides/latest-model) · [Anthropic Model Migration Guide](https://platform.claude.com/docs/en/about-claude/models/migration-guide) · [Anthropic Release Notes](https://platform.claude.com/docs/en/release-notes/overview)
[Google Gemini release notes](https://ai.google.dev/gemini-api/docs/changelog) · [DeepSeek Change Log](https://api-docs.deepseek.com/updates) · [Mistral Release Notes](https://docs.mistral.ai/resources/release-notes)
[Cohere Release Notes](https://docs.cohere.com/changelog) · [xAI Release Notes](https://docs.x.ai/developers/release-notes) · [Meta Llama Versioning and Migration](https://www.llama.com/docs/deployment/versioning/)
[Gemma 4 Prompt Formatting](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4)

## Open-weight interfaces and templates

[Hugging Face Chat Templates](https://huggingface.co/docs/transformers/chat_templating) · [Hugging Face Response Parsing](https://huggingface.co/docs/transformers/chat_response_parsing) · [Gemma 4 Prompt Formatting](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4)
[Gemma 4 Function Calling](https://ai.google.dev/gemma/docs/capabilities/text/function-calling-gemma4) · [Mistral Tokenization Deep Dive](https://docs.mistral.ai/resources/cookbooks/concept-deep-dive-tokenization-readme) · [Qwen3](https://qwenlm.github.io/blog/qwen3/)

## Model selection and fine-tuning

[OpenAI Model Optimization](https://developers.openai.com/api/docs/guides/model-optimization) · [Hugging Face Fine-tuning](https://huggingface.co/docs/transformers/training) · [Meta Llama Fine-tuning](https://www.llama.com/docs/how-to-guides/fine-tuning/)
[Mistral Models Overview](https://docs.mistral.ai/models)


## Evaluation

[OpenAI Evaluation Best Practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) · [Anthropic Evals for AI Agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) · [Promptfoo](https://github.com/promptfoo/promptfoo)
[Inspect AI](https://inspect.aisi.org.uk/) · [Hugging Face Lighteval](https://huggingface.co/docs/lighteval/en/index) · [EleutherAI LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)
[LangSmith Evaluation](https://docs.langchain.com/langsmith/evaluation) · [Harness-Bench](https://arxiv.org/abs/2605.27922) — emerging diagnostic work on model–harness configuration effects

## Search, retrieval, and evidence

[Google: JavaScript SEO basics](https://developers.google.com/search/docs/crawling-indexing/javascript/javascript-seo-basics) · [RFC 6585 — 429 Too Many Requests](https://datatracker.ietf.org/doc/html/rfc6585#section-4) · [Over-Searching in Search-Augmented LLMs](https://arxiv.org/abs/2601.05503) — **Emerging research**
[Agentic Abstention](https://arxiv.org/abs/2606.28733) — **Emerging research** · [When Benchmarks Age](https://arxiv.org/abs/2510.07238) · [Citation Faithfulness in Agentic Scientific Synthesis](https://arxiv.org/abs/2607.20527) — **Emerging research**

## Evaluation uncertainty

[NIST AI 800-3](https://www.nist.gov/publications/expanding-ai-evaluation-toolbox-statistical-models) · [Brittlebench](https://arxiv.org/abs/2603.13285) — **Emerging research** · [When Benchmarks Age](https://arxiv.org/abs/2510.07238)
[OpenAI Advanced Usage — reproducible outputs](https://developers.openai.com/api/docs/guides/advanced-usage) · [PyTorch Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)

## Prompt caching

[OpenAI Prompt Caching](https://developers.openai.com/api/docs/guides/prompt-caching) · [Anthropic Prompt Caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)

## Multimodal prompting

[Gemini Image Understanding / Multimodal Prompting](https://ai.google.dev/gemini-api/docs/image-understanding) · [Gemini Video Understanding](https://ai.google.dev/gemini-api/docs/video-understanding)

## Multilingual prompting

[Meta Llama 4 prompt format and supported languages](https://www.llama.com/docs/model-cards-and-prompt-formats/llama4/) · [Multi-IF: Benchmarking multi-turn and multilingual instruction following](https://huggingface.co/papers/2410.15553) — **Emerging research / benchmark** · [Multilingual Prompt Engineering Survey](https://arxiv.org/abs/2505.11665) — **Survey / taxonomy**


## Structured output

[OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) · [Google Structured Outputs](https://ai.google.dev/gemini-api/docs/structured-output) · [Hugging Face Structured Outputs](https://huggingface.co/docs/inference-providers/guides/structured-output)
[Mistral Structured Outputs](https://docs.mistral.ai/studio-api/conversations/structured-output) · [Guidance](https://github.com/guidance-ai/guidance) · [Outlines](https://github.com/dottxt-ai/outlines)
[Instructor](https://github.com/567-labs/instructor) · [LMQL](https://github.com/eth-sri/lmql)

## Context and long-running state

[Anthropic Context Engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) · [Hugging Face Context Course](https://huggingface.co/learn/context-course) · [Context Engineering Survey](https://arxiv.org/abs/2507.13334)
[Anthropic Effective Harnesses for Long-Running Agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents) · [Anthropic Harness Design for Long-Running Application Development](https://www.anthropic.com/engineering/harness-design-long-running-apps) · [OpenAI Agents SDK: Sessions](https://openai.github.io/openai-agents-python/sessions/)
[OpenAI Agents SDK: Context Management](https://openai.github.io/openai-agents-python/context/) · [Lost in the Middle](https://arxiv.org/abs/2307.03172) · [Premise Order Matters](https://proceedings.mlr.press/v235/chen24i.html)
[Order Matters: Rethinking Prompt Construction in ICL](https://arxiv.org/abs/2511.09700) · [STALE](https://arxiv.org/abs/2605.06527) — emerging work on stale-state detection and downstream adaptation · [ReTree](https://arxiv.org/abs/2608.10676) — emerging work on revision-aware search memory
[Label Words as Local Task Vectors](https://arxiv.org/abs/2406.16007) · [Awesome Context Engineering](https://github.com/Meirtz/Awesome-Context-Engineering)

## Tools and agents

[Anthropic Building Effective AI Agents](https://www.anthropic.com/engineering/building-effective-agents) · [Anthropic Writing Effective Tools](https://www.anthropic.com/engineering/writing-tools-for-agents) · [Anthropic: Patterns and problems in emerging multiagent systems](https://www.anthropic.com/research/multiagent-systems)
[When Identity Skews Debate](https://aclanthology.org/2026.acl-long.650/) · [Minority Sentinel](https://arxiv.org/abs/2606.29270) — emerging work on correlated-error majority failures · [Google Function Calling](https://ai.google.dev/gemini-api/docs/function-calling)
[Mistral Function Calling](https://docs.mistral.ai/studio-api/conversations/function-calling) · [Hugging Face Agents Course](https://huggingface.co/learn/agents-course) · [Qwen Code](https://qwenlm.github.io/qwen-code-docs/en/)
[MCP Specification](https://modelcontextprotocol.io/specification/latest)

## Automatic optimization

[DSPy](https://github.com/stanfordnlp/dspy) · [GEPA](https://github.com/gepa-ai/gepa) · [Hugging Face DSPy/GEPA Cookbook](https://huggingface.co/learn/cookbook/dspy_gepa)
[Automatic Prompt Engineering Survey](https://arxiv.org/abs/2502.11560) · [Automatic Prompt Optimization Survey](https://arxiv.org/abs/2502.16923)

## Prompt robustness and sensitivity

[Prompt Sensitivity Index](https://arxiv.org/abs/2410.02185) · [Understanding Prompt Sensitivity](https://arxiv.org/abs/2604.18389) · [Brittlebench](https://arxiv.org/abs/2603.13285) — **Emerging research**
[Say It Another Way](https://arxiv.org/abs/2505.03563) · [Flaw or Artifact?](https://arxiv.org/abs/2509.01790)

## Human-in-the-loop

[iPrOp](https://arxiv.org/abs/2412.12644) · [From Prompt Engineering to Prompt Science With Human in the Loop](https://arxiv.org/abs/2401.04122) · [LLM A*](https://arxiv.org/abs/2312.01797)

## Security

[OpenAI Data Controls](https://developers.openai.com/api/docs/guides/your-data) · [Anthropic API and Data Retention](https://platform.claude.com/docs/en/manage-claude/api-and-data-retention) · [OWASP LLM Prompt Injection Prevention](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)
[OWASP GenAI Security Project](https://genai.owasp.org/) · [OWASP Top 10 for Agentic Applications](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/) · [OWASP AI Agent Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html)
[MCP Security Best Practices](https://modelcontextprotocol.io/specification/draft/basic/security_best_practices)

## Surveys and historical maps

[The Prompt Report](https://arxiv.org/abs/2406.06608) · [Prompt Report Website](https://trigaten.github.io/Prompt_Survey_Site/) · [Systematic Survey of Prompt Engineering](https://arxiv.org/abs/2402.07927)
[Automatic Prompt Engineering Survey](https://arxiv.org/abs/2502.11560) · [Automatic Prompt Optimization Survey](https://arxiv.org/abs/2502.16923) · [Context Engineering Survey](https://arxiv.org/abs/2507.13334)

---
# 22. Glossary

### Agent

A system in which a model can repeatedly choose actions, observe results, update state, and continue toward a goal.

### Chat template

The model-specific transformation from structured messages and roles into the token sequence the model actually receives.

### Context engineering

The systematic management of information supplied to a model at inference time: instructions, retrieved evidence, tool descriptions/results, memory, state, files, summaries, and other inputs.

### Eval

A repeatable test that measures model or system behavior on representative tasks.

### Few-shot prompting

Providing examples in context to demonstrate the desired mapping, style, or task behavior.

### Function / tool calling

The model emits a structured request for an external function or tool. The host validates and executes it, then returns the observation to the model.

### Harness

The software around a model that manages tools, state, context, retries, permissions, evaluation, and execution.

### Human-in-the-loop

A workflow in which humans intervene at one or more points to review, approve, correct, label, steer, or validate model/system behavior.

### In-context learning

Behavior in which the model uses examples or patterns presented in the current input without changing its weights.

### LLM-as-a-judge

Using an LLM as a grader for another model/system output. Useful, but itself an evaluation system that requires calibration.

### Prompt engineering

Designing and iterating the instructions, examples, context presentation, and related inputs used to steer model behavior.

### Prompt portability

The extent to which a prompting principle or recipe continues to work across models, versions, tasks, and runtimes.

### Prompt sensitivity

The extent to which meaning-preserving or small prompt variations change model outputs or measured performance.

### RAG

Retrieval-augmented generation: retrieving external information and providing it to the model as context before or during generation.

### Structured output

Model output constrained or validated against a schema or grammar so downstream software can parse it predictably.


### Abstention

A model or system deliberately declining to answer or act when evidence, confidence, permission, or capability is insufficient.

### Grader

The rule, model, human process, or program used to score an eval case.

### Holdout

Evaluation cases kept separate from prompt development so you can detect overfitting to the examples you repeatedly inspected.

### Inference

Running a trained model to produce predictions, text, tool calls, or other outputs without updating its weights.

### Provenance

Information about where a claim, observation, memory item, or artifact came from and how it was derived.

### Regression

A previously working behavior becoming worse after a prompt, model, tool, framework, or configuration change.

### Runtime

The software and execution environment around model inference, including serving libraries, tool orchestration, parsers, kernels, and infrastructure.

### Sampling / decoding

The procedure and parameters used to choose output tokens, such as temperature, top-p, greedy decoding, or model-specific reasoning controls.

### Schema

A machine-readable contract describing the allowed structure and fields of an output or tool call.

### System / developer instruction

Higher-priority application instructions supplied separately from ordinary user content when the model/API supports those roles.

### Validator

Code or a rule that checks whether model output satisfies a required contract before downstream use or execution.

---

# 23. Final recommendation

If the field feels chaotic, do not try to memorize it.

Use a routing habit:

```text
What is my actual failure?
        ↓
Which layer owns it?
        ↓
What is the newest primary source for that layer?
        ↓
What evidence supports the advice?
        ↓
Can I test it cheaply on my task?
```

For everyday work:

1. **Use current model-provider documentation for current model behavior, and migration/release notes when versions change.**
2. **Use broad guides and Awesome lists to discover vocabulary and branches.**
3. **Use surveys and original papers to understand evidence and history.**
4. **Use repositories and issues to understand implementation reality.**
5. **Use evals to decide what works for your system.**
6. **Move reliability out of natural-language prompting when a stronger mechanism exists.**
7. **Treat model-specific prompt recipes as perishable.**
8. **Treat evaluation, context/state, workflow knowledge, and verification as longer-lived skills.**

The most durable prompt-engineering habit is not memorizing a particular template.

It is learning how to **find the right source, identify the right layer, test the claim, and keep only what survives contact with your actual system**.
