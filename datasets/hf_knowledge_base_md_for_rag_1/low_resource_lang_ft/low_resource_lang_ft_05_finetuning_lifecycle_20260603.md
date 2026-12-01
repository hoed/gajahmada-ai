# Fine-Tuning Lifecycle for Low-Resource Language Model Projects

Fine-tuning is not a single command. It is a lifecycle: choose the route, choose the dataset format, render the prompt correctly, train the right artifact, evaluate the result, export it safely, and document what the artifact depends on.

For low-resource languages, the most common fine-tuning mistakes are not exotic optimizer bugs. They are simpler and more damaging:

- training before a target language/script/variety is defined;
- using unvalidated data;
- mixing training and evaluation examples;
- using the wrong dataset format;
- applying the wrong chat template;
- treating LoRA adapters as complete models;
- evaluating only training loss;
- skipping native review;
- exporting to GGUF or another runtime without re-evaluation;
- claiming language support without documenting script, variety, data, and failure modes.

The practical rule is:

> Fast fine-tuning does not replace language diagnosis, corpus audit, native validation, or evaluation.

This guide uses **TRL**, **PEFT**, and **Unsloth** as the main practical route because they cover the common low-resource-language proof-of-concept paths: supervised fine-tuning, LoRA/QLoRA adapters, continued pretraining, preference tuning, and export workflows. This is a pragmatic implementation choice, not a claim that these are the only valid tools.

---

## Lifecycle overview

A safe fine-tuning lifecycle has these stages.

| Stage | Main question | Typical artifact |
|---|---|---|
| Route selection | What bottleneck are we solving? | route table |
| Dataset format | What shape is the data? | `text`, `prompt/completion`, `messages`, or `prompt/chosen/rejected` |
| Prompt/chat formatting | What exact string reaches the model? | rendered prompt sample |
| Training method | SFT, CPT, DPO, RAG, tokenizer adaptation, or stop? | training plan |
| Adapter strategy | LoRA, QLoRA, full fine-tune, or no training? | adapter config |
| Evaluation | Did quality improve on held-out native examples? | evaluation report |
| Export | Does the deployed artifact behave like the trained artifact? | export sanity report |
| Release | Can others understand and reuse it? | model card, dataset card, known limitations |

The default first experiment should be conservative:

> Keep the tokenizer unchanged, train a small adapter with validated data, compare against the base model, and re-run the same native-reviewed evaluation after export.

---

## Route table by bottleneck

Choose the route from the bottleneck, not from tool popularity.

| Bottleneck | First route | Main tool path | Required evidence | Stop sign |
|---|---|---|---|---|
| Model can read the language but fails target tasks | Tokenizer-fixed SFT | TRL `SFTTrainer` + PEFT LoRA/QLoRA, or Unsloth SFT | validated instruction data + native micro-eval | no held-out eval |
| Model barely reads the language | CPT → SFT | Unsloth CPT, then TRL/Unsloth SFT | clean raw corpus + tokenizer diagnosis + native eval | corpus is tiny, noisy, or contaminated |
| Model output is understandable but unnatural | SFT → DPO | TRL `DPOTrainer` + PEFT | native/bilingual chosen/rejected pairs | no reliable preference reviewers |
| Knowledge is missing but language ability is acceptable | RAG / retrieval first | native RAG, translation-RAG, or cross-lingual RAG | trusted documents + faithfulness eval | documents unavailable or untrusted |
| Tokenizer is inefficient | Diagnose first; maybe special tokens or vocabulary expansion | tokenizer analysis + embedding/lm_head handling | severe fragmentation + corpus + eval | no raw corpus or eval |
| Deployment must be local/small | Adapter or small-model route | PEFT adapter, Unsloth, small model, GGUF | same eval after export | export not re-evaluated |
| Data is mostly speech/oral | Speech route before text SFT | ASR/transcription + validation | consented audio + transcription policy | no transcription/review workflow |
| Evaluation is missing | Stop training | build native holdout | 50–300 native-reviewed examples | synthetic-only eval |

---

## Tool roles

### TRL as a post-training route

Use TRL when the task is post-training: SFT, DPO, reward modeling, or more advanced alignment-style workflows. In this guide, TRL is mainly the route for **SFT** and **DPO**.

### PEFT

Use PEFT when the project should train and distribute a small adapter instead of modifying all model weights. LoRA and QLoRA are the default practical starting points for small experiments.

### Unsloth as a fast experimentation route

Use Unsloth when the constraint is speed, limited hardware, low-cost experimentation, continued pretraining, or practical export. It is especially useful when testing SFT/QLoRA quickly or when a model needs continued pretraining on raw text for a new language or domain.

### Transformers / Datasets / Accelerate

These are the underlying ecosystem pieces: model/tokenizer loading, dataset handling, chat templates, training infrastructure, and deployment compatibility.

---

## Dataset formats before hyperparameters

Before choosing learning rate, rank, batch size, or epochs, choose the dataset format.

A low-resource dataset may be:

- raw text;
- prompt/completion pairs;
- conversational messages;
- preference pairs;
- retrieval documents;
- speech transcripts;
- synthetic examples;
- mixed sources that must not be fed to one trainer without conversion.

TRL’s SFTTrainer supports language modeling and prompt-completion datasets, and it supports both standard and conversational dataset formats. When a conversational dataset is provided, the trainer automatically applies the chat template. That convenience is useful, but it also makes format mistakes dangerous.

### Dataset format table

| Dataset shape | Typical fields | Use when | Low-resource risk |
|---|---|---|---|
| Language modeling | `text` | raw text, CPT-like training, simple continuation | does not directly teach instruction behavior |
| Prompt-completion | `prompt`, `completion` | translation, QA, single-turn tasks | prompt/completion boundary errors |
| Conversational | `messages` with roles | chat or instruction tuning | chat template mismatch |
| Preference | `prompt`, `chosen`, `rejected` | DPO or preference tuning | native comparison required |
| Document corpus | `id`, `text`, `metadata` | RAG or retrieval | source quality and faithfulness risk |
| Speech transcript | `audio`, `text`, `speaker`, `metadata` | ASR or speech-first route | transcription policy and consent risk |

### SFT dataset checklist

```yaml
sft_dataset_format:
  dataset_name: <dataset-name>
  format: <text-or-prompt-completion-or-conversational>
  fields:
    text: <field-name-or-none>
    prompt: <field-name-or-none>
    completion: <field-name-or-none>
    messages: <field-name-or-none>
  language: <language-name>
  script: <script-name>
  variety: <variety>
  synthetic_examples_marked: <yes-or-no>
  chat_template_applied_before_training: <yes-or-no>
  rendered_sample_checked: <yes-or-no>
  heldout_eval_separate: <yes-or-no>
```

### Preference dataset checklist

```yaml
dpo_dataset:
  dataset_name: <dataset-name>
  format: preference
  fields:
    prompt: <field-name>
    chosen: <field-name>
    rejected: <field-name>
  reviewer_profile: <native-or-bilingual-or-domain-expert-or-llm-judge>
  chosen_rejected_reason_recorded: <yes-or-no>
  target_error_types:
    - <naturalness-or-script-or-meaning-or-contamination>
  eval_set_separate: <yes-or-no>
```

### Dataset format stop signs

Stop before training if:

- the dataset mixes raw text and instruction examples without conversion;
- `messages` have inconsistent roles;
- examples are already templated but the trainer will apply a template again;
- synthetic examples are not marked;
- evaluation examples are in the training file;
- preference pairs lack reasons or reviewer context;
- script or variety is not recorded;
- the dataset cannot be rendered into readable training examples.

---

## Chat templates and rendered prompts

Before blaming the language, inspect the formatted prompt.

A chat template converts structured chat messages into the exact model-specific string used for training or inference. Chat models do not all use the same special tokens, role markers, beginning/end markers, or generation prompts. A format mismatch can look like a language failure.

Hugging Face Transformers chat templates use message lists with `role` and `content` keys and convert them with `apply_chat_template()`. Unsloth also documents practical chat templates such as ChatML, ShareGPT, Conversational, and Alpaca-style formats.

### Chat template audit

```yaml
chat_template_audit:
  model: <model-id>
  tokenizer: <tokenizer-id>
  base_or_instruct: <base-or-instruct>
  template_source: <tokenizer-config-or-model-card-or-custom>
  roles_supported:
    - system
    - user
    - assistant
  eos_token: <token>
  stop_tokens:
    - <token>
  rendered_sample_checked: <yes-or-no>
  dataset_already_templated: <yes-or-no>
  same_template_used_for_training_and_inference: <yes-or-no>
  same_template_used_after_export: <yes-or-no>
```

### Render before training

Render 1–3 examples before training.

```yaml
rendered_prompt_check:
  model: <model-id>
  tokenizer: <tokenizer-id>
  example_id: <id>
  raw_dataset_example: <available>
  rendered_prompt: <available>
  native_reviewer_can_read: <yes-or-no>
  roles_correct: <yes-or-no>
  eos_or_generation_marker_correct: <yes-or-no>
  decision: <train-fix-template-stop>
```

### Common chat template mistakes

| Mistake | Symptom |
|---|---|
| using base model format for instruct model | ignores instruction or rambles |
| using wrong role tokens | assistant response starts incorrectly |
| applying template twice | strange special tokens in prompt |
| not applying template | model sees raw JSON-like messages |
| wrong EOS token | generation does not stop or stops too early |
| export runtime uses different template | GGUF/Ollama/llama.cpp output degrades |
| dataset includes assistant answer in prompt incorrectly | leakage or training target confusion |

### Key rule

> A chat-template error can look like a language-model failure.

Do not conclude that a model cannot handle the target language until the rendered prompt has been inspected.

---

## Default route: tokenizer-fixed SFT

If the base model can read the language and the main problem is task behavior, formatting, or response style, start with tokenizer-fixed supervised fine-tuning.

### Use this route when

- the base model can produce at least partially valid target-language output;
- the tokenizer is not catastrophically bad;
- you have validated instruction examples;
- you have a native-reviewed held-out evaluation set;
- you want a small adapter rather than a full model.

### Do not use this route when

- the model barely reads the script;
- no held-out evaluation exists;
- data is unreviewed synthetic text;
- the tokenizer fragments the language catastrophically;
- the main bottleneck is missing facts available in documents;
- there is no reviewer.

### SFT route sheet

```yaml
sft_route:
  base_model: <model-id>
  tokenizer: <tokenizer-id>
  dataset_format: <text-or-prompt-completion-or-conversational>
  examples_train: <number>
  examples_eval: <number>
  native_reviewed_train_sample: <yes-or-no>
  native_reviewed_eval: <yes-or-no>
  peft_method: <lora-or-qlora-or-none>
  trainer: <trl-sfttrainer-or-unsloth-or-other>
  chat_template_recorded: <yes-or-no>
  baseline_eval_done: <yes-or-no>
  post_sft_eval_done: <yes-or-no>
```

### SFT evaluation questions

| Question | Why |
|---|---|
| Does the tuned model improve over the base model? | avoids training for no gain |
| Does it preserve target script? | script drift is common |
| Does it avoid related-language contamination? | plausible wrong-language output is dangerous |
| Does it become less natural? | SFT can overfit synthetic style |
| Does it obey task format? | SFT may help formatting |
| Does it hallucinate more? | task behavior can trade off with faithfulness |
| Does it still work after merge/export? | deployment artifact may differ |

---

## CPT → SFT route

If the base model barely reads the language or domain, SFT alone may not be enough. Continued pretraining can adapt a model to raw language/domain distribution before instruction tuning.

Unsloth explicitly supports continued pretraining for new languages or domain-specific text. This is useful when a model needs to learn distributional patterns from raw text before it can follow instructions well in the language.

### Use CPT when

- raw monolingual text exists;
- the model’s language ability is weak;
- the tokenizer is acceptable enough to train through;
- the corpus is clean enough;
- native evaluation exists;
- SFT alone fails because the model barely handles the language.

### Do not use CPT when

- raw corpus is tiny;
- corpus is heavily contaminated;
- no evaluation set exists;
- no native reviewer is available;
- language identification is unresolved;
- script policy is unresolved.

### CPT route sheet

```yaml
cpt_route:
  base_model: <model-id>
  tokenizer: <tokenizer-id>
  raw_corpus_name: <name>
  raw_tokens_estimate: <number>
  corpus_lid_audited: <yes-or-no>
  corpus_deduplicated: <yes-or-no>
  script_policy_defined: <yes-or-no>
  native_eval_available: <yes-or-no>
  cpt_method: <unsloth-or-transformers-or-other>
  adapter_or_full: <adapter-or-full>
  post_cpt_eval_done: <yes-or-no>
  sft_after_cpt_planned: <yes-or-no>
```

### CPT evaluation

Do not trust training loss alone.

Evaluate:

- base model before CPT;
- CPT model before SFT;
- SFT-after-CPT model;
- exported model.

Use the same native-reviewed examples at each stage.

### CPT risks

| Risk | Why |
|---|---|
| corpus contamination | model learns related-language drift |
| domain skew | model style becomes religious/legal/admin-heavy |
| tokenizer inefficiency | training cost and context inflation |
| forgetting | model may lose instruction behavior if not handled carefully |
| loss-only evaluation | lower loss may not mean better native output |
| no rights clarity | raw corpus may not be releasable |

---

## SFT → DPO route

DPO is not an algorithmic shortcut. For low-resource languages, it is a native-comparison workflow.

TRL’s DPOTrainer expects preference-style data with prompts and preferred/rejected completions. That format is simple. The hard part is reliable preference judgment.

### Use DPO when

- SFT or an instruct model already produces usable candidates;
- native/bilingual reviewers can compare outputs;
- preference reasons can be recorded;
- the goal is naturalness, script fidelity, style, safety, or local preference;
- final evaluation remains separate from preference data.

### Do not use DPO when

- the model lacks basic language ability;
- no native/bilingual reviewer can rank outputs;
- chosen/rejected labels come only from an LLM judge;
- preference and eval sets overlap;
- “better” is not defined by an error taxonomy.

### DPO pair sheet

```yaml
dpo_pair:
  prompt: <prompt>
  chosen: <preferred-answer>
  rejected: <non-preferred-answer>
  reason:
    - <meaning-or-naturalness-or-script-or-variety-or-safety>
  language: <language-name>
  script: <script>
  variety: <variety>
  reviewer_id: <anonymous-id>
  error_type_in_rejected:
    - <error-type>
```

### DPO readiness table

| Requirement | Why |
|---|---|
| same prompt with multiple candidate answers | preference comparison needs alternatives |
| native/bilingual reviewer | target-language quality must be judged |
| error taxonomy | “better” must mean something |
| separate evaluation set | avoids preference/eval contamination |
| baseline comparison | verifies that DPO helps |
| model card note | preference source should be disclosed |

---

## RAG route

RAG fixes missing context. It does not automatically fix weak language ability, poor tokenization, or culturally misaligned generation.

Use retrieval when the model can handle the language but lacks facts, terminology, local documents, or domain grounding.

### RAG route sheet

```yaml
rag_route:
  question_language: <language-name>
  document_language: <language-name>
  answer_language: <language-name>
  retrieval_strategy: <native-rag-or-translation-rag-or-cross-lingual-rag>
  documents_traceable: <yes-or-no>
  document_rights_clear: <yes-or-no>
  embedding_model: <model-name>
  reranker: <model-name-or-none>
  native_eval_available: <yes-or-no>
  faithfulness_eval_available: <yes-or-no>
  known_risks:
    - <risk>
```

### RAG evaluation

| Layer | Question |
|---|---|
| retrieval relevance | were the right documents retrieved? |
| faithfulness | did the answer follow the documents? |
| language quality | is the answer natural target-language output? |
| script fidelity | did it preserve script? |
| source bias | do retrieved documents overrepresent one perspective? |
| access control | should documents be private or gated? |

### When RAG should come before fine-tuning

- documents are trusted and available;
- model language ability is acceptable;
- task is grounded QA or summarization;
- training data is scarce;
- release of training data is difficult;
- model should not memorize sensitive documents.

### When RAG is not enough

- model cannot generate target-language text;
- tokenizer fragmentation makes context unusable;
- retrieved documents are in a different language and translation is weak;
- documents are untrusted;
- cultural or governance constraints prevent retrieval access.

---

## Tokenizer adaptation route

Tokenizer adaptation is advanced. It should not be the first reflex.

A tokenizer can be inefficient without being impossible to use. The safer first step is to compare base models and tokenizers, run baselines, and decide whether the inefficiency is severe enough to justify architectural or embedding changes.

### Consider tokenizer adaptation when

- byte fallback dominates;
- token/word ratios are extreme;
- context length becomes unusable;
- one script is much more expensive than another;
- raw corpus exists;
- evaluation exists;
- the team can handle embedding/lm_head changes.

### Avoid tokenizer adaptation when

- no clean raw corpus exists;
- no native eval exists;
- the first SFT PoC has not been tried;
- the base model already works acceptably;
- deployment compatibility matters more than token efficiency.

### Tokenizer adaptation sheet

```yaml
tokenizer_adaptation:
  current_tokenizer: <tokenizer-id>
  problem_observed:
    - <byte-fallback-or-extreme-fragmentation-or-script-issue>
  evidence:
    tokens_per_word: <number>
    tokens_per_character: <number>
    examples:
      - <example>
  raw_corpus_available: <yes-or-no>
  eval_available: <yes-or-no>
  adaptation_type: <add-special-tokens-or-vocab-expansion-or-new-tokenizer>
  embedding_resize_needed: <yes-or-no>
  deployment_risk: <low-medium-high>
  decision: <do-not-adapt-yet-or-adapt>
```

### Special tokens

Adding task tags, script tags, or language tags may be safer than replacing the tokenizer, but even adding tokens requires careful handling. In Transformers, adding tokens to a tokenizer requires resizing the model’s token embeddings so the model can represent them.

---

## PEFT, LoRA, and QLoRA

PEFT methods train a small number of adapter parameters on top of a pretrained model. This reduces memory and storage cost and makes artifacts easier to share.

LoRA is a common PEFT method that uses low-rank decomposition to reduce trainable parameters. QLoRA combines LoRA-style adaptation with a quantized base model to reduce memory requirements further.

### Use LoRA/QLoRA when

- compute is limited;
- you want a cheap first PoC;
- you want to release a small adapter;
- you want to compare routes quickly;
- full fine-tuning is unnecessary or too costly.

### Do not overtrust LoRA/QLoRA

LoRA/QLoRA is a good default for a first PoC, not a guarantee. In low-resource languages, the base model, tokenizer, script, corpus quality, and native evaluation can matter more than the adapter method itself.

### Adapter lifecycle

An adapter is not a complete model. A reusable adapter release must pin the base model, tokenizer, chat template, PEFT configuration, and evaluation setup.

```yaml
adapter_lifecycle:
  base_model: <repo-id>
  base_model_revision: <commit-or-tag>
  tokenizer: <repo-id>
  tokenizer_revision: <commit-or-tag>
  chat_template_source: <tokenizer-config-or-model-card-or-custom>
  peft_method: <lora-or-qlora>
  lora_rank: <rank>
  lora_alpha: <alpha>
  target_modules:
    - <module-name>
  quantization: <none-or-4bit-or-8bit>
  adapter_saved: <yes-or-no>
  merged_model_saved: <yes-or-no>
  export_format:
    - <hf-or-gguf-or-other>
  eval_after_adapter: <yes-or-no>
  eval_after_merge_or_export: <yes-or-no>
```

### Merge or not?

| Option | Use when | Risk |
|---|---|---|
| adapter only | small release, flexible reuse | requires exact base model and tokenizer |
| merged model | simpler deployment | larger artifact, license/redistribution issues |
| quantized export | local inference | possible quality/export/template issues |
| multiple adapters | many tasks/languages | serving complexity |

### Adapter release checklist

```yaml
adapter_release:
  adapter_repo: <repo-id>
  base_model: <base-model-id>
  base_model_license: <license>
  tokenizer: <tokenizer-id>
  chat_template_recorded: <yes-or-no>
  peft_config_included: <yes-or-no>
  adapter_config_included: <yes-or-no>
  training_data_summary: <summary>
  eval_before_training: <summary>
  eval_after_adapter: <summary>
  eval_after_merge_or_export: <summary>
  known_failures:
    - <failure>
```

---

## Evaluation lifecycle

Do not evaluate only training loss. For low-resource languages, compare the base model, adapter model, merged model, and exported model on the same native-reviewed examples.

### Evaluation layers

| Layer | Tool / method | Why |
|---|---|---|
| native micro-eval | 50–300 reviewed examples | most important language-quality signal |
| standard benchmark | LightEval or lm-eval if tasks exist | comparability |
| custom task | LightEval custom task or simple script | local script/culture/task coverage |
| deployment eval | GGUF/Ollama/vLLM/custom runtime | export may change behavior |
| contamination check | overlap scripts or source audit | train/eval leakage |
| qualitative review | side-by-side outputs | naturalness and contamination |

### Evaluation lifecycle sheet

```yaml
evaluation_lifecycle:
  native_micro_eval_available: <yes-or-no>
  eval_example_count: <number>
  base_model_eval_done: <yes-or-no>
  adapter_model_eval_done: <yes-or-no>
  merged_model_eval_done: <yes-or-no>
  exported_model_eval_done: <yes-or-no>
  standard_benchmark_used: <yes-or-no>
  custom_task_used: <yes-or-no>
  contamination_check_done: <yes-or-no>
  qualitative_review_done: <yes-or-no>
```

### LightEval

LightEval is useful when you need a structured LLM evaluation toolkit, existing tasks, custom tasks, custom metrics, and sample-level outputs for debugging. For low-resource languages, custom tasks are often more important than leaderboard-style tasks.

### lm-evaluation-harness

The EleutherAI lm-evaluation-harness is widely used for benchmark evaluation and can be useful for comparing base and tuned models. It also has routes relevant to GGUF or local-format evaluation depending on backend support.

### Custom evaluation

A custom low-resource evaluation may be as simple as:

```yaml
custom_eval_item:
  id: <id>
  task: <translation-or-qa-or-summarization-or-script>
  prompt: <prompt>
  reference_or_review_note: <reference-or-note>
  target_language: <language-name>
  script: <script>
  expected_failure_modes:
    - <related-language-drift-or-script-error>
```

Evaluation should be repeatable. Store prompts, model outputs, reviewer labels, and version information.

---

## Export and deployment

Training success does not guarantee deployment success.

If you export, merge, quantize, convert to GGUF, serve with another framework, or load adapters dynamically, re-run the same evaluation set.

### Export sanity checklist

```yaml
export_sanity:
  export_format: <hf-or-gguf-or-ollama-or-vllm-or-sglang>
  same_chat_template_used: <yes-or-no>
  eos_token_checked: <yes-or-no>
  tokenizer_included_or_referenced: <yes-or-no>
  native_eval_rerun_after_export: <yes-or-no>
  long_generation_tested: <yes-or-no>
  script_fidelity_tested: <yes-or-no>
  related_language_drift_tested: <yes-or-no>
```

### GGUF / local inference

Unsloth documentation emphasizes that saved or exported models must use the same chat template as training and the correct EOS token when run in other frameworks such as llama.cpp or Ollama. This matters because a template or EOS mismatch can create strange generation behavior that looks like model failure.

### Serving options

| Serving pattern | Use when | Caveat |
|---|---|---|
| Transformers + adapter | simple local eval | slower but transparent |
| merged HF model | simpler single artifact | larger and less flexible |
| GGUF / llama.cpp / Ollama | local inference | template/EOS/export eval required |
| vLLM LoRA serving | serving adapters efficiently | security and configuration caveats |
| SGLang LoRA serving | multi-adapter serving | advanced deployment stack |
| RAG service | document-grounded system | retrieval and access control needed |

### Deployment warning

Serving is not the same as training. A model can pass notebook evaluation and fail after export because of template, tokenizer, quantization, context, runtime, or stop-token differences.

---

## Reproducibility and run sheets

A fine-tuning run should be documented even if it fails.

### Fine-tuning run sheet

```yaml
finetuning_run:
  run_id: <id>
  date: <date>
  base_model: <model-id>
  base_model_revision: <revision-or-commit>
  tokenizer: <tokenizer-id>
  tokenizer_revision: <revision-or-commit>
  chat_template: <template-name-or-source>
  training_route:
    - <sft-or-cpt-or-dpo-or-rag>
  library_stack:
    transformers: <version>
    datasets: <version>
    trl: <version>
    peft: <version>
    unsloth: <version-or-none>
    bitsandbytes: <version-or-none>
  peft:
    method: <lora-or-qlora-or-none>
    r: <rank>
    alpha: <alpha>
    target_modules:
      - <module-name>
  quantization: <none-or-4bit-or-8bit>
  dataset_format: <text-or-prompt-completion-or-conversational-or-preference>
  train_examples: <number>
  eval_examples: <number>
  eval_sets:
    - <eval-set-name>
  export:
    adapter_saved: <yes-or-no>
    merged_model_saved: <yes-or-no>
    gguf_saved: <yes-or-no>
  known_risks:
    - <risk>
```

### Failed run sheet

```yaml
failed_run:
  run_id: <id>
  failure_stage: <data-format-training-eval-export-serving>
  symptoms:
    - <symptom>
  suspected_causes:
    - <chat-template-or-tokenizer-or-data-or-eos-or-quantization>
  artifacts_preserved:
    - <logs-or-configs-or-outputs>
  decision:
    - <retry-fix-data-stop>
```

A failed run can still be useful if it records that a model drifts into a related language, breaks a script after export, or cannot handle the selected chat template.

---

## Release checklist

Before releasing a fine-tuned model, adapter, or exported artifact:

```yaml
release_checklist:
  artifact_type: <adapter-merged-model-gguf-rag-system>
  base_model_documented: <yes-or-no>
  tokenizer_documented: <yes-or-no>
  chat_template_documented: <yes-or-no>
  training_data_summary_documented: <yes-or-no>
  synthetic_data_disclosed: <yes-or-no>
  native_validation_documented: <yes-or-no>
  evaluation_report_included: <yes-or-no>
  known_failure_modes_documented: <yes-or-no>
  license_clear: <yes-or-no>
  intended_use_documented: <yes-or-no>
  out_of_scope_use_documented: <yes-or-no>
  correction_or_removal_contact: <contact>
```

### Model card fields

```yaml
model_card_fields:
  model_name: <name>
  base_model: <base-model-id>
  tokenizer: <tokenizer-id>
  adapter_or_full_model: <adapter-or-full>
  target_language: <language-name>
  target_script: <script>
  target_variety: <variety>
  training_route: <sft-or-cpt-sft-or-dpo>
  training_data_summary: <summary>
  synthetic_data_used: <yes-or-no>
  validation_summary: <summary>
  evaluation_summary: <summary>
  known_failures:
    - <failure>
  intended_use:
    - <use>
  out_of_scope_use:
    - <use>
  license: <license>
```

---

## Worked route patterns

### Pattern A: validated instruction data, model partly works

```yaml
diagnosis:
  base_model_language_ability: partial
  tokenizer_risk: medium
  instruction_data: validated
  native_eval: available
route:
  - tokenizer_fixed_sft
  - peft_lora_or_qlora
  - evaluate_base_vs_adapter
  - export_and_rerun_eval
```

### Pattern B: raw corpus exists, model barely reads language

```yaml
diagnosis:
  base_model_language_ability: weak
  raw_corpus: available
  corpus_quality: audited
  native_eval: available
route:
  - cpt
  - evaluate_after_cpt
  - sft
  - evaluate_after_sft
```

### Pattern C: output is understandable but unnatural

```yaml
diagnosis:
  base_or_sft_model: usable
  common_failure: unnatural_or_wrong_register
  reviewers: available
route:
  - generate_multiple_candidates
  - native_side_by_side_review
  - dpo
  - evaluate_on_separate_native_micro_eval
```

### Pattern D: local facts missing

```yaml
diagnosis:
  language_ability: acceptable
  local_knowledge: weak
  trusted_documents: available
route:
  - rag_pilot
  - retrieval_relevance_eval
  - answer_faithfulness_eval
  - language_quality_eval
  - fine_tune_only_if_needed
```

### Pattern E: export breaks output

```yaml
diagnosis:
  notebook_eval: passed
  exported_eval: failed
  suspected_cause:
    - chat_template
    - eos_token
    - tokenizer
    - quantization
route:
  - compare_rendered_prompts
  - rerun_base_adapter_exported_eval
  - fix_template_or_export_config
```

---

## Common fine-tuning accidents

| Accident | Likely cause | Fix |
|---|---|---|
| model answers in related language | data contamination or weak base model | contrast eval, corpus audit, CPT/SFT with reviewed data |
| model changes script | script policy missing | script labels, script fidelity eval |
| tuned model worse than base | bad data or overfitting | inspect training examples, reduce epochs, improve eval |
| model repeats prompt | chat template or target formatting error | inspect rendered examples |
| generation never stops | EOS/stop token issue | check tokenizer and runtime config |
| adapter cannot load | base model/tokenizer mismatch | pin base model and adapter config |
| merged model differs from adapter | merge/export issue | eval after merge |
| GGUF output gibberish | template/EOS/export mismatch | rerun export sanity check |
| DPO makes output worse | poor preference labels | audit chosen/rejected reasons |
| high automatic score, bad reviewer score | metric mismatch | trust error analysis and native review |

---

## Dataset shape mini-examples

Dataset shape is a decision, not a storage detail. Two datasets can contain the same human-visible text but train very different behavior depending on how the fields are arranged.

### Language modeling example

Use this shape for raw text or continued-pretraining-like work.

````json
{"text": "<target-language paragraph or sentence>"}
````

Use when the goal is to adapt the model to the distribution of the language, script, domain, or corpus style. Do not expect this format alone to teach instruction-following behavior.

### Prompt-completion example

Use this shape for simple single-turn tasks.

````json
{
  "prompt": "Translate the following sentence into <target language>: <source sentence>",
  "completion": "<target-language answer>"
}
````

This is useful when the task has a clear input/output boundary. The risk is that the prompt may be mostly in a high-resource language while the completion is in the target language. That can teach format compliance without teaching robust target-language interaction.

### Conversational example

Use this shape for chat/instruction data when a model-specific chat template should be applied.

````json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant that answers in <target language>."},
    {"role": "user", "content": "<user request>"},
    {"role": "assistant", "content": "<target-language answer>"}
  ]
}
````

This format is practical, but dangerous if the final rendered prompt is not inspected. TRL’s `SFTTrainer` can apply chat templates automatically for conversational datasets, so a dataset that already contains special tokens can be accidentally double-templated.

### Preference example

Use this shape for DPO or similar preference-tuning methods.

````json
{
  "prompt": "<prompt>",
  "chosen": "<preferred target-language answer>",
  "rejected": "<less preferred answer>"
}
````

For low-resource languages, `chosen` should not merely mean “longer” or “more polished.” It may mean more natural, less contaminated by a related language, better script fidelity, more appropriate register, or safer treatment of cultural material.

### Dataset shape accident table

| Accident | What happened | How to catch it |
|---|---|---|
| raw text used as chat data | trainer sees plain paragraphs, not instruction turns | inspect dataset rows before trainer setup |
| chat data used as raw text | model learns literal role markers | render examples and inspect tokenized strings |
| prompt included in completion | model learns to repeat the prompt | inspect labels or training target span |
| completion lacks EOS | generation may continue into next example style | inspect EOS handling and generated outputs |
| preference pair lacks reviewer reason | DPO target is not interpretable | require reason/error tags |
| synthetic examples not marked | evaluation and documentation become ambiguous | add `synthetic.used` field |
| mixed scripts in one field | model learns uncontrolled script switching | add script metadata and script-specific eval |

---

## Labeling and masking decisions

For instruction tuning, the project must decide which tokens should contribute to loss. Many beginner guides present SFT as “feed prompt and answer,” but the actual learning signal depends on how labels are constructed.

### Two common policies

| Policy | Description | Use when | Risk |
|---|---|---|---|
| train on full sequence | prompt and completion tokens both contribute to loss | simple language-modeling-like setup | model may learn to reproduce prompts |
| train on completion only | prompt tokens are context, completion tokens are target | prompt-completion or assistant-response SFT | masking bugs can silently break training |

Low-resource language projects should record the policy because it affects how much target-language text the model actually learns from. If the prompt is in English and the completion is in the target language, full-sequence loss may spend much of the update budget on English prompt structure.

### Loss policy sheet

````yaml
loss_policy:
  dataset_format: <text-or-prompt-completion-or-conversational>
  train_on_prompt_tokens: <yes-or-no>
  train_on_assistant_tokens_only: <yes-or-no>
  prompt_language: <language-name>
  completion_language: <language-name>
  target_language_token_share_estimate: <low-medium-high>
  masking_checked_with_sample: <yes-or-no>
  notes: <notes>
````

### Low-resource warning

If only a small number of target-language completions exist, it is worth checking whether the trainer is actually training on those completions rather than mostly on prompts, templates, or separators.

---

## Prompt language policy

A fine-tuning dataset can use prompts in the target language, a high-resource bridge language, or a mixture. Each choice teaches a different behavior.

| Prompt policy | Example | Use when | Risk |
|---|---|---|---|
| target-language prompt | user asks in target language | local chat/instruction use | harder to create if prompt writers are scarce |
| bridge-language prompt | English/Hindi/French prompt, target answer | translation or bilingual assistant route | model may not learn target-language user intent |
| bilingual prompt | both bridge and target text | transition dataset, reviewer convenience | may encourage code-switching |
| script-tagged prompt | explicit script instruction | multi-script route | model may obey tag but not content |
| task-template prompt | fixed prompt frame | data generation and controlled evaluation | overfits template style |

### Prompt policy sheet

````yaml
prompt_language_policy:
  target_language: <language-name>
  prompt_languages:
    - <language-name>
  answer_language: <language-name>
  script_instruction_used: <yes-or-no>
  bilingual_prompts_used: <yes-or-no>
  code_switching_allowed: <yes-or-no>
  intended_user_behavior: <target-language-user-or-bridge-language-user-or-both>
  eval_matches_prompt_policy: <yes-or-no>
````

A small but useful experiment is to evaluate the same model with prompts in the target language, a bridge language, and a script-tagged format. If performance only works in the bridge language, the model may not be ready for target-language interaction.

---

## Chat template rendered example workflow

A rendered prompt check is cheap and catches many failures before training.

### Workflow

1. Select one short example and one long example.
2. Apply the tokenizer’s chat template exactly as the trainer will apply it.
3. Save the rendered text.
4. Ask a reviewer or developer to inspect whether roles, system prompt, user prompt, and assistant answer appear in the expected order.
5. Tokenize the rendered text and inspect token counts.
6. Generate from the base model using the same rendered style.
7. Repeat after export.

### Rendered example inspection sheet

````yaml
rendered_example_inspection:
  model: <model-id>
  tokenizer: <tokenizer-id>
  dataset_example_id: <id>
  rendered_text_saved: <yes-or-no>
  role_markers_expected: <yes-or-no>
  assistant_answer_in_target_span: <yes-or-no>
  special_tokens_duplicated: <yes-or-no>
  eos_token_present: <yes-or-no>
  target_language_visible_to_reviewer: <yes-or-no>
  token_count: <number>
  decision: <safe-to-train-or-fix-template>
````

### Practical warning

If the rendered prompt looks strange to a developer, it may still be correct for that model. If it looks strange because the dataset is double-templated, missing EOS, or has the assistant answer in the wrong place, it is not safe to train.

---

## Continued pretraining practical notes

Continued pretraining is attractive for low-resource languages, but it is easy to misuse. It should be treated as a corpus-quality and evaluation project, not a magic language injection step.

### CPT should have a narrow reason

Good reasons:

- the base model can barely read the language;
- raw text exists and has been audited;
- the domain is unusual and raw text is available;
- SFT alone produces shallow formatting improvements but weak language ability;
- the tokenizer is acceptable enough to train through.

Weak reasons:

- “we have a lot of random web text”;
- “loss went down”;
- “we want to use all available data”;
- “the language is low-resource, so CPT must be needed.”

### CPT corpus audit sheet

````yaml
cpt_corpus_audit:
  corpus_name: <name>
  token_estimate: <number>
  target_language_ratio: <percent>
  scripts:
    - <script>
  domains:
    - <domain>
  deduplicated: <yes-or-no>
  boilerplate_removed: <yes-or-no>
  related_language_leakage_estimate: <low-medium-high>
  native_sample_reviewed: <yes-or-no>
  rights_status: <clear-unclear-restricted>
  safe_for_cpt: <yes-or-no>
````

### CPT evaluation ladder

| Step | Evaluate what |
|---|---|
| base model | initial language/script ability |
| after CPT | language familiarity and continuation behavior |
| after SFT | instruction-following in target language |
| after merge/export | deployment behavior |

Do not skip the “after CPT before SFT” evaluation. If CPT makes the model more fluent but more domain-skewed, it is better to discover that before adding instruction data.

---

## DPO as a native-comparison workflow

DPO is often described as a training algorithm. In low-resource languages, the harder part is not the optimizer. The harder part is creating preference pairs that reflect actual language quality.

### Preference reasons worth recording

| Preference reason | What it captures |
|---|---|
| meaning | chosen preserves meaning better |
| naturalness | chosen sounds like a speaker would write it |
| script fidelity | chosen preserves requested script |
| variety/register | chosen fits the target community or use case |
| contamination | rejected drifts into another language |
| cultural fit | chosen handles local names, kinship, politeness, or references better |
| safety | chosen avoids restricted or harmful handling |
| uncertainty | reviewer cannot decide confidently |

### DPO small-batch workflow

```text
collect prompts
  -> generate 2-4 candidates per prompt
  -> blind or semi-blind reviewer comparison
  -> record chosen/rejected/reason
  -> inspect disagreement
  -> train small DPO run
  -> evaluate on separate native micro-eval
```

### DPO disagreement sheet

````yaml
dpo_disagreement:
  prompt_id: <id>
  reviewer_ids:
    - <id>
  chosen_by_reviewers:
    - <candidate-id>
  disagreement_type: <dialect-register-meaning-style-uncertainty>
  resolution: <keep-both-drop-example-use-as-ambiguity-note>
  notes: <notes>
````

Reviewer disagreement should not always be collapsed. It may reveal dialect or register boundaries that the project should document.

---

## Decontamination and overlap checks

Small datasets make contamination easy. A low-resource fine-tuning project may have only hundreds or thousands of examples, so accidental overlap between training, prompt iteration, preference data, and evaluation can be large enough to invalidate claims.

Open Instruct releases scripts for measuring overlap between instruction-tuning datasets and evaluation datasets. The details may not be reusable for every small project, but the principle is: evaluation examples need active protection.

### Overlap check sheet

````yaml
overlap_check:
  training_sources:
    - <source>
  eval_sources:
    - <source>
  preference_sources:
    - <source>
  exact_string_overlap_checked: <yes-or-no>
  normalized_overlap_checked: <yes-or-no>
  near_duplicate_checked: <yes-or-no>
  source_document_overlap_checked: <yes-or-no>
  prompt_iteration_overlap_checked: <yes-or-no>
  result: <clear-risk-invalid>
````

### Practical low-cost checks

| Check | What it catches |
|---|---|
| exact string match | copied examples |
| normalized exact match | Unicode-normalization duplicates |
| lowercased/whitespace-normalized match | trivial formatting changes |
| n-gram overlap | near duplicates |
| source document overlap | same book/page used in train and eval |
| prompt history audit | examples used during prompt development |

Do not use final evaluation examples as prompt-debugging examples. Once an example is used repeatedly to tune prompts, it should no longer be treated as a clean final evaluation item.

---

## Evaluation implementation notes

Low-resource evaluation should combine small human-reviewed sets with whatever structured tooling is practical.

### LightEval route

LightEval is useful when you want multiple backends, custom tasks, and sample-by-sample outputs. The sample-level output matters because low-resource errors are often qualitative: script drift, related-language contamination, unnatural register, or culturally wrong terms.

A minimal custom task should record:

````yaml
custom_task_design:
  task_name: <name>
  dataset_source: <hf-dataset-or-jsonl-or-local-file>
  prompt_function: <description>
  expected_output_type: <free-form-or-multiple-choice-or-loglikelihood>
  metrics:
    - <metric>
  sample_level_outputs_saved: <yes-or-no>
  native_review_join_key: <id-field>
````

### lm-evaluation-harness route

lm-evaluation-harness is useful for benchmark comparisons and can evaluate GGUF models through the Hugging Face backend when configured with model weights, `gguf_file`, and tokenizer information. This is useful after local export because export can change behavior.

### Evaluation routing table

| Need | Route |
|---|---|
| inspect every failure | LightEval sample-level outputs or custom script |
| compare common benchmark tasks | lm-evaluation-harness or LightEval |
| test GGUF export | lm-eval GGUF route or custom runtime eval |
| test script fidelity | custom generation eval + native review |
| test RAG faithfulness | retrieval relevance + answer faithfulness rubric |
| test DPO impact | side-by-side native review before/after DPO |

---

## Export and serving accident lab

Export failures are common because deployment changes the model environment. The trained adapter may work in a notebook and fail as a merged model, GGUF file, Ollama model, vLLM endpoint, or SGLang service.

### Accident table

| Accident | Likely cause | Where to inspect |
|---|---|---|
| long generations become gibberish | EOS or chat template mismatch | Unsloth/GGUF export config, runtime template |
| model ignores system instruction | template mismatch | rendered prompt in runtime |
| adapter works but merged model fails | merge or dtype issue | merge logs, post-merge eval |
| GGUF output differs from HF output | tokenizer/template/quantization | compare rendered prompts and tokenization |
| Ollama model uses wrong prompt format | Modelfile `TEMPLATE` mismatch | `ollama show` / Modelfile |
| vLLM/SGLang adapter route fails | adapter path/name/config issue | serving logs and adapter config |
| target script degrades after quantization | quantization/runtime artifact | script-fidelity eval after export |

### Runtime comparison sheet

````yaml
runtime_comparison:
  model_or_adapter: <id>
  eval_set: <name>
  runtimes:
    - runtime: transformers_adapter
      score_or_review_summary: <summary>
    - runtime: merged_hf_model
      score_or_review_summary: <summary>
    - runtime: gguf_or_ollama
      score_or_review_summary: <summary>
    - runtime: vllm_or_sglang
      score_or_review_summary: <summary>
  differences_observed:
    - <difference>
  release_safe_runtime: <runtime-or-none>
````

### Ollama note

Ollama Modelfiles include fields such as `FROM`, `PARAMETER`, `TEMPLATE`, `SYSTEM`, `ADAPTER`, `LICENSE`, `MESSAGE`, and `REQUIRES`. If a fine-tuned model or adapter is run through Ollama, the template and adapter relationship should be recorded because the runtime prompt format can differ from the training environment.

### Multi-adapter serving note

vLLM and SGLang are relevant when serving adapters rather than only testing them. SGLang’s LoRA serving documentation states that SGLang can use LoRA adapters with a base model and support multiple adapters in a single batch. This is useful for multi-language or multi-task deployments, but it introduces serving configuration as a new source of errors.

---

## Low-resource fine-tuning FAQ

### Should the first run use LoRA, QLoRA, or full fine-tuning?

Usually LoRA or QLoRA. The first run is a diagnostic artifact. It should be cheap, reversible, and easy to compare against the base model. Full fine-tuning may be useful later, but it is rarely the best first move when data and evaluation are still uncertain.

### Should the tokenizer be changed?

Usually not at first. Compare tokenizers, measure fragmentation, and run a baseline. Tokenizer changes affect embeddings, compatibility, export, and reproducibility. They are worth considering only when tokenizer evidence is strong and corpus/evaluation support exists.

### Should prompts be in English or the target language?

It depends on the intended use. If users will ask in the target language, evaluate target-language prompts. If the product is translation from English into the target language, English prompts may be acceptable. If both are needed, test both.

### Is DPO useful with only a few reviewers?

Potentially, but use it carefully. A few high-quality reviewer comparisons can be useful, but disagreement and uncertainty should be recorded. DPO data should not replace final evaluation.

### Can synthetic data be enough?

Synthetic data can be enough for a pilot, not for a strong language-quality claim unless it is reviewed and evaluated independently. Synthetic-only training and synthetic-only evaluation is a circular setup.

### What if the model improves formatting but worsens language quality?

That is common. Keep format compliance and language quality separate in evaluation. A model can follow instructions better while sounding less natural.

### What if the base model is already decent?

Consider RAG, prompt formatting, or small SFT before CPT. Do not run CPT just because the language is low-resource.

### What if export breaks the model?

Treat export as a model change. Re-run the same native micro-eval and compare rendered prompts, EOS tokens, tokenizer files, quantization settings, and runtime templates.

---

## Fine-tuning parking lot candidates

These are not required sections, but they are useful ideas to keep available.

### The 50-example trap

A small SFT set can teach output style and format quickly, creating the illusion of language improvement. If the examples are synthetic or templated, the model may simply learn the teacher’s pattern. Always compare native naturalness, not only task format.

### The bridge-language assistant

Some low-resource assistants work only when instructed in a bridge language. That may be acceptable for translator tools or bilingual workflows, but it is not the same as a target-language chat assistant.

### The script tag superstition

Adding “answer in \<script\>” can improve script fidelity, but it can also hide weak language ability. Evaluate content quality separately from script compliance.

### The adapter orphan

An adapter without its base model, tokenizer, chat template, and PEFT config is an orphan artifact. It may be small, but it is not independently usable.

### The benchmark souvenir

A few good-looking benchmark outputs make nice demos but poor evidence. Keep the benchmark separate, score it systematically, and record failures.

---

## Public source shelf

### TRL public source links

- [TRL documentation](https://huggingface.co/docs/trl/en/index)
- [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer)
- [TRL DPOTrainer](https://huggingface.co/docs/trl/en/dpo_trainer)
- [TRL dataset formats](https://huggingface.co/docs/trl/v0.25.1/en/dataset_formats)
- [TRL PEFT integration](https://huggingface.co/docs/trl/en/peft_integration)

### PEFT and adapters

- [PEFT documentation](https://huggingface.co/docs/peft/en/index)
- [PEFT LoRA guide](https://huggingface.co/docs/peft/en/developer_guides/lora)
- [Transformers PEFT integration](https://huggingface.co/docs/transformers/en/peft)
- [QLoRA paper](https://arxiv.org/abs/2305.14314)

### Chat templates and tokenizers

- [Transformers chat templates](https://huggingface.co/docs/transformers/en/chat_templating)
- [Transformers tokenizer docs](https://huggingface.co/docs/transformers/en/main_classes/tokenizer)

### Unsloth public source links

- [Unsloth fine-tuning LLMs guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide)
- [Unsloth continued pretraining](https://unsloth.ai/docs/basics/continued-pretraining)
- [Unsloth chat templates](https://unsloth.ai/docs/basics/chat-templates)
- [Unsloth GGUF export](https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf)
- [Unsloth troubleshooting and FAQs](https://unsloth.ai/docs/basics/troubleshooting-and-faqs)

### Evaluation and open recipes

- [LightEval](https://huggingface.co/docs/lighteval/en/index)
- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/)
- [Open Instruct](https://github.com/allenai/open-instruct)
- [Tülu 3 paper](https://arxiv.org/abs/2411.15124)
- [Open R1](https://huggingface.co/open-r1)

---


### Deployment and serving

- [Ollama Modelfile reference](https://docs.ollama.com/modelfile)
- [Ollama API show model information](https://github.com/ollama/ollama/blob/main/docs/api.md)
- [vLLM](https://vllm.ai/)
- [vLLM GitHub](https://github.com/vllm-project/vllm)
- [SGLang LoRA serving](https://sgl-project.github.io/advanced_features/lora.html)
- [S-LoRA paper](https://arxiv.org/abs/2311.03285)

### Decontamination and post-training references

- [Open Instruct decontamination scripts](https://github.com/allenai/open-instruct/tree/main/decontamination)
- [Open Instruct decontamination README](https://github.com/allenai/open-instruct/blob/main/decontamination/README.md)
- [Instruction Tuning with Loss Over Instructions](https://openreview.net/forum?id=GcZgo9ffGt)

## Fine-tuning practice shelf: Unsloth, HF posts, and operational checks

Fine-tuning guidance changes quickly. For low-resource language work, new tool support matters because model families, chat templates, export formats, quantization modes, and preference-training recipes change faster than general methodology.

This shelf collects practical sources that are useful not because they are all low-resource-language projects, but because they expose operational failure modes: dataset shape, chat template handling, continued pretraining, GGUF export, local inference, resource-constrained LoRA/QLoRA, and small-model post-training.

### Why Unsloth articles and docs are especially useful

Unsloth is valuable for this guide because it sits close to practitioner pain points:

- running and training on limited hardware;
- LoRA/QLoRA workflows;
- continued pretraining for new languages or domains;
- model-family-specific tutorials;
- chat-template handling;
- GGUF export for llama.cpp / Ollama style deployment;
- local experimentation and side-by-side comparison.

This does not mean Unsloth is the only route. It means Unsloth documentation often turns abstract fine-tuning advice into concrete failure checks.

### Unsloth source shelf

| Source | What to learn from it | Where it fits |
|---|---|---|
| [Unsloth Fine-tuning LLMs Guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide) | fine-tuning use cases, hardware-conscious route, practical task framing | route selection, first PoC |
| [Unsloth Continued Pretraining](https://unsloth.ai/docs/basics/continued-pretraining) | CPT for new languages or out-of-distribution domains | CPT → SFT route |
| [Unsloth Chat Templates](https://unsloth.ai/docs/basics/chat-templates) | Conversational, ChatML, ShareGPT, Alpaca and custom format handling | dataset rendering, prompt audit |
| [Unsloth Saving to GGUF](https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf) | export failures, chat template mismatch, EOS token issues | deployment sanity |
| [Unsloth Troubleshooting & FAQs](https://unsloth.ai/docs/basics/troubleshooting-and-faqs) | common causes of poor exported output | failure diagnosis |
| [Unsloth Multi-GPU Fine-tuning](https://unsloth.ai/docs/basics/multi-gpu-training-with-unsloth) | distributed training options through Accelerate/DeepSpeed routes | scaling beyond first GPU |
| [Unsloth Studio](https://unsloth.ai/docs/new/studio) | local model running, training, comparison, data recipes, sandboxed execution | practical iteration environment |
| [Unsloth Qwen3 guide](https://unsloth.ai/docs/models/tutorials/qwen3-how-to-run-and-fine-tune) | model-family-specific training and RL support | model-family appendix |
| [Unsloth Gemma 3 guide](https://unsloth.ai/docs/models/tutorials/gemma-3-how-to-run-and-fine-tune) | multilingual model-family route and GGUF/local deployment | model-family appendix |
| [Unsloth Gemma 4 training guide](https://unsloth.ai/docs/models/gemma-4/train) | model-family-specific multilingual fine-tuning advice | model-family appendix |

### Operational lessons from Unsloth-style workflows

| Lesson | Practical consequence |
|---|---|
| Training and inference must use the same chat template | store rendered prompt examples and template source |
| Export is a new evaluation stage | rerun native micro-eval after GGUF/Ollama/vLLM export |
| EOS and start-of-sequence handling can break otherwise good models | test long generation and stop behavior |
| CPT is for distribution adaptation, not task imitation | use raw text and evaluate before SFT |
| LoRA/QLoRA makes experiments cheaper, not automatically valid | still need native eval and data audit |
| Local side-by-side comparison is useful but not final evaluation | preserve prompts, outputs, reviewer notes |
| Model-family tutorials age quickly | record version, date, and model revision |

### Recent HF fine-tuning articles worth reading

| Source | Useful idea |
|---|---|
| [Fine-tune Llama 3.1 Ultra-Efficiently with Unsloth](https://huggingface.co/blog/mlabonne/sft-llama3) | concrete SFT / LoRA / QLoRA framing and resource tradeoffs |
| [Fine-tune DeepSeek-R1 with a Synthetic Reasoning Dataset](https://huggingface.co/blog/sdiazlor/fine-tune-deepseek-with-a-synthetic-reasoning-data) | synthetic reasoning-data workflow using Unsloth |
| [Fine-Tuning Your First LLM with PyTorch and Hugging Face](https://huggingface.co/blog/dvgodoy/fine-tuning-llm-hugging-face) | beginner-friendly full pipeline framing |
| [The Large Language Model Course](https://huggingface.co/blog/mlabonne/llm-course) | general background for LoRA/QLoRA, pretraining, instruction tuning, RLHF-style concepts |
| [Open-R1: a fully open reproduction of DeepSeek-R1](https://huggingface.co/blog/open-r1) | open recipe thinking, synthetic reasoning data, reproducibility |
| [Open-R1 Update #2](https://huggingface.co/blog/open-r1/update-2) | large-scale reasoning dataset construction |
| [Open-R1 Update #3](https://huggingface.co/blog/open-r1/update-3) | benchmark/data construction with editorial metadata |

### Low-resource-specific prompt and reasoning caveat

Reasoning data is often English-heavy. If a low-resource language project fine-tunes on English chain-of-thought or English reasoning traces, the model may learn to quote target-language text but reason or explain in English. This can look like a harmless internal-language artifact, but for target-language education, accessibility, and cultural fit, it can be a real product failure.

Add an evaluation category:

```yaml
reasoning_language_eval:
  prompt_language: <language-name>
  expected_reasoning_language: <same-as-prompt-or-allowed-bridge-language>
  output_language: <language-name>
  reasoning_language_drift: <yes-or-no>
  explanation_language_drift: <yes-or-no>
  reviewer_acceptability: <accept-revise-reject>
```

### Fine-tuning article intake card

Use this when reading a new post, tutorial, or model-family guide.

```yaml
finetuning_article_intake:
  source_title: <title>
  source_url: <url>
  publication_or_update_date: <date>
  tool_stack:
    - <trl-or-peft-or-unsloth-or-transformers-or-accelerate>
  model_family:
    - <qwen-or-gemma-or-llama-or-smollm-or-other>
  route_covered:
    - <sft-or-cpt-or-dpo-or-rl-or-export>
  dataset_format:
    - <text-or-messages-or-prompt-completion-or-preference>
  chat_template_notes: <notes>
  export_notes: <notes>
  low_resource_language_relevance: <high-medium-low>
  reusable_for_this_guide:
    - <lesson>
  caveats:
    - <caveat>
```

### Export accident checklist

```yaml
export_accident_check:
  model_runs_well_before_export: <yes-or-no>
  exported_runtime: <gguf-or-ollama-or-vllm-or-sglang-or-other>
  same_chat_template_confirmed: <yes-or-no>
  eos_token_confirmed: <yes-or-no>
  bos_or_start_token_behavior_checked: <yes-or-no>
  tokenizer_files_present_or_referenced: <yes-or-no>
  adapter_merged_correctly: <yes-or-no>
  quantization_level: <f16-q8-q6-q4-other>
  long_generation_tested: <yes-or-no>
  native_micro_eval_rerun: <yes-or-no>
  likely_cause_if_failed:
    - <template-or-eos-or-tokenizer-or-quantization-or-adapter>
```

## Practical fine-tuning stack: Unsloth, TRL, PEFT, and HF tools

The practical fine-tuning stack changes quickly, but the decision structure is stable: choose the route from the bottleneck, keep the first experiment small, make data formatting explicit, preserve evaluation independence, and record enough information that someone else can reproduce the run.

### What each layer is for

| Layer | Practical role | Low-resource caution |
|---|---|---|
| Transformers | Model loading, tokenizers, chat templates, generation | Template mismatch can look like bad language ability |
| Datasets | Loading, filtering, mapping, splitting | Dataset scripts, streaming, and card assumptions can drift |
| PEFT | LoRA/QLoRA/adapters | Adapter success depends on base model and tokenizer fit |
| TRL | SFT, DPO, GRPO, reward-model and post-training trainers | English-centric reward data can create reasoning-language drift |
| Unsloth | Cost-conscious notebooks, optimized training, model-family recipes, export workflows | Fast training does not validate language quality |
| Accelerate/DeepSpeed/FSDP | Scaling and distributed training | Often unnecessary for first low-resource PoC |
| vLLM/Ollama/llama.cpp/GGUF | Serving and local inference | Export/quantization can change behavior; re-test after export |

Useful official links:
- [TRL documentation](https://huggingface.co/docs/trl/en/index)
- [SFT Trainer](https://huggingface.co/docs/trl/en/sft_trainer)
- [DPO Trainer](https://huggingface.co/docs/trl/en/dpo_trainer)
- [PEFT documentation](https://huggingface.co/docs/peft/en/index)
- [LoRA reference](https://huggingface.co/docs/peft/package_reference/lora)
- [Transformers chat templates](https://huggingface.co/docs/transformers/en/chat_templating)
- [Multimodal chat templates](https://huggingface.co/docs/transformers/en/chat_templating_multimodal)

### How to use Unsloth articles

Unsloth posts are most useful when they answer one of these operational questions:

- Does the toolchain support the model family I want?
- What VRAM class does the recipe imply?
- Is there a notebook I can reduce to a tiny smoke test?
- Does the route support SFT, DPO, GRPO, or only inference/export?
- Does the article reveal a model-specific quirk?
- Can the result be exported to a runtime the community can actually use?
- Does the recipe use quantization, dynamic 4-bit, GGUF, or another format that must be retested?

Useful Unsloth links:
- [Unsloth docs](https://unsloth.ai/docs)
- [Fine-tuning LLMs Guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide)
- [Train your own R1 reasoning model with Unsloth](https://unsloth.ai/blog/r1-reasoning)
- [Long-context GRPO](https://unsloth.ai/blog/grpo)
- [Fine-tune Gemma 3 with Unsloth](https://unsloth.ai/blog/gemma3)
- [Fine-tune Mistral Small 3.1 with Unsloth](https://www.unsloth.ai/blog/mistral-small-3.1)
- [Run DeepSeek-R1 / R1 Zero](https://unsloth.ai/blog/deepseek-r1)
- [Unsloth GitHub](https://github.com/unslothai/unsloth)
- [Unsloth model uploads on HF](https://huggingface.co/unsloth/models)

### SFT route: still the default first training route

SFT is the first practical route when the base model can already read the language reasonably and the main problem is behavior, task format, tone, domain conventions, or output structure.

Use SFT when:

- prompts are understood but answers are not formatted correctly;
- the task has clear input-output examples;
- native reviewers can validate outputs;
- the desired behavior can be shown in examples;
- you can keep an independent evaluation set.

Do not use SFT as a magic fix for:

- missing script support;
- severe tokenizer fragmentation;
- no native evaluation;
- missing knowledge that should live in retrieval;
- unlabeled raw text that really calls for CPT or data work.

### DPO route: preference only after SFT has something to prefer

DPO is useful when the model can produce multiple plausible answers and native/bilingual reviewers can say which one is better. It is less useful when the model cannot produce any acceptable answer yet.

Good preference pairs:

- same prompt;
- two realistic candidates;
- reviewer rationale;
- target-language naturalness label;
- faithfulness label;
- safety/cultural acceptability flag;
- source trace.

Bad preference pairs:

- synthetic winner and synthetic loser with no human review;
- English preferences projected into the target language;
- pairs where one answer is obviously broken;
- preferences that reward majority-language norms over target-language norms.

### GRPO/reasoning route: treat as advanced

GRPO-style reasoning recipes are appealing because Open-R1 and Unsloth made them visible and reproducible. For low-resource language work, keep the bar high:

- define the reward/verifier clearly;
- separate task correctness from language correctness;
- check whether reasoning drifts into English;
- avoid training on English-only reasoning traces unless that is intentional;
- keep a native evaluation set outside the reward data;
- document whether visible reasoning is allowed in the product.

### Minimal run-card for any fine-tuning experiment

```yaml
finetuning_run_card:
  run_id: "<date-short-name>"
  route: "<sft-dpo-grpo-cpt-rag-hybrid>"
  tool_stack:
    transformers: "<version>"
    datasets: "<version>"
    peft: "<version-or-na>"
    trl: "<version-or-na>"
    unsloth: "<version-or-na>"
    torch_cuda: "<torch-cuda-summary>"
  base_model:
    model_id: "<model-id>"
    license_checked: "<yes-no>"
    tokenizer_pressure_checked: "<yes-no>"
    chat_template_checked: "<yes-no>"
  data:
    train_examples: "<number>"
    validation_examples: "<number>"
    heldout_examples: "<number>"
    synthetic_share: "<percent>"
    native_reviewed_share: "<percent>"
    scripts: ["<script-1>", "<script-2>"]
  training:
    lora_rank: "<number-or-na>"
    target_modules: "<summary>"
    max_seq_length: "<number>"
    epochs: "<number>"
    learning_rate: "<number>"
    quantization: "<none-4bit-dynamic-gguf-other>"
  evaluation:
    pre_train_baseline_done: "<yes-no>"
    post_train_eval_done: "<yes-no>"
    export_eval_done: "<yes-no>"
    native_reviewer_count: "<number>"
    leakage_check_done: "<yes-no>"
  decision:
    keep_adapter: "<yes-no-retest>"
    merge_or_not: "<merge-keep-adapter-only-undecided>"
    public_claim: "<none-narrow-broad>"
    next_action: "<next-step>"
```

### Chat template smoke test

A surprising number of “bad fine-tune” failures are actually prompt-format failures. Before training, render several examples through the tokenizer chat template and inspect the exact text/tokens that will reach the model.

```yaml
chat_template_smoke_test:
  model_id: "<model-id>"
  tokenizer_has_chat_template: "<yes-no>"
  examples_checked: 5
  roles_supported:
    system: "<yes-no-unknown>"
    user: "<yes-no-unknown>"
    assistant: "<yes-no-unknown>"
    tool: "<yes-no-unknown>"
  rendered_prompt_review:
    generation_prompt_added_correctly: "<yes-no>"
    duplicate_bos_or_eos_observed: "<yes-no>"
    target_language_text_preserved: "<yes-no>"
    script_preserved: "<yes-no>"
    suspicious_extra_english: "<yes-no>"
  decision: "<train-fix-template-change-base>"
```

### Export and quantization re-test

Do not trust the training checkpoint alone. Re-test after:

- adapter loading;
- merge;
- quantization;
- GGUF conversion;
- Ollama/llama.cpp/vLLM serving;
- upload to Hub;
- Space or Endpoint deployment.

Export can change context length assumptions, special tokens, chat template behavior, precision-sensitive behavior, or stop-token behavior. For a low-resource language, the first visible symptom may be script corruption, extra English, broken diacritics, or unnatural repetition.

### Fine-tuning route summary

| Bottleneck | Better first move |
|---|---|
| No trusted eval | Build eval first |
| Poor language reading | Compare base models and tokenizers before SFT |
| Missing current knowledge | RAG first |
| Behavior/style problem | SFT with PEFT/Unsloth/TRL |
| Preference/naturalness problem | SFT, then DPO with native preferences |
| Reasoning/verifiable tasks | GRPO only with clear verifier and language-drift checks |
| Mostly raw text | CPT only after cleaning, rights, and eval gates |
| Mostly documents/images | OCR/VLM acquisition route before training |
| Speech-first community | ASR/transcription route before text SFT |

## Implementation playbooks for SFT, DPO, GRPO, Unsloth, and export

Implementation work should be organized as playbooks. Each playbook has a goal, preconditions, smallest test, failure signs, and stop rules. This prevents a team from treating every tool as the next thing to try.

### Playbook A: SFT with PEFT/LoRA

Use this when the model already has basic language competence and the desired behavior can be demonstrated with examples.

Preconditions:

- tokenizer pressure is acceptable or at least understood;
- chat template has been inspected;
- 100-1000 high-quality examples exist or can be built;
- held-out evaluation exists;
- native review is available;
- synthetic examples, if used, are marked and reviewed.

Smallest test:

- 50-100 training examples;
- 20 held-out examples;
- one base model;
- one LoRA config;
- one export target;
- before/after native review.

Failure signs:

- output language improves but meaning gets worse;
- model overfits exact training phrasing;
- English boilerplate increases;
- script choice becomes unstable;
- local terms are translated away;
- exported model differs from training checkpoint.

Stop rules:

- no improvement over prompting;
- reviewer cannot distinguish trained output from base output;
- training data quality is the visible bottleneck;
- failures are mostly knowledge gaps better handled by RAG.

### Playbook B: DPO after SFT

Use this when the model can already produce plausible outputs and the problem is preference, naturalness, safety, or style.

Preconditions:

- SFT or base model can produce at least one acceptable output for many prompts;
- reviewer preference criteria are defined;
- chosen/rejected pairs are not trivial;
- reviewer rationale is recorded;
- target-language and related-language errors are labeled.

Good DPO pair fields:

```yaml
dpo_pair_low_resource:
  prompt_id: "<id>"
  prompt_language: "<language>"
  prompt_script: "<script>"
  chosen: "<better answer>"
  rejected: "<worse answer>"
  preference_reason:
    naturalness: "<why>"
    faithfulness: "<why>"
    register: "<why>"
    script_policy: "<why>"
    safety: "<why>"
  reviewer_role: "<native-bilingual-domain>"
  synthetic_involved: "<yes-no>"
```

Failure signs:

- DPO rewards shorter but less informative answers;
- DPO rewards majority-language style;
- rejected answers are too obviously bad;
- pairs encode one reviewer’s dialect preference as universal;
- the model becomes safer but less useful.

### Playbook C: GRPO/reasoning with TRL or Unsloth

Use this only when success can be scored by a verifier or rule, and when language behavior is evaluated separately.

Preconditions:

- task correctness can be checked;
- reward/verifier is not merely English fluency;
- target-language answer quality is separately reviewed;
- reasoning-language policy is explicit;
- training and evaluation prompts are separated.

Useful starting links:

- [TRL v1.0](https://huggingface.co/blog/trl-v1)
- [TRL GRPO cookbook](https://huggingface.co/learn/cookbook/en/fine_tuning_llm_grpo_trl)
- [TRL docs](https://huggingface.co/docs/trl/en/index)
- [Open-R1](https://huggingface.co/blog/open-r1)
- [Unsloth R1 reasoning](https://unsloth.ai/blog/r1-reasoning)
- [Unsloth long-context GRPO](https://unsloth.ai/blog/grpo)

Failure signs:

- reward improves but target-language naturalness declines;
- model solves only verifier-shaped examples;
- visible reasoning switches to English;
- GRPO data overlaps too much with SFT/eval;
- judge/verifier misses culturally wrong answers.

### Playbook D: continued pretraining

Use this when the base model does not adequately model the language/domain and there is enough clean raw text.

Preconditions:

- rights are clear;
- raw text is cleaned and deduplicated;
- tokenizer pressure is understood;
- evaluation exists;
- compute budget is realistic;
- the goal is language/domain modeling, not just task formatting.

Failure signs:

- catastrophic forgetting;
- base instruction behavior degrades;
- target language improves only on perplexity, not reviewer quality;
- raw corpus is too narrow;
- noisy OCR dominates.

### Playbook E: RAG instead of fine-tuning

Use this when the model can read the language but lacks current/local/domain knowledge.

Preconditions:

- source documents are trustworthy;
- retrieval works in the target language/script;
- citations or source traces matter;
- knowledge changes over time;
- release rights for documents are clear.

Failure signs:

- encoder retrieves related-language documents too often;
- OCR noise ruins chunks;
- generated answer ignores retrieved text;
- source material is not legally usable;
- reviewers find answers fluent but unsupported.

### Playbook F: Unsloth smoke-test route

Use this when the goal is to cheaply test whether a model family and dataset format are viable.

Smoke-test steps:

1. Pick one Unsloth notebook or doc route.
2. Replace the model with the intended candidate only if supported.
3. Use a tiny reviewed dataset.
4. Train only long enough to detect formatting and language movement.
5. Save adapter separately.
6. Evaluate before merge/export.
7. Merge or export only after the adapter passes.
8. Run the same 25 prompts after export.

Unsloth-specific checks:

- Does the article assume a different GPU than yours?
- Does the route use dynamic quantization?
- Is the model uploaded by Unsloth or the original publisher?
- Are there model-specific caveats in the article?
- Is the export target GGUF, safetensors, Ollama, vLLM, or another runtime?
- Does the tool support your modality: text, vision, audio, embedding?

### Version and drift notes

The fine-tuning stack is version-sensitive. Record versions for:

- `transformers`;
- `datasets`;
- `trl`;
- `peft`;
- `accelerate`;
- `bitsandbytes` if used;
- `unsloth` if used;
- `torch` and CUDA;
- notebook host image if using Colab/Kaggle/Spaces;
- model revision;
- dataset revision.

### Training failure triage

| Symptom | Likely layer | First check |
|---|---|---|
| Loss goes down, outputs worse | Data/eval mismatch | Inspect training samples and eval prompts |
| Output includes role tokens | Chat template | Render prompt before training |
| CUDA error after host change | Runtime/hardware | Check torch/CUDA/GPU support |
| Adapter loads but output unchanged | Adapter config/load path | Confirm target modules and adapter activation |
| DPO unstable | Preference data | Inspect pair quality and beta/config |
| GRPO reward rises, language worsens | Reward design | Add target-language eval outside reward |
| Exported GGUF behaves differently | Export/runtime | Run export regression prompts |
| Model switches script | Data mixture/script policy | Review script distribution |
| Over-refusal increases | Safety transfer | Add target-language benign/sensitive checks |

### Post-training artifact checklist

```yaml
post_training_artifact_checklist:
  adapter_or_model_id: "<id>"
  base_model_revision: "<revision>"
  dataset_revision: "<revision>"
  route: "<sft-dpo-grpo-cpt>"
  training_code_saved: "<yes-no>"
  config_saved: "<yes-no>"
  tokenizer_saved: "<yes-no>"
  chat_template_saved: "<yes-no>"
  eval_report_saved: "<yes-no>"
  model_card_updated: "<yes-no>"
  known_limitations_written: "<yes-no>"
  native_review_summary_written: "<yes-no>"
  export_regression_passed: "<yes-no-na>"
  release_mode: "<public-gated-private-recipe-only-no-release>"
```

### Practical rule

A successful training run is not a finished model. It is a candidate artifact that must survive native review, route-appropriate evaluation, export regression, and release governance.

## Advanced implementation shelf: post-training, adapters, export, and runtime reality

Fine-tuning decisions should be tied to the bottleneck, not to the most recent technique. SFT, CPT, DPO, GRPO, RAG, tokenizer adaptation, and export work are different interventions. They can be combined, but each requires a different gate.

### Method-to-bottleneck matrix

| Method | Use when | Do not use as | Required gate |
|---|---|---|---|
| prompt/template repair | output is bad because prompt rendering is wrong | a language-improvement method | rendered prompt inspection |
| RAG | knowledge is missing but language behavior is acceptable | a fix for weak grammar or script support | trusted retrieval corpus and retrieval eval |
| tokenizer-fixed SFT | model can read the language but task behavior is weak | a cure for absent language representation | native micro-eval and clean SFT data |
| continued pretraining | model barely reads domain/language and raw corpus is clean | a shortcut around review | clean corpus and before/after eval |
| DPO | outputs are understandable but preferences matter | synthetic alignment without reviewers | preference pairs and reviewer reasons |
| GRPO/RL | reward can be defined and verified | generic quality magic | reward design, baseline, and regression tests |
| tool-use QLoRA | fixed tool catalog creates prompt overhead | open-ended tool competence | stable tool schema and tool-use eval |
| tokenizer adaptation | fragmentation is severe and data is sufficient | first PoC | tokenizer report and migration plan |
| merge/export/quantization | deployment needs standalone or local runtime | proof of quality | export regression set |

### Tooling shelf

| Tool/resource | Practical role | Low-resource note |
|---|---|---|
| [TRL v1](https://huggingface.co/blog/trl-v1) | SFT, preference optimization, RL-style post-training | useful when recipes must move with a fast-changing field |
| [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer) | supervised fine-tuning with standard or conversational data | inspect dataset format and chat-template rendering first |
| [PEFT](https://huggingface.co/docs/peft/en/index) | LoRA/QLoRA/adapters | adapter release must name base model and tokenizer |
| [Unsloth fine-tuning guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide) | memory-efficient practical fine-tuning route | good for PoC, but still needs independent eval |
| [Unsloth notebooks](https://unsloth.ai/docs/get-started/unsloth-notebooks) | fast experiments across models/tasks | notebook success is not release readiness |
| [Unsloth GGUF export](https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf) | local runtime export path | re-evaluate after quantization and template changes |
| [Open-R1](https://github.com/huggingface/open-r1) | open reasoning/post-training recipe reference | reason-language drift must be checked |
| [Lighteval](https://huggingface.co/docs/lighteval/en/index) | reproducible eval and sample-level inspection | custom low-resource tasks may be more valuable than standard tasks |
| [vLLM](https://docs.vllm.ai/) and [Ollama](https://docs.ollama.com/) | serving/runtime lanes | chat template and adapter support differ by runtime |

### SFT data format decision table

| Data shape | Good for | Main check |
|---|---|---|
| prompt/completion | simple instruction-following | prompt and completion boundaries are correct |
| messages/chat | assistant behavior and multi-turn examples | chat template renders exactly as expected |
| raw text | CPT/domain adaptation | no instruction claims are made from raw-text loss |
| chosen/rejected pairs | DPO and preference optimization | reviewer reasons exist and pairs are independent |
| tool traces | tool planning and structured output | tool schema and execution assumptions are stable |
| multimodal pairs | OCR/VLM, image-text, document tasks | visual grounding and text extraction are evaluated separately |

### Prompt-language ablation

A model may appear weak in the target language because the system prompt, chat template, or instruction language is wrong. Run a small ablation before changing training data.

| Variant | What it reveals |
|---|---|
| target-language instruction | whether the model follows the language directly |
| English instruction + target-language answer request | bridge-language control |
| bilingual instruction | whether bridge language improves compliance |
| script-tagged instruction | script policy sensitivity |
| no system prompt | default model behavior |
| few-shot native examples | whether format examples unlock behavior |

```yaml
prompt_language_ablation:
  base_model: "<hf-model-id>"
  target_language: "<language-variety-script>"
  tasks:
    - "<task>"
  prompt_variants:
    - "target_language_instruction"
    - "english_instruction_target_answer"
    - "bilingual_instruction"
    - "script_tagged_instruction"
    - "few_shot_native_examples"
  evaluation_method: "<native-review-automatic-both>"
  decision: "<template-fix-sft-data-fix-route-change>"
```

### Post-training timeline

| Phase | Artifact | Stop condition |
|---|---|---|
| pre-run | dataset format card, rendered prompt sample, eval set | prompt rendering is wrong |
| first SFT | small adapter, training log, before/after eval | gains are formatting-only |
| route split | SFT vs CPT vs RAG vs DPO decision | bottleneck unclear |
| preference stage | pair card and disagreement log | preferences are synthetic-only or unreviewed |
| RL/GRPO stage | reward card and regression set | reward is not language-valid |
| export | merged model or GGUF plus template | export changes output shape |
| release | model card, dataset card, known failures | claims exceed evidence |

### Export regression ladder

The exported model is a new artifact. It should be tested like one.

| Runtime lane | What can change | Regression check |
|---|---|---|
| adapter in Transformers | base model, adapter loading, tokenizer | compare against base and training-time eval |
| merged model | merge precision, tokenizer files, generation config | compare 20-80 stable examples |
| GGUF | quantization, chat template, stop tokens | run local-runtime eval |
| Ollama | Modelfile template and parameters | check instruction boundaries |
| vLLM/SGLang | serving flags, LoRA support, batching | compare served output to local output |
| Space/API demo | dependency versions and runtime contract | clean rebuild and smoke test |

### Practical Unsloth-specific cautions

Unsloth can be a strong practical route for cost-conscious experiments, especially with LoRA/QLoRA and current model-family notebooks. Treat it as an implementation accelerator, not as a validation shortcut.

| Unsloth advantage | Keep this caution attached |
|---|---|
| fast notebook path | notebook defaults may not match your target data format |
| QLoRA accessibility | lower VRAM does not remove evaluation needs |
| broad model-family support | model-family docs are version-sensitive |
| GGUF export helpers | exported model still needs regression tests |
| GRPO/RL examples | reward must be target-language valid |
| dynamic quants | quality must be checked on your language/script/tasks |

### When to read beyond Unsloth

| Need | Read next |
|---|---|
| method details and trainer behavior | TRL docs and source |
| adapter theory and variants | PEFT docs, LoRA/QLoRA papers |
| large-scale RL orchestration | TRL async training notes, verl-style engineering posts |
| benchmark integration | Lighteval and lm-evaluation-harness |
| local serving | llama.cpp, Ollama, vLLM, SGLang docs |
| data governance | dataset cards, data statements, CARE/TK Labels |

## Post-training routes by gate, not by acronym

SFT, CPT, DPO, GRPO, LoRA, QLoRA, and RAG are easy to list and easy to misuse. The practical question is what gate the project has already passed.

### Technique-to-gate table

| Technique | Use when | Do not use when | Minimum gate before use |
|---|---|---|---|
| tokenizer-fixed SFT | base model reads the language but behavior/task format is weak | base model cannot copy or understand the script | formatted dataset and native micro-eval |
| CPT | base model lacks language/domain exposure and clean raw corpus exists | corpus is noisy, rights-unclear, or tiny | raw corpus audit and tokenizer report |
| LoRA | first practical adapter and reversible experiment | target modules and prompt format are unknown | small reproducible run card |
| QLoRA | memory budget is tight | quantization makes debugging too opaque | baseline output and export test |
| DPO | preference failures are visible and reviewers can compare outputs | no reliable preference labels exist | preference protocol and held-out eval |
| GRPO/RL | verifiable reward or reasoning behavior exists | reward can be gamed or language drift is unmeasured | reward audit and language-control eval |
| RAG | missing knowledge is the bottleneck | model lacks basic language ability | retrieval eval and source rights check |
| synthetic SFT | candidate tasks need expansion | synthetic data is unreviewed or used in final eval | synthetic strategy audit |

### TRL and PEFT as implementation layers

[TRL](https://huggingface.co/docs/trl/en/index) is best understood as the post-training trainer layer. It contains the practical interfaces for SFT, DPO, reward modeling, RLOO, GRPO, and related workflows. [PEFT](https://huggingface.co/docs/peft/en/index) is best understood as the adapter-efficiency layer: it makes adaptation cheaper by training a small number of extra parameters rather than all model weights.

| Layer | Practical question |
|---|---|
| TRL SFT | is the dataset rendered correctly with the expected chat template? |
| TRL DPO | are preference pairs truly native/bilingual judgments? |
| TRL GRPO/RL | is the reward aligned with target-language behavior, not only English reasoning? |
| PEFT LoRA | which modules, rank, alpha, dropout, and target architecture are used? |
| PEFT QLoRA | does quantization save memory without hiding quality/export failures? |
| serving/export | does adapter, merged model, GGUF, endpoint, or local runtime preserve behavior? |

### Unsloth as a fast-moving practice shelf

Unsloth pages are useful because they often translate model-family releases into concrete VRAM, context, LoRA/QLoRA, RL, and export expectations. Treat them as implementation notes, not timeless theory. Good uses include:

| Unsloth material | Useful for | Caveat |
|---|---|---|
| model-family fine-tuning guides such as Qwen, Gemma, Llama, or Mistral | practical VRAM/context/export planning | model support changes quickly |
| GRPO/R1 reasoning articles | small-scale RL experiment design | reward and language drift still need local validation |
| GGUF export docs | local runtime and distribution planning | quantized export requires regression testing |
| notebooks | smoke tests and reproducible baselines | notebook defaults may not match production |
| no-code/studio workflows | teaching and rapid experiments | still document data, model, eval, and release constraints |

### Reasoning-language drift checklist

Budget alignment and reasoning-language studies are relevant because multilingual models can answer in the requested language while reasoning traces, explanations, or intermediate behavior drift toward English. For low-resource languages, this is not cosmetic.

| Check | Example |
|---|---|
| final answer language | is the final response in the target language/script? |
| explanation language | does the explanation switch to English? |
| quoted prompt language | does the model copy only isolated phrases from the target language? |
| chain or scratch language if exposed | does reasoning ignore the requested language policy? |
| math/code mixed prompts | does technical content force English even when user did not ask? |
| post-training data | did SFT/RL data mostly teach English reasoning patterns? |

### Fine-tuning experiment timeline

| Stage | Output | Stop if |
|---|---|---|
| baseline | model behavior sheet and tokenizer report | model cannot read target script at all |
| data render | rendered prompt examples | chat template is wrong or labels are masked incorrectly |
| tiny SFT | 50-200 example overfit/smoke run | loss falls but outputs are malformed |
| first adapter | LoRA/QLoRA run card | native eval regresses core language behavior |
| route decision | SFT vs CPT vs DPO vs RAG note | bottleneck is not training |
| export | adapter/merged/quantized comparison | export changes outputs unexpectedly |
| release | model card, dataset card, eval note | rights or governance gate fails |

### Implementation run card

```yaml
implementation_run_card:
  run_id: "<id>"
  date: "<yyyy-mm-dd>"
  base_model: "<model-id>"
  tokenizer_changed: "<yes-no>"
  route: "<sft-cpt-dpo-grpo-rag-hybrid-other>"
  trainer_stack: "<trl-unsloth-transformers-accelerate-other>"
  peft_method: "<none-lora-qlora-dora-other>"
  quantization: "<none-4bit-8bit-gguf-other>"
  dataset_format: "<standard-conversational-preference-raw-text-other>"
  chat_template_checked: "<yes-no-not-applicable>"
  rendered_prompt_examples_saved: "<yes-no>"
  native_eval_before: "<yes-no>"
  native_eval_after: "<yes-no>"
  export_paths_tested:
    - "<adapter>"
    - "<merged>"
    - "<gguf-or-endpoint-or-none>"
  regression_result: "<pass-fail-mixed-not-run>"
  known_failures:
    - "<failure>"
```

## Fine-tuning decisions from observed behavior

Choose the next experiment from the observed failure, not from the newest method name.

| Observed failure | Likely cause | Next experiment |
|---|---|---|
| model cannot copy target script | tokenizer or pretraining gap | compare base models and run copy/read baseline |
| model translates target prompt to English | instruction data or language policy gap | SFT with target-language instructions and language-control eval |
| model knows language but not local facts | knowledge gap | RAG before fine-tuning |
| model answers fluently but hallucinates citations | grounding gap | retrieval evaluation and answerability checks |
| model format is wrong | chat template/rendering gap | inspect rendered prompts and labels |
| model improves train-like examples but fails new domains | narrow SFT data | diversify eval and data before more epochs |
| model becomes verbose or English-thinking after reasoning SFT | reasoning-language drift | language-of-reasoning eval and reward redesign |
| merged or GGUF model regresses | export path issue | adapter/merged/quantized regression harness |

### Hyperparameter discipline for small data

| Knob | Practical default thinking | What to watch |
|---|---|---|
| epochs | more epochs can memorize scarce data | native eval regression and duplicated outputs |
| learning rate | small datasets can overreact | sudden style collapse or language drift |
| LoRA rank | higher rank is not always better | overfitting, memory, and export size |
| target modules | architecture-specific | compare minimal and all-linear only with eval |
| max sequence length | target-language token cost may be high | truncation of long target-language examples |
| packing | efficient but can hide formatting bugs | inspect rendered packed samples |
| mixed precision | memory-saving but runtime-sensitive | reproduce on target hardware |
| quantization | useful for memory | evaluate after merge/export, not only during training |

### When not to train

| Situation | Better next action |
|---|---|
| no independent evaluation set | build native micro-eval first |
| no clear target script or register | finish language scope first |
| data rights unclear | resolve release mode or use recipe-only path |
| base model cannot read script | compare base models/tokenizers before SFT |
| task is factual lookup | try RAG and retrieval eval first |
| reviewer availability is zero | recruit review or narrow scope |
| synthetic data is unreviewed | audit synthetic examples before training |
| public claim is vague | define claim and evidence before another run |

## Symptom-to-route map for fine-tuning

Choose the next experiment from the observed failure, not from the newest method name.

| Observed failure | Likely cause | Next experiment |
|---|---|---|
| model cannot copy target script | tokenizer or pretraining gap | compare base models and run copy/read baseline |
| model translates target prompt to English | instruction data or language policy gap | SFT with target-language instructions and language-control eval |
| model knows language but not local facts | knowledge gap | RAG before fine-tuning |
| model answers fluently but hallucinates citations | grounding gap | retrieval evaluation and answerability checks |
| model format is wrong | chat template/rendering gap | inspect rendered prompts and labels |
| model improves train-like examples but fails new domains | narrow SFT data | diversify eval and data before more epochs |
| model becomes verbose or English-thinking after reasoning SFT | reasoning-language drift | language-of-reasoning eval and reward redesign |
| merged or GGUF model regresses | export path issue | adapter/merged/quantized regression harness |

## Implementation details: adapters, export, and runtime regression

Fine-tuning should be chosen from failure evidence, not from tool enthusiasm. In a low-resource language project, the most expensive mistake is training before the problem has been named. TRL, PEFT, Unsloth, Lighteval, and Hub documentation are useful because they provide implementation routes, but the route still needs a gate.

### Route by observed failure

| Observed failure | First route to try | Why | Gate before scaling |
|---|---|---|---|
| model cannot read target script | base model/tokenizer change, not SFT first | SFT may memorize examples without literacy | tokenizer + baseline diagnosis |
| model reads but answers in wrong language | SFT with clean chat examples | behavior/template problem | rendered prompt and language-validity eval |
| model knows language but lacks documents | RAG | knowledge is external | retrieval hit-rate + grounded answer eval |
| model is fluent but culturally off | native preference data, possibly DPO | preference/rank issue | reviewer agreement |
| model reasoning drifts to English | reasoning-language policy + eval | hidden chain may not match output language | reasoning-language drift test |
| model overfits tiny data | smaller adapter, more eval, or stop | scarcity problem | private regression set |
| deployment breaks after export | export regression harness | runtime mismatch | pre/post export smoke tests |

### TRL route map

The [TRL documentation](https://huggingface.co/docs/trl/index) and the [TRL v1 announcement](https://huggingface.co/blog/trl-v1) are useful because TRL groups post-training methods such as SFT, DPO, reward modeling, and GRPO in one ecosystem. For this guide, the practical distinction is not the acronym. It is the supervision signal.

| Method family | Supervision signal | Low-resource fit | Hidden failure |
|---|---|---|---|
| SFT | desired outputs | good when reviewers can write or correct examples | template and style overfitting |
| DPO | chosen/rejected pairs | good when reviewers can compare outputs more easily than write ideal answers | weak or inconsistent preferences |
| Reward modeling | scalar/preference labels | useful for larger pipelines | too much label burden |
| GRPO/RL-style methods | reward from rules or verifiers | useful for verifiable tasks | reward hacking and language drift |
| RAG | external documents | good when knowledge, not behavior, is bottleneck | retrieval and grounding errors |

### PEFT and adapter lifecycle

[PEFT](https://huggingface.co/docs/peft/en/index) reduces the number of trainable parameters and storage cost, which is why LoRA/QLoRA are attractive for small teams. The PEFT [LoRA guide](https://huggingface.co/docs/peft/en/developer_guides/lora) and [LoRA reference](https://huggingface.co/docs/peft/package_reference/lora) are useful for adapter loading, merging, and lifecycle decisions.

| Adapter decision | Practical question | Documentation needed |
|---|---|---|
| LoRA vs QLoRA | is VRAM or maximum quality the binding constraint? | hardware, precision, quantization |
| rank | how much adapter capacity is needed? | rank sweep and regression |
| target modules | which layers are adapted? | config and rationale |
| merge vs separate adapter | is deployment easier with merged weights? | base model dependency and export notes |
| multi-adapter | do scripts/tasks need separate behavior? | adapter naming and routing |
| release | can users reconstruct the model? | base model, adapter hash, license, prompt template |

```yaml
adapter_lifecycle_record:
  base_model: <repo-or-path>
  adapter_name: <name>
  method: <lora-qlora-other>
  precision: <4bit-8bit-16bit-bf16-other>
  rank: <number>
  target_modules: <modules>
  training_data_summary: <summary>
  eval_before: <report-or-path>
  eval_after: <report-or-path>
  merge_status: <adapter-only-merged-both>
  export_targets:
    - <transformers-gguf-ollama-vllm-other>
  known_limitations:
    - <limitation>
```

### Unsloth as an implementation shelf

Unsloth documentation is useful because it turns many practical fine-tuning choices into runnable recipes. The [fine-tuning guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide), [LoRA hyperparameters guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide), [saving to GGUF](https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf), and model-family pages such as [Qwen3.5 fine-tuning](https://unsloth.ai/docs/models/qwen3.5/fine-tune) are useful starting points. Treat them as implementation leads, not project proof.

| Unsloth source | What to mine | What not to assume |
|---|---|---|
| fine-tuning guide | dataset format, LoRA/QLoRA explanation, workflow | target language will work automatically |
| hyperparameter guide | rank, learning rate, sequence length trade-offs | recommended values fit every language |
| model-family guide | architecture-specific warnings | all models share same constraints |
| GGUF export docs | deployment/export path | exported model preserves behavior without regression |
| notebooks | runnable skeletons | notebook dataset/task matches your project |

### Tool-use and fixed-schema fine-tuning

A recent research direction is internalizing fixed tool knowledge into small models through QLoRA so the prompt does not need to carry the whole tool catalog. The 2026 paper [Internalizing Tool Knowledge in Small Language Models via QLoRA Fine-Tuning](https://arxiv.org/abs/2605.17774) is not a universal recipe, but it is a useful adjacent signal for low-resource projects with stable forms, fixed APIs, or institutional workflows.

| Use case | Why it may fit | Caution |
|---|---|---|
| fixed government form routing | tool schema is stable | catastrophic forgetting needs eval |
| school or health FAQ workflow | small number of actions | high-stakes domain may require no-release |
| dictionary/lexicon lookup | structured tools | language normalization matters |
| OCR correction pipeline | fixed post-processing steps | tool errors can compound |
| community archive search | stable retrieval actions | governance and access control required |

### Export regression harness

A model that looks good in training can fail after merge, quantization, GGUF conversion, Ollama packaging, vLLM serving, or chat-template changes.

| Stage | Regression test |
|---|---|
| adapter checkpoint | same rendered prompts as training |
| merged model | same outputs within acceptable tolerance |
| quantized model | language/script validity preserved |
| GGUF/Ollama | chat template and stop tokens correct |
| vLLM/server | generation parameters preserved |
| public demo | no hidden local files or secrets |
| model card | limitations and base model dependency clear |

```yaml
export_regression_harness:
  model_or_adapter: <name>
  base_model: <name>
  export_stage: <adapter-merged-quantized-gguf-ollama-vllm-space-endpoint>
  test_items:
    - id: <id>
      prompt: <prompt-or-reference>
      expected_properties:
        language: <language>
        script: <script>
        must_include: []
        must_not_include: []
  results:
    - id: <id>
      passed: <yes-no>
      failure_type: <language-drift-script-drift-format-stop-token-grounding-other>
      notes: <notes>
  release_decision: <pass-fix-gate-private-no-release>
```

### Fine-tuning stop conditions

Stop or pause when:

- the base model cannot reliably read the script;
- the dataset format is not rendered exactly as expected;
- no held-out native-reviewed evaluation exists;
- reviewer disagreement is unresolved;
- training improves style but damages factuality;
- export changes behavior;
- release claims would exceed the evidence;
- the main bottleneck is data, OCR, ASR, retrieval, or governance rather than post-training.

## Training failures that should change the route

Treat each training run as a diagnostic experiment. The question is not only whether loss decreased. The question is whether the run changed the intended behavior without damaging target-language competence.

| Symptom after training | Likely causes | Smallest check | Route change |
|---|---|---|---|
| Target-language fluency gets worse | noisy data, too high learning rate, wrong task mix, template mismatch | compare 20 fixed prompts: base vs adapter | stop scaling; inspect data and prompts |
| The model answers in the wrong language | related-language contamination, prompt language leakage, source imbalance | contrast prompts across target/related languages | add labels, filtering, and language-policy examples |
| Short QA improves but long answers do not | dataset teaches extraction, not composition | test 10 long-form prompts | add long-answer, summary, rewrite, and explanation examples |
| The model repeats or copies source text | narrow source style or overfitting | inspect generated paragraphs against training passages | diversify sources and reduce memorization pressure |
| The model ignores the instruction format | rendered prompt/chat template mismatch | print 10 rendered examples before training | fix dataset format before any new run |
| Loss improves but reviewer scores fall | objective is not aligned with naturalness | run side-by-side native review | update rubric and data mix |
| Adapter test is good but exported model is bad | merge, quantization, tokenizer, or serving mismatch | compare adapter, merged, GGUF/served output | add export regression before release |

The Hugging Face [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer) can work with multiple dataset shapes, including conversational data. That flexibility is useful, but it also makes it easier to train the wrong text if the rendered prompt is not inspected. For chat models, the [Transformers chat template guide](https://huggingface.co/docs/transformers/en/chat_templating) is part of the fine-tuning workflow, not a serving-only detail.

### LoRA and QLoRA are efficient, not magic

[PEFT](https://huggingface.co/docs/peft/en/index), [LoRA](https://huggingface.co/docs/peft/developer_guides/lora), and QLoRA-style workflows are practical because they reduce memory and storage costs. The [QLoRA paper](https://arxiv.org/abs/2305.14314) showed that gradients can be backpropagated through a frozen 4-bit quantized model into LoRA adapters, making large-model adaptation feasible under much smaller memory budgets. That does not mean an adapter can safely replace full continued pretraining, fix bad data, or guarantee preservation of base-model skills.

Use this rule of thumb:

| Goal | Better first route | Why |
|---|---|---|
| Improve instruction following in a language the model already partly handles | Small reviewed SFT / QLoRA | Teaches behavior without requiring raw-corpus scale |
| Improve long-form target-language fluency | Reviewed long-answer SFT + eval | Directly targets the failure |
| Teach missing factual knowledge | RAG or source-grounded examples | Fine-tuning may memorize stale facts poorly |
| Repair poor tokenizer/script behavior | Diagnosis first, then careful route choice | Adapter training may not solve tokenization |
| Adapt to a domain with clean raw text | CPT then SFT, if evaluation exists | Raw text can help only when quality and scale justify it |
| Recover from a bad fine-tune | Compare base/adapter, inspect data, reduce scope | Another larger run may deepen the damage |

### Rendered-prompt inspection lab

Before any serious run, print a few examples exactly as the trainer will see them.

````markdown
```yaml
rendered_prompt_check:
  model: "<base-model>"
  tokenizer: "<tokenizer>"
  chat_template_source: "<model-card-tokenizer-custom>"
  sample_count: 10
  checks:
    - user_and_assistant_roles_are_visible
    - assistant_answer_is_not_inside_user_prompt
    - system_prompt_policy_is_consistent
    - target_language_is_not_accidentally_translated
    - labels_mask_user_prompt_if_expected
    - eos_or_stop_tokens_are_correct
  decision: "<pass-fix-before-training-blocked>"
```
````

Do not rely only on the JSON dataset. The rendered text is the training example.

### Export regression gate

The model that users run may not be the same object you evaluated. Compare every final form.

| Artifact | Test prompts | Pass condition |
|---|---|---|
| base model | fixed baseline set | record starting point |
| adapter-loaded model | same prompts | intended improvements visible |
| merged model | same prompts | no template or merge regression |
| quantized/GGUF model | same prompts | acceptable quality loss only |
| served endpoint or local runtime | same prompts | same chat format and language behavior |

For Unsloth-style workflows, keep export and serving documentation next to the training run card. Unsloth's [fine-tuning guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide) and export-oriented docs are useful because many practical failures happen after the adapter looks good in the notebook.

## Final training loop: small runs that teach you something

The safest fine-tuning loop is not the one with the most steps. It is the one where every run can answer one question. In low-resource language work, a run should usually test a specific hypothesis: the chat template is correct, the long-answer data helps, the QA pairs are not harmful, the adapter does not damage baseline language ability, or the exported model still behaves like the tested adapter.

| Run purpose | Minimum setup | Evidence to inspect | Stop condition |
|---|---|---|---|
| Rendered-prompt check | 10-20 examples, no full training needed | final serialized training text and labels | assistant answer is missing, duplicated, or masked incorrectly |
| Tiny SFT smoke test | one small split and fixed prompts | base vs adapter outputs | target-language fluency worsens |
| Long-form data test | reviewed long-answer examples | paragraph coherence and naturalness | short answers improve but long-form output remains unchanged |
| QA safety test | source-grounded QA candidates | answerability and copying behavior | questions are unanswerable or too extractive |
| Adapter capacity test | small rank/target-module comparison | underfit vs overfit signs | more capacity only memorizes or destabilizes language |
| Merge/export test | adapter, merged model, quantized/exported artifact | fixed regression prompts | exported model changes language, format, or refusal behavior |

[TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer) supports language-modeling, prompt-completion, and conversational dataset formats. That flexibility is useful, but it also means the dataset shape and chat template must be inspected rather than assumed. [PEFT](https://huggingface.co/docs/peft/en/index), [LoRA](https://huggingface.co/docs/peft/en/developer_guides/lora), and QLoRA-style routes reduce training cost; they do not remove the need for data and evaluation gates. [Unsloth](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide) can make constrained fine-tuning more practical, but it should still sit inside the same evidence loop.

### Recovery decisions after a bad run

| Observation | Do not do next | Better next move |
|---|---|---|
| Adapter worsens target-language fluency | add more of the same data | inspect rendered prompts, learning rate, data language, and baseline comparison |
| QA improves but conversational quality worsens | celebrate the QA score alone | add natural long-answer, rewrite, and dialogue examples |
| Model copies Wikipedia style | train longer on the same source | diversify task forms and source domains |
| Output drifts to a related language | filter only with weak automatic LID | add contrast examples and reviewer checks |
| Merged/exported model differs from adapter test | publish the exported artifact anyway | add merge/export regression prompts |
| All metrics look flat | change many variables at once | alter one variable: data quality, format, rank, LR, or base model |

A practical run card should record the base model, data version, chat template, adapter method, hyperparameters, fixed eval prompts, reviewer notes, and export status. The card is not bureaucracy; it is the only way to know why a later run improved or failed.

## Selective deepening: small runs, strong conclusions

A small fine-tuning run should teach one clear thing. It should not be a vague attempt to improve everything. This matters in low-resource work because every run can consume scarce reviewer time, fragile data, and limited compute.

| Run question | Good small run | Weak small run |
|---|---|---|
| can reviewed long answers improve long-form output? | 100-500 curated long-answer examples + fixed long-form eval | many synthetic short QA examples with no long-form eval |
| is the chat template correct? | render 20 examples before training | assume the trainer formats conversations as intended |
| does QLoRA preserve baseline language behavior? | base vs adapter vs merged comparison | only check training loss |
| does source style dominate output? | compare Wikipedia-only vs mixed-source sample | scale Wikipedia-derived QA immediately |
| does the adapter survive export? | test adapter, merged model, quantized model, and serving prompt | publish the first artifact that loads |

The [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer) supports standard, prompt-completion, and conversational dataset formats. That flexibility is useful, but it also means dataset shape and rendered prompt inspection are part of quality control. If a conversational dataset is automatically templated, the project should still inspect what the model actually sees.

### Fine-tuning failure investigation before another run

When a run fails, the next action should usually be diagnosis, not a larger run.

| Observed result | First suspect | Smallest investigation | Better next action |
|---|---|---|---|
| target-language fluency worsens | data quality, LR, chat template, source contamination | compare 20 fixed prompts base vs adapter | inspect data and rendered prompts before tuning hyperparameters |
| short QA improves but long output worsens | dataset shape too narrow | test 10 long-form prompts | collect reviewed long-answer, rewrite, and summarization examples |
| output drifts to related language | mixed sources, weak LID, synthetic teacher drift | run contrast prompts | separate language labels and add drift traps |
| training loss improves but review scores do not | objective mismatch | inspect reviewer errors by category | change dataset task mix or evaluation target |
| merged/exported model differs from adapter | merge, quantization, chat template, generation config | compare four artifacts on fixed prompts | add export regression gate |
| all runs are noisy | eval too small or unstable | repeat only the eval on fixed outputs | improve eval before more training |

### Efficient fine-tuning is not automatic quality control

[PEFT](https://huggingface.co/docs/peft/en/index), LoRA, and QLoRA reduce the cost of adaptation. They do not remove the need for clean data, stable evaluation, or careful release claims. [QLoRA](https://arxiv.org/abs/2305.14314) is valuable because it makes memory-efficient fine-tuning practical, but a memory-efficient bad run is still a bad run.

Low-resource PEFT studies are useful reminders of this trade-off. Recent work on Bashkir reports that QLoRA can be competitive while also showing that results depend on base model and tokenizer choices, and that lower perplexity does not necessarily mean better coherent output. Recent Tajik PEFT work similarly emphasizes corpus creation, architecture choice, cost measurement, and forgetting risks. Treat these as cautionary patterns: PEFT opens the door to experimentation, but the experiment still needs diagnosis and evaluation.

### A run is ready to scale only when it passes these gates

| Gate | Pass condition |
|---|---|
| data gate | 30-50 examples reviewed or at least manually inspected by project criteria |
| formatting gate | rendered examples show the intended prompt/assistant/loss structure |
| baseline gate | base model outputs are saved on fixed prompts |
| training gate | one variable is changed at a time |
| evaluation gate | results include sample-level inspection, not only loss |
| regression gate | base, adapter, merged, and exported artifacts are compared if applicable |
| claim gate | public wording is narrower than the strongest internal result |

If a run fails one of these gates, the project has still learned something. The run is not wasted if it leaves behind a better dataset card, a better eval set, or a clearer route decision.

## Appendix A: Minimal glossary

| Term | Meaning |
|---|---|
| SFT | supervised fine-tuning on desired outputs |
| CPT | continued pretraining on raw text or domain data |
| DPO | preference tuning using chosen/rejected pairs |
| RAG | retrieval-augmented generation |
| PEFT | parameter-efficient fine-tuning |
| LoRA | low-rank adapter method |
| QLoRA | LoRA with quantized base model |
| Chat template | model-specific formatting for role/content messages |
| Adapter | small trained parameter set attached to a base model |
| Merge | combining adapter weights into base model weights |
| GGUF | local inference model format used by llama.cpp ecosystem |
| Native micro-eval | small native-reviewed held-out evaluation set |
| Contamination | leakage or overlap between training and evaluation |

---

## Appendix B: Route decision mini-tree

```text
Do you have a held-out native evaluation set?
  No  -> build evaluation first.
  Yes -> can the base model read the language?
          No  -> consider CPT, different base model, or data work.
          Yes -> is the bottleneck missing knowledge?
                  Yes -> try RAG first.
                  No  -> do you have validated instruction examples?
                          Yes -> tokenizer-fixed SFT.
                          No  -> build/validate data first.
After SFT, is output usable but unnatural?
  Yes -> consider DPO with native preference pairs.
  No  -> improve data, route, or base model.
After export, does quality hold?
  No  -> debug chat template, EOS, tokenizer, quantization, runtime.
```

---

## Appendix C: What not to claim

Avoid:

- “supports \<language\>” without script/variety/eval;
- “native quality” without native review;
- “improved” based only on loss;
- “DPO-aligned” when preferences were not human-reviewed;
- “adapter model” without base model information;
- “works in Ollama/GGUF” without export evaluation;
- “safe” without safety or governance review;
- “open” when data, recipe, and evaluation are missing.

Prefer:

- “adapter for \<base model\>, evaluated on 100 native-reviewed examples in \<script\>”;
- “known to drift into \<related language\> on long-form generation”;
- “synthetic data used; generation and review process documented”;
- “GGUF export re-evaluated with the same native micro-eval”;
- “intended for draft assistance, not authoritative translation.”

---

---

## Short summary

- Fine-tuning is a lifecycle, not a single training command.
- Choose the route from the bottleneck.
- Before choosing hyperparameters, choose the dataset format.
- Before blaming the language, inspect the formatted prompt.
- Tokenizer-fixed SFT is the conservative first PoC when the base model can read the language.
- CPT is useful when the model barely reads the language and clean raw corpus exists.
- DPO requires native or bilingual preference judgment; it is not a shortcut.
- RAG fixes missing context, not weak language ability.
- LoRA/QLoRA adapters are useful first artifacts, but an adapter is not a complete model.
- Re-run native evaluation after merge, quantization, export, or serving changes.
- Document base model, tokenizer, chat template, data, eval, known failures, and intended use.
