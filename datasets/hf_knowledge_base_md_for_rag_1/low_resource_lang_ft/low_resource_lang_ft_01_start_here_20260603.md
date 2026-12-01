# Start Here: Low-Resource Language Model Projects

Low-resource language model work begins long before a training script. A useful project may involve language diagnosis, script policy, data discovery, corpus cleaning, native validation, evaluation design, governance, documentation, retrieval, fine-tuning, or deployment. The right starting point depends on the bottleneck.

This guide is for people evaluating whether and how to adapt, evaluate, document, or release a small language model, multilingual model, adapter, dataset, benchmark, retrieval system, or speech/text pipeline for a language with limited digital resources.

Fine-tuning is only one possible intervention.

The central claim is simple:

> Low-resource language fine-tuning is not primarily a training-script problem. It is a staged diagnosis problem: language scope, script policy, digital readiness, tokenizer behavior, data availability, validation, evaluation, governance, and only then training route selection.

A project can fail before training begins. It can fail because the target variety is undefined, because the script policy is unclear, because the corpus is contaminated by a related language, because speakers cannot type the orthography, because the tokenizer fragments every word, because no one can validate the output, because the evaluation set is synthetic and circular, or because data permissions are unclear.

When fine-tuning is useful, it should come after the project has enough language scope, review capacity, evaluation design, and governance clarity to make the result meaningful.

---

## What this guide helps you decide

Use this guide as a practical project map.

It helps you decide:

- what kind of low-resource language project you are actually dealing with;
- which bottleneck is most likely to block progress;
- whether to collect data, clean data, build an evaluation set, run retrieval, adapt a tokenizer, fine-tune an adapter, or stop;
- what public resources and case studies are worth reading first;
- what minimum documentation is needed before a result is usable by someone else.

This is **not** a full training textbook, a universal ethics policy, a language documentation manual, a speech collection manual, or a benchmark design standard. It is an early-stage project map for deciding what must be clarified before model work can be trusted.

Some warnings appear more than once because they prevent common failure modes.

---

## Fast orientation

### The first question

Do not start with:

> Which fine-tuning script should I run?

Start with:

> Which gate is currently the bottleneck?

The bottleneck may be data, script, input, evaluation, community review, language identification, tokenization, rights, deployment, or only then training.

### The conservative first path

For a first serious project, the conservative path is:

1. Define the target language, variety, script, and use case.
2. Check whether speakers can read, type, and review the text.
3. Build a small, native-reviewed evaluation set.
4. Test current models and retrieval baselines.
5. Audit available data.
6. Decide whether fine-tuning is justified.
7. If training is justified, start with a small adapter and keep the tokenizer unchanged unless the tokenizer diagnosis clearly says otherwise.
8. Re-evaluate after every major change: base model, adapter, merged model, exported model, and deployment format.
9. Document what was done, what was not done, and what is unsafe or unreliable.

### The most important stop sign

If no native or highly competent bilingual reviewer can evaluate outputs, the project should not claim language quality.

---

## What “low-resource” can mean

“Low-resource” is not a single condition. It can mean several different things.

| Resource condition | What it means | Typical first intervention |
|---|---|---|
| Text-scarce | Little clean written text exists | source inventory, OCR, speech transcription, community collection |
| Digitally fragile | Text exists, but fonts, keyboards, normalization, or locale support are weak | digital readiness work before ML |
| Script-fragmented | Multiple scripts, orthographies, romanizations, or transliteration habits exist | script policy and script-specific evaluation |
| Corpus-contaminated | Available web data is mixed with related or dominant languages | language ID, manual audit, related-language contrast sets |
| Tokenizer-hostile | Existing tokenizers split the language inefficiently | tokenizer diagnosis, maybe vocabulary expansion later |
| Evaluation-poor | No trustworthy benchmark or held-out examples exist | native-reviewed micro-eval before training |
| Speech-first | Oral data is easier to obtain than text | consented speech collection, ASR, transcription workflow |
| Governance-constrained | Materials exist but are sensitive, restricted, sacred, or community-held | permissions, authority, data sovereignty, access control |
| Compute-constrained | Data and eval exist, but compute is limited | PEFT/LoRA/QLoRA, Unsloth, small-model route |
| Deployment-constrained | The model must run locally, offline, cheaply, or privately | adapter, GGUF/local inference, small model, retrieval |

A language can have several of these conditions at the same time.

For example, a language may be Unicode-encoded but lack practical mobile keyboard support; have text on the web but much of it is mislabeled; be partly understood by a multilingual LLM but only through a related language; or have fluent speakers available but no written benchmark.

---

## The main project shapes

Low-resource language projects often fall into one or more of these shapes.

| Project shape | Main goal | Typical output |
|---|---|---|
| Diagnostic project | Find out whether current models can handle the language | baseline report, tokenizer audit, failure taxonomy |
| Data pipeline project | Build usable text or speech material | corpus, cleaning pipeline, source inventory |
| Evaluation-first project | Build trustworthy tests before training | native-reviewed benchmark or micro-eval |
| Retrieval-first project | Use documents without training a model | RAG pipeline, document index, faithfulness eval |
| SFT project | Teach task behavior with validated examples | LoRA/QLoRA adapter, model card, eval report |
| CPT → SFT project | Improve weak language/domain familiarity before instruction tuning | continued pretraining adapter plus SFT adapter |
| Preference project | Improve naturalness, style, script fidelity, or local preference | DPO dataset, preference-tuned adapter |
| Speech-first project | Work from audio because text is scarce | speech dataset, ASR/transcription workflow |
| Documentation/release project | Make artifacts reusable and auditable | dataset card, model card, training recipe, limitations |
| Community/governance project | Establish permission, authority, and safe release paths | governance notes, access rules, correction/removal contact |

The same project may move through several shapes. A retrieval-first project may later become an SFT project. A benchmark-first project may become a community dataset project. A speech-first project may become a text normalization project before it becomes a model project.

---

## Gate map

Use this table before deciding whether to fine-tune.

| Gate | What to check | Minimum useful output | Stop sign |
|---|---|---|---|
| Language scope | language, dialect, variety, macrolanguage, register | language profile | target is undefined |
| Script policy | script, orthography, transliteration, romanization | script policy | reviewers disagree on target script |
| Digital readiness | Unicode, normalization, fonts, keyboard, mobile input, locale, OCR | digital readiness note | speakers cannot read/type/review |
| Language ID | metadata quality, related-language contamination | LID + manual audit note | corpus labels are untrusted and unaudited |
| Tokenizer behavior | tokens/word, byte fallback, script fragmentation | tokenizer diagnosis | severe fragmentation with no corpus/eval |
| Data source | public, web, archive, OCR, speech, synthetic | source inventory | sources lack rights or traceability |
| Native validation | meaning, naturalness, script, variety, cultural fit | reviewer rubric | no qualified reviewer |
| Evaluation | held-out examples, baseline comparison, contamination check | native micro-eval | no independent eval set |
| Governance | consent, authority, sensitivity, license, benefit | release/governance note | rights or authority unclear |
| Training route | RAG, SFT, CPT, DPO, tokenizer adaptation, no training | route decision | training chosen without diagnosis |

A useful project can stop at any gate. Stopping because the evidence is not good enough is not failure. It is better than releasing a model whose language quality, data provenance, or permissions are unknown.

---

## First-week plan

A practical first week should not be spent tuning hyperparameters. It should produce a small, concrete diagnosis.

### Day 1: define the target

Create a small language profile.

````yaml
language_profile:
  language_name: <language-name>
  iso_639: <iso-code-if-known>
  glottocode: <glottocode-if-known>
  target_variety: <dialect-variety-or-register>
  scripts:
    - <script-name>
  orthography_policy: <standard-or-community-or-mixed>
  related_languages:
    - <related-language>
  common_contamination_risks:
    - <dominant-or-nearby-language>
  intended_tasks:
    - <translation-or-qa-or-chat-or-summarization-or-asr>
````

### Day 2: test digital readiness

Check whether a speaker can read and type representative text.

````yaml
digital_readiness:
  unicode_coverage_checked: <yes-or-no>
  normalization_policy: <nfc-or-nfd-or-nfkc-or-nfkd-or-mixed>
  font_support_checked: <yes-or-no>
  keyboard_or_ime_available: <yes-or-no>
  mobile_input_available: <yes-or-no>
  locale_data_available: <yes-or-no>
  reviewer_can_read: <yes-or-no>
  reviewer_can_type: <yes-or-no>
  ocr_route_needed: <yes-or-no>
````

### Day 3: collect a tiny evaluation set

Build 20–50 examples before training anything. Include easy and hard cases.

| Example type | Why |
|---|---|
| common everyday sentence | checks basic language ability |
| script-sensitive sentence | checks script fidelity |
| near-language contrast | checks related-language drift |
| local name/place/cultural reference | checks local grounding |
| short instruction | checks task following |
| longer passage | checks context handling |
| known difficult morphology or orthography | checks tokenizer and generation weakness |

### Day 4: run baselines

Test current general multilingual models, current small models, MT systems, ASR systems, or retrieval prompts. Do not expect success; use the results to identify failure modes.

````yaml
baseline_test:
  models_tested:
    - <model-or-system-name>
  tasks:
    - translation
    - summarization
    - qa
    - script_preservation
    - near_language_contrast
  native_review_used: <yes-or-no>
  common_failures:
    - <failure>
  preliminary_route: <rag-or-sft-or-cpt-or-stop>
````

### Day 5: audit data sources

Make a source inventory.

| Source type | What to record |
|---|---|
| public datasets | license, language label, split, quality, source |
| web text | crawl source, LID method, dedup, contamination risks |
| PDFs/books | OCR feasibility, rights, script, quality |
| speech/audio | consent, speaker metadata, transcription policy |
| synthetic data | teacher model, prompt, validation, error types |
| community materials | authority, permission, restrictions, benefit-sharing |

### Day 6: decide whether training is justified

Training is justified only if the project has at least:

- a defined target language/script/variety;
- some usable data or a strong reason to use retrieval instead;
- a small independent evaluation set;
- native or bilingual review;
- a release/governance plan if anything will be shared.

### Day 7: write the project card

Before running a large experiment, write a one-page project card:

````yaml
project_card:
  target_language: <language-name>
  target_script: <script>
  target_variety: <variety>
  intended_task: <task>
  current_bottleneck: <bottleneck>
  data_sources:
    - <source>
  validation_plan: <plan>
  evaluation_set_status: <status>
  governance_risks:
    - <risk>
  selected_route: <rag-or-sft-or-cpt-sft-or-dpo-or-stop>
  reason_for_route: <reason>
````

---

## Route selection in one table

This table is deliberately conservative.

| Bottleneck | First route | Why | Stop sign |
|---|---|---|---|
| Model lacks facts but can use the language | RAG / retrieval | adds context without training | documents are untrusted |
| Model can read language but fails tasks | tokenizer-fixed SFT | simplest low-cost task adaptation | no validated examples |
| Model barely reads language | CPT → SFT | adapts to raw language/domain distribution | corpus is too small/noisy |
| Model is usable but unnatural | SFT → DPO | uses preference judgments to improve style/quality | no native preference reviewers |
| Tokenizer is inefficient | diagnose before adapting tokenizer | tokenizer changes are expensive and risky | no raw corpus or eval |
| Speech is easier than text | speech-first route | text may need to be created from audio | no consent/transcription plan |
| Evaluation is missing | stop and build eval | training cannot be trusted | synthetic-only eval |
| Rights are unclear | stop and resolve governance | unsafe release risk | no authority or license clarity |

---

## Why fine-tuning is not always first

Fine-tuning can help when the bottleneck is task behavior, style, format, domain, or weak adaptation to a language with enough usable data.

Fine-tuning may not help when the bottleneck is:

- no evaluation set;
- no native review;
- unclear target variety;
- severe data contamination;
- missing fonts/keyboards/input methods;
- corpus rights uncertainty;
- a model that cannot read the script at all;
- knowledge missing from the model but available in documents;
- cultural or community constraints on data release.

In many low-resource projects, the first useful intervention is not SFT. It may be:

- building a held-out evaluation set;
- cleaning a corpus;
- creating a keyboard or input workflow;
- testing related-language contamination;
- setting up a retrieval baseline;
- documenting permission and release constraints;
- building a small benchmark;
- collecting speech;
- transcribing archived material;
- writing a dataset card.

---

## Core concepts

### Language, variety, and scope

Do not assume that a language name is enough. You may need to track:

- language name;
- ISO code;
- Glottocode;
- script;
- region;
- dialect or variety;
- orthography;
- register;
- related languages;
- dominant-language influence;
- expected users;
- sensitive domains.

A project that says “support \<language\>” without specifying script, variety, and evaluation context may be too vague to evaluate.

### Digital readiness

Unicode support is necessary, but not sufficient.

A language may be encoded but still lack:

- stable fonts;
- usable mobile keyboards;
- locale data;
- normalization policy;
- OCR tools;
- search and sorting support;
- practical annotation workflows.

If speakers cannot easily read, type, and correct examples, they cannot reliably validate the model.

For background on Unicode normalization, see [Unicode Standard Annex #15](https://www.unicode.org/reports/tr15/). For locale and language support concepts, see [CLDR](https://cldr.unicode.org/) and [CLDR Language Support Levels](https://cldr.unicode.org/index/language-support-levels). For keyboard/input work, see the [CLDR Keyboard Working Group](https://cldr.unicode.org/index/keyboard-workgroup) and [Keyman LDML keyboard documentation](https://keyman.com/ldml/). For broad font coverage, see [Noto Fonts](https://fonts.google.com/noto).

### Language identification

Treat language labels as hypotheses, not facts.

Low-resource corpora often contain:

- wrong metadata;
- related-language leakage;
- boilerplate in a dominant language;
- script-mixed content;
- machine-translated material;
- duplicated pages;
- religious, legal, or administrative text overrepresented relative to everyday language;
- old orthography mixed with modern orthography.

Automatic language ID helps, but it is not native validation. A language ID model can be part of the pipeline, not the final authority.

### Tokenizer behavior

“Tokenizable” is not the same as “well-tokenized.”

A model may technically accept the text but fragment it into many tokens. This increases cost, shortens usable context, and may degrade learning. Check:

- tokens per word;
- tokens per character;
- byte fallback;
- script-specific fragmentation;
- treatment of combining marks;
- treatment of punctuation and numerals;
- related-language token sharing;
- whether one script is much cheaper than another.

Do not change the tokenizer first unless you have a strong diagnosis, raw corpus, and evaluation set. Tokenizer changes affect embeddings, model heads, compatibility, deployment, and reproducibility.

### Native validation

Native validation is not a formality. It is the central quality control mechanism.

Reviewers should check:

| Category | Question |
|---|---|
| Meaning | Does it preserve the intended meaning? |
| Naturalness | Would a speaker naturally say this? |
| Script fidelity | Is the requested script preserved? |
| Variety fit | Does it fit the target dialect or register? |
| Related-language contamination | Does it sound like a dominant nearby language? |
| Cultural fit | Are names, places, politeness, kinship, and references plausible? |
| Safety/sensitivity | Does it mishandle restricted or sensitive material? |
| Uncertainty | Is the reviewer unsure or are there multiple acceptable forms? |

### Evaluation

For low-resource languages, the evaluation set may be more precious than the training set.

A small, carefully reviewed evaluation set is often more useful than a large synthetic training set. It can tell you whether the model is improving, drifting, memorizing, switching scripts, or producing text that only looks plausible to non-speakers.

Evaluation should be independent. Do not use synthetic data from the same teacher model as the only evaluation set.

### Documentation

Open weights are useful, but they are not enough.

A reusable release should explain:

- base model;
- tokenizer;
- scripts and varieties;
- data sources;
- synthetic generation process;
- validation process;
- evaluation set;
- known failures;
- license;
- intended use;
- out-of-scope use;
- correction/removal contact.

Hugging Face [Model Cards](https://huggingface.co/docs/hub/en/model-cards) are Markdown files with metadata used for discoverability, reproducibility, and sharing. Hugging Face [Dataset Cards](https://huggingface.co/docs/hub/datasets-cards) document dataset contents, context, responsible use, and possible biases. The [Model Openness Framework](https://arxiv.org/abs/2403.13784) is also useful for thinking about which components of the model lifecycle are actually public.

---

## Case archetypes

These are not leaderboards. They are examples of project shapes.

### Aya: multilingual instruction data and preference research

[Aya Dataset](https://aclanthology.org/2024.acl-long.620/) is useful as a public case of multilingual instruction data creation. The project built human-curated instruction-following data spanning 65 languages with fluent speakers and also created a much larger multilingual collection through templating and augmentation across 114 languages.

Why it matters:

- fluent speakers matter;
- multilingual instruction data is labor;
- participatory annotation is part of the method;
- synthetic or templated scaling should not erase the need for human validation;
- model training is downstream of data design.

### Konkani: multi-script, synthetic data, and community validation

Konkani-style projects illustrate a hard single-language route: multiple scripts, scarce data, related-language effects, teacher-model dependence, synthetic augmentation, and the need for community validation.

Why it matters:

- script policy matters;
- related-language competence can help but also mislead;
- synthetic data must be validated;
- community review can be the difference between plausible output and usable output.

### IndicLLMSuite / AI4Bharat: data pipeline as infrastructure

[IndicLLMSuite](https://arxiv.org/abs/2403.06350) is useful as a data-pipeline case for Indian languages. It shows that language-resource work may require crawling, cleaning, deduplication, instruction data construction, translation/transliteration, grounded conversation generation, and safety/toxicity resources.

Why it matters:

- data pipelines can be larger than training scripts;
- source diversity matters;
- filtering and deduplication are core tasks;
- instruction data is not only translation.

### SEACrowd: regional data hub and benchmark

[SEACrowd](https://aclanthology.org/2024.emnlp-main.296/) is useful as a regional data hub and benchmark case for Southeast Asian languages.

Why it matters:

- benchmark and dataset standardization can be the project;
- regional language landscapes are complex;
- multimodal and multilingual data hubs can help many downstream projects;
- language coverage should not be reduced to a single model score.

### Masakhane: community-led NLP

[Masakhane](https://www.masakhane.io/) is useful as a community-led NLP case for African languages.

Why it matters:

- community participation is infrastructure;
- “for speakers” and “with speakers” are different from “about speakers”;
- evaluation and dataset work should include local expertise;
- low-resource NLP is partly a social collaboration problem.

### Mambai: retrieval and prompting before fine-tuning

The Mambai case is useful because it illustrates a no-fine-tuning route: dictionary entries, language manual material, and retrieved examples can improve prompting and translation experiments before model training.

Why it matters:

- retrieval can be a first intervention;
- source-material similarity can inflate test results;
- native-speaker test sets can expose failure that manual-derived test sets hide;
- RAG fixes missing context, not necessarily weak language ability.

### Open R1 / OLMo / Tülu / LLM360: open recipe and reproducibility

Open recipe projects are not low-resource language cases by themselves, but they show what it means to release more than weights.

Useful examples:

- [Open R1](https://huggingface.co/open-r1) for reasoning/post-training reproducibility;
- [Tülu 3](https://arxiv.org/abs/2411.15124) for open post-training recipes;
- [OLMo](https://arxiv.org/html/2402.00838v1) for open pretraining artifacts;
- [LLM360](https://arxiv.org/html/2312.06550v1) for lifecycle transparency.

Why it matters:

- release data, recipe, code, evaluation, and limitations where possible;
- intermediate artifacts can matter;
- openness is about components, not just weights.

---

## Minimum release checklist

Before sharing a model, adapter, dataset, or benchmark, check the following.

````yaml
release_checklist:
  target_language_defined: <yes-or-no>
  target_script_defined: <yes-or-no>
  target_variety_defined: <yes-or-no>
  base_model_documented: <yes-or-no>
  tokenizer_documented: <yes-or-no>
  data_sources_documented: <yes-or-no>
  synthetic_generation_documented: <yes-or-no>
  native_validation_documented: <yes-or-no>
  evaluation_set_documented: <yes-or-no>
  known_failures_documented: <yes-or-no>
  license_clear: <yes-or-no>
  sensitive_content_checked: <yes-or-no>
  removal_or_correction_contact: <contact>
````

This checklist is intentionally minimal. A stronger release should include a dataset card, model card, data statement, training recipe, evaluation report, and governance notes.

---

## Stop signs

Stop or slow down if any of these are true.

| Stop sign | Why it matters |
|---|---|
| No native or bilingual reviewer | language quality cannot be validated |
| No held-out evaluation set | improvement cannot be measured |
| Target language/script/variety undefined | output cannot be judged |
| Web corpus unaudited | contamination risk is high |
| Synthetic teacher also creates evaluation set | circular evaluation risk |
| Data rights unclear | release may be unsafe |
| Keyboard/input unavailable | speakers cannot correct data |
| Tokenizer severely fragmented | training may be inefficient or misleading |
| Governance authority unclear | public release may violate community expectations |
| Export not re-evaluated | deployment artifact may behave differently |

---

## Common failure modes

### Failure mode 1: The model outputs a related dominant language

This often happens when the target language is underrepresented and the model has stronger representations for a related language. The output may look plausible to non-speakers but be unacceptable to speakers.

Mitigation:

- build near-language contrast examples;
- ask reviewers to mark contamination;
- include script and variety in prompts;
- evaluate with native examples, not only translated benchmarks.

### Failure mode 2: Synthetic data looks fluent but is not native

A teacher model may produce grammatical-looking text in the wrong register, script, dialect, or related language.

Mitigation:

- generate small batches first;
- review recurring error types;
- compare multiple teachers if possible;
- keep synthetic training data separate from evaluation;
- do not scale before native audit.

### Failure mode 3: The tokenizer works technically but wastes context

A model can accept the text but split it into many tokens. This makes the language expensive and shortens effective context.

Mitigation:

- measure tokens per word and per character;
- compare tokenizers across candidate base models;
- inspect byte fallback;
- avoid tokenizer changes until you have corpus and eval.

### Failure mode 4: The chat template is wrong

A formatting problem can look like a language problem. Training and inference may use different templates, or the dataset may already include template markers.

Mitigation:

- render 1–3 examples before training;
- inspect the final prompt string;
- record the chat template;
- re-use the same template after export;
- check EOS and stop tokens.

### Failure mode 5: The adapter cannot be reused

An adapter is not a complete model. It depends on a base model, tokenizer, chat template, PEFT configuration, and sometimes quantization assumptions.

Mitigation:

- pin base model and revision;
- pin tokenizer;
- include adapter config;
- document chat template;
- run evaluation after loading, merging, and exporting.

### Failure mode 6: The project releases weights but not enough context

A model with no data provenance, validation notes, evaluation, limitations, or contact path is difficult to reuse responsibly.

Mitigation:

- write a model card;
- write a dataset card;
- include known failures;
- document intended and out-of-scope use;
- include correction/removal contact.

---

## When a gate is blocked: what to look for

Low-resource language work often becomes possible only after finding the right person, artifact, or institution. The answer is not always “more data.” Sometimes the missing piece is an orthography decision, a teacher, a keyboard, a scanner, a bilingual reviewer, a local archive, or a person who knows which texts should not be public.

| Blocked gate | Look for | Why |
|---|---|---|
| Language scope unclear | linguist, language teacher, community elder, local education material | language names may hide dialect, script, or register differences |
| Script policy unclear | schoolbooks, newspapers, community publications, language activists, keyboard layouts | written practice may differ from official policy |
| Orthography unstable | teachers, grammars, dictionaries, recent community materials | training on mixed spelling may be acceptable or harmful depending on the goal |
| No keyboard/input | Keyman keyboard, CLDR keyboard data, mobile keyboard projects, local typing habits | reviewers must be able to correct examples |
| No clean text | archives, PDFs, books, songbooks, religious texts, school materials, social media, local websites | raw material may exist outside standard NLP datasets |
| Web text contaminated | language ID tools, related-language speakers, bilingual reviewers | metadata can be wrong |
| No native evaluation | teachers, translators, bilingual speakers, community reviewers, language departments | evaluation is more important than training volume |
| Synthetic data weak | stronger teacher model, related-language prompt, few-shot examples, native review | synthetic data must be audited before scaling |
| Data rights unclear | rights holder, community authority, archive policy, license expert | accessible text is not automatically usable training data |
| Deployment constrained | local inference tools, GGUF export, small models, adapters, retrieval | model size and serving format may determine the route |

The practical rule:

> When a gate is blocked, search for the missing capability, not just the missing dataset.

---

## What “enough to start” means

A project does not need a large corpus to start. It needs enough evidence to choose the next step.

### Enough to diagnose

You have enough to diagnose if you can produce:

- a target language/script/variety statement;
- 20–50 representative examples;
- a small set of current model outputs;
- at least one qualified reviewer’s notes;
- a list of common failure types.

### Enough to collect data

You have enough to collect data if you can produce:

- a source inventory;
- a rights/permission note;
- a language ID or manual audit plan;
- a normalization/script policy;
- a small reviewed sample from each source type.

### Enough to fine-tune

You have enough to fine-tune if you can produce:

- validated training examples;
- an independent held-out evaluation set;
- a base model and tokenizer diagnosis;
- a documented chat format if using instruction data;
- a plan to compare base model vs tuned model;
- a plan to document the release.

### Enough to release

You have enough to release if you can produce:

- model or adapter artifact;
- dataset or dataset recipe;
- base model and tokenizer metadata;
- training recipe;
- validation and evaluation notes;
- known limitations;
- license;
- intended and out-of-scope use;
- correction or removal contact.

---

## How to think about data quantity

A low-resource language project can be blocked by data quantity, but quantity is not the only axis.

| Data property | Question | Why it matters |
|---|---|---|
| Quantity | How many examples or tokens exist? | affects training route |
| Quality | Is it clean, natural, and target-language-valid? | affects model behavior |
| Diversity | Does it cover registers, scripts, domains, speakers? | affects generalization |
| Traceability | Can each source be explained? | affects documentation and trust |
| Rights | Can it be used, transformed, trained on, or released? | affects legality and ethics |
| Reviewability | Can speakers inspect and correct it? | affects validation |
| Evaluation value | Can some of it be held out? | affects whether improvement can be measured |

A small native-reviewed evaluation set can be more valuable than a much larger unreviewed training set. A noisy corpus can make a model more confident in the wrong language. A clean dictionary can help retrieval but may not teach natural generation. A large synthetic set can improve formatting while degrading naturalness.

---

## Baseline before training

A baseline is not a final judgment. It is a diagnostic tool.

Run at least three kinds of baseline if possible:

| Baseline | What it tells you |
|---|---|
| General multilingual LLM | whether the language is already partially understood |
| Translation system or multilingual MT model | whether translation is a better first route than SFT |
| Retrieval or dictionary/manual prompting | whether missing knowledge is the main bottleneck |
| Tokenizer comparison | whether one model is much cheaper or less fragmented |
| ASR or speech model, if relevant | whether speech-first work is plausible |

A useful baseline report includes failures, not only scores.

````yaml
baseline_report:
  target_language: <language-name>
  script: <script>
  model_or_system: <name>
  task: <task>
  prompt_or_input: <input>
  output: <output>
  reviewer_score: <1-5>
  error_types:
    - <meaning-error-or-script-error-or-contamination>
  notes: <notes>
````

---

## The role of retrieval

RAG fixes missing context. It does not automatically fix weak language ability, poor tokenization, or culturally misaligned generation.

Use retrieval first when:

- the model can answer in the target language but lacks facts;
- source documents are trusted and available;
- the task is grounded QA, summarization, or terminology lookup;
- release constraints make training difficult;
- the project needs fast iteration before training.

Do not treat retrieval as a cure-all.

| RAG risk | What to check |
|---|---|
| Retrieval mismatch | are the retrieved documents in the right language, script, and domain? |
| Translation drift | does translating documents change terminology or viewpoint? |
| Source bias | do retrieved sources represent only one institution, region, or ideology? |
| Faithfulness failure | does the answer actually follow the retrieved documents? |
| Language weakness | is the answer grammatical and natural in the target language? |
| Access control | should some documents be private, restricted, or community-governed? |

A simple RAG pilot can be useful before training: build a small document set, ask 20–50 target questions, and have reviewers score retrieval relevance, answer faithfulness, script fidelity, and naturalness.

---

## Synthetic data: useful but dangerous

Synthetic data is often necessary in low-resource language work. It can provide prompts, translations, paraphrases, conversations, preference pairs, or domain examples when native-authored data is scarce.

But synthetic data must be treated as a hypothesis, not ground truth.

### Good uses

| Use | Example |
|---|---|
| Prompt expansion | create task variants from reviewed seed prompts |
| Translation drafts | generate first-pass translations for native correction |
| Negative examples | create near-language contamination examples |
| Preference candidates | generate multiple answers for reviewer ranking |
| Terminology contexts | place dictionary terms into sentences for review |
| Evaluation stress tests | create candidate cases, then manually validate them |

### High-risk uses

| Use | Risk |
|---|---|
| Synthetic-only evaluation | circular proof of improvement |
| One teacher model for everything | teacher bias dominates |
| No native audit | related-language drift may look fluent |
| Scaling before error analysis | repeated errors become dataset style |
| Synthetic preference labels from an LLM judge only | judge may not know the target language |

Minimum synthetic audit:

````yaml
synthetic_data_audit:
  teacher_model: <model-name>
  prompt_version: <prompt-version>
  sample_count: <number>
  target_language: <language-name>
  script: <script>
  native_reviewed: <yes-or-no>
  accepted_examples: <number>
  rejected_examples: <number>
  common_error_types:
    - <error>
  near_language_drift_observed: <yes-or-no>
  safe_to_scale: <yes-or-no>
  eval_independence_checked: <yes-or-no>
````

---

## Governance is not an appendix

Some low-resource language materials should not be treated as open training data just because they are accessible.

Governance questions include:

| Question | Why it matters |
|---|---|
| Who can authorize use? | a file holder may not be the rightful decision-maker |
| Is the content sensitive, sacred, restricted, or personal? | some material should not be used or released |
| Is commercial reuse allowed? | open-source and commercial permissions differ |
| Can contributors request correction or removal? | datasets need maintenance paths |
| Who benefits from the project? | extraction without benefit can harm communities |
| How are reviewers credited or compensated? | validation is labor |
| What happens if the model misrepresents the language? | release creates reputational and cultural risk |

Open data is not always the right target. For community-held, sensitive, sacred, or Indigenous language materials, permission, authority, and benefit-sharing may matter more than maximum public release.

---

## What to write down even for a failed experiment

A failed experiment can still be valuable if it is documented.

Write down:

- target language/script/variety;
- base model;
- tokenizer;
- data sources;
- normalization policy;
- prompt format;
- training route;
- validation method;
- evaluation examples;
- failure types;
- suspected cause;
- what should be tried next.

A failed run that shows “model X consistently drifts into related language Y when asked to write in script Z” can save future work.

---

## Practical project cards

### Diagnostic project card

````yaml
diagnostic_project:
  target_language: <language-name>
  target_script: <script>
  target_variety: <variety>
  diagnostic_goal: <tokenizer-or-baseline-or-lid-or-digital-readiness>
  examples_count: <number>
  reviewers:
    - <reviewer-profile>
  systems_tested:
    - <system>
  top_failures:
    - <failure>
  next_route: <route>
````

### Dataset project card

````yaml
dataset_project:
  target_language: <language-name>
  target_script: <script>
  source_types:
    - <web-or-ocr-or-speech-or-synthetic-or-community>
  license_status: <clear-or-unclear-or-mixed>
  language_id_method: <method>
  normalization_policy: <policy>
  native_validation_sample_size: <number>
  release_plan: <public-or-gated-or-private-or-recipe-only>
````

### Fine-tuning project card

````yaml
finetuning_project:
  base_model: <model-id>
  tokenizer: <tokenizer-id>
  training_route: <sft-or-cpt-sft-or-dpo>
  adapter_method: <lora-or-qlora-or-none>
  dataset_format: <text-or-prompt-completion-or-conversational-or-preference>
  chat_template_recorded: <yes-or-no>
  native_eval_examples: <number>
  eval_before_training: <yes-or-no>
  eval_after_export: <yes-or-no>
````

### Release project card

````yaml
release_project:
  artifact_type: <dataset-or-adapter-or-model-or-benchmark-or-rag-index>
  intended_use:
    - <use>
  out_of_scope_use:
    - <use>
  known_failure_modes:
    - <failure>
  governance_notes: <notes>
  license: <license>
  correction_or_removal_contact: <contact>
````

---

## More detailed case notes

### Aya: why it is useful as a reading case

Aya is useful because it makes visible several issues that small low-resource language projects also face: fluent-speaker annotation, multilingual instruction design, scaling beyond human-written seed data, and multilingual model evaluation. The project is not a universal recipe, but it is a good public example of treating multilingual instruction data as a serious research object rather than an afterthought.

A small project cannot reproduce Aya’s scale, but it can borrow the design instinct:

- identify who is qualified to write or review examples;
- document language and annotator context;
- separate seed data from scaled data;
- test cross-lingual behavior;
- avoid assuming that translation alone creates instruction-following data.

### Konkani: why multi-script cases are difficult

Konkani-style work is a useful warning because a language can be low-resource in more than one way at once: multi-script, regionally varied, underrepresented in model pretraining, and entangled with related languages. Existing commercial or open LLMs may partly interpret the language because of related-language exposure, but that partial competence can also produce misleading synthetic data.

The lesson is not “synthetic data is bad.” The lesson is:

- synthetic data is only as useful as its validation loop;
- script policy must be explicit;
- related-language ability is both an opportunity and a risk;
- community reviewers are not optional if quality claims matter.

### IndicLLMSuite / AI4Bharat: why data infrastructure matters

IndicLLMSuite-style work shows that the hidden work of language modeling is often infrastructure: crawling, cleaning, deduplication, PDF/video/source processing, instruction data construction, translation/transliteration, toxicity alignment, and release packaging.

The transferable lesson is that a low-resource language guide should not be organized around training scripts alone. It needs routes for data sourcing, cleaning, synthetic augmentation, validation, and documentation.

### SEACrowd: why hubs and benchmarks matter

SEACrowd is useful because it frames regional language work as a data-hub and benchmark problem. In many settings, the most valuable contribution is not a single fine-tuned model; it is a standardized dataset interface, benchmark suite, metadata layer, or resource map that helps many future projects.

The transferable lesson is:

- benchmark construction may come before model training;
- multimodal resources matter;
- regional language diversity requires structured metadata;
- dataset loaders and evaluation protocols are infrastructure.

### Masakhane: why community is infrastructure

Masakhane is useful because it treats African NLP as a community-led research effort, not simply as a data scarcity problem. This matters for low-resource language work generally. The “resource” may be a network of people, reviewers, translators, teachers, researchers, and speakers.

The transferable lesson is:

- language work is collaborative;
- local expertise is central;
- community governance affects what should be built;
- benchmarks and models should not be separated from the people they affect.

### Open recipe projects: why weights are not enough

Open R1, Tülu, OLMo, and LLM360 are useful even when they are not low-resource language cases. They show different levels of transparency around training data, recipes, code, intermediate checkpoints, evaluation, and release documentation.

The transferable lesson is:

- a useful release is not just a file of weights;
- recipe and data provenance matter;
- intermediate artifacts can matter;
- evaluation and decontamination should be documented;
- openness is about lifecycle components, not only license labels.

---

## Reading routes by role

Different readers need different first passes through the same project map. A linguist, a machine-learning engineer, a community organizer, a data curator, and a product engineer may all be looking at the same low-resource language project but seeing different risks.

| Reader role | First questions to ask | Most useful outputs |
|---|---|---|
| ML engineer | Is training justified, and what route should be tested first? | route decision, tokenizer diagnosis, baseline report |
| Linguist | What language, variety, register, and script are actually targeted? | language profile, script policy, near-language contrast set |
| Data curator | Where did the data come from, and can it be reviewed or released? | source inventory, source cards, dataset card |
| Native reviewer | What should count as acceptable target-language output? | review rubric, error taxonomy, examples |
| Community organizer | Who can authorize use, review outputs, and benefit from the project? | governance notes, consent/authority plan |
| Product engineer | Can users type, view, search, evaluate, and deploy this language safely? | digital readiness note, export sanity check |
| Project lead | What is the current bottleneck and what should not be done yet? | project card, risk register, stop signs |

A useful orientation document should make these roles visible. If only the ML route is visible, the project will tend to start too late in the pipeline.

---

## Project maturity ladder

A low-resource language project becomes more trustworthy by moving through maturity levels. These levels are not strict certification levels. They are a practical way to avoid pretending that a raw source pool is already a dataset, or that a training run is already a usable model.

| Level | Name | What exists | What should not be claimed yet |
|---:|---|---|---|
| 0 | Idea | language name, task idea, motivation | model support, dataset quality |
| 1 | Scoped project | language/script/variety and use case defined | training readiness |
| 2 | Diagnosed project | digital readiness, tokenizer, LID, baseline checked | improvement |
| 3 | Source-inventoried project | data sources recorded and sampled | dataset quality |
| 4 | Reviewable project | reviewers and rubric exist | broad language support |
| 5 | Evaluated project | held-out native micro-eval exists | general-purpose competence |
| 6 | Trained or retrieved system | RAG/SFT/CPT/DPO/export route tested | safe or complete support |
| 7 | Documented release | model card/dataset card/known failures included | unsupported uses |
| 8 | Maintained artifact | correction path, revalidation, versioning exist | permanent correctness |

A project does not need to reach Level 8 to be useful. A Level 2 diagnosis can be valuable. A Level 3 source inventory can unblock later work. A Level 5 evaluation set may be more important than a model.

The risk is mislabeling the level. A Level 3 source inventory should not be marketed as a validated dataset. A Level 6 adapter should not be described as language support if it lacks native evaluation. A Level 7 public release should not hide that the evaluation set was small, private, or limited to one script.

---

## Evidence levels for claims

When writing public claims, match the claim to the evidence.

| Claim type | Weak evidence | Better evidence | Stronger wording |
|---|---|---|---|
| “The language is represented in the data” | dataset tag | sampled source audit | “sampled and manually checked target-language ratio” |
| “The model can read the language” | one example | baseline set across scripts/tasks | “passes a small native-reviewed baseline in these conditions” |
| “The model improved” | lower loss | base-vs-tuned native eval | “improved on this held-out micro-eval” |
| “Synthetic data is usable” | teacher model output | accepted/rejected review sample | “synthetic examples were reviewed and filtered” |
| “The dataset is open” | public download | license + source card + redistribution note | “released under these conditions with known exclusions” |
| “The model is reproducible” | weights only | weights + data recipe + code + eval | “reproducibility components are available” |
| “The release is safe” | no obvious issue | sensitivity review + known limits | “reviewed for these risks; not safe for these uses” |

This is where documentation practices matter. Hugging Face model cards and dataset cards are useful because they place the artifact, metadata, intended use, limitations, and responsible-use context near the model or dataset itself. Data Statements and Datasheets for Datasets push the same principle further: the data needs context, composition, provenance, collection process, recommended use, and limitations.

---

## A small project can still be rigorous

Low-resource language projects often cannot start with large benchmarks, large training sets, or large teams. That does not mean the project must be loose. A small project can be rigorous by being explicit.

A rigorous small project can say:

- the target is one variety and one script;
- the dataset is small but source-traceable;
- the evaluation set has only 80 examples but was native-reviewed;
- the model is a LoRA adapter, not a complete model;
- the output improves task format but still drifts into a related language;
- the raw data cannot be redistributed, so the release is recipe-only;
- the result is for draft assistance, not authoritative translation.

A weak project may be larger but less useful if it cannot say where the data came from, what language variety it covers, who reviewed it, how it was evaluated, and where it fails.

---

## Three useful project shapes that are not models

### 1. The benchmark-first project

A benchmark-first project creates a small, native-reviewed evaluation set before training. This is often the highest-leverage contribution when model claims cannot be checked.

Good output:

````yaml
benchmark_first_project:
  target_language: <language-name>
  target_script: <script>
  examples: <50-300>
  task_types:
    - translation
    - qa
    - script_fidelity
    - near_language_contrast
  native_reviewed: <yes-or-no>
  public_release: <public-private-gated>
  contamination_policy: <policy>
````

Best use:

- testing baselines;
- comparing future models;
- catching related-language drift;
- validating synthetic data;
- preventing overclaims.

### 2. The source-map project

A source-map project does not train anything. It creates a map of available data sources, rights, quality, scripts, and review status.

Good output:

````yaml
source_map_project:
  target_language: <language-name>
  sources_found: <number>
  source_types:
    - web
    - pdf
    - speech
    - dictionary
  sampled_sources: <number>
  rights_status_summary: <summary>
  best_next_route: <ocr-or-web-cleaning-or-speech-or-rag-or-stop>
````

Best use:

- avoiding duplicated search work;
- deciding whether data collection is feasible;
- identifying rights blockers;
- planning OCR or speech work.

### 3. The reviewer-infrastructure project

A reviewer-infrastructure project creates review rubrics, onboarding examples, disagreement logs, and evaluation workflows. It may be the missing piece between “we have data” and “we can trust the data.”

Good output:

````yaml
reviewer_infrastructure_project:
  reviewer_profiles:
    - <profile>
  rubric_version: <version>
  example_count: <number>
  disagreement_policy: <policy>
  error_taxonomy:
    - meaning
    - naturalness
    - script
    - related_language_contamination
  compensation_or_credit_plan: <plan>
````

Best use:

- validating synthetic data;
- scoring model outputs;
- preparing preference data;
- documenting community involvement.

---

## First-week, first-month, and first-release plans

### First week: diagnosis, not scale

The first week should produce clarity.

| Day | Output | Stop condition |
|---:|---|---|
| 1 | language/script/variety profile | target cannot be scoped |
| 2 | digital readiness check | reviewers cannot read/type |
| 3 | 20–50 native-review candidate examples | no reviewer found |
| 4 | baseline outputs from current systems | no evaluable outputs |
| 5 | source inventory | sources untraceable or rights unclear |
| 6 | tokenizer and language-ID checks | catastrophic tokenizer or contamination risk |
| 7 | route decision | no route has enough evidence |

### First month: one small trustworthy loop

The first month should produce one closed loop:

```text
source sample -> review -> baseline -> route decision -> small experiment -> same evaluation -> documentation
```

A good first-month result is not necessarily a model. It may be:

- a native micro-eval;
- a source inventory;
- an OCR pilot;
- a speech collection protocol;
- a reviewed synthetic seed set;
- a RAG pilot;
- a failed fine-tune with clear failure analysis.

### First release: narrow and honest

A first release should be narrow. It should say what it is and what it is not.

````yaml
first_release_summary:
  artifact: <dataset-or-eval-set-or-adapter-or-rag-pilot-or-report>
  target_language: <language-name>
  target_script: <script>
  target_variety: <variety>
  evidence:
    - <native-eval-or-source-audit-or-baseline-or-review>
  intended_use:
    - <use>
  out_of_scope_use:
    - <use>
  known_failure_modes:
    - <failure>
  maintenance_path: <contact-or-none>
````

---

## Bottleneck-first route playbook

### If the model knows the language but not the facts

Try retrieval before fine-tuning.

Useful signs:

- output is grammatical and in the correct script;
- local facts are missing or hallucinated;
- trusted documents exist;
- task is grounded QA, summarization, or terminology support.

Do not fine-tune just to inject a small, changing document set. A RAG system with source tracking may be safer and easier to update.

### If the model knows the script but not the task

Try tokenizer-fixed SFT.

Useful signs:

- the model can produce target-language text;
- task format is wrong;
- data examples are validated;
- evaluation exists;
- tokenizer is inefficient but not catastrophic.

Do not change the tokenizer first unless there is strong evidence.

### If the model barely reads the language

Do not jump straight to DPO. Consider data work, base-model comparison, tokenizer diagnosis, or continued pretraining.

Useful signs:

- outputs are mostly wrong language;
- script is unstable;
- tokenization is extremely fragmented;
- short examples fail;
- related-language drift dominates.

### If output is understandable but unnatural

Preference work may help, but only if reviewers can compare outputs.

Useful signs:

- meaning is often preserved;
- phrasing is awkward;
- register is wrong;
- script is mostly preserved;
- reviewers can reliably choose better outputs.

DPO without reliable preference labels can make the model worse.

### If no reviewer exists

Do not make language-quality claims. Work on source inventory, diagnostic baselines, tooling, or reviewer recruitment.

---

## The “who or what should I look for?” table

| Problem | Look for a person | Look for an artifact | Look for a tool |
|---|---|---|---|
| target variety unclear | linguist, teacher, speaker group | grammar, schoolbook, dictionary | language identifier references |
| script unclear | teacher, editor, publisher | newspaper, textbook, keyboard layout | script distribution tool |
| input impossible | keyboard author, local typist | keyboard file, mobile input examples | Keyman, CLDR keyboard resources |
| source scarcity | librarian, archivist, community org | books, PDFs, recordings, lexicons | OCR, ASR, dataset search |
| web contamination | bilingual reviewer | sampled URLs | LID, dedup, boilerplate filters |
| no evaluation | teacher, translator, reviewer | exam items, local QA, parallel text | spreadsheet/rubric workflow |
| weak model behavior | ML engineer | rendered prompts, baseline outputs | TRL/PEFT/Unsloth/LightEval |
| release uncertainty | rights holder, community authority | licenses, permissions, protocols | dataset/model cards, CARE/TK Labels |

This table is intentionally practical. The missing resource may not be a dataset. It may be a person, a keyboard, a policy, a correction workflow, or an archive.

---

## Risk register for the project lead

Keep a risk register from the beginning. Low-resource language work often fails through a stack of small unmanaged risks rather than one dramatic failure.

````yaml
risk_register:
  - risk_id: <id>
    area: <language-scope-or-data-or-eval-or-training-or-governance-or-deployment>
    description: <risk>
    likelihood: <low-medium-high>
    impact: <low-medium-high>
    evidence: <what-we-know>
    mitigation: <what-we-will-do>
    owner: <person-or-role>
    status: <open-mitigated-accepted-closed>
````

Example risks:

| Risk | Why it matters | Mitigation |
|---|---|---|
| corpus contains related-language text | model may learn wrong language | LID + native sample audit |
| reviewers use different scripts | scores may conflict | script-specific eval |
| synthetic teacher drifts | training data becomes wrong | small-batch review |
| eval examples seen during prompting | result inflated | rebuild holdout |
| adapter lacks base model info | artifact unusable | adapter dependency record |
| release rights unclear | legal/community risk | governance review |

---

## Better public artifacts than a vague model release

A vague model release is often less useful than a precise smaller artifact.

| Artifact | Why it can be valuable |
|---|---|
| 100-example native micro-eval | creates a way to measure progress |
| source inventory | prevents repeated data-search work |
| OCR correction pilot | estimates cost and feasibility |
| tokenizer diagnosis report | helps choose base models |
| baseline output sheet | shows current failure modes |
| reviewed synthetic seed set | starts an SFT or DPO path safely |
| RAG pilot | demonstrates document-grounded use without training |
| adapter with strong model card | makes a limited training result reusable |
| private evaluation set | protects future evaluation from contamination |

The strongest first artifact is the one that unlocks the next trustworthy step.

---

## What “open” should mean in this context

For low-resource language projects, “open” can refer to many different components:

- raw data;
- cleaned data;
- dataset recipe;
- evaluation set;
- prompts;
- training code;
- adapter weights;
- full model weights;
- tokenizer;
- chat template;
- evaluation outputs;
- model card;
- dataset card;
- governance notes.

Open weights alone are not a complete release. The Model Openness Framework is useful because it treats openness as a question of released lifecycle components, not merely whether a model file can be downloaded.

A project may also choose not to release raw data. That can be a responsible choice when rights, sensitivity, or community authority make open redistribution inappropriate. In that case, a recipe-only release, gated release, or private evaluation set can still be useful if it is documented honestly.

---

## RAG, SFT, CPT, and DPO in plain language

| Route | Plain-language description | When it fits | Main hidden risk |
|---|---|---|---|
| RAG | give the model trusted documents at answer time | language ability is acceptable, knowledge is missing | answer may not be faithful or natural |
| SFT | show the model examples of desired behavior | model can read language, task behavior is weak | data format/template errors |
| CPT | continue language modeling on raw text | model barely knows language/domain | noisy corpus teaches wrong distribution |
| DPO | train from chosen/rejected comparisons | outputs are usable but preference/naturalness is weak | preference labels are unreliable |
| Tokenizer adaptation | change or extend token vocabulary | tokenization is severe blocker | compatibility and training complexity |
| Stop | do not train yet | evaluation/data/governance missing | impatience |

Stopping is a route. It means the evidence says another layer must be built first.

---

## Common “false starts”

### False start: the training script chase

A team spends the first week comparing fine-tuning notebooks. They have no held-out evaluation set, no reviewer rubric, and no script policy. The model trains, but no one can tell whether it improved.

Better first move: build a 50-example native micro-eval and run baselines.

### False start: the dataset download

A team downloads a dataset tagged with the target language. Later, reviewers discover that it is mostly a related language, boilerplate, or one narrow domain.

Better first move: sample 100 documents and audit language/script/source quality.

### False start: the synthetic flood

A teacher model generates 100,000 examples. The examples look plausible to non-speakers. Native reviewers later find repeated related-language drift.

Better first move: generate 100 examples, review, classify errors, revise prompts, then scale.

### False start: the adapter orphan

A LoRA adapter is released without the exact base model, tokenizer, chat template, or evaluation outputs. Users cannot reproduce the behavior.

Better first move: release adapter dependency metadata with the model card.

### False start: the benchmark souvenir

A public benchmark is copied into training data because it is one of the only available resources. Future evaluation becomes invalid.

Better first move: keep benchmark examples out of training and create a separate private micro-eval if possible.

---

## Useful levels of redundancy

Redundancy is not always bad. In low-resource language work, repeated warnings can prevent common mistakes.

Useful redundancy:

- repeating native evaluation requirements in data, training, and release sections;
- repeating synthetic-data caveats where synthetic data appears;
- repeating script policy in diagnosis, data, evaluation, and model-card contexts;
- repeating adapter dependency notes in training and release contexts;
- repeating public-claim caution near documentation templates.

Bad redundancy:

- the same table duplicated without new context;
- local implementation notes repeated as public claims;
- filler text that does not change a decision;
- multiple inconsistent definitions of the same term.

The test is simple:

> Does the repetition prevent a realistic mistake for a reader who only sees this section?

If yes, it can stay.

---

## Public resource map

### Documentation and release

- [Hugging Face Model Cards](https://huggingface.co/docs/hub/en/model-cards) — model documentation, metadata, reproducibility, sharing.
- [Hugging Face Dataset Cards](https://huggingface.co/docs/hub/datasets-cards) — dataset documentation, responsible use, contents, context, bias notes.
- [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) — dataset lifecycle documentation.
- [Data Statements for NLP](https://aclanthology.org/Q18-1041/) — linguistic and speaker/community provenance.
- [Model Openness Framework](https://arxiv.org/abs/2403.13784) — components needed for open and complete model releases.

### Language and digital readiness

- [Unicode Standard Annex #15](https://www.unicode.org/reports/tr15/) — Unicode normalization.
- [CLDR](https://cldr.unicode.org/) — locale data.
- [CLDR Language Support Levels](https://cldr.unicode.org/index/language-support-levels) — language/locale support terminology.
- [CLDR Keyboard Working Group](https://cldr.unicode.org/index/keyboard-workgroup) — keyboard standards and input support.
- [Keyman LDML](https://keyman.com/ldml/) — keyboard implementation route.
- [Noto Fonts](https://fonts.google.com/noto) — broad font and writing-system coverage.

### Data and benchmarks

- [OPUS](https://opus.nlpl.eu/) — parallel corpus discovery.
- [FLORES](https://ai.meta.com/tools/flores/) — multilingual MT evaluation.
- [NLLB](https://arxiv.org/abs/2207.04672) — multilingual translation baseline and FLORES-200 context.
- [FLEURS](https://arxiv.org/abs/2205.12446) — multilingual speech benchmark.
- [OSCAR](https://oscar-project.org/) — web-based multilingual corpus.
- [GlotLID](https://arxiv.org/abs/2310.16248) — language identification for many low-resource languages.

### Fine-tuning and evaluation

- [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer) — supervised fine-tuning.
- [TRL DPOTrainer](https://huggingface.co/docs/trl/en/dpo_trainer) — preference tuning.
- [PEFT](https://huggingface.co/docs/peft/en/index) — LoRA/adapter training.
- [Transformers chat templates](https://huggingface.co/docs/transformers/en/chat_templating) — chat formatting.
- [Unsloth continued pretraining](https://unsloth.ai/docs/basics/continued-pretraining) — low-cost CPT route.
- [LightEval](https://huggingface.co/docs/lighteval/en/index) — evaluation toolkit.
- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/) — benchmark/evaluation harness.
- [Open Instruct](https://github.com/allenai/open-instruct) — open post-training codebase and decontamination reference.

---

## Recent-source triage: using new posts, model cards, and tutorials without chasing novelty

Low-resource language work benefits from recent posts because the toolchain changes quickly. New model families, fine-tuning notebooks, tokenizer behavior, export formats, and evaluation tools can materially change what is practical.

But a new post is not a route decision by itself.

Use new material in three ways:

| Use | Good example | Bad example |
|---|---|---|
| Learn a failure mode | a GGUF export guide warns about chat template mismatch | assume the same runtime will work for your language |
| Find a tool route | a new Unsloth tutorial supports a model family you want to test | choose the model because the tutorial is new |
| Add a case shelf | a new HF blog documents a compact language-specific model | claim it proves all small language models work |
| Borrow a template | a model card records training/eval limitations clearly | copy benchmark claims without the same eval |
| Update the source shelf | a recent OCR article lists open OCR models | skip target-script OCR pilot |

A useful reading question:

> What decision does this source improve?

If the answer is unclear, put it in a parking-lot note rather than the main guide.

### Fresh-source triage

```yaml
fresh_source_triage:
  title: <title>
  source_type: <blog-docs-model-card-dataset-card-paper-github-forum>
  date: <date>
  decision_it_can_improve:
    - <model-choice-or-data-route-or-eval-design-or-export-or-governance>
  evidence_level: <example-opinion-docs-benchmark-release-recipe>
  low_resource_language_relevance: <direct-indirect-low>
  safe_to_generalize: <yes-no-partial>
  destination: <main-text-case-shelf-template-parking-lot>
```

### Good reasons to include a fresh source

- It explains a common implementation failure.
- It has a public model card or dataset card.
- It releases code, data, recipes, or evaluation artifacts.
- It adds a useful low-resource or multilingual case.
- It documents limitations clearly.
- It gives an operational checklist.
- It shows what not to overclaim.

### Weak reasons to include a fresh source

- It is new.
- It has a high leaderboard score unrelated to the target language.
- It mentions “multilingual” without relevant evaluation.
- It is a tutorial for a model family you are not using.
- It is vendor-specific and does not expose reusable decisions.
- It hides data and evaluation details.

### Fresh-source reading prompts

```markdown
What exactly was released?
What data route did it use?
Was the target language or script evaluated?
Is the dataset native-authored, translated, synthetic, or mixed?
Does it mention tokenizer, chat template, or export constraints?
Does it disclose limitations?
Could a small project reproduce any part of it?
What should not be copied?
```

## Recent-source operating model: using the 2025-2026 Hugging Face ecosystem without chasing novelty

The Hugging Face ecosystem is no longer just a place to download a Transformer model and run a snippet. It is a registry, documentation surface, dataset shelf, model-card layer, demo surface, inference surface, training-library stack, course library, and community reporting layer. For a low-resource language project, that is useful but dangerous: useful because relevant examples now appear quickly, dangerous because a fresh post can look more general than it really is.

Use new HF material as a **source of project questions**, not as automatic authority. A recent post or model card should usually improve one of these decisions:

| Fresh source type | What it can help decide | What it cannot decide by itself |
|---|---|---|
| Model release post | Candidate base model, tokenizer family, recipe pattern | Whether the model knows the target variety well |
| Dataset card | Source provenance, license, fields, splits, collection route | Whether the data is clean enough for your speech community |
| Training recipe | Feasible SFT/DPO/GRPO/CPT route | Whether the target-language data is correct |
| Evaluation post | Rubric shape, benchmark warning, leakage risk | Whether your private test set is valid |
| OCR or VLM post | Document digitization route | Whether the OCR reads the target script reliably |
| Unsloth article | Low-cost implementation path and model-family support | Whether the resulting model is linguistically acceptable |
| GitHub issue or forum thread | Drift, version, runtime, or edge-case warning | A general best practice unless confirmed elsewhere |

### A practical intake loop for new HF material

1. **Name the decision.** Do not collect links just because they are new.
2. **Read the artifact layer.** Open the model card, dataset card, files, license, and examples.
3. **Read the recipe layer.** Check whether the post uses TRL, PEFT, Unsloth, Transformers, Datasets, vLLM, Spaces, Endpoints, or another runtime.
4. **Find the low-resource hook.** Look for script, tokenizer, domain, data scarcity, speaker review, evaluation, or governance relevance.
5. **Classify the evidence.** Treat community posts as useful leads unless the claim is backed by model cards, datasets, code, or papers.
6. **Translate into a project gate.** A useful source should become a checklist item, template field, experiment, or warning.
7. **Keep the route reversible.** New recipes age quickly; record versions, assumptions, and failure cases.

### Current source families worth tracking

#### Small and efficient model families

SmolLM and SmolVLM are useful because they make compact-model work feel normal rather than second-class. [SmolLM3](https://huggingface.co/blog/smollm3) is especially relevant to low-resource planning because it combines small scale, multilingual support, long context, and reasoning-oriented behavior in a fully open 3B-class release. That does not mean it is automatically a good base for every target language. It means it belongs in the base-model shortlist when cost, local deployment, transparency, or reproducibility matter.

Useful links:
- [SmolLM3: smol, multilingual, long-context reasoner](https://huggingface.co/blog/smollm3)
- [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)
- [SmolVLM](https://huggingface.co/blog/smolvlm)
- [SmolVLM model docs](https://huggingface.co/docs/transformers/en/model_doc/smolvlm)

#### Open post-training recipes

Open-R1 is useful less as a direct low-resource-language recipe and more as a reminder that post-training claims become much more valuable when the recipe, data-generation logic, trainer configuration, and evaluation traces are public. In low-resource settings, this matters because opaque “reasoning improvement” claims can hide English-centered traces, translation artifacts, and evaluation leakage.

Useful links:
- [Open-R1: a fully open reproduction of DeepSeek-R1](https://huggingface.co/blog/open-r1)
- [Open R1 update #1](https://huggingface.co/blog/open-r1/update-1)
- [Open R1 update #2](https://huggingface.co/blog/open-r1/update-2)

#### Multilingual encoders and retrieval

Encoder models still matter. A low-resource project is not only chat generation. It may need language identification, retrieval, deduplication, clustering, classifier baselines, reviewer routing, and search over community documents. [mmBERT](https://huggingface.co/blog/mmbert) is useful as a modern multilingual encoder case because it foregrounds speed, retrieval/classification use cases, and broad language coverage.

Useful links:
- [mmBERT: ModernBERT goes Multilingual](https://huggingface.co/blog/mmbert)
- [jhu-clsp/mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base)

#### Low-resource case studies

Recent community posts on Konkani, LilTii, Welsh-English curation, and multilingual evaluation are valuable because they expose different bottleneck shapes: multi-script language policy, single-language model building, parallel-data curation, and evaluation comparability.

Useful links:
- [Best Practices for Open Multilingual LLM Evaluation](https://huggingface.co/blog/catherinearnett/multilingual-best-practices)
- [Konkani LLM](https://huggingface.co/blog/Reubencf/konkani-llm)
- [LilTii](https://huggingface.co/blog/Polygl0t/liltii)
- [Welsh-English translation dataset](https://huggingface.co/blog/GeorgeDrayson/welsh-english-translation)

#### OCR, VLM, and document pipelines

Many low-resource language projects are blocked before fine-tuning: the real bottleneck is printed material, scanned PDFs, WhatsApp images, low-quality fonts, mixed scripts, or handwritten/typed variants. Recent open-model OCR and VLM-OCR posts are therefore acquisition sources, not just multimodal curiosities.

Useful links:
- [Supercharge your OCR Pipelines with Open Models](https://huggingface.co/blog/ocr-open-models)
- [VLM-OCR Recipes on GPU Infrastructure](https://huggingface.co/blog/florentgbelidji/vlm-ocr-recipes-gpu-infra)
- [SmolVLM](https://huggingface.co/blog/smolvlm)
- [SmolVLM model docs](https://huggingface.co/docs/transformers/en/model_doc/smolvlm)

#### Synthetic data and teacher-model caution

Synthetic data is useful when it creates candidate material for review, bootstraps formatting, or expands task coverage. It is risky when it is treated as linguistic ground truth. For low-resource languages, teacher models may silently lean on related-language knowledge, translate through English, normalize away script variation, or produce fluent-looking but community-wrong text.

Useful links:
- [Synthetic Data Generator](https://huggingface.co/blog/synthetic-data-generator)
- [Aya Expanse deep dive](https://huggingface.co/blog/aya-expanse)

#### Unsloth and low-cost fine-tuning practice

Unsloth articles are useful because they often turn model-family support, VRAM constraints, quantization, notebooks, export, and GRPO/SFT workflows into concrete operational examples. Use them as a practical implementation shelf, while still grounding training decisions in TRL/PEFT/Transformers docs and your own evaluation set.

Useful links:
- [Unsloth documentation](https://unsloth.ai/docs)
- [Fine-tuning LLMs Guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide)
- [Train your own R1 reasoning model with Unsloth](https://unsloth.ai/blog/r1-reasoning)
- [Long-context GRPO](https://unsloth.ai/blog/grpo)
- [Fine-tune Gemma 3 with Unsloth](https://unsloth.ai/blog/gemma3)
- [Fine-tune Mistral Small 3.1 with Unsloth](https://www.unsloth.ai/blog/mistral-small-3.1)
- [Run DeepSeek-R1 / R1 Zero](https://unsloth.ai/blog/deepseek-r1)
- [Re-introducing Unsloth](https://unsloth.ai/blog/reintroducing)
- [Unsloth GitHub](https://github.com/unslothai/unsloth)
- [Unsloth Hugging Face organization](https://huggingface.co/unsloth)
- [Unsloth model uploads](https://huggingface.co/unsloth/models)

### The “include it if” rule

Include a new source in a project guide only if it does at least one of the following:

- changes the base-model shortlist;
- changes the data-acquisition route;
- adds a failure mode the team might miss;
- improves the evaluation design;
- clarifies a governance or release-mode decision;
- gives a cheaper or more reproducible implementation path;
- provides a case study that teaches a bottleneck pattern;
- supplies a reusable template field or checklist item.

Do not include a source merely because it is new, popular, or impressive in a different language.

## Operating manual for source-rich low-resource projects

A source-rich low-resource language project can fail in a strange way: it may gather too many links before it has enough language authority. The safe pattern is to convert sources into gates. A gate is a decision point that must be passed before the project makes a stronger claim, scales a dataset, trains a model, or releases an artifact.

### The seven recurring gates

| Gate | What it protects against | Minimum evidence before passing |
|---|---|---|
| Language scope gate | Vague “supports language X” claims | Script, variety, domain, and user group named |
| Rights gate | Training on material the team cannot use or release | License/permission notes and release mode |
| Digital readiness gate | Training before input/OCR/font/tokenization problems are known | Script rendering, input, LID, tokenizer checks |
| Data quality gate | Scaling noisy or misidentified material | Stratified sample audit by native/bilingual reviewer |
| Evaluation gate | Claiming improvement without a trusted test | Held-out native-reviewed micro-eval |
| Implementation gate | Confusing tool success with model quality | Reproducible run card and export regression test |
| Governance gate | Releasing artifacts that should stay private/gated | Community, reviewer, rights, sensitivity review |

### The source-to-gate conversion habit

When a new HF blog post, model card, Unsloth article, dataset card, or paper looks useful, convert it into one of these outputs:

- a **route decision**: SFT vs RAG vs CPT vs DPO vs OCR-first vs no-training-yet;
- a **checklist item**: tokenizer pressure, chat-template rendering, native review, export retest;
- a **template field**: license, script policy, data source, evaluator identity class, synthetic share;
- a **case note**: a project pattern worth remembering;
- a **warning**: a failure mode that deserves a red flag;
- a **link shelf entry**: useful background but not a core method.

This prevents the guide from becoming a link dump. It also makes fresh material useful even when the exact tool version later changes.

### A practical expansion queue

Use this queue when deciding whether a new source should change the project workflow:

| Priority | Add material when it helps with... | Typical destination |
|---:|---|---|
| 1 | Avoiding false language claims | diagnosis, evaluation, governance |
| 2 | Finding or cleaning real data | data acquisition |
| 3 | Making a cheap first run reproducible | fine-tuning lifecycle, templates |
| 4 | Understanding a new model family | case shelves, entry route |
| 5 | Handling deployment/export drift | fine-tuning lifecycle, templates |
| 6 | Improving public documentation | templates, governance |
| 7 | Interesting but not actionable context | case shelf or parking lot |

### Fresh-source questions for the first five minutes

Ask these before reading deeply:

1. Is this about **data**, **model**, **training**, **evaluation**, **deployment**, or **governance**?
2. Does it name actual languages or only say “multilingual”?
3. Does it include data/code/model artifacts or only narrative?
4. Does it include a model card or dataset card?
5. Does it discuss license, usage limits, or gated access?
6. Does it rely on English prompts, English CoT, or English preference data?
7. Does it use a hosted runtime that may drift?
8. Does it assume a GPU/VRAM budget that the project does not have?
9. Does it create a test the team can run locally?
10. Does it change a project decision now?

### Fresh-source questions for deeper reading

If the source survives the first five minutes:

- What was the actual training data?
- Are low-resource languages directly evaluated?
- Is the language list broad but shallow?
- Are scripts and orthographies visible?
- Is the claim about generation, retrieval, classification, OCR, ASR, or translation?
- Is the prompt or chat template shown?
- Are tokenization or context-length costs discussed?
- Are synthetic data and human-authored data separated?
- Is there a benchmark contamination warning?
- Are there private/gated data constraints?
- Are errors shown, or only wins?
- Is this reproducible by a small team?

### “Useful even if not copied” examples

Some sources are valuable even when the project will not use the model or tool directly:

| Source kind | Useful even if not copied because... |
|---|---|
| SmolLM/Smol Training Playbook | It teaches data-centric small-model discipline |
| Open-R1 | It teaches recipe transparency and artifact release expectations |
| Unsloth articles | They show implementation and hardware constraints concretely |
| mmBERT | It reminds teams to use encoders for retrieval/diagnosis |
| Aya | It shows multilingual instruction data as a human collaboration problem |
| OCR/VLM posts | They move document digitization into the core acquisition plan |
| Budget Alignment | It makes reasoning-language choice an explicit policy |
| Dataset cards | They force provenance, license, and limitations into view |

### Reader route cards

Use these route cards to decide which guide section to read or expand next.

| Situation | First route | Do not start with |
|---|---|---|
| “We have no clean text.” | Data acquisition and OCR/source inventory | SFT recipe |
| “We have text but no eval.” | Validation/evaluation | Training |
| “The model cannot read the script.” | Language/digital diagnosis | DPO/GRPO |
| “The model knows facts poorly.” | RAG/source curation | Fine-tuning |
| “The model answers in the wrong style.” | SFT | CPT |
| “Two good outputs differ in naturalness.” | Preference collection then DPO | Bigger base model only |
| “Reasoning drifts into English.” | Evaluation/governance policy | Blind GRPO |
| “The app breaks after export.” | Export regression harness | More training |
| “The community cannot release raw data.” | Governance/release modes | Public dataset push |

### Link shelf for ongoing watching

- [Hugging Face Blog](https://huggingface.co/blog)
- [Hugging Face Changelog](https://huggingface.co/changelog)
- [Hugging Face Learn](https://huggingface.co/learn)
- [TRL documentation](https://huggingface.co/docs/trl/en/index)
- [PEFT documentation](https://huggingface.co/docs/peft/en/index)
- [Transformers documentation](https://huggingface.co/docs/transformers/index)
- [Datasets documentation](https://huggingface.co/docs/datasets/index)
- [Unsloth documentation](https://unsloth.ai/docs)
- [Unsloth blog](https://unsloth.ai/blog)
- [Hugging Face Papers](https://huggingface.co/papers)
- [Hugging Face Models](https://huggingface.co/models)
- [Hugging Face Datasets](https://huggingface.co/datasets)
- [Hugging Face Spaces](https://huggingface.co/spaces)
- [Open LLM Leaderboard](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard)
- [OpenEvals leaderboard finder](https://huggingface.co/spaces/OpenEvals/find-a-leaderboard)

### Compact rule

The more exciting the source, the more boring the next step should be: read the card, check the license, run a small test, write the limitation, and avoid broad claims.

## Field guide for finding the next useful source

Low-resource language fine-tuning improves when source discovery is deliberate. New model releases, papers, blog posts, dataset cards, Spaces, and GitHub issues are useful only when they change a decision. The useful question is not "is this new?" but "which gate does this help pass?"

| Source type | What it can help decide | What to verify before trusting it | Good destination in the workflow |
|---|---|---|---|
| Hugging Face blog post | new route, tool, model family, benchmark, dataset, or workflow | publication date, author type, code/data availability, whether it is official or community content | source shelf, case note, implementation note |
| model card | base model suitability, license, prompt format, language claims, limitations | exact model revision, license, files, chat template, eval method, languages actually tested | diagnosis, fine-tuning, release notes |
| dataset card | candidate data, benchmark data, schema, license, provenance | language labels, train/test split, creator notes, known contamination, redistribution rights | acquisition, validation, templates |
| paper | method, benchmark, caution, or reusable recipe | whether code/data/models are available; whether claims are language-specific or broad | case study, evaluation, governance |
| Space or leaderboard | exploration, comparison, submission workflow, benchmark visibility | leaderboard age, task mix, hidden test set, whether eval is reproducible | case shelf, evaluation section |
| GitHub issue | migration, bug, runtime drift, implementation detail | version range, maintainer response, current status, reproducibility | fine-tuning, runtime notes |
| forum thread | practical failure pattern or workaround | date, version, whether answer is confirmed, whether docs supersede it | parking-lot note, troubleshooting footnote |

### Search from bottlenecks, not from curiosity

Use bottleneck-oriented searches. They find more actionable material than generic "best model" searches.

| Bottleneck | Search phrases that usually surface useful material |
|---|---|
| language coverage | `site:huggingface.co/blog multilingual low-resource language model`, `Aya multilingual instruction dataset`, `low-resource language instruction tuning` |
| script and OCR | `Hugging Face OCR open models multilingual`, `VLM OCR recipes GPU infrastructure`, `post-OCR correction LLM dataset` |
| speech-first route | `Open ASR Leaderboard multilingual long-form`, `Common Voice low resource ASR fine-tuning Whisper`, `FLEURS multilingual speech benchmark` |
| retrieval route | `MMTEB multilingual text embedding benchmark`, `MTEB language-specific retrieval`, `multilingual embeddings low-resource` |
| post-training route | `TRL v1 GRPO DPO SFT`, `Open-R1 post training recipe`, `Unsloth GRPO QLoRA fine-tuning` |
| export and local serving | `Unsloth GGUF export`, `Ollama Modelfile chat template`, `vLLM LoRA serving` |
| governance | `CARE principles Indigenous data governance`, `Traditional Knowledge Labels`, `Data Statements NLP`, `Datasheets for datasets` |

### A practical source-intake rule

Every source that enters the guide should be tagged with one of these roles:

| Role | Meaning | Keep? |
|---|---|---|
| decision source | directly changes a route, gate, or checklist | yes |
| example source | shows a pattern worth copying or avoiding | yes |
| caution source | exposes a failure mode, limitation, or drift risk | yes |
| background source | helps readers understand context | yes, if concise |
| novelty source | interesting but does not change a decision | park or omit |
| brittle source | current workaround, issue, or post likely to age quickly | include only with date and scope |

### Adjacent fields worth borrowing from

Low-resource language model projects often improve by borrowing habits from neighboring domains.

| Adjacent field | Useful habit to borrow | Why it matters here |
|---|---|---|
| localization | locale, script, keyboard, pluralization, register, and user-interface checks | language support is not just model weights |
| digital humanities | provenance, transcription policy, post-OCR correction, archive rights | many useful sources are scanned, historical, or governed |
| speech technology | speaker balance, transcription normalization, WER/RTFx trade-offs | many low-resource languages are speech-rich and text-poor |
| information retrieval | corpus trust, source ranking, chunking, multilingual embeddings | RAG may be safer than fine-tuning when knowledge is missing |
| benchmark engineering | held-out sets, contamination checks, task cards, reproducibility | a small private benchmark can steer the whole project |
| community archiving | consent, access modes, correction paths, stewardship | public release is not always the right release |
| software release engineering | versioning, changelogs, regression tests, rollback paths | adapters, datasets, and exports drift over time |

## How to spend project capacity without losing focus

The useful way to spend space is to add decision support, not filler. Each additional section should help a reader do one of five things: choose a route, avoid a failure, inspect a source, document a claim, or hand work to another collaborator.

| Space use | Good expansion | Weak expansion |
|---|---|---|
| context | explain why a gate exists | repeating that the gate is important |
| examples | show concrete route decisions | generic encouragement |
| links | link to source and explain how to use it | link dump with no purpose |
| tables | compare routes, risks, timelines, and evidence | restating a paragraph in table form |
| templates | preserve decisions and uncertainty | fields no one will use |
| case shelves | show transferable patterns | treating projects as rankings |

### The preferred reading rhythm

A healthy project handbook should make each decision feel like this:

1. define the decision;
2. explain why it matters;
3. show a compact table;
4. link to credible sources;
5. give a copyable checklist or template;
6. state the failure mode if the reader skips the step.

### New-source triage checklist

Use this checklist before adopting any new HF article, paper, model, dataset, Space, or tool page as project evidence.

```yaml
new_source_triage:
  source_title: "<title>"
  source_url: "<url>"
  source_type: "<official-doc-blog-model-card-dataset-card-paper-space-github-issue-forum-post>"
  checked_date: "<yyyy-mm-dd>"
  project_decision_helped: "<route-data-eval-governance-training-export-release-other>"
  low_resource_relevance: "<direct-indirect-background>"
  evidence_level: "<docs-card-code-data-paper-demo-issue-anecdote>"
  volatility: "<low-medium-high>"
  should_enter_project_evidence: "<yes-no-park>"
  project_area: "<diagnosis-data-evaluation-governance-training-release-other>"
  note: "<why this helps the project decision>"
```

## Source-led project judgment

A low-resource language project benefits from current source scouting, but the scouting should not turn the guide into a news feed. The useful habit is to ask what a new paper, model card, dataset card, blog post, or tool page changes about project judgment.

| New source type | What it can improve | First question to ask | Useful reference pattern |
|---|---|---|---|
| model-family release | base-model shortlist, tokenizer choice, deployment path | does the model actually cover the target language/script/variety? | read card, files, tokenizer, chat template, eval notes |
| fine-tuning tutorial | training route and runtime expectation | is it a general recipe or a model-specific runtime note? | compare [TRL](https://huggingface.co/docs/trl/en/index), [PEFT](https://huggingface.co/docs/peft/en/index), and tool-specific docs |
| low-resource case study | bottleneck diagnosis | what gate did the project pass: corpus, validation, eval, governance, compute, or release? | treat as a case, not a universal recipe |
| benchmark / leaderboard | evaluation design | does the benchmark measure the task, language, script, and register you care about? | use [Lighteval](https://huggingface.co/docs/lighteval/en/index), [MTEB](https://huggingface.co/spaces/mteb/leaderboard), or task-specific evals as starting points |
| data-processing post | acquisition scale and filtering | does it preserve provenance, language identity, and rights metadata? | pair [Datasets](https://huggingface.co/docs/datasets/index) with [DataTrove](https://github.com/huggingface/datatrove) ideas |
| OCR / ASR article | non-web acquisition route | does it reduce transcription cost enough to justify review? | run a small native-reviewed pilot before scaling |
| governance framework | release mode and consent boundary | who has authority to approve reuse? | use [Local Contexts](https://localcontexts.org/), [CARE Principles](https://datascience.codata.org/articles/10.5334/dsj-2020-043), and dataset documentation templates |

The recurring pattern is simple: do not ask whether a source is exciting; ask which decision it improves.

### 2025-2026 source signals worth turning into project gates

| Signal | Practical interpretation | Where it belongs in the workflow |
|---|---|---|
| multilingual tokenization remains expensive for many languages | tokenizer cost can be a feasibility gate, not only an efficiency detail | language diagnosis, base-model choice, evaluation design |
| embedding benchmarks are becoming more multilingual | RAG quality should be evaluated by retrieval behavior, not only by generator fluency | diagnosis, acquisition, evaluation |
| TRL has a clearer post-training surface | SFT, DPO, reward modeling, RLOO, and GRPO can be discussed as lifecycle choices | fine-tuning lifecycle and templates |
| Unsloth rapidly publishes model-family notes | implementation can be cheaper and faster, but version-sensitive | fine-tuning, export, source intake |
| OCR and VLM pipelines are improving | printed, photographed, and archival text are becoming more practical acquisition sources | data acquisition and validation |
| synthetic data studies are maturing | synthetic data should be compared by strategy and downstream utility, not accepted wholesale | acquisition, evaluation, governance |
| data sovereignty and community authority are more visible | some language data requires relationship-first governance, not merely license checking | validation, governance, release mode |

### A practical source-scouting loop

Use this loop when reading new Hugging Face posts, Unsloth notes, papers, or model cards:

1. **Classify the source.** Is it a model, dataset, method, evaluation tool, tutorial, case study, or governance note?
2. **Identify the decision it affects.** Does it change diagnosis, acquisition, validation, fine-tuning, export, or release?
3. **Mark volatility.** A peer-reviewed concept is usually less volatile than a runtime tutorial or model-family support page.
4. **Extract one reader benefit.** Good additions help the reader decide, avoid a failure, or find a better link.
5. **Avoid copying hype.** If the source is exciting but does not change a practical gate, park it.
6. **Convert it into a table, checklist, or template.** Dense guides age better when source lessons are operationalized.

### Good additions and bad additions

| Addition | Good when | Bad when |
|---|---|---|
| a new model release | it changes candidate shortlist, tokenizer economics, or deployment constraints | it is only a popularity mention |
| a new Unsloth article | it clarifies VRAM, context, RL, export, or model-family risk | it is copied as a universal recipe |
| a new evaluation tool | it helps build reproducible native or multilingual evals | it replaces native review with automation |
| a new synthetic-data paper | it compares strategies and validation outcomes | it makes synthetic data sound like ground truth |
| a new governance article | it clarifies consent, authority, or release mode | it is used as a decorative ethics note |

### Reader-facing language for uncertainty

A public guide should be confident about process and cautious about claims. Use wording like:

| Better wording | Avoid |
|---|---|
| "This is a useful candidate route when the base model already reads the script." | "This will solve low-resource fine-tuning." |
| "Use this source as a signal for what to inspect." | "This source proves the best method." |
| "Treat synthetic data as review material until native validation says otherwise." | "Synthetic data replaces speakers." |
| "A model card claim is a hypothesis to verify on the target variety." | "The card says the language is supported, so it is supported." |
| "A private eval can be more valuable than a public leaderboard for a small language." | "All meaningful evaluation must be public." |

### Source-scouting card

```yaml
source_scouting_card:
  date_checked: "<yyyy-mm-dd>"
  source_title: "<title>"
  source_url: "<url>"
  source_type: "<model-card-dataset-card-blog-docs-paper-forum-issue-demo-other>"
  volatility: "<low-medium-high>"
  decision_helped: "<diagnosis-acquisition-validation-evaluation-governance-finetuning-export-release>"
  target_reader_benefit: "<what this helps the reader decide or avoid>"
  low_resource_relevance: "<direct-indirect-background-none>"
  language_or_script_relevance: "<language-script-variety-domain-or-not-applicable>"
  evidence_level: "<docs-card-code-data-paper-demo-anecdote>"
  reusable_as: "<table-checklist-template-case-note-link-shelf-warning>"
  should_add_to_public_guide: "<yes-no-park>"
  caveat: "<what not to overgeneralize>"
```

## Project operating model: separate the work streams

A strong low-resource language project needs three parallel tracks. Mixing them makes the work look busy but hard to trust.

| Track | Purpose | Good output | Bad substitute |
|---|---|---|---|
| discovery | learn what sources, models, tools, and risks exist | source shelf, candidate route map, risk ledger | long link list with no decisions |
| building | create data, prompts, adapters, retrieval indexes, or evals | reproducible runs and reviewed artifacts | one-off notebook success |
| release | explain scope, limits, rights, and correction path | model/dataset cards, governance note, eval report | "open model" label alone |

A new Hugging Face post, Unsloth article, or arXiv paper usually enters the **discovery** track first. It should move to **building** only after it improves a concrete experiment. It should affect **release** only after it changes what can be claimed safely.

### What to add when project capacity remains

If the project has planning capacity, add decision support in this order:

1. **decision tables** that show when to choose one route over another;
2. **failure examples** that prevent common misuse;
3. **source shelves** with links and short explanations;
4. **YAML templates** that preserve provenance and uncertainty;
5. **timeline tables** for workflows that unfold over days or weeks;
6. **mini-labs** that help readers run a small diagnostic before a large project;
7. **release-language examples** that keep public claims precise.

Do not add unsupported activity. The goal is decision density, not project bulk.

### The "smallest responsible project" principle

| Area | Smallest responsible version |
|---|---|
| language scope | one language, variety, script, and register statement |
| data | one audited source inventory and a reviewed sample |
| evaluation | one protected native micro-eval or regression set |
| training | one baseline and one documented adapter experiment |
| retrieval | one hand-checked top-k retrieval set |
| governance | one release-mode decision and correction path |
| documentation | one model or dataset card that states limits clearly |

This principle keeps the project credible even when the language has little data and the team has limited compute.

## Project operating model: gate the work streams

A strong low-resource language project needs three parallel tracks. Mixing them makes the work look busy but hard to trust.

| Track | Purpose | Good output | Bad substitute |
|---|---|---|---|
| discovery | learn what sources, models, tools, and risks exist | source shelf, candidate route map, risk ledger | long link list with no decisions |
| building | create data, prompts, adapters, retrieval indexes, or evals | reproducible runs and reviewed artifacts | one-off notebook success |
| release | explain scope, limits, rights, and correction path | model/dataset cards, governance note, eval report | "open model" label alone |

A new Hugging Face post, Unsloth article, or arXiv paper usually enters the **discovery** track first. It should move to **building** only after it improves a concrete experiment. It should affect **release** only after it changes what can be claimed safely.

## Operating handbook: choosing the next evidence layer

A low-resource language project becomes easier to manage when every activity is tied to the next decision it enables. Search, scraping, OCR, fine-tuning, benchmarking, and release documentation are not parallel chores. They are evidence layers. Each one should either reduce uncertainty, expose a blocker, or justify a narrower route.

The safest operating question is not “What can we train next?” It is:

> What evidence would change the project route?

| If the uncertain point is... | Build this evidence layer first | Good output artifact | Do not jump directly to... |
|---|---|---|---|
| Whether the base model can read the language | tokenizer + baseline prompt diagnosis | 50-prompt baseline sheet and token-cost table | SFT |
| Whether texts are really in the target language | LID + native sample audit | source inventory with observed language/script | corpus-scale cleaning |
| Whether documents are extractable | OCR/VLM-OCR pilot | page-level extraction error table | bulk PDF ingestion |
| Whether retrieval will help | embedding and RAG mini-eval | retrieval hit-rate table and answer-grounding sheet | full fine-tune |
| Whether reviewers agree | native review calibration | reviewer disagreement log | model comparison claims |
| Whether the data can be released | rights and governance review | release-mode decision card | public dataset upload |
| Whether post-training helped | pre/post regression eval | evaluation report with sample errors | model announcement |

### A practical route stack

A project can use this stack as a default route map:

| Layer | Question | Minimum viable evidence | When to move on |
|---|---|---|---|
| Language reality | What language, variety, script, and orthography are actually in scope? | language profile + script policy | reviewers can identify in-scope examples consistently |
| Digital readiness | Can users type, render, search, and normalize the language reliably? | font/input/Unicode/tokenizer checks | obvious platform blockers are documented |
| Source reality | What material exists and what rights attach to it? | source inventory + sample audit | enough trusted candidate material exists |
| Baseline reality | What does the base model already do? | baseline prompt sheet | failure modes are visible, not guessed |
| Evaluation reality | How will improvement be measured? | native micro-eval + rubric | held-out examples exist before training |
| Route selection | RAG, CPT, SFT, DPO/GRPO, OCR, ASR, or stop? | route decision card | the route has a pass/fail gate |
| Release reality | What can be shared safely? | dataset/model/release card | claims match evidence and permissions |

### Source search as project control

Current HF and research sources are useful only when they alter a decision. A search result belongs in the guide, project notes, or source inventory when it answers one of these questions:

| Source type | What it can decide | Example use |
|---|---|---|
| [Hugging Face model card documentation](https://huggingface.co/docs/hub/en/model-cards) | what release metadata readers expect | model card checklist |
| [Hugging Face dataset card documentation](https://huggingface.co/docs/hub/datasets-cards) | what users need to understand a dataset | dataset card checklist |
| [Evaluation Results on the Hub](https://huggingface.co/docs/hub/en/eval-results) | how structured benchmark results can be surfaced | public result reporting |
| [Lighteval](https://huggingface.co/docs/lighteval/index) | how to inspect sample-level model errors | private/custom evaluation workflow |
| [PEFT documentation](https://huggingface.co/docs/peft/en/index) | whether adapter training is a feasible route | LoRA/QLoRA decision |
| [TRL documentation](https://huggingface.co/docs/trl/index) | which post-training method matches the failure | SFT/DPO/GRPO route choice |
| [Datasets streaming](https://huggingface.co/docs/datasets/en/stream) | whether a large corpus can be inspected without full download | large-corpus triage |
| [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) | which embedding candidates deserve a local test | RAG shortlist |
| [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) | which speech models and eval practices matter | speech-first route |
| [Unsloth fine-tuning guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide) | what practical adapter route might fit limited hardware | implementation candidate |

### Decision-first reading pattern

For each new source, read in this order:

| Reading pass | Ask | Keep if... |
|---|---|---|
| 1. Artifact type | Is it a model, dataset, tool, benchmark, blog, paper, issue, or tutorial? | the type is clear |
| 2. Relevance | Which bottleneck does it address? | it maps to data, evaluation, training, deployment, or governance |
| 3. Evidence | Is the claim measured, documented, demonstrated, or speculative? | the evidence level is usable |
| 4. Transferability | Does it apply to this language/script/resource level? | assumptions are close enough or clearly bounded |
| 5. Action | What would a practitioner do differently? | it changes a checklist, template, experiment, or release claim |

### Public-safe project language

When publishing, avoid making the project sound larger or more certain than the evidence supports.

| Weak public claim | Better public claim |
|---|---|
| “We built a model for the language.” | “We trained an adapter for a defined task and script scope.” |
| “The model understands the language.” | “On this held-out native-reviewed evaluation, the model improved on these error classes.” |
| “The dataset is clean.” | “The dataset passed these source, LID, script, and sample-review checks.” |
| “Synthetic data solved scarcity.” | “Synthetic examples were used as candidate drafts and filtered by native review.” |
| “The release is open.” | “The release includes these components; these other components are gated, private, or recipe-only.” |

### Short operating rule

A strong low-resource language project is not the one that trains earliest. It is the one that can explain why it trained, why it stopped, why it released, and what evidence would change its next route.

## When early fine-tuning makes the model worse

A low-resource project can fail in a way that looks paradoxical: the base model already produces short target-language answers, but a small fine-tune makes it less fluent, more mixed-language, more repetitive, or more English-like. Treat that as a useful diagnostic signal, not as proof that the project is impossible.

The first question is not "Which trainer should I use next?" The first question is: **which capability did the adapter actually change?** A small SFT or QLoRA run can improve one narrow behavior while damaging another. For example, it may improve short factual answer shape while weakening long-form fluency, script consistency, politeness conventions, or resistance to related-language drift.

| What changed after training? | What it often means | Smallest useful check | Better next move |
|---|---|---|---|
| Short answers improved but long answers still collapse | The dataset mostly taught extraction or answer shape | Compare 10 fixed long-answer prompts before and after training | Add reviewed long-form answers, summaries, rewrites, and explanations |
| Target language got worse | Data noise, wrong template, too high learning rate, or base capability erosion | Compare base vs adapter on 20 fixed prompts | Stop scaling; inspect data and rendered prompts |
| Output drifts into a related language | Source contamination, synthetic teacher drift, tokenizer/script weakness | Add contrast prompts in the target and related language | Separate language labels, script labels, and reviewer checks |
| Model copies Wikipedia phrasing | Source style is too narrow | Ask for dialogue, explanation, and rewriting tasks | Mix encyclopedic, conversational, instructional, and correction examples |
| Model answers in the right language but wrong style | Task format improved, sociolinguistic fit did not | Ask native reviewers for naturalness notes, not only correctness | Add style-targeted examples and reviewer corrections |
| Merged/exported model behaves differently | Merge, quantization, chat template, or serving mismatch | Compare base, adapter, merged, and exported outputs | Add an export regression gate before release |

This is why the safest early path is often: **freeze the baseline, build a tiny private evaluation set, inspect training examples, then train small**. Hugging Face's [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer) supports standard, prompt-completion, and conversational data formats, which is useful only if the examples and rendered prompts are actually teaching the behavior you want. The [Transformers chat template guide](https://huggingface.co/docs/transformers/en/chat_templating) is worth reading before a chat-model SFT run because a formatting mismatch can look like poor model quality.

A good project log records both success and damage. Write down what improved, what regressed, and what stayed unchanged. In low-resource work, a run that fails cleanly can still save weeks if it tells you that the bottleneck is not the optimizer but the data, script policy, reviewer loop, or evaluation design.

### A resource-constrained route that still stays rigorous

When compute, internet, and data are limited, reduce the project shape rather than reducing the quality gates.

| Stage | Minimal version | Stronger version | Do not skip |
|---|---|---|---|
| Source sampling | 50-100 source passages | 500-1,000 passages across topics and registers | Source inventory |
| Native review | 20-30 examples | 100+ examples with error taxonomy | Reviewer notes |
| Baseline | 20 fixed prompts | 50-100 private eval items | Base-model record |
| First training run | Small QLoRA/SFT run | Multiple seeds or small ablations | Rendered prompt inspection |
| Regression | Base vs adapter | Base vs adapter vs merged vs exported | Long-form and script checks |
| Release | Recipe-only or gated | Model + data cards + eval report | Honest claim wording |

Use QLoRA-style training as a resource-management technique, not as a substitute for data and evaluation. The [QLoRA paper](https://arxiv.org/abs/2305.14314) is important because it made low-memory adapter training practical, but it did not remove the need for held-out evaluation, native review, or source-quality control.

## A compact path from first evidence to a defensible release

A low-resource language project usually becomes fragile when it tries to act like a large-resource project too early. The safer path is not slower because it avoids long training runs that only reveal later that the data, tokenizer, review loop, or evaluation set was not ready.

| Project state | Most useful next action | Evidence to save | Trap to avoid |
|---|---|---|---|
| The model can answer short prompts in the language | Build a 30-100 item private evaluation set before training | baseline outputs, target-language notes, related-language drift notes | assuming that short answers prove long-form fluency |
| Wikipedia or web text is the main source | Audit 50-100 passages before generating training pairs | source card, topic mix, script mix, rights notes | treating found text as already-training-ready |
| Synthetic data is tempting | Generate a small candidate batch and review it before scaling | prompt version, teacher model, reviewer notes | treating synthetic text as ground truth |
| LoRA or QLoRA is the first feasible training route | Run the smallest adapter experiment with fixed regression prompts | run card, rendered prompts, adapter outputs | interpreting a cheaper method as a safer method |
| The adapter improves one task but worsens language quality | Stop and classify the damage before adding data | base-vs-adapter examples, error taxonomy | scaling a damaged route because one metric improved |
| A public release is being considered | Write the release claim before publishing the artifact | model card draft, dataset card draft, limitations | claiming language support broader than the review evidence |

The workflow is most useful when treated as an evidence ladder rather than a recipe. Each stage should leave a small artifact behind: a source inventory, a tokenizer note, a baseline comparison, a reviewed sample, an evaluation split, a run card, or a release decision. If a later stage fails, those artifacts make the failure diagnosable instead of mysterious.

### A practical capacity budget

When time, hardware, or reviewer availability is limited, spend capacity where it reduces uncertainty fastest.

| Capacity item | Spend first on | Spend later on |
|---|---|---|
| Native speaker time | reviewing a small, representative sample and evaluation set | reviewing a large training corpus line by line |
| GPU time | baseline runs and one small adapter run | repeated large runs with changing data and no fixed eval |
| Search time | source quality and rights checks | collecting every possible adjacent model or article |
| Prompting time | synthetic-data prompts that are easy to audit | huge synthetic batches without review |
| Documentation time | source cards, dataset card, model card limits | polished claims before the evidence is stable |

Use the route table in this file as an operating rhythm: diagnose, collect, validate, train, compare, document. The point is not to slow the project down. The point is to prevent the first successful-looking run from becoming the basis for an unsupported release.

## Appendix A: Minimal glossary

| Term | Meaning |
|---|---|
| SFT | supervised fine-tuning; training on examples of desired behavior |
| CPT | continued pretraining; further language-model training on raw text/domain data |
| DPO | direct preference optimization; preference tuning using chosen/rejected pairs |
| RAG | retrieval-augmented generation; using retrieved documents as context |
| PEFT | parameter-efficient fine-tuning; training small adapters instead of all weights |
| LoRA | low-rank adapter method used in PEFT |
| QLoRA | LoRA with quantized base model, often used to reduce memory |
| LID | language identification |
| OCR | optical character recognition |
| ASR | automatic speech recognition |
| Locale | language plus regional/script conventions such as dates, sorting, names, and numbers |
| Orthography | writing convention for a language |
| Tokenizer fertility | how many tokens are needed for a word or character sequence |
| Native micro-eval | small native-reviewed evaluation set, often 50–300 examples |
| Data statement | document describing linguistic/community provenance of data |
| Dataset card | public dataset documentation, often a README |
| Model card | public model documentation, often a README |

---

## Appendix B: A compact decision tree

```text
Do you have a target language/script/variety?
  No  -> define scope first.
  Yes -> can speakers read and type the text?
          No  -> digital readiness work first.
          Yes -> do you have a native-reviewed evaluation set?
                  No  -> build evaluation first.
                  Yes -> do you have trusted data?
                          No  -> source inventory / RAG / OCR / speech route.
                          Yes -> does a current model already handle the language?
                                  No  -> consider CPT or speech/data work.
                                  Partly -> consider tokenizer-fixed SFT.
                                  Mostly -> consider RAG, SFT, or DPO depending on bottleneck.
```

---

## Appendix C: A compact project archetype table

| If the project looks like this | Treat it as |
|---|---|
| “We have almost no text, but many speakers” | speech/community data project |
| “We have PDFs and books” | OCR/archive project |
| “We have web text, but it may be mixed with another language” | corpus cleaning/LID project |
| “The model knows facts poorly but can answer in the language” | RAG project |
| “The model reads the language but ignores instruction format” | SFT project |
| “The model barely reads the language” | CPT/data project |
| “The output is understandable but unnatural” | native review/DPO project |
| “We want to release an adapter” | documentation/reproducibility project |
| “The material is culturally sensitive” | governance/access-control project |

---

## Appendix D: More stop signs

| Stop sign | What to do instead |
|---|---|
| The target language name maps to several varieties | define variety and region before training |
| The language has multiple scripts but the dataset mixes them silently | create script-specific labels and evaluation |
| Reviewers disagree on what is acceptable | record disagreement; do not collapse it into one score |
| The web corpus is mostly boilerplate | sample and filter before scaling |
| The corpus is mostly religious/legal/admin text | document domain skew |
| Synthetic examples are all stylistically similar | diversify prompts and teachers; review naturalness |
| The model preserves meaning but changes script | add script fidelity eval before training more |
| The model answers in a related language | add near-language contrast tests |
| The model only works on examples derived from a grammar/manual | test on native-authored examples |
| The evaluation set was seen during prompt iteration | rebuild or split evaluation |
| The model improves automatic score but reviewers dislike it | trust reviewer analysis over automatic score |
| The release has no correction path | add contact and maintenance policy |

---

## Appendix E: Source quality checklist

Before using a source, ask:

| Question | Good sign | Warning sign |
|---|---|---|
| Who created it? | identifiable institution/community/author | unknown scrape |
| What language label is used? | specific script/variety metadata | broad or ambiguous label |
| What is the license? | explicit license | no license or unclear redistribution |
| Is it native-authored? | yes, or clearly translated | machine-translated without disclosure |
| Is it domain-balanced? | multiple genres | one narrow domain |
| Is it current? | date known | mixed historical and modern text |
| Can it be reviewed? | speakers can read and correct | inaccessible script/font/input |
| Can it be released? | public rights clear | community/sensitive restrictions |
| Does it overlap eval? | checked | unknown |

---

## Appendix F: What to avoid in public claims

Avoid claims like:

- “supports \<language\>” with no script/variety/evaluation note;
- “native-level” without native evaluation;
- “trained on community data” without permission details;
- “open” when only weights are public;
- “safe” when sensitive content was not reviewed;
- “low-resource benchmark” when examples are synthetic-only;
- “improved” when only training loss improved;
- “multilingual” when performance is shown only in high-resource languages;
- “validated” when only an LLM judge was used.

Prefer claims like:

- “evaluated on 120 native-reviewed examples in \<script\>”;
- “intended for draft assistance, not authoritative translation”;
- “trained with synthetic data reviewed by bilingual speakers”;
- “known to drift into \<related language\> on long answers”;
- “adapter for \<base model\>; requires the original tokenizer and chat template”;
- “dataset recipe released; raw text not redistributed due to rights constraints.”

---

## Appendix G: FAQ for project starters

### Should we start by fine-tuning a small model?

Only if the bottleneck is task behavior and the project already has validated examples plus a held-out evaluation set. If the bottleneck is missing knowledge, try retrieval. If the bottleneck is weak language ability, diagnose corpus/tokenizer/base model first. If the bottleneck is no evaluation, build evaluation first.

### Is synthetic data acceptable?

Yes, but only as candidate material until reviewed. It is often necessary, but it should be generated in small batches, error-audited, marked as synthetic, and kept separate from evaluation.

### Is one native speaker enough?

One reviewer is much better than none, but reviewer profile and uncertainty should be documented. For variety-sensitive or governance-sensitive work, one reviewer may not represent all target users.

### Should we add new tokenizer tokens?

Not first. Compare base models and tokenizers, measure fragmentation, and run baselines. Adding tokens affects embeddings, compatibility, export, and reproducibility.

### Is a private evaluation set okay?

Yes. For low-resource languages, private or gated evaluation can be useful to reduce contamination, protect sensitive examples, or respect community constraints. Document its scope even if examples are not public.

### Can a dataset be useful if it cannot be released?

Yes. A dataset can be useful internally or for evaluation, but public claims and release mode must be honest. A recipe-only release may be better than an unsafe raw-data release.

### Is a RAG system less “real” than a fine-tuned model?

No. If the problem is missing local facts or trusted documents, RAG may be the safer and more maintainable route. Fine-tuning is not inherently more legitimate.

### What if all routes look blocked?

Then the project may be a diagnostic, source-map, reviewer-infrastructure, keyboard/input, OCR, or governance project. Those are valid contributions.

---

## Appendix H: Quick triage cards

### Training readiness card

````yaml
training_readiness:
  target_language_script_variety_defined: <yes-or-no>
  native_eval_available: <yes-or-no>
  training_data_validated: <yes-or-no>
  tokenizer_diagnosis_done: <yes-or-no>
  baseline_eval_done: <yes-or-no>
  chat_template_checked: <yes-or-no>
  data_rights_clear_enough: <yes-or-no>
  decision: <train-or-wait>
````

### Data readiness card

````yaml
data_readiness:
  sources_traceable: <yes-or-no>
  source_sample_reviewed: <yes-or-no>
  language_id_checked: <yes-or-no>
  script_policy_applied: <yes-or-no>
  duplicates_checked: <yes-or-no>
  synthetic_marked: <yes-or-no>
  rights_or_release_mode_recorded: <yes-or-no>
  decision: <use-filter-review-more-reject>
````

### Evaluation readiness card

````yaml
evaluation_readiness:
  heldout_examples: <number>
  native_reviewed: <yes-or-no>
  task_types:
    - <task>
  scripts_covered:
    - <script>
  near_language_contrast_included: <yes-or-no>
  seen_during_training_or_prompting: <yes-no-unknown>
  release_status: <public-private-gated>
  decision: <ready-needs-more-work>
````

### Release readiness card

````yaml
release_readiness:
  artifact_type: <dataset-model-adapter-eval-rag-report>
  documentation_complete: <yes-or-no>
  validation_summary_included: <yes-or-no>
  evaluation_summary_included: <yes-or-no>
  known_failures_included: <yes-or-no>
  license_or_release_mode_clear: <yes-or-no>
  correction_or_removal_contact: <contact>
  decision: <release-hold-do-not-release>
````

---

## Appendix I: More reading prompts

Use these prompts when reading papers, model cards, dataset cards, or project pages.

| Prompt | Why it helps |
|---|---|
| What was the actual bottleneck? | avoids copying surface method |
| What data was unavailable? | reveals hidden constraints |
| Who reviewed the language? | checks validation strength |
| What was held out? | checks evaluation quality |
| What scripts and varieties were covered? | prevents overgeneralization |
| What artifacts were released? | checks reproducibility |
| What was not released? | checks openness limits |
| What would fail in a smaller project? | prevents overcopying large-scale recipes |
| What would still work with 100 examples? | finds small-project lessons |
| What did the project refuse to claim? | honest limitations are useful |

---

## Appendix J: Release-note sentence bank

These sentence patterns can keep public claims narrow.

```markdown
This artifact targets <language> in <script> for <task>.
```

```markdown
The evaluation set contains <number> examples reviewed by <reviewer-profile>.
```

```markdown
The model is known to fail on <failure-mode>.
```

```markdown
Synthetic data was used for <purpose> and reviewed by <reviewer-profile>.
```

```markdown
The raw source data is not redistributed because <reason>.
```

```markdown
This release is intended for <use> and is not intended for <out-of-scope-use>.
```

```markdown
The adapter requires <base-model>, <tokenizer>, and <chat-template>.
```

```markdown
Evaluation after export was performed on <runtime-or-format>.
```

```markdown
Corrections or removal requests can be sent to <contact>.
```

---

## Appendix K: Starter anti-pattern checklist

Before continuing, check whether the project has fallen into any of these patterns.

| Anti-pattern | Better move |
|---|---|
| training before evaluation | build native micro-eval |
| dataset before source inventory | write source cards |
| synthetic scale before review | audit small batches |
| language name without variety/script | define scope |
| model card without known failures | add limitations |
| adapter without base model | add dependency record |
| RAG without document trust | audit sources |
| DPO without reviewer reasons | collect reasoned preferences |
| benchmark used as training data | separate evaluation |
| “open” with weights only | document lifecycle components |

---

## Short summary

- Low-resource language fine-tuning is not primarily a training-script problem.
- Start by identifying the bottleneck: language scope, script, digital readiness, data, validation, evaluation, governance, or training.
- Do not train before you have a target language/script/variety and a small independent evaluation set.
- Native validation is central.
- Synthetic data is useful only when audited and kept separate from evaluation.
- RAG fixes missing context, not weak language ability.
- Tokenizer changes are advanced; diagnose first.
- LoRA/QLoRA adapters are useful first PoC tools, but an adapter is not a complete model.
- Open weights are useful, but not enough; release data provenance, validation, evaluation, limitations, and contact paths.
