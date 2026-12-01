# Case Studies and Resource Shelves for Low-Resource Language Model Projects

Case studies are not leaderboards. They are maps of possible project shapes.

A low-resource language project may look like a multilingual instruction-data effort, a single-language fine-tuning project, a regional data hub, a community-led translation project, a speech collection effort, a benchmark-first project, an open-recipe post-training project, or a governance and documentation project. No single case should be treated as the universal recipe.

The goal of this guide is to help you ask:

- What kind of work did this project actually do?
- What bottleneck did it solve?
- Which part is reusable?
- Which part depends on scale, funding, community context, or unavailable data?
- What should a smaller project copy, adapt, or avoid?

The central warning is:

> Do not copy a model. Copy the diagnosis that made the model possible.

---

## How to read these cases

Read each case through the same project gates.

| Reading lens | Question |
|---|---|
| Language scope | Which language, variety, script, or region is targeted? |
| Data route | Where did the data come from? |
| Validation | Who reviewed the data or outputs? |
| Evaluation | What benchmark or held-out set was used? |
| Governance | What permissions, community relationships, or release constraints matter? |
| Tooling | Which public tools, code, datasets, or recipes were released? |
| Reproducibility | Can another group repeat the method? |
| Transferability | What can a much smaller project borrow? |

This guide intentionally mixes large research efforts and small practical examples. The point is not equal scale. The point is learning the project pattern.

---

## Case archetype table

| Archetype | What it teaches | Representative cases |
|---|---|---|
| Multilingual instruction data | fluent-speaker annotation, templated scaling, multilingual evaluation | Aya |
| Multi-script single-language SFT | script policy, synthetic data, community validation, benchmark creation | Konkani |
| Regional data infrastructure | large-scale corpus construction, cleaning pipelines, language-family coverage | IndicLLMSuite, SEACrowd |
| Community-led NLP | participatory research, local expertise, decentralized contribution | Masakhane |
| Compact SLM for underrepresented languages | small model route, targeted evaluation, resource constraints | InkubaLM, SabiYarn |
| Speech-first route | crowdsourced speech, validation, ASR, transcription policy | Common Voice, FLEURS, MMS |
| Indigenous / endangered language route | governance, community authority, education tasks, data sensitivity | AmericasNLP, CARE, TK Labels |
| Open recipe / reproducibility | release of data, code, recipes, evaluation, decontamination | Tülu 3, Open R1, OLMo, LLM360 |
| Tooling route | practical implementation, adapters, evaluation, release docs | TRL, PEFT, Unsloth, LightEval, Open Instruct |

---

## Shelf 1: Aya and multilingual instruction data

### Why this case matters — Aya and multilingual instruction data

[Aya Dataset](https://aclanthology.org/2024.acl-long.620/) is one of the strongest public cases for multilingual instruction-data creation. It built a human-curated instruction-following dataset spanning 65 languages, working with fluent speakers to collect natural instructions and completions. It also created a much larger multilingual collection through templating and augmentation across 114 languages.

For low-resource language projects, Aya is useful because it separates several layers that are often collapsed:

- human-authored or human-curated examples;
- multilingual collection infrastructure;
- templated expansion;
- evaluation suite;
- participatory research;
- model training.

A smaller project cannot reproduce Aya’s scale, but it can copy the discipline:

1. Start with fluent-speaker examples where possible.
2. Document annotation and review context.
3. Treat templated or synthetic expansion as a second layer.
4. Keep evaluation separate from training.
5. Track language and task coverage explicitly.

### What to borrow — Aya and multilingual instruction data

| Aya pattern | Small-project adaptation |
|---|---|
| fluent-speaker data collection | recruit even 1–3 reviewers and record reviewer profile |
| multilingual instruction taxonomy | classify tasks before generating examples |
| templated scaling | generate only after seed examples are reviewed |
| evaluation suite | build a small native micro-eval |
| participatory research | treat speakers as collaborators, not just validators |

### What not to overcopy

| Overcopy risk | Why |
|---|---|
| assuming template expansion is enough | low-resource languages may need native review for every style shift |
| scaling before error taxonomy | synthetic errors become dataset style |
| using English-centric instruction categories blindly | local tasks may differ |
| treating language count as quality | depth per language matters |

### Useful links — Aya and multilingual instruction data

- [Aya Dataset ACL paper](https://aclanthology.org/2024.acl-long.620/)
- [Aya Dataset arXiv](https://arxiv.org/abs/2402.06619)
- [Aya Collection on Hugging Face](https://huggingface.co/datasets/CohereForAI/aya_collection)
- [Aya Dataset on Hugging Face](https://huggingface.co/datasets/CohereForAI/aya_dataset)
- [Aya Expanse blog](https://huggingface.co/blog/aya-expanse)
- [Tiny Aya Global](https://huggingface.co/CohereLabs/tiny-aya-global)

---

## Shelf 2: Konkani and multi-script single-language fine-tuning

### Why this case matters — Konkani and multi-script single-language fine-tuning

The Konkani LLM project is useful because it resembles the kind of project many practitioners actually face: one underrepresented language, scarce instruction data, multiple scripts, related-language effects, synthetic data, and the need for evaluation that respects script diversity.

The project describes a low-resource context compounded by script diversity across Devanagari, Romi, and Kannada orthographies, introduces a synthetic instruction-tuning dataset, evaluates open-weight and proprietary baselines, fine-tunes models, and works toward a multi-script benchmark.

That makes it a strong case for:

- multi-script policy;
- synthetic SFT data;
- baseline comparison;
- community-visible release;
- benchmark creation;
- practical Hugging Face ecosystem use.

### What to borrow — Konkani and multi-script single-language fine-tuning

| Konkani pattern | Small-project adaptation |
|---|---|
| script-aware framing | define which scripts are in scope |
| synthetic instruction data | generate only with review and error tracking |
| baseline comparison | test open and closed models before training |
| multi-script benchmark | evaluate by script, not just overall |
| public demo/models/datasets | release artifacts with clear scope and limits |

### Key lesson

Partial understanding by a powerful teacher model can be useful, but it is not validation. A teacher model may infer a low-resource language through related languages or scripts, but it can also drift into those related languages. Community review and script-specific evaluation are the safeguards.

### Useful links — Konkani and multi-script single-language fine-tuning

- [Konkani LLM blog](https://huggingface.co/blog/Reubencf/konkani-llm)
- [Konkani LLM arXiv](https://arxiv.org/abs/2603.23529)
- [Konkani Hugging Face organization](https://huggingface.co/konkani)
- [Hugging Face forum discussion: Fine-Tuning an SLM for a Low-Resource Language](https://discuss.huggingface.co/t/fine-tuning-an-slm-for-a-low-resource-language/176467)

---

## Shelf 3: IndicLLMSuite, AI4Bharat, and Indic data infrastructure

### Why this case matters — IndicLLMSuite, AI4Bharat, and Indic data infrastructure

[IndicLLMSuite](https://aclanthology.org/2024.acl-long.843/) is useful because it treats Indian-language LLM work as a data infrastructure problem. The project covers 22 Indic languages and includes large-scale pretraining data, instruction-response data, toxicity alignment data, and a data-cleaning/filtering/deduplication pipeline.

This is not just “fine-tune a model.” It is a blueprint for:

- crawling;
- cleaning;
- flagging;
- deduplication;
- PDF/video/web processing;
- translating and transliterating datasets;
- grounded conversation generation;
- toxicity alignment;
- permissive release of tools and artifacts.

### What to borrow — IndicLLMSuite, AI4Bharat, and Indic data infrastructure

| IndicLLMSuite pattern | Small-project adaptation |
|---|---|
| data pipeline first | write a pipeline before training |
| source diversity | combine web, PDFs, videos, existing datasets |
| flagging and deduplication | track quality and duplicates |
| instruction data mixture | separate human, translated, synthetic, grounded examples |
| toxicity alignment | include safety prompts and culturally relevant categories |
| open code/tools | release reproducible scripts where possible |

### Related resources

AI4Bharat is useful as a broader ecosystem reference for Indian-language datasets, tools, and models. Sarvam and Bhashini are useful as examples of applied multilingual language infrastructure, though their release styles and project goals differ from academic open-data projects.

### Useful links — IndicLLMSuite, AI4Bharat, and Indic data infrastructure

- [IndicLLMSuite ACL paper](https://aclanthology.org/2024.acl-long.843/)
- [IndicLLMSuite arXiv](https://arxiv.org/abs/2403.06350)
- [IndicLLMSuite GitHub](https://github.com/AI4Bharat/IndicLLMSuite)
- [AI4Bharat](https://ai4bharat.iitm.ac.in/)
- [Sarvam-M blog](https://www.sarvam.ai/blogs/sarvam-m)
- [Bhashini](https://bhashini.gov.in/)

---

## Shelf 4: SEACrowd and Southeast Asian resource hubs

### Why this case matters — SEACrowd and Southeast Asian resource hubs

SEACrowd is a regional, community-driven data hub and benchmark suite for Southeast Asian languages. It is useful because it frames low-resource language work as infrastructure for a region, not only as individual model training.

The SEACrowd project emphasizes datasets, benchmarks, multimodal resources, indigenous and non-indigenous languages, and community coordination. Its benchmark work covers many tasks and languages, showing that a regional resource hub can support multiple downstream projects.

### What to borrow — SEACrowd and Southeast Asian resource hubs

| SEACrowd pattern | Small-project adaptation |
|---|---|
| regional resource map | build a source inventory before model work |
| dataset loader standardization | standardize input/output formats |
| benchmark suite | create small comparable evaluations |
| multimodal view | include speech/image/text where relevant |
| community coordination | recruit regional researchers and speakers |
| task diversity | avoid one-task-only conclusions |

### Why it matters for small projects

A single-language project can still benefit from a regional framing. Neighboring languages may share scripts, contact languages, corpora, tool gaps, or evaluation problems. Regional hubs also make it easier to identify related-language contamination.

### Useful links — SEACrowd and Southeast Asian resource hubs

- [SEACrowd project site](https://seacrowd.org/)
- [SEACrowd GitHub](https://github.com/SEACrowd)
- [SEACrowd EMNLP paper](https://aclanthology.org/2024.emnlp-main.296/)
- [SEACrowd arXiv](https://arxiv.org/abs/2406.10118)

---

## Shelf 5: Masakhane and community-led NLP

### Why this case matters — Masakhane and community-led NLP

Masakhane is one of the most important cases for community-led NLP in African languages. Its participatory research framing argues that low-resourcedness cannot be solved by outside researchers alone; the necessary agents include speakers, translators, researchers, annotators, technologists, and communities.

For low-resource language model work, the key lesson is:

> Community is infrastructure.

A project may lack data, but it may also lack a review network, a translation network, a benchmark network, or a governance relationship. Community-led work can create those missing layers.

### What to borrow — Masakhane and community-led NLP

| Masakhane pattern | Small-project adaptation |
|---|---|
| participatory research | involve speakers early |
| distributed contribution | allow small contributions from many people |
| local expertise | treat reviewers as domain experts |
| MT-first route | translation may be the first useful task |
| shared publications/resources | document process and lessons |

### What to avoid

| Risk | Why |
|---|---|
| extracting data without collaboration | reproduces resource imbalance |
| treating speakers only as annotators | misses project design expertise |
| ignoring local research networks | duplicates effort |
| assuming one community represents all varieties | hides internal diversity |

### Useful links — Masakhane and community-led NLP

- [Masakhane](https://www.masakhane.io/)
- [Masakhane publications](https://www.masakhane.io/publications)
- [Participatory Research for Low-resourced Machine Translation](https://aclanthology.org/2020.findings-emnlp.195/)

---

## Shelf 6: African compact SLMs and targeted models

### Why this shelf matters — African compact SLMs and targeted models

Compact models are important because many low-resource language projects cannot assume large GPU clusters, proprietary APIs, or heavy deployment infrastructure. Small models can be trained, shared, evaluated, and deployed more easily.

This shelf is not a claim that small models are always enough. It shows that targeted small-model work can be a serious route when paired with careful data and evaluation.

### InkubaLM

InkubaLM is a 0.4B-parameter small language model for five African languages: isiZulu, Yoruba, Hausa, Swahili, and isiXhosa. The model card notes that evaluation is limited to selected tasks such as sentiment analysis, machine translation, AfriMMLU, and AfriXNLI, and that it cannot cover all possible scenarios. This is a useful model-card example because it states limitations rather than overclaiming.

What to borrow:

- compact model route;
- language-specific evaluation;
- public model card limitations;
- locally relevant model framing;
- resource-efficient deployment mindset.

Useful links:

- [InkubaLM model card](https://huggingface.co/lelapa/InkubaLM-0.4B)
- [InkubaLM paper](https://arxiv.org/abs/2408.17024)
- [Lelapa AI InkubaLM blog](https://lelapa.ai/blog/inkubalm-small-language-model)

### SabiYarn

SabiYarn is a 125M-parameter decoder-only model for Nigerian languages. The paper emphasizes carefully curated task-specific datasets and a multitask setup. It is useful because it illustrates that small models can be relevant when the target tasks, languages, and datasets are carefully scoped.

What to borrow:

- task-specific curation;
- compact model framing;
- multitask pretraining/evaluation;
- regional language focus.

Useful links:

- [SabiYarn ACL Anthology page](https://aclanthology.org/2025.africanlp-1.14/)
- [SabiYarn PDF](https://aclanthology.org/2025.africanlp-1.14.pdf)

### African LLM landscape reviews

Reviews of African-language LLM coverage are useful for understanding broader gaps: script undercoverage, tokenization bias, evaluation scarcity, unsupported languages, and lack of public datasets. They should be used as landscape maps, not as substitutes for language-specific diagnosis.

Useful links:

- [The State of Large Language Models for African Languages](https://arxiv.org/abs/2506.02280)

---

## Shelf 7: Indigenous, endangered, and community-governed language work

### Why this shelf matters — Indigenous, endangered, and community-governed language work

Some low-resource language projects are not merely data-scarce. They are governance-sensitive. Materials may be sacred, restricted, personal, community-held, or tied to histories of extraction.

In these contexts, “open data” is not automatically the goal.

### AmericasNLP and Indigenous-language tasks

AmericasNLP shared tasks and proceedings are useful because they collect work on Indigenous languages of the Americas and show practical NLP tasks such as machine translation, education tools, and language technology for underrepresented languages.

What to borrow:

- task-specific framing;
- benchmark-first work;
- small-data evaluation;
- collaboration with language experts;
- caution around generalization.

Useful links:

- [AmericasNLP proceedings](https://aclanthology.org/venues/americasnlp/)
- [LowResNLP proceedings](https://aclanthology.org/venues/lowresnlp/)

### CARE Principles — Indigenous, endangered, and community-governed language work

The CARE Principles for Indigenous Data Governance emphasize collective benefit, authority to control, responsibility, and ethics. They are useful when language data is tied to Indigenous communities, community-held knowledge, or culturally sensitive material.

Useful link:

- [CARE Principles](https://datascience.codata.org/articles/10.5334/dsj-2020-043/)

### Traditional Knowledge Labels — Indigenous, endangered, and community-governed language work

Traditional Knowledge Labels from Local Contexts allow Indigenous communities and local organizations to express local and specific conditions for sharing, research, and future use of knowledge and data.

Useful links:

- [Traditional Knowledge Labels](https://localcontexts.org/labels/traditional-knowledge-labels/)
- [Local Contexts Labels](https://localcontexts.org/labels/about-the-labels/)

### What to borrow — Indigenous, endangered, and community-governed language work

| Pattern | Small-project adaptation |
|---|---|
| authority before release | identify who can permit use |
| non-public release modes | consider gated, private, or recipe-only release |
| community-defined conditions | document restrictions and protocols |
| benefit-sharing | ask who benefits |
| correction/removal path | include contact and maintenance plan |

---

## Shelf 8: Speech-first cases

### Why this shelf matters — Speech-first cases

Some languages are speech-rich but text-poor. In that case, text fine-tuning may not be the first useful route. Speech collection, transcription, ASR, and oral-data governance may come first.

### Common Voice

Common Voice is a massively multilingual transcribed speech corpus and crowdsourced collection platform. The Common Voice paper describes crowdsourced collection and validation and positions the corpus for speech recognition and related tasks.

What to borrow:

- community collection workflows;
- validation workflow;
- public speech dataset framing;
- importance of contributor participation.

Useful links:

- [Common Voice platform and dataset](https://www.mozillafoundation.org/en/common-voice/platform-and-dataset/)
- [Common Voice paper](https://arxiv.org/abs/1912.06670)
- [Common Voice GitHub](https://github.com/common-voice/common-voice)

### FLEURS

FLEURS is a multilingual speech benchmark based on FLORES-101 translations, covering 102 languages. It supports ASR, speech language identification, translation, and retrieval tasks. It is useful as a benchmark and coverage check, not as a replacement for local speech data.

Useful link:

- [FLEURS paper](https://arxiv.org/abs/2205.12446)

### MMS

Meta’s Massively Multilingual Speech work is useful as a broad speech baseline for many languages. It can help test whether speech recognition is already possible, but outputs must still be validated on the target community’s speech.

Useful link:

- [MMS paper](https://arxiv.org/abs/2305.13516)

### Speech-first checklist

```yaml
speech_case_reading:
  target_language: <language-name>
  speech_source: <common-voice-fleurs-mms-local-collection>
  transcription_policy: <orthographic-phonetic-normalized>
  consent_status: <clear-unclear-restricted>
  speaker_variety_coverage: <notes>
  native_validation: <yes-or-no>
  likely_route: <asr-transcription-rag-text-sft>
```

---

## Shelf 9: Open recipe and reproducibility projects

### Why this shelf matters — Open recipe and reproducibility projects

Open recipe projects are not necessarily low-resource language projects, but they show what good release practice can look like: model weights, data mixtures, training code, recipes, evaluation, decontamination, reports, and intermediate artifacts.

Low-resource projects should learn from these projects because “open weights” alone do not make an artifact reproducible or safe to reuse.

### Tülu 3 as a public post-training recipe

Tülu 3 is useful as a public post-training recipe. It releases models along with data, code, training recipes, evaluation methods, and a detailed report. The paper includes SFT, DPO, RLVR, evaluation design, and decontamination work.

What to borrow:

- staged post-training recipe;
- data mixture documentation;
- evaluation and unseen benchmarks;
- decontamination;
- full training report;
- failure analysis.

Useful links:

- [Tülu 3 Ai2 page](https://allenai.org/tulu)
- [Tülu 3 arXiv](https://arxiv.org/abs/2411.15124)
- [Open Instruct GitHub](https://github.com/allenai/open-instruct)

### Open R1 as a reasoning reproducibility case

Open R1 is useful as a reproducibility and reasoning-model case. It is not a low-resource language case, but it is valuable as an example of trying to reproduce and document an open reasoning pipeline with public datasets, models, and code.

What to borrow:

- release the code and training recipe;
- release datasets or dataset processing where possible;
- treat reproducibility as an artifact;
- document what is known and unknown.

Useful links:

- [Open R1 Hugging Face organization](https://huggingface.co/open-r1)
- [Open R1 blog](https://huggingface.co/blog/open-r1)
- [Open R1 GitHub](https://github.com/huggingface/open-r1)

### OLMo and LLM360 as lifecycle-transparency cases

OLMo and LLM360 are useful for understanding more complete model-lifecycle transparency: data, code, checkpoints, evaluation, and release documentation. A small low-resource project cannot usually match this scale, but it can adopt the same principle: publish enough context that others can understand the artifact.

Useful links:

- [OLMo paper](https://arxiv.org/html/2402.00838v1)
- [OLMo project](https://allenai.org/olmo)
- [LLM360 paper](https://arxiv.org/html/2312.06550v1)
- [LLM360 project](https://www.llm360.ai/)

### Model Openness Framework as an openness checklist

The Model Openness Framework is useful for thinking about what “open” means across data, code, weights, documentation, and other components.

Useful link:

- [Model Openness Framework paper](https://arxiv.org/abs/2403.13784)

---

## Shelf 10: Tooling and implementation resources

This shelf contains practical tools, not case studies. Use them to implement the routes described elsewhere.

### Hugging Face ecosystem

| Resource | Use |
|---|---|
| [Transformers](https://huggingface.co/docs/transformers/index) | model and tokenizer loading |
| [Datasets](https://huggingface.co/docs/datasets/index) | dataset loading, processing, sharing |
| [Tokenizers](https://huggingface.co/docs/tokenizers/index) | tokenizer inspection and training |
| [TRL](https://huggingface.co/docs/trl/en/index) | SFT, DPO, post-training |
| [PEFT](https://huggingface.co/docs/peft/en/index) | LoRA/QLoRA adapters |
| [Transformers chat templates](https://huggingface.co/docs/transformers/en/chat_templating) | chat prompt formatting |
| [Model Cards](https://huggingface.co/docs/hub/en/model-cards) | model documentation |
| [Dataset Cards](https://huggingface.co/docs/hub/datasets-cards) | dataset documentation |

### TRL and PEFT details

| Resource | Use |
|---|---|
| [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer) | supervised fine-tuning |
| [TRL DPOTrainer](https://huggingface.co/docs/trl/en/dpo_trainer) | preference tuning |
| [TRL dataset formats](https://huggingface.co/docs/trl/v0.25.1/en/dataset_formats) | dataset shape decisions |
| [PEFT LoRA guide](https://huggingface.co/docs/peft/en/developer_guides/lora) | adapter configuration |
| [Transformers PEFT integration](https://huggingface.co/docs/transformers/en/peft) | adapter loading and release dependencies |

### Unsloth

| Resource | Use |
|---|---|
| [Unsloth fine-tuning guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide) | practical SFT/QLoRA route |
| [Unsloth continued pretraining](https://unsloth.ai/docs/basics/continued-pretraining) | CPT / new-language route |
| [Unsloth chat templates](https://unsloth.ai/docs/basics/chat-templates) | template handling |
| [Unsloth GGUF export](https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf) | local inference/export route |

### Evaluation

| Resource | Use |
|---|---|
| [LightEval](https://huggingface.co/docs/lighteval/en/index) | LLM evaluation toolkit |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/) | benchmark evaluation |
| [Open Instruct](https://github.com/allenai/open-instruct) | post-training code and decontamination reference |

### Data and corpora

| Resource | Use |
|---|---|
| [OPUS](https://opus.nlpl.eu/) | parallel corpora |
| [FLORES](https://ai.meta.com/tools/flores/) | MT evaluation |
| [NLLB](https://arxiv.org/abs/2207.04672) | multilingual MT baseline context |
| [OSCAR](https://oscar-project.org/) | web-based multilingual corpora |
| [GlotCC](https://arxiv.org/abs/2410.23825) | Common Crawl multilingual corpus |
| [GlotLID](https://arxiv.org/abs/2310.16248) | language identification |

### Digital readiness

| Resource | Use |
|---|---|
| [Unicode Standard Annex #15](https://www.unicode.org/reports/tr15/) | normalization |
| [CLDR](https://cldr.unicode.org/) | locale data |
| [CLDR language identifiers](https://cldr.unicode.org/index/cldr-spec/picking-the-right-language-code) | language/script/region tags |
| [CLDR Keyboard Working Group](https://cldr.unicode.org/index/keyboard-workgroup) | keyboard input |
| [Keyman LDML](https://keyman.com/ldml/) | keyboard implementation |
| [Noto Fonts](https://fonts.google.com/noto) | font coverage |

---

## Shelf 11: Benchmark and evaluation resources

### FLORES / NLLB

FLORES and NLLB are useful for multilingual MT evaluation and translation baselines. They are not general-purpose chat benchmarks.

Use for:

- MT baseline;
- translation direction check;
- comparing systems;
- discovering whether a language has benchmark coverage.

Avoid:

- training on benchmark examples;
- using MT score as a proxy for chat quality;
- assuming benchmark domain equals user needs.

### Sahara and African benchmarks

African-language benchmark work such as Sahara is useful for language coverage and culturally relevant evaluation. Use these resources as examples of benchmark-first thinking.

Useful link:

- [Sahara benchmark dataset](https://huggingface.co/datasets/UBC-NLP/sahara_benchmark)

### Custom micro-eval

For many low-resource languages, the best first benchmark is local:

```yaml
native_micro_eval:
  target_language: <language-name>
  script: <script>
  examples: <50-300>
  tasks:
    - translation
    - qa
    - summarization
    - script_fidelity
    - near_language_contrast
  reviewers:
    - <profile>
  release_status: <private-public-gated>
```

---

## Shelf 12: How to choose which cases to read first

| Your bottleneck | Read first |
|---|---|
| instruction data | Aya, Tülu 3 |
| multi-script single-language SFT | Konkani |
| data pipeline | IndicLLMSuite, SEACrowd |
| community-led work | Masakhane, CARE, TK Labels |
| African compact SLM | InkubaLM, SabiYarn |
| speech-first route | Common Voice, FLEURS, MMS |
| benchmark-first route | SEACrowd, AmericasNLP, Sahara |
| reproducible post-training | Tülu 3, Open Instruct, Open R1 |
| open release documentation | OLMo, LLM360, Model Openness Framework |
| tokenizer/digital readiness | Unicode, CLDR, GlotLID, tokenization papers |

---

## Expanded reading shelf: Aya family

The Aya family is useful because it spans several layers of multilingual work: dataset creation, model training, multilingual preference research, safety tuning, model merging, and compact multilingual deployment. These should be read as a sequence of design patterns rather than as a single “use this model” recommendation.

| Resource | What it is useful for | What to look at |
|---|---|---|
| Aya Dataset | human-curated multilingual instruction data | fluent-speaker annotation, participatory workflow, language coverage |
| Aya Collection | large-scale multilingual templated/augmented instruction collection | template design, translation/augmentation risks, scaling choices |
| Aya-101 | multilingual instruction-following model | evaluation breadth, multilingual instruction tuning mixture |
| Aya Expanse | multilingual preference training and model merging | post-training stack, safety tuning, multilingual evaluation |
| Tiny Aya | compact multilingual model route | small-model deployment, region-aware posttraining, balanced multilingual coverage |

### What Aya teaches about low-resource work

Aya’s strongest lesson is not simply “use multilingual instruction data.” It is that multilingual instruction tuning is a data and evaluation problem before it is a model problem. The Aya Dataset paper describes a human-curated instruction-following dataset spanning 65 languages, created with fluent speakers, plus a much larger multilingual collection spanning 114 languages through templating and augmentation. That distinction matters: human-curated seed data and scaled template/translation data should not be treated as equivalent.

### Small-project adaptation

A small project can borrow the following pattern:

```yaml
aya_style_small_project:
  fluent_speaker_seed_examples: <yes-or-no>
  instruction_task_taxonomy: <yes-or-no>
  templated_expansion_after_review: <yes-or-no>
  synthetic_or_translated_examples_marked: <yes-or-no>
  native_eval_separate: <yes-or-no>
  participatory_review_notes: <yes-or-no>
```

### What not to copy blindly

| Aya-scale feature | Why small projects should be careful |
|---|---|
| many-language templated expansion | one language may need deeper review than broad coverage |
| automatic evaluation at scale | low-resource target may need manual native micro-eval |
| large model training | may not address data scarcity or governance |
| cross-lingual transfer | can help, but can also import related-language drift |

### Useful links — Aya family

- [Aya Dataset paper](https://aclanthology.org/2024.acl-long.620/)
- [Aya Dataset arXiv](https://arxiv.org/abs/2402.06619)
- [Aya Model paper](https://arxiv.org/abs/2402.07827)
- [Aya-101 model card](https://huggingface.co/CohereLabs/aya-101)
- [Aya Expanse technical report](https://arxiv.org/abs/2412.04261)
- [Aya Expanse blog](https://huggingface.co/blog/aya-expanse)
- [Tiny Aya technical report](https://arxiv.org/abs/2603.11510)
- [Tiny Aya launch blog](https://cohere.com/blog/cohere-labs-tiny-aya)

---

## Expanded reading shelf: Konkani as a multi-script project pattern

Konkani is one of the most relevant recent examples because it bundles several low-resource problems into one case: scarce training data, multiple scripts, related-language effects, synthetic instruction generation, baseline comparison, and benchmark creation.

The project is especially useful for people considering a single-language SFT or SLM adaptation project.

### Read it through these questions

| Question | Why |
|---|---|
| Which scripts are in scope? | multi-script support cannot be assumed |
| How was synthetic data generated? | teacher-model behavior becomes part of the dataset |
| How were scripts balanced? | apparent coverage may hide script imbalance |
| Which baselines were compared? | open-weight and proprietary systems may fail differently |
| What did the benchmark test? | benchmark scope determines the claim |
| Where did community validation enter? | multi-script quality needs speaker review |
| What remains unreleased or incomplete? | a project can be useful before perfect completion |

### Transferable pattern

```yaml
konkani_style_project:
  scripts:
    - devanagari
    - romi
    - kannada
  risks:
    - data_scarcity
    - script_imbalance
    - related_language_drift
    - synthetic_teacher_bias
  useful_practices:
    - baseline_multiple_models
    - synthetic_data_marked
    - script_balanced_dataset
    - multi_script_eval
    - public_model_dataset_demo
```

### Key warning

A multilingual or commercial teacher model may partially understand a low-resource language because of related-language exposure, script overlap, or memorized fragments. That partial ability is valuable for creating drafts, but it is not enough to validate the output. The review loop is the asset.

### Useful links — Konkani as a multi-script project pattern

- [Konkani LLM blog](https://huggingface.co/blog/Reubencf/konkani-llm)
- [Konkani LLM paper](https://arxiv.org/abs/2603.23529)
- [Konkani Hugging Face organization](https://huggingface.co/konkani)

---

## Expanded reading shelf: Indic implementation and national-infrastructure cases

Indic-language work is useful because it shows multiple layers of a language-technology ecosystem: academic data pipelines, open tooling, startup post-training, public-sector translation infrastructure, speech, and deployment.

### IndicLLMSuite

IndicLLMSuite is a data-infrastructure case. It is especially useful for understanding how much work sits before model training: crawling, cleaning, deduplication, source processing, instruction data creation, translation/transliteration, safety/toxicity data, and release.

Small-project lesson:

> Build the data pipeline as if it is the main artifact.

### AI4Bharat

AI4Bharat is useful as a broader open ecosystem reference. It demonstrates that low-resource-language work often needs datasets, tools, models, speech resources, translation, and public infrastructure rather than a single fine-tuned checkpoint.

Small-project lesson:

> A language project can contribute a tool, dataset, evaluation set, or pipeline even before it contributes a model.

### Sarvam

Sarvam-M is useful as an applied post-training case for Indic languages. The project frames its work around supervised fine-tuning, reinforcement learning with verifiable rewards, and inference optimization for Indic-language and reasoning capabilities. It is not a small low-resource-language recipe, but it is useful for seeing how applied teams combine post-training and deployment constraints.

Small-project lesson:

> For applied language systems, post-training and inference optimization are part of the product route, not a separate afterthought.

### Bhashini

Bhashini is useful as a public-sector language infrastructure case. It shows that multilingual language technology can be deployed as a national platform for translation and access rather than as a single open model release.

Small-project lesson:

> The deployment context can define the model requirements.

### Useful links — Indic implementation and national-infrastructure cases

- [IndicLLMSuite paper](https://aclanthology.org/2024.acl-long.843/)
- [IndicLLMSuite GitHub](https://github.com/AI4Bharat/IndicLLMSuite)
- [AI4Bharat](https://ai4bharat.iitm.ac.in/)
- [Sarvam-M blog](https://www.sarvam.ai/blogs/sarvam-m)
- [Bhashini](https://bhashini.gov.in/)
- [Bhashini multilingual innovation press release](https://www.pib.gov.in/PressReleaseIframePage.aspx?PRID=2093333)

---

## Expanded reading shelf: Southeast Asian model and benchmark ecosystem

Southeast Asian language work is useful because it combines region-level resource hubs, regional LLM families, speech/audio extensions, multilingual benchmarks, and culture-specific evaluation concerns.

### SEACrowd

SEACrowd is primarily a regional data hub and benchmark case. It consolidates resources across nearly 1,000 Southeast Asian languages and evaluates AI models across 36 indigenous languages and 13 tasks. Its most transferable lesson is that resource discovery, metadata, standardized loaders, and benchmarks are infrastructure.

### SeaLLMs

SeaLLMs is a model-family case. It targets Southeast Asian languages and emphasizes continued pretraining, vocabulary/language enhancement, instruction tuning, alignment, safety, hallucination reduction, and regional cultural considerations.

Small-project lesson:

> A regional model family can be read as a stack: data, tokenizer/language enhancement, instruction tuning, alignment, safety, and evaluation.

### SEA-LION

SEA-LION is another regional model-family route, with multilingual continued pretraining and post-training for Southeast Asian languages. It is useful for understanding how national or regional institutions can build open models for a specific linguistic region.

### SeaLLMs-Audio

SeaLLMs-Audio is useful because it pushes the SEA route beyond text. It treats audio-language modeling as a regional multilingual problem and introduces audio-centric tasks and evaluation for Southeast Asian languages.

Small-project lesson:

> If the target language has stronger speech resources than written resources, the “language model” route may need to start with audio.

### Useful links — Southeast Asian model and benchmark ecosystem

- [SEACrowd paper](https://aclanthology.org/2024.emnlp-main.296/)
- [SEACrowd project](https://seacrowd.org/projects/2024-seacrowd.html)
- [SEACrowd resources](https://seacrowd.org/resources)
- [SeaLLMs Hugging Face organization](https://huggingface.co/SeaLLMs)
- [SeaLLMs paper](https://arxiv.org/abs/2312.00738)
- [SeaLLMs 3 paper](https://arxiv.org/abs/2407.19672)
- [SEA-LION paper](https://arxiv.org/abs/2504.05747)
- [SeaLLMs-Audio paper](https://arxiv.org/abs/2511.01670)

---

## Expanded reading shelf: African benchmarks, compact models, and community infrastructure

African-language work is especially useful because it shows that low-resource NLP is not only a data problem. It is also a discoverability, benchmark, participation, compute, and representation problem.

### Masakhane

Masakhane demonstrates participatory, distributed, community-led research for African-language MT. Its work released data, models, code, and evaluation results for many African languages. The practical lesson is that community coordination can create research capacity where individual institutions cannot.

### Lanfrica

Lanfrica is useful because it focuses on documenting machine translation research, benchmarks, models, and datasets for African languages. Discoverability is a real infrastructure problem: resources can exist but remain hard to find or compare.

### Sahara

Sahara is a benchmark case. It supports hundreds of African languages and many tasks, making it useful as a benchmark-first reference. For small projects, the lesson is not to chase scale, but to define evaluation coverage explicitly.

### AfroBench

AfroBench is another African-language evaluation reference, covering many languages and tasks. It is useful as a reminder that evaluation should be multi-task and language-wide where possible.

### InkubaLM and SabiYarn

InkubaLM and SabiYarn show compact-model routes. They are useful because low-resource-language projects often have practical deployment and compute constraints. The lesson is that small models should be judged by target tasks and evaluation, not by parameter count alone.

### Useful links — African benchmarks, compact models, and community infrastructure

- [Masakhane](https://www.masakhane.io/)
- [Masakhane participatory research paper](https://aclanthology.org/2020.findings-emnlp.195/)
- [Masakhane MT GitHub](https://github.com/masakhane-io/masakhane-mt)
- [Lanfrica paper](https://arxiv.org/abs/2008.07302)
- [Sahara benchmark dataset](https://huggingface.co/datasets/UBC-NLP/sahara_benchmark)
- [Sahara benchmark paper](https://aclanthology.org/2025.acl-long.1572/)
- [AfroBench](https://mcgill-nlp.github.io/AfroBench/)
- [InkubaLM paper](https://arxiv.org/abs/2408.17024)
- [InkubaLM model card](https://huggingface.co/lelapa/InkubaLM-0.4B)
- [SabiYarn paper](https://aclanthology.org/2025.africanlp-1.14/)

---

## Expanded reading shelf: Indigenous, endangered, and education-centered cases

Indigenous and endangered-language NLP often requires a different center of gravity. The project may not be “train the best model.” It may be “support language teaching,” “avoid extraction,” “respect authority,” “build controlled evaluation,” or “release nothing publicly but publish a method.”

### AmericasNLP

AmericasNLP is useful because it frames Indigenous-language NLP through shared tasks, machine translation, educational material generation, morphological adaptation, and evaluation methods. AmericasNLP 2025 shared tasks included machine translation, educational material generation, and MT metrics for Indigenous languages of the Americas.

Small-project lesson:

> Education-centered tasks can be more appropriate than general chat.

### CARE Principles — Indigenous, endangered, and education-centered cases

CARE is useful because it reframes data governance around collective benefit, authority to control, responsibility, and ethics. This is essential when data is by, about, or for Indigenous communities.

### Traditional Knowledge Labels — Indigenous, endangered, and education-centered cases

TK Labels are useful because they allow Indigenous communities and local organizations to express local conditions for sharing, research, and future use of knowledge and data. This is directly relevant to language data, oral histories, lexicons, cultural examples, and restricted materials.

### Useful links — Indigenous, endangered, and education-centered cases

- [AmericasNLP](https://www.americasnlp.org/)
- [AmericasNLP 2025 shared tasks findings](https://aclanthology.org/2025.americasnlp-1.16/)
- [AmericasNLP 2025 educational materials task](https://turing.iimas.unam.mx/americasnlp/2025_st_2.html)
- [CARE Principles](https://datascience.codata.org/articles/10.5334/dsj-2020-043/)
- [Operationalizing CARE and FAIR](https://www.nature.com/articles/s41597-021-00892-0)
- [Traditional Knowledge Labels](https://localcontexts.org/labels/traditional-knowledge-labels/)
- [Local Contexts Labels](https://localcontexts.org/labels/about-the-labels/)

---

## Expanded reading shelf: Open recipe, decontamination, and lifecycle transparency

Open recipe projects matter because low-resource language work is often impossible to evaluate from weights alone. A project that releases a model but not the recipe, data summary, tokenizer details, evaluation method, or limitations is difficult to reuse.

### Tülu 3 in the expanded reading shelf

Tülu 3 is a post-training recipe case. Its technical materials emphasize open models along with data, data curation tools, decontamination scripts, training code, evaluation suites, and recipes. For low-resource projects, the most important lesson is not the exact model. It is the release pattern.

### Open R1 in the expanded reading shelf

Open R1 is a reasoning-model reproducibility case. It shows how a community can reconstruct a pipeline, publish datasets and models along the way, and treat intermediate artifacts as part of the public record.

### OLMo and LLM360 in the expanded reading shelf

OLMo and LLM360 are lifecycle-transparency cases. They show that pretraining data, code, checkpoints, evaluation, and documentation are all part of model openness.

### Model Openness Framework in the expanded reading shelf

The Model Openness Framework helps clarify what is open: weights, code, data, documentation, evaluation, licensing, and intermediate components. Low-resource language projects should avoid using “open” as a vague label.

### Useful links — Open recipe, decontamination, and lifecycle transparency

- [Tülu 3 paper](https://arxiv.org/abs/2411.15124)
- [Tülu 3 technical blog](https://allenai.org/blog/tulu-3-technical)
- [Open Instruct](https://github.com/allenai/open-instruct)
- [Open R1 blog](https://huggingface.co/blog/open-r1)
- [Open R1 GitHub](https://github.com/huggingface/open-r1)
- [Open R1 organization](https://huggingface.co/open-r1)
- [OLMo paper](https://arxiv.org/html/2402.00838v1)
- [OLMo project](https://allenai.org/olmo)
- [LLM360 paper](https://arxiv.org/html/2312.06550v1)
- [LLM360 project](https://www.llm360.ai/)
- [Model Openness Framework](https://arxiv.org/abs/2403.13784)

---

## Shelf 13: Quick triage shelf for recent HF posts and model-family notes

This shelf is intentionally broad. Some sources are directly about low-resource languages. Others are not, but they contain useful practice patterns: transparent training recipes, small-model constraints, multilingual coverage, dataset construction, post-training, synthetic data, OCR, and deployment.

The goal is not to chase novelty. The goal is to keep a wide source shelf of examples that can later become case notes, appendices, implementation tips, or source shelves.

### Recent source triage table

| Source | Why it is useful | Best guide location |
|---|---|---|
| [SmolLM3: smol, multilingual, long-context reasoner](https://huggingface.co/blog/smollm3) | small multilingual model, fully open recipe emphasis, long context, reasoning mode | case shelf, fine-tuning base-model choice |
| [SmolLM3 model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | model card as release artifact with summary, evaluation, training, limitations | documentation examples |
| [SmolLM3 collection](https://huggingface.co/collections/HuggingFaceTB/smollm3) | datasets and decontamination materials around post-training | evaluation/decontamination shelf |
| [mmBERT: ModernBERT goes Multilingual](https://huggingface.co/blog/mmbert) | multilingual encoder across 1800+ languages and low-resource learning strategies | diagnosis, LID/retrieval/embedding shelf |
| [LilTii Bengali LM](https://huggingface.co/blog/Polygl0t/liltii) | compact from-scratch single-language model with transparent pipeline | compact SLM and single-language route |
| [Welsh-English Translation Dataset](https://huggingface.co/blog/GeorgeDrayson/welsh-english-translation) | parallel-data curation for post-training and translation tasks | data acquisition and SFT data route |
| [Luth French specialization](https://huggingface.co/blog/MaxLSB/luth) | language specialization without losing English performance | language/domain specialization case |
| [Gemma 3 on Hugging Face](https://huggingface.co/blog/gemma3) | multilingual model family with 140+ language support and varied model sizes | base model selection shelf |
| [Budget Alignment](https://huggingface.co/blog/shanchen/mcot-rl) | multilingual reasoning language drift and English-CoT issues | evaluation and reasoning-language caution |
| [Open-R1](https://huggingface.co/blog/open-r1) | open reproduction of reasoning pipeline and synthetic data | open recipe shelf |
| [Open-R1 Update #2](https://huggingface.co/blog/open-r1/update-2) | construction of OpenR1-Math-220k | synthetic data and dataset release case |
| [Open-R1 Update #3](https://huggingface.co/blog/open-r1/update-3) | codeforces dataset construction and editorial metadata | benchmark/data construction case |
| [Synthetic Data Generator](https://huggingface.co/blog/synthetic-data-generator) | no-code synthetic dataset generation concept | synthetic seed route |
| [Open OCR models](https://huggingface.co/blog/ocr-open-models) | OCR model comparison and language support through model cards | OCR acquisition route |
| [VLM-OCR Recipes](https://huggingface.co/blog/florentgbelidji/vlm-ocr-recipes-gpu-infra) | large-scale OCR/document pipeline thinking | OCR and document processing route |

### SmolLM3 as a small-model recipe case

SmolLM3 is useful here because it shows a compact model can still be discussed as a complete lifecycle artifact: base and instruct/reasoning variants, long-context work, multilingual support, model card, collections, evaluation materials, and training/release context.

What to borrow:

- small models need especially strong data discipline;
- model cards and collections can expose training/evaluation context;
- decontamination datasets are part of the release ecology;
- long context should be evaluated, not assumed;
- “fully open” should be checked across code, data, weights, recipe, and evaluation.

What not to overcopy:

- do not assume the six supported languages map to the target low-resource language;
- do not treat long context as useful if tokenizer fragmentation destroys usable context;
- do not assume a small general model is better than a larger multilingual model without target-language evaluation.

### mmBERT as an encoder/retrieval reminder

Not every low-resource language project needs a generative SLM first. A multilingual encoder can matter for:

- language identification support;
- retrieval;
- classification;
- semantic search;
- dataset filtering;
- deduplication;
- cross-lingual candidate mining.

mmBERT is useful because it frames low-resource multilingual learning strategies in an encoder setting. That is a reminder that a retrieval or classification tool can be the first useful artifact even when chat generation is not ready.

### LilTii and the single-language compact route

LilTii is useful as a Bengali case because it emphasizes a transparent, reproducible, single-language pipeline rather than diluted multilingual coverage. Bengali is not “low-resource” in the same sociolinguistic sense as many endangered languages, but the case is still relevant because it demonstrates a compact, language-specific model-building argument:

- choose one language deeply;
- curate a native dataset;
- document the pipeline;
- release reproducible materials;
- compare against larger multilingual systems.

This is a good counterpoint to “always adapt a massive multilingual model.”

### Welsh-English dataset as a translation-data curation case

The Welsh-English translation dataset article is useful because it treats translation pairs as structured input-output material for post-training. The lesson is not that translation is always enough. The lesson is that parallel corpora can be reshaped into useful instruction examples if the language pair, direction, domain, licensing, and evaluation split are handled carefully.

### Budget Alignment as a reasoning-language warning

Budget Alignment is a useful modern warning for multilingual low-resource work: if reasoning or chain-of-thought data is English-heavy, models may answer in the target language while thinking, explaining, or reasoning in English. This matters for educational tasks, accessibility, community trust, and local-language reasoning benchmarks.

Add this as a case-reading question:

```yaml
reasoning_language_case_question:
  does_the_project_train_on_reasoning_data: <yes-or-no>
  reasoning_data_languages:
    - <language>
  target_languages:
    - <language>
  does_eval_check_reasoning_language: <yes-or-no>
  risk_of_english_internal_logic: <low-medium-high>
```

### OCR and VLM document-processing shelf

Open OCR model comparisons and VLM-OCR pipeline articles are useful for low-resource language projects with scanned books, newspapers, PDFs, teaching materials, charts, or forms. The practical lesson is:

> OCR is not one tool. It is a pipeline of extraction, layout, language support, model-card checking, review, correction, and rights management.

Use these sources when expanding acquisition routes for languages whose best sources are not born-digital.

### Synthetic data generator as a cautionary opportunity

Synthetic dataset tools lower the barrier to dataset creation. That is useful. It is also dangerous. For low-resource languages, no-code synthetic generation should be treated as a source of candidate drafts, not validation.

The correct reading is:

- generate small batches;
- record teacher model and prompt;
- review with speakers;
- track rejected examples;
- keep final evaluation independent;
- disclose synthetic data in dataset/model cards.

### Recent-source reading template

```yaml
recent_source_reading:
  title: <title>
  url: <url>
  date: <date>
  artifact_type: <blog-model-card-dataset-paper-docs>
  new_material_type:
    - <model-family-or-dataset-or-tool-or-benchmark-or-deployment>
  relevance_to_low_resource_language_work:
    - <data-or-eval-or-finetuning-or-governance-or-deployment>
  immediate_lesson:
    - <lesson>
  not_safe_to_generalize:
    - <caveat>
  candidate_destination:
    - <guide-number-or-parking-lot>
```

## Shelf 14: Deeper pattern shelf for 2025-2026 HF and Unsloth resources

This shelf is not a leaderboard. It is a pattern library. Each item is useful because it teaches a route, bottleneck, or failure mode that a low-resource language project can reuse.

### Quick pattern map

| Resource | What it teaches | Where it helps |
|---|---|---|
| [Konkani LLM](https://huggingface.co/blog/Reubencf/konkani-llm) | Multi-script language reality and related-language leverage/risk | Diagnosis, data, validation |
| [LilTii](https://huggingface.co/blog/Polygl0t/liltii) | Small single-language model built from scratch with transparent pipeline | Case planning, model route choice |
| [Tucano 2](https://huggingface.co/blog/Polygl0t/tucano2) | Language-focused open model suite for Portuguese | Resource-shelf comparison |
| [SmolLM3](https://huggingface.co/blog/smollm3) | Compact multilingual long-context reasoning model | Base model shortlist, local deployment |
| [mmBERT](https://huggingface.co/blog/mmbert) | Modern multilingual encoder for retrieval/classification | Diagnosis, RAG, dedup, eval support |
| [Aya Expanse](https://huggingface.co/blog/aya-expanse) | Multilingual instruction tuning, preference training, data arbitrage | Synthetic-data caution, multilingual SFT |
| [Open-R1](https://huggingface.co/blog/open-r1) | Open reasoning recipe and synthetic data/reward pipeline | Reproducibility, GRPO caution |
| [Budget Alignment](https://huggingface.co/blog/shanchen/mcot-rl) | Reasoning-language trade-offs | Evaluation and governance |
| [Welsh-English dataset](https://huggingface.co/blog/GeorgeDrayson/welsh-english-translation) | Parallel-data curation and filtering | Data acquisition |
| [OCR open models](https://huggingface.co/blog/ocr-open-models) | Open document extraction pipeline | OCR acquisition |
| [VLM-OCR recipes](https://huggingface.co/blog/florentgbelidji/vlm-ocr-recipes-gpu-infra) | Batch OCR workflow across GPU infrastructure | Scaling acquisition |
| [Unsloth GRPO](https://unsloth.ai/blog/grpo) | Low-VRAM reasoning fine-tuning recipe | Implementation experiments |
| [Unsloth Gemma 3](https://unsloth.ai/blog/gemma3) | Model-family-specific fine-tuning notes | Fine-tuning route design |
| [Unsloth Mistral Small 3.1](https://www.unsloth.ai/blog/mistral-small-3.1) | Practical VRAM/model-support caveats | Hardware planning |

### Case: Konkani and multi-script language policy

Konkani is valuable as a case because the hard part is not only model size. The project foregrounds a language with complex multi-script orthographies, regional identity, and low-resource data scarcity. The transferable lesson is that script policy must be a governance and product decision before it becomes a preprocessing decision.

Reusable questions:

- Which scripts are actually used by the community?
- Are scripts tied to region, religion, institution, age, or domain?
- Is transliteration acceptable, harmful, or only useful internally?
- Does the base model answer by leaning on related languages?
- Can synthetic data be reviewed by speakers from more than one script community?
- What does the release claim say: “Konkani,” “Konkani in X script,” or “prototype for selected domains”?

### Case: LilTii and the small single-language route

LilTii is useful because it argues for a transparent compact model route for Bengali. The practical lesson is not that every language should train from scratch. The lesson is that single-language compact models can be credible when the pipeline is visible, the target language has enough data, and evaluation is appropriate.

Reusable questions:

- Is there enough raw text for a language-specific model, or is adapter tuning more realistic?
- Is the team trying to preserve language identity, reduce dependency on opaque multilingual bases, or fit edge deployment?
- Can the model be evaluated against multilingual baselines fairly?
- Does “outperforms model X” hold across tasks or only selected benchmarks?
- Can data and code be released, or only the recipe?

### Case: SmolLM3 and compact multilingual base-model selection

SmolLM3 belongs in the case shelf because low-resource work often needs a model that can be run, inspected, adapted, and shared by small teams. A 3B-class model with multilingual and long-context claims is a useful candidate, especially for local testing and cost-sensitive iteration.

Reusable questions:

- Is the target language one of the directly supported languages or only adjacent?
- Does the tokenizer handle the script efficiently?
- Does long context help, or does poor tokenization erase the benefit?
- Does reasoning behavior drift into English?
- Is the license compatible with the intended release?
- Can the community run the model locally after quantization?

### Case: mmBERT and the encoder shelf

mmBERT is a reminder that low-resource projects need more than generation. A multilingual encoder can support retrieval, classification, clustering, LID checks, and deduplication. That makes it useful even if the final product is a chat model.

Reusable applications:

- cluster raw web documents before review;
- find duplicates and near duplicates;
- retrieve candidate examples for RAG;
- compare target-language and related-language embeddings;
- build a lightweight classifier baseline;
- route documents to reviewers by domain or script;
- inspect synthetic-data diversity.

### Case: Aya and multilingual instruction data

Aya is important because it treats multilingual instruction data as a data-collection and evaluation problem, not only a model-release problem. The Aya Dataset paper describes human-curated instruction data spanning 65 languages and a broader collection created through templating and translation. Aya Expanse then adds a multilingual preference-training and model-family story.

Reusable questions:

- Are fluent speakers involved in instruction creation?
- Which data are human-written, translated, templated, synthetic, or preference-ranked?
- Are low-resource languages evaluated directly?
- Are safety and toxicity checks multilingual?
- Are licenses compatible with fine-tuning and redistribution?
- Could the project copy the participation pattern even if it cannot copy the scale?

Useful links:
- [Aya Dataset paper](https://arxiv.org/abs/2402.06619)
- [Aya Model paper](https://arxiv.org/abs/2402.07827)
- [Aya Expanse paper](https://arxiv.org/abs/2412.04261)
- [Aya Expanse deep dive](https://huggingface.co/blog/aya-expanse)
- [CohereForAI/aya_dataset](https://huggingface.co/datasets/CohereForAI/aya_dataset)

### Case: Open-R1 and open post-training recipes

Open-R1 is useful because it makes post-training reproducibility concrete: synthetic data, training pipeline, reasoning recipe, and update posts. In low-resource settings, use it as a recipe-transparency standard rather than as a direct “copy this into every language” recipe.

Reusable questions:

- What data created the reasoning behavior?
- What verifier or reward defines success?
- What language does the reasoning trace use?
- Is the target-language evaluation separate from the training data?
- Can smaller models be distilled without losing linguistic naturalness?
- What artifacts are open: data, code, model, logs, evals, or only narrative?

### Case: Budget Alignment and reasoning-language trade-offs

Budget Alignment is useful because it points at a subtle governance problem: forcing reasoning into the user’s language can be desirable for trust and pedagogy, but may reduce accuracy more in low-resource languages. The project decision is therefore not “always target-language reasoning” or “always English reasoning.” It is a context decision.

Reusable policy choices:

- user-facing answer in target language, no visible reasoning;
- target-language explanation required in education/civic contexts;
- bilingual explanation allowed for expert workflows;
- English internal reasoning tolerated for internal tools;
- strict target-language reasoning required only after measuring accuracy loss.

### Case: Welsh-English curation and parallel-data realism

The Welsh-English dataset post is useful because it highlights curation and filtering rather than only dataset size. For low-resource MT and bilingual support, the key transferable lesson is that parallel data must be treated as engineered material: source choice, alignment, filtering, deduplication, domain tagging, and evaluation all matter.

Reusable questions:

- What sources were combined?
- Are sentence pairs aligned, filtered, and deduplicated?
- Are domains visible?
- Is the dataset good for training, evaluation, terminology, or only exploration?
- Does it improve the language community’s goals, or only a benchmark?

### Case: OCR/VLM document routes

OCR and VLM-OCR posts belong in a low-resource shelf because many languages have more printed or scanned material than clean digital text. These tools can unlock data, but only if layout, script, and hallucination risks are checked.

Reusable questions:

- Is the source legally usable?
- Does the OCR preserve reading order?
- Does it confuse related scripts?
- Does it hallucinate text in low-quality scans?
- How many minutes of correction per page are required?
- Is raw image release allowed, or only corrected text/recipe?

### Case: Unsloth as implementation accelerator

Unsloth is useful as a practice shelf because it compresses many operational lessons into concrete notebooks and model-family articles: VRAM feasibility, quantization, export, GGUF, SFT, GRPO, and model-specific quirks. It should not become the only implementation route; it should become one well-documented route among TRL/PEFT/Transformers alternatives.

Reusable questions:

- Does Unsloth support the exact model family and architecture?
- What GPU/VRAM is assumed?
- Is the notebook SFT, DPO, GRPO, continued pretraining, or inference only?
- Does it preserve chat templates and tokenizer behavior?
- Can the trained model be exported to the target runtime?
- Does the export pass the same native evaluation set?

### Case reading template for new HF posts

```yaml
case_reading_card:
  source_title: "<post-or-model-card>"
  url: "<url>"
  case_type: "<model-dataset-tool-recipe-eval-ocr-community>"
  why_it_matters_for_low_resource_languages: "<one-paragraph>"
  direct_relevance: "<direct-analogous-background-only>"
  transferable_pattern:
    - "<pattern-1>"
    - "<pattern-2>"
  caution:
    - "<caution-1>"
    - "<caution-2>"
  guide_destination:
    - "diagnosis"
    - "data"
    - "evaluation"
    - "fine_tuning"
    - "templates"
    - "case_shelf_only"
  next_experiment_or_check: "<what to do with it>"
```

## Shelf 15: Additional case cards and how to use them

The cases below are deliberately mixed: models, datasets, recipes, tools, evaluation posts, and courses. Low-resource work needs this mixture because the bottleneck may appear anywhere in the stack.

### Smol Training Playbook

Useful link: [The Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)

Why it matters:

- small models succeed through data, curriculum, architecture, evaluation, and infrastructure choices together;
- a low-resource project should not assume that a smaller model is easier unless the data pipeline is disciplined;
- playbooks are often more transferable than checkpoints.

Transferable pattern:

- record failed experiments;
- treat data mixtures as decisions;
- use small ablations;
- evaluate repeatedly;
- write down infrastructure constraints.

### TRL v1.0

Useful link: [TRL v1.0 blog](https://huggingface.co/blog/trl-v1)

Why it matters:

- TRL has become a broad post-training library rather than only a reinforcement-learning curiosity;
- SFT, DPO, reward modeling, RLOO, GRPO, and variants sit in one moving stack;
- low-resource projects should watch stable vs experimental surfaces and avoid copying stale trainer code.

Transferable pattern:

- use official docs for the current trainer API;
- keep trainer version in run cards;
- separate SFT, DPO, and GRPO data;
- do not upgrade trainer stack mid-experiment without rerunning baselines.

### Hugging Face smol-course

Useful link: [smol-course](https://huggingface.co/learn/smol-course/unit0/1)

Why it matters:

- course material can become a shared onboarding path for contributors;
- the project can point junior contributors to a current learning route instead of embedding all training theory in the guide;
- course notebooks are useful smoke-test candidates but still need target-language adaptation.

Transferable pattern:

- keep “learning route” separate from “project recipe”;
- ask contributors to run a generic notebook before touching community data;
- then replace toy data with reviewed target-language samples.

### GRPO cookbook

Useful link: [Post training an LLM for reasoning with GRPO in TRL](https://huggingface.co/learn/cookbook/en/fine_tuning_llm_grpo_trl)

Why it matters:

- GRPO is now accessible enough that teams may try it too early;
- the cookbook is useful for mechanics, but low-resource projects need extra language-drift checks;
- verifiable tasks are not the same as community-useful tasks.

Transferable pattern:

- run GRPO only on tasks with clear verifiers;
- keep language quality outside the reward loop;
- inspect whether reasoning traces use English or related languages.

### Synthetic Data Generator

Useful link: [Synthetic Data Generator](https://huggingface.co/blog/synthetic-data-generator)

Why it matters:

- no-code synthetic tools lower the barrier to dataset creation;
- that makes provenance and review labeling more important, not less;
- generated examples can help bootstrap forms and prompts but should not become hidden ground truth.

Transferable pattern:

- mark synthetic examples at creation time;
- review before mixing with human examples;
- keep synthetic generation prompts out of evaluation sets.

### Aya Dataset and Aya Expanse

Useful links:

- [Aya Dataset paper](https://arxiv.org/abs/2402.06619)
- [Aya Model paper](https://arxiv.org/abs/2402.07827)
- [Aya Expanse deep dive](https://huggingface.co/blog/aya-expanse)

Why it matters:

- multilingual instruction data is a participation and curation challenge;
- fluent-speaker collection is a different signal from translated synthetic data;
- preference training and safety tuning need multilingual treatment.

Transferable pattern:

- recruit reviewer/contributor networks carefully;
- separate human-written, translated, templated, and synthetic material;
- document language coverage and limitations.

### Global-MMLU-Lite

Useful link: [CohereLabs/Global-MMLU-Lite](https://huggingface.co/datasets/CohereLabs/Global-MMLU-Lite)

Why it matters:

- multilingual benchmarks are improving, but benchmark presence is not the same as local adequacy;
- if a benchmark adds a target or related language, it can support a public comparison;
- private evaluation still matters for local domains and scripts.

Transferable pattern:

- use public multilingual benchmarks as one signal;
- keep a private target-language set;
- do not compare languages as if resource levels were equal.

### HPLT, CulturaX, and OSCAR

Useful links:

- [HPLT 2.0 cleaned](https://huggingface.co/datasets/HPLT/HPLT2.0_cleaned)
- [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX)
- [OSCAR-2301](https://huggingface.co/datasets/oscar-corpus/OSCAR-2301)

Why they matter:

- large web corpora help identify what exists digitally;
- they also expose LID, deduplication, domain, and rights concerns;
- low-resource language teams should sample-audit before trusting coverage counts.

Transferable pattern:

- treat web corpora as candidate material;
- inspect target-language samples manually;
- filter by script/domain/source before training.

### OpenSLR and Common Voice

Useful links:

- [OpenSLR mirror](https://huggingface.co/datasets/openslr/openslr)
- [Common Voice](https://commonvoice.mozilla.org/)

Why they matter:

- some low-resource languages are speech-rich and text-poor;
- speech datasets can create a bridge to transcription, ASR, and later text tasks;
- transcription policy can become language policy.

Transferable pattern:

- do not force oral material into standard written norms without community discussion;
- record speaker consent and release mode;
- separate ASR evaluation from text-generation evaluation.

### Falcon Perception / OCR VLMs

Useful link: [Falcon Perception](https://huggingface.co/blog/tiiuae/falcon-perception)

Why it matters:

- document understanding models are increasingly relevant to OCR-first acquisition;
- complex layout preservation can matter as much as character recognition;
- low-resource scripts and historical print still need pilot tests.

Transferable pattern:

- test on representative target documents, not only clean demos;
- measure correction time;
- keep raw/corrected/released artifacts separate.

### Unsloth model uploads

Useful link: [Unsloth models on Hugging Face](https://huggingface.co/unsloth/models)

Why it matters:

- Unsloth frequently publishes quantized, GGUF, or model-family-specific artifacts;
- this is useful for fast experiments and local deployment tests;
- it can also confuse source-of-truth if teams do not record original model, quantization, and export path.

Transferable pattern:

- record whether a model is original, quantized, adapter, GGUF, or tool-uploaded variant;
- run the same native evaluation across the base, adapter, merged model, and exported artifact.

### Case shelf scoring rubric

Use this rubric to decide whether a case belongs in the public guide:

| Question | Score 0 | Score 1 | Score 2 |
|---|---|---|---|
| Low-resource relevance | None | Analogous | Direct |
| Artifact visibility | Narrative only | Some cards/code | Data/code/model/eval visible |
| Transferable method | None | General idea | Concrete checklist/template |
| Risk lesson | None | Minor | Important failure mode |
| Link quality | Weak | Useful | Primary/official/card/paper |
| Public usefulness | Niche | Helpful | Broadly reusable |

Include directly if the total is 8 or higher. Put in a parking-lot/source note if 5-7. Ignore unless needed if below 5.

## Additional case shelves from current HF and adjacent research

Use these shelves as pattern libraries. A case is useful when it teaches a transferable decision, not when it looks impressive in isolation.

### Shelf: participatory multilingual instruction data

| Case | What to study | Transferable lesson |
|---|---|---|
| [Aya Dataset](https://arxiv.org/abs/2402.06619) | human-curated multilingual instruction data across many languages | fluent-speaker collection and annotation platform design matter |
| [Aya datasets collection](https://huggingface.co/collections/CohereLabs/aya-datasets) | dataset/evaluation suite packaging | release related artifacts together so users can inspect the recipe |
| [Aya Expanse](https://huggingface.co/blog/aya-expanse) | multilingual preference training, model merging, safety tuning | language coverage comes from a recipe, not a single trick |
| [Aya Vision](https://huggingface.co/blog/aya-vision) | multilingual multimodal extension | text-language equity issues continue in vision-language models |
| [MURI](https://arxiv.org/abs/2409.12958) | reverse-instruction generation from native texts | synthetic/instruction data can be more culturally grounded when seeded by native-domain texts |

### Shelf: compact and language-specialized models

| Case | What to study | Transferable lesson |
|---|---|---|
| [LilTii](https://huggingface.co/blog/Polygl0t/liltii) | transparent Bengali 0.6B model pipeline | small scratch-trained models can be serious when data and recipe are open |
| [Luth](https://huggingface.co/blog/MaxLSB/luth) | French specialization for small language models | targeted specialization can improve one language without necessarily abandoning English utility |
| [SmolLM3](https://huggingface.co/blog/smollm3) | compact multilingual/instruction model release practices | small models are useful baselines and deployment candidates |
| [Tiny Aya Global](https://huggingface.co/CohereLabs/tiny-aya-global) | compact multilingual model card and regional variants | small models can be evaluated as language-access tools, not only as toy models |

### Shelf: OCR and document-understanding routes

| Case | What to study | Transferable lesson |
|---|---|---|
| [Supercharge your OCR Pipelines with Open Models](https://huggingface.co/blog/ocr-open-models) | running open OCR models through dataset pipelines | OCR can be a corpus-construction route, not just preprocessing |
| [PP-OCRv5 on Hugging Face](https://huggingface.co/blog/baidu/ppocrv5) | specialized OCR vs general VLM trade-off | specialized OCR may beat broad VLMs for efficient extraction |
| [LightOnOCR-1B](https://huggingface.co/blog/lightonai/lightonocr) | efficient OCR VLM design | compact VLMs can be practical for document-heavy acquisition |
| [VLM-OCR Recipes on GPU Infrastructure](https://huggingface.co/blog/florentgbelidji/vlm-ocr-recipes-gpu-infra) | large multimodal dataset and OCR recipes | document extraction quality depends on curation infrastructure |
| [Post-OCR correction](https://huggingface.co/blog/Pclanglais/post-ocr-correction) | LLM-assisted correction of OCR noise | correction is a separate dataset step that needs its own review |

### Shelf: evaluation and benchmark infrastructure

| Case | What to study | Transferable lesson |
|---|---|---|
| [Lighteval](https://huggingface.co/docs/lighteval/en/index) | detailed sample-level evaluation across backends | low-resource evaluation should preserve examples, not only scores |
| [Lighteval multilingual contribution guide](https://huggingface.co/docs/lighteval/contributing-to-multilingual-evaluations) | language-adapted templates | prompt translation is an evaluation artifact |
| [MMTEB](https://arxiv.org/abs/2502.13595) | community-driven multilingual embedding benchmark | retrieval and embedding quality need language-specific evidence |
| [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) | reproducible ASR evaluation with efficiency reporting | speech evaluation should report both accuracy and speed |
| [Open Arabic LLM Leaderboard 2](https://huggingface.co/blog/leaderboard-arabic-v2) | language-specific leaderboard design | regional/language-specific leaderboards can be more useful than global ones |

### Shelf: post-training and implementation recipes

| Case | What to study | Transferable lesson |
|---|---|---|
| [TRL v1](https://huggingface.co/blog/trl-v1) | post-training library design across SFT/DPO/RL methods | the field moves quickly; recipes need maintainable tooling |
| [Open-R1](https://github.com/huggingface/open-r1) | open reasoning-model recipe | reasoning traces and data recipes should be audited for language drift |
| [Guide to LLM post-training algorithms](https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms) | PPO, DPO, GRPO, and related methods | alignment methods are not interchangeable; each needs a data/reward gate |
| [Keep the Tokens Flowing](https://huggingface.co/blog/async-rl-training-landscape) | async RL training landscape | industrial RL infrastructure is different from a small QLoRA PoC |
| [Unsloth fine-tuning guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide) | accessible QLoRA route | cost efficiency helps iteration but does not replace validation |
| [Unsloth GGUF export](https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf) | export to local runtimes | export is a new artifact that needs regression testing |

### Shelf: language-specific public data routes

| Case | What to study | Transferable lesson |
|---|---|---|
| [Kazakh instruction tuning on public government and cultural data](https://arxiv.org/abs/2502.13647) | public institutional/cultural sources plus manual verification | domain-specific public sources can be useful when manually verified |
| [Tigrinya MT with tokenizer and clean evaluation benchmarks](https://arxiv.org/abs/2509.20209) | tokenization, transfer learning, and human-aligned evaluation | tokenizer and evaluation design can be decisive for morphologically rich languages |
| [Open-source low-resource datasets for SFT](https://huggingface.co/blog/jojo-ai-mst/opensource-low-resouce-language-datasets-sft-llm) | community dataset collection examples | dataset cards should be read as leads, not proof of quality |

### How to read any new case

| Question | Why it matters |
|---|---|
| What was the real bottleneck? | model choice, data, script, evaluation, governance, and compute are different problems |
| Which artifacts were released? | code/data/model/eval/card availability determines reproducibility |
| Who validated language quality? | automatic scores are not enough for low-resource claims |
| What did the case avoid? | release constraints and stop decisions may be more useful than successes |
| What should not be copied? | dataset, license, language, and compute assumptions may not transfer |

## Case shelf: adjacent sources as cautionary patterns

This shelf is not a leaderboard. It collects source types that teach reusable habits for low-resource language work.

| Source or source family | What it teaches | How to use it |
|---|---|---|
| [LilTii](https://huggingface.co/blog/Polygl0t/liltii) | small language-specific models can compete when corpus curation and staged training are careful | read for recipe shape, corpus discipline, and compute framing |
| [Luth](https://huggingface.co/blog/MaxLSB/luth) | specialization can improve a language without simply abandoning multilingual ability | read for targeted instruction tuning and open artifact design |
| [Welsh-English translation dataset](https://huggingface.co/blog/GeorgeDrayson/welsh-english-translation) | translation data needs curation and post-training framing | read for dataset construction and low-resource translation issues |
| [Arabic LLM models list](https://huggingface.co/blog/silma-ai/arabic-llm-models-list) | living resource lists are useful in fast-moving language ecosystems | read for model discovery patterns, not as a final ranking |
| [Bashkir LoRA/QLoRA study](https://arxiv.org/abs/2605.04948) | PEFT behavior depends on architecture, tokenizer, and qualitative language behavior | read for low-resource PEFT comparison habits |
| [Tajik Web Corpus PEFT study](https://arxiv.org/abs/2605.03742) | corpus creation and adaptation strategy should be evaluated together | read for corpus/evaluation coupling |
| [MMTEB-style embedding evaluations](https://huggingface.co/blog/nvidia/llama-embed-nemotron-8b) | multilingual retrieval is a separate evaluation problem | read before assuming RAG will work |
| [OCR open models](https://huggingface.co/blog/ocr-open-models) | multilingual OCR is useful but benchmark coverage is uneven | read for OCR pilot design |
| [LettuceDetect multilingual](https://huggingface.co/blog/adaamko/lettucedetect-multilingual) | RAG hallucination can be token-level and multilingual | read for grounding/evaluation ideas |
| [TRL v1](https://huggingface.co/blog/trl-v1) | post-training tools now expose SFT/DPO/RL surfaces more explicitly | read for lifecycle vocabulary |

### Case-reading heuristics

| If a case emphasizes... | Ask... | Do not copy... |
|---|---|---|
| high benchmark score | what was the evaluation set and language variety? | the score without the eval design |
| small compute | what data curation made it possible? | the hardware number without the dataset recipe |
| synthetic data | how was it reviewed and separated from eval? | synthetic examples as trusted truth |
| language-specific model | what tokenizer and script assumptions were used? | the base model choice without checking script economics |
| RL/reasoning | what reward prevented language drift? | GRPO/PPO/DPO labels without validation |
| OCR or ASR | what correction cost was observed? | raw OCR/ASR output as clean corpus |
| community data | who authorized collection and release? | public release assumptions |

### Timeline of useful recent source themes

| Period | Theme | Relevance to low-resource language projects |
|---|---|---|
| 2024-2025 | open recipes and reproducible post-training | encourages releasing code, data, eval, and model artifacts together |
| 2025 | synthetic data and small-model adaptation | shows candidate paths when human data is scarce, but validation remains central |
| 2025 | multilingual RAG and hallucination detection | separates retrieval/grounding failures from generation fluency |
| 2025-2026 | TRL/GRPO/RL post-training | makes preference and reward workflows more accessible, but also easier to misuse |
| 2025-2026 | OCR/VLM and speech pipelines | expands acquisition routes beyond web text |
| 2026 | tokenizer, trimming, and multilingual embedding emphasis | makes representation cost visible again |
| 2026 | data care and cultural governance | reframes low-resource work as stewardship, not extraction |

### Case extraction card

```yaml
case_extraction_card:
  case_name: "<case-or-source-name>"
  source_url: "<url>"
  language_or_domain: "<language-domain-or-multilingual>"
  artifact_types:
    - "<model>"
    - "<dataset>"
    - "<code>"
    - "<evaluation>"
  main_bottleneck: "<data-tokenizer-eval-governance-compute-export-other>"
  reusable_habit: "<what future projects can copy safely>"
  unsafe_to_copy: "<what depends on context>"
  validation_signal: "<native-review-human-eval-benchmark-automatic-unknown>"
  release_signal: "<open-gated-recipe-only-private-unknown>"
  note: "<why this belongs in the shelf>"
```


### Cross-case comparison table

| Bottleneck pattern | Useful case signal | Reader action |
|---|---|---|
| tiny but careful corpus beats broad generic coverage | LilTii-style small model case | invest in corpus curation before architecture novelty |
| language-specific adaptation can preserve broader ability | Luth-style specialization | measure both target-language gain and regression elsewhere |
| multilingual embeddings need separate evidence | MMTEB-style reports | evaluate retrieval before building RAG claims |
| OCR opens data but creates correction burden | OCR open model posts | budget native correction, not only extraction |
| PEFT can work well but architecture matters | Bashkir/Tajik PEFT studies | compare base models and tokenizers, not only LoRA rank |
| governance shapes release mode | CARE/Local Contexts/Data Care sources | decide public/gated/private/recipe-only early |

## Case shelf: what adjacent domains contribute

Low-resource language work can borrow habits from legal RAG, multimodal retrieval, domain encoders, robotics-style reproducibility, and edge SLM deployment without becoming those fields.

| Adjacent domain | Habit worth borrowing | Low-resource language use |
|---|---|---|
| legal RAG | answerability, citation, jurisdiction/domain boundaries | local-domain Q/A with refusal and source-span checks |
| multimodal RAG | structure-aware chunking and image/text retrieval | scanned books, forms, posters, educational material |
| domain encoders | task-specific retrieval evaluation | build small retrieval benchmarks before RAG claims |
| edge SLMs | small model deployment constraints | community demos on modest hardware |
| robotics/open recipes | artifact completeness and reproducibility | release code/data/eval/model cards together when possible |
| speech benchmarks | speaker, accent, and domain splits | oral-language and transcript-first projects |
| data governance | authority and accountability | community-held language data and sensitive corpora |

### What a case must teach to stay in the shelf

| Keep the case if it teaches... | Park it if it only says... |
|---|---|
| how to diagnose a bottleneck | the model is popular |
| how to curate or document data | the dataset is large |
| how to evaluate in a scarce setting | the score is high |
| how to avoid release harm | the project is open |
| how to reproduce a route | the demo looks good |
| how a failure was handled | the method is new |

## Case shelf: adjacent-domain habits that transfer carefully

Low-resource language work can borrow habits from legal RAG, multimodal retrieval, domain encoders, robotics-style reproducibility, and edge SLM deployment without becoming those fields.

| Adjacent domain | Habit worth borrowing | Low-resource language use |
|---|---|---|
| legal RAG | answerability, citation, jurisdiction/domain boundaries | local-domain Q/A with refusal and source-span checks |
| multimodal RAG | structure-aware chunking and image/text retrieval | scanned books, forms, posters, educational material |
| domain encoders | task-specific retrieval evaluation | build small retrieval benchmarks before RAG claims |
| edge SLMs | small model deployment constraints | community demos on modest hardware |
| robotics/open recipes | artifact completeness and reproducibility | release code/data/eval/model cards together when possible |
| speech benchmarks | speaker, accent, and domain splits | oral-language and transcript-first projects |
| data governance | authority and accountability | community-held language data and sensitive corpora |

## Case shelf: current adjacent patterns worth borrowing

This shelf is not a leaderboard. It is a pattern shelf: each case teaches a reusable habit for low-resource language work.

| Case/source | Pattern to borrow | Caution |
|---|---|---|
| [MMTEB](https://arxiv.org/abs/2502.13595) | multilingual embedding evaluation needs many tasks and languages | leaderboard rank still needs local validation |
| [SEA-BED](https://arxiv.org/abs/2508.12243) | regional embedding benchmarks can reveal ranking shifts hidden by global averages | machine-translated data may miss local linguistic properties |
| [AfriMTEB / AfriE5](https://arxiv.org/abs/2510.23896) | regional benchmark + adapted embedding model is a powerful combination | benchmark coverage still varies by task and language |
| [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) | speech evaluation should include multilingual and long-form tracks | ASR leaderboards may still not cover the target language |
| [Typhoon OCR](https://arxiv.org/abs/2601.14722) | document extraction can be language-specific, layout-aware, and compact | OCR success is document-type dependent |
| [AtlasOCR](https://arxiv.org/abs/2604.08070) | VLM fine-tuning + synthetic/real data can build OCR for an underserved variety | synthetic data still needs real-data evaluation |
| [Lighteval](https://huggingface.co/docs/lighteval/index) | sample-level evaluation output helps debug small evaluations | tool does not replace native judgment |
| [TRL v1](https://huggingface.co/blog/trl-v1) | post-training methods can be grouped by supervision signal | method availability is not route justification |
| [Unsloth GGUF export](https://unsloth.ai/docs/basics/inference-and-deployment/saving-to-gguf) | export is part of the lifecycle, not an afterthought | conversion can change behavior |
| [CARE Principles](https://datascience.codata.org/articles/10.5334/dsj-2020-043) | data governance should center collective benefit and authority | not every dataset should be open |

### Pattern: regional benchmark before regional model claim

A regional benchmark can be more useful than a broad multilingual score. SEA-BED and AfriMTEB both point to the same lesson: language families, scripts, domains, and human-vs-machine construction choices can change the practical ranking of embedding models.

Borrow this pattern when:

- a target language is not well represented in global benchmarks;
- RAG is a likely route;
- several related languages share scripts or domains;
- a community wants reusable evaluation infrastructure before model training.

### Pattern: OCR as language model work

Typhoon OCR and AtlasOCR show that OCR for underrepresented languages is not merely “run a general OCR engine.” It may require VLM adaptation, document-type analysis, synthetic generation, layout reconstruction, and post-OCR correction.

Borrow this pattern when:

- source material exists mostly as scanned books, forms, PDFs, or images;
- ordinary OCR fails on script or layout;
- text data scarcity is partly a document-extraction problem;
- the project can evaluate extraction errors before scaling.

### Pattern: post-training is not one thing

TRL, PEFT, and Unsloth point to a practical stack:

| Layer | Practical role |
|---|---|
| TRL | post-training method surface: SFT, DPO, GRPO, reward-related workflows |
| PEFT | adapter methods that reduce trainable parameters and artifact size |
| Unsloth | practical notebooks, speedups, model-family guides, GGUF/export workflows |
| Lighteval | evaluation and sample-level inspection |
| HF Hub cards | public documentation and release metadata |

The reusable habit is to keep the route decision separate from the tool decision. A project should be able to say: “The observed failure is X; the chosen route is Y; the implementation tool is Z; the pass/fail gate is W.”

### Pattern: public artifacts can be smaller than models

Many useful outputs are not model weights:

| Artifact | Why it matters |
|---|---|
| native micro-eval | lets future projects measure improvement |
| script policy | prevents mixed-script confusion |
| tokenizer cost report | helps model selection |
| OCR correction dataset | turns documents into future corpus material |
| ASR transcription policy | supports speech-first work |
| dataset card | explains source and risk |
| model card | constrains public claims |
| private benchmark protocol | protects evaluation from contamination |
| release-mode matrix | respects rights and governance |

### Pattern: culture is an evaluation dimension

Everyday-knowledge and culture-aware evaluation work, including [SemEval-2026 Task 7](https://arxiv.org/abs/2605.02601), reinforces a key low-resource lesson: a model can be linguistically fluent and still culturally wrong. Case studies should therefore record not only language accuracy, but also local assumptions, register, names, institutions, and script expectations.

## Read cases as warnings as much as recipes

Case studies are useful because they show project shapes. They are dangerous when they are copied as recipes without matching the language, script, data, compute, and evaluation conditions.

| What a case can teach | What it cannot prove |
|---|---|
| A plausible project route | That the same route will work for your language |
| Useful sources and tools | That those sources are clean for your target variety |
| Documentation habits | That the model is community-ready |
| Evaluation design ideas | That the benchmark captures your user needs |
| Release modes | That public release is appropriate for your data |
| Failure patterns | That a reported success has no hidden regressions |

A case is most valuable when it helps you ask a better question. For example, a successful multilingual instruction project may teach collection and validation habits; an OCR project may teach correction-cost estimation; a LoRA/QLoRA low-resource project may teach base-model and tokenizer sensitivity; an open recipe project may teach reproducibility discipline.

### Failure patterns to borrow from case reading

| Pattern seen in cases | Practical lesson |
|---|---|
| Strong benchmark, weak naturalness | Keep native review separate from automatic score |
| Good short QA, poor long-form text | Evaluate composition, not only extraction |
| Multilingual model claims broad coverage | Test the exact language, script, and variety |
| Adapter works before export but fails after packaging | Add export regression |
| Synthetic examples look fluent | Keep source lineage and review status visible |
| Public data exists but rights are unclear | Consider recipe-only or gated release |
| Model works in one script | Do not imply support for all scripts |
| Related-language transfer helps | Also check related-language drift |

When reading papers or model cards, record the negative space: what was not evaluated, what scripts were absent, what domain was narrow, what compute was assumed, what data could not be redistributed, and what failure examples were shown.

### Case-card questions for a low-resource project lead

| Question | Why it matters |
|---|---|
| What was the actual target language/variety/script? | Prevents misleading generalization |
| What did the base model already know? | Separates adaptation from discovery |
| What data was human-reviewed? | Distinguishes candidate material from reliable training data |
| What was held out before training? | Protects evaluation from leakage |
| What did the model get worse at? | Reveals hidden trade-offs |
| What artifact was released? | Distinguishes model, adapter, dataset, recipe, and benchmark |
| What would not transfer to another language? | Prevents cargo-culting |

The best case shelf is not a leaderboard. It is a map of choices, trade-offs, and failure checks.

## Case-study reading for failure patterns

Use case studies as pattern libraries, not as recipes to copy. A case becomes useful when it helps you name a risk in your own project: scarce review capacity, weak tokenizer support, synthetic drift, OCR noise, leaderboard mismatch, runtime fragility, or overbroad release claims.

| When a case shows... | Borrow this | Do not borrow this |
|---|---|---|
| a compact model performing well | the evaluation habit and documentation style | the assumption that parameter size alone solves your language |
| a synthetic-data workflow | the review and filtering gates | the synthetic volume without the validation loop |
| an open recipe project | the artifact trail: code, data, model, eval | the claim that recipe openness proves language adequacy |
| a multilingual benchmark | the contrast items and reporting format | the belief that benchmark coverage equals community fit |
| an OCR or ASR pipeline | the staged correction workflow | raw extracted text without sample audit |
| a regional or community project | the governance and speaker involvement pattern | the idea that another community's consent model transfers automatically |

### Questions to ask every resource shelf item

| Question | Why it matters |
|---|---|
| What exact decision does this source improve? | prevents link collecting from becoming a substitute for project work |
| Is the source about data, model behavior, evaluation, tooling, or governance? | keeps the guide from mixing evidence types |
| What would be unsafe to generalize from it? | prevents overclaiming from a strong but narrow case |
| Does it include enough artifacts to inspect? | code, data, model cards, dataset cards, and eval reports are more useful than claims alone |
| What failure pattern does it help name? | makes the case reusable even when the language or model family differs |

A good case shelf should leave the reader with a sharper question, not merely a longer reading list. If a source does not help diagnose, choose, evaluate, or document a route, park it until it does.

## Appendix A: Case reading template

```yaml
case_reading:
  case_name: <name>
  project_type: <instruction-data-or-data-hub-or-slm-or-speech-or-governance-or-recipe>
  target_languages:
    - <language-or-region>
  scripts:
    - <script-or-unknown>
  data_sources:
    - <source-type>
  validation_method: <method>
  evaluation_method: <method>
  release_artifacts:
    - <dataset-or-model-or-code-or-paper-or-demo>
  transferable_lessons:
    - <lesson>
  not_directly_transferable:
    - <constraint>
  useful_links:
    - <url>
```

---

## Appendix B: Not-a-leaderboard checklist

Before using a case as evidence, ask:

| Question | Why |
|---|---|
| Is the task similar to mine? | MT success may not imply chat success |
| Is the language context similar? | scripts, speakers, domains differ |
| Is the scale similar? | large projects may rely on unavailable resources |
| Are artifacts released? | paper-only methods are harder to reuse |
| Is evaluation native-reviewed? | automatic scores may miss language quality |
| Is data synthetic? | review process matters |
| Are rights documented? | reuse may be limited |
| Are limitations stated? | honest model cards are more useful |
| Is the case about tooling, data, model, benchmark, or governance? | learn the right lesson |

---

## Appendix C: Project-to-case map

```yaml
project_to_case_map:
  if_need_multilingual_instruction_data:
    read:
      - Aya
      - Tulu_3
  if_need_single_language_multiscript_sft:
    read:
      - Konkani_LLM
  if_need_data_pipeline:
    read:
      - IndicLLMSuite
      - SEACrowd
  if_need_community_process:
    read:
      - Masakhane
      - CARE
      - TK_Labels
  if_need_small_model_route:
    read:
      - InkubaLM
      - SabiYarn
  if_need_speech_route:
    read:
      - Common_Voice
      - FLEURS
      - MMS
  if_need_open_recipe:
    read:
      - Tulu_3
      - Open_R1
      - OLMo
      - LLM360
```

---

## Appendix D: Claims to avoid when citing cases

Avoid:

- “Project X proves this route always works.”
- “Model Y supports all languages in region Z.”
- “A high score on one task means the language is solved.”
- “Synthetic data is enough because a large project used it.”
- “Open weights make the release reproducible.”
- “Community-led work means one reviewer is enough.”
- “A regional benchmark covers every variety.”
- “A compact model is always better for low-resource languages.”

Prefer:

- “This case illustrates one way to handle \<bottleneck\>.”
- “This project is useful for its data pipeline, not necessarily its model architecture.”
- “This release is helpful because it documents limitations.”
- “This benchmark shows how to structure evaluation, but local tasks still need review.”
- “This project suggests a route to try, not a guarantee.”

---

## Appendix E: What to borrow vs what not to borrow

| Case family | Borrow | Do not blindly borrow |
|---|---|---|
| Aya | fluent-speaker seed data, multilingual task taxonomy, evaluation discipline | broad templated scaling without local review |
| Konkani | script-aware SFT, multi-script benchmark thinking, synthetic audit | assuming teacher-model competence equals correctness |
| IndicLLMSuite | data pipeline, dedup/filtering, source diversity | treating national-scale infrastructure as a small-project requirement |
| SEACrowd | regional resource hub, benchmark-first framing | assuming region-level coverage means all varieties are solved |
| Masakhane | participatory research, distributed community | reducing community work to unpaid annotation |
| InkubaLM/SabiYarn | compact model route, task-focused evaluation | choosing small models without tokenizer/data diagnosis |
| AmericasNLP | education-centered tasks, Indigenous-language evaluation | treating shared-task data as enough for community deployment |
| Common Voice/FLEURS/MMS | speech-first route, validation workflow | assuming benchmark speech matches local speech |
| Tülu/Open R1/OLMo/LLM360 | open recipe, decontamination, lifecycle transparency | assuming open weights alone are sufficient |

---

## Appendix F: Case-study FAQ

### Should a small project try to copy Aya?

Not at full scale. Copy the structure: fluent-speaker seed data, documented annotation, careful task categories, controlled scaling, and separate evaluation.

### Should every low-resource language project use synthetic data?

No. Synthetic data is often useful, but it is not automatically safe. It should be generated in small batches, reviewed, and kept separate from final evaluation.

### Is a compact model better for low-resource languages?

Not automatically. Compact models are easier to train and deploy, but performance depends on tokenizer behavior, corpus quality, base-language coverage, and evaluation.

### Is a regional benchmark enough?

No. A regional benchmark is useful infrastructure, but a specific project still needs target-language, script, variety, and task-specific evaluation.

### Is RAG a replacement for fine-tuning?

No. RAG can solve missing context, document grounding, and terminology access. It does not by itself solve weak language generation, script drift, tokenizer problems, or cultural mismatch.

### Is open-weight release enough?

No. A useful release should include data summary, recipe, tokenizer, evaluation, known failures, limitations, and contact information where possible.

### Can an LLM judge replace native speakers?

Not for final low-resource language quality. It can help triage, draft criteria, or identify suspicious examples, but native or qualified bilingual review remains central.

---

## Appendix G: Source-note style for link-heavy reading shelves

When adding sources, prefer a sentence that says why the link matters.

Good:

```markdown
[Aya Dataset](https://aclanthology.org/2024.acl-long.620/) is useful for its fluent-speaker multilingual instruction-data workflow, not merely because it produced a model.
```

Less useful:

```markdown
[Aya Dataset](https://aclanthology.org/2024.acl-long.620/)
```

A link shelf should tell the reader what to do with the link: use it as a data-pipeline case, a benchmark case, a governance case, an adapter-release case, a speech route, or an open-recipe reference.

---

---

## Short summary

- Case studies are not leaderboards.
- Read cases by bottleneck: data, validation, script, speech, governance, fine-tuning, evaluation, release.
- Aya is useful for multilingual instruction data and participatory annotation.
- Konkani is useful for multi-script, synthetic SFT, and single-language benchmark thinking.
- IndicLLMSuite and SEACrowd are useful for data infrastructure.
- Masakhane is useful for community-led NLP.
- InkubaLM and SabiYarn are useful compact SLM references.
- Common Voice, FLEURS, and MMS are useful for speech-first routes.
- CARE and TK Labels are useful when language data is community-governed or sensitive.
- Tülu 3, Open R1, OLMo, and LLM360 are useful for release recipes and reproducibility.
- Copy the diagnosis and documentation habits, not just the model choice.
