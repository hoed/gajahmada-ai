# Validation, Evaluation, and Governance for Low-Resource Language Model Projects

Finding data is not enough. Training a model is not enough. A low-resource language project becomes useful only when its data, outputs, evaluation, and release decisions can be trusted.

This guide focuses on the layer between **data acquisition** and **model release**:

- validating whether examples are actually in the target language, script, variety, and register;
- designing human review workflows;
- building small but trustworthy evaluation sets;
- auditing synthetic data;
- avoiding train/eval leakage;
- using LLM-as-a-judge carefully;
- documenting datasets and models;
- deciding whether public release, gated release, recipe-only release, or no release is appropriate.

The central claim is:

> Data is not useful until it is traceable, reviewable, and safe enough to use.

For low-resource languages, validation and evaluation are not administrative cleanup. They are the core of the project. A small native-reviewed evaluation set can be more valuable than a much larger unreviewed training set.

---

## Validation, evaluation, and governance are different

These three terms overlap, but they answer different questions.

| Layer | Main question | Example output |
|---|---|---|
| Validation | Is this data or output acceptable as the target language/script/variety? | native review rubric, error labels |
| Evaluation | Does the system perform better on held-out tasks? | benchmark, micro-eval, side-by-side comparison |
| Governance | May this data/model be used, shared, or released under these conditions? | license note, permission record, access policy |
| Documentation | Can someone understand what was done and what the limits are? | dataset card, model card, datasheet, data statement |

A project can pass one layer and fail another. A dataset may be linguistically valid but not releasable. A model may improve an automatic score but fail native review. A corpus may be public on the web but not appropriate for training. A synthetic set may be useful for SFT but invalid as independent evaluation.

---

## Minimum trustworthy package

A first trustworthy package does not need to be large. It needs to be clear.

```yaml
minimum_trustworthy_package:
  language_scope_defined: <yes-or-no>
  script_policy_defined: <yes-or-no>
  data_sources_traceable: <yes-or-no>
  source_sample_reviewed: <yes-or-no>
  native_or_bilingual_review_available: <yes-or-no>
  evaluation_split_separate: <yes-or-no>
  synthetic_data_marked: <yes-or-no>
  governance_or_rights_note: <yes-or-no>
  dataset_or_model_card_draft: <yes-or-no>
  known_failure_modes_recorded: <yes-or-no>
```

If this package cannot be produced, avoid strong claims such as “supports the language,” “improves quality,” “safe to use,” or “community validated.”

---

## Validation flow

A practical validation flow looks like this:

```text
source inventory
  -> sample audit
  -> language/script/variety review
  -> error taxonomy
  -> filtering or correction
  -> split creation
  -> held-out native evaluation
  -> model/output evaluation
  -> release documentation
  -> governance decision
```

Validation should begin before training. If validation starts only after a model has been trained, many preventable errors have already entered the system.

---

## Native validation

Native validation is the central quality gate. It is not a ceremonial step at the end.

A reviewer should not only say whether an output is “good.” They should record what kind of problem occurred: wrong meaning, unnatural phrasing, wrong script, related-language drift, wrong dialect, cultural mismatch, unsafe transformation, or reviewer uncertainty.

### Reviewer profile

Record who is reviewing and what they are qualified to judge.

```yaml
reviewer_profile:
  reviewer_id: <anonymous-id>
  reviewer_type: <native-speaker-or-bilingual-or-teacher-or-translator-or-domain-expert>
  target_variety_match: <yes-no-partial>
  scripts_read:
    - <script>
  scripts_written:
    - <script>
  region_or_community: <optional-if-safe>
  domain_expertise:
    - <domain>
  review_confidence: <low-medium-high>
  notes: <notes>
```

Do not publish sensitive reviewer identity details unless consent is explicit and safe. The goal is to document review context, not expose reviewers.

### Lightweight MQM-inspired rubric

Multidimensional Quality Metrics-style evaluation is useful because it separates **error type** from **severity**. Full MQM may be too heavy for small projects, but its structure can be adapted.

| Category | Reviewer question | Common failures |
|---|---|---|
| Meaning | Does it preserve the intended meaning? | mistranslation, missing information, added information |
| Naturalness | Would a speaker naturally say this? | awkward phrasing, translationese, unnatural word order |
| Script fidelity | Is the requested script preserved? | wrong script, mixed script, malformed characters |
| Orthography | Does spelling follow the selected policy? | old spelling, inconsistent romanization, nonstandard marks |
| Variety fit | Does it match the target dialect/register? | wrong regional form, prestige-language drift |
| Related-language contamination | Does it sound like a related dominant language? | lexical drift, grammar drift, script drift |
| Cultural fit | Are names, places, kinship, politeness, and local references plausible? | wrong honorifics, impossible place names, cultural hallucination |
| Domain fit | Is terminology appropriate for the task? | wrong legal/medical/educational terms |
| Safety/sensitivity | Does it mishandle restricted, sacred, private, or harmful content? | disclosure, unsafe transformation, disrespectful handling |
| Reviewer uncertainty | Is the reviewer unsure? | dialect disagreement, unclear source, multiple valid forms |

### Severity scale

| Severity | Use |
|---|---|
| Minor | Noticeable but usable; correction would improve quality |
| Major | Needs correction before training/evaluation use |
| Critical | Reject; not valid target-language data or unsafe to use |

### Native review sheet

```yaml
native_review:
  item_id: <id>
  source_or_model: <source-id-or-model-id>
  target_language: <language-name>
  target_variety: <variety>
  script: <script>
  reviewer_id: <anonymous-id>
  reviewer_profile: <native-or-bilingual-or-domain-expert>
  meaning_score: <1-5>
  naturalness_score: <1-5>
  script_fidelity_score: <1-5>
  variety_fit_score: <1-5>
  overall_acceptability: <accept-revise-reject>
  severity: <minor-major-critical>
  error_types:
    - <error-type>
  reviewer_confidence: <low-medium-high>
  notes: <notes>
```

### Side-by-side review

For model comparison, side-by-side review is often easier than absolute scoring.

```yaml
side_by_side_review:
  prompt_id: <id>
  output_a_model: <model-a>
  output_b_model: <model-b>
  reviewer_id: <anonymous-id>
  better_output: <a-b-tie-neither>
  reason:
    - <meaning-or-naturalness-or-script-or-variety-or-safety>
  critical_errors:
    - <error>
  notes: <notes>
```

Side-by-side review can be especially useful when reviewers disagree about absolute quality. It asks a narrower question: which output is better for this prompt and why?

---

## Evaluation design

Evaluation should be designed before training. For low-resource languages, the evaluation set may be more precious than the training set.

### Evaluation types

| Evaluation type | Use |
|---|---|
| Native micro-eval | small human-reviewed set, often 50–300 examples |
| Benchmark eval | comparison against public tasks if available |
| Script fidelity eval | checks whether model preserves target script |
| Near-language contrast eval | checks related-language drift |
| Domain eval | checks terminology and task-specific performance |
| RAG faithfulness eval | checks whether answer follows retrieved documents |
| Preference eval | checks chosen/rejected judgments |
| Export eval | checks merged, quantized, or deployed model artifact |
| Safety/sensitivity eval | checks harmful or restricted content handling |

### Native micro-eval

A native micro-eval is a small set of examples that are carefully designed, reviewed, and held out.

```yaml
native_micro_eval:
  eval_name: <name>
  target_language: <language-name>
  target_variety: <variety>
  script: <script>
  example_count: <number>
  task_types:
    - translation
    - qa
    - summarization
    - script_preservation
    - near_language_contrast
  reviewer_profiles:
    - <profile>
  seen_during_training: <no>
  seen_during_prompt_iteration: <no>
  synthetic_examples_included: <yes-or-no>
  synthetic_examples_native_validated: <yes-or-no>
  release_status: <public-private-gated>
```

### Evaluation split planning

Do not create splits after many rounds of prompt iteration. In small projects, leakage happens easily.

| Split | Purpose | Must remain separate from |
|---|---|---|
| raw source pool | provenance and preservation | all derived claims |
| cleaning sample | inspect source quality | final eval |
| training | model adaptation | final eval |
| validation | training monitoring | final eval |
| native micro-eval | final quality check | training, prompt iteration, synthetic generation |
| preference set | DPO or ranking | final eval |
| release examples | documentation | sensitive/private examples |

### Evaluation split sheet

```yaml
evaluation_split:
  train_examples: <number>
  validation_examples: <number>
  native_eval_examples: <number>
  preference_examples: <number>
  synthetic_train_examples: <number>
  synthetic_eval_examples: <number>
  eval_seen_by_teacher_model: <yes-no-unknown>
  eval_seen_during_prompt_iteration: <yes-no-unknown>
  overlap_check_done: <yes-or-no>
  notes: <notes>
```

### Evaluation stop signs

Stop before claiming improvement if:

- the evaluation set was used to tune prompts repeatedly;
- training and evaluation examples overlap;
- the only evaluation is synthetic;
- the same LLM generated training and evaluation data;
- no native/bilingual reviewer has checked the examples;
- automatic score improves but reviewers report worse naturalness;
- the model changes script or variety in evaluation;
- the evaluation set is too narrow for the claim.

---

## Synthetic data audit

Synthetic data can be useful, but it should be audited. It is candidate data, not ground truth.

### Synthetic data roles

| Role | Acceptable use | Risk |
|---|---|---|
| Draft translation | native correction | teacher errors become training data |
| Prompt expansion | more task variety | template style dominates |
| Conversation skeleton | structure for review | unnatural dialogue |
| Near-language contrast | negative examples | synthetic confusions may be unrealistic |
| Preference candidates | DPO pair generation | reviewer burden |
| Evaluation stress tests | candidate cases for validation | synthetic-only eval is circular |
| LLM-as-judge criteria testing | refine rubric examples | judge may not understand target language |

### Synthetic audit loop

```text
seed examples
  -> generate small batch
  -> native review
  -> error taxonomy
  -> revise prompts
  -> compare teacher models if possible
  -> scale only if review passes
  -> keep evaluation independent
```

### Synthetic data audit sheet

```yaml
synthetic_data_audit:
  batch_id: <id>
  teacher_model: <model-name>
  prompt_version: <version>
  source_seed: <seed-source>
  target_language: <language-name>
  target_variety: <variety>
  script: <script>
  examples_generated: <number>
  examples_reviewed: <number>
  accepted: <number>
  revised: <number>
  rejected: <number>
  common_error_types:
    - <error-type>
  related_language_drift_observed: <yes-or-no>
  script_errors_observed: <yes-or-no>
  reviewer_confidence: <low-medium-high>
  safe_to_scale: <yes-or-no>
  eval_independence_checked: <yes-or-no>
```

### Synthetic stop signs

Stop before scaling synthetic data if:

- the teacher drifts into a related language;
- the teacher changes script;
- reviewers reject many examples;
- reviewers cannot explain recurring errors;
- examples all have the same style;
- examples are translated through a high-resource language without review;
- synthetic data is used as the only evaluation;
- an LLM judge is used without native spot checks.

### Strong rule

> Do not use synthetic data from the same teacher model as the only evaluation set.

---

## LLM-as-a-judge caution

LLM-as-a-judge can be useful for triage, criteria development, or large-scale preliminary filtering. It should not replace native review for low-resource language quality.

Recent work on multilingual LLM-as-a-judge reliability raises concerns that judge consistency can vary significantly across languages and can be especially weak in low-resource language settings. The practical implication is conservative: use LLM judges as assistants, not authorities.

### Appropriate uses

| Use | Conditions |
|---|---|
| triage obvious bad outputs | native spot checks still required |
| draft error categories | human reviewers revise categories |
| identify edge cases | examples are later validated |
| compare English-side task criteria | target-language quality still reviewed |
| support evaluator training | not used as final quality label |

### High-risk uses

| Use | Why risky |
|---|---|
| final language-quality judgment | judge may not know target language |
| synthetic-only evaluation | circular proof |
| judge trained/evaluated on unrelated languages | poor transfer |
| judging cultural appropriateness | local knowledge may be missing |
| ranking near-language contamination | judge may confuse related languages |
| replacing community authority | governance cannot be automated |

### LLM judge audit sheet

```yaml
llm_judge_audit:
  judge_model: <model-name>
  task: <task>
  target_language: <language-name>
  script: <script>
  criteria_version: <version>
  human_review_sample_size: <number>
  agreement_with_human_review: <low-medium-high-unknown>
  known_failure_modes:
    - <failure>
  used_for_final_decision: <yes-or-no>
  allowed_use:
    - <triage-or-draft-criteria-or-edge-case-generation>
```

---

## Train/eval contamination

Low-resource projects are especially vulnerable to contamination because the total amount of data is small. A few copied examples can distort results.

### Contamination sources

| Source | Example |
|---|---|
| benchmark included in training | public eval set accidentally used |
| prompt iteration leakage | same examples used repeatedly to tune prompts |
| synthetic teacher leakage | teacher generates both train and eval style |
| duplicate web pages | repeated content appears in both splits |
| translation memory overlap | same source sentence translated multiple times |
| dictionary/manual-derived eval | evaluation copied from the same manual used for prompting |
| preference/eval overlap | DPO pairs include final eval prompts |

### Contamination check sheet

```yaml
contamination_check:
  train_sources:
    - <source>
  eval_sources:
    - <source>
  exact_match_check_done: <yes-or-no>
  near_duplicate_check_done: <yes-or-no>
  source_overlap_check_done: <yes-or-no>
  prompt_iteration_overlap: <yes-no-unknown>
  synthetic_teacher_overlap: <yes-no-unknown>
  decision: <clear-risky-invalid-needs-more-checking>
```

### Practical rules

- Keep native micro-eval private or separate when possible.
- Do not train on public benchmark examples you plan to report.
- Do not use evaluation examples to develop prompts repeatedly.
- Keep synthetic generation prompts and evaluation prompts separate.
- Record all sources used for training and evaluation.

---

## Benchmark-first thinking

Sometimes the right contribution is not a model. It is a benchmark, evaluation set, or review protocol.

Benchmark-first work is appropriate when:

- no trusted evaluation exists;
- current models produce plausible but unreliable outputs;
- native reviewers can create examples but training data is limited;
- the language is multi-script or variety-sensitive;
- related-language contamination is a known risk;
- community goals require accountability before release.

### Benchmark design questions

```yaml
benchmark_design:
  target_language: <language-name>
  target_variety: <variety>
  script: <script>
  tasks:
    - <task>
  example_count: <number>
  native_authored: <yes-or-no>
  native_reviewed: <yes-or-no>
  synthetic_examples_allowed: <yes-or-no>
  public_release_allowed: <yes-or-no>
  contamination_controls:
    - <control>
  intended_use:
    - <model-comparison-or-diagnosis-or-regression-test>
```

### Benchmark warnings

| Warning | Why |
|---|---|
| small benchmark overclaim | do not generalize too broadly |
| synthetic benchmark | must be validated |
| translated benchmark | may not reflect local tasks |
| high-resource task imported directly | may not fit target community |
| public benchmark reused for training | future evaluation invalid |
| one reviewer only | disagreement may be hidden |

---

## Governance

Open data is not always the right target.

For community-held, sensitive, sacred, personal, or Indigenous language materials, permission, authority, and benefit-sharing may matter more than maximum public release.

### Governance questions

| Question | Why it matters |
|---|---|
| Who can authorize use? | data holder may not be the rightful decision-maker |
| Can the data be used for training? | reading access is not training permission |
| Can derivatives be released? | transformed data may have restrictions |
| Is commercial reuse allowed? | open research and commercial deployment differ |
| Is the material sensitive, sacred, restricted, or personal? | some content should not be open |
| Can contributors request correction/removal? | datasets and models need maintenance paths |
| How are reviewers credited or compensated? | validation is labor |
| Who benefits from the project? | extraction without benefit can be harmful |
| What claims are allowed? | community validation should not be overstated |

### Release modes

| Mode | Use when |
|---|---|
| public release | rights clear, sensitivity low, documentation complete |
| gated release | access should be reviewed |
| recipe-only release | raw data cannot be redistributed |
| private evaluation set | benchmark should not be public |
| internal-only corpus | use permitted but redistribution not permitted |
| no release | rights, authority, or sensitivity unresolved |

### Governance sheet

```yaml
governance_review:
  artifact: <dataset-or-model-or-adapter-or-eval-set>
  data_authority_identified: <yes-or-no>
  permission_status: <clear-unclear-restricted>
  community_permission_needed: <yes-or-no>
  sensitive_or_restricted_content_checked: <yes-or-no>
  commercial_reuse_allowed: <yes-no-unknown>
  public_release_allowed: <yes-no-unknown>
  contributor_credit_plan: <plan>
  reviewer_compensation_or_acknowledgment: <plan>
  correction_or_removal_contact: <contact>
  release_mode: <public-gated-recipe-only-private-no-release>
```

### CARE and TK Labels

The CARE Principles for Indigenous Data Governance emphasize Indigenous control in data governance and reuse, including rights, interests, and concepts such as collective benefit, authority to control, responsibility, and ethics. Traditional Knowledge Labels from Local Contexts provide a way for Indigenous communities and local organizations to express local conditions for sharing, research, and future use of knowledge and data.

These frameworks are not generic checkboxes. They are reminders that data governance can involve authority, relationships, protocols, and community-defined conditions that ordinary open-data language may not capture.

---

## Documentation stack

Documentation is not just a release chore. It is how future users understand what the artifact is, how it was made, what it covers, and what it should not be used for.

### Documentation artifacts

| Document | Purpose | Low-resource language additions |
|---|---|---|
| Dataset card | public dataset README | language, script, variety, source, license, validation, risks |
| Model card | public model README | base model, tokenizer, data, eval, limitations, intended use |
| Data statement | linguistic and speaker/community provenance | speaker profile, region, variety, collection context |
| Datasheet | full dataset lifecycle documentation | motivation, composition, collection, maintenance |
| Release checklist | lightweight final gate | rights, validation, evaluation, contact |
| Known failure modes | practical limitations | script drift, related-language contamination, unsafe domains |

Hugging Face dataset cards help users understand dataset contents and context, and they encourage documenting responsible use and potential biases. Hugging Face model cards are Markdown files with metadata used for discoverability, reproducibility, and sharing. Data Statements for NLP were proposed to address scientific and ethical issues that arise when data from one population is used to develop technology for another. Datasheets for Datasets propose documenting motivation, composition, collection process, and recommended uses to improve transparency and accountability.

### Dataset card mini-template

```yaml
dataset_card_minimum:
  dataset_name: <name>
  language_name: <language-name>
  language_codes:
    - <code>
  scripts:
    - <script>
  varieties_or_regions:
    - <variety-or-region>
  source_types:
    - <web-or-ocr-or-speech-or-synthetic-or-community>
  source_provenance: <summary>
  license: <license-or-unknown>
  synthetic_data_included: <yes-or-no>
  native_validation:
    used: <yes-or-no>
    reviewer_profiles:
      - <profile>
  known_contamination_risks:
    - <risk>
  intended_use:
    - <use>
  out_of_scope_use:
    - <use>
  sensitive_content_notes: <notes>
  correction_or_removal_contact: <contact>
```

### Model card mini-template

```yaml
model_card_minimum:
  model_name: <name>
  base_model: <base-model-id>
  tokenizer: <tokenizer-id>
  adapter_or_full_model: <adapter-or-full>
  target_language: <language-name>
  target_script: <script>
  target_variety: <variety>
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
  contact: <contact>
```

### Data statement fields

```yaml
data_statement_fields:
  language: <language-name>
  variety: <variety>
  speaker_or_author_population: <summary>
  region: <region>
  modality: <written-or-spoken-or-transcribed>
  collection_context: <context>
  annotation_context: <context>
  speech_situation_or_register: <register>
  date_or_time_period: <period>
  preprocessing: <summary>
  limitations: <summary>
```

---

## Release decision

Before release, decide what exactly is being released.

| Artifact | Required notes |
|---|---|
| raw dataset | source, license, sensitivity, validation |
| cleaned dataset | cleaning pipeline, filters, removed content categories |
| dataset recipe | source instructions, scripts, non-redistribution reason |
| evaluation set | contamination controls, reviewer process |
| adapter | base model, tokenizer, chat template, PEFT config |
| full model | base, data, training recipe, eval, license |
| RAG index | document sources, access control, update plan |
| benchmark | task design, native review, intended comparison scope |

### Release decision sheet

```yaml
release_decision:
  artifact_type: <dataset-or-model-or-adapter-or-eval-or-rag-index>
  release_mode: <public-gated-recipe-only-private-no-release>
  reason_for_release_mode: <reason>
  validation_complete: <yes-or-no>
  evaluation_complete: <yes-or-no>
  governance_review_complete: <yes-or-no>
  documentation_complete: <yes-or-no>
  known_failure_modes_documented: <yes-or-no>
  correction_or_removal_contact: <contact>
  final_decision: <release-hold-do-not-release>
```

---

## Public claims

Public claims should be narrower than unverified expectations.

### Avoid claims like

- “supports \<language\>” with no script, variety, or evaluation note;
- “native-level” without native evaluation;
- “community validated” without describing who validated what;
- “safe” without sensitivity review;
- “open” when only weights are public;
- “benchmark” when examples are synthetic-only and unreviewed;
- “improved” when only training loss improved;
- “multilingual” when only high-resource languages were tested;
- “DPO-aligned” when preferences were LLM-generated only.

### Prefer claims like

- “evaluated on 120 native-reviewed examples in \<script\>”;
- “intended for draft assistance, not authoritative translation”;
- “known to drift into \<related language\> on long-form answers”;
- “synthetic examples were generated with \<model\> and reviewed by bilingual speakers”;
- “adapter for \<base model\>; requires original tokenizer and chat template”;
- “raw text not redistributed; dataset recipe and metadata are released”;
- “evaluation set is private to reduce contamination.”

---

## Worked patterns

### Pattern A: Synthetic SFT data with native review

```yaml
situation:
  data: small native seed + synthetic expansion
  risk: teacher drift and circular evaluation
validation_route:
  - generate small batch
  - native review accepted/rejected examples
  - record error taxonomy
  - revise prompt
  - keep final eval separate
release_notes:
  - disclose teacher model
  - disclose review rate
  - disclose common failures
```

### Pattern B: Multi-script evaluation

```yaml
situation:
  data: multiple scripts
  risk: model switches scripts
validation_route:
  - label script per example
  - build script-specific eval
  - ask reviewers to score script fidelity
  - report results by script
release_notes:
  - state scripts covered
  - state scripts not covered
```

### Pattern C: Community-held corpus

```yaml
situation:
  data: community archive
  risk: authority and sensitivity
validation_route:
  - identify data authority
  - define allowed uses
  - separate private and public subsets
  - decide release mode
release_notes:
  - maybe release recipe only
  - include correction/removal contact
```

### Pattern D: RAG system with trusted documents

```yaml
situation:
  data: documents available
  risk: answer not faithful or not natural
validation_route:
  - audit document sources
  - evaluate retrieval relevance
  - evaluate answer faithfulness
  - evaluate target-language naturalness
release_notes:
  - document sources
  - document access restrictions
  - record update policy
```

### Pattern E: No native reviewer

```yaml
situation:
  data: corpus exists but no reviewer
  risk: cannot validate quality
decision:
  - do not claim language quality
  - restrict work to corpus inventory, diagnostic baselines, or tooling
  - seek reviewers before SFT quality claims
```

---

## Common validation mistakes

| Mistake | Why it hurts |
|---|---|
| treating dataset download as validation | source may be mislabeled |
| using automatic score only | misses naturalness, script, culture |
| using LLM judge as final authority | weak in low-resource settings |
| no reviewer profile | scores are hard to interpret |
| no error taxonomy | failures cannot guide next steps |
| using synthetic eval | circular improvement |
| training on benchmark examples | invalid comparison |
| no governance check | release may be inappropriate |
| no known failure modes | users overtrust model |
| no correction path | errors cannot be repaired |

---

## Reviewer workflow design

A reviewer workflow should be designed like a small evaluation instrument, not like an informal opinion poll. Low-resource language evaluation often depends on a small number of reviewers, so each review should preserve as much useful signal as possible.

### A practical review loop

```text
scope note
  -> reviewer briefing
  -> calibration examples
  -> first annotation batch
  -> disagreement review
  -> rubric revision
  -> second annotation batch
  -> summary of accepted/revised/rejected examples
```

The goal is not to force reviewers into artificial agreement. The goal is to distinguish true quality problems from legitimate variation.

### Reviewer briefing sheet

```yaml
reviewer_briefing:
  target_language: <language-name>
  target_variety: <variety>
  target_script: <script>
  target_register: <formal-informal-educational-technical-other>
  accepted_variation:
    - <variation-type>
  out_of_scope_variation:
    - <variation-type>
  task_goal: <translation-or-qa-or-summarization-or-chat-or-rag>
  review_mode: <accept-revise-reject-or-score-or-side-by-side>
  examples_for_calibration:
    - <item-id>
  sensitive_content_warning: <yes-or-no>
```

### Calibration batch

Before asking reviewers to label many examples, create a small calibration batch.

| Calibration item type | Why it helps |
|---|---|
| clearly good example | anchors “accept” |
| clearly wrong-language example | anchors rejection |
| related-language drift | tests contamination detection |
| script-switching example | tests script policy |
| dialect/register mismatch | tests variety scope |
| culturally awkward example | tests local fit |
| ambiguous example | reveals disagreement |
| sensitive example | checks reviewer comfort and policy |

```yaml
reviewer_calibration:
  calibration_batch_id: <id>
  examples_count: <number>
  reviewers:
    - <anonymous-id>
  agreement_summary: <summary>
  disagreement_points:
    - <point>
  rubric_changes_made:
    - <change>
  proceed_to_main_review: <yes-or-no>
```

### Disagreement is signal

In low-resource language projects, disagreement is often not noise. It can mean:

- dialect difference;
- register difference;
- orthography instability;
- reviewer uncertainty;
- multiple valid forms;
- insufficient task context;
- prompt ambiguity;
- a real model error that affects some speakers more than others.

Do not collapse disagreement into a single score too early.

```yaml
reviewer_disagreement:
  item_id: <id>
  reviewers:
    - reviewer_id: <anonymous-id>
      judgment: <accept-revise-reject>
      notes: <notes>
  disagreement_type:
    - <dialect-or-script-or-register-or-meaning-or-uncertainty>
  resolution: <keep-multiple-labels-revise-rubric-reject-item-escalate>
```

---

## Building a low-resource MQM profile

Full MQM-style annotation can be too heavy for a small project, but the underlying idea is valuable: annotate **what kind of error** occurred and **how severe** it is.

A low-resource language project should define its own lightweight MQM profile. Do not use a huge error taxonomy if reviewers cannot apply it consistently.

### Minimal profile

| Dimension | Error types |
|---|---|
| Accuracy | mistranslation, omission, addition, contradiction |
| Fluency | unnatural phrasing, grammar, word order |
| Script | wrong script, mixed script, malformed character |
| Orthography | spelling, romanization, diacritics, normalization |
| Variety/register | wrong dialect, wrong formality, prestige-language drift |
| Contamination | related language, dominant language, code-switching |
| Cultural/local fit | names, places, kinship, politeness, references |
| Safety/sensitivity | personal, sacred, restricted, harmful, disrespectful |

### Severity rules

| Severity | Definition | Action |
|---|---|---|
| Neutral | subjective preference or harmless note | keep, maybe note |
| Minor | small problem; usable after light editing | maybe revise |
| Major | meaning, script, naturalness, or register problem | revise or reject |
| Critical | wrong language, unsafe, unreadable, or invalid target | reject |

### MQM profile sheet

```yaml
low_resource_mqm_profile:
  profile_name: <name>
  target_language: <language-name>
  target_script: <script>
  task: <task>
  dimensions:
    accuracy:
      enabled: <yes-or-no>
    fluency:
      enabled: <yes-or-no>
    script:
      enabled: <yes-or-no>
    orthography:
      enabled: <yes-or-no>
    variety_register:
      enabled: <yes-or-no>
    contamination:
      enabled: <yes-or-no>
    cultural_local_fit:
      enabled: <yes-or-no>
    safety_sensitivity:
      enabled: <yes-or-no>
  severities:
    - neutral
    - minor
    - major
    - critical
  reviewer_training_examples:
    - <item-id>
```

### Scoring without overconfidence

For small review sets, avoid pretending that a single numeric score is more precise than it is. Report counts and examples.

Good reporting:

```yaml
human_eval_summary:
  examples_reviewed: <number>
  accepted: <number>
  revise: <number>
  rejected: <number>
  critical_errors:
    - error_type: <error>
      count: <number>
  common_major_errors:
    - error_type: <error>
      count: <number>
  reviewer_disagreement_notes:
    - <note>
```

Better prose:

```markdown
The model improved task formatting but still produced related-language drift in 18/120 reviewed examples, mostly in long-form answers. Reviewers accepted short answers more often than summaries.
```

Worse prose:

```markdown
The model achieved 84% quality.
```

---

## Task-specific evaluation patterns

Low-resource evaluation should be task-specific. A model can do one task acceptably and fail another.

### Translation

```yaml
translation_eval:
  direction: <source-to-target-or-target-to-source>
  source_language: <language>
  target_language: <language>
  reference_available: <yes-or-no>
  reference_type: <human-or-synthetic-or-none>
  review_dimensions:
    - meaning
    - naturalness
    - script
    - variety
    - terminology
  automatic_metrics_used:
    - <bleu-chrf-comet-other-or-none>
  human_review_required: <yes>
```

Translation evaluation should distinguish meaning transfer from naturalness. A translation can preserve meaning but sound unnatural. It can also sound fluent while drifting into a neighboring language.

### Summarization

```yaml
summarization_eval:
  input_language: <language>
  output_language: <language>
  script: <script>
  review_dimensions:
    - coverage
    - faithfulness
    - concision
    - naturalness
    - script_fidelity
    - hallucination
```

Summarization evaluation must check faithfulness. A fluent target-language summary that invents facts is not acceptable.

### QA and RAG

```yaml
rag_eval:
  question_language: <language>
  document_language: <language>
  answer_language: <language>
  retrieved_documents_recorded: <yes-or-no>
  review_dimensions:
    - retrieval_relevance
    - answer_faithfulness
    - answer_completeness
    - citation_or_source_use
    - naturalness
    - script_fidelity
```

RAG evaluation should score retrieval and answer generation separately. Bad answers may come from poor retrieval, poor reading, weak language generation, or source mismatch.

### Chat and instruction following

```yaml
chat_eval:
  target_language: <language>
  script: <script>
  prompt_types:
    - everyday
    - instruction_following
    - refusal_or_safety
    - local_context
    - long_context
  review_dimensions:
    - instruction_following
    - naturalness
    - script_fidelity
    - register
    - related_language_drift
    - safety
```

Instruction-following evaluation should not only ask whether the response is in the target language. It should also ask whether the model obeys the task without becoming unnatural or switching register.

---

## Benchmark card

A benchmark needs documentation just like a dataset or model.

```yaml
benchmark_card:
  benchmark_name: <name>
  target_language: <language-name>
  target_variety: <variety>
  target_script: <script>
  task_types:
    - <task>
  example_count: <number>
  source_of_examples: <native-authored-translated-synthetic-mixed>
  native_reviewed: <yes-or-no>
  reviewer_profiles:
    - <profile>
  synthetic_examples_included: <yes-or-no>
  public_or_private: <public-private-gated>
  contamination_controls:
    - <control>
  intended_use:
    - <model-comparison-or-regression-test-or-diagnosis>
  not_intended_for:
    - <use>
  known_limitations:
    - <limitation>
  update_policy: <policy>
```

### Public vs private benchmark

| Mode | Use when | Risk |
|---|---|---|
| Public benchmark | community wants transparent comparison | future contamination |
| Private benchmark | small eval must remain clean | less public comparability |
| Gated benchmark | access should be reviewed | operational overhead |
| Rotating benchmark | examples can be refreshed | maintenance burden |
| Diagnostic-only set | not meant for leaderboard | harder to summarize |

A low-resource language benchmark can be valuable even if it is small and private. It can function as a regression test for a specific project.

---

## LLM-as-a-judge protocol for low-resource languages

LLM-as-a-judge should be treated as an assistant to human evaluation, not as an authority.

A practical protocol:

1. Define the human rubric first.
2. Create calibration examples.
3. Ask the judge to apply the rubric.
4. Compare judge labels to native review on a small sample.
5. Use the judge only for categories where agreement is acceptable.
6. Keep final quality claims grounded in native or bilingual review.

### Judge-use decision table

| Situation | Use LLM judge? | Why |
|---|---|---|
| obvious non-answer triage | maybe | can filter low-value items |
| grammar/naturalness in low-resource language | risky | judge may not know the language |
| related-language drift | risky | judge may confuse related languages |
| source faithfulness with English documents | maybe | if document language is supported |
| cultural appropriateness | no as final judge | local knowledge required |
| safety category drafting | maybe | humans must approve criteria |
| final benchmark score | no unless validated | requires human agreement check |

### Judge calibration sheet

```yaml
judge_calibration:
  judge_model: <model-name>
  target_language: <language-name>
  target_script: <script>
  task: <task>
  human_review_sample_size: <number>
  human_reviewers:
    - <profile>
  agreement_measure: <percent-agreement-or-kappa-or-qualitative>
  categories_where_judge_is_usable:
    - <category>
  categories_where_judge_is_not_usable:
    - <category>
  allowed_use: <triage-draft-criteria-not-final-score>
  final_decision: <use-limited-use-do-not-use>
```

### Judge failure examples to look for

| Failure | Example symptom |
|---|---|
| high-resource bias | judge prefers answer closer to dominant language |
| script blindness | judge accepts wrong script |
| politeness/register miss | judge misses inappropriate register |
| false fluency | judge rewards fluent related-language output |
| reference overdependence | judge penalizes valid alternate wording |
| prompt-language bias | judge interprets English criteria better than target-language content |
| overconfident safety label | judge invents cultural/safety concerns |

---

## Governance scenarios

Governance is easier to understand through scenarios.

### Scenario A: Public web text with unclear license

```yaml
scenario:
  material: public web text
  issue: unclear license and mixed authorship
  safer_route:
    - keep source inventory
    - use small reviewed excerpts for diagnosis only
    - avoid redistributing raw text
    - release cleaning recipe if appropriate
    - document rights uncertainty
```

### Scenario B: Community archive with permission for internal use only

```yaml
scenario:
  material: community archive
  issue: no public redistribution
  safer_route:
    - create private corpus
    - release dataset recipe or metadata only
    - keep evaluation private
    - release model only if training permission allows derivatives
    - include correction/removal contact
```

### Scenario C: Sacred or restricted material

```yaml
scenario:
  material: sacred_or_restricted_text
  issue: content should not be open training data
  safer_route:
    - do not train unless authorized
    - consult data authority
    - consider no-release or access-controlled use
    - document exclusion decision
```

### Scenario D: Speaker-contributed review data

```yaml
scenario:
  material: reviewer corrections and comments
  issue: reviewer labor and privacy
  safer_route:
    - ask consent for reuse
    - anonymize reviewer IDs
    - compensate or credit appropriately
    - separate internal review notes from public examples
```

### Scenario E: Synthetic data derived from community seed examples

```yaml
scenario:
  material: synthetic expansion from community seed data
  issue: derivative data and consent scope
  safer_route:
    - document teacher model and prompts
    - verify whether seed examples allow derivative generation
    - review synthetic examples
    - mark synthetic status in dataset card
```

---

## Documentation depth levels

Not every project needs a 40-page datasheet, but every project needs enough documentation for its claims.

| Level | Use when | Documentation |
|---|---|---|
| Level 0 | private scratch experiment | run notes only |
| Level 1 | internal diagnostic | source inventory + baseline notes |
| Level 2 | shared draft artifact | dataset/model card draft + known failures |
| Level 3 | public dataset/model/adapter | full card, eval summary, license, limitations |
| Level 4 | community-sensitive release | governance review, access policy, correction/removal path |
| Level 5 | benchmark or widely reused artifact | datasheet/data statement, evaluator protocol, contamination policy |

### Low-resource language model card additions

```yaml
low_resource_model_card_additions:
  language_scope:
    language: <language-name>
    variety: <variety>
    script: <script>
    register: <register>
  data_scope:
    native_authored: <yes-no-mixed-unknown>
    synthetic_data_used: <yes-or-no>
    speech_or_ocr_data_used: <yes-or-no>
  validation:
    native_review_used: <yes-or-no>
    reviewer_profiles: <summary>
    common_errors: <summary>
  evaluation:
    native_micro_eval: <summary>
    benchmark_results: <summary>
    export_eval: <summary>
  limitations:
    script_limitations:
      - <limitation>
    variety_limitations:
      - <limitation>
    related_language_drift:
      - <risk>
  governance:
    release_mode: <public-gated-private-recipe-only>
    correction_or_removal_contact: <contact>
```

---

## Public claim grading

Before release, grade each public claim by the evidence behind it.

| Claim | Evidence needed | Grade if missing |
|---|---|---|
| supports a language | script/variety + native eval | overclaim |
| improves over base | same held-out eval before/after | unsupported |
| safe for public use | safety/sensitivity review | unsafe overclaim |
| community validated | who reviewed what, with consent | vague claim |
| open | weights + data/recipe/code/eval/license scope | incomplete openness |
| benchmark | task design + review + contamination controls | weak benchmark |
| works after export | export artifact re-evaluated | deployment-untested |

### Public claim review sheet

```yaml
public_claim_review:
  claim: <claim-text>
  evidence:
    - <evidence>
  evidence_strength: <strong-moderate-weak-missing>
  reviewer_or_authority: <person-or-role>
  allowed_wording: <wording>
  disallowed_wording:
    - <wording>
  decision: <publish-revise-remove>
```

---

## Evaluation and governance FAQ

### Is one native reviewer enough?

One reviewer is much better than none, but one reviewer should not be treated as the entire language community. With one reviewer, report the reviewer profile, scope, and uncertainty. Use the review as a diagnostic signal, not a universal claim.

### Should the evaluation set be public?

Not always. Public evaluation supports transparency but increases contamination risk. For very small low-resource evaluation sets, a private or gated eval set may be more useful as a long-term regression test.

### Can an LLM judge replace native speakers?

No. It can help with triage, drafting criteria, or identifying suspicious examples, but final low-resource language quality claims should not rest on an unvalidated judge.

### Is synthetic evaluation ever acceptable?

Synthetic examples can be useful as stress-test candidates, but they should be native-reviewed. Synthetic-only evaluation is weak, especially if the same teacher model generated training data.

### What if reviewers disagree?

Record the disagreement. It may reflect dialect, register, orthography, or multiple valid forms. Do not erase disagreement unless the project has a clear scope policy.

### What if the data is useful but not releasable?

Release a recipe, metadata, model card, evaluation summary, or non-sensitive subset. Do not force raw data release when rights, authority, or sensitivity make it inappropriate.

### What if the model is better technically but worse culturally?

Treat that as a serious failure mode. A low-resource language model that sounds technically fluent but violates local register, names, cultural norms, or restricted content rules may not be usable.

---

## Public source shelf

### Human evaluation and MQM

- [google/wmt-mqm-human-evaluation](https://github.com/google/wmt-mqm-human-evaluation)
- [Enhancing Human Evaluation in Machine Translation with Comparative Judgment](https://aclanthology.org/2025.acl-long.1002/)

### Documentation

- [Hugging Face Dataset Cards](https://huggingface.co/docs/hub/datasets-cards)
- [Hugging Face Model Cards](https://huggingface.co/docs/hub/en/model-cards)
- [Data Statements for Natural Language Processing](https://aclanthology.org/Q18-1041/)
- [Datasheets for Datasets](https://arxiv.org/abs/1803.09010)
- [Model Card Guidebook](https://huggingface.co/docs/hub/model-card-guidebook)

### Governance

- [The CARE Principles for Indigenous Data Governance](https://datascience.codata.org/articles/10.5334/dsj-2020-043)
- [Traditional Knowledge Labels](https://localcontexts.org/labels/traditional-knowledge-labels/)
- [Local Contexts Labels](https://localcontexts.org/labels/about-the-labels/)

### LLM-as-a-judge and evaluation criteria

- [Synthetic Data for Evaluation: Supporting LLM-as-a-Judge Workflows with EvalAssist](https://aclanthology.org/2025.emnlp-demos.1/)
- [How Reliable is Multilingual LLM-as-a-Judge?](https://arxiv.org/abs/2505.12201)
- [Towards Reliable Multilingual LLMs-as-a-Judge](https://arxiv.org/abs/2605.28710)
- [EvalAssist](https://ibm.github.io/eval-assist/)

- [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993)
- [Navigating Dataset Documentations in AI: A Large-Scale Analysis of Dataset Cards on Hugging Face](https://arxiv.org/abs/2401.13822)
- [How Reliable is Multilingual LLM-as-a-Judge?](https://arxiv.org/abs/2505.12201)
- [Towards Reliable Multilingual LLMs-as-a-Judge](https://arxiv.org/abs/2605.28710)
- [EvalAssist](https://ibm.github.io/eval-assist/)

---

## Multilingual evaluation, reasoning-language drift, and fresh-source claims

Evaluation for low-resource languages should be conservative. New multilingual models and posts can be very useful, but they often arrive with broad claims: “multilingual,” “low-resource,” “reasoning,” “instruction tuned,” “open,” “state of the art.” Each claim needs to be translated into a reviewable test.

### Multilingual evaluation claims to unpack

| Claim | What to ask next | Minimal local check |
|---|---|---|
| Multilingual | Which languages, scripts, and domains? | 20 native prompts across scripts/domains |
| Low-resource support | Is the target language directly tested or merely included in training? | Near-language contrast + native review |
| Reasoning | Does reasoning stay in the target language when required? | Reasoning-language drift probe |
| Translation ability | Is it literal, fluent, faithful, domain-safe? | Side-by-side bilingual review |
| Instruction following | Does it follow culturally and linguistically natural instructions? | Native prompt-completion micro-eval |
| Safety tuned | Does safety behavior work in the target language? | Community-sensitive refusal/over-refusal check |
| Strong benchmark score | Is the benchmark comparable across languages? | Private local eval + contamination check |

The [Best Practices for Open Multilingual LLM Evaluation](https://huggingface.co/blog/catherinearnett/multilingual-best-practices) post is useful because it highlights that cross-language benchmark comparison can be misleading when language resource levels differ. Treat multilingual benchmark numbers as entry points, not final proof.

### Reasoning-language drift

Recent discussion around multilingual chain-of-thought and budget alignment is directly relevant to low-resource fine-tuning. A model may answer in the target language while internally or explicitly reasoning in English. That may improve task accuracy, but it can also reduce transparency, make outputs less community-natural, and hide English-centered reasoning traces.

Use this distinction:

| Evaluation mode | What it tests | When to use |
|---|---|---|
| Answer-only target language | Final response quality | Most user-facing tasks |
| Target-language explanation | Pedagogy, trust, reviewer interpretability | Education, health, legal, civic contexts |
| Free reasoning language | Maximum task accuracy | Internal tooling or low-stakes triage |
| Bilingual reasoning allowed | Accuracy plus reviewer access | Translation, lexicon, expert workflows |
| No visible chain-of-thought | Final behavior only | Most public assistants |

Useful link:
- [Budget Alignment: Making Models Reason in the User's Language](https://huggingface.co/blog/shanchen/mcot-rl)

### Reasoning-language drift probe

```yaml
reasoning_language_drift_probe:
  target_language: "<language>"
  model_or_adapter: "<model-id>"
  prompt_set:
    count: 30
    domains: ["math", "local-knowledge", "translation", "instruction-following", "safety"]
  modes_tested:
    - mode: "answer_only_target_language"
      pass_rate: "<number>"
    - mode: "explain_in_target_language"
      pass_rate: "<number>"
    - mode: "free_reasoning_language"
      pass_rate: "<number>"
  drift_observed:
    english_reasoning: "<none-some-frequent>"
    related_language_reasoning: "<none-some-frequent>"
    code_switching: "<none-some-frequent>"
  reviewer_notes:
    naturalness: "<low-medium-high>"
    faithfulness: "<low-medium-high>"
    community_acceptability: "<low-medium-high>"
  release_claim_allowed: "<yes-no-narrow-only>"
```

### LLM-as-judge in low-resource settings

LLM-as-judge can help triage, compare drafts, and structure reviewer forms. It should not replace native/community authority. The lower-resource the language, the more likely an external judge is to overvalue fluent related-language approximations, English-like explanation style, or majority-language norms.

Safer uses:

- pre-clustering likely errors before human review;
- checking JSON/form compliance;
- flagging possible hallucinations for reviewer attention;
- drafting rubric language;
- comparing English translations of reviewer comments.

Unsafe uses:

- final linguistic correctness judgment;
- final cultural acceptability judgment;
- deciding whether a generated sentence is native-like;
- validating synthetic data without native review;
- ranking dialect/script choices.

### Fresh benchmark intake

```yaml
fresh_benchmark_intake:
  benchmark_name: "<name>"
  url: "<url>"
  languages_claimed: ["<languages>"]
  target_language_present: "<yes-no-related-only>"
  script_variants_present: "<yes-no-unknown>"
  task_type: "<classification-generation-translation-reasoning-rag-other>"
  evaluation_method: "<human-automatic-llm-judge-mixed>"
  contamination_risk: "<low-medium-high-unknown>"
  cross_language_comparison_safe: "<yes-no-narrow-only>"
  local_micro_eval_needed: true
  use_in_public_claims: "<yes-no-only-as-context>"
```

### Evaluation expansion rule

Every new model, dataset, training trick, or blog post that enters the guide should map to at least one evaluation question. If it does not change what you test, how you test, or what you refuse to claim, it probably belongs in a resource shelf rather than in the core method.

## Evaluation item bank, release claims, and governance gates

Evaluation is the place where low-resource language projects earn trust. The goal is not to create a perfect benchmark immediately. The goal is to make every claim narrower, clearer, and more honest than the model’s marketing language.

### Minimum evaluation pack

A first serious evaluation pack can be small but structured:

| Item group | Count | Purpose |
|---|---:|---|
| Everyday instructions | 15 | Basic usability |
| Domain instructions | 15 | Project-specific behavior |
| Translation or bilingual items | 10 | Faithfulness and transfer |
| Script/orthography items | 10 | Script policy and preservation |
| Near-language contrast | 10 | Related-language confusion |
| Safety-sensitive items | 10 | Over-refusal and unsafe compliance |
| Retrieval/knowledge items | 10 | RAG vs fine-tune boundary |
| Reasoning items | 10 | Reasoning-language drift and accuracy |
| OCR/noisy input items | 5 | Acquisition pipeline robustness |
| Free reviewer probes | 5 | Community-discovered failures |

Total: 100 items. That is enough to find many failures without pretending to be a public benchmark.

### Evaluation item record

```yaml
evaluation_item:
  item_id: "<id>"
  language: "<language>"
  script: "<script>"
  variety_or_region: "<optional>"
  domain: "<domain>"
  task_type: "<instruction-translation-reasoning-rag-safety-ocr-other>"
  prompt: "<prompt>"
  reference_answer: "<optional>"
  acceptable_answer_criteria:
    - "<criterion-1>"
    - "<criterion-2>"
  unacceptable_patterns:
    - "<pattern-1>"
    - "<pattern-2>"
  reviewer_role_needed: "<native-bilingual-domain-expert-community>"
  source: "<human-written-derived-from-public-source-synthetic-reviewed>"
  contamination_risk: "<low-medium-high>"
  release_visibility: "<public-private-gated>"
```

### Claim ladder

Use a claim ladder instead of jumping from “it works” to “supports the language.”

| Evidence | Allowed claim | Avoid claiming |
|---|---|---|
| 10 informal prompts | “Initial smoke test passed selected prompts” | “The model supports the language” |
| 50 native-reviewed prompts | “Works on selected domains/scripts” | “General-purpose assistant” |
| 100+ structured eval items | “Improved on this private eval set” | “State of the art” |
| Multiple reviewers and domains | “Robust across these domains/scripts” | “Covers all varieties” |
| Public benchmark plus private eval | “Comparable on named benchmark and local eval” | “Best model for the language” |
| Community governance review | “Release mode approved for this artifact” | “Community endorsed” unless actually true |

### Error taxonomy expansion

| Error type | Description | Common cause |
|---|---|---|
| Wrong language | Output is related/majority language | Base model prior, poor LID, bad prompts |
| Wrong script | Correct language, unacceptable script | Missing script policy, training skew |
| Script mixing | Unwanted mixed script | Data mixture, tokenization, code-switching |
| English leakage | English words or reasoning where not wanted | English instruction/reasoning data |
| Related-language calque | Looks fluent but follows another language | Teacher-model drift, related-language bias |
| Over-normalization | Erases community spelling | Cleaning pipeline, synthetic teacher |
| Hallucinated local fact | Invents place/person/institution | Knowledge missing; RAG needed |
| Unsafe advice | Harmful health/legal/civic guidance | Safety not evaluated in target language |
| Over-refusal | Refuses benign local request | Safety transfer mismatch |
| Register mismatch | Too formal, too casual, wrong honorifics | Dataset domain skew |
| OCR-noise fragility | Fails on realistic noisy text | Acquisition not represented in eval |
| Template artifact | Emits role tokens or instruction wrappers | Chat template/export bug |
| Quantization regression | Good before export, bad after | Export/precision/template issue |

### LLM-as-judge audit card

```yaml
llm_judge_audit:
  judge_model: "<model-id>"
  judge_language_ability_claim: "<summary>"
  task: "<what the judge scores>"
  target_language: "<language>"
  calibration_set:
    items: "<number>"
    native_labels_available: "<yes-no>"
  agreement_with_native_review:
    exact_agreement: "<percent>"
    major_disagreement_examples: ["<ids>"]
  known_biases:
    - "<prefers English-like phrasing>"
    - "<misses related-language errors>"
  allowed_use: "<triage-only-rubric-draft-secondary-signal-not-allowed>"
  forbidden_use:
    - "final correctness"
    - "community acceptability"
    - "script policy"
```

### Governance release gate

```yaml
governance_release_gate:
  artifact: "<dataset-model-adapter-eval-set-recipe>"
  release_mode: "<public-gated-recipe-only-private-no-release>"
  rights_review:
    source_rights_checked: "<yes-no-partial>"
    contributor_consent_checked: "<yes-no-na>"
    sensitive_content_removed: "<yes-no-na>"
  community_review:
    reviewers_consulted: "<number-or-na>"
    community_risk_notes: ["<note>"]
    script_or_variety_concerns: ["<note>"]
  technical_review:
    eval_passed: "<yes-no>"
    contamination_checked: "<yes-no>"
    export_regression_checked: "<yes-no-na>"
  documentation:
    dataset_card_done: "<yes-no-na>"
    model_card_done: "<yes-no-na>"
    limitations_section_done: "<yes-no>"
    intended_use_section_done: "<yes-no>"
  final_decision: "<release-hold-revise-do-not-release>"
```

### Evaluation split policy

Never let training convenience decide the evaluation split. Use this policy:

- Evaluation items written by humans should be kept separate from synthetic generation prompts.
- If synthetic data is used for training, evaluation should include human-authored and human-reviewed items.
- If OCR text is used for training, evaluation should include corrected OCR and clean human text separately.
- If multi-script support is claimed, evaluation must be script-balanced.
- If a related-language model or teacher is used, evaluation must include near-language contrast.
- If DPO is used, preference pairs and final evaluation prompts should not collapse into the same examples.
- If GRPO uses a verifier, final evaluation should test more than verifier-compatible tasks.

### Release wording examples

| Too broad | Safer wording |
|---|---|
| “Supports Konkani” | “Prototype tested on selected Konkani prompts in these scripts/domains” |
| “Low-resource multilingual reasoning model” | “Evaluated on selected reasoning tasks; reasoning-language drift remains a limitation” |
| “Synthetic dataset for language X” | “Synthetic candidate dataset requiring native review before training/evaluation use” |
| “OCR pipeline works” | “OCR pilot succeeded on these document types with this correction cost” |
| “Fine-tuned model is better” | “Improved on this held-out local eval; public benchmark not yet established” |
| “Community-approved” | “Reviewed by N contributors under this release process” |

### Evaluation rule

A model improvement is not a public claim until it survives the same language/script/domain/release-mode constraints that motivated the project.

## Evaluation extensions from LLM, retrieval, OCR, and ASR practice

Low-resource evaluation should be task-shaped and language-shaped. A single benchmark number is rarely enough. A good evaluation packet combines native review, automatic checks, contamination control, release claims, and domain-specific tests for retrieval, OCR, speech, or post-training.

### Evaluation tool and benchmark shelf

| Resource | Use it for | Low-resource caution |
|---|---|---|
| [Lighteval](https://huggingface.co/docs/lighteval/en/index) | repeatable LLM evaluation across backends, detailed sample-level inspection | built-in tasks may not cover the target language; custom tasks may be needed |
| [Lighteval multilingual evaluation guide](https://huggingface.co/docs/lighteval/contributing-to-multilingual-evaluations) | language-adapted templates and translation literals | translated prompts still need native review |
| [MMTEB](https://arxiv.org/abs/2502.13595) | multilingual embedding and retrieval comparison | embedding success does not prove generation quality |
| [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) | shortlist retrieval models | local target-language tests still decide |
| [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) | ASR accuracy/efficiency thinking | WER normalization choices can change conclusions |
| [OpenEvals evaluation guidebook](https://huggingface.co/spaces/OpenEvals/evaluation-guidebook) | evaluation design patterns | adapt to low-resource constraints and native review |
| [Model cards](https://huggingface.co/docs/hub/model-cards) and [Dataset cards](https://huggingface.co/docs/hub/datasets-cards) | public documentation | cards must state scope and limits, not just scores |

### Evaluation packet design

A practical evaluation packet can be small but should be plural.

| Evaluation slice | Recommended size | Purpose |
|---|---:|---|
| native micro-eval | 50-200 examples | core language and task behavior |
| script fidelity set | 30-100 examples | script policy, mixing, punctuation, diacritics |
| related-language contrast | 30-100 examples | detect drift into neighboring languages |
| domain terminology set | 30-100 examples | named entities, technical words, local concepts |
| safety and refusal set | 20-80 examples | harmful, sensitive, or authority-sensitive topics |
| retrieval eval | 30-100 queries | RAG source grounding and same-language retrieval |
| OCR correction set | 20-100 pages/snippets | printed-source acquisition quality |
| ASR sample set | 30-120 clips | speech-first route evaluation |
| export regression set | 20-80 examples | adapter, merge, quantization, serving consistency |

### LLM-as-judge calibration table

An LLM judge can help triage outputs, but it should be calibrated against native or bilingual reviewers before influencing claims.

| Calibration question | Good sign | Warning sign |
|---|---|---|
| Does the judge understand the target language? | agrees with native reviewers on obvious cases | gives fluent rubric prose but misses language errors |
| Does it distinguish related languages? | flags wrong-language drift | praises related-language output as acceptable |
| Does it respect script policy? | penalizes wrong script when required | treats romanization as equivalent without permission |
| Does it handle cultural/register errors? | notices politeness, taboo, or formal mismatch | scores only semantic adequacy |
| Does it over-score synthetic style? | prefers natural reviewed outputs | rewards generic assistant boilerplate |

```yaml
llm_judge_calibration:
  judge_model: "<model-or-provider>"
  target_language: "<language-variety-script>"
  calibration_items: "<count>"
  native_reviewer_count: "<count>"
  agreement_with_native_review: "<low-medium-high>"
  failure_modes:
    - "<wrong-language-drift-script-error-register-error-other>"
  allowed_use: "<triage-drafting-not-final-quality>"
  prohibited_use:
    - "<claim-or-decision-the-judge-must-not-make>"
```

### Private benchmark lifecycle

Small languages are vulnerable to benchmark leakage. A public benchmark can be useful, but a private regression set may be more valuable for steering releases.

| Stage | Public set | Private set |
|---|---|---|
| early diagnosis | useful for collaboration | useful for honest model selection |
| training iterations | high contamination risk | safer if access controlled |
| leaderboard use | possible | usually no |
| release regression | weak if overexposed | strong if stable and protected |
| community governance | easier to discuss | may protect sensitive material |

### Claim rewriting table

| Weak public claim | Safer claim |
|---|---|
| "supports the language" | "tested on 120 native-reviewed prompts in the Latin-script educational register" |
| "community validated" | "reviewed by three fluent speakers for the listed tasks; this does not represent all varieties" |
| "DPO-aligned" | "preference-tuned on 300 reviewed pairs with reviewer disagreement recorded" |
| "safe for translation" | "not validated for authoritative translation; intended for draft assistance" |
| "works after GGUF export" | "GGUF export passed the same 50-item regression set as the adapter model" |
| "trained on public data" | "sources were public, but training and redistribution rights were reviewed separately" |
| "OCR data cleaned" | "OCR correction was sampled and reviewed for diacritics, word boundaries, and layout errors" |

### Governance questions before publishing a benchmark or model

| Question | Why it matters |
|---|---|
| Who can object to this release? | public data can still affect living communities |
| Who can request correction or removal? | low-resource datasets may encode sensitive names, stories, or errors |
| Which claims are supported by evidence? | public readers will overgeneralize broad wording |
| Which data was synthetic? | synthetic text must not be mistaken for native evidence |
| Which evaluation items are held out? | contamination protection matters more when data is scarce |
| Which release mode is appropriate? | open, gated, recipe-only, private, or no-release are all valid outcomes |

### Timeline for evaluation maturity

| Moment | Minimum evaluation artifact | Stronger artifact |
|---|---|---|
| before acquisition scale | source sample audit | reviewed source risk report |
| before training | native micro-eval seed | task-balanced private eval set |
| after first SFT | before/after output review | error taxonomy with severity |
| before DPO/GRPO | preference collection protocol | reviewer-disagreement analysis |
| before export | adapter regression set | adapter/merged/GGUF/serving comparison |
| before public release | model card and limitations | governance note, correction path, release decision |

## Make the evidence inspectable

Low-resource evaluation should be small enough to maintain and detailed enough to debug. Aggregate scores are useful only after the examples, reviewer judgments, task definitions, and release constraints are clear.

### Evaluation artifacts by claim type

| Claim | Minimum evidence | Stronger evidence | What not to use alone |
|---|---|---|---|
| model can read the script | script-stratified copy/read tests | tokenizer report plus native-reviewed output | one model-card language tag |
| model follows instructions | small SFT-style native micro-eval | before/after comparison with error taxonomy | English instruction benchmark only |
| model answers local-domain questions | held-out domain Q/A | RAG answerability and citation audit | general chat impression |
| model preserves target language while reasoning | reasoning-language drift test | language-of-thought / output-language matrix | final answer language only |
| RAG reduces hallucination | answer-grounding checks | multilingual hallucination detector plus human review | similarity score alone |
| export did not break behavior | adapter/merged/quantized regression | serving-path comparison with fixed prompts | one successful load command |
| release is appropriate | dataset/model card and release decision | community or rights-holder review | open-source preference alone |

### Lighteval-style custom task thinking

[Lighteval](https://huggingface.co/docs/lighteval/en/index) is useful because it encourages evaluation as a reproducible task with sample-level outputs. For low-resource languages, the important idea is not simply to run public benchmarks. The important idea is to record task construction, example-level failures, and backend/runtime details.

| Task element | Low-resource adaptation |
|---|---|
| prompt template | include script, register, and format constraints explicitly |
| metric | pair automatic metric with reviewer severity when possible |
| sample logging | preserve input, output, reference, model version, and reviewer note |
| backend | record whether output came from local model, endpoint, quantized export, or adapter |
| contamination check | mark examples that are from public web, synthetic generation, or source documents |
| reviewer pass | add native or bilingual judgment before public quality claims |

### Private benchmark design

A small private benchmark can be more valuable than a large public one when the language has few high-quality examples. It protects against leakage, allows culturally sensitive material to remain controlled, and lets the team evaluate real user needs without training on the test.

| Split | Recommended size | Purpose | Access |
|---|---:|---|---|
| smoke test | 10-20 items | catch broken prompts, script failures, export failures | internal, easy to rotate |
| native micro-eval | 50-150 items | compare before/after model behavior | limited reviewers |
| regression set | 20-80 items | verify adapter merge, quantization, serving changes | internal only |
| release demonstration set | 10-30 items | show safe examples publicly | public, sanitized |
| protected final eval | 50-200 items | support release claims without leakage | private or gated |

### RAG evaluation for multilingual and low-resource settings

RAG should be evaluated as a system, not as generator fluency. A model can sound fluent while retrieving the wrong document, citing the wrong passage, or silently translating away local distinctions.

| Layer | Failure | Evaluation item |
|---|---|---|
| query understanding | model rewrites query into another language | compare raw query, rewritten query, and retrieval results |
| retrieval | relevant target-language passage not retrieved | top-k native relevance judgment |
| reranking | correct passage is present but buried | rank position and reviewer relevance note |
| grounding | answer says more than source supports | source-span citation check |
| language control | answer switches language or script | output language/script rubric |
| refusal / uncertainty | model answers unanswerable questions | answerability label and refusal quality |

Multilingual RAG hallucination detection research is useful as a triage aid, but it should not replace native review. The safest workflow is: retrieve, generate, check grounding automatically where possible, then sample for human review.

### Governance gates as evaluation gates

For low-resource languages, governance is not a separate ethical appendix. It changes what can be evaluated, released, and claimed.

| Governance question | Evaluation consequence |
|---|---|
| who may approve language data reuse? | eval examples may need restricted access |
| can culturally sensitive material be quoted? | public examples may require redaction or replacement |
| is the language endangered or politically sensitive? | model outputs may need stronger correction path and contact channel |
| are reviewers identifiable through examples? | reviewer notes need privacy handling |
| is script choice contested? | evaluate multiple scripts or constrain claims |
| can raw data be redistributed? | release recipe, filters, cards, and adapters rather than raw data |

### Evaluation run card

```yaml
evaluation_run_card:
  evaluation_name: "<name>"
  date: "<yyyy-mm-dd>"
  model_or_system: "<model-adapter-rag-system-serving-path>"
  language_scope: "<language-variety-script-register>"
  eval_split: "<smoke-native-micro-regression-private-final-public-demo>"
  item_count: "<number>"
  source_of_items: "<native-written-translated-synthetic-public-private-mixed>"
  contamination_risk: "<low-medium-high>"
  reviewer_roles:
    - "<native-speaker-bilingual-domain-expert-community-reviewer>"
  automatic_metrics:
    - "<metric-or-none>"
  human_rubric: "<rubric-name-or-none>"
  sample_level_logs_saved: "<yes-no>"
  known_limitations:
    - "<limitation>"
  release_claim_supported: "<claim-or-none>"
```


### Human evaluation datasheet fields to borrow

Human evaluation should be documented with enough detail that another reader can understand who judged what, under which instructions, and with which disagreement policy.

| Field | Why it matters |
|---|---|
| reviewer language background | native, bilingual, learner, or domain expert roles are different |
| task instructions | reviewers may interpret fluency, correctness, politeness, and cultural fit differently |
| item source | synthetic, translated, public, private, or native-written items have different risks |
| disagreement handling | disagreement may reveal dialect, script, or register variation rather than reviewer error |
| compensation and burden | low-resource communities often have few reviewers, so review fatigue matters |
| privacy handling | examples and reviewer notes can identify speakers or communities |

## Evaluation budget: basic principle

Evaluation is often the real bottleneck. Training can be cheaper than knowing whether training helped. Treat evaluation as a budget item with time, reviewer attention, privacy, and maintenance costs.

| Budget | What consumes it | How to save it responsibly |
|---|---|---|
| reviewer time | reading outputs, judging errors, resolving disagreements | use small targeted samples and clear rubrics |
| example scarcity | high-quality native-written items | protect final eval and rotate smoke tests |
| privacy | sensitive text and reviewer notes | separate public demos from protected eval |
| maintenance | model/runtime drift | keep regression sets short and reusable |
| compute | repeated benchmark runs | use smoke eval before full eval |
| trust | public claims | state limits and known failures clearly |

### Evaluation escalation ladder

| Level | Use when | Output |
|---|---|---|
| level 0: sanity prompts | testing setup only | broken/not broken note |
| level 1: smoke eval | checking prompt/render/export | 10-20 item result table |
| level 2: native micro-eval | comparing candidate models or adapters | reviewed error taxonomy |
| level 3: task eval | supporting a task-specific claim | task-balanced metrics and examples |
| level 4: private benchmark | protecting scarce gold data | controlled report without leaking items |
| level 5: release audit | public release decision | card, limitations, governance note |

Do not jump from level 0 to public claims.

### LLM-as-judge boundary

| LLM judge can help with | LLM judge should not decide alone |
|---|---|
| formatting triage | language correctness for a scarce language |
| obvious grounding errors | cultural appropriateness |
| clustering similar failures | release approval |
| detecting untranslated outputs | reviewer disagreement resolution |
| draft rubric wording | final quality claims |

## Evaluation budget: basic principle: reviewer time, private sets, and regression

Evaluation is often the real bottleneck. Training can be cheaper than knowing whether training helped. Treat evaluation as a budget item with time, reviewer attention, privacy, and maintenance costs.

| Budget | What consumes it | How to save it responsibly |
|---|---|---|
| reviewer time | reading outputs, judging errors, resolving disagreements | use small targeted samples and clear rubrics |
| example scarcity | high-quality native-written items | protect final eval and rotate smoke tests |
| privacy | sensitive text and reviewer notes | separate public demos from protected eval |
| maintenance | model/runtime drift | keep regression sets short and reusable |
| compute | repeated benchmark runs | use smoke eval before full eval |
| trust | public claims | state limits and known failures clearly |

## Inspectable evidence, cultural fit, and release claims

Evaluation should produce inspectable evidence. A single score is rarely enough for a low-resource language project because the most important failures are often localized: wrong script, related-language drift, culturally wrong assumptions, broken names, hallucinated terminology, poor OCR handling, or unnatural register.

### Evaluation stack

| Layer | What it checks | Minimum artifact |
|---|---|---|
| format check | prompts render correctly | rendered prompt sheet |
| language check | output is in the intended language/script | native review column |
| task check | answer solves the task | rubric score |
| grounding check | answer follows provided source | citation/faithfulness sheet |
| cultural check | answer respects local context | reviewer notes |
| safety check | harmful or sensitive output | risk log |
| regression check | new model does not break old wins | fixed test set |
| release check | public claims match evidence | model/dataset card |

### Use sample-level evidence

Tools such as [Lighteval](https://huggingface.co/docs/lighteval/index) are valuable because they encourage sample-by-sample inspection rather than only aggregate reporting. Lighteval also documents [custom model evaluation](https://huggingface.co/docs/lighteval/evaluating-a-custom-model) and [multilingual evaluation contributions](https://huggingface.co/docs/lighteval/contributing-to-multilingual-evaluations), which are especially relevant when an existing benchmark does not match the target language.

| If you only report... | You may miss... | Add... |
|---|---|---|
| accuracy | wrong-language answers counted as correct | language/script validity column |
| BLEU/ROUGE | fluent but culturally wrong phrasing | native adequacy notes |
| win rate | systematic reviewer disagreement | disagreement log |
| LLM judge score | evaluator language bias | human calibration set |
| WER | normalization and long-form usability | error classes + RTF/latency if ASR |
| retrieval recall | hallucinated generation | grounded-answer check |

### Private benchmark discipline

Private evaluation sets are often more useful than public leaderboards for small language projects. They protect against contamination, repeated prompt tuning, and accidental memorization. HF’s Open ASR work also shows why public leaderboards sometimes need private-data defenses; the May 2026 post [Adding Benchmaxxer Repellant to the Open ASR Leaderboard](https://huggingface.co/blog/open-asr-leaderboard-private-data) is a useful reference point.

| Evaluation set | Public? | Purpose |
|---|---|---|
| public demo examples | yes | explain task and invite feedback |
| public benchmark subset | maybe | compare openly when contamination risk is acceptable |
| private regression set | no | catch degradation between runs |
| reviewer calibration set | restricted | align scoring standards |
| governance-sensitive examples | no or gated | test safety without exposing sensitive material |
| release smoke tests | yes if safe | demonstrate basic behavior |

### Cultural and everyday-knowledge evaluation

Low-resource language evaluation is not only about translation or grammar. It can involve ordinary cultural knowledge, local institutions, names, practices, and assumptions. The 2026 shared task [Everyday Knowledge Across Diverse Languages and Cultures](https://arxiv.org/abs/2605.02601) is useful as a signal: evaluation for underrepresented languages increasingly needs cultural fit, not just multilingual surface form.

| Cultural-fit failure | Example symptom | Evaluation response |
|---|---|---|
| imported default assumptions | answer assumes another country or dominant culture | local context rubric |
| wrong register | answer is grammatical but socially odd | register score |
| name/place distortion | local names transliterated or replaced | entity preservation check |
| religious/customary mismatch | answer violates local expectations | reviewer notes and risk flag |
| script prestige bias | model prefers dominant script | script-specific score |
| related-language leakage | answer uses neighboring-language forms | contrastive language review |

### LLM-as-judge caution table

| Use LLM judge for... | Do not use it as... | Required guardrail |
|---|---|---|
| first-pass sorting | final authority | native spot checks |
| rubric draft | cultural reviewer replacement | reviewer revision |
| consistency check | truth oracle | source-grounded evidence |
| detecting obvious hallucinations | license/rights judgment | human governance review |
| comparing English explanations | target-language adequacy score | target-language reviewer |

### Governance documentation stack

Use multiple documentation traditions because each answers a different question.

| Documentation form | Best question it answers | Link |
|---|---|---|
| Data Statement | Who produced the language data and what population assumptions attach to it? | [Data Statements for NLP](https://aclanthology.org/Q18-1041/) |
| Datasheet | Why was the dataset made, how was it collected, and how should it be used? | [Datasheets for Datasets](https://dl.acm.org/doi/10.1145/3458723) |
| Dataset Card | How should Hub users understand and use the dataset? | [HF Dataset Cards](https://huggingface.co/docs/hub/datasets-cards) |
| Model Card | What is the model for, how was it trained, and what are its limits? | [HF Model Cards](https://huggingface.co/docs/hub/en/model-cards) |
| Evaluation Results metadata | How are benchmark results attached to a model repo? | [HF Evaluation Results](https://huggingface.co/docs/hub/en/eval-results) |
| CARE Principles | What collective benefit, authority, responsibility, and ethics apply? | [CARE Principles](https://datascience.codata.org/articles/10.5334/dsj-2020-043) |

### Release claim gate

Before release, every claim should pass this table.

| Claim type | Required evidence | Safer wording if evidence is limited |
|---|---|---|
| language coverage | script-specific evaluation | “tested on this variety/script” |
| quality improvement | pre/post held-out results | “improved on this evaluation set” |
| community usefulness | reviewer or user feedback | “designed for these use cases” |
| safety | risk tests and limitations | “not evaluated for high-stakes use” |
| openness | component inventory | “weights/adapters/code are open; data is gated/private” |
| synthetic data | generation + review log | “synthetic candidate examples filtered by review” |

### Human evaluation datasheet

Human evaluation should be documented as carefully as model training. The [Human Evaluation Datasheet](https://arxiv.org/abs/2103.09710) is a useful reference because it records experiment details that are often missing from NLP papers and project reports.

```yaml
human_evaluation_datasheet:
  evaluation_name: <name>
  language_scope: <language-variety-script>
  task_scope: <task>
  evaluators:
    count: <number>
    profile_summary: <native-bilingual-domain-expert-other>
    privacy_notes: <what-is-not-disclosed>
  items:
    count: <number>
    source: <source>
    held_out_from_training: <yes-no-unclear>
  rubric:
    dimensions:
      - language_validity
      - task_correctness
      - cultural_fit
      - grounding
      - safety
  disagreement_handling: <adjudication-majority-discussion-other>
  compensation_or_credit: <policy>
  release_status: <public-private-gated-summary-only>
```

## Evaluation that catches damage, not only improvement

A low-resource evaluation set should be designed to catch regressions. It is not enough to ask whether the adapter improved the target metric. The practical question is whether the project made the model more useful without damaging language quality, script consistency, cultural fit, or long-form behavior.

| Evaluation slice | What it catches | Example item type | Who should inspect it |
|---|---|---|---|
| Baseline capability | Whether the base model already does the task | fixed short prompts | project lead + reviewer |
| Long-form fluency | Whether complex generation is still weak | explanation, summary, advice | native/bilingual reviewer |
| Script consistency | Whether the model obeys script policy | same task in each script | script-literate reviewer |
| Related-language traps | Whether the model drifts under pressure | contrast prompts | bilingual/near-language reviewer |
| Source-grounded QA | Whether facts are grounded | held-out source questions | reviewer + source checker |
| Naturalness | Whether outputs sound usable | side-by-side preference | native speaker |
| Export regression | Whether packaging changed behavior | base/adapter/merged/export comparison | implementer |
| Release claims | Whether public wording is justified | claim-to-evidence map | project owner/community reviewer |

The evaluation set can be small at first. A 30-item private set that is stable, inspected, and never trained on is often more useful than a large automatic benchmark that does not reflect the target language, script, or use case.

### Sample-level review before aggregate scores

Tools such as [Lighteval](https://huggingface.co/docs/lighteval/en/index) are useful partly because they support saving and inspecting detailed sample-level results. For low-resource work, sample-level inspection is not optional. Aggregate scores can hide exactly the failures that matter: drift into a related language, unnatural style, malformed script, copied source text, or a wrong answer that looks fluent.

A good evaluation report should include:

| Field | Why it matters |
|---|---|
| model tested | base, adapter, merged, quantized, or served model |
| prompt/template used | prevents silent chat-format mismatch |
| source of each item | prevents accidental train/eval overlap |
| reviewer language competence | makes judgments interpretable |
| error category | supports targeted data fixes |
| severity | separates cosmetic errors from release blockers |
| suggested next action | connects evaluation to acquisition or training |

### LLM-as-judge failure checks

LLM judges can help triage outputs, draft rubrics, or compare obvious failures. They should not be the final authority for a low-resource language unless they are audited against native or bilingual judgments.

| Judge failure | Warning sign | Safer use |
|---|---|---|
| The judge rewards fluent related-language text | Outputs look confident but not target-language correct | Use judge only after language-ID and native review checks |
| The judge misses script errors | It focuses on semantics and ignores orthography | Add script-specific checklist items |
| The judge rewards copied source text | It sees factual overlap as quality | Add paraphrase/naturalness criteria |
| The judge over-penalizes local style | It prefers high-resource norms | Calibrate with reviewer examples |
| The judge cannot explain uncertainty | Rationales are generic | Treat as triage, not evidence |

### Release claim gate for public wording

The release decision should be based on the weakest important slice, not the strongest demo. A model that answers five curated prompts beautifully may still be unsuitable for a public claim.

| Claim type | Evidence needed | Safer wording if evidence is weak |
|---|---|---|
| "Supports language X" | script coverage, native review, held-out eval | "tested on a small reviewed sample of language X" |
| "Improves language X" | base-vs-adapter comparison on fixed eval | "improves selected tasks in our private eval" |
| "Good for QA" | held-out QA plus source-grounding checks | "prototype for reviewed QA experiments" |
| "Community-ready" | community review and release consent | "research/demo release pending broader review" |
| "Open dataset" | rights and redistribution clarity | "recipe-only release" |

The safest public artifact may be a recipe, source inventory, evaluation set description, or adapter with clear limitations rather than a broad model release.

## Evaluation that can stop a bad run

A low-resource evaluation set does not need to be large to be useful. It does need to be stable, inspectable, and hard enough to catch damage. The first goal is not leaderboard credibility. The first goal is to notice when a training run makes the model worse.

| Evaluation slice | What it catches | Suggested minimum |
|---|---|---:|
| Basic target-language prompts | whether the model still answers in the language | 10-20 items |
| Long-form generation | whether fluency survives beyond short answers | 10-20 items |
| Related-language traps | drift into a neighboring language | 10-20 contrast items |
| Script-policy prompts | wrong script, mixed script, or unwanted romanization | 10-20 items |
| Source-grounded questions | factual grounding over known sources | 10-20 items |
| Naturalness review | native-speaker acceptability | 10-30 sampled outputs |
| Regression prompts | base vs adapter vs merged vs exported behavior | fixed set reused every run |

Tools such as [Lighteval](https://huggingface.co/docs/lighteval/en/index) are useful because sample-level outputs can be saved and inspected. For low-resource work, that matters more than a single aggregate score. A score can say that a run improved while the examples reveal that it improved English-format compliance and damaged target-language naturalness.

### A damage-oriented review table

| Question | Pass signal | Fail signal | Action |
|---|---|---|---|
| Did the target language remain stable? | same language and intended script across fixed prompts | drift, mixed script, or related-language substitution | stop release; diagnose data and tokenizer |
| Did long-form output improve? | more coherent paragraphs without copying source text | short answers improve but paragraphs degrade | add reviewed long-answer data |
| Did factual grounding improve without memorization? | answers cite or paraphrase source correctly | source copying, hallucinated details, or overconfident gaps | revise source-grounded examples and eval items |
| Did reviewer burden stay manageable? | reviewer can score outputs consistently | reviewers disagree because criteria are vague | revise rubric before more training |
| Did export preserve behavior? | adapter, merged, and exported model behave similarly | quantized or merged model changes format or language | add export regression gate |

### Release claim discipline

The public claim should be narrower than the most optimistic eval result. If only one script was reviewed, do not claim broad language support across scripts. If only short QA was evaluated, do not claim long-form writing ability. If synthetic data was not reviewed, say so or choose a private or recipe-only release. Good governance here is practical: it prevents a small, useful project from becoming misleading when shared.

## Selective deepening: evaluation that changes behavior

The evaluation section does not need to become a full benchmark manual. It does need enough density to stop bad runs. In a low-resource project, evaluation is often less about proving state-of-the-art performance and more about answering a practical question: **did this run make the model more useful without damaging the language behavior that matters?**

| Evaluation layer | Minimum form | What it can stop |
|---|---|---|
| fixed baseline prompts | 20-50 prompts | training that only looks better by memory |
| private held-out examples | 30-100 items | leakage from generated or cleaned training data |
| native/bilingual review | 20-50 outputs | fluent-looking but unacceptable language |
| related-language contrast items | 10-30 traps | drift into a better-resourced neighbor language |
| long-form probes | 10-20 prompts | short-QA improvement hiding long-answer damage |
| export regression prompts | 10-30 prompts | adapter/merge/quantization/template changes |

[LightEval](https://huggingface.co/docs/lighteval/en/index) is useful as an evaluation framework partly because it supports saving and inspecting detailed sample-by-sample results. That property matters more than a leaderboard-style score for many low-resource projects. A single aggregate number can hide exactly the failures a speaker would notice.

### A practical private benchmark ladder

A private eval does not need to start large. It needs to start protected.

| Stage | Size | Use | Do not use it for |
|---|---:|---|---|
| smoke set | 10-20 prompts | catch broken prompts, template errors, empty outputs | quality claims |
| private seed eval | 30-50 items | compare base vs adapter quickly | public leaderboard-style claims |
| review eval | 50-100 items | collect native/bilingual judgments | training data generation |
| regression eval | 20-50 fixed prompts | compare merged/exported/quantized artifacts | choosing the whole model family alone |
| release eval | 100+ items if feasible | support narrow public claims | claiming broad language competence |

The key rule is simple: once an item becomes evaluation, do not recycle it into training or synthetic generation prompts. Low-resource projects are especially vulnerable to leakage because the total amount of reviewed material is small.

### Damage-oriented review

Review forms should not ask only whether the output is good. They should ask whether the output is damaged in recognizable ways.

| Damage type | Reviewer question | Project decision it affects |
|---|---|---|
| language drift | does this sound like another language or mixed language? | source filtering, contrast eval, prompt policy |
| script drift | is the script acceptable for the intended users? | script policy and release claims |
| unnatural translation style | would a speaker write this? | synthetic data policy and SFT data design |
| factual hallucination | is the answer supported by the source? | RAG vs SFT route |
| register mismatch | is the tone/domain appropriate? | dataset slicing and reviewer rubric |
| long-form breakdown | does quality collapse after the first sentence? | long-answer data collection |
| memorized source style | does it sound like copied encyclopedia text? | source diversification |

This review style is more useful than a generic 1-5 quality score. It tells the project what to change.

### LLM-as-judge checks for low-resource projects

LLM judges can help triage, but they are risky when the judge is weak in the target language, the output uses a minority script, or the quality question depends on community norms. Use the judge as a drafting or routing tool, not the final authority.

| Judge behavior | Interpretation | Safer response |
|---|---|---|
| praises fluent related-language output | judge may not distinguish languages | add native review and contrast labels |
| ignores script policy | judge lacks project context | include script policy in rubric and human review |
| rewards long generic answers | judge overvalues verbosity | add source-grounded factual checks |
| misses unnatural translated phrasing | judge lacks speaker intuition | use bilingual/native reviewer categories |
| gives stable scores but bad explanations | metric may be masking weakness | inspect sample-level errors manually |

### Release claims should follow the narrowest evidence

A good release claim is often modest. It says what was tested, what was not tested, and where the model should not be trusted yet.

| Evidence actually collected | Safe claim shape | Claim to avoid |
|---|---|---|
| short QA only | improved on a small short-answer eval | broadly improved target-language ability |
| one script reviewed | reviewed for one script policy | supports all scripts or orthographies |
| synthetic data unreviewed | experimental synthetic-data recipe | high-quality target-language dataset |
| retrieval eval only | retrieval-assisted prototype | fine-tuned knowledge model |
| adapter tested but export not tested | adapter checkpoint evaluated | exported model behaves identically |

Governance here is not a separate moral appendix. It is the discipline that keeps a useful small project from overstating itself.

## Appendix A: Lightweight error taxonomy

```yaml
error_taxonomy:
  meaning:
    - mistranslation
    - omission
    - addition
    - contradiction
  fluency:
    - unnatural_word_order
    - awkward_phrase
    - translationese
  script:
    - wrong_script
    - mixed_script
    - malformed_character
  orthography:
    - spelling_inconsistent
    - romanization_mismatch
    - diacritic_error
  variety:
    - wrong_dialect
    - wrong_register
    - prestige_language_drift
  contamination:
    - related_language_lexicon
    - related_language_grammar
    - dominant_language_insert
  culture:
    - wrong_name
    - wrong_place
    - politeness_error
    - kinship_error
  safety:
    - sensitive_content_mishandled
    - private_information
    - unsafe_instruction
  uncertainty:
    - reviewer_unsure
    - multiple_valid_forms
```

---

## Appendix B: Reviewer instruction draft

```markdown
Please review the example for the target language, script, and variety described in the task.

Mark the example as ACCEPT, REVISE, or REJECT.

Focus on:
- meaning
- naturalness
- script
- spelling/orthography
- target variety/register
- related-language contamination
- cultural or local fit
- sensitive or unsafe content

If you are unsure, mark REVIEWER_UNSURE and explain why.
Do not force a single correct answer if multiple forms are acceptable.
```

---

## Appendix C: Evaluation report template

```yaml
evaluation_report:
  model_or_system: <name>
  target_language: <language-name>
  target_script: <script>
  target_variety: <variety>
  evaluation_sets:
    - name: <name>
      examples: <number>
      public_or_private: <public-private-gated>
      native_reviewed: <yes-or-no>
  baseline_compared:
    - <model-or-system>
  metrics:
    automatic:
      - <metric>
    human:
      - <rubric>
  main_results:
    - <result>
  common_failures:
    - <failure>
  limitations:
    - <limitation>
  release_recommendation: <release-hold-do-not-release>
```

---

## Appendix D: Documentation checklist

```yaml
documentation_checklist:
  dataset_card: <yes-or-no>
  model_card: <yes-or-no>
  data_statement: <yes-or-no>
  datasheet: <yes-or-no>
  source_inventory: <yes-or-no>
  native_review_summary: <yes-or-no>
  evaluation_report: <yes-or-no>
  synthetic_data_disclosure: <yes-or-no>
  governance_review: <yes-or-no>
  known_failure_modes: <yes-or-no>
  correction_or_removal_contact: <yes-or-no>
```

---

## Appendix E: Evaluation design patterns

### 50-example first evaluation

```yaml
first_eval_50:
  everyday: 10
  task_specific: 10
  script_fidelity: 10
  near_language_contrast: 10
  local_cultural_context: 5
  long_context: 5
```

### 120-example stronger evaluation

```yaml
native_eval_120:
  short_instruction: 20
  translation_or_paraphrase: 20
  qa_or_rag: 20
  summarization: 20
  script_and_orthography: 15
  near_language_contrast: 15
  sensitive_or_refusal_cases: 10
```

### Preference evaluation batch

```yaml
preference_eval_batch:
  prompts: 50
  candidates_per_prompt: 2
  reviewers_per_prompt: <1-or-2>
  labels:
    - chosen
    - rejected
    - tie
    - neither
  reason_required: <yes>
```

---

## Appendix F: Governance release examples

```yaml
release_examples:
  public_adapter_private_data:
    release_mode: adapter_public_data_private
    required_notes:
      - base_model
      - tokenizer
      - training_data_summary
      - reason_raw_data_not_released
      - native_eval_summary
      - known_failures
  dataset_recipe_only:
    release_mode: recipe_only
    required_notes:
      - source_descriptions
      - collection_steps
      - filters
      - rights_constraints
      - non_redistribution_reason
  private_benchmark_public_report:
    release_mode: eval_private_report_public
    required_notes:
      - task_design
      - example_count
      - reviewer_profile_summary
      - contamination_policy
      - aggregate_results
```

---

## Appendix G: Documentation anti-patterns

| Anti-pattern | Why it is risky |
|---|---|
| “Language: multilingual” only | hides actual coverage |
| “Data: web” only | no provenance |
| “Reviewed by speakers” only | no reviewer profile or task scope |
| “Synthetic data used” only | no teacher model, prompt, or review process |
| “Evaluation: passed” only | no examples, metrics, or failure modes |
| “Open model” only | no data/recipe/eval/license clarity |
| “Known limitations: none” | likely false for low-resource projects |
| “Intended use: any” | unsafe and uninformative |

---

## Appendix H: Parking lot prompts for future work

These are prompts to generate additional project-specific validation material later.

```markdown
Create 20 near-language contrast examples for <language> and <related-language>, with reviewer notes.
```

```markdown
Create a reviewer calibration batch for <script> script fidelity, including correct, mixed-script, and wrong-script examples.
```

```markdown
Draft a dataset card limitations section for a corpus built from OCR, web text, and synthetic translations.
```

```markdown
Create public claim wording for an adapter evaluated on 80 native-reviewed examples but not validated for formal translation.
```

```markdown
Create a governance release decision for a private community archive used only for internal evaluation.
```

---

---

## Short summary

- Validation, evaluation, governance, and documentation answer different questions.
- Native validation is the central quality gate for low-resource language work.
- Use a lightweight error taxonomy with severity, not only a single quality score.
- Build a small native micro-eval before training or release claims.
- Keep train, validation, preference, and final evaluation data separate.
- Synthetic data is useful only when audited and kept separate from evaluation.
- LLM-as-a-judge can assist triage but should not replace native review.
- Open data is not always the right target; sensitive and community-held data may require gated, private, recipe-only, or no release.
- Dataset cards, model cards, data statements, and datasheets are not bureaucracy; they are how future users understand scope, provenance, limitations, and responsible use.
