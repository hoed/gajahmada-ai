# Templates and Checklists for Low-Resource Language Model Projects

This is a template shelf for low-resource language model projects. It is meant to be copied, adapted, shortened, and filled in during actual work.

The templates cover:

- language and script diagnosis;
- digital readiness;
- source inventory;
- corpus audit;
- OCR and speech routes;
- synthetic data;
- native review;
- evaluation splits;
- governance and release;
- fine-tuning lifecycle;
- chat templates;
- adapter lifecycle;
- export sanity;
- model and dataset documentation.

Use the smallest template that prevents a real mistake. Do not fill fields mechanically. The goal is traceability, reviewability, and safer decision-making.

The central rule is:

> A template is useful only if it makes the next decision clearer.

---

## How to use these templates

### Copy only what you need

A small diagnostic project may need only:

- language profile;
- digital readiness checklist;
- baseline test sheet;
- native review sheet;
- route decision sheet.

A dataset project may need:

- source inventory;
- source sample audit;
- language ID audit;
- split plan;
- dataset card mini-template.

A fine-tuning project may need:

- SFT dataset format checklist;
- chat template audit;
- adapter lifecycle sheet;
- evaluation lifecycle sheet;
- release checklist.

### Preserve uncertainty

Do not delete uncertainty. Mark it.

Use:

```yaml
status: <clear-unclear-unknown-not-applicable>
confidence: <low-medium-high>
notes: <notes>
```

Uncertainty is useful. False clarity is dangerous.

### Keep raw and reviewed fields separate

Avoid overwriting source claims with reviewer judgments.

Bad:

```yaml
language: <language-name>
```

Better:

```yaml
claimed_language: <language-name-from-source>
reviewed_language: <language-name-from-reviewer>
review_status: <unreviewed-reviewed-disputed>
```

### Mark synthetic data explicitly

Synthetic data should never be silently mixed with native-authored data.

Use:

```yaml
synthetic:
  used: <yes-or-no>
  teacher_model: <model-name>
  prompt_version: <version>
  native_reviewed: <yes-or-no>
```

---

## 1. Project setup templates

### 1.1 Project card

```yaml
project_card:
  project_name: <project-name>
  target_language: <language-name>
  target_variety: <dialect-variety-region-register>
  target_script:
    - <script>
  intended_tasks:
    - <translation-or-chat-or-qa-or-summarization-or-rag-or-asr>
  current_bottleneck: <language-scope-or-data-or-eval-or-training-or-governance>
  planned_artifact: <dataset-or-benchmark-or-adapter-or-model-or-rag-system-or-report>
  reviewers_available: <yes-or-no>
  data_sources_known: <yes-or-no>
  native_eval_available: <yes-or-no>
  rights_or_governance_status: <clear-unclear-restricted>
  next_decision: <decision>
```

### 1.2 Language profile

```yaml
language_profile:
  language_name: <language-name>
  endonym: <endonym-if-known>
  iso_639: <iso-code-if-known>
  glottocode: <glottocode-if-known>
  target_variety: <dialect-variety-region-register>
  regions:
    - <region>
  scripts:
    - <script-name>
  orthography_policy: <standard-community-mixed-unknown>
  related_languages:
    - <language-name>
  dominant_contact_languages:
    - <language-name>
  intended_tasks:
    - <task>
  reviewer_match_notes: <notes>
```

### 1.3 Language identifier sheet

```yaml
language_identifier:
  language_name: <language-name>
  endonym: <endonym-if-known>
  iso_639: <iso-code-if-known>
  glottocode: <glottocode-if-known>
  bcp_47_or_locale_tag: <tag-if-used>
  script_subtag: <script-subtag-if-used>
  region_subtag: <region-subtag-if-used>
  variant_or_orthography: <variant-or-orthography>
  macrolanguage_or_variety_issue: <yes-or-no>
  related_languages:
    - <language-name>
  contamination_risks:
    - <risk>
  metadata_confidence: <low-medium-high>
```

### 1.4 Script policy

```yaml
script_policy:
  target_language: <language-name>
  scripts_allowed:
    - <script>
  scripts_excluded:
    - <script>
  transliteration_allowed: <yes-or-no>
  romanization_allowed: <yes-or-no>
  mixed_script_allowed: <yes-or-no>
  evaluation_by_script: <yes-or-no>
  reviewer_can_read_each_script: <yes-or-no>
  reviewer_can_type_each_script: <yes-or-no>
  notes: <notes>
```

---

## 2. Digital readiness templates

### 2.1 Digital readiness checklist

```yaml
digital_readiness:
  unicode_coverage_checked: <yes-or-no>
  missing_characters_observed:
    - <character-or-description>
  normalization_policy: <nfc-or-nfd-or-nfkc-or-nfkd-or-mixed>
  font_support_checked: <yes-or-no>
  fonts_tested:
    - <font-name>
  tofu_or_broken_shaping_observed: <yes-or-no>
  keyboard_or_ime_available: <yes-or-no>
  keyboard_name_or_route: <name-or-route>
  mobile_input_available: <yes-or-no>
  locale_data_available: <yes-or-no>
  reviewer_can_read: <yes-or-no>
  reviewer_can_type: <yes-or-no>
  ocr_route_needed: <yes-or-no>
  notes: <notes>
```

### 2.2 Normalization policy

```yaml
normalization_policy:
  raw_text_preserved: <yes-or-no>
  normalized_text_created: <yes-or-no>
  normalization_form: <nfc-or-nfd-or-nfkc-or-nfkd>
  applied_before:
    - deduplication
    - tokenizer_diagnosis
    - evaluation
  exceptions:
    - <script-or-character-specific-note>
  reviewer_checked_after_normalization: <yes-or-no>
```

### 2.3 Font and rendering test

```yaml
font_rendering_test:
  target_language: <language-name>
  script: <script>
  sample_text_ids:
    - <id>
  devices_tested:
    - <desktop-browser-or-android-or-ios-or-pdf>
  fonts_tested:
    - <font-name>
  tofu_observed: <yes-or-no>
  broken_shaping_observed: <yes-or-no>
  reviewer_can_read: <yes-or-no>
  screenshot_saved: <yes-or-no>
  decision: <ready-needs-font-work-blocked>
```

### 2.4 Keyboard and input test

```yaml
keyboard_input_test:
  target_language: <language-name>
  script: <script>
  keyboard_or_ime_name: <name-or-unknown>
  desktop_input_available: <yes-or-no>
  mobile_input_available: <yes-or-no>
  reviewers_can_type_examples: <yes-or-no>
  correction_workflow_tested: <yes-or-no>
  input_errors_observed:
    - <error>
  decision: <ready-needs-keyboard-work-blocked>
```

---

## 3. Source and data acquisition templates

### 3.1 Source inventory

```yaml
source_inventory:
  project: <project-name>
  target_language: <language-name>
  target_script: <script>
  target_variety: <variety>
  sources:
    - source_id: <id>
      name: <name>
      type: <public-dataset-web-ocr-speech-lexicon-synthetic-community>
      url_or_location: <url-or-location>
      size_estimate: <size>
      claimed_language: <label>
      observed_language: <language-or-unknown>
      script: <script>
      license_or_rights: <license-or-unknown>
      redistribution_allowed: <yes-no-unknown>
      transformation_allowed: <yes-no-unknown>
      sensitivity: <low-medium-high>
      review_status: <unreviewed-sampled-reviewed-rejected>
      intended_use:
        - <pretraining-or-sft-or-rag-or-eval-or-diagnosis>
      decision: <keep-filter-reject-hold>
```

### 3.2 Source sample audit

```yaml
source_sample_audit:
  source_id: <id>
  source_type: <web-or-pdf-or-speech-or-dataset-or-synthetic>
  sample_size: <number>
  target_language_ratio_estimate: <percent>
  off_language_observed:
    - <language-or-type>
  script_mismatch_observed: <yes-or-no>
  boilerplate_observed: <yes-or-no>
  duplicate_risk: <low-medium-high>
  native_review_used: <yes-or-no>
  rights_status: <clear-unclear-restricted>
  decision: <keep-filter-reject-needs-more-sampling>
```

### 3.3 Dataset search sheet

```yaml
dataset_search:
  target_language: <language-name>
  alternate_names:
    - <name>
  endonyms:
    - <name>
  iso_codes:
    - <code>
  scripts:
    - <script>
  search_terms:
    - <term>
  datasets_found:
    - name: <dataset-name>
      url: <url>
      source_type: <parallel-or-monolingual-or-speech-or-benchmark>
      language_label: <label>
      script: <script-or-unknown>
      size: <size>
      license: <license-or-unknown>
      card_or_documentation: <yes-or-no>
      initial_decision: <inspect-use-reject>
```

### 3.4 Web corpus audit

```yaml
web_source_audit:
  source_name: <name>
  crawl_or_dataset: <common-crawl-oscar-glotcc-custom>
  target_language: <language-name>
  script_filter_used: <yes-or-no>
  lid_tool_used: <tool>
  boilerplate_filter_used: <yes-or-no>
  deduplication_used: <yes-or-no>
  quality_filter_used: <yes-or-no>
  source_urls_preserved: <yes-or-no>
  sample_reviewed_by_native: <yes-or-no>
  estimated_target_language_ratio: <percent>
  decision: <keep-filter-reject>
```

### 3.5 OCR pilot

```yaml
ocr_pilot:
  source_id: <id>
  source_type: <book-pdf-newspaper-image>
  script: <script>
  scan_quality: <low-medium-high>
  ocr_engine: <engine>
  language_pack: <language-or-script>
  pages_tested: <number>
  character_error_patterns:
    - <pattern>
  word_error_patterns:
    - <pattern>
  layout_errors_observed: <yes-or-no>
  native_correction_needed: <yes-or-no>
  estimated_correction_cost: <low-medium-high>
  rights_status: <clear-unclear-restricted>
  decision: <scale-correct-manually-reject>
```

### 3.6 Speech source sheet

```yaml
speech_source:
  source_id: <id>
  language: <language-name>
  variety: <variety>
  script_for_transcription: <script>
  source_type: <read-speech-conversation-radio-oral-history-elicitation>
  consent_status: <clear-unclear-restricted>
  speaker_metadata_available: <yes-or-no>
  transcription_available: <yes-or-no>
  transcription_policy: <orthographic-phonetic-normalized-mixed>
  validation_method: <native-review-crowd-review-expert-review>
  release_plan: <public-gated-private-recipe-only>
```

### 3.7 Lexicon source

```yaml
lexicon_source:
  source_name: <name>
  language: <language-name>
  script: <script>
  entries_count: <number>
  fields:
    - headword
    - part_of_speech
    - gloss
    - example
    - source_language_translation
  license: <license-or-unknown>
  use_case: <rag-terminology-prompting-seed-data>
```

---

## 4. Language ID and tokenizer templates

### 4.1 Language ID audit

```yaml
language_id_audit:
  dataset_name: <dataset-name>
  claimed_language: <language-name>
  target_variety: <variety>
  scripts_expected:
    - <script>
  lid_tool_used: <tool-name>
  lid_model_version: <version>
  sample_size: <number>
  target_language_estimated_ratio: <percent>
  related_language_estimated_ratio:
    - language: <language-name>
      percent: <percent>
  dominant_language_leakage:
    - language: <language-name>
      percent: <percent>
  manual_review_used: <yes-or-no>
  reviewer_notes: <notes>
  decision: <accept-filter-reject-needs-more-review>
```

### 4.2 Near-language contrast set

```yaml
near_language_contrast:
  target_language: <language-name>
  related_languages:
    - <language-name>
  examples:
    - target_sentence: <sentence>
      related_language_lookalike: <sentence-or-description>
      reviewer_note: <why-this-matters>
```

### 4.3 Tokenizer diagnosis

```yaml
tokenizer_diagnosis:
  target_language: <language-name>
  script: <script>
  sample_count: <number>
  normalization_form: <nfc-or-other>
  tokenizers_tested:
    - model: <model-name>
      tokenizer: <tokenizer-name>
      tokens_per_sentence_avg: <number>
      tokens_per_word_avg: <number>
      tokens_per_character_avg: <number>
      byte_fallback_observed: <yes-or-no>
      suspicious_fragmentation_examples:
        - <example>
      notes: <notes>
  best_candidate: <model-name>
  tokenizer_risk: <low-medium-high>
```

### 4.4 Tokenizer adaptation decision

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

---

## 5. Baseline and route-decision templates

### 5.1 Baseline test

```yaml
baseline_test:
  language: <language-name>
  script: <script-name>
  examples_count: <number>
  models_tested:
    - <model-name>
  systems_tested:
    - <mt-system-or-asr-system-or-rag-pipeline>
  tasks:
    - translation
    - summarization
    - qa
    - chat
    - script_preservation
    - near_language_contrast
  native_review_used: <yes-or-no>
  reviewer_profile: <native-or-bilingual-or-domain-expert>
  common_failures:
    - <failure>
  baseline_status: <usable-partial-weak-unknown>
  decision: <rag-or-sft-or-cpt-or-stop>
```

### 5.2 Route decision

```yaml
route_decision:
  target_language_defined: <yes-or-no>
  target_script_defined: <yes-or-no>
  target_variety_defined: <yes-or-no>
  digital_readiness_status: <ready-partial-blocked>
  language_id_risk: <low-medium-high>
  tokenizer_risk: <low-medium-high>
  baseline_status: <usable-partial-weak-unknown>
  native_eval_available: <yes-or-no>
  data_sources_available: <yes-or-no>
  rights_or_governance_clear: <yes-or-no>
  recommended_route: <rag-or-sft-or-cpt-sft-or-dpo-or-data-work-or-stop>
  reason: <reason>
```

### 5.3 Go / no-go

```yaml
go_no_go:
  scope_defined: <yes-or-no>
  script_policy_defined: <yes-or-no>
  digital_readiness_ready: <yes-or-no>
  tokenizer_risk_acceptable: <yes-or-no>
  baseline_test_done: <yes-or-no>
  native_eval_available: <yes-or-no>
  rights_or_governance_clear: <yes-or-no>
  route: <route>
  decision: <go-or-wait-or-stop>
```

---

## 6. Synthetic data templates

### 6.1 Synthetic seed batch

```yaml
synthetic_seed_batch:
  batch_id: <id>
  teacher_model: <model-name>
  prompt_version: <version>
  seed_sources:
    - <source>
  target_language: <language-name>
  script: <script>
  examples_generated: <number>
  examples_reviewed: <number>
  accepted: <number>
  revised: <number>
  rejected: <number>
  common_errors:
    - <error>
  related_language_drift: <yes-or-no>
  script_errors_observed: <yes-or-no>
  safe_to_scale: <yes-or-no>
  eval_independence_checked: <yes-or-no>
```

### 6.2 Synthetic data audit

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

---

## 7. Native review and evaluation templates

### 7.1 Reviewer profile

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

### 7.2 Native review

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

### 7.3 Side-by-side review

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

### 7.4 Lightweight error taxonomy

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

### 7.5 Native micro-eval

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

### 7.6 Evaluation split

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

### 7.7 Evaluation report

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

### 7.8 LLM judge audit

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

### 7.9 Contamination check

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

---

## 8. Fine-tuning lifecycle templates

### 8.1 SFT dataset format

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

### 8.2 DPO dataset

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

### 8.3 Chat template audit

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

### 8.4 Rendered prompt check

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

### 8.5 SFT route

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

### 8.6 CPT route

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

### 8.7 DPO pair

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

### 8.8 RAG route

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

### 8.9 Fine-tuning run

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

### 8.10 Failed run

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

---

## 9. Adapter, export, and release templates

### 9.1 Adapter lifecycle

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

### 9.2 Adapter release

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

### 9.3 Export sanity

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

### 9.4 Evaluation lifecycle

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

---

## 10. Governance and documentation templates

### 10.1 Governance review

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

### 10.2 Governed data questions

```yaml
governed_data_questions:
  data_holder: <person-or-institution>
  authority_to_permit_use: <person-community-institution-unclear>
  consent_required: <yes-or-no>
  sensitive_content_present: <yes-or-no>
  commercial_reuse_allowed: <yes-no-unknown>
  public_release_allowed: <yes-no-unknown>
  correction_or_removal_path: <yes-or-no>
  benefit_sharing_notes: <notes>
```

### 10.3 Release decision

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

### 10.4 Dataset card minimum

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

### 10.5 Model card minimum

```yaml
model_card_minimum:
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
  contact: <contact>
```

### 10.6 Data statement fields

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

### 10.7 Documentation checklist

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

### 10.8 Release checklist

```yaml
release_checklist:
  artifact_type: <dataset-or-adapter-or-merged-model-or-gguf-or-rag-system-or-benchmark>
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
  intended_use_documented: <yes-or-no>
  out_of_scope_use_documented: <yes-or-no>
  correction_or_removal_contact: <contact>
```

---

## 11. Case-reading templates

### 11.1 Case reading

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

### 11.2 Project-to-case map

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

## 12. Public-claim templates

### 12.1 Claims to avoid

Avoid:

- “supports \<language\>” without script, variety, or evaluation note;
- “native-level” without native evaluation;
- “community validated” without describing who validated what;
- “safe” without sensitivity review;
- “open” when only weights are public;
- “benchmark” when examples are synthetic-only and unreviewed;
- “improved” when only training loss improved;
- “multilingual” when only high-resource languages were tested;
- “adapter model” without base model and tokenizer information.

### 12.2 Better claim pattern

```yaml
public_claim:
  artifact: <model-or-dataset-or-adapter-or-benchmark>
  target_language: <language-name>
  target_script: <script>
  target_variety: <variety>
  evaluated_on: <number-and-type-of-examples>
  validation_method: <native-review-or-bilingual-review-or-other>
  intended_use:
    - <use>
  known_limitations:
    - <limitation>
  not_for:
    - <out-of-scope-use>
```

Examples:

```markdown
Evaluated on 120 native-reviewed examples in <script>.
```

```markdown
Known to drift into <related language> on long-form generation.
```

```markdown
Adapter for <base model>; requires the original tokenizer and chat template.
```

```markdown
Raw text is not redistributed; a dataset recipe and metadata are released instead.
```

---

## 13. Compact decision checklists

### 13.1 Before collecting data

```yaml
before_collecting_data:
  target_language_defined: <yes-or-no>
  target_script_defined: <yes-or-no>
  source_inventory_started: <yes-or-no>
  rights_or_permission_route_known: <yes-or-no>
  sensitive_content_risk_checked: <yes-or-no>
  reviewer_or_review_plan_available: <yes-or-no>
```

### 13.2 Before fine-tuning

```yaml
before_finetuning:
  target_language_defined: <yes-or-no>
  target_script_defined: <yes-or-no>
  dataset_format_chosen: <yes-or-no>
  training_data_validated: <yes-or-no>
  native_eval_held_out: <yes-or-no>
  tokenizer_diagnosis_done: <yes-or-no>
  chat_template_checked: <yes-or-no>
  baseline_eval_done: <yes-or-no>
  route_decision_recorded: <yes-or-no>
```

### 13.3 Before release

```yaml
before_release:
  validation_complete: <yes-or-no>
  evaluation_complete: <yes-or-no>
  export_eval_complete: <yes-or-no>
  documentation_complete: <yes-or-no>
  governance_review_complete: <yes-or-no>
  license_clear: <yes-or-no>
  known_failures_documented: <yes-or-no>
  correction_or_removal_contact: <yes-or-no>
```

---

## 14. Template bundles by project type

The individual templates above are useful, but most projects should not start by copying the entire shelf. Use bundles. A bundle is a small set of templates that fit one project shape.

### 14.1 Diagnostic bundle

Use this when the project is still trying to understand whether a language, script, model, or data route is feasible.

```yaml
diagnostic_bundle:
  required_templates:
    - project_card
    - language_profile
    - script_policy
    - digital_readiness
    - language_id_audit
    - tokenizer_diagnosis
    - baseline_test
    - route_decision
  minimum_output:
    - diagnosis_summary
    - common_failure_modes
    - recommended_next_route
  do_not_claim_yet:
    - model_support
    - native_quality
    - release_readiness
```

### 14.2 Data acquisition bundle

Use this when the main work is finding, sampling, cleaning, or documenting candidate material.

```yaml
data_acquisition_bundle:
  required_templates:
    - source_inventory
    - source_sample_audit
    - dataset_search
    - web_source_audit
    - source_card
    - rights_and_sensitivity_check
    - split_plan
  optional_templates:
    - ocr_pilot
    - speech_source
    - lexicon_source
    - synthetic_seed_batch
  minimum_output:
    - candidate_source_table
    - accepted_rejected_source_notes
    - rights_status
    - recommended_next_route
```

### 14.3 Validation and evaluation bundle

Use this when the project has data or model outputs and needs to decide whether they can be trusted.

```yaml
validation_evaluation_bundle:
  required_templates:
    - reviewer_profile
    - native_review
    - lightweight_error_taxonomy
    - native_micro_eval
    - evaluation_split
    - contamination_check
    - evaluation_report
  optional_templates:
    - side_by_side_review
    - llm_judge_audit
    - benchmark_design
    - disagreement_log
  minimum_output:
    - accepted_rejected_examples
    - error_distribution
    - heldout_eval_status
    - quality_claim_limits
```

### 14.4 Fine-tuning bundle

Use this when the project has validated examples and an evaluation set.

```yaml
finetuning_bundle:
  required_templates:
    - sft_dataset_format
    - chat_template_audit
    - rendered_prompt_check
    - baseline_test
    - finetuning_run
    - adapter_lifecycle
    - evaluation_lifecycle
    - export_sanity
  optional_templates:
    - cpt_route
    - dpo_dataset
    - dpo_pair
    - rag_route
    - failed_run
  minimum_output:
    - baseline_vs_tuned_comparison
    - model_or_adapter_dependency_record
    - export_eval_status
    - release_or_hold_decision
```

### 14.5 Release bundle

Use this when preparing a dataset, benchmark, model, adapter, RAG system, or recipe for sharing.

```yaml
release_bundle:
  required_templates:
    - governance_review
    - release_decision
    - dataset_card_minimum
    - model_card_minimum
    - data_statement_fields
    - documentation_checklist
    - release_checklist
    - public_claim
    - redaction_checklist
  optional_templates:
    - correction_request_log
    - maintenance_plan
    - changelog
  minimum_output:
    - release_mode
    - intended_use
    - out_of_scope_use
    - known_failure_modes
    - correction_or_removal_contact
```

---

## 15. Decision and evidence templates

These templates preserve why a choice was made. They are useful because low-resource language projects often change direction: SFT becomes RAG, RAG becomes benchmark-first, public release becomes recipe-only, or a single-script target becomes multi-script.

### 15.1 Decision log

```yaml
decision_log:
  decision_id: <id>
  date: <date>
  decision: <decision>
  alternatives_considered:
    - <alternative>
  evidence_used:
    - <source-or-test-or-review>
  assumptions:
    - <assumption>
  uncertainty:
    - <uncertainty>
  risks:
    - <risk>
  reversible: <yes-or-no>
  review_after: <date-or-condition>
  owner: <person-or-team>
```

### 15.2 Evidence ledger

Use this when a public claim, route decision, or release decision needs a traceable basis.

```yaml
evidence_ledger:
  claim_or_decision: <claim-or-decision>
  evidence_items:
    - evidence_id: <id>
      type: <native-review-or-eval-or-source-audit-or-doc-link-or-baseline>
      description: <description>
      strength: <weak-moderate-strong>
      limitations:
        - <limitation>
  missing_evidence:
    - <missing-item>
  allowed_claim: <narrow-claim>
  disallowed_claims:
    - <overclaim>
```

### 15.3 Risk register

```yaml
risk_register:
  project: <project-name>
  risks:
    - risk_id: <id>
      category: <language-data-eval-governance-training-deployment>
      description: <risk>
      likelihood: <low-medium-high>
      impact: <low-medium-high>
      mitigation: <mitigation>
      status: <open-monitoring-mitigated-accepted>
      owner: <person-or-team>
```

### 15.4 Scope change log

```yaml
scope_change_log:
  change_id: <id>
  date: <date>
  changed_field: <language-script-variety-task-domain-release-mode>
  previous_scope: <previous>
  new_scope: <new>
  reason: <reason>
  affected_artifacts:
    - <dataset-or-eval-or-model-or-card>
  revalidation_needed:
    - <check>
  decision_owner: <person-or-team>
```

### 15.5 Known failure mode record

```yaml
known_failure_mode:
  failure_id: <id>
  artifact: <dataset-or-model-or-adapter-or-rag-system>
  observed_in: <baseline-or-eval-or-review-or-deployment>
  description: <failure>
  affected_language_or_script: <language-script-variety>
  examples:
    - <example-id>
  severity: <minor-major-critical>
  mitigation:
    - <mitigation>
  should_disclose_in_release: <yes-or-no>
```

---

## 16. Diagnostic mini-lab templates

These templates convert diagnosis into small experiments. They are intentionally small because the first useful diagnosis often fits in a few dozen examples.

### 16.1 Representative text packet

```yaml
representative_text_packet:
  target_language: <language-name>
  target_script: <script>
  target_variety: <variety>
  examples:
    - id: <id>
      category: <everyday-or-formal-or-name-or-morphology-or-near-language-or-long-context>
      text: <text>
      source: <native-authored-or-reviewer-written-or-source-id>
      notes: <notes>
  reviewer_confirmed_representative: <yes-or-no>
```

### 16.2 Rendering check

```yaml
rendering_check:
  target_language: <language-name>
  script: <script>
  sample_ids:
    - <id>
  platforms_tested:
    - <browser-or-android-or-ios-or-pdf-or-annotation-tool>
  fonts_tested:
    - <font-name>
  tofu_observed: <yes-or-no>
  broken_shaping_observed: <yes-or-no>
  reviewer_can_read: <yes-or-no>
  screenshots_saved: <yes-or-no>
  decision: <ready-needs-font-work-blocked>
```

### 16.3 Unicode normalization probe

```yaml
unicode_normalization_probe:
  target_language: <language-name>
  script: <script>
  raw_examples:
    - <example-id>
  forms_tested:
    - NFC
    - NFD
    - NFKC
    - NFKD
  visually_identical_strings_with_different_codepoints: <yes-or-no>
  meaning_or_orthography_changed_by_compatibility_normalization: <yes-no-unknown>
  chosen_storage_form: <NFC-or-NFD-or-NFKC-or-NFKD-or-mixed>
  raw_text_preserved: <yes-or-no>
  reviewer_checked_after_normalization: <yes-or-no>
```

### 16.4 Typing and correction probe

```yaml
typing_correction_probe:
  target_language: <language-name>
  script: <script>
  reviewers:
    - <anonymous-reviewer-id>
  input_methods_tested:
    - <keyboard-ime-mobile-app-or-transliteration-route>
  correction_task:
    examples_corrected: <number>
    average_time_per_example: <duration-or-unknown>
    common_input_errors:
      - <error>
  reviewer_can_complete_annotation_workflow: <yes-or-no>
  blocker: <none-keyboard-font-mobile-tooling-training-needed>
```

### 16.5 Script distribution audit

```yaml
script_distribution_audit:
  dataset_or_source: <name>
  claimed_language: <language-name>
  expected_scripts:
    - <script>
  observed_script_distribution:
    - script: <script>
      percent: <percent>
  unexpected_scripts:
    - <script>
  script_id_tool_used: <tool-or-manual>
  manual_spot_check_used: <yes-or-no>
  decision: <accept-filter-split-by-script-reject>
```

### 16.6 Language ID stress test

```yaml
language_id_stress_test:
  target_language: <language-name>
  related_languages:
    - <language-name>
  test_sets:
    - name: <short-text-or-boilerplate-or-related-language-or-script-mixed>
      examples: <number>
  lid_tools_tested:
    - <tool-name>
  confusion_observed:
    - target: <language>
      confused_as: <language>
      pattern: <short-text-or-related-language-or-script>
  decision: <use-as-filter-use-as-triage-do-not-trust>
```

### 16.7 Tokenizer comparison lab

```yaml
tokenizer_comparison_lab:
  target_language: <language-name>
  script: <script>
  sample_packet: <packet-id>
  tokenizers:
    - tokenizer: <tokenizer-id>
      model_family: <model-family>
      tokens_per_word_avg: <number>
      tokens_per_character_avg: <number>
      longest_example_tokens: <number>
      byte_fallback_observed: <yes-or-no>
      suspicious_examples:
        - <example-id>
  best_candidate: <tokenizer-id>
  tokenizer_risk: <low-medium-high-critical>
```

### 16.8 Baseline prompt packet

```yaml
baseline_prompt_packet:
  target_language: <language-name>
  script: <script>
  prompts:
    - id: <id>
      category: <translation-qa-script-fidelity-near-language-local-reference-long-context>
      prompt: <prompt>
      expected_review_focus:
        - <meaning-or-naturalness-or-script-or-contamination>
  reviewers_needed:
    - <native-or-bilingual-or-domain-expert>
```

---

## 17. Data acquisition operation templates

These templates record work that often disappears: filters, rejected sources, OCR correction costs, and speech transcription choices.

### 17.1 Source card

```yaml
source_card:
  source_id: <id>
  title_or_name: <name>
  source_type: <web-corpus-public-dataset-pdf-book-speech-lexicon-synthetic-community>
  location_or_url: <url-or-archive-note>
  date_accessed: <date>
  claimed_language: <language-name>
  observed_language: <language-or-unknown>
  observed_script: <script-or-unknown>
  estimated_size: <size>
  rights_or_license: <license-or-unknown>
  sensitivity: <low-medium-high>
  sample_review_status: <unreviewed-sampled-reviewed-rejected>
  likely_use: <diagnosis-rag-cpt-sft-eval-do-not-use>
  decision: <keep-filter-hold-reject>
```

### 17.2 Web filtering log

```yaml
web_filtering_log:
  source_name: <name>
  raw_documents: <number>
  filters:
    - name: <language-id>
      kept: <number>
      rejected: <number>
      notes: <notes>
    - name: <script-filter>
      kept: <number>
      rejected: <number>
      notes: <notes>
    - name: <boilerplate-removal>
      kept: <number>
      rejected: <number>
      notes: <notes>
    - name: <deduplication>
      kept: <number>
      rejected: <number>
      notes: <notes>
  native_sample_reviewed: <yes-or-no>
  final_candidate_documents: <number>
```

### 17.3 Review bucket log

```yaml
review_bucket_log:
  sample_batch: <batch-id>
  reviewed_items: <number>
  buckets:
    keep: <number>
    inspect: <number>
    related_language: <number>
    boilerplate: <number>
    wrong_script: <number>
    sensitive_or_restricted: <number>
    reject: <number>
  reviewer_notes_summary: <summary>
  next_action: <scale-filter-change-source-stop>
```

### 17.4 OCR correction log

```yaml
ocr_correction_log:
  source_id: <id>
  pages_tested: <number>
  ocr_engine: <engine>
  language_or_script_pack: <pack>
  correction_sample:
    lines_reviewed: <number>
    character_errors:
      - <error>
    word_errors:
      - <error>
    layout_errors:
      - <error>
  estimated_manual_correction_cost: <low-medium-high>
  corrected_text_safe_for_training: <yes-no-unknown>
  decision: <scale-correct-manually-reject>
```

### 17.5 Transcription policy

```yaml
transcription_policy:
  language: <language-name>
  variety: <variety>
  script: <script>
  transcription_type: <orthographic-phonetic-normalized-translation-aligned>
  spelling_policy: <standard-community-speaker-specific-mixed>
  nonverbal_events_policy: <omit-mark-standardize>
  code_switching_policy: <mark-preserve-normalize>
  speaker_metadata_policy: <collect-minimal-collect-rich-do-not-release>
  consent_status: <clear-unclear-restricted>
  reviewer_training_needed: <yes-or-no>
```

### 17.6 Acquisition experiment card

```yaml
acquisition_experiment:
  experiment_id: <id>
  experiment_type: <100-document-audit-or-10-page-ocr-pilot-or-25-synthetic-examples-or-speech-pilot>
  goal: <goal>
  inputs:
    - <source-or-seed>
  method_summary: <summary>
  review_method: <native-review-or-automatic-only-or-mixed>
  result_summary: <summary>
  next_decision: <scale-revise-route-stop>
```

---

## 18. Evaluation and benchmark templates

These templates make small evaluations repeatable. They are deliberately more detailed than a leaderboard row.

### 18.1 Benchmark design card

```yaml
benchmark_design_card:
  benchmark_name: <name>
  target_language: <language-name>
  target_script: <script>
  target_variety: <variety>
  intended_use: <diagnosis-model-comparison-regression-release-gate>
  tasks:
    - <task>
  example_count: <number>
  examples_native_authored: <yes-or-no>
  examples_native_reviewed: <yes-or-no>
  synthetic_examples_included: <yes-or-no>
  synthetic_examples_marked: <yes-or-no>
  public_release_mode: <public-private-gated>
  contamination_controls:
    - <control>
  limitations:
    - <limitation>
```

### 18.2 Evaluation item card

```yaml
evaluation_item_card:
  item_id: <id>
  task: <translation-qa-summarization-rag-script-fidelity-near-language-contrast>
  prompt: <prompt>
  reference_or_review_note: <reference-or-note>
  source: <native-authored-translated-synthetic-adapted>
  target_language: <language-name>
  target_script: <script>
  target_variety: <variety>
  expected_failure_modes:
    - <failure-mode>
  should_remain_private: <yes-or-no>
```

### 18.3 Disagreement log

```yaml
disagreement_log:
  item_id: <id>
  reviewers:
    - <anonymous-reviewer-id>
  disagreement_type: <meaning-naturalness-script-variety-register-sensitive-content>
  reviewer_positions:
    - reviewer_id: <id>
      judgment: <accept-revise-reject-unsure>
      reason: <reason>
  interpretation: <dialect-difference-orthography-difference-unclear-item-model-error>
  decision: <keep-with-note-revise-drop-needs-more-review>
```

### 18.4 Regression test set

```yaml
regression_test_set:
  set_name: <name>
  purpose: <script-drift-export-regression-related-language-contamination-chat-template>
  examples:
    - <example-id>
  run_before:
    - base_model_eval
    - adapter_eval
    - merge_eval
    - export_eval
  pass_condition: <condition>
  failure_action: <debug-template-debug-tokenizer-debug-data-hold-release>
```

### 18.5 RAG evaluation item

```yaml
rag_evaluation_item:
  item_id: <id>
  question: <question>
  target_answer_language: <language-name>
  expected_documents:
    - <document-id>
  retrieval_relevance_score: <1-5-or-unknown>
  answer_faithfulness_score: <1-5-or-unknown>
  language_quality_score: <1-5-or-unknown>
  script_fidelity_score: <1-5-or-unknown>
  reviewer_notes: <notes>
```

---

## 19. Fine-tuning implementation detail templates

These templates record choices that are easy to forget but can change training behavior.

### 19.1 Prompt language policy

```yaml
prompt_language_policy:
  target_language: <language-name>
  response_language: <language-name>
  prompt_language: <target-language-or-bridge-language-or-bilingual>
  bridge_language_if_any: <language-name-or-none>
  script_tags_used: <yes-or-no>
  examples:
    - <example-id>
  reason_for_policy: <reason>
  risks:
    - <bridge-language-leakage-or-script-drift-or-style-mismatch>
```

### 19.2 Loss masking decision

```yaml
loss_masking_decision:
  dataset_format: <text-or-prompt-completion-or-conversational>
  train_on_prompt_tokens: <yes-or-no>
  train_on_assistant_tokens_only: <yes-or-no>
  completion_only_loss: <yes-or-no>
  reason: <reason>
  rendered_example_checked: <yes-or-no>
  risk_if_wrong:
    - <prompt-copying-or-role-confusion-or-format-overfit>
```

### 19.3 Dataset shape ablation note

```yaml
dataset_shape_ablation:
  experiment_id: <id>
  shapes_compared:
    - text
    - prompt_completion
    - messages
  same_examples_used: <yes-or-no>
  same_chat_template_used: <yes-or-no>
  evaluation_set: <eval-set-name>
  observed_differences:
    - <difference>
  decision: <chosen-shape>
```

### 19.4 Chat-template regression

```yaml
chat_template_regression:
  model: <model-id>
  tokenizer: <tokenizer-id>
  runtimes_tested:
    - <transformers-or-vllm-or-ollama-or-llama-cpp-or-sglang>
  training_rendered_prompt_saved: <yes-or-no>
  runtime_rendered_prompt_saved: <yes-or-no>
  template_matches_training: <yes-or-no>
  eos_or_stop_tokens_match: <yes-or-no>
  generation_differences_observed:
    - <difference>
  decision: <pass-fix-template-fix-eos-hold-release>
```

### 19.5 Export comparison run

```yaml
export_comparison_run:
  run_id: <id>
  artifacts_compared:
    - base_model
    - adapter_model
    - merged_model
    - gguf_or_other_export
  eval_set: <eval-set-name>
  same_prompts_used: <yes-or-no>
  same_decoding_config_used: <yes-or-no>
  same_chat_template_used: <yes-or-no>
  differences:
    - <difference>
  release_safe: <yes-or-no>
```

### 19.6 Adapter dependency record

```yaml
adapter_dependency_record:
  adapter_repo: <repo-id>
  base_model_repo: <repo-id>
  base_model_revision: <commit-or-tag>
  tokenizer_repo: <repo-id>
  tokenizer_revision: <commit-or-tag>
  peft_config: <included-or-linked>
  chat_template_source: <tokenizer-config-or-custom-or-model-card>
  quantization_assumptions: <none-4bit-8bit-other>
  tested_runtime:
    - <runtime>
  known_incompatibilities:
    - <incompatibility>
```

---

## 20. Maintenance and feedback templates

Release is not the end of a language project. Low-resource artifacts especially need correction paths because small datasets, script issues, and variety mismatch can surface later.

### 20.1 Changelog

```yaml
changelog_entry:
  version: <version>
  date: <date>
  artifact: <dataset-or-model-or-adapter-or-benchmark>
  changes:
    - <change>
  reason_for_change: <reason>
  affected_evaluations:
    - <eval-set-or-test>
  migration_notes: <notes>
```

### 20.2 Correction request log

```yaml
correction_request_log:
  request_id: <id>
  date_received: <date>
  artifact: <dataset-or-model-or-output-or-card>
  requester_type: <speaker-reviewer-researcher-rights-holder-user>
  issue_type: <language-error-sensitive-content-rights-removal-metadata-other>
  description: <description>
  action_taken: <corrected-removed-deferred-rejected-needs-review>
  date_resolved: <date-or-open>
  public_note_needed: <yes-or-no>
```

### 20.3 Periodic revalidation plan

```yaml
periodic_revalidation_plan:
  artifact: <dataset-or-model-or-benchmark-or-rag-index>
  trigger:
    - <new-version-or-new-data-or-user-report-or-time-interval>
  checks_to_rerun:
    - native_micro_eval
    - script_fidelity
    - related_language_contamination
    - export_sanity
    - documentation_links
  owner: <person-or-team>
  next_review_date: <date>
```

### 20.4 Redaction checklist

```yaml
redaction_checklist:
  artifact: <dataset-card-model-card-report-release-notes>
  personal_information_removed: <yes-or-no>
  private_reviewer_details_removed: <yes-or-no>
  sensitive_locations_removed_or_generalized: <yes-or-no>
  restricted_source_details_removed_or_generalized: <yes-or-no>
  internal_paths_removed: <yes-or-no>
  API_keys_or_tokens_absent: <yes-or-no>
  private_eval_examples_not_disclosed: <yes-or-no>
```

---

## 21. Reviewer and contributor workflow templates

These templates are not meant to bureaucratize volunteer or community work. They are memory aids for making review labor visible and interpretable.

### 21.1 Reviewer onboarding packet

```yaml
reviewer_onboarding_packet:
  target_language: <language-name>
  target_variety: <variety>
  target_script: <script>
  review_task: <data-validation-or-output-evaluation-or-preference-ranking>
  examples_to_review: <number>
  estimated_time: <duration>
  error_categories:
    - <category>
  accept_revise_reject_definition: <summary>
  uncertainty_policy: <mark-unsure-do-not-force>
  compensation_or_credit: <summary>
  privacy_note: <summary>
```

### 21.2 Review batch card

```yaml
review_batch_card:
  batch_id: <id>
  reviewer_id: <anonymous-id>
  item_count: <number>
  task_type: <data-validation-output-eval-preference-ranking>
  language: <language-name>
  script: <script>
  source_or_model: <source-or-model-id>
  start_time: <time-or-unknown>
  end_time: <time-or-unknown>
  fatigue_or_confidence_notes: <notes>
  batch_decision: <usable-needs-more-review-discard>
```

### 21.3 Community feedback log

```yaml
community_feedback_log:
  feedback_id: <id>
  date: <date>
  artifact: <dataset-or-model-or-demo-or-report>
  feedback_source: <speaker-reviewer-community-group-user-researcher>
  feedback_type: <language-quality-script-variety-sensitivity-rights-usability>
  summary: <summary>
  response: <planned-done-deferred-not-actionable>
  follow_up_needed: <yes-or-no>
```

---

## 22. Anti-pattern checks

Use these as short pre-release or pre-training checks.

### 22.1 Template anti-patterns

| Anti-pattern | Better behavior |
|---|---|
| Filling every field with guessed values | Use `unknown` and explain uncertainty |
| Deleting reviewer disagreement | Preserve disagreement and interpret it |
| Mixing raw and reviewed language labels | Keep claimed and reviewed labels separate |
| Treating templates as compliance | Use them to improve decisions |
| Copying model-card fields without content | Write narrower, honest claims |
| Marking synthetic data only in comments | Add explicit structured metadata |
| Hiding failed runs | Keep failed-run notes; they prevent repeat errors |
| Releasing without correction path | Add contact and maintenance policy |

### 22.2 Blank-field policy

```yaml
blank_field_policy:
  allowed_values:
    - unknown
    - not_applicable
    - not_checked
    - restricted
  forbidden_values:
    - guessed
    - probably
    - copied_from_other_project_without_verification
  rule: <a-blank-field-is-better-than-a-false-field>
```

### 22.3 Minimum field set by artifact

| Artifact | Minimum fields |
|---|---|
| dataset | language, script, source, license/rights, validation status, intended use |
| benchmark | task, language, script, native review, contamination controls, release mode |
| adapter | base model, tokenizer, chat template, PEFT config, eval, limitations |
| model | base, data, tokenizer, training route, eval, known failures, license |
| RAG system | documents, retrieval method, answer language, faithfulness eval, access control |
| speech corpus | consent, speaker metadata policy, transcription policy, validation, release mode |

---

## 23. Quick copy blocks

These small blocks are useful in README files, model cards, dataset cards, or internal reports.

### 23.1 Narrow support claim

```markdown
This artifact targets <language> in <script>, with emphasis on <variety-or-register>. It has not been validated for all dialects, scripts, or domains associated with the language name.
```

### 23.2 Synthetic data disclosure

```markdown
Some training examples were synthetically generated using <teacher-model>. Synthetic examples were marked in metadata and reviewed on a sampled basis by <reviewer-profile>. The evaluation set was kept separate from synthetic generation prompts.
```

### 23.3 Adapter dependency note

```markdown
This is an adapter, not a complete standalone model. It requires <base-model>, the original tokenizer, the recorded chat template, and the included PEFT configuration.
```

### 23.4 Known failure note

```markdown
Known failure modes include <failure-mode-1>, <failure-mode-2>, and <failure-mode-3>. These failures are more likely in <script-domain-or-task-condition>.
```

### 23.5 Recipe-only release note

```markdown
Raw data is not redistributed because <rights-or-governance-reason>. This release provides source descriptions, processing notes, and reproducible metadata where possible.
```

---

## 24. Template FAQ

### Should every project use every template?

No. A template shelf is not a checklist to complete end-to-end. Use the smallest set that prevents real mistakes.

### What should be filled first?

Fill the fields that affect the next decision: language, script, data source, review status, eval separation, license, and route decision.

### Is `unknown` acceptable?

Yes. `unknown` is better than an invented answer. The next action should be to resolve the unknown if it matters.

### Should reviewer disagreement be averaged away?

Usually no. Disagreement may reveal dialect, script, register, or task ambiguity. Record it.

### Should templates be included in the public release?

Some should. Dataset cards, model cards, release notes, limitations, known failures, and contact paths are public-facing. Reviewer identities, private examples, internal paths, sensitive source details, and private evaluation items may need redaction.

### Can an LLM fill these templates?

An LLM can draft, normalize, or summarize template content, but it should not invent source facts, reviewer judgments, licenses, permissions, or native-language validation.

---

## Public source shelf

These sources are useful for understanding why these templates emphasize documentation, dataset formats, adapters, chat templates, and governance.

- [Hugging Face Dataset Cards](https://huggingface.co/docs/hub/datasets-cards)
- [Hugging Face Model Cards](https://huggingface.co/docs/hub/en/model-cards)
- [Reusable Templates and Guides for Documenting Datasets and Models](https://arxiv.org/abs/2108.07374)
- [Data Statements for Natural Language Processing](https://aclanthology.org/Q18-1041/)
- [Datasheets for Datasets](https://arxiv.org/abs/1803.09010)
- [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer)
- [TRL DPOTrainer](https://huggingface.co/docs/trl/en/dpo_trainer)
- [Transformers chat templates](https://huggingface.co/docs/transformers/en/chat_templating)
- [Transformers PEFT integration](https://huggingface.co/docs/transformers/en/peft)
- [CARE Principles for Indigenous Data Governance](https://datascience.codata.org/articles/10.5334/dsj-2020-043/)
- [Traditional Knowledge Labels](https://localcontexts.org/labels/traditional-knowledge-labels/)

---


- [Human Evaluation Datasheet](https://arxiv.org/abs/2103.09710)
- [CARE Principles for Indigenous Data Governance](https://datascience.codata.org/articles/10.5334/dsj-2020-043)
- [Traditional Knowledge Labels](https://localcontexts.org/labels/traditional-knowledge-labels/)
- [TRL dataset formats](https://huggingface.co/docs/trl/dataset_formats)
- [PEFT documentation](https://huggingface.co/docs/peft/en/index)

## Recent-source and implementation-intake templates

Fast-moving sources such as Hugging Face posts, Unsloth model-family guides, model cards, dataset cards, and release blogs should be captured systematically. A useful new article may not belong in the main text immediately, but it should not be lost.

### Recent source intake

```yaml
recent_source_intake:
  title: <title>
  url: <url>
  source_type: <blog-docs-model-card-dataset-card-paper-github-forum>
  publisher_or_org: <publisher>
  publication_or_update_date: <date>
  retrieved_date: <date>
  topic:
    - <fine-tuning-or-dataset-or-model-or-evaluation-or-ocr-or-speech-or-governance>
  primary_artifact:
    - <model-or-dataset-or-code-or-method-or-benchmark-or-tutorial>
  target_languages_or_regions:
    - <language-or-region-or-none>
  practical_lessons:
    - <lesson>
  possible_guide_destination:
    - <01-or-02-or-03-or-04-or-05-or-06-or-07-or-parking-lot>
  confidence:
    source_quality: <low-medium-high>
    relevance: <low-medium-high>
  not_safe_to_claim:
    - <claim>
```

### Model-family tutorial intake

```yaml
model_family_tutorial_intake:
  model_family: <qwen-or-gemma-or-llama-or-smollm-or-other>
  tutorial_url: <url>
  tool_stack:
    - <unsloth-or-trl-or-peft-or-transformers-or-llama.cpp-or-ollama>
  supported_routes:
    - <sft-or-cpt-or-dpo-or-rl-or-export>
  dataset_format_assumptions:
    - <text-or-messages-or-prompt-completion-or-preference>
  chat_template_required: <yes-or-no>
  export_formats:
    - <gguf-or-safetensors-or-adapter-or-merged-model>
  low_resource_language_notes:
    - <note>
  evaluation_required_after:
    - <training-or-merge-or-quantization-or-export>
  caveats:
    - <caveat>
```

### Unsloth run card

```yaml
unsloth_run_card:
  run_id: <id>
  date: <date>
  model_family: <model-family>
  base_model: <repo-id>
  route: <sft-or-cpt-or-dpo-or-rl>
  unsloth_doc_or_notebook_used: <url>
  dataset_name: <dataset>
  dataset_format: <text-or-messages-or-prompt-completion-or-preference>
  chat_template:
    source: <unsloth-template-or-tokenizer-config-or-custom>
    rendered_examples_saved: <yes-or-no>
  lora_or_qlora:
    method: <lora-or-qlora-or-full>
    rank: <rank>
    alpha: <alpha>
  eval_before_training: <yes-or-no>
  eval_after_training: <yes-or-no>
  export:
    format: <gguf-or-safetensors-or-adapter-or-merged>
    same_template_verified: <yes-or-no>
    eos_token_verified: <yes-or-no>
    eval_after_export: <yes-or-no>
  known_failures:
    - <failure>
```

### Export regression item

```yaml
export_regression_item:
  prompt_id: <id>
  prompt_language: <language-name>
  script: <script>
  expected_behavior: <short-description>
  tested_artifacts:
    - artifact: <hf-adapter-or-merged-or-gguf-or-ollama-or-vllm>
      output_saved: <yes-or-no>
      passes: <yes-or-no>
      failure_type:
        - <template-or-eos-or-tokenizer-or-quantization-or-runtime>
  reviewer_notes: <notes>
```

### Reasoning-language drift check

```yaml
reasoning_language_drift_check:
  model: <model-id>
  prompt_language: <language-name>
  target_answer_language: <language-name>
  training_reasoning_data_languages:
    - <language-or-unknown>
  answer_language_correct: <yes-or-no>
  explanation_language_correct: <yes-or-no>
  reasoning_or_scratchpad_language_visible: <language-or-not-visible>
  english_drift_observed: <yes-or-no>
  reviewer_acceptability: <accept-revise-reject>
  notes: <notes>
```

### OCR model-card check

```yaml
ocr_model_card_check:
  model_name: <model-id>
  source_url: <url>
  claimed_languages_or_scripts:
    - <language-or-script>
  layout_aware: <yes-no-unknown>
  tables_or_math_supported: <yes-no-unknown>
  license: <license-or-unknown>
  target_script_tested: <yes-or-no>
  page_sample_count: <number>
  reviewer_correction_needed: <yes-or-no>
  common_errors:
    - <error>
  use_decision: <pilot-scale-reject>
```

### Synthetic generation tool intake

```yaml
synthetic_generation_tool_intake:
  tool_or_workflow: <name>
  source_url: <url>
  teacher_model: <model-or-unknown>
  no_code_or_code: <no-code-code-mixed>
  output_format:
    - <messages-or-prompt-completion-or-preference-or-qa>
  seed_data_required: <yes-or-no>
  target_language_prompting_possible: <yes-or-no>
  native_review_required: <yes>
  eval_independence_plan: <plan>
  disclosure_needed_in_dataset_card: <yes>
  safe_to_use_for:
    - <drafts-or-augmentation-or-triage>
  not_safe_to_use_for:
    - <ground-truth-evaluation-or-unreviewed-release>
```

### New material destination decision

```yaml
new_material_destination:
  material_id: <id>
  title: <title>
  should_enter_public_text: <yes-no-later>
  if_yes_destination:
    - <01-or-02-or-03-or-04-or-05-or-06-or-07>
  if_later_destination:
    - <parking-lot-or-case-shelf-or-link-shelf>
  reason:
    - <reason>
  risks:
    - <too-new-or-uncertain-or-vendor-specific-or-not-low-resource-specific>
  next_action: <summarize-test-ignore-revisit>
```

## Expanded template bank: HF source mining, Unsloth experiments, OCR, encoders, and reasoning-language checks

These templates are for turning new posts, model cards, papers, tools, and community examples into practical project assets. The goal is not to collect more links. The goal is to turn each useful source into a decision, check, route, or warning.

### HF source mining log

```yaml
hf_source_mining_log:
  search_date: "<yyyy-mm-dd>"
  search_queries:
    - "<query-1>"
    - "<query-2>"
  source_found:
    title: "<title>"
    url: "<url>"
    source_type: "<blog-model-card-dataset-card-paper-docs-github-issue-forum-space>"
    freshness: "<current-recent-historical>"
    authority_level: "<official-model-card-community-paper-issue-unknown>"
  low_resource_relevance:
    relevance_level: "<direct-analogous-background-only>"
    language_or_script_named: "<yes-no>"
    data_scarcity_discussed: "<yes-no>"
    evaluation_discussed: "<yes-no>"
    governance_or_license_discussed: "<yes-no>"
  extracted_value:
    decision_it_informs: "<base-model-data-eval-training-release-none>"
    reusable_warning: "<warning-or-empty>"
    reusable_template_needed: "<yes-no>"
    include_in_public_guide: "<yes-no-later>"
  destination:
    guide_section: "<01-02-03-04-05-06-07-parking-lot>"
    reason: "<why>"
```

### Model-card reading card

```yaml
model_card_reading_card:
  model_id: "<org/model>"
  url: "<url>"
  model_role: "<chat-base-encoder-embedding-reranker-ocr-vlm-asr-translation-other>"
  parameters: "<number-or-unknown>"
  license: "<license>"
  target_language_claim:
    languages_listed: ["<language>"]
    target_language_directly_listed: "<yes-no>"
    scripts_listed: ["<script>"]
    dialect_or_variety_listed: "<yes-no>"
  files_and_format:
    transformers_layout: "<yes-no>"
    safetensors: "<yes-no>"
    gguf: "<yes-no>"
    adapter_only: "<yes-no>"
    tokenizer_present: "<yes-no>"
    chat_template_present: "<yes-no>"
  evaluation_claims:
    benchmarks_named: ["<benchmark>"]
    low_resource_eval_visible: "<yes-no>"
    multilingual_eval_visible: "<yes-no>"
    native_eval_visible: "<yes-no>"
  first_tests:
    tokenizer_pressure_check: "<done-not-done>"
    native_micro_eval: "<done-not-done>"
    near_language_contrast: "<done-not-done>"
    export_test: "<done-not-done-not-needed>"
  decision: "<shortlist-reject-case-shelf-only>"
```

### Dataset-card risk card

```yaml
dataset_card_risk_card:
  dataset_id: "<org/dataset>"
  url: "<url>"
  dataset_type: "<raw-text-parallel-instruction-speech-ocr-eval-synthetic-mixed>"
  language_scope:
    target_language: "<language>"
    scripts: ["<script>"]
    dialect_or_variety: "<if-known>"
  provenance:
    source_visible: "<yes-no-partial>"
    collection_method: "<summary>"
    cleaning_method: "<summary>"
    deduplication: "<yes-no-unknown>"
    language_id_method: "<summary-or-unknown>"
  rights:
    license: "<license-or-unknown>"
    redistribution_allowed: "<yes-no-unknown>"
    sensitive_content: "<yes-no-unknown>"
    community_permission_needed: "<yes-no-unknown>"
  use_decision:
    use_for_training: "<yes-no-after-review>"
    use_for_eval: "<yes-no-after-review>"
    use_for_case_study: "<yes-no>"
    release_mode: "<public-gated-recipe-only-private-no-release>"
```

### Unsloth experiment intake

```yaml
unsloth_experiment_intake:
  article_or_doc: "<title-url>"
  model_family: "<gemma-qwen-llama-mistral-deepseek-other>"
  route: "<sft-dpo-grpo-cpt-inference-export>"
  claimed_hardware:
    gpu: "<gpu-or-unknown>"
    vram: "<gb-or-unknown>"
    colab_or_kaggle_possible: "<yes-no-unknown>"
  local_project_fit:
    target_language_tokenizer_checked: "<yes-no>"
    chat_template_checked: "<yes-no>"
    dataset_format_compatible: "<yes-no>"
    native_eval_ready: "<yes-no>"
  risks:
    - "<model-specific quirks>"
    - "<quantization/export risk>"
    - "<English reasoning data risk>"
  first_smoke_test:
    train_examples: "<number>"
    eval_examples: "<number>"
    max_runtime_budget: "<hours>"
    success_metric: "<metric-or-human-review-gate>"
  decision: "<run-reject-read-more>"
```

### TRL/PEFT route selection card

```yaml
trl_peft_route_selection:
  problem_statement: "<what behavior must change>"
  base_model_status:
    reads_language: "<yes-no-partial>"
    tokenizer_pressure: "<low-medium-high>"
    chat_template_ok: "<yes-no>"
  data_status:
    sft_pairs_ready: "<yes-no>"
    preference_pairs_ready: "<yes-no>"
    verifier_ready: "<yes-no>"
    raw_corpus_ready: "<yes-no>"
    native_eval_ready: "<yes-no>"
  recommended_route: "<no-training-yet-rag-sft-dpo-grpo-cpt-hybrid>"
  reason: "<why this route>"
  do_not_do_yet:
    - "<route-to-avoid>"
    - "<why>"
```

### OCR/VLM extraction card

```yaml
vlm_ocr_extraction_card:
  source_collection: "<name>"
  model_or_tool: "<model-tool-url>"
  document_samples: "<count>"
  language_script: "<language-script>"
  extraction_quality:
    character_accuracy_estimate: "<low-medium-high-unknown>"
    reading_order_preserved: "<low-medium-high>"
    table_or_layout_preserved: "<low-medium-high-na>"
    hallucination_observed: "<yes-no-unknown>"
    script_confusion_observed: "<yes-no-unknown>"
  correction_cost:
    minutes_per_page: "<number>"
    reviewer_skill_needed: "<native-speaker-editor-technical>"
  decision:
    scale: "<yes-no-more-pilot>"
    use_for_training: "<yes-no-after-cleaning>"
    use_for_eval: "<yes-no>"
```

### Reasoning-language policy card

```yaml
reasoning_language_policy:
  target_language: "<language>"
  product_context: "<education-health-civic-internal-tool-chatbot-other>"
  visible_reasoning_allowed: "<yes-no>"
  target_language_explanation_required: "<yes-no>"
  bilingual_explanation_allowed: "<yes-no>"
  english_internal_reasoning_acceptable: "<yes-no-unknown>"
  evaluation_modes_required:
    - "answer_only_target_language"
    - "explain_in_target_language"
    - "free_reasoning_language"
  risk_notes:
    - "<accuracy loss if strict target-language reasoning>"
    - "<trust loss if English reasoning appears>"
    - "<reviewer cannot validate hidden English logic>"
  release_claim_limit: "<what not to claim>"
```

### Export regression harness card

```yaml
export_regression_harness:
  trained_artifact: "<adapter-or-merged-model>"
  export_targets:
    - "<safetensors>"
    - "<gguf>"
    - "<ollama>"
    - "<vllm>"
    - "<space-endpoint>"
  fixed_prompts:
    count: 25
    includes_scripts: ["<script-1>", "<script-2>"]
    includes_near_language_contrast: true
    includes_safety_items: true
  checks:
    same_language_output: "<pass-fail>"
    diacritics_preserved: "<pass-fail>"
    stop_tokens_ok: "<pass-fail>"
    chat_template_ok: "<pass-fail>"
    no_new_english_drift: "<pass-fail>"
    no_repetition_regression: "<pass-fail>"
  decision: "<ship-fix-export-retrain>"
```

### New link destination rule

When a new source looks useful, place it by function:

| If the source helps with... | Put it in... |
|---|---|
| Project route choice | Start guide |
| Tokenizer/script/LID/retrieval diagnosis | Diagnosis guide |
| Corpora, OCR, speech, synthetic candidates | Data acquisition guide |
| Benchmarks, judges, native review, governance | Evaluation/governance guide |
| TRL/PEFT/Unsloth/notebooks/export | Fine-tuning lifecycle guide |
| Concrete model/dataset/project examples | Case/resource shelf |
| Reusable forms and operational memory | Templates/checklists |

## Expanded template bank: project memory and source-to-action conversion

The main purpose of templates is memory. Low-resource language work has too many small decisions to hold informally: script choices, reviewer judgments, synthetic data routes, model revisions, prompt formats, licenses, and release modes. Use templates to make those choices inspectable.

### Project gate register

```yaml
project_gate_register:
  project_name: "<name>"
  target_language_scope: "<language-script-variety-domain>"
  gates:
    language_scope:
      status: "<not-started-in-progress-passed-blocked>"
      evidence: "<summary>"
      blocker: "<if-any>"
    rights:
      status: "<not-started-in-progress-passed-blocked>"
      evidence: "<summary>"
      blocker: "<if-any>"
    digital_readiness:
      status: "<not-started-in-progress-passed-blocked>"
      evidence: "<summary>"
      blocker: "<if-any>"
    data_quality:
      status: "<not-started-in-progress-passed-blocked>"
      evidence: "<summary>"
      blocker: "<if-any>"
    evaluation:
      status: "<not-started-in-progress-passed-blocked>"
      evidence: "<summary>"
      blocker: "<if-any>"
    implementation:
      status: "<not-started-in-progress-passed-blocked>"
      evidence: "<summary>"
      blocker: "<if-any>"
    governance:
      status: "<not-started-in-progress-passed-blocked>"
      evidence: "<summary>"
      blocker: "<if-any>"
```

### Search session template

```yaml
search_session:
  date: "<yyyy-mm-dd>"
  goal: "<what decision this search supports>"
  queries:
    - "<query>"
  sources_opened:
    - title: "<title>"
      url: "<url>"
      source_type: "<docs-blog-card-paper-issue-forum>"
      kept: "<yes-no>"
      reason: "<why>"
  missing_information:
    - "<what was not found>"
  next_search:
    - "<query-or-source>"
```

### Source-to-action conversion

```yaml
source_to_action:
  source_title: "<title>"
  url: "<url>"
  one_sentence_value: "<why this source matters>"
  converted_to:
    checklist_item: "<yes-no>"
    template_field: "<yes-no>"
    route_decision: "<yes-no>"
    case_shelf_entry: "<yes-no>"
    warning: "<yes-no>"
    no_action: "<yes-no>"
  action_text: "<exact addition or decision>"
  destination: "<guide-section-or-parking-lot>"
```

### Model comparison worksheet for low-resource adaptation

```yaml
low_resource_model_comparison:
  target_language: "<language>"
  candidates:
    - model_id: "<org/model>"
      size: "<parameters>"
      license: "<license>"
      target_language_claimed: "<yes-no-related-only>"
      tokenizer_pressure: "<low-medium-high-unknown>"
      baseline_prompt_score: "<summary>"
      chat_template_ok: "<yes-no-unknown>"
      peft_supported: "<yes-no-unknown>"
      unsloth_supported: "<yes-no-unknown>"
      local_runtime_path: "<transformers-vllm-gguf-ollama-other>"
      reviewer_notes: "<summary>"
      decision: "<shortlist-reject-retest>"
```

### Acquisition stop-rule template

```yaml
acquisition_stop_rule:
  source_route: "<web-ocr-speech-synthetic-parallel-community>"
  current_volume: "<amount>"
  review_capacity: "<reviewer-hours>"
  observed_quality: "<low-medium-high>"
  main_blocker: "<rights-quality-lid-script-domain-review-cost>"
  stop_collecting_if:
    - "<condition>"
  switch_to:
    - "<evaluation>"
    - "<cleaning>"
    - "<rights review>"
    - "<community consultation>"
  decision_date: "<yyyy-mm-dd>"
```

### Reviewer disagreement log

```yaml
reviewer_disagreement_log:
  item_id: "<id>"
  language_script: "<language-script>"
  reviewer_a_role: "<role>"
  reviewer_b_role: "<role>"
  disagreement_type: "<meaning-naturalness-script-register-safety-domain-other>"
  reviewer_a_position: "<summary>"
  reviewer_b_position: "<summary>"
  resolution:
    resolved: "<yes-no>"
    rule_added: "<yes-no>"
    final_label: "<label-or-ambiguous>"
  notes: "<do not expose private identities>"
```

### Post-export regression prompt set

```yaml
post_export_regression_prompt_set:
  model_or_adapter: "<id>"
  export_target: "<target>"
  prompts:
    everyday: ["<id1>", "<id2>"]
    script_sensitive: ["<id3>", "<id4>"]
    near_language: ["<id5>", "<id6>"]
    domain: ["<id7>", "<id8>"]
    safety: ["<id9>", "<id10>"]
    reasoning: ["<id11>", "<id12>"]
  pass_criteria:
    - "same language/script as expected"
    - "no role-token leakage"
    - "no new English drift"
    - "no repetition regression"
    - "meaning preserved relative to pre-export model"
```

### Public model-card limitations block

```yaml
model_card_limitations_block:
  language_scope: "This model was tested on <language/script/domain>."
  not_tested: "It was not tested on <scripts/domains/varieties>."
  data_limitations: "Training data includes <human/synthetic/ocr/etc.>; synthetic material is marked where applicable."
  evaluation_limitations: "Evaluation used <count> held-out items and <reviewer roles>."
  safety_limitations: "Safety behavior has not been exhaustively tested in all target-language contexts."
  release_limitations: "Some data could not be released because <rights/community/privacy>."
  recommended_use: "<narrow intended use>"
  not_recommended_use: "<uses to avoid>"
```

### Dataset-card limitations block

```yaml
dataset_card_limitations_block:
  language_scope: "<language-script-variety>"
  source_scope: "<where the data came from>"
  collection_dates: "<dates-or-unknown>"
  known_skews:
    - "<domain skew>"
    - "<script skew>"
    - "<speaker/contributor skew>"
  synthetic_or_ocr_content: "<none-some-marked-unmarked-risk>"
  quality_control: "<review method>"
  not_suitable_for:
    - "<use-case>"
  recommended_review_before_use: "<what user should check>"
```

### Fine-tuning readiness checklist

```yaml
fine_tuning_readiness_checklist:
  before_training:
    language_scope_defined: "<yes-no>"
    rights_checked: "<yes-no>"
    tokenizer_checked: "<yes-no>"
    chat_template_checked: "<yes-no>"
    baseline_outputs_saved: "<yes-no>"
    heldout_eval_ready: "<yes-no>"
    native_review_available: "<yes-no>"
    synthetic_data_marked: "<yes-no-na>"
  during_training:
    versions_logged: "<yes-no>"
    config_saved: "<yes-no>"
    random_seed_saved: "<yes-no>"
    data_revision_saved: "<yes-no>"
  after_training:
    before_after_eval_done: "<yes-no>"
    reviewer_notes_saved: "<yes-no>"
    export_regression_done: "<yes-no-na>"
    limitations_written: "<yes-no>"
    release_mode_decided: "<yes-no>"
```

### Template usage rule

A template is successful when it prevents a future argument. If a field does not support a decision, remove or merge it. If a decision keeps recurring in conversation, add a field for it.

---

## Reusable templates for source intake and release work

These templates preserve project decisions, uncertainty, and evidence boundaries without creating unnecessary paperwork.

### HF source mining log for new-source intake

```yaml
hf_source_mining_log:
  query: "<search-query>"
  date_checked: "<yyyy-mm-dd>"
  source_found:
    title: "<title>"
    url: "<url>"
    source_type: "<official-doc-blog-community-blog-model-card-dataset-card-paper-space-github-issue>"
    publication_or_update_date: "<date-or-unknown>"
  relevance:
    guide_file: "<01-02-03-04-05-06-07>"
    decision_supported: "<route-data-eval-governance-training-export-release>"
    low_resource_relevance: "<direct-indirect-background>"
    volatility: "<low-medium-high>"
  disposition: "<add-now-add-later-park-reject>"
  note: "<why>"
```

### Model card reading card

```yaml
model_card_reading_card:
  model_id: "<org/model>"
  date_checked: "<yyyy-mm-dd>"
  model_family: "<family>"
  size: "<parameters-or-unknown>"
  license: "<license>"
  gated: "<yes-no>"
  languages_claimed:
    - "<language>"
  scripts_claimed:
    - "<script>"
  evidence_for_target_language:
    evals_reported: "<yes-no-unclear>"
    native_review_reported: "<yes-no-unclear>"
    examples_in_card: "<yes-no>"
  files_needed:
    tokenizer: "<yes-no-unclear>"
    chat_template: "<yes-no-unclear>"
    safetensors: "<yes-no>"
    gguf: "<yes-no>"
  risk_notes:
    - "<risk>"
  first_test: "<widget-provider-notebook-local-other>"
```

### Dataset card risk card

```yaml
dataset_card_risk_card:
  dataset_id: "<org/dataset>"
  date_checked: "<yyyy-mm-dd>"
  language_labels:
    - "<label>"
  observed_language_after_sampling: "<language-variety-script-or-unknown>"
  license: "<license-or-unknown>"
  source_provenance: "<clear-partial-unclear>"
  split_quality: "<clear-unclear-missing>"
  train_eval_leakage_risk: "<low-medium-high>"
  synthetic_content_present: "<yes-no-unclear>"
  native_review_required: "<yes-no>"
  safe_use: "<training-eval-retrieval-seed-only-do-not-use>"
  notes:
    - "<note>"
```

### 100-document acquisition audit

```yaml
hundred_document_acquisition_audit:
  batch_name: "<name>"
  source_route: "<web-ocr-speech-dataset-archive-synthetic-other>"
  sample_size: 100
  target_language_share: "<percent-or-unknown>"
  related_language_contamination: "<low-medium-high>"
  script_distribution:
    "<script>": "<percent>"
  boilerplate_rate: "<low-medium-high>"
  duplicate_rate: "<low-medium-high>"
  rights_status: "<clear-mixed-unclear-restricted>"
  reviewer_flags:
    - "<flag>"
  scale_decision: "<scale-limited-pilot-more-stop>"
```

### OCR and VLM extraction card

```yaml
ocr_vlm_extraction_card:
  source_collection: "<collection>"
  extraction_tool: "<ocr-model-vlm-pipeline>"
  date_run: "<yyyy-mm-dd>"
  input_format: "<scan-pdf-image-photo-table-form-other>"
  target_script: "<script>"
  sample_review_size: "<count>"
  errors_observed:
    diacritics: "<low-medium-high>"
    character_substitution: "<low-medium-high>"
    word_boundaries: "<low-medium-high>"
    layout_order: "<low-medium-high>"
    hallucinated_text: "<low-medium-high>"
  correction_policy: "<source-faithful-normalized-dual-unclear>"
  usable_for: "<training-retrieval-review-only-do-not-use>"
```

### Retrieval and embedding evaluation card

```yaml
retrieval_embedding_eval_card:
  embedding_model: "<model-id>"
  target_language: "<language-variety-script>"
  corpus: "<corpus-description>"
  query_set_size: "<count>"
  same_language_retrieval: "<pass-fail-mixed>"
  cross_script_retrieval: "<pass-fail-na>"
  dialect_or_variety_retrieval: "<pass-fail-na>"
  ocr_noise_robustness: "<pass-fail-na>"
  human_reviewed_failures:
    - "<failure>"
  route_decision: "<rag-ready-needs-corpus-cleaning-needs-model-change-not-ready>"
```

### ASR collection and transcription card

```yaml
asr_collection_card:
  language: "<language-variety>"
  recording_context: "<studio-field-phone-radio-archive-other>"
  consent_status: "<documented-pending-restricted>"
  speaker_balance_notes: "<notes>"
  transcription_policy: "<orthographic-phonetic-normalized-dual>"
  code_switching_policy: "<preserve-mark-remove-unclear>"
  evaluation_normalization: "<punctuation-case-diacritics-numbers-fillers>"
  release_mode: "<public-gated-transcript-only-recipe-only-private-no-release>"
```

### Lighteval-style custom task card

```yaml
custom_eval_task_card:
  task_name: "<task-name>"
  target_language: "<language-variety-script>"
  task_type: "<classification-generation-multiple-choice-retrieval-other>"
  prompt_template_language: "<target-english-bilingual>"
  translation_literals_reviewed: "<yes-no-na>"
  dataset_split:
    train: "<count-or-none>"
    validation: "<count-or-none>"
    test_private: "<count>"
  metrics:
    - "<metric>"
  native_review_layer: "<yes-no>"
  contamination_controls:
    - "<control>"
```

### GRPO or RL readiness card

```yaml
ground_truth_or_reward_readiness:
  method_considered: "<grpo-rloo-ppo-other>"
  task: "<task>"
  reward_source: "<exact-match-execution-native-review-judge-model-hybrid>"
  reward_language_validated: "<yes-no-unclear>"
  exploitable_shortcuts:
    - "<shortcut>"
  baseline_model: "<model-id>"
  regression_sets:
    language_quality: "<count>"
    safety: "<count>"
    formatting: "<count>"
  proceed: "<yes-no-pilot-only>"
```

### Unsloth experiment card

```yaml
unsloth_experiment_card:
  model_id: "<base-model>"
  unsloth_version_or_commit: "<version>"
  notebook_or_script: "<url-or-path>"
  method: "<lora-qlora-grpo-cpt-other>"
  precision: "<4bit-8bit-bf16-fp16-other>"
  dataset_id_or_path: "<dataset>"
  chat_template_checked: "<yes-no>"
  rendered_prompt_saved: "<yes-no>"
  eval_before_training: "<yes-no>"
  eval_after_training: "<yes-no>"
  export_targets:
    - "<adapter-merged-gguf-ollama-vllm-other>"
  export_regression_done: "<yes-no-na>"
  known_failures:
    - "<failure>"
```

### Release claim rewrite sheet

```yaml
release_claim_rewrite_sheet:
  draft_claim: "<broad-claim>"
  evidence_available:
    native_eval: "<count-and-scope>"
    automatic_eval: "<metrics-and-scope>"
    reviewer_count: "<count>"
    scripts_tested:
      - "<script>"
    domains_tested:
      - "<domain>"
  safer_claim: "<narrow-evidence-backed-claim>"
  prohibited_claims:
    - "<claim-not-supported>"
```

### Correction and removal request log

```yaml
correction_or_removal_request:
  request_id: "<id>"
  date_received: "<yyyy-mm-dd>"
  requester_role: "<speaker-reviewer-rights-holder-community-representative-other>"
  artifact: "<dataset-model-card-demo-eval-other>"
  issue_type: "<incorrect-sensitive-rights-safety-language-error-other>"
  action_taken: "<correct-remove-gate-document-decline-other>"
  date_resolved: "<yyyy-mm-dd-or-open>"
  public_note_needed: "<yes-no>"
```

## Reusable templates for source-led project judgment

These templates help convert new sources, papers, model cards, and tool posts into operational project decisions.

### Tokenizer economics template

```yaml
tokenizer_economics:
  language: "<language>"
  script: "<script>"
  date_checked: "<yyyy-mm-dd>"
  sample_description: "<news-social-formal-oral-transcript-mixed-other>"
  models:
    - model_id: "<model-id>"
      tokens_per_1000_characters: "<number>"
      byte_fallback_rate: "<low-medium-high-unknown>"
      local_names_fragmentation: "<low-medium-high-unknown>"
      mixed_script_behavior: "<good-mixed-poor-unknown>"
      context_cost_note: "<note>"
  decision: "<keep-base-compare-more-use-rag-change-route-investigate-tokenizer>"
```

### Multilingual RAG evaluation template

```yaml
multilingual_rag_eval:
  system_name: "<name>"
  language_scope: "<language-script-variety>"
  corpus_sources:
    - "<source>"
  embedding_model: "<model-id>"
  generator_model: "<model-id>"
  query_set:
    size: "<number>"
    source: "<native-written-translated-synthetic-mixed>"
  retrieval_metrics:
    top_k_reviewed: "<k>"
    native_relevance_judgment: "<yes-no>"
  grounding_checks:
    citation_required: "<yes-no>"
    answerability_label: "<yes-no>"
    hallucination_triage_tool: "<tool-or-none>"
  language_control:
    expected_output_language: "<language>"
    expected_script: "<script>"
    drift_observed: "<yes-no-unknown>"
  release_claim_supported: "<claim-or-none>"
```

### Synthetic data strategy comparison template

```yaml
synthetic_strategy_comparison:
  task: "<task>"
  target_language: "<language>"
  teacher_models:
    - "<model-id>"
  strategies:
    - name: "<zero-shot-target-demo-translation-self-revision-retrieval-grounded-other>"
      batch_size: "<number>"
      native_review_sample_size: "<number>"
      acceptance_rate: "<percent-or-unknown>"
      common_errors:
        - "<error>"
      downstream_test_result: "<result-or-not-run>"
  final_decision: "<use-revise-reject-park>"
  eval_independence_checked: "<yes-no>"
```

### Lighteval custom task planning template

```yaml
lighteval_custom_task_plan:
  task_name: "<name>"
  language: "<language>"
  script: "<script>"
  task_type: "<generation-multiple-choice-classification-rag-other>"
  prompt_template_version: "<version>"
  metric_plan:
    automatic_metrics:
      - "<metric>"
    human_review: "<yes-no>"
  sample_level_outputs_required: "<yes-no>"
  backends_to_compare:
    - "<local-adapter>"
    - "<merged-model>"
    - "<endpoint>"
  contamination_notes:
    - "<note>"
  privacy_level: "<public-private-gated>"
```

### Unsloth implementation intake template

```yaml
unsloth_implementation_intake:
  source_url: "<unsloth-doc-or-blog-url>"
  date_checked: "<yyyy-mm-dd>"
  model_family: "<qwen-gemma-llama-mistral-other>"
  supported_routes_observed:
    - "<sft>"
    - "<rl-grpo>"
    - "<vision>"
    - "<audio>"
    - "<gguf-export>"
  claimed_memory_or_speed_notes:
    - "<claim>"
  project_relevance: "<direct-indirect-background>"
  version_sensitivity: "<low-medium-high>"
  local_reproduction_needed: "<yes-no>"
  do_not_generalize: "<what is model-family-specific>"
```

### Data care and release gate template

```yaml
data_care_release_gate:
  language_or_community: "<language-community>"
  data_source: "<source>"
  cultural_or_governance_sensitivity: "<low-medium-high-unknown>"
  community_authority_contacted: "<yes-no-not-applicable>"
  local_contexts_or_tk_labels_relevant: "<yes-no-unknown>"
  care_principles_reviewed: "<yes-no>"
  release_mode: "<public-gated-private-recipe-only-no-release>"
  benefit_statement: "<who benefits and how>"
  risk_statement: "<who could be harmed and how>"
  correction_or_takedown_path: "<contact-or-process>"
```

### OCR / ASR correction-cost template

```yaml
ocr_asr_correction_cost:
  route: "<ocr-asr-vlm-ocr-human-transcription-mixed>"
  sample_size: "<pages-minutes-images>"
  source_type: "<book-form-photo-interview-story-lecture-other>"
  raw_output_quality: "<poor-fair-good>"
  error_types:
    - "<script-confusion-segmentation-punctuation-diacritics-speaker-boundary-layout-other>"
  correction_minutes_per_unit: "<number-or-unknown>"
  reviewer_burden: "<low-medium-high>"
  rights_status: "<clear-unclear-restricted-forbidden>"
  recommended_next_step: "<scale-small-pilot-change-tool-stop>"
```

## Release polish checklist: quick scan

### Public claim checklist

```yaml
public_claim_checklist:
  claim: "<claim>"
  language_scope: "<language-variety-script-register>"
  evidence_type:
    - "<native-review>"
    - "<automatic-metric>"
    - "<benchmark>"
    - "<case-study>"
  eval_set_available: "<yes-no-private-gated>"
  data_sources_documented: "<yes-no>"
  synthetic_data_disclosed: "<yes-no-not-used>"
  known_failures_listed: "<yes-no>"
  release_mode: "<public-gated-private-recipe-only-no-release>"
  claim_should_be_weakened: "<yes-no>"
  safer_wording: "<wording>"
```

### Source parking-lot template

```yaml
source_parking_lot:
  source_title: "<title>"
  source_url: "<url>"
  parked_because: "<too-volatile-not-directly-relevant-needs-verification-duplicate-other>"
  might_help_later_with: "<diagnosis-data-eval-training-governance-release>"
  revisit_date: "<yyyy-mm-dd-or-none>"
  note: "<short-note>"
```

### Reviewer burden checklist

```yaml
reviewer_burden_checklist:
  review_task: "<task>"
  expected_minutes: "<number>"
  reviewer_count: "<number>"
  language_variety_coverage: "<adequate-limited-unknown>"
  compensation_or_credit_plan: "<plan>"
  privacy_risk: "<low-medium-high>"
  fatigue_mitigation:
    - "<shorter-batches>"
    - "<clear-rubric>"
    - "<breaks-or-rotation>"
  disagreement_policy: "<policy>"
```

## Release polish checklist: quick scan: documentation, regression, and release claims

## Template bank: extended project cards

These templates are intended for the recurring work that appears across low-resource language projects: diagnosing token cost, auditing sources, evaluating outputs, tracking adapters, and constraining release claims.

### Tokenizer cost report

```yaml
tokenizer_cost_report:
  language: <language>
  variety: <variety>
  script: <script>
  tokenizer_or_model: <repo-or-name>
  sample_sets:
    - name: everyday_prose
      size: <number>
      source: <source>
    - name: domain_text
      size: <number>
      source: <source>
    - name: noisy_text
      size: <number>
      source: <source>
  metrics:
    avg_tokens_per_character: <number>
    avg_tokens_per_word_like_unit: <number-or-unknown>
    severe_fragmentation_examples:
      - <example-id>
    byte_fallback_or_unknown_token_notes: <notes>
  comparison_models:
    - model: <model-name>
      avg_tokens_per_character: <number>
  decision:
    tokenizer_cost_level: <low-medium-high-severe>
    route_effect: <none-shorter-chunks-model-change-tokenizer-work>
```

### Retrieval readiness card

```yaml
retrieval_readiness_card:
  project: <project-name>
  language_scope: <language-variety-script>
  embedding_candidates:
    - <model-or-repo>
  query_sets:
    - name: same_language
      count: <number>
    - name: cross_script
      count: <number>
    - name: bilingual
      count: <number>
    - name: noisy_ocr
      count: <number>
  metrics:
    top_1_hit_rate: <number>
    top_5_hit_rate: <number>
    grounded_answer_pass_rate: <number>
  failure_modes:
    - <wrong-language-retrieval-script-mismatch-domain-term-miss-other>
  decision: <rag-ready-more-embedding-tests-needed-not-ready>
```

### OCR/VLM-OCR pilot card

```yaml
ocr_vlm_pilot_card:
  collection: <collection-name>
  language_scope: <language-variety-script>
  document_types:
    - <book-form-letter-table-handwritten-other>
  pages_sampled: <number>
  tools_tested:
    - <tool-or-model>
  error_classes:
    character_errors: <low-medium-high>
    word_order_errors: <low-medium-high>
    layout_errors: <low-medium-high>
    table_errors: <low-medium-high>
    name_number_errors: <low-medium-high>
  correction_cost_estimate:
    minutes_per_page: <number-or-range>
    reviewer_role: <role>
  rights_status: <clear-unclear-restricted-private>
  decision: <scale-correct-small-sample-try-other-tool-stop>
```

### ASR acquisition card

```yaml
asr_acquisition_card:
  language_scope: <language-variety>
  audio_source: <source>
  consent_status: <clear-unclear-restricted>
  hours_sampled: <number>
  speaker_metadata_policy: <what-is-collected-and-why>
  transcription_policy:
    orthography: <policy>
    punctuation: <policy>
    normalization: <policy>
  asr_models_tested:
    - <model>
  evaluation:
    wer_or_cer: <number-or-unknown>
    qualitative_errors:
      - <error>
  decision: <manual-first-asr-assisted-more-sampling-stop>
```

### Private benchmark register

```yaml
private_benchmark_register:
  benchmark_name: <name>
  language_scope: <language-variety-script>
  visibility: <private-gated-summary-public>
  item_count: <number>
  train_contamination_controls:
    - <control>
  reviewer_access:
    policy: <policy>
    roles:
      - <role>
  refresh_policy: <when-items-are-added-retired-rotated>
  public_reporting_policy: <aggregate-only-examples-redacted-none>
  risk_notes:
    - <note>
```

### LLM-as-judge audit card

```yaml
llm_judge_audit_card:
  judge_model: <model>
  task: <task>
  target_language: <language>
  rubric_dimensions:
    - language_validity
    - task_correctness
    - grounding
    - cultural_fit
  calibration_set:
    item_count: <number>
    human_reviewed: <yes-no>
  agreement_with_humans:
    metric_or_summary: <summary>
  known_biases:
    - <bias>
  allowed_use: <triage-rubric-draft-consistency-check>
  prohibited_use: <final-authority-native-review-replacement-governance-decision>
```

### Adapter and export regression card

```yaml
adapter_export_regression_card:
  base_model: <repo>
  adapter_or_model: <repo-or-path>
  training_method: <sft-dpo-grpo-cpt-other>
  adapter_method: <lora-qlora-other>
  export_targets:
    - <merged-transformers>
    - <gguf>
    - <ollama>
    - <vllm>
  regression_items:
    - id: <id>
      prompt_ref: <prompt-or-file>
      expected_language: <language>
      expected_script: <script>
      expected_behavior: <summary>
  result_summary:
    adapter_checkpoint: <pass-fail>
    merged_model: <pass-fail-not-tested>
    quantized_model: <pass-fail-not-tested>
    deployed_runtime: <pass-fail-not-tested>
  release_decision: <release-fix-private-no-release>
```

### Release claim checklist

| Claim | Evidence required | Card location |
|---|---|---|
| supports language | language/script eval | model card limitations |
| improves over baseline | before/after held-out results | evaluation section |
| trained on data | source summary and rights | training data section |
| safe for use | risk evaluation | intended use / out-of-scope use |
| community reviewed | reviewer process summary | evaluation/governance notes |
| open release | component inventory | license and files section |
| synthetic data used | generation + filtering notes | training data / limitations |

### Source-to-action log

```yaml
source_to_action_log:
  source_title: <title>
  source_url: <url>
  source_type: <docs-blog-paper-model-card-dataset-card-issue-forum>
  checked_date: <yyyy-mm-dd>
  useful_for:
    - <diagnosis-data-eval-training-governance-release>
  decision_changed: <yes-no>
  action_taken:
    - <template-added-checklist-updated-case-added-route-changed-none>
  volatility: <low-medium-high>
  revisit_trigger: <new-version-new-model-failed-experiment-policy-change>
```

## Failure triage templates

Use these templates when a run looks worse, confusing, or only partially successful. The goal is to turn disappointment into a structured next decision.

````markdown
```yaml
run_regression_card:
  run_id: "<run-id>"
  base_model: "<base-model>"
  adapter_or_checkpoint: "<adapter-or-checkpoint>"
  training_route: "<sft-qlora-cpt-dpo-grpo-rag-other>"
  dataset_version: "<dataset-version>"
  symptoms_observed:
    - "<target-language-fluency-worse>"
    - "<long-answers-still-weak>"
    - "<related-language-drift>"
    - "<script-inconsistency>"
    - "<export-behavior-different>"
  fixed_prompts_tested: "<count>"
  compared_artifacts:
    - base
    - adapter_loaded
    - merged
    - exported_or_served
  suspected_causes:
    - "<data-quality>"
    - "<chat-template>"
    - "<learning-rate>"
    - "<task-mix>"
    - "<tokenizer-script>"
  next_action: "<stop-inspect-data-fix-template-add-eval-retrain-small>"
```
````

````markdown
```yaml
bad_dataset_smell_check:
  dataset_name: "<dataset-name>"
  sample_size_inspected: 50
  source_types:
    - "<wikipedia>"
    - "<ocr>"
    - "<synthetic-qa>"
    - "<manual-review>"
  smells_found:
    copied_answer_too_often: "<yes-no-unclear>"
    unnatural_questions: "<yes-no-unclear>"
    related_language_mixing: "<yes-no-unclear>"
    script_mixing_unlabeled: "<yes-no-unclear>"
    narrow_register: "<yes-no-unclear>"
    missing_lineage: "<yes-no-unclear>"
    eval_overlap_risk: "<yes-no-unclear>"
  decision: "<use-revise-review-hold-out-reject>"
```
````

````markdown
```yaml
long_form_generation_probe:
  language: "<target-language>"
  script_policy: "<script-policy>"
  prompts:
    short_answer_count: 10
    explanation_count: 10
    summary_count: 10
    dialogue_count: 10
    rewrite_count: 10
  reviewed_by: "<reviewer-role-not-private-identity>"
  scoring_dimensions:
    - factuality
    - target_language_fluency
    - script_consistency
    - naturalness
    - related_language_drift
    - instruction_following
  pass_condition: "<defined-before-training>"
```
````

## Smallest-check table

| Problem | Smallest check to run before new training |
|---|---|
| Fine-tune made outputs worse | Base vs adapter on 20 fixed prompts |
| QA data seems weak | Manual inspection of 50 QA pairs |
| Long answers fail | 10 long-form prompts with native review |
| Related language appears | 20 contrast prompts with trap words |
| Tokenizer seems inefficient | 100 matched sentences tokenized and compared |
| Chat template may be wrong | Print 10 rendered training examples |
| Export may have changed behavior | Same prompts across base, adapter, merged, exported |
| Release claim feels too broad | Claim-to-evidence table |

## Recovery decision template

````markdown
```yaml
recovery_decision:
  observed_failure: "<failure>"
  severity: "<minor-major-release-blocking>"
  evidence:
    fixed_prompt_examples: "<path-or-description>"
    reviewer_notes: "<path-or-description>"
    sample_rows: "<path-or-description>"
  likely_layer:
    - data
    - template
    - tokenizer_or_script
    - training_hyperparameters
    - evaluation_design
    - export_or_serving
    - release_claim
  decision:
    action: "<stop-fix-data-fix-template-retrain-small-add-eval-release-later>"
    reason: "<reason>"
    next_small_experiment: "<smallest-next-test>"
```
````

## Finalization templates for failure-aware releases

Use these templates when the project is no longer just exploratory. They are intentionally compact so they can be copied into a README, model card draft, dataset card draft, or experiment log.

### Release evidence card

````yaml
release_evidence_card:
  project_name: <project-name>
  language_and_variety: <language-variety>
  scripts_reviewed:
    - <script-name>
  base_model: <model-id>
  adaptation_route: <sft-qlora-rag-dpo-other>
  data_version: <dataset-version-or-snapshot>
  native_or_bilingual_review: <none-sampled-extensive>
  private_eval_size: <number>
  long_form_eval_included: <yes-no>
  related_language_contrast_included: <yes-no>
  base_vs_adapter_checked: <yes-no>
  adapter_vs_export_checked: <yes-no>
  known_failures:
    - <failure-observed-or-not-tested>
  release_claim_allowed: <narrow-claim-or-no-release>
````

### Bad-run triage card

````yaml
bad_run_triage:
  run_id: <run-id>
  symptom:
    - <language-drift>
    - <long-form-degradation>
    - <qa-only-improvement>
    - <format-regression>
    - <export-regression>
  first_failed_check: <check-name>
  likely_layer:
    - <data-quality>
    - <chat-template>
    - <tokenizer-script>
    - <hyperparameters>
    - <eval-leakage>
    - <merge-export>
  smallest_next_check: <one-check-only>
  do_not_scale_until: <condition>
  recovery_decision: <revise-data-reduce-lr-change-route-stop>
````

### Wikipedia-to-training checklist

| Check | Pass condition | Notes |
|---|---|---|
| source snapshot recorded | dataset name, revision, dump date, or scrape date saved |  |
| topic sample inspected | at least 50 titles or passages checked |  |
| paragraph quality checked | boilerplate and markup removed |  |
| generated QA reviewed | at least 50 candidate pairs inspected |  |
| long-form examples included | summaries, explanations, rewrites, or dialogues exist |  |
| eval split frozen early | eval examples not generated from final training batch |  |
| dataset card drafted | source, limits, rights, review status recorded |  |

### Export regression checklist

| Artifact | Compare against | Required before release |
|---|---|---|
| base model | original baseline outputs | yes |
| adapter model | base model and previous adapter | yes |
| merged model | adapter model | yes if merged release |
| quantized/exported model | adapter or merged model | yes if exported release |
| hosted demo or Space | local tested artifact | yes if demo release |

These templates are deliberately small. A project can always add more fields, but if it cannot fill these fields, the release claim is probably ahead of the evidence.

## Targeted deepening templates for weak points

Use these templates when the project is past orientation but not yet ready for broad training. They are deliberately small: each one should fit a notebook cell, a project issue, or a short dataset card section.

### 100-example diagnostic pack

````yaml
diagnostic_pack:
  target_language: "<language-name>"
  scripts_or_orthographies:
    - "<script-or-orthography>"
  sample_counts:
    everyday_sentences: 15
    long_paragraphs: 10
    named_entities_and_terms: 10
    script_or_orthography_variants: 10
    related_language_contrast: 15
    source_domain_texts: 15
    instruction_prompts: 15
    retrieval_pairs: 10
  checks:
    tokenizer_cost_checked: false
    language_drift_checked: false
    script_policy_checked: false
    retrieval_readiness_checked: false
    typing_and_display_checked: false
  route_decision: "<collect-more-data | build-eval | try-rag | try-sft | stop-and-diagnose>"
````

### Source-to-training-material conversion card

````yaml
source_conversion_card:
  source_id: "<source-id>"
  source_type: "<wikipedia | web | OCR | speech | dictionary | community | synthetic>"
  raw_sample_size: 100
  cleaned_sample_size: 100
  reviewed_sample_size: 30
  observed_noise:
    - "<noise-type>"
  usable_dataset_shapes:
    - "<retrieval-corpus | summarization | QA | long-answer | dialogue | correction>"
  unsafe_dataset_shapes:
    - "<shape-that-the-source-cannot-support-yet>"
  split_policy:
    train_source_ids: []
    dev_source_ids: []
    held_out_source_ids: []
  release_mode: "<public | gated | recipe-only | private | no-release>"
````

### Damage-oriented review sheet

````yaml
damage_review:
  item_id: "<eval-item-id>"
  artifact_compared: "<base | adapter | merged | exported | hosted-demo>"
  reviewer_profile: "<native | bilingual | domain-reviewer | community-reviewer>"
  damage_flags:
    language_drift: false
    script_drift: false
    unnatural_translation_style: false
    factual_hallucination: false
    register_mismatch: false
    long_form_breakdown: false
    memorized_source_style: false
  short_note: "<reviewer-note>"
  severity: "<low | medium | high>"
  next_action: "<data-fix | eval-fix | prompt-fix | route-change | release-limit>"
````

### Fine-tuning failure investigation card

````yaml
finetuning_failure_investigation:
  run_id: "<run-id>"
  observed_failure: "<what-got-worse>"
  compared_artifacts:
    - base
    - adapter
    - merged
    - exported
  first_suspects:
    data_quality: false
    chat_template: false
    label_masking: false
    learning_rate: false
    source_contamination: false
    tokenizer_or_script: false
    export_or_quantization: false
  smallest_check_performed: "<check-description>"
  result: "<what-the-check-showed>"
  next_decision: "<rerun-smaller | fix-data | fix-format | change-route | improve-eval | stop>"
````

### Narrow release claim card

````yaml
release_claim_card:
  artifact: "<model | adapter | dataset | recipe | evaluation-set | demo>"
  strongest_supported_claim: "<narrow-claim>"
  evidence_used:
    - "<eval-report-or-review-note>"
  not_tested:
    - "<capability-or-script-not-tested>"
  known_limits:
    - "<limit>"
  safe_usage_note: "<intended-use-note>"
  unsafe_claims_to_avoid:
    - "<overclaim>"
````

These templates are most useful when filled out before a project scales. Their purpose is not to create paperwork. Their purpose is to force the project to say what it knows, what it does not know, and what would count as evidence.

## Short summary

- Use templates to preserve decisions, uncertainty, and provenance.
- Do not fill every field mechanically.
- Mark synthetic data explicitly.
- Keep raw source claims separate from reviewer judgments.
- Record language, script, variety, and reviewer context.
- Treat native evaluation as a protected asset.
- Record chat template, tokenizer, adapter, export, and evaluation details for fine-tuning work.
- Document governance, release mode, known failures, and correction paths before public release.
