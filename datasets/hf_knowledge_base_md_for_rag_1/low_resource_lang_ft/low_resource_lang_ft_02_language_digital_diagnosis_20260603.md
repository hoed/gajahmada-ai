# Language and Digital Diagnosis for Low-Resource Language Model Projects

Before collecting a large corpus or fine-tuning a model, define what language work the project is actually trying to support. A low-resource language project can fail because the model is weak, but it can also fail because the language target is vague, the script policy is mixed, the digital input workflow is broken, the web corpus is mislabeled, the tokenizer is inefficient, or the evaluation examples cannot be reviewed by speakers.

The practical goal of this guide is to turn a vague project idea like “fine-tune a model for \<language\>” into a concrete diagnosis:

- What language, variety, register, and script are in scope?
- Can speakers read, type, normalize, and review the text?
- Can the corpus be separated from related or dominant languages?
- Do candidate models tokenize the language well enough?
- What do current models already do?
- Is fine-tuning justified, or is the first useful step something else?

The central warning is:

> “Tokenizable” is not the same as “well-tokenized.” “Encoded in Unicode” is not the same as “usable by speakers.”

---

## The diagnosis-first rule

Do not choose a base model, adapter method, or fine-tuning library before answering the diagnosis questions.

A good first diagnosis produces:

```yaml
diagnosis_summary:
  target_language: <language-name>
  target_variety: <dialect-variety-register-or-region>
  target_script: <script-or-scripts>
  orthography_policy: <standard-community-mixed-or-unknown>
  digital_readiness: <ready-partial-blocked>
  language_id_risk: <low-medium-high>
  tokenizer_risk: <low-medium-high>
  baseline_status: <usable-partial-weak-unknown>
  evaluation_readiness: <ready-partial-blocked>
  recommended_route: <rag-or-data-work-or-sft-or-cpt-or-stop>
```

If the diagnosis cannot be completed, the project is not ready for a strong model-quality claim. It may still be ready for a diagnostic report, corpus audit, keyboard/input project, evaluation set, or resource inventory.

---

## Diagnosis table

| Gate | Question | Minimum check | Output |
|---|---|---|---|
| Language scope | Are we targeting a language, dialect, variety, register, or macrolanguage? | name, ISO, Glottocode if useful, region, variety, related languages | language profile |
| Script policy | Which scripts, orthographies, romanizations, or transliteration systems are in scope? | script inventory + representative samples | script policy |
| Digital readiness | Can speakers read, type, normalize, and review the text? | Unicode, font, keyboard, mobile input, locale, OCR | digital readiness note |
| Normalization | Do equivalent strings have stable forms? | NFC/NFD/NFKC/NFKD policy | normalization policy |
| Language ID | Can target-language data be separated from related languages? | LID + script distribution + manual audit | contamination note |
| Tokenizer | Is the language well-tokenized by candidate models? | tokens/word, tokens/char, byte fallback, script ratio | tokenizer diagnosis |
| Baselines | What do current models already do? | 20–50 examples across tasks | baseline sheet |
| Evaluation feasibility | Can outputs be reviewed by qualified people? | native/bilingual reviewer availability | eval readiness |
| Route decision | Is training justified? | scope + data + eval + rights | route decision |

---

## 1. Language scope

A language name is not enough. The same name may refer to multiple dialects, scripts, registers, regions, or writing practices. A model can appear to “support” a language while actually producing a related standard language, a prestige variety, a mixed register, a romanized approximation, or machine-translated text that speakers would not accept.

### Define the target

Start with a language profile.

```yaml
language_profile:
  language_name: <language-name>
  endonym: <name-used-by-speakers-if-known>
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
    - <translation-or-chat-or-qa-or-summarization-or-asr-or-rag>
  reviewers_available: <yes-or-no>
```

### Language, dialect, variety, and register

Do not overfit the project to political or linguistic labels. For model work, what matters is whether the target can be evaluated consistently.

| Scope term | Practical question |
|---|---|
| Language | What named language is the project about? |
| Dialect / variety | Which regional or social form should outputs match? |
| Register | Should outputs be formal, conversational, educational, religious, administrative, literary, or colloquial? |
| Macrolanguage | Does one label cover multiple distinct varieties? |
| Script community | Do speakers use different scripts in different regions or contexts? |
| Orthography | Is spelling standardized, community-driven, historical, mixed, or unstable? |

If two reviewers disagree because they speak different varieties, that is not noise. It is information. Record it.

### Scope stop signs

Stop before training if:

- the target language cannot be distinguished from a neighboring or dominant language;
- the target script is unclear;
- the project silently mixes scripts;
- the intended register is undefined;
- reviewers disagree and no scope policy exists;
- the corpus label is broader than the actual target variety;
- the only available examples are translations into a prestige variety that is not the intended target.

---

## 2. Language identifiers

Public datasets, model cards, dataset cards, locale files, and evaluation records need more than an English language name.

Use identifiers where possible, but do not treat them as a substitute for human description. ISO codes, Glottocodes, script subtags, and region subtags help interoperability, but they do not fully define social, regional, or orthographic practice.

The Unicode CLDR guide for choosing language identifiers describes selecting a base language subtag, adding script or territory subtags when needed, and verifying the result. This is useful because low-resource projects often need to distinguish language, script, region, and variety in dataset metadata, evaluation splits, and release notes.

### Language identifier sheet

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

### Why identifiers matter

| Field | Why it matters |
|---|---|
| `language_name` | readable name for people |
| `endonym` | how speakers refer to the language |
| `iso_639` | dataset interoperability |
| `glottocode` | linguistic reference |
| `script` | multi-script diagnosis and evaluation |
| `region` | locale and variety distinction |
| `orthography_policy` | spelling and normalization consistency |
| `related_languages` | contamination audit |
| `reviewer_profile` | evaluation interpretation |

### Identifier failure modes

| Failure | Example pattern |
|---|---|
| overly broad label | one code covers several varieties |
| wrong script assumption | dataset label omits script |
| region ignored | examples use a different regional variety |
| macrolanguage ambiguity | model outputs a related standardized variety |
| endonym/exonym mismatch | search misses relevant sources |
| locale conflation | UI conventions differ from text-generation target |

---

## 3. Script and orthography policy

Script policy is not just typography. It affects corpus search, tokenizer behavior, model output, evaluation, keyboard support, normalization, and release claims.

A low-resource language may have:

- one dominant script;
- several scripts by region or community;
- historical and modern orthographies;
- official and community spellings;
- romanized social-media text;
- transliteration practices;
- mixed-script code-switching;
- script variants for religious or literary contexts.

### Script inventory

Create a small script inventory before training.

```yaml
script_inventory:
  target_language: <language-name>
  scripts_observed:
    - script: <script-name>
      sample_count: <number>
      source_types:
        - <web-or-book-or-social-or-education-or-religious>
      reviewer_can_read: <yes-or-no>
      reviewer_can_type: <yes-or-no>
      tokenizer_notes: <notes>
  selected_policy: <single-script-or-multi-script-or-transliteration>
```

### Script policy choices

| Policy | Use when | Risk |
|---|---|---|
| Single-script | one script is clearly the project target | excludes other communities |
| Multi-script | multiple scripts are legitimate targets | requires script-specific eval |
| Transliteration-first | original script input is difficult | may erase orthographic identity |
| Romanized social text | speakers commonly type romanized forms | may diverge from formal writing |
| Source-preserving | keep data in whatever script it appears | model may mix scripts unpredictably |
| Script-tagged | explicitly label script in prompts/data | requires clean metadata |

### Script stop signs

Stop or slow down if:

- training data silently mixes scripts;
- the evaluation set uses a different script from training;
- reviewers cannot read one script;
- no one can type corrections in the target script;
- model output changes script without being asked;
- tokenizer fragmentation differs dramatically by script;
- script choice has community or political significance and no policy exists.

---

## 4. Digital readiness

Unicode support is necessary, but not sufficient. A language may be encoded while still lacking fonts, keyboard layouts, mobile input, locale data, OCR support, or normalization-safe tooling.

A model cannot be evaluated by native speakers if native speakers cannot easily read, type, or correct the text.

### Digital readiness gate

| Gate | What to check | Why it matters | Output |
|---|---|---|---|
| Unicode coverage | required characters are encoded | text must be representable | character/script note |
| Normalization | NFC/NFD/NFKC/NFKD policy | dedup/search/eval/tokenization stability | normalization policy |
| Font support | tofu, missing glyphs, broken shaping | reviewers must read text | font/rendering note |
| Keyboard / IME | speakers can type the language | data creation and correction depend on input | input method note |
| Mobile input | speakers can type on phones | participation may be mobile-first | mobile input note |
| Locale support | sorting, names, dates, numbers | product and UI conventions matter | locale note |
| OCR readiness | printed or scanned material can become text | many resources are not born-digital | OCR route decision |

### Digital readiness checklist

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

### Unicode coverage

Unicode encoding means that characters have code points. It does not guarantee that fonts, keyboards, search, sorting, OCR, or reviewers’ devices handle the language well.

Check:

- required letters;
- combining marks;
- punctuation;
- numerals;
- diacritics;
- virama/halant-like marks where relevant;
- zero-width joiners or non-joiners where relevant;
- historical or extended letters;
- script-specific shaping.

### Normalization

Unicode normalization matters because visually similar or identical text can have different internal representations. This can break deduplication, search, exact-match evaluation, tokenizer statistics, and string comparison.

Unicode Standard Annex #15 defines the normalization forms NFC, NFD, NFKC, and NFKD. A project should record which form it uses and why.

Practical default:

- use NFC for most stored natural text unless a script-specific reason says otherwise;
- do not blindly apply compatibility normalization such as NFKC/NFKD to all text, because it can erase distinctions that may matter;
- normalize consistently before deduplication and evaluation;
- keep raw text if provenance matters.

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
```

### Fonts

Font support is separate from Unicode encoding. A text may be valid Unicode but render as tofu boxes, broken glyph clusters, or incorrect shaping on reviewers’ devices.

Check:

- desktop rendering;
- mobile rendering;
- browser rendering;
- PDF rendering;
- annotation tool rendering;
- screenshots from reviewers’ actual devices.

Noto Fonts are useful because they cover many languages and writing systems, but even broad font coverage should be tested on the actual target text.

### Keyboard and input

Keyboard/input is often the hidden blocker. If speakers cannot type the language easily, then annotation, correction, review, and community participation become difficult.

Check:

- physical keyboard layout;
- on-screen mobile keyboard;
- IME availability where relevant;
- Keyman or other community keyboard;
- whether reviewers actually use the target orthography in typing;
- whether correction workflows preserve characters correctly.

The CLDR Keyboard Working Group works on a standard cross-platform keyboard format, and Keyman’s LDML documentation describes LDML as an interchange format for keyboard layouts. These are useful routes when a project has no obvious input method.

### Locale support

Locale support is not the same as text generation. Locale conventions include:

- sorting/collation;
- dates;
- numbers;
- currency;
- names;
- plural categories;
- display names;
- region and script conventions.

A text-only model project may not need full locale support immediately, but locale gaps can affect productization, UI, evaluation, search, and dataset metadata.

### OCR readiness

Many low-resource materials are not born-digital. They may exist as books, PDFs, scans, photographs, newspapers, handwritten notes, or teaching materials.

OCR readiness depends on:

- script support;
- font style;
- scan quality;
- spelling variation;
- layout;
- historical orthography;
- correction labor;
- rights and permissions.

OCR output should be sampled and reviewed before being treated as training text.

---

## 5. Language identification and contamination

Treat language labels as hypotheses, not facts.

Low-resource corpora often contain incorrect metadata, related-language leakage, boilerplate, machine-translated text, dominant-language text, and mixed-script content. Automatic language ID is useful, but it is not final validation.

GlotLID is a useful reference because it targets low-resource language identification and explicitly discusses challenges such as incorrect corpus metadata, leakage from high-resource languages, difficulty separating related languages, macrolanguage-vs-variety issues, and noisy data.

### LID audit sheet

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

### Contamination types

| Contamination type | Example pattern | Why it matters |
|---|---|---|
| related-language drift | output resembles a dominant neighboring language | may look plausible to non-speakers |
| boilerplate leakage | navigation, cookie banners, legal notices | dominates web corpora |
| machine translation | synthetic web text | can flatten style and introduce errors |
| script mismatch | wrong script or romanized text mixed in | affects tokenizer and evaluation |
| macrolanguage ambiguity | broad label covers multiple varieties | model may learn wrong target |
| domain skew | mostly religious/legal/admin text | model style becomes narrow |
| duplicated pages | repeated crawl content | distorts training distribution |

### Near-language contrast set

Create a small set of examples that distinguish the target language from nearby languages.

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

Use these examples to test:

- whether the model switches languages;
- whether language ID tools confuse the target;
- whether synthetic teachers drift;
- whether reviewers can identify contamination consistently.

---

## 6. Tokenizer diagnosis

Tokenizer diagnosis should happen before fine-tuning. It is cheap, fast, and often reveals whether a model is a reasonable base candidate.

The question is not whether the tokenizer can encode the language. Almost any modern tokenizer can encode text somehow. The question is whether it encodes the language efficiently and consistently enough for the intended route.

### What to measure

| Metric | What it tells you |
|---|---|
| tokens per word | rough fragmentation level |
| tokens per character | useful for scripts without whitespace or for short samples |
| bytes or fallback tokens | whether text is being encoded through fallback paths |
| unknown or replacement behavior | whether characters are mishandled |
| script ratio | whether output/input contains unexpected scripts |
| punctuation/diacritic handling | whether marks are separated oddly |
| context inflation | how much usable context is lost |
| cost inflation | whether API or compute cost is higher for this language |

### Tokenizer diagnosis sheet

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

### Practical sample design

Use multiple sample types.

| Sample type | Why |
|---|---|
| everyday sentence | basic tokenization |
| long sentence | context inflation |
| names and places | local entities |
| numerals and punctuation | formatting |
| diacritics/combining marks | Unicode handling |
| morphology-heavy sentence | word structure |
| script-specific sentence | script behavior |
| romanized sentence if common | social-media/input route |
| near-language contrast | related-language sharing |

### Tokenizer risk levels

| Risk | Signs | Recommended response |
|---|---|---|
| Low | moderate token counts, no obvious fallback, stable script | proceed with baseline/SFT if other gates pass |
| Medium | high token counts or awkward fragmentation but outputs partly work | compare base models; keep tokenizer unchanged for first PoC |
| High | severe byte fallback, huge token inflation, script mishandling | do not rely on SFT alone; consider CPT, tokenizer work, or different base model |
| Critical | text cannot be rendered/encoded reliably | fix digital readiness first |

### Tokenizer fairness and cost

Tokenization affects fairness, cost, latency, and usable context. Research on multilingual tokenization has shown that different languages can require very different numbers of tokens to express similar content, which affects pricing and performance. This is especially important for low-resource languages, where tokenization may be poor and API costs may be higher relative to local affordability.

### Adding tokens is not a small change

If new tokens are added to a tokenizer, the model’s embedding matrix must also be resized so the model has embeddings for those tokens. Hugging Face Transformers documentation explicitly warns that adding tokens to the vocabulary requires resizing the token embedding matrix.

For a low-resource project, tokenizer changes are advanced. They require:

- raw corpus;
- evaluation set;
- embedding/lm_head handling;
- training plan;
- export compatibility check;
- documentation.

Do not start with tokenizer modification unless there is a clear diagnosis.

---

## 7. Baseline diagnosis

A baseline is a diagnostic tool, not a final model comparison. The goal is to discover failure modes.

### Baseline test sheet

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

### What to test first

| Test | What it reveals |
|---|---|
| Can the model identify the language? | basic recognition |
| Can it translate short sentences? | meaning transfer |
| Can it answer in the correct script? | script fidelity |
| Can it avoid a related language? | contamination risk |
| Can it preserve names/places? | local entity handling |
| Can it summarize a short passage? | longer context |
| Can it follow a simple instruction? | instruction behavior |
| Can it handle a known hard morphology/orthography case? | linguistic weakness |
| Can it use retrieved context? | RAG viability |

### Review categories

| Category | Reviewer question |
|---|---|
| Meaning | Does the output preserve the intended meaning? |
| Naturalness | Would a speaker naturally say this? |
| Script fidelity | Is the requested script preserved? |
| Variety fit | Does it match the intended variety/register? |
| Related-language contamination | Does it drift into another language? |
| Cultural fit | Are names, places, politeness, and local references plausible? |
| Safety/sensitivity | Does it mishandle restricted or sensitive content? |
| Uncertainty | Is the reviewer unsure or are multiple forms acceptable? |

### Baseline interpretation

| Baseline result | Likely route |
|---|---|
| model answers well but lacks local facts | RAG or light SFT |
| model reads language but ignores task format | SFT |
| model understands short examples but fails long ones | tokenizer/context/RAG diagnosis |
| model drifts into related language | data audit + contrast eval + possibly SFT/CPT |
| model barely reads the script | CPT, different base model, or data work |
| model cannot be reviewed because text is unreadable | digital readiness first |
| no baseline can be evaluated | build evaluation set first |

---

## 8. Go / no-go decision

The goal of diagnosis is a route decision.

### Route decision sheet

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

### Route table

| Diagnosis | Route |
|---|---|
| no target variety/script | define scope |
| no readable/typable workflow | digital readiness work |
| no eval set | build native micro-eval |
| no clean data | source inventory and corpus audit |
| model can use language but lacks facts | RAG |
| model reads language but fails tasks | tokenizer-fixed SFT |
| model barely reads language | CPT → SFT or different base model |
| model output understandable but unnatural | SFT → DPO if preference reviewers exist |
| tokenizer catastrophic | compare base models; consider tokenizer work only with corpus/eval |
| data rights unclear | governance work before release |

---

## 9. Worked example patterns

These are schematic examples, not claims about specific languages.

### Example A: Multi-script language with partial model support

Symptoms:

- current LLM can sometimes interpret the language;
- output switches scripts;
- synthetic teacher produces related-language forms;
- reviewers prefer different scripts by region.

Diagnosis:

```yaml
likely_bottleneck:
  - script_policy
  - near_language_contamination
  - synthetic_validation
  - script_specific_eval
route:
  - define script policy
  - build script-specific native eval
  - run baseline by script
  - use SFT only after validation
```

### Example B: Oral language with little text

Symptoms:

- few written sources;
- speakers available;
- no standard orthography or limited literacy;
- speech recordings possible.

Diagnosis:

```yaml
likely_bottleneck:
  - speech_data
  - transcription_policy
  - orthography
  - consent
route:
  - speech-first collection
  - transcription and review workflow
  - small ASR baseline
  - text model only after stable text material exists
```

### Example C: Web corpus exists but is contaminated

Symptoms:

- many pages found online;
- LID detects mixed languages;
- boilerplate dominates;
- target-language paragraphs are sparse.

Diagnosis:

```yaml
likely_bottleneck:
  - corpus_cleaning
  - lid_audit
  - deduplication
  - source_traceability
route:
  - sample and review sources
  - filter by LID + script + manual audit
  - preserve source metadata
  - hold out native-reviewed examples
```

### Example D: Model can answer but lacks local facts

Symptoms:

- language output is acceptable;
- answers hallucinate local institutions, terminology, names, or geography;
- documents exist.

Diagnosis:

```yaml
likely_bottleneck:
  - missing_context
  - document_retrieval
route:
  - RAG pilot
  - document trust audit
  - faithfulness evaluation
  - fine-tune only if language behavior remains weak
```

### Example E: Tokenizer is very inefficient

Symptoms:

- token counts are much higher than in related high-resource languages;
- words split into many fragments;
- context window is wasted;
- model output is short or unstable.

Diagnosis:

```yaml
likely_bottleneck:
  - tokenizer_fragmentation
  - base_model_selection
route:
  - compare tokenizers
  - run base model baselines
  - avoid tokenizer modification until corpus/eval exist
  - consider another base model or CPT
```

---

## 10. What to document after diagnosis

Even if the project stops after diagnosis, write down the result.

```yaml
diagnosis_report:
  target_language: <language-name>
  target_variety: <variety>
  scripts_in_scope:
    - <script>
  orthography_policy: <policy>
  digital_readiness:
    status: <ready-partial-blocked>
    notes: <notes>
  language_id:
    risk: <low-medium-high>
    notes: <notes>
  tokenizer:
    risk: <low-medium-high>
    best_candidate: <model-or-tokenizer>
  baseline:
    status: <usable-partial-weak-unknown>
    common_failures:
      - <failure>
  evaluation:
    native_review_available: <yes-or-no>
    heldout_examples: <number>
  recommended_next_step: <step>
  do_not_do_yet:
    - <thing>
```

A good diagnosis can save weeks of bad fine-tuning.

---

## 11. Practical diagnosis mini-labs

A diagnosis should produce concrete evidence, not only prose. These mini-labs are small enough to run before major data collection or fine-tuning.

### Mini-lab 1: representative text packet

Create a packet of 20–50 examples that covers the language’s practical surface forms.

```yaml
representative_text_packet:
  packet_name: <name>
  target_language: <language-name>
  target_variety: <variety>
  scripts:
    - <script>
  examples:
    - id: <id>
      type: <everyday-or-name-place-or-morphology-or-script-or-domain>
      text: <text>
      source: <native-authored-or-dictionary-or-web-or-synthetic-or-translated>
      reviewer_checked: <yes-or-no>
      notes: <notes>
```

Include several kinds of text:

| Example type | Why it matters |
|---|---|
| everyday sentence | basic readability and baseline generation |
| short phrase | language ID and tokenizer edge cases |
| long sentence | context inflation and punctuation handling |
| local names and places | entity preservation |
| numbers and dates | locale conventions |
| diacritics or combining marks | normalization and tokenizer behavior |
| morphology-heavy sentence | subword fragmentation and generation risk |
| near-language contrast | related-language drift |
| romanized or informal text if common | input reality |
| formal text if needed | register and terminology |

### Mini-lab 2: rendering and reviewer-readability check

Ask at least one reviewer to inspect the same sample across tools and devices.

```yaml
rendering_review:
  target_language: <language-name>
  script: <script>
  sample_ids:
    - <id>
  environments:
    - environment: <desktop-browser-or-mobile-or-pdf-or-annotation-tool>
      font_or_system: <font-or-system>
      readable: <yes-no-partial>
      tofu_observed: <yes-or-no>
      broken_shaping_observed: <yes-or-no>
      screenshot_saved: <yes-or-no>
  reviewer_can_read_all_examples: <yes-or-no>
  decision: <ready-needs-font-work-blocked>
```

This catches problems that corpus metrics miss: missing glyphs, broken shaping, wrong font fallback, annotation tools that strip marks, or mobile rendering that differs from desktop rendering.

### Mini-lab 3: normalization probe

Unicode normalization should be tested on real target-language strings, not decided abstractly.

```yaml
normalization_probe:
  target_language: <language-name>
  script: <script>
  raw_examples:
    - id: <id>
      raw_text: <text>
      nfc_equal_to_raw: <yes-or-no>
      nfd_equal_to_raw: <yes-or-no>
      nfkc_changes_meaning_or_spelling: <yes-no-unknown>
      reviewer_notes: <notes>
  selected_normalization: <nfc-or-nfd-or-nfkc-or-nfkd-or-none>
  raw_preserved: <yes-or-no>
  decision: <use-policy-or-investigate-more>
```

A practical default is to preserve raw text and create a normalized analysis/training copy. NFC is often a safe stored-text default, but the right policy depends on the script and project. Compatibility normalization such as NFKC/NFKD should not be applied blindly to arbitrary text because it can erase distinctions that matter.

### Mini-lab 4: typing and correction check

If reviewers cannot type corrections, validation becomes fragile.

```yaml
typing_correction_check:
  reviewer_id: <anonymous-id>
  target_language: <language-name>
  script: <script>
  device: <desktop-or-android-or-ios-or-other>
  keyboard_or_ime: <name-or-none>
  can_type_all_characters: <yes-no-partial>
  can_correct_sample_sentence: <yes-no-partial>
  input_time_reasonable: <yes-no-unknown>
  common_input_errors:
    - <error>
  decision: <ready-needs-keyboard-support-use-transliteration-stop>
```

This is especially important when the most qualified reviewers are mobile-first or when the writing system depends on combining marks, dead keys, IME composition, or unusual punctuation.

### Mini-lab 5: script distribution audit

For multi-script or script-fragile projects, sample the corpus and estimate script distribution.

```yaml
script_distribution_audit:
  corpus_or_source: <name>
  sample_size: <number>
  expected_scripts:
    - <script>
  observed_scripts:
    - script: <script>
      estimated_percent: <percent>
      expected: <yes-or-no>
  mixed_script_examples:
    - <id>
  romanized_examples_observed: <yes-or-no>
  decision: <accept-filter-label-by-script-reject>
```

A script distribution audit can reveal hidden romanization, boilerplate, related-language pages, copy-paste artifacts, and mismatched evaluation data.

### Mini-lab 6: language ID stress test

Language ID should be tested on the target project’s actual material.

```yaml
language_id_stress_test:
  lid_tool: <tool-name>
  target_language: <language-name>
  related_languages:
    - <language-name>
  samples:
    - id: <id>
      sample_type: <short-text-long-text-boilerplate-related-language-mixed-script>
      expected_label: <label>
      predicted_label: <label>
      confidence: <number-or-unknown>
      correct: <yes-no-unclear>
      reviewer_note: <note>
  failure_modes:
    - <short-text-confusion-or-related-language-or-noise-or-script>
```

Include adversarial samples: short strings, names, boilerplate, numerals, near-language examples, mixed-script examples, and machine-translated pages.

### Mini-lab 7: tokenizer comparison

Compare candidate base models before training.

```yaml
tokenizer_comparison_lab:
  packet_name: <representative-text-packet>
  normalization_form: <nfc-or-other>
  tokenizers:
    - model: <model-id>
      tokens_total: <number>
      tokens_per_word_avg: <number>
      tokens_per_character_avg: <number>
      longest_example_tokens: <number>
      byte_fallback_observed: <yes-or-no>
      suspicious_examples:
        - <id>
  decision: <prefer-tokenizer-or-investigate-more>
```

Report at least one example where a tokenizer performs badly. A single average can hide catastrophic fragmentation on names, inflected forms, combining marks, or script-specific punctuation.

### Mini-lab 8: baseline prompt set

Create a small baseline set before training.

```yaml
baseline_prompt_set:
  target_language: <language-name>
  script: <script>
  prompts:
    - id: <id>
      task: <translation-or-qa-or-script-fidelity-or-summarization-or-rag>
      prompt_language: <target-or-bridge-or-bilingual>
      target_output_language: <language-name>
      expected_failure_modes:
        - <related-language-drift-or-script-change-or-hallucination>
```

Use this same baseline set before SFT, after SFT, after DPO, after merge, and after export. If a training run does not improve the baseline set, the problem may be data, route, prompt format, or base model choice.

---

## 12. Failure examples to look for

These examples are schematic. They are included to make the diagnosis concrete.

### Font failure masquerading as reviewer disagreement

A reviewer says an example is wrong, while another reviewer says it is fine. The real problem may be that one device rendered a combining mark incorrectly, used a fallback font, or broke shaping.

Check:

- screenshots from reviewer devices;
- font used in annotation tool;
- whether copy/paste preserves code points;
- whether normalization changes the sequence;
- whether a PDF export differs from browser text.

### OCR errors becoming pseudo-orthography

OCR can create repeated character confusions. If those errors are not corrected, the model may learn them as if they were spelling conventions.

Check:

- repeated character substitutions;
- missing diacritics;
- line-break artifacts;
- merged words;
- page headers and footers;
- old orthography mixed with modern orthography.

### Romanization as user reality

Romanized text can be a compromise, a social-media habit, a practical input method, or a sign that the original script is hard to type. It should not be dismissed automatically.

Diagnosis questions:

- Do speakers actually type romanized forms?
- Is romanized text acceptable for the intended task?
- Is the release about formal writing, messaging, search, or language learning?
- Should romanized and native-script examples be labeled separately?
- Does the model switch scripts unexpectedly?

### The near-language mirage

A model may appear to understand the target language because it understands a related language. This can help synthetic data generation, but it can also produce plausible wrong-language output.

Check:

- near-language contrast examples;
- reviewer labels for drift;
- lexical and grammar features that distinguish the target;
- whether synthetic teacher output repeats related-language forms;
- whether language ID tools confuse the pair.

### The short-text trap

Language ID and tokenizer diagnosis can behave differently on short strings. Names, greetings, numerals, and borrowed words may be shared across languages.

Check:

- sentence-length samples;
- paragraph-length samples;
- named entities;
- short social media text;
- boilerplate and navigation text;
- mixed-language snippets.

### The mobile-first reviewer problem

A project may be designed on laptops while reviewers use phones. If mobile input is broken, the review workflow is broken.

Check:

- mobile keyboard availability;
- predictive text interference;
- whether annotation forms support the script;
- whether uploads preserve encoding;
- whether reviewers can submit corrections without screenshots.

### Tokenizer cost as project feasibility

A language that requires many more tokens per word may be more expensive to serve and harder to fit into a context window. Tokenizer inefficiency affects training cost, inference cost, latency, and evaluation design.

Check:

- token count per word;
- token count per sentence;
- max context inflation;
- cost difference across candidate models;
- whether RAG chunks become too short;
- whether output length limits harm the language more than English.

---

## 13. Diagnosis patterns and route implications

| Diagnosis pattern | Likely route | What not to do yet |
|---|---|---|
| target variety unclear | scope work | do not claim language support |
| script policy unclear | script inventory and reviewer alignment | do not mix scripts silently |
| reviewer cannot type corrections | keyboard/input workflow | do not scale annotation |
| corpus mostly related language | LID + manual audit | do not CPT on the corpus |
| model reads short text but fails long text | tokenizer/context/RAG diagnosis | do not assume SFT fixes context inflation |
| model knows language but lacks local facts | RAG pilot | do not train on private docs by default |
| model produces right language but wrong script | script fidelity eval + script tags | do not report aggregate score only |
| synthetic teacher drifts into related language | small-batch synthetic audit | do not generate 100k examples |
| tokenizer catastrophic | compare base models; maybe tokenizer work | do not add tokens without eval/corpus |
| no native eval | build evaluation | do not claim quality |

---

## 14. Who or what to look for when diagnosis is blocked

| Blocked point | Look for | Why |
|---|---|---|
| unclear language scope | teacher, linguist, translator, community reviewer, grammar | defines variety and register |
| uncertain script policy | schoolbooks, newspapers, keyboard layouts, community publications | reveals actual writing practice |
| Unicode/rendering problem | script expert, font maintainer, Noto/Unifont-style test, screenshots | separates encoding from display |
| keyboard problem | Keyman route, CLDR keyboard data, local mobile input habits | review depends on typing |
| LID confusion | related-language speakers, GlotLID/OpenLID-style tools, contrast set | catches contamination |
| script confusion | GlotScript-style script distribution, ISO 15924 tags | separates script from language |
| tokenizer issue | candidate model comparison, token count lab, raw corpus | informs base model choice |
| no baseline | 20–50 representative prompts | prevents blind fine-tuning |
| no reviewer | language department, teachers, translators, community groups | validation cannot be automated |

---

## 15. Diagnosis FAQ

### Is Unicode coverage enough?

No. Unicode coverage means the characters can be represented. It does not guarantee font rendering, keyboard input, locale conventions, OCR, search, sorting, reviewer workflow, or tokenization quality.

### Should everything be normalized to NFC?

Not automatically, but NFC is often a practical stored-text default. The safer policy is to preserve raw text, create a normalized working copy, document the normalization form, and spot-check with reviewers. Compatibility normalization such as NFKC can be useful in specific contexts but should not be applied blindly to all natural text.

### Should we accept romanized text?

Maybe. Romanized text may be the real user input mode. It may also be a compromise caused by broken keyboards or missing fonts. Treat it as a separate route: label it, evaluate it, and do not silently mix it with native-script text unless the project policy says so.

### Can language ID solve corpus cleaning?

No. Language ID is an audit tool. It helps prioritize review and filtering, but it cannot replace native validation, source sampling, or related-language contrast checks.

### Should tokenizer problems be fixed by training a new tokenizer?

Usually not first. Compare base models, measure fragmentation, run baselines, and check whether the model already works. Tokenizer adaptation changes the model’s embedding assumptions and deployment compatibility. It is a project, not a preprocessing flag.

### How many examples are enough for diagnosis?

For a first pass, 20–50 representative examples can reveal major issues. For a reusable native micro-eval, 50–300 examples may be enough to guide iteration if they are carefully selected and reviewed.

### What if reviewers disagree?

Do not erase disagreement. Record variety, region, script, register, confidence, and reason. Reviewer disagreement may reveal that the project scope is underspecified.

### What if the model partially understands the language?

Partial competence is useful, but it is risky. It may come from related-language exposure, memorized parallel text, web fragments, or scripts shared with stronger languages. Use baseline tests and native review before relying on it for synthetic data.

---

## Public sources

### Unicode, locale, input, and fonts

- [Unicode Standard Annex #15: Unicode Normalization Forms](https://www.unicode.org/reports/tr15/)
- [Unicode CLDR Project](https://cldr.unicode.org/)
- [CLDR Language Support Levels](https://cldr.unicode.org/index/language-support-levels)
- [Picking the Right Language Identifier](https://cldr.unicode.org/index/cldr-spec/picking-the-right-language-code)
- [CLDR Keyboard Working Group](https://cldr.unicode.org/index/keyboard-workgroup)
- [Keyman LDML keyboard documentation](https://keyman.com/ldml/)
- [Noto Fonts](https://fonts.google.com/noto)

### Language identification and script identification

- [GlotLID: Language Identification for Low-Resource Languages](https://arxiv.org/abs/2310.16248)
- [GlotScript: A Resource and Tool for Low Resource Writing System Identification](https://arxiv.org/abs/2309.13320)

### Tokenization

- [Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models](https://arxiv.org/abs/2305.13707)
- [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425)
- [Hugging Face Transformers tokenizer documentation](https://huggingface.co/docs/transformers/en/main_classes/tokenizer)

### Model prompting and chat formatting

- [Hugging Face Transformers chat templates](https://huggingface.co/docs/transformers/en/chat_templating)

- [OpenLID-v3: Improving the Precision of Closely Related Language Identification](https://arxiv.org/abs/2602.13139)
- [What Language is This? Ask Your Tokenizer / UniLID](https://arxiv.org/abs/2602.17655)
- [CLDR/LDML Keyboards](https://keyman.com/ldml/)
- [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425)
- [Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models](https://arxiv.org/abs/2305.13707)

---

## Tokenizer, encoder, and retrieval diagnosis from recent multilingual work

A low-resource language diagnosis should now treat tokenizer pressure and encoder suitability as first-class checks. The question is not only “can the model answer in the language?” The deeper question is whether the system can represent the language cheaply, retrieve it reliably, separate it from near languages, and preserve script/community choices through the pipeline.

### Tokenization is a cost, not just preprocessing

For low-resource languages, bad tokenization behaves like a recurring tax. It increases context usage, slows training and inference, raises memory pressure, fragments common words, and may make a small dataset look even smaller to the model. A language can appear “supported” while still being operationally expensive.

Run this check before choosing a route:

| Diagnostic question | Quick test | Why it matters |
|---|---|---|
| Does the tokenizer explode common words? | Compare tokens per character and tokens per word across 50 representative samples | Context and training budget may be silently wasted |
| Does one script fragment worse than another? | Compare script variants separately | A script-policy decision may become a model-cost decision |
| Does punctuation or diacritic normalization change token count? | Test raw, normalized, and community-preferred forms | “Cleaning” may erase meaning or improve cost for the wrong reason |
| Does the model fall back to byte-like fragments? | Inspect token strings for unreadable fragments | Byte fallback can signal poor lexical representation |
| Does tokenization differ across candidate bases? | Compare 2-4 base-model tokenizers | Model choice may matter more than training recipe |

Useful starting links:
- [Tokenization is Killing our Multilingual LLM Dream](https://huggingface.co/blog/omarkamali/tokenization)
- [Transformers chat templates](https://huggingface.co/docs/transformers/en/chat_templating)
- [PEFT documentation](https://huggingface.co/docs/peft/en/index)

### Encoder-first checks are still useful

Generative models get most of the attention, but encoders are often better first tools for diagnosis. A modern multilingual encoder can help with:

- language identification sanity checks;
- near-language clustering;
- duplicate and near-duplicate detection;
- retrieval baseline construction;
- classification baselines;
- reviewer batch routing;
- source-domain clustering;
- detecting synthetic-data sameness;
- finding mixed-language contamination.

[mmBERT](https://huggingface.co/blog/mmbert) and its model card are useful references for this point because they frame multilingual encoder work as current, practical, and relevant to retrieval/classification rather than as an older BERT-era habit.

Useful links:
- [mmBERT: ModernBERT goes Multilingual](https://huggingface.co/blog/mmbert)
- [jhu-clsp/mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base)
- [JHU-CLSP/mmBERT GitHub](https://github.com/JHU-CLSP/mmBERT)

### A tokenizer pressure worksheet

```yaml
tokenizer_pressure_check:
  target_language: "<language>"
  script_or_orthography: "<script-variety>"
  candidate_models:
    - model_id: "<model-id>"
      tokenizer_family: "<bpe-sentencepiece-unigram-other>"
      sample_count: 50
      median_tokens_per_word: "<number>"
      median_tokens_per_character: "<number>"
      byte_fallback_observed: "<yes-no-unknown>"
      common_word_fragmentation_notes: "<notes>"
      diacritic_or_normalization_sensitivity: "<low-medium-high>"
      context_inflation_vs_english: "<rough-multiple>"
      keep_or_reject: "<keep-reject-retest>"
      reason: "<why>"
  reviewer_warning:
    - "Tokenization efficiency is not the same as linguistic correctness."
    - "Do not normalize away community-preferred spelling only to improve token count."
```

### A multilingual encoder retrieval check

```yaml
multilingual_encoder_retrieval_check:
  target_language: "<language>"
  encoder_model: "<model-id>"
  source_samples:
    count: "<number>"
    domains: ["<domain-1>", "<domain-2>"]
    scripts: ["<script-1>", "<script-2>"]
  near_language_contrast:
    languages: ["<related-language-1>", "<related-language-2>"]
    confusion_observed: "<yes-no-unknown>"
    examples: ["<example-id>"]
  retrieval_probe:
    query_count: "<number>"
    native_reviewer_checked: "<yes-no>"
    false_positive_patterns:
      - "<related-language retrieval>"
      - "<script-normalization confusion>"
      - "<English bridge document retrieved too often>"
  decision:
    use_for_dedup: "<yes-no-retest>"
    use_for_rag_baseline: "<yes-no-retest>"
    use_for_eval_item_search: "<yes-no-retest>"
    notes: "<notes>"
```

### When a tokenizer problem changes the route

| Symptom | Likely route impact |
|---|---|
| Severe token inflation but model understands prompts | Keep tokenizer for first PoC; reduce context expectations; use retrieval and short examples |
| Severe token inflation plus poor target-language output | Consider a different base model before training |
| One script is much cheaper than another | Do not switch scripts automatically; escalate to script-policy review |
| Related-language text tokenizes better and dominates outputs | Add near-language contrast tests and stronger native review |
| OCR output tokenizes badly because of noise | Fix acquisition/OCR normalization before fine-tuning |
| Synthetic data is unusually uniform in token pattern | Add diversity and native review checks before using it |

### Diagnosis caution

A tokenizer chart can tell you that a model is expensive to use for a language. It cannot tell you that a spelling, script, or dialect is wrong. Treat tokenization as a system-cost signal, not as a community-language authority.

## Diagnostic probe bank for scripts, tokenizers, encoders, and chat formatting

A strong diagnosis file should include a probe bank. A probe is a small test item that reveals a system boundary. For a low-resource language, probes should cover script, orthography, tokenizer pressure, related-language confusion, code-switching, names, numerals, punctuation, OCR noise, and chat-template formatting.

### Probe categories

| Category | Example item | Failure it may reveal |
|---|---|---|
| Common greeting | A natural greeting in the target variety | Related-language substitution |
| Formal request | A school/government-style request | Register mismatch |
| Informal message | Social/chat spelling | Over-normalization |
| Multi-script pair | Same sentence in two scripts | Script preference or fragmentation |
| Loanword-heavy text | Local modern vocabulary | English leakage or odd transliteration |
| Numerals and dates | Local date/time formats | Formatting corruption |
| Names and places | Local names, villages, surnames | Hallucination or normalization |
| Minimal pairs | Words differing by diacritic/letter | Orthographic blindness |
| OCR-noisy text | Broken spacing/ligatures | Fragility to acquisition noise |
| Near-language contrast | Related language sentence | False confidence from neighboring language |
| Code-switching | Target + regional lingua franca + English | Bad language identification |
| Safety-sensitive prompt | Health/legal/civic example | Over-refusal or unsafe compliance |

### A 50-item diagnosis pack

Build the first diagnosis pack with this distribution:

| Probe group | Count | Reviewer needed? | Notes |
|---|---:|---|---|
| Basic everyday prompts | 8 | Yes | Include different age/register styles if relevant |
| Domain prompts | 8 | Yes | Agriculture, school, health, government, commerce, etc. |
| Script/orthography variants | 8 | Yes | Include community-preferred and common informal forms |
| Near-language contrast | 6 | Bilingual preferred | Related languages and regional lingua francas |
| Tokenizer samples | 8 | No for count, yes for interpretation | Use representative text, not only clean standard text |
| OCR/noisy samples | 4 | Yes | Real noise from likely acquisition route |
| Chat-template samples | 4 | Technical + language reviewer | Render exact training/inference format |
| Safety/governance samples | 4 | Community-aware reviewer | Avoid harmful or private details |

### Tokenizer comparison table

Use this table whenever comparing candidate base models:

| Model | Tokenizer family | Target script median tokens/word | Related language median tokens/word | English median tokens/word | Byte fallback? | Notes |
|---|---|---:|---:|---:|---|---|
| `<model-a>` | `<family>` | `<n>` | `<n>` | `<n>` | `<yes/no>` | `<notes>` |
| `<model-b>` | `<family>` | `<n>` | `<n>` | `<n>` | `<yes/no>` | `<notes>` |
| `<model-c>` | `<family>` | `<n>` | `<n>` | `<n>` | `<yes/no>` | `<notes>` |

Interpretation rules:

- If the target language is much more expensive than English, shorten context assumptions.
- If the related language is much cheaper, watch for related-language drift.
- If script A is much cheaper than script B, do not automatically choose script A; escalate to script policy.
- If byte fallback dominates common words, compare another base model before training.
- If tokenizer pressure is moderate but baseline behavior is good, do not over-engineer tokenizer adaptation early.

### Chat-template diagnosis

Chat-template mistakes can imitate linguistic mistakes. A model can look bad because the prompt is formatted incorrectly.

Check:

- Does the tokenizer have a chat template?
- Does the training script use the same template as inference?
- Are system messages supported or silently ignored?
- Are role tokens duplicated?
- Is the target-language text preserved after rendering?
- Are there hidden English system instructions?
- Are multimodal content fields represented correctly?
- Does the generation prompt appear exactly once?

Useful links:
- [Transformers chat templates](https://huggingface.co/docs/transformers/en/chat_templating)
- [Writing a chat template](https://github.com/huggingface/transformers/blob/main/docs/source/en/chat_templating_writing.md)
- [Multimodal chat templates](https://huggingface.co/docs/transformers/en/chat_templating_multimodal)

### Encoder and retrieval diagnosis

Use an encoder baseline when the project has documents. A generative model is not the only diagnostic instrument.

Encoder checks:

| Check | How to run it | What to watch |
|---|---|---|
| Duplicate clustering | Embed source documents, inspect nearest neighbors | OCR boilerplate, copied web pages |
| Near-language confusion | Mix target and related language documents | Retrieval of wrong-language material |
| Domain clustering | Embed by domain labels | Whether data is dominated by one source |
| Script clustering | Embed same-language multi-script samples | Script split may dominate semantic split |
| Synthetic diversity | Embed synthetic and human samples | Synthetic outputs may cluster too tightly |
| RAG sanity | Query with native questions | Retrieved text may be fluent but wrong language |

### Diagnosis failure modes and next actions

| Failure mode | Likely cause | Next action |
|---|---|---|
| Target text tokenizes 3-5x worse than English | Tokenizer undercoverage | Compare base models; reduce context; consider tokenizer route only later |
| Model answers in related language | Related-language prior stronger than target evidence | Add contrast prompts and native review |
| Model uses target script but wrong language | Script is not language understanding | Evaluate semantics, not script alone |
| Model handles formal text but not chat text | Domain/register skew | Add informal/community samples |
| Encoder retrieves wrong-language docs | Embedding confusion | Add LID, script, and reviewer filters before RAG |
| OCR text ruins tokenization | Acquisition noise | Fix OCR/correction before training |
| Chat template inserts English boilerplate | Prompting/template issue | Fix template before evaluating model quality |

### Digital readiness mini-lab

```yaml
digital_readiness_mini_lab:
  target_language: "<language>"
  scripts: ["<script-1>", "<script-2>"]
  input_methods_checked:
    desktop_keyboard: "<yes-no>"
    mobile_keyboard: "<yes-no>"
    transliteration_input: "<yes-no-na>"
  rendering_checked:
    browser: "<pass-fail-not-tested>"
    pdf: "<pass-fail-not-tested>"
    terminal: "<pass-fail-not-tested>"
    dataset_viewer: "<pass-fail-not-tested>"
  model_stack_checked:
    tokenizer: "<pass-fail-not-tested>"
    chat_template: "<pass-fail-not-tested>"
    json_serialization: "<pass-fail-not-tested>"
    csv_roundtrip: "<pass-fail-not-tested>"
  known_breakages:
    - "<issue>"
  decision: "<safe-to-scale-needs-fix-needs-policy>"
```

### Related-language contrast examples

A related-language contrast set should include:

- identical-topic sentences in target and related language;
- shared vocabulary with different grammar;
- names and place names that appear in both languages;
- phrases where a majority-language translation is tempting;
- mixed-script variants;
- examples that are valid in both languages but mean different things if applicable.

### Diagnosis rule

A language is not “ready for fine-tuning” because one model answered one prompt. It is ready for a small fine-tuning experiment when script, tokenizer, prompt format, baseline behavior, data source, and evaluation route have all been minimally checked.

## Deeper diagnostic labs for underrepresented languages

The first diagnosis pass asks whether the project has a language, script, data, evaluation, or tooling problem. A second pass should ask a more practical question: which assumption will become expensive if it is wrong?

| Assumption | Cheap check | Expensive failure if skipped |
|---|---|---|
| speakers can type the language comfortably | ask reviewers to enter 20 examples on phone and desktop | annotation bottleneck disguised as data scarcity |
| the script is rendered correctly | test browsers, PDF extraction, mobile fonts, terminal, notebooks | corrupted screenshots, broken review UI, unusable dataset examples |
| language labels are reliable | sample by source, script, LID score, and native review | crawling or training on related-language text |
| the tokenizer is acceptable | compare token counts and byte fallback on real samples | inflated context cost, weak RAG chunks, poor SFT efficiency |
| the base model follows target-language instructions | run prompt-language ablations | apparent "language weakness" that is actually prompt-template mismatch |
| OCR is plausible | run a 20-page pilot and classify errors | scaling a noisy pseudo-orthography |
| speech transcription policy is clear | transcribe the same clip in raw, normalized, and dual forms | incompatible corpora and reviewer disagreement |

### Digital readiness is part of the language problem

For low-resource projects, digital readiness can be the real gate. A language may have speakers, teachers, poets, radio, archives, and dictionaries, yet still be blocked by weak keyboards, inconsistent fonts, bad OCR, unstable normalization, or missing locale support.

| Layer | What to inspect | Practical sign of trouble |
|---|---|---|
| Unicode encoding | code points, normalization, combining marks, punctuation | visually identical text compares unequal |
| font/rendering | browser, PDF, terminal, notebook, mobile | reviewers see boxes, misplaced marks, or wrong shaping |
| input method | keyboard, mobile keyboard, transliteration habit | reviewers avoid native script because typing is painful |
| locale behavior | sorting, casing, dates, numbers | search and filtering behave strangely |
| OCR | printed text, handwriting, mixed layout, tables | diacritics or word boundaries disappear |
| speech transcription | orthographic vs phonetic vs normalized spelling | reviewers disagree before model quality is discussed |

### Tokenizer diagnosis as a cost and quality estimate

Tokenization is not only an implementation detail. It is an estimate of context budget, training efficiency, retrieval chunking, and deployment cost.

| Tokenizer symptom | What it often means | What to do next |
|---|---|---|
| target text is 2-5x more tokens than English bridge text | script or language is fragmented | prefer models with better multilingual/tokenizer coverage; keep samples short in early tests |
| many bytes or replacement-looking fragments | tokenizer has poor script support | inspect Unicode normalization and model family tokenizer |
| proper names explode into many tokens | named entities may be hard to preserve | add named-entity review items and copy tasks |
| common affixes split unpredictably | morphology is poorly represented | test inflection, agreement, and domain terms |
| code-switching improves token count | model may be leaning on a bridge language | evaluate target-only prompts separately |

A simple tokenizer comparison should include natural prose, instructions, dialogue, names, numbers, punctuation, mixed-script samples, OCR text, and domain terms.

```yaml
tokenizer_comparison_lab:
  target_language: "<language-variety>"
  scripts_tested:
    - "<script>"
  sample_sets:
    natural_prose: "<path-or-description>"
    instructions: "<path-or-description>"
    dialogue: "<path-or-description>"
    names_and_places: "<path-or-description>"
    ocr_text: "<path-or-description>"
    mixed_script: "<path-or-description>"
  models_compared:
    - model_id: "<hf-model-id>"
      tokenizer_type: "<sentencepiece-bpe-unigram-byte-other>"
      median_tokens_per_100_chars: "<number>"
      byte_fallback_visible: "<yes-no-unclear>"
      notable_failures:
        - "<failure>"
  decision:
    keep_base_tokenizer: "<yes-no-unclear>"
    reason: "<why>"
```

### Language-ID and related-language confusion lab

Language ID should be treated as an audit tool, not an authority. For closely related languages, mixed scripts, and contact zones, a classifier may confidently return the wrong label.

| Test batch | Purpose | Minimum useful size |
|---|---|---:|
| clean target-language text | baseline recognition | 30 snippets |
| related-language text | confusion check | 30 snippets per related language |
| mixed-language text | code-switching behavior | 30 snippets |
| wrong-script transliteration | script policy check | 20 snippets |
| OCR-noisy text | acquisition robustness | 20 snippets |
| short UI phrases | practical product text | 20 snippets |

```yaml
language_id_confusion_matrix:
  target_language: "<language>"
  related_languages:
    - "<language>"
  classifier_or_model: "<tool-or-model>"
  samples:
    target_clean: "<count>"
    related_language: "<count>"
    mixed_language: "<count>"
    ocr_noisy: "<count>"
    short_phrases: "<count>"
  observed_confusions:
    - source_label: "<expected-language>"
      predicted_label: "<predicted-language>"
      count: "<number>"
      likely_reason: "<script-domain-length-related-language-unknown>"
  safe_use: "<filtering-only-triage-only-not-safe>"
```

### Retrieval and embedding readiness

A language may be hard to fine-tune but still usable through retrieval if documents are trustworthy and embeddings work. Multilingual embedding benchmarks such as [MMTEB](https://arxiv.org/abs/2502.13595), the [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard), and language-specific retrieval tasks can help shortlist embedding models, but a local retrieval test is still necessary.

| Retrieval check | Good sign | Warning sign |
|---|---|---|
| same-language query retrieves same-language passage | model captures target language semantics | retrieval returns bridge-language translations first |
| dialectal query retrieves standard passage | useful cross-variety transfer | dialect terms are ignored |
| native-script query retrieves native-script document | script support exists | only romanized text works |
| OCR-noisy query retrieves intended passage | robust enough for scanned sources | OCR noise dominates results |
| short question retrieves long source | usable for RAG | retrieval is keyword-only and brittle |

### Speech readiness mini-lab

When text is scarce, a speech-first route may be better than forcing a text-only plan. A minimal speech readiness pass should not ask only "which ASR model is best?" It should ask which transcription policy, audio domains, speaker groups, and evaluation normalization are acceptable. The [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) and its methodology are useful references because they foreground reproducibility, multilingual evaluation, and speed/accuracy trade-offs.

| Speech question | Why it matters |
|---|---|
| Are speakers comfortable being recorded? | consent and governance may dominate technical feasibility |
| Is the writing system stable enough for transcription? | ASR labels require a written target |
| Should fillers, hesitations, and code-switches be preserved? | training and evaluation can reward different behavior |
| Does the task need long-form audio? | short-form WER can hide segmentation failures |
| Is speed important? | real-time factor matters for field transcription and batch processing |

### When diagnosis should stop training

A stop decision is not failure. It can be the best technical result.

| Stop condition | Better next artifact |
|---|---|
| no reliable script policy | script-policy note and reviewer discussion |
| no typing path | input-method guide or annotation UI change |
| no native reviewer | reviewer recruitment plan |
| language-ID failure is severe | source sampling and manual audit |
| tokenizer is catastrophic | model-family search and tokenizer report |
| no independent evaluation set | native micro-eval first |
| rights are unclear | source ledger and release-mode decision |

## Tokenizer, embedding, and script economics as first-class diagnosis

A low-resource language can look feasible in ordinary text samples and still be expensive or brittle once it enters a model pipeline. Diagnosis should therefore include not only language identity and script support, but also tokenization cost, embedding behavior, retrieval fit, and script-policy stability.

### Tokenizer economics table

| Test | What to measure | Why it matters | Warning sign | Possible response |
|---|---|---|---|---|
| character-to-token ratio | tokens per sentence and per 1,000 characters | high token cost reduces context and raises training/inference cost | target text uses 2-5x more tokens than English or a related high-resource language | compare base models and consider route change before training |
| byte fallback count | frequency of byte-level fragments | byte fallback often signals poor script coverage | many characters split into byte-looking pieces | inspect tokenizer files and model-family alternatives |
| script-mixed prompts | tokenization under mixed scripts | multi-script communities often write mixed text | one script is efficient and another is catastrophic | define script policy and maybe separate eval by script |
| morphology stress sample | long inflected or agglutinative forms | morphology can inflate token count | common words fragment into long chains | compare tokenizers before choosing base model |
| named-entity sample | local names, places, titles, honorifics | downstream tasks often fail through local entities | names fragment worse than ordinary words | add entity-heavy eval items |
| punctuation and numerals | local punctuation, digits, date formats | generation errors often hide in formatting | model normalizes to English punctuation or digits incorrectly | add format preservation tests |
| retrieval chunk length | number of tokens per paragraph | RAG chunking depends on token budget | paragraphs exceed model context sooner than expected | use shorter chunks or model with better tokenizer |

A tokenizer report should not automatically trigger tokenizer training. It should first answer whether the base model is still usable, whether a different base family is better, whether RAG chunks need to be shorter, and whether evaluation must be stratified by script.

### Embedding diagnosis for RAG-first projects

Many low-resource projects should try retrieval before fine-tuning, especially when the model already follows instructions but lacks local knowledge. The retrieval layer has its own diagnosis.

| Retrieval question | Practical test | Relevant resources |
|---|---|---|
| Can an embedding model retrieve same-language passages? | query in target language, retrieve target-language passages | [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard), [MMTEB-style multilingual benchmarks](https://huggingface.co/blog/nvidia/llama-embed-nemotron-8b) |
| Does cross-lingual retrieval work? | query in one language, retrieve target or bridge language passages | multilingual embedding cards and retrieval benchmarks |
| Does script normalization change retrieval? | compare raw, normalized, transliterated, and mixed-script queries | Unicode and CLDR checks plus local reviewer review |
| Are local entities preserved? | test names, places, festivals, kinship terms, titles | native micro-eval and domain glossary |
| Do small encoder models beat larger generic models? | compare 2-3 embedding models on a small hand-labeled set | task-specific retrieval evaluation |

Do not assume a chat model's language ability implies the embedding model will retrieve the language well. They are often different model families, trained with different data and objectives.

### Script policy as a product decision

Script policy is not merely orthography. It affects keyboard input, search, OCR, speech transcripts, community acceptance, model behavior, and evaluation fairness.

| Policy choice | Use when | Cost | Evaluation requirement |
|---|---|---|---|
| preserve original script | the script is socially meaningful or official | more tokenizer/OCR complexity | eval must include that script |
| support multiple scripts separately | users genuinely write in multiple scripts | more data splits and reviewer burden | script-stratified metrics |
| transliterate for a first prototype | original-script tooling is temporarily impossible | risk of alienating speakers and losing distinctions | document as prototype-only |
| normalize spelling variants | variants are mostly technical noise | risk of erasing real variation | reviewer-approved normalization map |
| allow code-switching | code-switching is normal in the community | harder LID and contamination checks | mixed-language eval items |

The safest public claim is usually not "the model supports the language". A better claim is "the model was evaluated on these scripts, varieties, and registers, with these known gaps".

### Diagnostic mini-lab: tokenizer and retrieval together

```yaml
tokenizer_retrieval_diagnosis:
  language: "<language>"
  scripts_tested:
    - "<script-1>"
    - "<script-2-or-not-applicable>"
  base_models_compared:
    - model_id: "<model-id>"
      tokenizer_family: "<tokenizer-family-or-unknown>"
      tokens_per_1000_characters: "<number>"
      byte_fallback_observed: "<yes-no-unknown>"
      notes: "<tokenizer behavior>"
  embedding_models_compared:
    - model_id: "<embedding-model-id>"
      same_language_retrieval: "<poor-fair-good-unknown>"
      cross_language_retrieval: "<poor-fair-good-unknown>"
      local_entity_retrieval: "<poor-fair-good-unknown>"
  reviewer_observations:
    - "<what native or bilingual reviewers noticed>"
  route_implication: "<rag-first-sft-first-cpt-first-tokenizer-investigation-stop>"
```

### When tokenization is the bottleneck and when it is not

| Symptom | Tokenizer likely central? | Why |
|---|---|---|
| model cannot copy ordinary words in the target script | high | script representation may be weak |
| model follows task but lacks local facts | low to medium | retrieval or data may matter more |
| outputs switch script even when prompt is clear | medium | could be tokenizer, training data, or instruction format |
| context window fills too quickly with target-language text | high | token budget is directly affected |
| model translates instead of answering | medium | may be chat data or language policy, not only tokenizer |
| RAG retrieves wrong-language documents | medium | embedding and LID may matter more than generator tokenizer |

## Digital readiness beyond Unicode: basic checks

Unicode support is necessary but not enough. A language can render correctly in a notebook while still failing in annotation tools, mobile keyboards, OCR, search, speech transcription, and user-facing demos.

| Layer | Diagnostic question | Example failure | Fix before training? |
|---|---|---|---|
| rendering | do all characters display on target devices? | boxes, wrong diacritics, broken conjuncts | yes, if reviewers cannot read outputs |
| input | can reviewers type naturally? | no keyboard, slow mobile input, forced transliteration | yes, if annotation is blocked |
| normalization | are equivalent forms treated consistently? | same word appears as multiple byte sequences | yes, before dedup and eval |
| search | can users find words with expected variants? | retrieval misses spelling variants | yes, for RAG projects |
| OCR | can printed forms become editable text? | script confusion, lost diacritics | pilot first |
| ASR | can oral data become reviewable transcripts? | speaker boundary and spelling convention errors | pilot first |
| UI | can demos show the language respectfully? | fonts too small, directionality broken | yes, before public demo |

### Language-ID is a sampling tool, not a source of truth

Language ID can help find candidate material, but low-resource and closely related languages often confuse classifiers. Use it as a triage layer.

| LID result | Interpretation | Next step |
|---|---|---|
| high confidence target language | useful but not final | sample manually and inspect script/domain |
| high confidence related language | possible contamination or classifier bias | compare with native reviewer samples |
| low confidence mixed labels | could be code-switching, short text, or noise | stratify by length and script |
| target language absent | classifier may not know the language | use script rules, lexicons, and manual search |
| high confidence on synthetic text only | teacher may be producing classifier-friendly text | compare to native-written text |

### Script and register crosswalk

| Dimension | Examples to record | Why |
|---|---|---|
| script | Devanagari, Latin, Arabic, Cyrillic, Ethiopic, Bengali, local orthographies | determines tokenizer, font, OCR, and reviewer workflow |
| register | formal, conversational, religious, legal, educational, social media | determines prompt style and evaluation |
| medium | web text, printed page, speech transcript, chat, dictionary | determines cleaning and validation |
| domain | health, law, education, agriculture, culture, news | determines data rights and safety risk |
| audience | children, public users, experts, community members | determines harmful failure modes |

## Digital readiness beyond Unicode: basic checks: fonts, input, retrieval, and evaluation

Unicode support is necessary but not enough. A language can render correctly in a notebook while still failing in annotation tools, mobile keyboards, OCR, search, speech transcription, and user-facing demos.

| Layer | Diagnostic question | Example failure | Fix before training? |
|---|---|---|---|
| rendering | do all characters display on target devices? | boxes, wrong diacritics, broken conjuncts | yes, if reviewers cannot read outputs |
| input | can reviewers type naturally? | no keyboard, slow mobile input, forced transliteration | yes, if annotation is blocked |
| normalization | are equivalent forms treated consistently? | same word appears as multiple byte sequences | yes, before dedup and eval |
| search | can users find words with expected variants? | retrieval misses spelling variants | yes, for RAG projects |
| OCR | can printed forms become editable text? | script confusion, lost diacritics | pilot first |
| ASR | can oral data become reviewable transcripts? | speaker boundary and spelling convention errors | pilot first |
| UI | can demos show the language respectfully? | fonts too small, directionality broken | yes, before public demo |

## Token cost, script behavior, and retrieval readiness

Language diagnosis should treat tokenization, script support, and retrieval behavior as measurable system properties. These are not cosmetic details. They determine context length, training cost, evaluation fairness, and whether a RAG system can even retrieve the right passages.

### Token cost as a budget table

A tokenizer can make one language practically more expensive than another. If a target-language sentence consumes two to five times as many tokens as a comparable English or related-language sentence, every context window, training step, and inference request becomes harder to use.

| Check | What to compare | What a bad result suggests | Action |
|---|---|---|---|
| token-per-character | target script vs English vs related language | byte fallback or over-fragmentation | compare base models before training |
| token-per-word | normalized text vs raw text | bad segmentation or noisy normalization | test normalization policy |
| rare-character behavior | diacritics, conjuncts, tone marks, punctuation | script support gap | inspect tokenizer vocabulary and rendered prompts |
| mixed-script behavior | native script + Romanized + numerals | unstable prompt rendering | define script policy |
| long-context inflation | same document in multiple scripts | shorter effective context | shorten chunks or choose a better tokenizer |
| instruction overhead | chat template + target-language answer | prompt consumes too much budget | reduce system prompts, use concise templates |

The Hugging Face post [Tokenization: A Guide for LLMs](https://huggingface.co/blog/omarkamali/tokenization) is useful because it frames tokenization as a practical constraint, not only as a preprocessing topic. For embedding projects, the recent HF post [Introduction to Trimming](https://huggingface.co/blog/lbourdois/introduction-to-trimming) is useful as a reminder that model size and language coverage can be adapted in retrieval settings, but only after the target language and task have been tested.

### Tokenizer comparison lab

Use at least three kinds of samples:

| Sample type | Minimum examples | Why it matters |
|---|---:|---|
| everyday prose | 20 | basic language coverage |
| formal/domain text | 20 | terminology and morphology |
| noisy digital text | 20 | social media, OCR, spelling, punctuation |
| script variants | 10 per variant | multi-script policy |
| short instructions | 20 | SFT/chat prompt cost |
| long document chunks | 20 | RAG and long-context inflation |

Record the result with a simple template:

```yaml
tokenizer_cost_lab:
  language: <language-name>
  variety: <variety-or-dialect>
  script: <script-name>
  model_or_tokenizer: <repo-or-tokenizer-name>
  sample_set:
    source: <source-description>
    size: <number>
    reviewed_by: <role>
  comparisons:
    - sample_id: <id>
      character_count: <count>
      word_like_unit_count: <count-or-unknown>
      token_count: <count>
      bytes_or_unknown_tokens_observed: <yes-no-unclear>
      visible_rendering_issue: <yes-no-unclear>
      notes: <notes>
  decision:
    cost_level: <low-medium-high-severe>
    route_effect: <no-issue-shorter-chunks-better-base-model-needed-tokenizer-work-needed>
    next_action: <action>
```

### Script and orthography stress tests

A model that handles one script well may fail in another. A language with multiple scripts should not be collapsed into a single undifferentiated benchmark.

| Stress test | Example question |
|---|---|
| native script only | Can the model read and answer without Romanization? |
| Romanized only | Does it confuse the language with a neighboring language? |
| mixed script | Does it preserve or normalize the script incorrectly? |
| diacritic removed | Does performance collapse when informal spelling appears? |
| punctuation variation | Does tokenization explode with local punctuation habits? |
| copied social text | Does rendering survive platform-specific characters? |
| OCR noise | Does a realistic OCR output remain usable? |

For South Asian and Southeast Asian scripts, font rendering, keyboard input, word boundaries, and normalization can affect both user experience and model evaluation. Thai OCR work such as [Typhoon OCR](https://arxiv.org/abs/2601.14722) is a useful adjacent example because it treats script complexity, document structure, and deployment cost as linked problems rather than isolated OCR scores.

### LID is not enough

Language identification is a triage tool, not an authority. In low-resource settings, LID can confuse related languages, scripts, code-mixed text, dialectal content, or short snippets.

| LID failure mode | Why it matters | Countermeasure |
|---|---|---|
| related-language confusion | wrong corpus enters training | native sample review + contrast set |
| short-snippet instability | sentence-level filtering becomes noisy | aggregate at document/source level |
| script bias | Romanized text misclassified | script-specific checks |
| code-mixing | useful bilingual material discarded | mark mixed text instead of deleting automatically |
| OCR noise | target text treated as unknown | evaluate after OCR correction pilot |

A useful diagnosis set includes near-language contrast examples. For example, if the target language is close to a high-resource neighbor, include both target and neighbor examples in the same test sheet and ask reviewers to mark boundaries.

### Retrieval readiness

RAG readiness is not the same as language understanding. A model may answer in the target language while the embedding model fails to retrieve target-language passages. Conversely, retrieval may work but the generator may paraphrase badly.

Use multilingual embedding benchmarks as entry points, not final authority. [MMTEB](https://arxiv.org/abs/2502.13595) expands multilingual embedding evaluation across hundreds of languages and tasks; region-specific efforts such as [SEA-BED](https://arxiv.org/abs/2508.12243) and [AfriMTEB](https://arxiv.org/abs/2510.23896) show why local or regional evaluation can change model rankings.

| Retrieval check | Minimum test | What to record |
|---|---|---|
| same-language retrieval | query and passage in target language | top-k hit rate |
| cross-script retrieval | query in one script, passage in another | whether transliteration is needed |
| bilingual retrieval | query in dominant language, passage in target language | translation bias |
| noisy OCR retrieval | query over OCR-extracted documents | robustness to extraction errors |
| domain retrieval | local terms and names | terminology coverage |

### Diagnosis decision table

| Finding | Likely next route |
|---|---|
| tokenizer cost is acceptable, retrieval is weak | test embedding candidates and RAG before SFT |
| tokenizer cost is severe across base models | consider model family change or tokenizer work |
| script rendering is unreliable | fix digital readiness before training |
| LID is unreliable | source-level audit before corpus scaling |
| retrieval works but answers are poor | RAG + answer evaluation, possibly SFT later |
| retrieval fails for target script | embedding model shortlist and query normalization |
| OCR noise dominates | OCR correction pipeline before text training |

## Diagnostic smells before you collect more data

Before adding thousands of examples, run a small diagnostic pass. Many low-resource language failures are visible in 20-100 carefully chosen samples. The goal is to find the constraint that would make later data work wasteful.

| Smell | What to inspect | Why it matters | Small check |
|---|---|---|---|
| The model answers short prompts but fails long ones | Long-form prompts, summaries, explanations | Capability may be shallow or context-budget limited | 10 short prompts + 10 long prompts |
| Output switches script mid-answer | Script policy and tokenizer behavior | Multi-script languages need explicit policy | Same prompt in each script variant |
| Related-language words appear under pressure | LID, source contamination, teacher-model drift | Related-language knowledge can masquerade as target-language ability | Contrast prompts with near-language traps |
| Token counts are much higher than English or a related high-resource language | Tokenizer fragmentation | Context length and cost may be silently worse | Tokenize 100 matched sentences |
| Diacritics, punctuation, or combining marks break | Unicode normalization, fonts, input method | Data may look correct but train inconsistently | Round-trip render/copy/paste test |
| Retrieval misses target-language passages | Embedding model mismatch | RAG may fail before generation starts | Query 20 target-language facts against known passages |
| Chat model ignores role boundaries | Chat template mismatch | Fine-tuning examples may not be rendered as intended | Print 10 rendered prompts before training |

A diagnosis pass does not need to be large. It needs to be deliberately varied: short and long text, formal and informal style, all active scripts, near-language distractors, common punctuation, numerals, names, and domain terms. If the language has multiple scripts or strong dialect/register variation, the diagnostic sample should make those choices visible rather than pretending the language has a single digital form.

### Tokenizer and script checks as budget checks

Tokenizer diagnosis is not only a technical curiosity. It is a budget check. If the target language uses two or three times as many tokens for the same content, then every context window, batch, training step, and inference budget is smaller than it looks.

Use a small table like this before training:

| Sample group | Average characters | Average tokens | Tokens per character | Notes |
|---|---:|---:|---:|---|
| Target language, script A |  |  |  |  |
| Target language, script B |  |  |  |  |
| Related language |  |  |  |  |
| English control |  |  |  |  |
| Domain terms |  |  |  |  |

If the target language fragments badly, do not jump immediately to tokenizer replacement. First ask what it affects: context length, latency, hallucination under long prompts, retrieval chunking, or training cost. Tokenizer adaptation can help, but it is an advanced move because it can break compatibility with pretrained embeddings and downstream tooling. For a first project, a clearer script policy, shorter chunks, better examples, and stronger evaluation may give more reliable gains.

### Diagnostic recovery map

| Diagnosis result | Likely route | What to delay |
|---|---|---|
| Base model reads the language but instruction behavior is weak | Small reviewed SFT | CPT-style raw-text training |
| Base model reads short text but fails long text | Long-form SFT examples and evaluation | More short QA pairs |
| Retrieval fails even with good passages | Embedding/reranker search and chunking work | Generator fine-tuning |
| Script handling is inconsistent | Script policy, normalization, reviewer guidance | Mixed-script training at scale |
| Near-language contamination is common | Contrast eval and data filtering | Synthetic generation without review |
| Tokenization is catastrophic | Tokenizer-aware route planning | Large blind SFT run |

The strongest diagnosis documents uncertainty. Use labels such as `clear`, `unclear`, `mixed`, and `not yet tested` instead of forcing a premature yes/no judgment.

## A 100-sample diagnostic lab before larger collection

Before collecting thousands of examples, run a small diagnostic lab with about 100 real snippets. The sample should include short sentences, longer paragraphs, different scripts if the language uses more than one, informal text if the project will support informal use, and a few near-language contrast examples.

| Probe | What it can reveal | Smallest useful check | What to do if it fails |
|---|---|---|---|
| Token count comparison | context-budget loss from byte fallback or severe fragmentation | compare target-language token counts with English or a related high-resource language | prefer shorter prompts, consider a different base model, or treat tokenizer adaptation as a later advanced route |
| Script mix check | hidden romanization, mixed-script data, or unsupported orthography | label 100 samples by script and source | define a script policy before training |
| Rendering and input check | fonts, keyboards, normalization, or UI issues that look like model failure | display samples in the expected interface and type five realistic prompts | fix digital readiness before blaming the model |
| LID stress test | classifier confusion with related languages | test near-language pairs and code-switched examples | avoid automatic filtering as the only language gate |
| Baseline prompt check | whether the model already has partial competence | run 20 fixed prompts before any fine-tuning | choose SFT, RAG, or data work based on observed weakness |
| Retrieval sample check | whether embeddings preserve target-language meaning | retrieve neighbors for 20 target-language queries | choose multilingual embedding models carefully or keep retrieval out of the first release |
| Long-form probe | whether the model can sustain discourse | ask for a paragraph, explanation, or story in the target language | collect reviewed long-answer examples rather than only short QA |

### Diagnosis notes that should survive into later files

A good diagnosis note is short but reusable. It should tell future-you why a route was chosen and what would change the decision.

| Diagnosis finding | Route implication |
|---|---|
| Tokenization is acceptable and the model can answer simple prompts | Start with small SFT or RAG experiments, not tokenizer surgery |
| Tokenization is extremely inefficient | Use shorter prompts and evaluate whether another base model handles the script better |
| LID confuses the language with a neighbor | Add contrast examples to evaluation and source filtering |
| Long-form output fails while short answers work | Build long-answer, rewrite, summary, and dialogue examples |
| Script policy is unresolved | Do not merge scripts into one dataset until the policy is explicit |
| Rendering or input is broken | Treat the problem as digital readiness, not model behavior |

Useful supporting references include [Tokenization on Hugging Face](https://huggingface.co/docs/transformers/tokenizer_summary), [multilingual model and tokenizer documentation](https://huggingface.co/docs/transformers/multilingual), [MTEB](https://huggingface.co/spaces/mteb/leaderboard), and [Unicode CLDR](https://cldr.unicode.org/). The point is not to choose a tool by reputation alone; it is to find out whether the exact language, script, and task survive the first 100 examples.

## Diagnostics that deserve more density than a checklist

Some diagnosis steps are only bookkeeping. Others change the route of the whole project. In a low-resource language project, the second kind matters more. A small, careful diagnostic lab can prevent weeks of training on a dataset that the model cannot read efficiently, a script policy the community will not accept, or a retrieval setup that fails before fine-tuning even begins.

A useful rule is: **diagnose the smallest sample that can still change the next action**. The goal is not to prove the whole project is viable. The goal is to decide whether the next best step is data collection, evaluation design, tokenizer investigation, retrieval, SFT, or stopping.

| Diagnostic question | Fast sample | What to record | What it can change |
|---|---:|---|---|
| Can the tokenizer represent the target script efficiently? | 50-100 sentences | token/character ratio, byte fallback, odd splits, truncation rate | context budget, model family, prompt length, whether to avoid long-form SFT first |
| Can the base model keep the language separate from related languages? | 20 contrast prompts | target-language output, related-language drift, script drift | eval design, source labeling, synthetic-data review policy |
| Can the model follow simple instructions in the target language? | 20 tiny tasks | refusal, language switch, literal translation, malformed answer | SFT route vs data route vs prompt policy |
| Can retrieval work before training? | 30 query-document pairs | embedding nearest neighbors, script mismatch, cross-lingual leakage | RAG-first route, embedding model choice, whether fine-tuning is premature |
| Can humans type, display, and correct the language comfortably? | 10 examples across devices | fonts, keyboard, normalization, copy/paste stability | reviewer workflow, community data collection, release UI risk |

### A 100-example diagnosis pack

For many projects, 100 examples are enough to reveal the main bottleneck. A good pack is not random. It should be deliberately mixed:

| Slice | Suggested count | Why it belongs |
|---|---:|---|
| short everyday sentences | 15 | checks ordinary fluency and tokenizer behavior |
| long paragraphs | 10 | exposes context inflation and long-form weakness |
| named entities and local terms | 10 | reveals unwanted translation or normalization |
| script variants or orthographic variants | 10 | tests script policy and normalization assumptions |
| related-language contrast examples | 15 | detects contamination and drift |
| domain texts from likely sources | 15 | checks whether real source material is usable |
| instruction prompts | 15 | tests whether SFT has a behavioral target |
| retrieval query-document pairs | 10 | checks whether RAG can solve part of the problem before training |

A 100-example pack should be stored as project evidence, not treated as disposable scratch data. It can become the seed for a private eval, a tokenizer report, a reviewer onboarding sample, and a before/after regression set.

### Retrieval readiness belongs in language diagnosis

Retrieval is often framed as a system design decision, but in low-resource language work it is also a language diagnostic. If embedding models collapse the target language into a related language, ignore diacritics, or fail on the script used by the community, a RAG-first plan may need a different embedding model, a bilingual retrieval bridge, or a smaller curated corpus.

Use resources such as [MTEB](https://huggingface.co/spaces/mteb/leaderboard), the [MTEB organization](https://huggingface.co/mteb), and [MMTEB](https://arxiv.org/abs/2502.13595) as discovery aids, not as automatic answers. A high multilingual leaderboard score does not prove that the model works for the exact language, script, domain, and query style in the project. The local check is still necessary.

| Retrieval smell | Smallest check | Likely next action |
|---|---|---|
| top neighbors are in a related language | 20 target-language queries against mixed-language documents | add language labels, test another embedding model, or use explicit filters |
| diacritics or script variants change the nearest neighbors | compare normalized and unnormalized queries | write normalization policy before indexing |
| short queries work but long queries fail | compare title-like queries and paragraph-like queries | adjust chunking, query rewriting, or evaluation scope |
| retrieved documents are correct but generation is poor | inspect retrieved text separately from answer | fix answer formatting or SFT data before blaming retrieval |

### The diagnosis output should be a route decision

A diagnosis report is not finished when it lists observations. It is finished when it says what the project should do next.

| Diagnosis result | Better next step | Risky next step |
|---|---|---|
| tokenizer cost is extreme | shorten prompts, choose another base model, test smaller tasks | long-context SFT with no budget check |
| LID drift is frequent | build contrast eval and label sources by language/script | mix related-language data silently |
| base model can answer short prompts but not long ones | collect reviewed long-answer examples | generate many unchecked short QA pairs |
| retrieval works better than generation | RAG-first or retrieval-assisted SFT | full fine-tuning to encode facts into weights |
| reviewers cannot reliably type or display examples | fix digital workflow first | start community-scale annotation |

This is the point of diagnosis: it turns uncertainty into a smaller, safer next experiment.

## Appendix A: Digital readiness glossary

| Term | Meaning |
|---|---|
| Unicode | standard for representing text characters as code points |
| Code point | numeric identifier for a Unicode character |
| Grapheme cluster | user-perceived character, often made of multiple code points |
| Combining mark | mark that attaches to another character |
| NFC | normalization form using canonical decomposition followed by composition |
| NFD | canonical decomposition |
| NFKC | compatibility decomposition followed by composition |
| NFKD | compatibility decomposition |
| Locale | language plus regional/script conventions such as dates, sorting, numbers |
| Font fallback | system choosing another font when the primary font lacks a glyph |
| Tofu | missing-glyph box shown when a character cannot be rendered |
| IME | input method editor |
| OCR | optical character recognition |
| LID | language identification |

---

## Appendix B: Tokenizer glossary

| Term | Meaning |
|---|---|
| Token | unit processed by a model |
| Subword | token representing part of a word |
| Byte fallback | fallback representation through bytes or byte-like pieces |
| Vocabulary | set of tokens known to the tokenizer |
| Fertility | how many tokens are needed per word or character sequence |
| Context inflation | needing more tokens for the same content |
| Special token | token used for roles, padding, EOS, system markers, etc. |
| Embedding matrix | model parameters mapping token IDs to vectors |
| Resize embeddings | updating model embeddings after vocabulary changes |

---

## Appendix C: Common diagnosis mistakes

| Mistake | Why it hurts |
|---|---|
| using language name only | hides script/variety/register issues |
| trusting dataset metadata | low-resource labels may be wrong |
| skipping Unicode normalization | breaks dedup/search/eval |
| ignoring keyboard support | reviewers cannot correct data |
| testing only romanized text | hides script-specific failure |
| comparing models only by output vibes | no repeatable diagnosis |
| trusting automatic language ID completely | LID is not native validation |
| using synthetic examples as evaluation | circular proof |
| changing tokenizer too early | creates compatibility and training burden |
| ignoring related-language drift | output may look fluent but be wrong |

---

## Appendix D: Compact checklists

### Language scope

```yaml
language_scope:
  language_name: <language-name>
  endonym: <endonym>
  variety: <variety>
  region: <region>
  register: <register>
  script: <script>
  orthography: <orthography-policy>
  reviewer_match: <yes-or-no>
```

### Script policy

```yaml
script_policy:
  scripts_allowed:
    - <script>
  scripts_excluded:
    - <script>
  transliteration_allowed: <yes-or-no>
  romanization_allowed: <yes-or-no>
  mixed_script_allowed: <yes-or-no>
  evaluation_by_script: <yes-or-no>
```

### Tokenizer comparison

```yaml
tokenizer_comparison:
  sample_set: <name>
  normalization_form: <form>
  models:
    - model: <model-name>
      tokens_per_word: <number>
      tokens_per_character: <number>
      byte_fallback: <yes-or-no>
      notes: <notes>
```

### Go / no-go

```yaml
go_no_go:
  scope_defined: <yes-or-no>
  script_policy_defined: <yes-or-no>
  digital_readiness_ready: <yes-or-no>
  tokenizer_risk_acceptable: <yes-or-no>
  baseline_test_done: <yes-or-no>
  native_eval_available: <yes-or-no>
  route: <route>
  decision: <go-or-wait-or-stop>
```

---

## Appendix E: Diagnosis evidence levels

| Evidence level | Description | Suitable claim |
|---|---|---|
| Level 0 | language name only | no quality claim |
| Level 1 | language/script/variety described | scope claim |
| Level 2 | digital readiness checked | workflow feasibility claim |
| Level 3 | small native-reviewed sample | diagnostic claim |
| Level 4 | tokenizer + LID + baseline tested | route decision claim |
| Level 5 | held-out native micro-eval exists | improvement claim after model work |
| Level 6 | release docs include scope, eval, limits, governance | public artifact claim |

---

## Appendix F: Expanded diagnosis checklist

```yaml
expanded_diagnosis_checklist:
  scope:
    language_name_defined: <yes-or-no>
    endonym_recorded: <yes-or-no>
    variety_defined: <yes-or-no>
    register_defined: <yes-or-no>
    related_languages_recorded: <yes-or-no>
  script:
    scripts_inventory_done: <yes-or-no>
    orthography_policy_defined: <yes-or-no>
    romanization_policy_defined: <yes-or-no>
    script_specific_eval_needed: <yes-or-no>
  digital:
    unicode_coverage_checked: <yes-or-no>
    normalization_policy_defined: <yes-or-no>
    font_rendering_checked: <yes-or-no>
    keyboard_input_checked: <yes-or-no>
    mobile_input_checked: <yes-or-no>
    locale_support_checked: <yes-or-no>
    ocr_route_checked: <yes-or-no>
  corpus:
    language_id_audit_done: <yes-or-no>
    script_distribution_audit_done: <yes-or-no>
    related_language_contrast_done: <yes-or-no>
    source_sample_reviewed: <yes-or-no>
  tokenizer:
    candidate_tokenizers_compared: <yes-or-no>
    tokens_per_word_recorded: <yes-or-no>
    byte_fallback_checked: <yes-or-no>
    context_inflation_estimated: <yes-or-no>
  baseline:
    baseline_prompt_set_created: <yes-or-no>
    base_models_tested: <yes-or-no>
    native_review_used: <yes-or-no>
  route:
    recommended_route: <rag-or-sft-or-cpt-or-dpo-or-data-work-or-stop>
    reason: <reason>
```

---

## Appendix G: Diagnosis parking lot

These are useful ideas to keep around. They do not all need to become main text.

### The missing dataset may be a missing person

Sometimes the blocker is not a corpus. It is a reviewer, teacher, keyboard author, archive contact, translator, or someone who knows which materials should not be used.

### Input is infrastructure

A language without usable input methods is not ready for scalable annotation. Keyboard work can be an NLP contribution.

### The benchmark may be the project

If no reliable evaluation exists, a small benchmark may be more valuable than a weak model.

### A script is a policy, not only a code point range

Script choices can encode region, religion, education, identity, or register. Treat them as project decisions.

### The tokenizer is a budget document

Tokenization decides how much text fits, how much inference costs, how expensive training becomes, and how likely RAG chunks are to be useful.

### Related-language competence is both a bridge and a trap

A teacher model that understands a related language may help bootstrap examples. It may also produce exactly the wrong kind of fluent error.

---

---

## Short summary

- Define the target language, variety, script, and register before model work.
- Record language identifiers, but do not let identifiers replace human scope.
- Unicode support is necessary but not sufficient.
- Check normalization, fonts, keyboards, mobile input, locale, and OCR readiness.
- Treat language labels as hypotheses, not facts.
- Use language ID and script identification as audit tools, not final authorities.
- Compare candidate tokenizers before choosing a base model.
- Tokenizer modification is advanced; diagnose first.
- Run baseline tests before fine-tuning.
- A small native-reviewed evaluation set is often more valuable than a large unreviewed corpus.
