# Data Acquisition Routes for Low-Resource Language Model Projects

A low-resource language project often begins with a practical question:

> What usable material can we actually get?

The answer is rarely “download one dataset and fine-tune.” Low-resource data may be scattered across public corpora, government pages, PDFs, religious texts, schoolbooks, newspapers, dictionaries, social media, oral recordings, community archives, subtitles, bilingual documents, field materials, or synthetic examples produced by a stronger model. Some of it may be useful. Some of it may be mislabeled, duplicated, contaminated by related languages, out of date, impossible to redistribute, or culturally inappropriate to release.

This guide focuses on **data acquisition**: how to find, inventory, sample, and prepare candidate material before deeper validation, evaluation, or training.

The central claim is:

> Data is not acquired when it is found. It is acquired when it is traceable, reviewable, rights-aware, and usable for the project’s route.

---

## What counts as data?

For low-resource language model work, “data” can mean more than a text corpus.

| Data type | Examples | Possible use |
|---|---|---|
| Monolingual text | stories, articles, books, web pages, Wikipedia, blogs | continued pretraining, language modeling, retrieval, examples |
| Parallel text | translations, subtitles, religious texts, government documents | MT, alignment, translation evaluation, bilingual prompting |
| Instruction data | prompts and responses, QA, tasks, conversations | supervised fine-tuning |
| Preference data | chosen/rejected answer pairs | DPO or preference tuning |
| Dictionaries / lexicons | word lists, glossaries, terminology banks | retrieval, terminology grounding, prompt support |
| Grammars / language manuals | morphology notes, examples, rules | prompting, synthetic generation support, analysis |
| Speech | read speech, conversation, oral histories, radio | ASR, transcription, speech-first route |
| OCR sources | scanned books, PDFs, newspapers, images | text extraction |
| Metadata | source, date, region, script, license, speaker profile | filtering, documentation, governance |
| Synthetic data | generated prompts, translations, paraphrases, conversations | augmentation, drafts for review, candidate examples |

Data acquisition should not collapse these types into one bucket. A dictionary is not a corpus. A grammar is not natural conversation. A subtitle corpus is not formal writing. A religious translation is not everyday dialogue. A synthetic translation is not native-authored text.

---

## Acquisition table

Use this table to choose a first route.

| Situation | First acquisition route | Typical output | Main risk |
|---|---|---|---|
| Public datasets may exist | dataset search | source inventory + candidate datasets | wrong language labels, license mismatch |
| Parallel text likely exists | OPUS / FLORES / NLLB-adjacent search | bilingual corpus inventory | domain skew, translationese |
| Web text exists | web corpus route | sampled monolingual corpus | contamination, boilerplate, duplicates |
| Common Crawl may contain pages | OSCAR / GlotCC / custom crawl route | filtered web corpus | noisy LID, redistribution limits |
| Printed material exists | OCR / archive route | OCR pilot + correction workflow | OCR errors, rights |
| Speakers are available but text is scarce | speech-first route | consented recordings + transcripts | consent, transcription labor |
| Dictionaries or manuals exist | retrieval / seed route | structured notes, examples, terminology | not enough natural text |
| No data exists but a teacher model partly understands language | synthetic seed route | reviewed synthetic pilot | related-language drift |
| Data is sensitive or community-held | governed access route | access policy, non-public dataset, recipe-only release | extraction without authority |

---

## Acquisition principles

### 1. Keep raw, sampled, cleaned, and released data separate

Do not overwrite raw data with cleaned data. Keep layers:

```text
raw_sources/
sampled_sources/
cleaned_text/
reviewed_text/
training_splits/
evaluation_splits/
release_package/
```

A source may be usable for diagnosis but not releasable. A sample may be reviewable but not suitable for training. A cleaned corpus may be usable internally but not redistributable.

### 2. Record provenance early

Every source should have a record.

```yaml
source_record:
  source_id: <id>
  source_name: <name>
  source_type: <web-or-pdf-or-book-or-speech-or-dictionary-or-synthetic>
  url_or_location: <url-or-archive-note>
  collector: <person-or-team>
  date_accessed: <date>
  claimed_language: <language-name>
  observed_scripts:
    - <script>
  license_or_rights: <license-or-unknown>
  redistribution_allowed: <yes-no-unknown>
  transformation_allowed: <yes-no-unknown>
  sensitive_content_risk: <low-medium-high>
  review_status: <unreviewed-sampled-reviewed-rejected>
  notes: <notes>
```

### 3. Sample before scaling

Before collecting thousands of pages or hours of audio, sample a small amount and review it.

```yaml
source_sample_audit:
  source_id: <id>
  sample_size: <number>
  target_language_ratio_estimate: <percent>
  off_language_observed:
    - <language-or-type>
  script_mismatch_observed: <yes-or-no>
  boilerplate_observed: <yes-or-no>
  duplicate_risk: <low-medium-high>
  native_review_used: <yes-or-no>
  decision: <keep-filter-reject-needs-more-sampling>
```

### 4. Separate acquisition from validation

Acquisition asks:

> Can we obtain candidate material?

Validation asks:

> Is it actually target-language-valid, natural, safe, and suitable?

Do not treat a dataset download as validation.

### 5. Do not use everything you can access

Accessible text is not automatically good training data. Some data should be excluded because it is mislabeled, low-quality, sensitive, restricted, skewed, duplicated, or not representative of the target use case.

---

## Route 1: Public dataset search

Start with public sources. Even if they do not contain enough data, they help identify names, scripts, codes, domains, and prior work.

### Search targets

| Source | What to look for |
|---|---|
| Hugging Face Datasets | datasets, dataset cards, language tags, splits |
| OPUS | parallel corpora and translated materials |
| FLORES / FLORES-200 | translation evaluation coverage |
| NLLB resources | translation models, mined data references, FLORES-200 context |
| Common Voice | speech data availability |
| FLEURS | speech benchmark coverage |
| SEACrowd-style hubs | regional dataset and benchmark collections |
| Masakhane / AfricanNLP resources | African-language NLP datasets and benchmarks |
| AmericasNLP resources | Indigenous-language shared tasks and datasets |
| language-specific GitHub repos | scripts, corpora, dictionaries, tools |
| university projects | field data, grammars, teaching materials |
| government portals | official translations, education materials |
| archive/library sites | books, newspapers, scans, PDFs |

### Dataset search sheet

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

### Public dataset warnings

| Warning | Why |
|---|---|
| Language tags may be wrong | low-resource metadata is often noisy |
| A dataset may cover a related variety | language names can be broad |
| License may not cover training or redistribution | check before release |
| Dataset cards may be incomplete | absence of documentation is a risk |
| Test data may leak into training data | small languages have high overlap risk |
| Benchmarks are not corpora | evaluation examples should not become training data |
| Parallel text may be translationese | style may not match natural target-language use |

### Hugging Face dataset cards

Hugging Face dataset cards are `README.md` files rendered on dataset pages. They help users understand dataset contents, context, responsible use, and potential biases. For low-resource language projects, dataset cards are useful not only as documentation but also as an acquisition filter: a dataset with no source, language, script, license, or collection notes should be treated cautiously.

When inspecting a dataset card, look for:

- language code and language name;
- script;
- region or variety;
- source;
- license;
- splits;
- annotation process;
- known biases;
- intended use;
- out-of-scope use;
- whether synthetic data is included.

---

## Route 2: Parallel text and translation resources

Parallel text is often easier to find than natural monolingual text because religious, government, educational, legal, subtitle, and localization materials are translated across many languages.

### OPUS

[OPUS](https://opus.nlpl.eu/) is a major collection of parallel corpora. The OPUS GitHub repository describes OPUS as an open collection of parallel corpora and derived datasets. It can be a useful first stop for identifying whether parallel data exists for a language, but OPUS data is heterogeneous: different corpora have different domains, licenses, quality, and alignment methods.

Use OPUS for:

- discovering parallel text;
- identifying language codes and names used in prior corpora;
- finding translation baselines;
- creating candidate MT or bilingual retrieval material.

Do not assume:

- that every OPUS corpus is clean;
- that the language label matches the target variety;
- that subtitle or religious translation style matches your intended use;
- that licenses are uniform.

### FLORES and NLLB

[FLORES-101](https://aclanthology.org/2022.tacl-1.30/) introduced a multilingual MT evaluation benchmark with 3001 sentences translated into 101 languages by professional translators. [NLLB](https://arxiv.org/abs/2207.04672) extended the broader context to 200-language translation work and FLORES-200 evaluation. These resources are useful for evaluation and baseline translation diagnosis, not as ordinary training text.

Use FLORES-style data for:

- checking whether a language has benchmark coverage;
- comparing MT systems;
- building baseline diagnostics;
- understanding translation evaluation constraints.

Avoid:

- training on benchmark sentences if you will evaluate on them;
- assuming benchmark domain matches local project needs;
- using MT benchmark coverage as proof of chat or generation quality.

### Parallel text source audit

```yaml
parallel_source_audit:
  source_name: <name>
  language_pair: <source-target>
  domain: <religious-government-subtitles-education-other>
  alignment_level: <document-sentence-segment-unknown>
  license: <license-or-unknown>
  script: <script>
  translation_direction_known: <yes-or-no>
  human_translation_likely: <yes-no-unknown>
  machine_translation_risk: <low-medium-high>
  style_notes: <notes>
  use_case: <mt-baseline-rag-sft-seed-eval>
```

---

## Route 3: Web corpus route

Web data is tempting because it is large. It is also risky because it is noisy, duplicated, mislabeled, dominated by boilerplate, and often skewed toward institutions with web presence.

The web route should be treated as a pipeline, not a download.

### Web corpus pipeline

```text
source discovery
  -> crawl or dataset download
  -> document extraction
  -> language ID
  -> script filtering
  -> boilerplate removal
  -> deduplication
  -> quality filtering
  -> source metadata retention
  -> sampling and native review
  -> split creation
  -> documentation
```

### OSCAR

[OSCAR](https://oscar-project.org/) is an open project providing web-based multilingual resources derived from Common Crawl. It is useful when you need raw monolingual material at scale, but OSCAR-style data should still be sampled and audited.

Use OSCAR for:

- broad monolingual web text discovery;
- pretraining-style raw text candidates;
- source comparison;
- checking whether a language appears in Common Crawl-derived datasets.

Risks:

- language identification errors;
- domain skew;
- boilerplate;
- duplicates;
- mixed scripts;
- redistribution and license complexity;
- stale or noisy pages.

### CCNet

[CCNet](https://aclanthology.org/2020.lrec-1.494/) describes a pipeline for extracting high-quality monolingual datasets from Common Crawl, including deduplication, language identification, and quality filtering. It is useful as a conceptual model for web corpus cleaning: raw Common Crawl is not the corpus; the filtering pipeline creates the candidate corpus.

### GlotCC

[GlotCC](https://arxiv.org/abs/2410.23825) is especially relevant to low-resource and minority-language work. It presents a document-level Common Crawl corpus covering more than 1000 languages and releases both corpus and pipeline components, including language identification and filters. GlotCC is useful as a broad-coverage acquisition route and as a reminder that reproducible corpus pipelines matter.

### Web source audit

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

### Web corpus red flags

| Red flag | Meaning |
|---|---|
| many pages have the same template | boilerplate dominates |
| most target words are in menus or headers | not useful natural text |
| pages are machine-translated | style may be artificial |
| script distribution is unexpected | wrong corpus or mixed source |
| high duplicate rate | crawl repetition |
| related language dominates | LID or label problem |
| only one domain appears | domain skew |
| no URL/source retained | hard to audit |
| no license information | release risk |

### Small web pilot

Before scaling, run a small pilot:

1. Collect 100–500 documents.
2. Preserve URLs and timestamps.
3. Apply language ID and script filtering.
4. Deduplicate.
5. Sample 50 documents.
6. Ask reviewers to label:
   - target language;
   - related-language contamination;
   - naturalness;
   - script correctness;
   - domain;
   - keep/reject.
7. Estimate whether scaling is worthwhile.

---

## Route 4: Custom crawl and source discovery

Sometimes public corpora miss the language, but targeted crawling finds material.

### Search terms

Use multiple names:

- English language name;
- endonym;
- alternate spellings;
- ISO code;
- script-specific search strings;
- region names;
- title words from known books;
- words from dictionaries or grammars;
- common function words;
- phrases from sample sentences;
- names of cultural institutions;
- local newspaper names;
- school or government terms.

### Custom crawl source inventory

```yaml
custom_crawl_inventory:
  target_language: <language-name>
  search_terms:
    - <term>
  candidate_domains:
    - domain: <domain>
      source_type: <news-education-government-blog-community-other>
      script: <script>
      rights_note: <note>
      crawl_allowed: <yes-no-unknown>
      priority: <high-medium-low>
```

### Custom crawl warnings

Respect site policies, robots.txt, terms of use, privacy, and community expectations. Do not crawl private, personal, restricted, or sensitive material just because it is technically accessible. Do not treat social media posts as free training data without careful consent and rights analysis.

---

## Route 5: OCR and archive route

Many low-resource languages have more printed material than digital text. OCR can convert books, PDFs, newspapers, scanned documents, images, and teaching materials into candidate text.

OCR is not just a technical step. It creates errors that can become training data if not corrected.

### OCR source types

| Source | Strength | Risk |
|---|---|---|
| schoolbooks | useful standard language | rights, domain skew |
| dictionaries | terminology | not natural prose |
| grammars | examples and rules | not broad text |
| religious texts | parallel text, coverage | domain/register skew |
| newspapers | natural domain variety | OCR noise, rights |
| government PDFs | formal language | bureaucracy style |
| storybooks | narrative text | rights, age/register |
| handwritten material | unique content | difficult OCR, privacy |
| scanned archives | historical value | old orthography, scan quality |

### OCR tools

[Tesseract](https://github.com/tesseract-ocr/tessdoc) is a widely used OCR engine with official language data for many languages and scripts. The Tesseract documentation notes that additional language training data may need to be installed manually for OCR engine experiments, and the project includes language and script training data for many languages and scripts. For low-resource languages, OCR quality may still be poor or require custom training.

[OCRmyPDF](https://ocrmypdf.readthedocs.io/en/latest/languages.html) can use Tesseract language packs and custom trained data. It is useful when the source is PDF-based and a searchable text layer is needed.

### OCR pilot sheet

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

### OCR review

Review OCR at several levels:

| Level | Check |
|---|---|
| character | missing glyphs, diacritics, confusions |
| word | split/merged words, spelling variants |
| line | broken line order |
| paragraph | layout and reading order |
| page | headers, footers, page numbers |
| document | domain, register, rights |

### OCR stop signs

Stop before scaling OCR if:

- no reviewer can correct OCR;
- the script is unsupported or badly rendered;
- page layout destroys reading order;
- the scan is too poor;
- rights are unclear;
- old orthography is mixed with modern target without labeling;
- OCR errors resemble valid words in related languages.

---

## Route 6: Speech-first route

Some languages have speakers but little text. In that case, speech may be the first viable data route.

Speech-first work can produce:

- audio recordings;
- transcriptions;
- pronunciation data;
- ASR training material;
- speech translation data;
- oral history archives;
- prompts for later text data creation.

### Common Voice

[Mozilla Common Voice](https://www.mozillafoundation.org/en/common-voice/platform-and-dataset/) is a major public multilingual speech collection effort. Its project description emphasizes open infrastructure for collecting, hosting, and releasing voice datasets. The Common Voice paper describes a massively multilingual transcribed speech corpus built through crowdsourced collection and validation.

Common Voice is useful as:

- a source of existing speech data;
- a model for community speech collection;
- a reference for validation workflows;
- a reminder that speech data requires governance, representation, and consent.

### FLEURS

[FLEURS](https://arxiv.org/abs/2205.12446) is a multilingual speech benchmark covering 102 languages, built from FLORES-101 sentences, with speech supervision per language. It supports ASR, speech language identification, speech translation, and retrieval tasks. It is useful for baseline evaluation and coverage discovery, not as a substitute for community-specific speech collection.

### MMS and multilingual speech baselines

Massively multilingual speech models such as Meta’s MMS can be useful baselines for ASR or speech recognition, but baseline success should be validated on the target community’s speech, accent, register, and recording conditions.

### Speech source sheet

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

### Speech collection warnings

| Warning | Why |
|---|---|
| consent must be explicit | voice is personal data |
| speaker metadata can be sensitive | privacy and community risk |
| transcription policy matters | orthography choices affect later text models |
| read speech differs from conversation | domain mismatch |
| accents and dialects matter | model may overfit one group |
| audio quality affects ASR | noisy data is not always useful |
| validation is labor | transcriptions need review |
| release may be unsafe | oral histories or sacred content may be restricted |

---

## Route 7: Dictionaries, grammars, and language manuals

Dictionaries and grammars are often available before large corpora. They are valuable, but they are not the same as natural language data.

### Use them for

| Material | Good use |
|---|---|
| dictionary | terminology grounding, lexical lookup, examples |
| bilingual lexicon | translation candidates, retrieval |
| grammar | morphology, sentence patterns, diagnostic prompts |
| teaching manual | controlled examples, orthography notes |
| phrasebook | basic conversational seed examples |
| terminology list | domain-specific RAG |

### Avoid overusing them for

| Misuse | Risk |
|---|---|
| training as if natural text | unnatural style |
| evaluation derived from same manual | inflated performance |
| synthetic generation without review | systematic errors |
| assuming dictionary coverage means language competence | lexical lookup is not fluency |

### Structured lexicon sheet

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

## Route 8: Synthetic seed data

Synthetic data can help when native-authored data is scarce, but it should be generated in small batches and audited before scaling.

Synthetic data is most useful when it is treated as **candidate material for review**, not as ground truth.

### Good synthetic seed uses

| Use | Description |
|---|---|
| prompt expansion | turn reviewed prompts into variants |
| translation drafts | create draft translations for correction |
| paraphrase candidates | generate alternatives for native review |
| near-language contrast | produce likely confusions for reviewers to identify |
| conversation skeletons | create structure, then rewrite/review |
| preference candidates | generate multiple answers for DPO review |
| terminology contexts | place lexicon entries into sentence contexts |

### Synthetic seed workflow

```text
reviewed seed examples
  -> prompt design
  -> small generation batch
  -> native/bilingual audit
  -> error taxonomy
  -> prompt revision
  -> second batch
  -> scale only if review passes
```

### Synthetic data sheet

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
  rejected: <number>
  common_errors:
    - <error>
  related_language_drift: <yes-or-no>
  safe_to_scale: <yes-or-no>
  eval_independence_checked: <yes-or-no>
```

### Synthetic stop signs

Stop before scaling if:

- the teacher drifts into a related language;
- script is inconsistent;
- reviewers cannot explain why outputs are wrong;
- accepted rate is low;
- errors repeat across examples;
- examples are stylistically uniform;
- the same model generated training and evaluation data;
- no native reviewer is available.

---

## Route 9: Community and governed data route

Some materials require community decision-making before use. This is especially important for Indigenous, endangered, sacred, oral, or community-held materials, but the principle is broader: not all language data should become open training data.

### Governed access options

| Release mode | Use when |
|---|---|
| public dataset | rights clear, low sensitivity, community accepts release |
| gated dataset | access should be reviewed |
| recipe-only release | raw text cannot be redistributed |
| private evaluation set | examples should not be public |
| internal corpus only | training use permitted but redistribution not permitted |
| no training use | material should be preserved but not used for ML |

### Authority questions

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

### Governance warning

Do not treat “low-resource” as permission to extract. The fact that a language is underrepresented in technology increases the need for care; it does not reduce it.

---

## Source inventory template

Use this early, before cleaning or training.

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
      language_label: <label>
      script: <script>
      license_or_rights: <license-or-unknown>
      sensitivity: <low-medium-high>
      review_status: <unreviewed-sampled-reviewed-rejected>
      intended_use:
        - <pretraining-or-sft-or-rag-or-eval-or-diagnosis>
      decision: <keep-filter-reject-hold>
```

---

## Acquisition route decision tree

```text
Does a public dataset exist?
  Yes -> inspect card, license, language/script, sample quality.
  No  -> search alternate names, scripts, endonyms, region-specific terms.

Is there parallel text?
  Yes -> audit domain, license, alignment, translation style.
  No  -> look for monolingual, OCR, speech, lexicon, or synthetic seed routes.

Is there web text?
  Yes -> run LID, script filtering, dedup, boilerplate removal, native sample review.
  No  -> look for archives, PDFs, books, community materials, speech.

Is there printed material?
  Yes -> OCR pilot with correction estimate.
  No  -> look for speech, dictionaries, grammars, field materials.

Are speakers available?
  Yes -> consider speech collection, elicitation, review, correction.
  No  -> restrict claims; avoid quality claims without review.

Are rights or authority unclear?
  Yes -> do not release raw data; resolve governance or release recipe only.
  No  -> document license and release conditions.
```

---

## Data split planning during acquisition

Do not wait until after cleaning to think about splits. In low-resource projects, accidental overlap is easy.

Create split intentions early.

| Split | Purpose | Keep separate from |
|---|---|---|
| raw pool | source preservation | all derived splits |
| cleaning sample | inspect source quality | evaluation |
| training | model adaptation | evaluation |
| validation | training monitoring | test |
| native micro-eval | trusted quality check | training and prompt iteration |
| preference set | DPO or ranking | final evaluation |
| release sample | documentation examples | sensitive/private data |

### Split planning sheet

```yaml
split_plan:
  raw_sources_preserved: <yes-or-no>
  train_split_created: <yes-or-no>
  validation_split_created: <yes-or-no>
  native_eval_split_created: <yes-or-no>
  preference_split_created: <yes-or-no>
  eval_examples_seen_during_prompting: <yes-or-no>
  contamination_check_needed: <yes-or-no>
```

---

## Minimum viable acquisition package

A first usable acquisition package does not need to be large. It should be inspectable.

```yaml
minimum_viable_acquisition_package:
  source_inventory: <yes-or-no>
  3_to_5_candidate_sources: <yes-or-no>
  50_to_200_sampled_examples: <yes-or-no>
  language_id_or_manual_audit: <yes-or-no>
  script_distribution_note: <yes-or-no>
  license_or_rights_note: <yes-or-no>
  native_review_sample: <yes-or-no>
  recommended_next_route: <data-cleaning-or-rag-or-ocr-or-speech-or-sft-or-stop>
```

---

## Acquisition quality levels

| Level | Description | Use |
|---|---|---|
| Level 0 | source found but not inspected | bookmark only |
| Level 1 | metadata and rights recorded | candidate source |
| Level 2 | small sample reviewed | diagnosis |
| Level 3 | filtered and deduplicated | possible training/RAG input |
| Level 4 | native-reviewed subset | evaluation or high-quality examples |
| Level 5 | documented and releasable | public dataset or recipe |

Do not call Level 0 or Level 1 material a dataset.

---

## Common acquisition mistakes

| Mistake | Why it hurts |
|---|---|
| downloading first, documenting later | provenance is lost |
| treating all public text as reusable | rights may not allow training or release |
| ignoring scripts | model learns uncontrolled script mixing |
| using benchmark data as training | evaluation becomes invalid |
| trusting language tags | mislabeled low-resource data is common |
| scaling web crawl before sampling | noise becomes expensive |
| using OCR without correction | OCR errors become language patterns |
| using speech without consent | privacy and governance risk |
| using synthetic data as ground truth | model learns teacher errors |
| mixing domains silently | model style becomes unpredictable |
| releasing raw data without source notes | reuse becomes unsafe |

---

## Worked acquisition patterns

### Pattern A: public dataset exists but is poorly documented

```yaml
pattern:
  situation: public dataset exists
  issue: weak documentation
  action:
    - inspect sample manually
    - record language/script/variety
    - check license
    - check train/test split
    - run related-language audit
  likely_use:
    - diagnosis
    - maybe training after review
```

### Pattern B: web data exists but language ID is unreliable

```yaml
pattern:
  situation: Common Crawl or web pages contain target text
  issue: LID and related-language contamination
  action:
    - sample documents
    - apply LID and script filters
    - manually review target ratio
    - build source whitelist
    - deduplicate
  likely_use:
    - monolingual corpus
    - CPT candidate
    - RAG corpus
```

### Pattern C: printed books exist but no digital text

```yaml
pattern:
  situation: books/PDFs/scans exist
  issue: OCR and rights
  action:
    - select 5-10 pages
    - run OCR pilot
    - estimate correction cost
    - verify rights
    - create correction workflow
  likely_use:
    - clean text corpus
    - reading comprehension examples
    - RAG documents
```

### Pattern D: speakers exist but text does not

```yaml
pattern:
  situation: oral language or speech-first community
  issue: no written corpus
  action:
    - define consent
    - define transcription policy
    - collect small speech pilot
    - validate transcripts
    - decide whether ASR or text route comes first
  likely_use:
    - ASR
    - transcription corpus
    - language documentation support
```

### Pattern E: only dictionaries and grammars exist

```yaml
pattern:
  situation: lexical and grammar resources exist
  issue: no natural corpus
  action:
    - structure lexicon
    - extract example sentences
    - use retrieval for terminology
    - generate small synthetic examples for review
  likely_use:
    - RAG
    - prompting
    - synthetic seed
    - diagnostic evaluation
```

---

## Practical triage: classify sources before cleaning

A source can be valuable even when it is not directly trainable. Classification should happen before heavy cleaning.

| Source status | Meaning | Safe next step |
|---|---|---|
| Found | source exists but is not inspected | bookmark and record metadata |
| Candidate | metadata and access route are known | sample 20–100 items |
| Diagnosed | sample reviewed for language/script/rights | decide keep/filter/reject |
| Cleanable | errors are understood and repairable | build a cleaning workflow |
| Reviewable | speakers can inspect and correct it | run native review sample |
| Trainable | quality, rights, and split policy are acceptable | use for training route |
| Evaluable | independent, reviewed, and protected from leakage | use as held-out eval |
| Releasable | documentation and rights support sharing | include in release package |

The useful question is not “is this data good?” but:

> Good for what, under what conditions, with what risks recorded?

A dictionary may be excellent for RAG but poor for SFT. A public benchmark may be excellent for evaluation but should not become training data. A noisy web crawl may be useful for language ID experiments but unsafe for training. A sensitive oral archive may be useful only under private or governed access.

---

## Source-card-first acquisition

Before cleaning a source, write a small source card. This prevents provenance loss.

```yaml
source_card:
  source_id: <id>
  source_title: <title>
  source_family: <opus-oscar-glotcc-custom-web-ocr-speech-lexicon-synthetic-community>
  acquisition_date: <date>
  acquisition_method: <download-crawl-scan-record-generate-manual>
  claimed_language: <language-name-or-code>
  observed_language: <language-name-or-unknown>
  target_match: <strong-partial-weak-unknown>
  scripts_observed:
    - <script>
  domain: <news-religious-education-government-social-literary-conversational-other>
  time_period: <modern-historical-mixed-unknown>
  license_or_terms: <license-terms-or-unknown>
  redistribution_status: <allowed-disallowed-unclear>
  training_use_status: <allowed-disallowed-unclear>
  sensitivity: <low-medium-high-unknown>
  native_review_status: <none-sampled-reviewed>
  recommended_use:
    - <diagnosis-rag-cpt-sft-eval-do-not-use>
  notes: <notes>
```

This card can be short. The important point is to record what is known before the source is transformed.

---

## Parallel corpus diagnostics

Parallel corpora are attractive because they provide aligned bilingual material. They can also be misleading.

### What to check

| Check | Why |
|---|---|
| translation direction | target side may be translationese |
| alignment quality | sentence pairs can be wrong or shifted |
| domain | subtitles, Bible, law, software, and news have different styles |
| source language dominance | translations may mirror source syntax |
| script consistency | target side may mix scripts or romanization |
| license per subcorpus | OPUS-style collections combine many sources |
| duplicate translations | same sentence may appear across corpora |
| benchmark overlap | common sentences may leak into evaluation |

### Parallel corpus diagnostic sheet

```yaml
parallel_corpus_diagnostic:
  corpus_name: <name>
  source_language: <language>
  target_language: <language>
  target_script: <script>
  alignment_unit: <sentence-document-segment-unknown>
  domain: <domain>
  sample_pairs_reviewed: <number>
  alignment_errors_observed: <yes-or-no>
  translationese_risk: <low-medium-high>
  target_language_ratio_estimate: <percent>
  license_reviewed: <yes-or-no>
  benchmark_overlap_risk: <low-medium-high>
  recommended_use: <mt-baseline-rag-seed-sft-do-not-use>
```

### Parallel corpus warning

Parallel text is not automatically instruction data. It is not automatically natural monolingual text. It is a source that may be useful for translation baselines, terminology, bilingual retrieval, seed examples, and contrastive evaluation.

---

## Web corpus route: from crawl to candidate corpus

Raw web data is not a dataset. It is a source pool.

A robust low-resource web corpus route usually needs several filters, and every filter can introduce bias.

### Filtering layers

| Filter | What it removes | What it can accidentally remove |
|---|---|---|
| language ID | off-language text | code-switching, short valid text, related varieties |
| script filter | wrong-script documents | legitimate romanization or multi-script use |
| boilerplate filter | menus, cookies, templates | formulaic but valid text |
| deduplication | repeated pages | common phrases, proverbs, liturgical repetition |
| quality filter | garbage or spam | nonstandard orthography, oral-like writing |
| length filter | too-short/too-long items | poetry, dictionary entries, short posts |
| domain filter | unwanted websites | minority community pages hosted on unusual domains |
| safety/sensitivity filter | unsafe content | documentation of harmful history or sensitive terms |

Do not treat filtered-out text as automatically bad. Some filters should create review buckets rather than deletion.

### Review buckets

```yaml
web_review_buckets:
  keep:
    description: <likely target-language usable text>
  inspect:
    description: <uncertain language/script/domain>
  related_language:
    description: <likely related-language contamination>
  boilerplate:
    description: <template/navigation/legal text>
  sensitive:
    description: <requires governance review>
  reject:
    description: <clearly unusable>
```

### Web corpus sample review form

```yaml
web_document_review:
  document_id: <id>
  url: <url-if-retained>
  claimed_language: <language>
  predicted_language: <language>
  reviewer_language_label: <language>
  script: <script>
  domain: <domain>
  natural_text_ratio: <low-medium-high>
  boilerplate_ratio: <low-medium-high>
  related_language_contamination: <none-some-heavy>
  sensitive_content: <yes-no-unknown>
  decision: <keep-filter-reject-governance-review>
  notes: <notes>
```

### Common Crawl and minority-language caution

Common Crawl-derived resources are powerful because they scale. They are risky because web presence is uneven. A minority language with little independent web infrastructure may appear mainly through government pages, religious translation, language learning material, tourism pages, machine-translated content, social media snippets, or pages embedded in a dominant language.

A good web corpus note should state:

- which crawl or corpus was used;
- which language ID model was used;
- whether script filtering was used;
- whether document URLs or source domains were retained;
- how much data was sampled by reviewers;
- what domains dominate;
- whether related-language contamination was observed;
- what material was excluded and why.

---

## GlotCC / OSCAR / custom crawl: how to choose

| Route | Use when | Strength | Caution |
|---|---|---|---|
| OSCAR | you want an existing Common Crawl-derived multilingual corpus | broad availability, language-filtered releases | still needs audit; older releases may be noisy |
| GlotCC | you want broad minority-language coverage and reproducible pipeline | document-level corpus, >1000 languages, open pipeline | still needs language/script/domain review |
| Custom crawl | known websites or community sources exist | targeted collection | requires crawl policy, rights, source audit |
| Manual collection | web automation is inappropriate or small-scale | high provenance | labor-intensive |
| Recipe-only source list | raw data cannot be redistributed | safer release route | users must rebuild corpus |

Use existing corpora for discovery and baselines. Use custom source inventory when you need trust, provenance, or a release-quality dataset.

---

## OCR route: ground truth before scale

OCR should start with a pilot, not a mass conversion.

### OCR pilot workflow

```text
select 5-20 representative pages
  -> record source and rights
  -> choose OCR engine/language pack/script model
  -> run OCR
  -> manually correct a small ground-truth sample
  -> estimate character/word/layout errors
  -> decide whether scaling is worth it
```

### OCR error log

```yaml
ocr_error_log:
  source_id: <id>
  page_id: <id>
  script: <script>
  ocr_engine: <engine>
  language_pack: <language-pack>
  errors:
    - type: <character-confusion-or-diacritic-loss-or-word-split-or-layout-order>
      example_raw: <ocr-output>
      example_corrected: <corrected-text>
      severity: <minor-major-critical>
  correction_time_minutes_per_page: <number>
  decision: <scale-with-correction-train-custom-ocr-manual-only-reject>
```

### OCR quality thresholds

| OCR result | Likely decision |
|---|---|
| minor character errors, layout preserved | scale with spot checks |
| repeated diacritic errors | build correction rules and reviewer pass |
| broken word segmentation | correct before tokenizer/training use |
| wrong script recognition | try script-level model or custom OCR route |
| layout unreadable | manual transcription or reject |
| rights unclear | do not release raw OCR text |

OCR errors can become pseudo-orthography. If a model is trained on systematic OCR mistakes, it may learn those mistakes as spelling.

---

## Speech-first acquisition: text may be downstream

Some languages are more available as speech than as digital text. The acquisition route may be:

```text
consent
  -> recording
  -> transcription policy
  -> transcript validation
  -> ASR baseline
  -> text corpus / speech corpus / evaluation set
```

### Speech collection protocol

```yaml
speech_collection_protocol:
  language: <language-name>
  variety: <variety>
  recording_type: <read-speech-conversation-elicitation-oral-history-radio>
  consent_form_used: <yes-or-no>
  consent_allows_training: <yes-no-unknown>
  consent_allows_public_release: <yes-no-unknown>
  speaker_metadata_collected: <yes-or-no>
  metadata_sensitivity: <low-medium-high>
  transcription_policy: <orthographic-phonetic-normalized-mixed>
  reviewer_validation: <yes-or-no>
  release_mode: <public-gated-private-recipe-only>
```

### Transcription policy choices

| Policy | Use when | Risk |
|---|---|---|
| orthographic | a writing standard exists | may hide pronunciation variation |
| phonetic | sound detail matters | harder for general text models |
| normalized | target is standard text | may erase dialect variation |
| source-faithful | documentation goal | less consistent for training |
| dual transcription | both speech and text goals matter | labor-intensive |

### Speech source warning

Voice is personal data. Speaker metadata, regional accent, recordings of elders, oral history, and sacred or restricted speech require stronger consent and governance than ordinary public text.

---

## Synthetic data acquisition: lineage matters

Synthetic data is often part of acquisition because no natural corpus is large enough. Treat every generated example as derived material with lineage.

### Synthetic lineage sheet

```yaml
synthetic_lineage:
  synthetic_id: <id>
  teacher_model: <model-name>
  teacher_model_version: <version-or-date>
  prompt_template_id: <id>
  seed_material:
    - <dictionary-or-manual-or-reviewed-example-or-parallel-text>
  generation_date: <date>
  decoding_settings:
    temperature: <value>
    top_p: <value>
  target_language: <language-name>
  script: <script>
  reviewer_status: <unreviewed-reviewed-corrected-rejected>
  accepted_for: <none-training-preference-eval-candidate>
  notes: <notes>
```

### Synthetic acquisition routes

| Route | Example | Review need |
|---|---|---|
| seed prompt expansion | 50 native prompts → 500 variants | high |
| translation draft | English task → target language draft | high |
| dictionary-to-sentence | lexicon entries in context | high |
| grammar-guided generation | morphology examples | expert review |
| near-language negatives | confusing related-language examples | native/bilingual review |
| preference candidates | multiple model answers | side-by-side review |

### Synthetic acquisition rule

Do not scale synthetic data until you have reviewed a small batch and written down recurring error types.

---

## Recipe-only release route

Sometimes the best release is not the raw data.

Use a recipe-only release when:

- raw text cannot be redistributed;
- licenses differ across sources;
- community permission allows internal use but not public sharing;
- source URLs can be shared but extracted text cannot;
- the dataset includes sensitive or governed material;
- the project wants reproducibility without republishing content.

### Recipe-only template

```yaml
recipe_only_release:
  release_name: <name>
  raw_data_redistributed: <no>
  reason_raw_data_not_released:
    - <copyright-or-community-governance-or-sensitive-content-or-terms>
  source_list_released: <yes-or-no>
  collection_script_released: <yes-or-no>
  filtering_script_released: <yes-or-no>
  metadata_schema_released: <yes-or-no>
  sample_records_released: <yes-or-no>
  reproducibility_limitations:
    - <limitation>
```

Recipe-only is not a failure. It can be the safest way to document a corpus pipeline.

---

## Dataset cards during acquisition

Dataset cards are usually associated with release, but the questions are useful during acquisition:

- What is in the dataset?
- Where did it come from?
- Who created it?
- What languages, scripts, and varieties are represented?
- What should it be used for?
- What should it not be used for?
- What biases or gaps are known?
- What rights or permissions apply?

A draft dataset card can be used as a data-acquisition notebook.

### Acquisition-stage dataset card stub

```yaml
acquisition_dataset_card_stub:
  dataset_working_name: <name>
  status: <raw-candidate-cleaned-reviewed-release-ready>
  language_scope: <summary>
  source_summary: <summary>
  known_gaps:
    - <gap>
  known_biases:
    - <bias>
  known_rights_issues:
    - <issue>
  validation_done_so_far:
    - <step>
  not_ready_for:
    - <training-or-release-or-eval>
  next_audit_step: <step>
```

---

## Acquisition experiments worth running

These are small experiments, not full projects.

| Experiment | Goal | Output |
|---|---|---|
| 100-document web audit | estimate target-language ratio | keep/filter/reject proportions |
| 10-page OCR pilot | estimate OCR feasibility | error log and correction cost |
| 30-pair parallel audit | estimate alignment and translationese | parallel diagnostic sheet |
| 25-example synthetic pilot | find teacher-model failure modes | synthetic audit sheet |
| 20-minute speech pilot | estimate transcription complexity | transcription policy note |
| 5-source rights audit | choose release mode | public/gated/private/recipe-only decision |
| 50-example native eval seed | protect evaluation early | held-out micro-eval draft |

The point is to reduce uncertainty before scaling.

---

## Public source shelf

### Dataset discovery and documentation

- [Hugging Face Datasets documentation](https://huggingface.co/docs/datasets/index)
- [Hugging Face Dataset Cards](https://huggingface.co/docs/hub/datasets-cards)
- [Dataset repository structure](https://huggingface.co/docs/datasets/repository_structure)

### Parallel text and MT resources

- [OPUS](https://opus.nlpl.eu/)
- [Helsinki-NLP OPUS GitHub](https://github.com/Helsinki-NLP/OPUS)
- [FLORES-101 paper](https://aclanthology.org/2022.tacl-1.30/)
- [FLORES-200 README](https://github.com/facebookresearch/flores/blob/main/flores200/README.md)
- [No Language Left Behind paper](https://arxiv.org/abs/2207.04672)
- [NLLB project page](https://ai.meta.com/research/no-language-left-behind/)

### Web corpora and Common Crawl pipelines

- [OSCAR project](https://oscar-project.org/)
- [OSCAR documentation](https://oscar-project.github.io/documentation/)
- [CCNet paper](https://aclanthology.org/2020.lrec-1.494/)
- [GlotCC paper](https://arxiv.org/abs/2410.23825)
- [GlotCC GitHub](https://github.com/cisnlp/GlotCC)
- [GlotLID paper](https://arxiv.org/abs/2310.16248)

### Speech routes

- [Mozilla Common Voice](https://www.mozillafoundation.org/en/common-voice/platform-and-dataset/)
- [Common Voice paper](https://arxiv.org/abs/1912.06670)
- [FLEURS paper](https://arxiv.org/abs/2205.12446)
- [Meta MMS paper](https://arxiv.org/abs/2305.13516)

### OCR routes

- [Tesseract OCR documentation](https://github.com/tesseract-ocr/tessdoc)
- [Tesseract installation and language data notes](https://tesseract-ocr.github.io/tessdoc/Installation.html)
- [OCRmyPDF language packs](https://ocrmypdf.readthedocs.io/en/latest/languages.html)

### Regional hubs and examples

- [SEACrowd EMNLP paper](https://aclanthology.org/2024.emnlp-main.296/)
- [SEACrowd GitHub](https://github.com/SEACrowd)

---

## Recent acquisition tools, posts, and model cards worth tracking

Data acquisition changes as OCR, synthetic-data, and document-understanding tools improve. Recent tools can make a previously impossible source route feasible, but they do not remove the need for source audit, rights review, and native validation.

### OCR and document understanding posts

Open OCR model comparisons and VLM-OCR pipeline writeups are useful when a language’s best materials are in PDFs, scanned books, newspapers, forms, or teaching documents.

Use them to ask:

- Which languages/scripts does the model card actually claim?
- Does the model handle layout, tables, charts, math, or handwriting?
- Is the license compatible with the project?
- Can the output be corrected by reviewers?
- Does the OCR error pattern create pseudo-orthography?
- Is it cheaper to correct OCR than to collect new text?

```yaml
ocr_fresh_tool_check:
  source_title: <title>
  model_or_pipeline: <name>
  claimed_languages_or_scripts:
    - <language-or-script>
  license: <license-or-unknown>
  layout_features:
    - <tables-or-figures-or-math-or-handwriting>
  pages_tested: <number>
  target_script_accuracy_notes: <notes>
  reviewer_correction_cost: <low-medium-high>
  decision: <pilot-scale-reject>
```

### Synthetic dataset tools

Synthetic dataset tools can quickly produce candidate examples. For low-resource languages, treat that as a draft-generation accelerator, not as quality assurance.

```yaml
synthetic_tool_acquisition_check:
  tool_or_workflow: <name>
  teacher_model: <model-or-unknown>
  seed_examples_used: <yes-or-no>
  target_language_prompting: <target-language-bridge-language-bilingual>
  generated_count: <number>
  reviewed_count: <number>
  accepted_count: <number>
  rejected_count: <number>
  common_rejection_reasons:
    - <reason>
  safe_to_scale: <yes-or-no>
  final_eval_independent: <yes-or-no>
```

### New acquisition source rule

> A new tool changes what can be tried. It does not change what must be validated.

## Acquisition shelves from HF datasets, OCR/VLM posts, and synthetic-data tools

Low-resource data acquisition should be wider than “find a dataset.” In many projects, the usable path is a mixture of web corpora, old PDFs, dictionary material, bilingual examples, speech archives, community-generated prompts, and carefully reviewed synthetic candidates. Recent Hugging Face posts and dataset cards are useful because they expose these routes in public, inspectable artifacts.

### Acquisition shelves to search before training

| Shelf | Example sources | Use it for | Main risk |
|---|---|---|---|
| Curated web corpora | [HPLT 2.0 cleaned](https://huggingface.co/datasets/HPLT/HPLT2.0_cleaned), [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX), [OSCAR](https://huggingface.co/datasets/oscar-corpus/OSCAR-2301) | Raw text discovery, pretraining/corpus awareness, language coverage clues | LID errors, dedup gaps, domain skew, license ambiguity |
| Parallel text | [Welsh-English translation dataset](https://huggingface.co/blog/GeorgeDrayson/welsh-english-translation), OPUS/Tatoeba-style resources | MT baselines, bilingual eval, glossary extraction | Translationese, misalignment, stale domains |
| Speech | [OpenSLR mirror](https://huggingface.co/datasets/openslr/openslr), [Common Voice](https://commonvoice.mozilla.org/) | ASR, speech-first language work, pronunciation variation | Speaker consent, transcription norms, domain mismatch |
| OCR/documents | [OCR open models](https://huggingface.co/blog/ocr-open-models), [VLM-OCR recipes](https://huggingface.co/blog/florentgbelidji/vlm-ocr-recipes-gpu-infra) | Printed books, newspapers, PDFs, forms, historical material | Layout loss, hallucinated text, script confusion |
| Synthetic candidates | [Synthetic Data Generator](https://huggingface.co/blog/synthetic-data-generator), [SmolLM synthetic data fine-tuning](https://huggingface.co/blog/davidberenstein1957/fine-tune-a-smollm-on-synthetic-data-of-llm) | Draft prompts, format expansion, candidate task data | Teacher-model drift, false fluency, English bridge artifacts |
| Model-card examples | SmolLM, Aya, mmBERT, Unsloth uploads | Prompt format, license, route ideas | Example is not a data license |

### OCR is an acquisition route, not only a preprocessing step

Treat OCR as a data source with its own validation burden. A strong OCR route has four independent checks:

1. **Image quality check**: scans, photos, skew, compression, font, paper bleed.
2. **Script check**: target script, mixed script, digits, punctuation, diacritics, old orthography.
3. **Layout check**: columns, tables, footnotes, marginalia, page numbers, headers.
4. **Semantic check**: whether extracted text preserves meaning and reading order.

Recent VLM-OCR material is useful because it makes document extraction part of the open-model workflow. But a VLM that reads invoices or contracts well may still fail on local newspapers, religious texts, schoolbooks, folk material, or multi-script language archives.

### OCR pilot worksheet

```yaml
ocr_acquisition_pilot:
  source_name: "<collection-or-book>"
  rights_status: "<public-domain-permission-needed-unknown>"
  document_type: "<book-newspaper-form-handwritten-mixed>"
  language_and_script: "<language-script>"
  sample_pages:
    total: 10
    easy_pages: "<ids>"
    hard_pages: "<ids>"
  tools_tested:
    - tool_or_model: "<ocr-or-vlm-model>"
      link: "<url>"
      layout_preserved: "<low-medium-high>"
      script_accuracy: "<low-medium-high>"
      hallucinated_text_observed: "<yes-no-unknown>"
      correction_minutes_per_page: "<number>"
      reviewer: "<role-not-name>"
  decision:
    scale_up: "<yes-no-pilot-more>"
    reason: "<why>"
    release_mode: "<raw-text-only-images-too-recipe-only-no-release>"
```

### Synthetic data as acquisition support

Synthetic tools can help convert a tiny seed set into draft tasks, paraphrase candidates, translation candidates, or structured examples. They should not be treated as independent evidence that the language data is correct.

Good uses:

- draft intent lists for native review;
- generate multiple prompt phrasings from validated seed examples;
- create negative examples for classification after human checking;
- produce format-complete SFT JSON from human-written answers;
- simulate edge cases for reviewer discussion.

Bad uses:

- replacing native speakers;
- generating “ground truth” for a language the teacher model barely knows;
- translating through English without marking that route;
- creating evaluation sets from the same teacher used for training;
- assuming script normalization is harmless.

### Dataset-card reading prompts

Before using an HF dataset for a low-resource project, answer:

- Who collected it?
- Who cleaned it?
- What language ID method was used?
- Are scripts, dialects, domains, and dates visible?
- Is the license usable for training, evaluation, or redistribution?
- Are there known duplicates or benchmark contamination risks?
- Does the dataset card describe limitations, or only market the dataset?
- Can a native reviewer inspect a small stratified sample before scaling?

### New-source acquisition card

```yaml
new_acquisition_source_card:
  source_title: "<title>"
  url: "<url>"
  source_type: "<dataset-blog-model-card-paper-space-tool>"
  acquisition_route: "<web-corpus-parallel-speech-ocr-synthetic-lexicon-community>"
  target_language_relevance: "<direct-related-analogous-weak>"
  license_or_terms: "<summary>"
  provenance_visible: "<yes-no-partial>"
  native_review_needed_before_use: true
  likely_use:
    - "<training-candidate>"
    - "<evaluation-candidate>"
    - "<case-study-only>"
    - "<tooling-reference>"
  blockers:
    - "<rights>"
    - "<quality>"
    - "<script>"
    - "<domain>"
    - "<review-capacity>"
  next_action: "<sample-audit-license-check-contact-author-reject>"
```

### Acquisition rule of thumb

If the material is important enough to train on, it is important enough to sample-audit. If it is not safe or legal to redistribute, it may still support a recipe-only release, a private evaluation set, or a community-controlled workflow. Do not force all useful material into a public raw-data release.

## Acquisition cookbook for realistic low-resource pipelines

Data acquisition is often the largest part of the project. A fine-tuning guide should make acquisition feel operational: what to search, how to sample, how to reject, when to ask the community, and when to stop.

### Route 1: public dataset harvest

Use when the target language has visible HF datasets, OPUS/Tatoeba resources, Common Voice entries, OpenSLR speech, HPLT/CulturaX/OSCAR-style web corpora, or community datasets.

Workflow:

1. Search by language name, ISO code, alternate names, script name, region, and related-language names.
2. Record every dataset card before downloading.
3. Check license and intended use.
4. Pull a tiny sample.
5. Run LID and script distribution checks.
6. Ask a reviewer to inspect a stratified sample.
7. Separate “usable for training,” “usable for evaluation,” “usable for case context,” and “not usable.”

Reject quickly if:

- provenance is invisible;
- license is missing and the data is not clearly safe;
- language ID is obviously wrong;
- the dataset is mostly boilerplate or duplicated;
- the script/variety is not the project target;
- the card makes broad claims but lacks limitations.

### Route 2: web corpus with heavy filtering

Use when there is no curated dataset but there are websites, PDFs, local news, blogs, government pages, school materials, or religious/cultural archives.

Workflow:

1. Build a source inventory first.
2. Separate high-trust domains from noisy search results.
3. Crawl small, not huge.
4. Preserve URL, date, and crawl settings.
5. Run language/script filters.
6. Deduplicate aggressively.
7. Sample by domain.
8. Review before scaling.

Useful sources and references:

- [HPLT 2.0 cleaned](https://huggingface.co/datasets/HPLT/HPLT2.0_cleaned)
- [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX)
- [OSCAR-2301](https://huggingface.co/datasets/oscar-corpus/OSCAR-2301)
- [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

### Route 3: OCR-first acquisition

Use when the best language material is in scanned books, magazines, newspapers, pamphlets, PDFs, forms, classroom material, dictionaries, or images.

Workflow:

1. Rights check before extraction.
2. Select representative page samples.
3. Test at least two OCR/VLM routes if possible.
4. Measure correction time per page.
5. Decide whether the route is worth scaling.
6. Store raw image reference, extracted text, corrected text, reviewer notes, and release mode separately.

Useful references:

- [Supercharge your OCR Pipelines with Open Models](https://huggingface.co/blog/ocr-open-models)
- [VLM-OCR Recipes on GPU Infrastructure](https://huggingface.co/blog/florentgbelidji/vlm-ocr-recipes-gpu-infra)
- [Falcon Perception](https://huggingface.co/blog/tiiuae/falcon-perception)
- [SmolVLM](https://huggingface.co/blog/smolvlm)
- [SmolVLM model docs](https://huggingface.co/docs/transformers/en/model_doc/smolvlm)

### Route 4: speech-first acquisition

Use when the language has oral vitality but weak digital text presence.

Workflow:

1. Check existing speech datasets.
2. Define consent and release mode.
3. Decide orthography/transcription policy.
4. Collect short, domain-diverse recordings.
5. Transcribe with community rules.
6. Build ASR baseline or use speech to create text seed data.
7. Avoid treating speech transcripts as generic written style.

Useful references:

- [Common Voice](https://commonvoice.mozilla.org/)
- [Common Voice datasets](https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0)
- [OpenSLR mirror](https://huggingface.co/datasets/openslr/openslr)
- [Fine-tune Whisper for multilingual ASR](https://huggingface.co/blog/fine-tune-whisper)

### Route 5: parallel-data curation

Use when translation, bilingual assistance, cross-lingual retrieval, or glossary support matters.

Workflow:

1. Identify trusted source languages.
2. Gather aligned sources only where rights allow.
3. Use alignment heuristics.
4. Filter by length ratio, script, LID, punctuation, and duplicates.
5. Manually review hard cases.
6. Keep domain labels.
7. Build a small bilingual evaluation set before training.

Useful references:

- [Welsh-English translation dataset](https://huggingface.co/blog/GeorgeDrayson/welsh-english-translation)
- [Tatoeba MT dataset](https://huggingface.co/datasets/Helsinki-NLP/tatoeba_mt)
- [OPUS](https://opus.nlpl.eu/)

### Route 6: synthetic candidate generation

Use when you need task-format coverage, paraphrases, negative examples, or prompt diversity and have native review capacity.

Workflow:

1. Start from human-written seed examples.
2. Generate candidates, not truth.
3. Mark teacher model, prompt, date, language route, and script route.
4. Review a sample before scaling.
5. Keep synthetic data out of independent evaluation unless explicitly designed as silver labels.
6. Track related-language drift and English bridge artifacts.

Useful references:

- [Synthetic Data Generator](https://huggingface.co/blog/synthetic-data-generator)
- [Fine-tune a SmolLM on synthetic data](https://huggingface.co/blog/davidberenstein1957/fine-tune-a-smollm-on-synthetic-data-of-llm)
- [Aya Expanse deep dive](https://huggingface.co/blog/aya-expanse)
- [Open-R1](https://huggingface.co/blog/open-r1)

### Route 7: community collection

Use when public data is weak and the language community can participate.

Workflow:

1. Define the benefit and risk to the community.
2. Use consent language the community can understand.
3. Collect small but high-quality examples.
4. Pay or credit contributors when appropriate.
5. Separate public, gated, private, and no-release materials.
6. Build reviewer roles and disagreement handling.

### Acquisition route decision table

| Current bottleneck | Best next acquisition route | Why |
|---|---|---|
| No digital text | OCR, speech, community collection | Dataset search alone will stall |
| Some web text, unknown quality | Source inventory + sample audit | Scaling noise is expensive |
| Strong oral use, weak writing | Speech-first | Text-only route may misrepresent language |
| Multi-script language | Script-balanced inventory | Data collection can silently erase a script |
| Translation task | Parallel-data curation | Raw monolingual text is not enough |
| Instruction model | Human seed + reviewed synthetic candidates | Format coverage matters |
| Domain assistant | RAG corpus + glossary | Knowledge may not belong in weights |
| Public release blocked | Recipe-only or gated release | Rights/governance can still preserve value |

### Acquisition budget planning

Track cost in reviewer minutes, not only GPU hours.

| Work item | Hidden cost |
|---|---|
| OCR correction | Native literate reviewer time |
| Synthetic generation | Review and rejection time |
| Web corpus filtering | False-positive inspection |
| Parallel alignment | Bilingual review |
| Speech transcription | Orthography policy and segmentation |
| Evaluation set creation | Highest-quality reviewer time |
| Dataset card writing | Rights/provenance clarification |

### Acquisition stop rules

Stop collecting and switch to evaluation/design when:

- the team cannot review new material fast enough;
- new sources repeat the same domain;
- license uncertainty dominates;
- LID errors remain unresolved;
- OCR correction cost is too high;
- synthetic data quality is not improving;
- the next bottleneck is clearly evaluation, not data volume.

## Acquisition routes from adjacent HF and research resources

A useful acquisition plan should combine traditional text sources with OCR, speech, retrieval, synthetic candidates, and governance-aware release design. The goal is not to maximize row count. The goal is to create data that can be explained, reviewed, corrected, and legally or ethically reused.

### Recent route map

| Route | Useful recent references | Why it helps low-resource work | Main caution |
|---|---|---|---|
| OCR at scale | [Supercharge your OCR Pipelines with Open Models](https://huggingface.co/blog/ocr-open-models), [PP-OCRv5 on Hugging Face](https://huggingface.co/blog/baidu/ppocrv5), [LightOnOCR-1B](https://huggingface.co/blog/lightonai/lightonocr) | unlocks books, newspapers, forms, archives, scanned PDFs | OCR errors can become pseudo-orthography |
| VLM document extraction | [Hall of Multimodal OCR VLMs](https://huggingface.co/blog/prithivMLmods/multimodal-ocr-vlms), [VLM-OCR Recipes on GPU Infrastructure](https://huggingface.co/blog/florentgbelidji/vlm-ocr-recipes-gpu-infra) | tables, forms, charts, and layout-rich pages become usable candidates | VLMs may hallucinate structure or normalize text silently |
| post-OCR correction | [1 billion words dataset of automated OCR correction by LLM](https://huggingface.co/blog/Pclanglais/post-ocr-correction) | separates scanning from correction and review | correction model may erase historical spelling or dialect |
| multilingual instruction data | [Aya Dataset](https://arxiv.org/abs/2402.06619), [Aya datasets collection](https://huggingface.co/collections/CohereLabs/aya-datasets), [MURI](https://arxiv.org/abs/2409.12958) | offers patterns for human-curated or reverse-instruction data | translation/template pipelines need native validation |
| speech-first data | [Fine-Tune Whisper for Multilingual ASR](https://huggingface.co/blog/fine-tune-whisper), [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard), [Common Voice](https://commonvoice.mozilla.org/) | creates text where written corpora are scarce | transcription policy and consent are central |
| retrieval corpus | [MMTEB](https://arxiv.org/abs/2502.13595), [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) | RAG may solve knowledge gaps without model updates | retrieval quality must be tested in the target language/script |
| public institutional data | public government/cultural collections, local archives, school materials | domain grounding and civic usefulness | public access is not the same as training/release permission |

### The 100-document audit

Before scaling a crawl, scan, or scrape, audit 100 candidate documents. A small audit can prevent a large bad corpus.

| Audit column | Why it matters | Example values |
|---|---|---|
| source type | domain skew diagnosis | news, schoolbook, government PDF, religious text, social post |
| target-language share | language contamination estimate | 95%, 60%, 10%, unknown |
| script share | script-policy impact | Devanagari, Latin, Arabic, mixed |
| boilerplate share | crawl quality | low, medium, high |
| OCR difficulty | scan route feasibility | clean print, old print, handwriting, table-heavy |
| rights status | release possibility | permissive, unclear, no redistribution, governed |
| reviewer priority | what native review should inspect first | orthography, register, domain terms, toxicity |

```yaml
hundred_document_audit:
  source_batch: "<crawl-scan-dataset-archive-name>"
  sample_method: "<random-stratified-manual-other>"
  sample_size: 100
  target_language_share_estimate: "<percent-or-unknown>"
  script_distribution:
    "<script>": "<percent>"
  boilerplate_level: "<low-medium-high>"
  duplicate_level: "<low-medium-high>"
  rights_status_summary: "<clear-mixed-unclear-restricted>"
  native_review_required_before_scaling: "<yes-no>"
  scale_decision: "<scale-pilot-more-stop>"
  notes:
    - "<finding>"
```

### OCR acquisition should have two ledgers

OCR projects need both a source ledger and an error ledger. The source ledger asks whether material can be used. The error ledger asks whether OCR output is linguistically safe enough to use.

| OCR error | Why it is dangerous | Review action |
|---|---|---|
| diacritic deletion | can create false words or collapse distinctions | compare against native samples and dictionaries |
| character substitution | may create related-script drift | add confusion pairs to correction rules |
| word-boundary errors | damages tokenization and retrieval | inspect segmentation manually |
| line-order mistakes | destroys meaning in columns or poetry | use layout-aware extraction or manual correction |
| table flattening | loses field relationships | preserve markdown/CSV representation separately |
| spelling modernization | erases historical or dialect evidence | decide source-faithful vs normalized policy |

### Speech-first acquisition is still data acquisition

Speech-first projects should not be treated as "no text available." They create text through transcription, normalization, segmentation, and review. Each choice becomes part of the dataset.

| Choice | Option A | Option B | Why it matters |
|---|---|---|---|
| transcription | source-faithful | normalized | training target differs |
| code-switching | preserve | mark or remove | affects model behavior and community expectations |
| segmentation | short utterances | long-form turns | affects ASR and chat data |
| speaker metadata | collect | avoid | helps balance but can be sensitive |
| release mode | public audio | transcript-only, gated, recipe-only, private | consent and safety differ |

### Synthetic data acquisition ladder

Synthetic data is most useful when it moves slowly from seed to candidate to reviewed material.

| Stage | Output | Gate |
|---|---|---|
| seed | prompts, source passages, glossary, grammar notes | provenance documented |
| generation | candidate instructions, dialogues, QA, transformations | teacher model recorded |
| automatic filtering | format, length, toxicity, language-ID, dedup | no final quality claims |
| native review | accepted/rejected/corrected examples | reviewer reasons saved |
| evaluation separation | held-out human examples isolated | contamination check passed |
| release | card explains synthetic role | limitations written |

### Recipe-only release is not a downgrade

For many low-resource projects, releasing raw data is inappropriate or impossible. A recipe-only release can still be useful if it includes source lists, scripts, filters, sample cards, audit logs, evaluation design, and contact paths.

| Release component | Public raw data release | Recipe-only release |
|---|---|---|
| source inventory | yes | yes |
| filtering script | yes | yes |
| reviewed sample | often | small safe sample if allowed |
| raw sensitive material | maybe | no |
| reproducibility | direct | procedural |
| community control | lower if fully public | higher if access is governed |
| correction path | needed | still needed |

### Acquisition timeline table

| Phase | Best output | Do not optimize for |
|---|---|---|
| first day | source inventory and risk map | download volume |
| first week | 100-document audit and 20-page OCR/speech pilot | model training |
| first month | reviewed corpus slice and held-out eval seed | public leaderboard score |
| pre-training | stable dataset card, split policy, rights ledger | final row count |
| post-training | error examples and correction plan | only aggregate metrics |

## From found text to usable training material

A modern low-resource project should treat data acquisition as a pipeline of evidence, not as a hunt for the biggest downloadable corpus. Useful new material can come from web text, scanned documents, speech, community dictionaries, multilingual benchmarks, synthetic generation, and existing HF datasets. Each route needs a different proof of usability.

### Route comparison for new source discovery

| Route | What it unlocks | First small pilot | Main risk | Good next link |
|---|---|---|---|---|
| HF dataset search | existing public artifacts | inspect 50-100 examples and dataset card | stale labels, unclear license, translationese | [Datasets docs](https://huggingface.co/docs/datasets/index) |
| streaming large datasets | large-scale sampling without full download | stream and sample by language/script/domain | scale hides quality defects | [Streaming datasets](https://huggingface.co/blog/streaming-datasets) |
| DataTrove-style processing | filtering, deduplication, large text pipelines | run a tiny local pipeline first | over-filtering scarce text | [DataTrove](https://github.com/huggingface/datatrove) |
| OCR/VLM extraction | printed books, forms, photos, archives | 20-page OCR pilot with native correction | recognition errors become training signal | [OCR open models](https://huggingface.co/blog/ocr-open-models) |
| ASR / speech route | oral language and scarce text communities | 30-60 minute transcript pilot | transcription norms and speaker consent | [Common Voice](https://commonvoice.mozilla.org/), [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) |
| synthetic data | instruction examples, domain variants, evaluation candidates | generate small batches and review | plausible but wrong language | [Synthetic Data Generator](https://huggingface.co/blog/synthetic-data-generator) |
| community sources | dictionaries, stories, local documents | governance conversation before extraction | extraction without authority | [Local Contexts](https://localcontexts.org/) |

### Synthetic data strategy table

Synthetic data should be strategy-tested, not merely generated. Recent low-resource work increasingly compares prompting strategies, target-language demonstrations, revision steps, translation routes, and human-written data. The practical lesson is that synthetic data quality depends on method, language, task, and validation.

| Strategy | Good for | Failure mode | Validation gate |
|---|---|---|---|
| zero-shot generation | quick format prototype | generic English-shaped content | native review before reuse |
| target-language demonstrations | style and script anchoring | demonstrations may leak narrow style | diversify prompts and reviewers |
| machine translation | parallel seed data | translationese and cultural mismatch | compare to native-written examples |
| teacher self-revision | grammar and format cleanup | teacher reinforces its own errors | independent native sample review |
| human-written seed then expansion | scarce high-quality domains | overfitting to tiny seed | hold out seed-like eval items |
| retrieval-grounded generation | domain-specific Q/A | hallucinated grounding | source citation and answerability check |

### Data acquisition timeline

| Timebox | Goal | Output | Stop condition |
|---|---|---|---|
| 1 day | map likely sources | source inventory table | no target-language source class is plausible |
| 3 days | sample and classify | 100-document audit | LID/script/rights failure dominates |
| 1 week | pilot one hard route | OCR, ASR, web, or synthetic pilot | correction cost is too high for current scope |
| 2 weeks | build candidate corpus slice | reviewed split proposal | no independent evaluation slice exists |
| 1 month | make training/eval decision | dataset card draft and release mode | governance or quality gate remains unresolved |

### Source rights and redistributability ledger

A source can be useful even when it cannot be redistributed. Do not collapse "usable for internal analysis", "usable for private training", "usable for public release", and "usable for recipe-only documentation" into one category.

| Use mode | Meaning | Example output |
|---|---|---|
| public dataset release | raw or processed data can be shared | HF dataset repo and dataset card |
| gated dataset release | access requires approval or terms | gated Hub dataset plus governance note |
| private training only | data can inform a private model but not be released | internal dataset card and audit log |
| recipe-only release | method can be shared, raw data cannot | scripts, filters, prompts, documentation |
| no release | source should not be used or exposed | rejection log and rationale |

### OCR and ASR are acquisition routes, not preprocessing details

OCR and ASR often deserve their own project plan because they create text from non-text sources. That means they introduce new decisions: who corrects the output, which spellings are accepted, whether speaker identities are protected, and whether the original source permits transformation into training data.

| Route | Minimum pilot artifact | Reviewer question |
|---|---|---|
| scanned book OCR | page image, OCR text, corrected text, error taxonomy | are the errors systematic and correctable? |
| handwritten or form OCR | field-level extraction sample | does layout matter as much as language? |
| photograph OCR | mobile photo sample set | are lighting/camera artifacts too large? |
| interview transcription | audio clip, raw ASR, corrected transcript | what transcription convention is acceptable? |
| oral story transcription | consent note, speaker metadata policy, corrected transcript | who may approve reuse and release? |

### Acquisition pilot card

```yaml
acquisition_pilot_card:
  source_route: "<web-dataset-ocr-asr-speech-lexicon-synthetic-community-other>"
  date_checked: "<yyyy-mm-dd>"
  sample_size: "<documents-pages-minutes-examples>"
  language_label_claimed: "<claimed-language>"
  language_label_observed: "<observed-language>"
  scripts_observed:
    - "<script>"
  rights_status: "<clear-unclear-restricted-forbidden>"
  redistribution_mode: "<public-gated-private-recipe-only-no-release>"
  quality_risk: "<low-medium-high>"
  reviewer_needed: "<yes-no>"
  estimated_correction_cost: "<low-medium-high-unknown>"
  can_seed_training: "<yes-no-after-review>"
  can_seed_evaluation: "<yes-no-after-native-review>"
  notes: "<specific next action>"
```

## Pipeline choices for scarce languages

Low-resource pipelines should be designed to lose bad data early and preserve provenance always.

| Pipeline stage | Keep | Drop or park | Reason |
|---|---|---|---|
| discovery | URL, source owner, date, claimed language, license hint | pages with no provenance | future rights review needs evidence |
| sampling | representative examples across script/register/domain | only easiest pages | easy pages overstate quality |
| LID/script filtering | classifier score plus manual override | blind classifier-only labels | related languages and code-switching confuse labels |
| normalization | reversible normalization map | destructive transformations | reviewers may need original forms |
| deduplication | exact and near-duplicate notes | duplicate-heavy web boilerplate | duplicates distort training and eval |
| quality review | error taxonomy and acceptance rate | unreviewed bulk text | scarce data makes noise expensive |
| split creation | train/validation/eval provenance | random split with duplicates | leakage is easy in small corpora |
| release | dataset card and release mode | raw dump without documentation | users need scope and limits |

### Dataset card fields that matter most here

| Field | Low-resource-specific note |
|---|---|
| language and script | include variety, register, and script distribution, not only ISO code |
| source provenance | state source classes and collection dates |
| annotation/review | state who reviewed and what they checked without exposing private identities |
| known noise | list OCR, ASR, LID, boilerplate, translationese, or synthetic-data risks |
| split policy | explain leakage controls and protected eval handling |
| governance | state consent, rights, sensitivity, and release mode |
| intended use | say whether data is for training, eval, retrieval, demos, or research only |
| not intended use | explicitly block overbroad claims when appropriate |

### Data rejection is progress

A good acquisition pass should reject material. Rejection means the pipeline is learning.

| Rejection reason | What to record |
|---|---|
| wrong language or related-language drift | source, classifier behavior, reviewer note |
| script mismatch | expected and observed script |
| low OCR/ASR quality | error type and correction cost |
| rights unclear | source URL and unresolved question |
| culturally sensitive | authority or governance note |
| synthetic but unreviewed | prompt, teacher model, review status |
| duplicate-heavy | dedup method and sample evidence |

## Pipeline handoff: from sample audit to reproducible corpus

Low-resource pipelines should be designed to lose bad data early and preserve provenance always.

| Pipeline stage | Keep | Drop or park | Reason |
|---|---|---|---|
| discovery | URL, source owner, date, claimed language, license hint | pages with no provenance | future rights review needs evidence |
| sampling | representative examples across script/register/domain | only easiest pages | easy pages overstate quality |
| LID/script filtering | classifier score plus manual override | blind classifier-only labels | related languages and code-switching confuse labels |
| normalization | reversible normalization map | destructive transformations | reviewers may need original forms |
| deduplication | exact and near-duplicate notes | duplicate-heavy web boilerplate | duplicates distort training and eval |
| quality review | error taxonomy and acceptance rate | unreviewed bulk text | scarce data makes noise expensive |
| split creation | train/validation/eval provenance | random split with duplicates | leakage is easy in small corpora |
| release | dataset card and release mode | raw dump without documentation | users need scope and limits |

## Documents, speech, streaming corpora, and rights

Low-resource acquisition is not one pipeline. It is a portfolio of candidate routes. A useful project often combines public datasets, community-held material, OCR, ASR, lexicons, web snippets, and synthetic drafts. The acquisition plan should preserve source traceability and avoid turning every available text into training data by default.

### Route comparison table

| Route | Best for | First pilot | Main risk | Stop condition |
|---|---|---|---|---|
| public HF datasets | quick baseline and comparison | dataset card + 100-row audit | stale, mislabeled, mixed-language | language/script mismatch |
| web pages | contemporary text | domain list + crawl sample | rights, boilerplate, duplicates | unclear permission or high noise |
| PDFs/books | formal and historical text | 20-page OCR/VLM-OCR pilot | layout, OCR errors, copyright | correction cost too high |
| scanned forms | government/community records | page-type inventory | handwriting, tables, privacy | sensitive data unresolved |
| audio/speech | oral-first languages | 1-hour transcription pilot | consent, speaker metadata, ASR bias | no review/transcription capacity |
| lexicons | terminology and spelling | entry normalization sheet | out-of-context word lists | no usage examples |
| synthetic examples | draft tasks and seed prompts | small batch + native review | fluent-looking wrong language | reviewer rejection |
| private/community material | high relevance | governance conversation | extraction without authority | no permission or benefit path |

### Large-corpus triage without full download

When a dataset is large, inspect it before downloading and transforming it. Hugging Face [Datasets streaming](https://huggingface.co/docs/datasets/en/stream) allows iteration without full download, and the general [Datasets loading documentation](https://huggingface.co/docs/datasets/en/loading) covers common local and remote file formats such as CSV, JSON, text, and Parquet.

Use streaming for triage, not blind trust:

| Streaming check | What to sample | Decision |
|---|---|---|
| language/script | random rows across shards | keep, filter, or reject |
| source field | URL, title, domain, document ID | traceability sufficient? |
| duplicates | exact and near-duplicate snippets | deduping needed? |
| boilerplate | menus, cookie banners, navigation | cleaning rules needed? |
| toxicity/sensitivity | names, personal data, slurs | governance review needed? |
| train/eval contamination | benchmark-like examples | exclude from training? |

```yaml
streaming_dataset_triage:
  dataset_or_source: <name-or-url>
  access_method: <streaming-local-remote-download>
  sampled_rows: <number>
  sample_strategy: <random-shard-stratified-domain-other>
  observed_languages:
    - language: <language>
      estimated_share: <percent-or-unknown>
  observed_scripts:
    - script: <script>
      estimated_share: <percent-or-unknown>
  major_noise_types:
    - <boilerplate-ocr-garble-duplicates-sensitive-data-other>
  rights_status: <clear-unclear-restricted-private>
  decision: <use-filter-audit-more-reject>
  next_action: <action>
```

### OCR and VLM-OCR as acquisition routes

OCR is not just a conversion tool. It is a data acquisition route with its own evaluation problem. Open VLM-style OCR projects show that document extraction can require language-specific and script-specific training, layout reconstruction, and post-OCR correction.

Useful adjacent examples:

| Example | Why it matters for low-resource acquisition |
|---|---|
| [AtlasOCR](https://arxiv.org/abs/2604.08070) | Darija OCR with VLM fine-tuning, synthetic generation, QLoRA, and Unsloth |
| [Typhoon OCR](https://arxiv.org/abs/2601.14722) | Thai document extraction with script complexity and layout reconstruction |
| [VARCO-VISION](https://arxiv.org/abs/2411.19103) | bilingual Korean-English VLM with OCR and grounding use cases |
| [How many AIs does it take to read a PDF?](https://www.theverge.com/ai-artificial-intelligence/882891/ai-pdf-parsing-failure) | practical reminder that PDFs are visually stable but structurally difficult |

A minimum OCR pilot should include:

| Item | Minimum |
|---|---:|
| page types | 5 document types |
| pages per type | 5–10 |
| scripts/orthographies | all in-scope variants |
| quality levels | clean, low-resolution, skewed, handwritten if relevant |
| reviewers | at least one language reviewer and one layout reviewer if possible |
| error classes | character, word, line order, table, title, footnote, name, number |

### Speech-first acquisition

Speech-first languages need a different plan. A text-only fine-tuning route may fail because the living language is not represented in existing text. ASR evaluation resources such as the [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard), the HF blog post on [multilingual and long-form tracks](https://huggingface.co/blog/open-asr-leaderboard), and the paper [Open ASR Leaderboard: Towards Reproducible and Transparent Multilingual and Long-Form Speech Recognition Evaluation](https://arxiv.org/abs/2510.06961) are useful because they highlight multilingual coverage, long-form recognition, normalization, and efficiency.

| Speech acquisition decision | Why it matters |
|---|---|
| speaker consent | audio can expose identity and community context |
| speaker metadata | dialect, age, gender, region, and setting affect generalization |
| transcription policy | orthography and normalization must be explicit |
| segmentation policy | sentence vs utterance vs paragraph affects training |
| ASR baseline | manual transcription cost may be reduced but not eliminated |
| correction workflow | ASR output is candidate text, not ground truth |
| release mode | raw audio may require stronger restriction than transcripts |

### Rights and governance before scaling

A source can be technically useful and still inappropriate to release or train on. Data documentation practices such as [Data Statements for NLP](https://aclanthology.org/Q18-1041/), [Datasheets for Datasets](https://dl.acm.org/doi/10.1145/3458723), HF [Dataset Cards](https://huggingface.co/docs/hub/datasets-cards), and the [CARE Principles for Indigenous Data Governance](https://datascience.codata.org/articles/10.5334/dsj-2020-043) help turn source questions into explicit documentation.

| Rights question | Possible answer | Effect on route |
|---|---|---|
| Can raw data be redistributed? | yes / no / unclear | public dataset vs recipe-only |
| Can derived examples be released? | yes / no / with review | synthetic or transformed data policy |
| Does the source contain personal data? | none / possible / likely | privacy review required |
| Does community authority apply? | no / yes / unclear | governance consultation required |
| Is commercial use allowed? | yes / no / unclear | license and model-card limits |
| Can evaluation examples be public? | yes / no / partial | public vs private benchmark |

### Diagnostic stop rules for source collection

Stop collecting and diagnose when:

- source identity is unclear;
- language/script labels are unreliable;
- duplicates dominate the sample;
- OCR correction cost exceeds likely benefit;
- reviewers cannot agree on in-scope language;
- rights or consent are unresolved;
- no held-out evaluation set exists;
- the route is driven by convenience rather than a decision gate.

## When source material quietly breaks the dataset

Bad datasets usually do not announce themselves. They look plausible at the row level and fail at the project level. This is especially common when the first available source is Wikipedia, OCR text, translated material, or synthetic QA.

| Source pattern | Common hidden problem | How it shows up after training | Smallest useful check |
|---|---|---|---|
| Wikipedia-only corpus | Encyclopedic style dominates | Model writes stiff article-like answers | Ask for dialogue, advice, and explanations |
| Auto-generated QA from paragraphs | Questions are unnatural or answerable by copying | Short QA improves, long fluency does not | Manually inspect 50 generated pairs |
| OCR from scanned books | Character substitutions and broken punctuation | Model learns spelling noise | Correct 2-5 pages and estimate correction cost |
| Parallel text | Translationese and alignment artifacts | Model sounds translated | Review monolingual naturalness, not only meaning |
| Web crawl | Language ID and boilerplate contamination | Related-language drift or template spam | Sample by domain before deduplication |
| Speech transcripts | Oral style and transcription conventions | Text generation becomes fragmentary | Separate speech-style and writing-style examples |
| Synthetic instruction data | Teacher model guesses from related languages | Plausible but non-native outputs | Native review before train split inclusion |

### Wikipedia as source material, not a ready-made training set

Wikipedia is often a useful starting point because it is available, topical, and structured. It is not automatically a good SFT dataset. The [Wikimedia Wikipedia dataset on Hugging Face](https://huggingface.co/datasets/wikimedia/wikipedia) can help with access, and [Datasets streaming](https://huggingface.co/docs/datasets/en/stream) can help when local disk or bandwidth is limited, but the project still needs filtering, sampling, review, and task design.

A safer route is:

| Step | Input | Output | Gate |
|---:|---|---|---|
| 1 | Wikipedia articles | source inventory | language/script/topic check |
| 2 | paragraph samples | clean candidate passages | boilerplate and OCR-like noise removed |
| 3 | reviewed passages | answerable fact units | reviewer confirms meaning |
| 4 | fact units | candidate QA pairs | no answer leakage or unnatural question style |
| 5 | QA candidates | train/dev/eval split | eval items held out before training |
| 6 | selected passages | long-answer, summary, rewrite, and explanation tasks | not only short QA |
| 7 | final examples | SFT dataset card | lineage and review status documented |

The important design choice is to diversify the task mix. If the weakness is long, complex generation, then a dataset of short factual QA pairs may teach the wrong behavior. Add tasks where the answer must be composed: summaries, explanations, paragraph-level answers, style rewrites, corrections, and dialogue grounded in the source.

### Dataset smell list

Before adding a source to the training split, inspect for these smells:

- The same source template appears in many rows.
- The answer is copied verbatim from a paragraph too often.
- The question is grammatical but not something a real user would ask.
- The target language is mixed with a related language or high-resource pivot language.
- The examples use only one register, script, topic, or domain.
- Synthetic examples are not marked as synthetic.
- Reviewer status is missing or ambiguous.
- Eval items are generated by the same pipeline as training items without separation.
- Rights, license, redistribution status, or community expectations are unclear.

### Recovery when the first dataset disappoints

| Symptom | Do next | Do not do next |
|---|---|---|
| Fine-tune worsens language quality | Inspect 50 training rows and 20 rendered prompts | Add more rows blindly |
| Model copies source style | Add non-Wikipedia registers and reviewed rewrites | Train longer on the same source |
| Model answers facts but cannot explain | Add long-answer and explanation examples | More extractive QA only |
| Related-language drift appears | Split language/source labels and run contrast review | Mix related-language material without labels |
| Synthetic data looks fluent but suspicious | Treat it as candidate material for review | Treat teacher output as ground truth |
| Eval improves but native reviewer dislikes outputs | Update error taxonomy and examples | Declare success from automatic score only |

## Wikipedia-to-dataset route without overtrusting Wikipedia

Wikipedia can be excellent source material, especially when other public text is scarce. It is not automatically a good instruction dataset, QA dataset, or evaluation set. Treat it as a source layer that must pass through cleaning, segmentation, review, and task conversion.

| Stage | Output | Main risk | Smallest useful check |
|---|---|---|---|
| Dump or dataset access | reproducible source snapshot | wrong language, stale dump, incomplete subset | save source name, date, language code, and retrieval method |
| Article filtering | topic-balanced source inventory | narrow domain, political or cultural skew, boilerplate | inspect 50 titles and 20 paragraphs |
| Paragraph cleaning | reviewable text snippets | markup residue, references, template fragments | show snippets to a reviewer or bilingual checker |
| Question generation | candidate QA, not final QA | unanswerable questions, extractive shortcuts, translationese | manually inspect 50 generated pairs |
| Long-answer conversion | explanation, summary, rewrite, and dialogue examples | only teaching short factual extraction | compare short-answer and long-answer prompts |
| Held-out split | private eval examples | leakage from training source to eval | keep eval items separate before generation at scale |
| Dataset card | documented release or private record | future users cannot tell what the data is | write limits, source rights, review status, and non-use cases |

If the project uses the [Wikimedia Wikipedia dataset on Hugging Face](https://huggingface.co/datasets/wikimedia/wikipedia), record the exact configuration and revision. If the dataset is large or connectivity is limited, [Datasets streaming](https://huggingface.co/docs/datasets/en/stream) can make early inspection possible without downloading everything.

### Dataset smells that should stop scaling

| Smell | Why it matters | Recovery action |
|---|---|---|
| Many examples share the same article pattern | the model may learn encyclopedia style rather than useful instruction following | diversify task types and topics |
| Questions can be answered by copying one span | short QA may improve while long-form generation remains weak | add explanation, rewrite, and summary examples |
| Synthetic examples sound like a related language | teacher-model drift can silently contaminate the corpus | add native review and related-language contrast checks |
| Mixed scripts appear without labels | the model may learn inconsistent spelling or script switching | define script policy and separate splits |
| Reviewers cannot tell source origin | governance and quality triage become impossible | add source IDs and source cards before training |
| The training split and eval split come from the same generated batch | leakage can make a weak model look improved | freeze private eval before scaling generation |

A useful acquisition pipeline is boring by design: source snapshot, sample audit, conversion, review, split, card. It is tempting to skip these steps when the language has little data. That is exactly when the steps are most valuable.

## Selective deepening: from source material to training material

The weakest acquisition plans usually skip the middle. They jump from “I found text” to “I have a dataset.” For low-resource language work, that jump is where many projects lose quality. Source material becomes training material only after provenance, sampling, cleaning, review, splitting, and documentation make it usable.

| Stage | Main question | Output | Failure prevented |
|---|---|---|---|
| source discovery | where did this come from? | source inventory | anonymous, untraceable training data |
| source sampling | what does a small sample look like? | 50-100 item sample audit | scaling a noisy source |
| source conversion | can the text survive extraction? | converted candidate records | OCR/PDF/web artifacts entering training |
| source review | would a speaker accept this? | review notes and error taxonomy | plausible but unnatural data |
| split planning | what must stay unseen? | train/dev/eval split | leakage and overfitted claims |
| dataset documentation | what can future users trust? | dataset card or internal dataset sheet | vague or overstated release claims |

Hugging Face [Dataset Cards](https://huggingface.co/docs/hub/datasets-cards) are useful here because they push the project to explain what the dataset contains and how it should be used. Even a private dataset should have an internal card. If the dataset cannot be documented, it is not ready to train a public-facing model.

### Wikipedia is a source, not a finished dataset

Wikipedia is often the first realistic source for a low-resource language, but it should be treated as source material rather than ready-made instruction data. The [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) dataset is built from Wikipedia dumps with one subset per language and cleaned article content. That makes it useful for sampling and corpus construction, but it does not automatically make good QA, dialogue, summarization, or instruction-following data.

| Wikipedia-derived artifact | Useful for | Check before training |
|---|---|---|
| raw article paragraph | corpus sampling, topic inventory, style diagnosis | encyclopedic style, markup leftovers, stale content |
| paragraph-summary pair | summarization SFT | summary naturalness and factual coverage |
| question-answer pair | factual QA or reading comprehension | answerability, answer span, question naturalness |
| long-answer instruction | long-form generation | whether the answer sounds like a speaker, not just a copied paragraph |
| glossary or entity list | terminology support | spelling variants, named-entity normalization |
| held-out article set | private evaluation | leakage from generated training examples |

If bandwidth or disk is limited, use [datasets streaming](https://huggingface.co/docs/datasets/en/stream) or small source snapshots to inspect before downloading or processing everything. Streaming is not a quality filter by itself; it is a way to make early inspection possible under resource constraints.

### Dataset-shape decisions during acquisition

The acquisition phase should already ask what kind of training data the source can support. A source that is good for retrieval may be poor for SFT. A source that is good for short QA may not teach long-form writing.

| Source condition | Better dataset shape | Avoid first |
|---|---|---|
| clean factual paragraphs but little conversational data | retrieval corpus, summarization, reading-comprehension eval | large synthetic chat dataset |
| strong bilingual material | translation contrast, terminology, bilingual review examples | pretending the target language is monolingual if users are not |
| mostly scanned books | OCR correction set, post-OCR cleanup, small reviewed corpus | full-scale OCR without ground truth |
| mostly speech or oral material | transcription policy, ASR eval, speech-to-text corpus | treating speech as already available text |
| highly sensitive community material | recipe-only or governed dataset route | public raw-data release |

### Bad acquisition smells

These smells do not mean the source is unusable. They mean the project should slow down before scaling.

| Smell | Why it matters | Smallest check |
|---|---|---|
| the same sentence appears across many examples | duplication can dominate small corpora | hash near-duplicates in 100-500 samples |
| language tags come from source metadata only | metadata can be wrong for multilingual pages | manually review a stratified sample |
| synthetic questions all use the same pattern | SFT learns template behavior | inspect 50 examples by question type |
| OCR text has plausible words but broken order | model learns corrupted syntax | compare OCR to 20 ground-truth lines |
| source rights are unclear | release mode may be limited | record rights status before cleaning work |
| all examples come from one domain | model overfits style and vocabulary | add domain labels and split by source |

### A small acquisition lab that is worth doing

Before building a large dataset, create a lab package with:

| Artifact | Suggested size | Purpose |
|---|---:|---|
| source inventory | 10-30 sources | compare routes without guessing |
| raw source sample | 100 records | inspect real noise |
| cleaned candidate sample | 100 records | test cleaning effect |
| reviewed sample | 30 records | measure speaker acceptability |
| train/dev/eval sketch | 1 page | prevent leakage early |
| dataset card draft | 1 page | expose missing context |

If that package is difficult to complete, the problem is probably not training. It is source quality, rights, digital readiness, review capacity, or scope.

## Appendix A: Source inventory fields

| Field | Why it matters |
|---|---|
| source ID | tracking |
| source name | human-readable reference |
| source type | route decision |
| URL/location | provenance |
| date accessed | reproducibility |
| language label | metadata comparison |
| observed language | audit result |
| script | script filtering |
| region/variety | target match |
| license | reuse |
| redistribution | release |
| transformation | training/derivative use |
| sensitivity | governance |
| reviewer notes | quality |
| decision | pipeline action |

---

## Appendix B: Acquisition glossary

| Term | Meaning |
|---|---|
| Corpus | collection of text or speech examples |
| Monolingual corpus | data in one language |
| Parallel corpus | aligned translations between languages |
| Comparable corpus | related documents not sentence-aligned |
| Crawl | collected web data |
| Boilerplate | repeated navigation, legal, cookie, template text |
| Deduplication | removing duplicates or near-duplicates |
| Language ID | automatic language identification |
| OCR | optical character recognition |
| ASR | automatic speech recognition |
| Synthetic data | model-generated data |
| Seed data | small initial set used to create or guide more data |
| Provenance | record of where data came from |
| Rights | permissions, licenses, restrictions |
| Held-out data | data reserved for evaluation, not training |

---

## Appendix C: What not to call a dataset yet

Do not call a collection a dataset if:

- it has no source inventory;
- language labels are unverified;
- scripts are unknown;
- rights are unclear;
- duplicates are not checked;
- no sample has been reviewed;
- benchmark examples are mixed into training examples;
- synthetic examples are not marked;
- sensitive material is not flagged;
- release conditions are unknown.

Call it a **raw source pool**, **candidate corpus**, or **unreviewed collection** instead.

---

## Appendix D: Acquisition-to-route map

| Acquired material | Best next route |
|---|---|
| clean monolingual text | CPT, RAG, examples |
| high-quality prompt/response pairs | SFT |
| chosen/rejected pairs | DPO |
| trusted documents | RAG |
| parallel text | MT baseline, translation examples |
| dictionary/grammar | RAG, prompting, synthetic seed |
| speech with transcripts | ASR, speech eval, text corpus |
| speech without transcripts | transcription project |
| scans/PDFs | OCR project |
| sensitive community materials | governed/private route |
| noisy web crawl | cleaning/LID route |
| small native-reviewed sample | evaluation seed |

---

## Appendix E: Acquisition FAQ

### Is a public dataset automatically safe to train on?

No. Check license, source, language/script labels, documentation, benchmark overlap, and sensitivity. Public availability is not the same as training suitability or redistribution permission.

### Is Common Crawl enough?

Sometimes it is useful, but not by itself. Common Crawl-derived corpora require language ID, script filtering, boilerplate removal, deduplication, quality filtering, sampling, and review.

### Should I prioritize more data or better data?

For early low-resource work, better reviewed data is usually more informative. Large noisy data may be useful later for CPT, but it should not replace evaluation and validation.

### Can I train on OCR text?

Only after an OCR pilot and correction estimate. Systematic OCR errors can teach the model false spelling or broken segmentation.

### Can speech data become text data?

Yes, but only through a transcription policy and review workflow. Speech transcription creates linguistic and governance decisions.

### Can I use dictionaries and grammars?

Yes. They are useful for retrieval, prompting, terminology, and seed generation. They are not a substitute for natural text.

### Can I use synthetic data if there are no speakers?

You can experiment, but you should not claim language quality without qualified review. Synthetic data can be a hypothesis generator, not an authority.

---

## Appendix F: Data acquisition “parking lot” prompts

These prompts are useful for project planning, not necessarily for public release.

```markdown
What would make this source unusable even if it is in the correct language?
```

```markdown
Which source would we least want accidentally mixed into the evaluation set?
```

```markdown
If a reviewer rejects 30% of this source, what error type do we expect to dominate?
```

```markdown
If we cannot release the raw text, can we release a recipe, source list, metadata schema, or small reviewed sample?
```

```markdown
Which source is most likely to make the model sound like a schoolbook, a government office, a Bible translation, a subtitle, or a related language?
```

---

## Appendix G: Source-to-risk quick map

| Source | Likely hidden risk |
|---|---|
| subtitles | informal style, alignment noise, short fragments |
| Bible/religious text | domain/register skew, repeated formulae |
| government PDFs | formal bureaucratic style, OCR issues |
| schoolbooks | rights, age/register, standard variety bias |
| dictionaries | not natural prose |
| grammars | examples may be artificial |
| social media | privacy, code-switching, moderation, consent |
| Wikipedia | small size, translated style, editor bias |
| Common Crawl | boilerplate, LID errors, duplicates |
| synthetic data | teacher bias, related-language drift |
| oral histories | consent, sensitivity, transcription policy |

---

## Short summary

- Data is not acquired when it is found; it is acquired when it is traceable, reviewable, rights-aware, and usable.
- Start with source inventory and sampling, not bulk collection.
- Public datasets are useful, but their language labels, licenses, and documentation must be inspected.
- Parallel corpora are valuable but often domain-skewed and translation-like.
- Web corpora need LID, script filtering, boilerplate removal, deduplication, and native sampling.
- OCR can unlock printed material but requires correction and rights review.
- Speech-first routes are essential when speakers exist but text is scarce.
- Dictionaries and grammars are valuable for retrieval and seed generation but are not natural corpora.
- Synthetic data is useful as candidate material for review, not as ground truth.
- Governed or sensitive data may require gated, private, or recipe-only release.
