# Dataset & Legal Corpus Licensing (`datasets/`)

GajahMada AI separates licensing across **raw public regulatory texts**, **GajahMada AI curated datasets/annotations**, and **third-party upstream corpora** to preserve legal clarity and provenance integrity.

---

## 1. Public Legal & Regulatory Texts — Public Domain / CC0 1.0

Official statutes, regulations, court decisions, and government open-data publications referenced or indexed by GajahMada AI (including Indonesian legislation, Peraturan Pemerintah, JDIH, BPS, BMKG, BIG, and `data.go.id` public records):

- **Status:** **Public Domain / CC0 1.0 Universal (`CC0-1.0`)**.
- **Legal Basis (Indonesia):** Pursuant to Article 43(a) of Law No. 28 of 2014 on Copyright (*UU No. 28 Tahun 2014 tentang Hak Cipta*), the publication, distribution, and/or reproduction of statutory regulations, official government announcements, and court decisions are not considered copyright infringement.
- **Note:** Users remain responsible for verifying the latest amended version (*status berlaku / dicabut*) of any regulation against official government repositories (e.g., `jdih.go.id`, `peraturan.bpk.go.id`).

---

## 2. GajahMada AI Curated Datasets, Annotations & Benchmarks — CC BY 4.0

Original curation, structuring, question-answer pairs, SFT instruction formatting, provenance metadata, and evaluation benchmarks authored by GajahMada AI contributors — including:

- `datasets/conversational/` (curated bilingual ID/EN SFT seed & evaluation cases)
- `datasets/gkds/` (GKDS curated bilingual corpus, factual QA, Indonesian instruction & national knowledge compilations)
- `datasets/benchmarks/` (held-out benchmark suites such as `gkds_heldout_benchmark_560.jsonl`)

- **License:** **Creative Commons Attribution 4.0 International (`CC-BY-4.0`)** (see [../LICENSE-DOCS](../LICENSE-DOCS)).
- **Attribution:** `Copyright 2026 GajahMada AI / Hoed (https://github.com/hoed/gajahmada-ai)`.

---

## 3. Third-Party Upstream Corpora & Knowledge Packs

Third-party corpora stored or streamed via GajahMada AI pipelines — including `datasets/hf_knowledge_base_md_for_rag_1/` and external Hugging Face / Wikimedia sources (`wikimedia/wikipedia`, `allenai/c4`, `statmt/cc100`, `community-datasets/id_newspapers_2018`, `Helsinki-NLP/opus-100`, etc.) — remain governed by their respective upstream licenses (e.g., `CC-BY-SA-4.0`, `CC-BY-4.0`, `ODC-By-1.0`, `Apache-2.0`) as recorded in the GKDS Registry (`docs/GKDS_DATASET_REGISTRY_AND_PROVENANCE.md`).

---

## 4. Legal Disclaimer

Datasets and embeddings in this directory are provided strictly for technical research, offline-first semantic retrieval, and software engineering purposes. They **do not constitute legal advice** and must not be relied upon as an authoritative substitute for official legal gazettes or qualified legal counsel.
