# GajahMada AI — GKDS Approved Dataset Registry, License & Provenance Report

**Live Registry DB:** `knowledge_store/gkds_registry.db` · **API Endpoint:** `GET /api/v2/platform/gkds` · **JSON Audits:** [`docs/dataset_coverage.json`](dataset_coverage.json), [`docs/dataset_quality_report.json`](dataset_quality_report.json)

---

## 1. Epistemic Honesty Rule
Evaluating an external dataset candidate in the GKDS catalog does **not** mean it was downloaded or trained on. Only datasets whose files were locally screened, hashed, and promoted to `TRAINING_READY` appear as active training contributors. Unfetched external sources remain honestly at `DISCOVERED` or `LICENSE_REVIEWED` with `document_count = 0`.

---

## 2. Actively Approved & Trained Local GKDS Datasets (`TRAINING_READY` + `RAG_READY`)

| Dataset Name | Publisher | URL / Origin | License | Verification | Screened Docs | Roles |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `gkds_curated_bilingual_v28` | GajahMada AI Open Knowledge Curated Seed | https://github.com/hoed/gajahmada-ai | `MIT` | `VERIFIED` | `52` unique docs (`IndonesiaCorpus`, `OfflineEncyclopedia` subset, `IndonesianNationalKnowledge`, ID/EN Math/Science/CS) | `pretraining`, `sft`, `rag` |
| `hf_knowledge_base_md_for_rag_1` | John6666 (Hugging Face Hub) | https://huggingface.co/datasets/John6666/knowledge_base_md_for_rag_1 | `MIT` | `VERIFIED` | `843` screened docs (from `900` capped local paragraphs, `109` source `.md` files verified MIT in `dataset_meta.json`) | `pretraining`, `rag` |

**Curated Auxiliary Files Emitted in `datasets/gkds/`:**
- `datasets/gkds/gkds_curated_corpus.jsonl` — `895` screened pretraining/RAG documents.
- `datasets/gkds/indonesian_instructions.jsonl` — Separate bilingual single-turn (`3`) and multi-turn (`2`) instruction dialogues.
- `datasets/gkds/factual_qa.jsonl` — `4` validated Phase 2.3 Factual QA examples (non-overlapping with held-out benchmark).
- `datasets/gkds/indonesian_national_knowledge.jsonl` — `10` validated Phase 2.7 institutional records across all 10 Indonesian national knowledge domains (`BIG`, `Kemdikbud`, `JDIH`, `BPS`, `BRIN/BMKG`, `data.go.id`).

---

## 3. Evaluated Catalog Candidates (Not Trained — Governance Pre-Screened Only)

| Catalog Key | Publisher | License / Legal Status | Current State | Governance Notes |
| :--- | :--- | :--- | :---: | :--- |
| `wikipedia_en`, `wikipedia_id`, `wikibooks_wikisource_wikivoyage` | Wikimedia Foundation | `CC-BY-SA-4.0` | `LICENSE_REVIEWED` | Attribution & ShareAlike required; use official dumps. |
| `wikidata` | Wikimedia Foundation | `CC0-1.0` | `LICENSE_REVIEWED` | Public domain structured knowledge for RAG / QA. |
| `fineweb`, `fineweb_edu` | HuggingFaceFW | `ODC-By-1.0` | `LICENSE_REVIEWED` | Requires PII, spam, and toxicity filtering pipeline before ingestion. |
| `culturax_id_en` | uonlp | `MIXED_NEEDS_SUBSET_REVIEW` | `DISCOVERED` | Upstream web crawl terms require legal subset verification before `APPROVED`. |
| `oscar_mc4_id` | OSCAR / AllenAI | `ODC-By-1.0` | `DISCOVERED` | Per-subset filtering & license audit required. |
| `indo4b` | IndoNLP | `REQUIRES_TERMS_VERIFICATION` | `DISCOVERED` | Subject to verified access terms before approval. |
| `nusax` | IndoNLP | `CC-BY-SA-4.0` | `LICENSE_REVIEWED` | Indonesian & Nusantara regional evaluation/training candidate. |
| `flan_collection`, `openassistant_oasst`, `aya_collection` | Google / LAION / CohereForAI | `Apache-2.0` | `LICENSE_REVIEWED` | Verify upstream subset licenses & screen low-quality replies. |
| `databricks_dolly_15k` | Databricks | `CC-BY-SA-3.0` | `LICENSE_REVIEWED` | Commercial & open use with attribution/share-alike. |
| `openhermes_ultrachat` | Teknium / HuggingFaceH4 | `MIT` (wrapper) | `DISCOVERED` | Screen synthetic model output terms before production approval. |
| `tydiqa_xquad_mkqa_belebele` | Google / Meta / Apple | `Apache-2.0` | `LICENSE_REVIEWED` | Multilingual factual QA including Indonesian. |
| `nq_triviaqa_squad` | Google / UW / Stanford | `CC-BY-SA-4.0` | `LICENSE_REVIEWED` | Includes unanswerable negatives (SQuAD v2). |
| `gsm8k_math_numinamath` | OpenAI / Hendrycks / AI-MO | `MIT` | `LICENSE_REVIEWED` | Isolate official eval splits strictly from training sets. |
| `nasa_pubmed_oer` | NASA / NCBI PMC OA / OER | `CC0-1.0` | `LICENSE_REVIEWED` | Scientific & educational info; medical remains non-diagnostic. |
| `codesearchnet_stackexchange_stackv2` | GitHub / StackExchange / BigCode | `MIT` / mixed repo | `DISCOVERED` | Enforce secret scrubbing & repo license filtering. |
| `bps_datagoid_jdih_brin_bmkg_big_kemdikbud` | Government of Indonesia Portals | `GOI_OPEN_DATA_PUBLIC_DOMAIN` | `LICENSE_REVIEWED` | Authoritative national portals; volatile figures kept in RAG. |

---

## 4. Measured Quality Gate Summary (`docs/dataset_quality_report.json`)
- **Total Raw Documents Screened:** `952`
- **Accepted:** `895` (`94.01%` acceptance rate) · **Rejected:** `57` (`EXTREMELY_SHORT`: `42`, `LOW_WORD_COUNT`: `12`, `EXCESSIVE_NOISE`: `2`, `SPAM_URL_FLOOD`: `1`)
- **Secrets / Malware / Toxic Content Detected in Accepted Set:** `0`
- **Average Quality Score Improvement:** `0.9624` → `0.9977`
- **Cross-Split & Held-Out Benchmark Leakage:** `clean = true` (`0` exact overlaps, `0` SimHash near-duplicate overlaps).
