# GajahMada AI — GNNM Knowledge Dataset Standard (GKDS v2.8)

**Implemented in:** [`gajahmada_ai/gnnm/gkds/`](../gajahmada_ai/gnnm/gkds/) (`standard.py`, `registry.py`, `quality.py`, `curated_pack.py`) · **Mixture Config:** [`configs/gkds_mixture_v28.yaml`](../configs/gkds_mixture_v28.yaml)

---

## 1. Purpose & Knowledge Boundary Principle
- **Parametric Knowledge (Native GNNM Weights):** Language fluency, Indonesian/English grammar, foundational reasoning patterns, and core instruction-following alignment. Because `GNNM-01-Tiny` has `~984K` parameters, it **never** attempts to memorize encyclopedic scale internally.
- **External Knowledge (Hybrid Knowledge Engine RAG):** Encyclopedic entries, legal regulations (JDIH), official BPS statistics, research publications (BRIN), weather/geophysics (BMKG), and domain-specific or rapidly changing documents.

---

## 2. Explicit 9-State GKDS Dataset Lifecycle
Every dataset tracked in [`GKDSRegistry`](../gajahmada_ai/gnnm/gkds/registry.py) (`knowledge_store/gkds_registry.db`, or `/tmp/gkds_registry.db` on Vercel) progresses strictly through:

```text
DISCOVERED -> LICENSE_REVIEWED -> APPROVED -> INGESTED -> VALIDATED -> TRAINING_READY / RAG_READY
                                  └── REJECTED (or REVOKED from any active state)
```

1. **Non-Negotiable Approval Gate:** No dataset may transition to `APPROVED`, `TRAINING_READY`, or `RAG_READY` unless `license_verification_status == "VERIFIED"` and original publisher + public provenance URL are audited.
2. **Rollback & Revocation:** Every state transition records a versioned snapshot (`versions_json`). `rollback_dataset()` restores prior snapshot metadata, and `revoke_dataset()` permanently sets `state=REVOKED` and revokes both `training_eligible` and `rag_eligible`.
3. **Incremental Ingestion:** `gkds_ingested_docs` tracks `(dataset_name, doc_hash, source_version)` so re-running ingestion never silently duplicates already-processed records.

### Mandatory 15-Field Metadata Contract (`GKDSDatasetMetadata`)
`dataset_name`, `publisher`, `original_url`, `license`, `license_verification_status`, `language`, `domain_category`, `document_count`, `token_count`, `content_hash`, `download_date`, `processing_version`, `training_eligible`, `rag_eligible`, `quality_score`.

---

## 3. GKDS Domain Taxonomy (Phase 2.1–2.7)

| Section | Category / Scope | Quality & Provenance Rules |
| :--- | :--- | :--- |
| **2.1 General Language & Web** | Wikipedia EN/ID, Wikidata, Wikibooks/Wikisource/Wikivoyage, FineWeb/FineWeb-Edu, CulturaX/OSCAR/mC4, Indo4B, NusaX | Never assume commercial eligibility; enforce language, PII, spam, and toxicity filtering before promotion. |
| **2.2 Instruction & Dialogue** | FLAN, OpenAssistant, Dolly, Aya, OpenHermes, UltraChat + Bilingual ID/EN set | Reject prompt-only items; deduplicate instructions; separate `single_turn` vs `multi_turn` while preserving role ordering. |
| **2.3 Factual QA** | Natural Questions, TriviaQA, SQuAD, TyDi QA, MKQA, XQuAD, Belebele | Normalized to `GKDSFactualQARecord` (`id`, `language`, `question`, `context`, `answer`, `source`, `source_url`, `license`, `split`, `quality_score`). Fabricated URLs rejected. |
| **2.4 Math & Reasoning** | GSM8K, MATH, MetaMathQA, NuminaMath | Validate numerical answer and trace consistency; keep held-out benchmark questions isolated. |
| **2.5 Science & Education** | STEM, earth/space science, medicine/public health, economics, history, philosophy | Preserves attribution; medical material automatically tagged `educational_only_medical_info` (never clinical diagnosis). |
| **2.6 CS & Programming** | CodeSearchNet, StackExchange, The Stack v2, language docs | Scrubs secrets/private keys/credentials and malware artifacts; separates `code_generation` from `code_understanding`. |
| **2.7 Indonesian National Knowledge** | BPS, `data.go.id`, JDIH, BRIN, BMKG, BIG, Kemdikbud (all 10 national sectors) | Enforces `GKDSIndonesianNationalRecord` (`original_publisher`, `original_url`, `publication_date`, `retrieval_date`, `document_version`, `license_or_legal_basis`, `content_hash`, `geographic_scope`); blocks social-media/unattributed sources. |

---

## 4. Experimental Mixture Strategy (`gkds-experimental-v2.8`)

| GKDS Category | Target Share | Primary Purpose |
| :--- | :---: | :--- |
| `general_high_quality_text` | `30%` | Fluency & natural prose construction |
| `indonesian_language_knowledge` | `20%` | Bahasa Indonesia grammar & national context |
| `english_language_knowledge` | `15%` | English comprehension & technical vocabulary |
| `instruction_conversation` | `15%` | Role alignment & instruction following |
| `science_education` | `8%` | Scientific & educational concepts |
| `mathematics_reasoning` | `5%` | Step-by-step arithmetic & logical deduction |
| `programming_technical` | `5%` | Algorithms, data structures & APIs |
| `multilingual_other` | `2%` | Nusantara regional & cross-lingual alignment |
