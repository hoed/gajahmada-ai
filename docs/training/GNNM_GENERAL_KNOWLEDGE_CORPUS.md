# GNNM General Knowledge Corpus (`v1.0`)

## Directory Layout (`datasets/gnnm_general_knowledge/`)
Strict physical separation between raw, intermediate, final splits, quarantine, manifests, and reports:
- `raw/` — Unmodified ingested source dumps (`raw_corpus.jsonl`)
- `processed/`, `normalized/`, `deduplicated/`, `validated/` — Intermediate & validated canonical artifacts
- `train/`, `validation/`, `test/` — Canonical entity-grouped `90% / 5% / 5%` splits shared by `GNNM-Tiny-01` and `BumbleCore-12M`
- `quarantine/` — Rejected records (unapproved license, PII, missing provenance, malformed)
- `manifests/v1.0.json` — SHA-256 hashes, license inventory, domain/language distributions, dedup & leakage reports
- `reports/` — Machine-readable quality and leakage audit JSON reports

## 12 Required Knowledge Domains
1. `language_and_linguistics` 2. `geography` 3. `history` 4. `science` 5. `mathematics` 6. `technology_and_computing` 7. `economics` 8. `society_and_culture` 9. `government_and_civics` 10. `general_health_education` 11. `everyday_general_knowledge` 12. `logical_and_analytical_reasoning`.

## Rebuilding the Corpus
```bash
python3 scripts/prepare_gnnm_shared_corpus.py --output-root ./datasets/gnnm_general_knowledge --version 1.0
```
