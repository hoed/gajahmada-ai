# GNNM General Knowledge Corpus (`v1.1` — `25,294` Validated Records)

## Directory Layout (`datasets/gnnm_general_knowledge/`)
Strict physical separation between raw, intermediate, final splits, quarantine, manifests, and reports:
- `raw/` — Unmodified ingested source dumps (`raw_corpus.jsonl`)
- `processed/`, `normalized/`, `deduplicated/`, `validated/` — Intermediate & validated canonical artifacts (`validated_corpus_v1.1.jsonl`)
- `train/`, `validation/`, `test/` — Canonical entity-grouped `90% / 5% / 5%` splits (`train_v1.1.jsonl`: `22,718`, `validation_v1.1.jsonl`: `1,202`, `test_v1.1.jsonl`: `1,374`) shared by `GNNM-Tiny-01` and `BumbleCore-12M`
- `quarantine/` — Rejected/disputed records (unapproved license, PII, missing provenance, malformed, `DISPUTED` contradictions — never included in `train`)
- `manifests/v1.1.json` — Canonical SHA-256 hashes (`c028c716...`), license inventory (`CC-BY-SA-4.0`: `25,000`, `Apache-2.0`: `294`), domain/language distributions (`70.3%` ID / `29.7%` EN), dedup & zero-leakage reports
- `reports/` — Machine-readable quality, leakage, and real checkpoint evaluation JSON reports

## 12 Required Knowledge Domains (12/12 Populated)
1. `language_and_linguistics` (`2,759`) · 2. `geography` (`3,630`) · 3. `history` (`3,829`) · 4. `science` (`1,171`) · 5. `mathematics` (`563`) · 6. `technology_and_computing` (`745`) · 7. `economics` (`986`) · 8. `society_and_culture` (`862`) · 9. `government_and_civics` (`2,373`) · 10. `general_health_education` (`664`) · 11. `everyday_general_knowledge` (`7,559`) · 12. `logical_and_analytical_reasoning` (`153`).

## Rebuilding the Corpus (`v1.1`, Fail-Fast, Zero Silent Fallback)
```bash
.venv312/bin/python scripts/build_shared_corpus_v1_1.py
```
