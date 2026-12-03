# GNNM Shared Knowledge Dataset License Policy (`v1.0`)

## 1. Core Licensing Principle
No dataset is automatically eligible for training merely because it is downloadable from Hugging Face or the public web. Every source entering `GNNM General Knowledge Corpus v1.0` MUST pass explicit license allowlist and provenance validation.

## 2. Approved License Allowlist
| License Identifier | Commercial / Open-Source Compatible | Attribution Required | Status |
| :--- | :---: | :---: | :--- |
| `CC0-1.0` / `Public Domain` | Yes | Optional | **ALLOWED** |
| `MIT` | Yes | Yes | **ALLOWED** |
| `Apache-2.0` | Yes | Yes | **ALLOWED** |
| `BSD-2-Clause` / `BSD-3-Clause` | Yes | Yes | **ALLOWED** |
| `CC-BY-4.0` / `CC-BY-3.0` | Yes | Yes | **ALLOWED** |
| `CC-BY-SA-4.0` / `CC-BY-SA-3.0` | Conditional (Share-Alike) | Yes | **ALLOWED_WITH_ATTRIBUTION** |
| `ODbL-1.0` / `Open-Government-ID` | Yes | Yes | **ALLOWED_WITH_ATTRIBUTION** |

## 3. Quarantined / Blocked Licenses
- `UNKNOWN`, `REVIEW_REQUIRED`, `ALL_RIGHTS_RESERVED`, `PROPRIETARY`, `CC-BY-NC-*`, `CC-BY-ND-*`, `GPL-*` (incompatible with Apache-2.0 distribution without review) → automatically routed to `datasets/gnnm_general_knowledge/quarantine/`.
- Synthetic QA records MUST be tagged `is_synthetic: true`, NEVER promoted to `VERIFIED` without supporting source provenance, and linked to their parent source IDs.
