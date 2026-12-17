# OptiCore-1B Resilience Dataset v0.2.0

## Contents
- `opticore1b_resilience_train.jsonl`: 68,000 synthetic training examples.
- `opticore1b_resilience_eval.jsonl`: 20 held-out evaluation questions.
- `MANIFEST.json`: counts, schema, topic distribution, provenance, safety scope, and SHA-256 hashes.

## Training alignment
The inspected OptiCore training pipeline builds `DATASET_STREAMS`, filters datasets through the PostgreSQL `DatasetGovernanceRegistry`, then uses `MultiCategoryStreamingMixer` and `CategoryTokenPacker`. This dataset is JSONL and each training record has a plain-text `text` field.

It is **not yet wired into the trainer**. Integration requires:
1. Implement a JSONL stream factory that yields only each training row's `text`.
2. Register a stable dataset ID, provenance, license, and approval status in the existing governance registry.
3. Add the stream to `DATASET_STREAMS` with a deliberately low initial sampling weight.
4. Confirm the category is supported by the packer and metrics; otherwise map to an existing supported category or update code only after tests.
5. Keep `opticore1b_resilience_eval.jsonl` completely out of training and validation stream mixing.
6. Tokenize with the exact `GNNMBPETokenizer`, count tokens, inspect sequence truncation, deduplicate against existing data, and run a smoke test.

## Suggested stream metadata
- key: `opticore_resilience_v020`
- source ID: stable dataset ID approved in PostgreSQL governance
- format: JSONL UTF-8
- text field: `text`
- initial weight: 0.02-0.05 (normalized mixer weight, subject to ablation)
- category: map to an existing supported category; do not invent a category without updating packer metrics/tests.

## Limitations and quality controls
- The 68,000 examples are generated from controlled templates and combinations. They are not 68,000 independently written expert demonstrations.
- Before training, run exact and near-duplicate detection, factual/security review, tokenizer token-count analysis, license/provenance checks, and a sample review by a qualified security engineer.
- This dataset teaches reasoning patterns and concepts; it does not itself grant runtime access, create autonomous capabilities, or prove cyber-defense effectiveness.
- Keep model weights unchanged until a separate training run is approved and evaluated.
