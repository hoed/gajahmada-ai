# GNNM General Knowledge Benchmark (`v1.0`)

- **Implementation:** `gajahmada_ai/gnnm/shared_knowledge/benchmark.py`
- **Independence Guarantee:** Held-out Static & Temporal questions verified to have zero overlap with `datasets/gnnm_general_knowledge/train/train.jsonl`.
- **Two Benchmark Suites:**
  - **Static Benchmark:** Stable factual knowledge, bilingual ID/EN language, geography, history, science, mathematics, technology, economics, civics, health, everyday knowledge, and deductive reasoning.
  - **Temporal Benchmark:** Snapshot-dated facts (`2026-12-03`) plus unanswerable future/private/fictional abstention items.
- **Metrics Reported Independently per Model:** Exact Match, Normalized Exact Match, F1, Semantic Correctness, Answer Relevance, Evidence Support, Hallucination Rate, Abstention Precision & Recall, Domain Accuracy, Language Accuracy, Validation Loss, and Generalization Gap.
