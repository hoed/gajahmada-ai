# GajahMada AI — Native RAG Integration & Distributed Model Registry Architecture (v2.8)

**Core Modules:** [`gajahmada_ai/knowledge/`](../gajahmada_ai/knowledge/) (`interfaces.py`, `retriever.py`, `context_builder.py`, `controller.py`), [`gajahmada_ai/reasoning/inference.py`](../gajahmada_ai/reasoning/inference.py), [`gajahmada_ai/neural/distributed_registry.py`](../gajahmada_ai/neural/distributed_registry.py), [`gajahmada_ai/api/platform_routes.py`](../gajahmada_ai/api/platform_routes.py)

---

## 1. Two-Layer Knowledge Architecture

```text
User Query + KnowledgeAccessContext (RBAC + Org/Agent/Visibility)
       │
       ├──► HybridKnowledgeRetriever
       │      ├── Existing FAISS / SQLite WAL External Knowledge + Persistent Memory + KG Boosts
       │      ├── KnowledgeAccessPolicy (Fail-Closed Authorization BEFORE Scoring)
       │      ├── SHA-256 Content Hash + Deduplication
       │      ├── SourceRegistry Trust Scoring (REVOKED/REJECTED Suppressed)
       │      ├── Temporal Freshness Decay & Staleness Detection (`stale_after_days`)
       │      └── Reranking (Term Coverage + Exact Phrase + Trust + Freshness)
       │
       ├──► HybridKnowledgeController & ContradictionDetector
       │      ├── Conflicts Checked Across Retrieved Pairs
       │      └── TokenBudgetContextBuilder (<untrusted_retrieved_data> Isolation)
       │
       └──► GNNMKnowledgeAdapter (Grounded Answer & Citation Integrity)
              ├── Relevant Query-Overlap & Confidence Gate (`INSUFFICIENT_EVIDENCE` Abstention)
              ├── Stale & Conflict Escalation (Never Presents Stale/Unverified Claims as Fact)
              ├── Citation Verifier (`[idx]`, `source_id=...`, URLs Checked vs Included Sources)
              └── Separate Reporting: `retrieval_quality` vs `generation_quality`
```

---

## 2. Preserving Existing Infrastructure
Per GajahMada 2.8 architectural rules, all working retrieval subsystems remain intact and additive:
- **Local FAISS (`FaissLocalProvider`, `FaissArtifactProvider`)**, **SQLite WAL (`HybridKnowledgeRetriever`)**, **5-Tier Memory (`MemoryManager`)**, **Supabase `pgvector`**, and **`CognitiveReasoningPipeline`** are preserved untouched.
- Temporal freshness, `SourceRegistry` trust scoring, reranking, and citation verification augment the shared `HybridKnowledgeRetriever` / `HybridKnowledgeController` / `GNNMKnowledgeAdapter` / `HybridInferenceCombiner` chain.

---

## 3. Grounding, Citation Integrity & Safeguards (Phase 6)
1. **Prompt-Injection Isolation:** Retrieved text enters strictly inside `<untrusted_retrieved_data>` after `_INJECTION_PATTERNS` sanitization.
2. **Insufficient-Evidence Abstention (`grounded_mode=True`):** If zero verified non-stale records pass relevance overlap and `min_grounded_score`, the adapter refuses to guess and emits an Indonesian or English insufficient-evidence statement (`verification_status="INSUFFICIENT_EVIDENCE"`, `insufficient_evidence=True`).
3. **Anti-Fabricated Citations (`verify_citations_against_evidence`):** Every bracket citation (`[1]`, `[DOC-99]`), `source_id=...` reference, or URL emitted by generation is checked against `included_sources`. Unmatched citations are stripped and recorded under `fabricated_citations_detected`.
4. **Stale & Contradictory Sources:** Expired/stale documents decrement freshness, trigger `stale_warnings`, and fail current groundedness if no fresh corroboration exists; contradictory evidence flips status to `CONTRADICTED`.

---

## 4. Phase 8 Sovereign Distributed Model Registry API

Implemented in [`gajahmada_ai/neural/distributed_registry.py`](../gajahmada_ai/neural/distributed_registry.py) and mounted on Vercel-compatible [`platform_routes.py`](../gajahmada_ai/api/platform_routes.py):

- **14-Field `DistributedModelDescriptor`:** `model_id`, `model_name`, `version`, `architecture`, `parameter_count`, `tokenizer_hash`, `model_weight_hash`, `supported_languages`, `supported_capabilities`, `context_length`, `inference_endpoint`, `hardware_requirements`, `node_identity`, `readiness_status`.
- **Cryptographic & Policy Enforcement:**
  - Signs advertisements with `NodeIdentity` Ed25519 keys and verifies remote advertisements prior to acceptance.
  - Validates endpoint URLs against SSRF (`validate_peer_url`).
  - Explicitly rejects centralized third-party commercial LLM APIs (`openai`, `gemini`, `claude`, `anthropic`, `cohere`, `bedrock`, etc.).
  - `validate_artifact_before_load()` checks on-disk `tokenizer.json` and `model.safetensors`/`model.pt` SHA-256 hashes before loading weights.
- **Control-Plane Endpoints (Zero `torch` Dependency, `VERCEL=1` Compatible):**
  - `GET /api/v2/platform/models/distributed` (query filters: `language`, `capability`, `readiness_status`, `min_context_length`)
  - `POST /api/v2/platform/models/distributed/advertise` (requires `learning:approve` RBAC)
  - `POST /api/v2/platform/models/distributed/discover` (requires `learning:approve` RBAC, verifies peer signatures)
  - `GET /api/v2/platform/gkds` (exposes GKDS standard, mixture weights, live registry summary, and JSON reports)
