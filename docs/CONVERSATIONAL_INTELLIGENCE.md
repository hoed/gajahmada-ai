# GajahMada AI — Conversational Intelligence Architecture (Release 2.6)

This document describes how GajahMada AI transforms its backend reasoning and retrieval pipeline into a context-aware conversational assistant while preserving its native `GNNM` / BumbleCore inference architecture, Knowledge Engine provenance, and distributed node design.

---

## 1. End-to-End Request Lifecycle

```mermaid
flowchart LR
    A["User Message<br/>(prompt, session_id, history)"] --> B["Intent Classifier<br/>(10 Intents)"]
    B --> C["Conversation Memory<br/>(Follow-Up Resolution & Context)"]
    C --> D{"Intent Requires<br/>Knowledge?"}
    D -->|"Yes"| E["Knowledge Engine<br/>(RAG + Evidence Validation)"]
    D -->|"No"| F["Skip Encyclopedia Retrieval"]
    E --> G["BumbleCore Native Inference<br/>(Local or Remote Gateway)"]
    F --> G
    G --> H["Native Output Quality Gate<br/>(Accept or Honest Fallback)"]
    H --> I["Response Composer<br/>(Natural Prose + Separated Sources)"]
    I --> J["API Response & UI<br/>(Answer + Collapsible Sources + Diagnostics)"]
```

- **Strict `NATIVE_ONLY` Mode:** When `GAJAHMADA_INFERENCE_MODE=NATIVE_ONLY`, the pipeline skips external knowledge retrieval and dialogue templates, returning either raw native BumbleCore output or an explicit `NATIVE_MODEL_UNAVAILABLE` status.
- **Backward Compatibility:** Passing `"response_style": "legacy"` on `POST /ai/chat` preserves the original encyclopedia formatting without altering existing API fields (`block_index`, `task_hash`, `signature`, `capabilities_used`, `verification_status`).

---

## 2. Intent-Based Response Routing (`gajahmada_ai/conversation/intents.py`)

Every incoming message is classified into one of 10 response-strategy intents (Indonesian and English):

| Intent | Knowledge Retrieval | Strategy |
| :--- | :---: | :--- |
| `CASUAL_CONVERSATION` | No | Short, natural dialogue acts (greetings, thanks, farewells) without Wikipedia/RAG lookups. |
| `FACTUAL_QA` | Yes | Direct answer first, grounded in Knowledge Engine evidence, concise by default. |
| `EXPLANATION` | Yes | Accessible explanation with detail scaled to the question. |
| `FOLLOW_UP` | Yes | Resolves pronouns (`dia`, `itu`, `he`, `she`, `that`) and `-nya` clitics against session history. |
| `REASONING` | No | Deterministic symbolic math/logic evaluation (`SymbolicReasoner`) before neural generation. |
| `CREATIVE_WRITING` | No | Uses coherent native generation when available; declines honestly instead of forcing retrieval. |
| `SUMMARIZATION` | No | Extractive sentence-centrality summary of user-provided text when native generation is unavailable. |
| `TRANSLATION` | No | Uses coherent native generation when available; declines honestly rather than fabricating translations. |
| `TECHNICAL_ASSISTANCE` | No | Preserves code/structured formatting when coherent native generation is available; declines honestly otherwise. |
| `KNOWLEDGE_SEARCH` | Yes | Structured knowledge retrieval with source provenance. |

---

## 3. Conversation Memory (`gajahmada_ai/conversation/memory.py`)

Short-term dialogue memory (`ConversationMemoryStore`) is strictly isolated from the Knowledge Engine (`LocalKnowledge` / `external_knowledge.db`) and the 5-tier persistent `MemoryManager`:

- **Session Isolation:** Keyed by `SHA-256(actor | session_id)` with LRU + TTL eviction; sessions are never written to RAG or shared across users.
- **Stateless Serverless Support:** Clients on Vercel can resend recent `history` alongside `session_id` to seed an empty in-memory session transparently.
- **Follow-Up Resolution:** Tracks both user entities and answer entities (so *"Siapa manusia pertama di luar angkasa?"* → *"Kapan dia terbang?"* resolves `dia` to `Yuri Gagarin`), while ensuring casual turns (*"Terima kasih"*) never overwrite the active antecedent.
- **Context Window & Summarization:** Selects recent and lexically relevant turns within a character budget and summarizes older turns automatically when conversations grow long.

---

## 4. Native Generation Quality Gate & Honest Provenance (`quality.py`, `composer.py`)

The published `GNNM-BumbleCore-300M` checkpoint (`global_step = 60`, ~0.12% of the 3.28B target token budget) verifies end-to-end native inference mechanics, but is **not yet converged** for open-ended conversation.

To prevent incoherent early-checkpoint output from overriding verified knowledge:
- `assess_generation_quality()` evaluates function-word dominance, token/trigram repetition, sentence termination, and grounding overlap.
- When native output fails the gate, the system falls back cleanly to verified knowledge/rules (or an honest decline for generative-only/unknowable prompts) while transparently reporting:
  - `capabilities_used.neural_used_in_this_call: true` (inference actually ran),
  - `capabilities_used.native_output_accepted: false`, and
  - `native_bumblecore_generated: false` with the exact `answer_origin` (`rule_based_fallback`, `knowledge_evidence`, `symbolic_engine`, `dialogue_act`, `extractive_summary`, or `unavailable`).

---

## 5. `fka/prompts.chat` Instruction Resource & Evaluation (`prompts_chat.py`, `evaluation.py`)

- **Prompt-Only Pool:** `scripts/prepare_prompts_chat.py` ingests `fka/prompts.chat` (`CC0-1.0`, pinned revision `bac07e1fb14ece2b309260a7cafbd22ec32b1921`) strictly as prompt-only instruction patterns and constraint-based evaluation cases (`sft_ready: false`, `response: null`).
- **Curated SFT Seed:** `datasets/conversational/curated_sft_seed.jsonl` stores 32 hand-written Indonesian & English instruction-response examples covering all 10 intents and multi-turn follow-ups, with explicit `license` and `provenance` metadata on every row.
- **Evaluation Harness:** `scripts/eval_conversational.py` compares `legacy_fallback`, `conv_fallback`, `legacy_native_poor`, `conv_native_poor`, `conv_no_retrieval`, and optional live native gateway (`--gateway-url`) across relevance, naturalness, instruction compliance, context retention, honesty, and provenance.

---

## 6. UI Presentation (`interface/html/app.js`, `interface/html/platform.js`)

- Answers render as clean paragraphs without mandatory encyclopedia headings or inline reference footers.
- Source URLs appear in an optional collapsible **`Sumber (N)`** `<details>` element.
- Ed25519 verification, block index, `task_hash`, `answer_origin`, and `capabilities_used` remain accessible inside a collapsible **`Diagnostik node`** panel (expanded automatically in diagnostic mode `?diag=1`).
