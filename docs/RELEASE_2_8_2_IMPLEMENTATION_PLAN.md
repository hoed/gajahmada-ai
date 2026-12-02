# GAJAHMADA AI RELEASE 2.8.2 — IMPLEMENTATION PLAN

**Date:** 2026-12-02

## Execution Phases
1. **Phase 1 — Diagnosis & Planning:** Complete.
2. **Phase 2 — Fix CI Regressions & Offline Test Contamination:**
   - Add `tests/conftest.py` setting `GAJAHMADA_AWI_OFFLINE=1` by default for unit/integration tests (individual AWI tests opt in via explicit mock adapters/transports).
   - Respect `GAJAHMADA_AWI_OFFLINE=1` in `AWIOrchestrator` / `AWISearchEngine` so offline tests never hit live external websites.
   - Guard `/ai/chat` so AWI never overwrites an already-verified high-relevance internal/world-facts answer (`relevance_score >= 0.65`) or a detected unanswerable/future question.
3. **Phase 3 — AWI Intelligence Reliability:**
   - Upgrade `AWIQueryRouter` (`router.py`) with `question_type` (`WHO`, `WHAT`, `WHERE`, `WHEN`, `WHY`, `HOW`, `CURRENT`, `HISTORICAL`, `TECHNICAL`, `LOCAL`, `FOLLOW_UP`) and **unanswerable / future-year (`> current_year`) / fictional-entity detection** (`is_unanswerable=True` -> `ABSTAIN_UNANSWERABLE`).
   - Upgrade `AWISourceValidator` (`validator.py`) with entity/answer-type matching and explicit 5-axis verification status (`identity_verified`, `signature_verified`, `data_integrity_verified`, `source_validated`, `fact_corroborated`).
   - Upgrade `AWIEvidenceFusion` & `AWIAnswerGenerator` (`fusion.py`) with direct answer candidate extraction (no raw paragraph concatenation), incoherence detection + controlled retry + honest abstention.
4. **Phase 4 — Universal Wallet Connectivity (GIP-ID 1.1):**
   - Expose `GET /api/v2/gip-id/config` returning non-secret public config (`walletconnect_configured`, `walletconnect_project_id` from `GAJAHMADA_WALLETCONNECT_PROJECT_ID` env var, `supported_chains`, `domain`).
   - Integrate official `@walletconnect/ethereum-provider` (ESM CDN loader when `walletconnect_project_id` is configured, with graceful fallback notice if unconfigured — never hardcoded!) alongside EIP-6963 & EIP-1193 injected providers in `interface/html/app.js` & `index.html`.
   - Implement full session lifecycle (`connect`, `disconnect`, `reconnect`, `accountsChanged`, `chainChanged`, backend `GET /api/v2/gip-id/session` verification, `POST /api/v2/gip-id/logout`, copy address, shortened `0x1234...ABCD` display).
5. **Phase 5 & 6 — Persistent Sessions, Database Migrations & GIP-ID Node Identity:**
   - Add `gajahmada_ai/storage/migrations/002_gip_id_sessions.sql` & update `supabase/schema.sql` for persistent `gip_id_sessions` & `gip_id_nodes` with RLS.
   - Add Supabase session sync + SQLite WAL fallback in `GajahMadaIdentityRegistry`, idempotent `register_node()`, `logout_session()`, and `POST /api/v2/gip-id/nonce`, `GET /api/v2/gip-id/session`, `POST /api/v2/gip-id/logout`, `GET /api/v2/gip-id/wallets`.
6. **Phase 7 — Model & Agent Provisioning Policies:**
   - Support `MANUAL`, `AUTOMATIC`, and `HYBRID` (default) provisioning policies in `GajahMadaIdentityRegistry.provision_model_for_node(...)` and `DistributedModelRegistry`.
7. **Phase 8 & 9 — Security/E2E Tests, `.env.example`, & Release 2.8.2 Docs:**
   - Add `tests/release_282/test_release_282_matrix.py` covering all AWI, Wallet, Node, Provisioning, and Security test cases.
   - Run full pytest CI suite + JS syntax checks, update `.env.example`, `CHANGELOG.md`, and `docs/RELEASE_2_8_2_TEST_REPORT.md`.
