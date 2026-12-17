# Changelog

All notable changes to **GajahMada AI** are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [3.1.0] - 2026-12-18 — Full AI Training Platform, GQSA PQC Agility, P0 Hardening & OptiCore-1B Independent HF Space

### Added
- **Multi-Compute Training Orchestrator (`gajahmada_ai/learning/orchestrator.py`, `worker_client.py`, `api/orchestrator_routes.py`, `storage/migrations/015_training_orchestrator.sql`):** Added persistent GPU worker registry (`compute_workers`), job queue (`training_jobs`), monotonic `fencing_token` job leases (`training_job_leases`), expired lease reaper, worker revocation (`revoke_worker`), job cancellation (`cancel_job`), experiment metrics tracking (`training_experiment_metrics`), Admin UI tab (`10. Training Orchestrator` in `interface/html/developer.js`), and external worker client integration in `scripts/train_opticore_1b_local.py`, `scripts/colab_train_opticore_1b.py`, and `scripts/train_opticore_1b_windows.ps1`.
- **GQSA Post-Quantum Crypto Agility & Signed Manifests (`gajahmada_ai/security/gdpacs/pqc.py`, `__init__.py`):** Added `SLH_DSA_SHA2_128S`, `HybridSignatureAdapter`, `HybridKEMAdapter`, honest `detect_pqc_provider_status()` (`quantum_safe_claim: False` unless a vetted native FIPS 203/204/205 provider is active), `KeyRevocationError`, `sign_artifact_manifest()`, `verify_artifact_manifest()`, and `POST /api/v2/admin/training/manifests/verify`.
- **Independent Hugging Face Docker Space for OptiCore-1B (`deploy/hf-space-opticore-1b/`):** Added multi-stage Rust Candle `Dockerfile`, fail-closed `start.sh` downloading `Hoedhud/GNNM_opticore_1b`, and deployment `README.md`.
- **Persistent Cloudflare Webhook Replay Protection (`014_g_idfas_security.sql`, `security/g_idfas/storage.py`, `cloudflare.py`):** Added `webhook_replay_nonces` table and `check_and_record_webhook_replay()` so replay detection persists across serverless cold starts.

### Changed
- **P0 Security Hardening (`rust/opticore-engine/src/server.rs`, `gajahmada_ai/developer/auth.py`):** Enforced fail-closed Bearer auth (`401 AUTH_NOT_CONFIGURED`) with constant-time comparison in Rust `opticore-engine` (unless `OPTICORE_ALLOW_INSECURE_NO_AUTH=1` is explicitly set for local dev), and removed hardcoded static `_session_pepper()` fallback in production (`503 SESSION_PEPPER_MISSING`).
- **Documentation Consolidation (`docs/`):** Moved non-root-essential `.md` reports and specifications into `docs/` (keeping `README.md`, `SECURITY.md`, `CHANGELOG.md`, and `ARCHITECTURE.md` at repository root) and synchronized all documentation to **v3.1.0**.

---

## [3.0.0] - 2026-12-15 — OptiCore-1B Rust Inference Engine, 300M→1B Intelligence Upcycling & Ecosystem Integration

### Added
- **OptiCore-1B Rust Inference & Serving Engine (`rust/opticore-engine/`):** Added a lightweight native Rust inference and HTTP serving engine (`candle-core` + `candle-nn` + `axum`) featuring zero-copy `mmap` `safetensors` loading, native `GNNMBPETokenizer` (`gnnm-bpe-v1`) compatibility, KV-cached causal self-attention with GQA, interleaved RoPE, RMSNorm, SwiGLU, Bearer token authentication (`GAJAHMADA_INFERENCE_KEY_OPTICORE_1B`), and `/health`, `/v1/generate`, and `/v1/chat/completions` endpoints.
- **Function-Preserving Weight Upcycling (`scripts/upcycle_bumblecore_to_opticore_1b.py`):** Transfers learned representations from `GNNM-BumbleCore-300M` (`d_model=1024, d_ff=2816, vocab_size=32000`) into `GNNM-OptiCore-1B` (`1,057,581,056` parameters: `d_model=2048, n_layers=22, n_heads=16, n_kv_heads=4, d_ff=5632, max_seq_len=4096, vocab_size=32000`) while preserving direct tokenizer compatibility.
- **Additive Ecosystem Integration (`gajahmada_ai/neural/router.py`, `developer/`, `api/v1_gateway_routes.py`, `arbitration/`):** Registered `opticore-1b-gateway` (`GAJAHMADA_INFERENCE_URL_OPTICORE_1B`), Developer Portal catalog & billing entry `gnnm-opticore-1b`, dedicated `POST /v1/models/gnnm-opticore-1b/chat/completions` and `GET /v1/models/gnnm-opticore-1b` routes, and U-UAAE `UniversalModelRegistry` / `DEFAULT_CALIBRATION_PROFILES` entries without altering existing BumbleCore 12M/20M/300M behavior or Vercel serverless bundle limits.
- **Documentation (`docs/OPTICORE_1B_RUST_GUIDE.md`, `README.md`, `docs/DEVELOPER_API_GUIDE.md`, `docs/FEATURES.md`, `docs/VERCEL_DEPLOYMENT_GUIDE.md`):** Added build, upcycling, serving, and Vercel integration documentation for GajahMada 3.0.

### Changed
- **Aligned `OPTICORE-1B` / `GNNM-04-1B` `vocab_size` to `32000` (`gajahmada_ai/gnnm/config.py`):** Enables seamless weight upcycling and 100% shared `GNNMBPETokenizer` compatibility with `BumbleCore-300M`.
- **PostgreSQL Registry URL Auto-Normalization (`gajahmada_ai/gnnm/governance.py`, `notebooks/colab_train_bumblecore_300m.ipynb`):** Automatically percent-encodes special characters (e.g. `#`, `@`) in database passwords and disables extra private Hugging Face `-recovery` / `-training-lock` dataset repos by default.

---

## [Unreleased]

### Fixed
- **Ingestion deduplication no longer permanently blocks a document (`gajahmada_ai/knowledge/ingestion.py`, `retriever.py`, `source_registry.py`):** `ingest_text()` registers a source before embedding its chunks, and deduplication matched the SHA-256 hash alone. An ingest interrupted between registration and indexing left a registry entry with zero chunks, so every later attempt returned `DUPLICATE_SKIPPED` and the document could never be indexed again. Deduplication now requires the source to own indexed chunks (`count_records_for_source`); orphan registry entries are discarded via the new `SourceRegistry.discard()` and re-ingested. Covered by `tests/knowledge/test_ingestion_dedup_repair.py`.
- **Test suite no longer writes to live infrastructure (`tests/conftest.py`, `gajahmada_ai/storage/supabase_store.py`, `gajahmada_ai/api/server.py`):** The suite previously connected to the Supabase production registry instead of per-test temp databases. Three causes: (1) `load_dotenv_file()` injected the developer `.env` (including a live `DATABASE_URL`) into every test process and had no `PYTEST_CURRENT_TEST` guard; (2) `GUNEPersistentStore` preferred an ambient PostgreSQL URL over its explicit `db_path` argument, so `db_path=tmp_path/...` was ignored; (3) without `GAJAHMADA_DATA_DIR` the suite shared the repository's real `knowledge_store/`. Both `.env` loaders now honour `GAJAHMADA_DISABLE_DOTENV`, and `tests/conftest.py` disables `.env` loading, strips ambient registry configuration, redirects `GAJAHMADA_DATA_DIR` to a throwaway directory, and fails fast if an ambient PostgreSQL URL is present. Result: **`484 passed, 27 skipped, 0 failed`** (previously `8 failed, 470 passed`).

### Added
- **`docs/TEST_ENVIRONMENT_ISOLATION.md`:** Authoritative reference for the isolation invariant, the failure analysis, the guard rails, and the verification procedure.
- **`scripts/cleanup_test_data_20261210.sql`:** One-off, single-transaction cleanup for rows written by pre-fix test runs (fixed test deployment IDs, test `runtime_control_audit` rows, runtime-control version drift). Aborts if any targeted enrollment is `ACTIVE` and leaves genuine data untouched.
- **`GAJAHMADA_DISABLE_DOTENV` environment variable:** Skips `.env` loading entirely. Documented in `.env.example`; set automatically by the test suite.

### Changed
- **Documentation synchronized with current state:** README verified-test figures and isolation guarantees, whitepaper maturity boundaries (EN/ID), roadmap release header, production-readiness report, and Vercel deployment guide (`DATABASE_URL` precedence over `GAJAHMADA_REGISTRY_DB_PATH`).
- **Security posture note:** local `.env` should be `0600` (`chmod 600 .env`); the generated `knowledge_store/admin_api.key` was already `0600`.

---

## [2.9.1] - 2026-12-07 — Unified Survival Core × Bitcoin Resilience, GDPACS, GUNE Universal Node Enrollment & 3D Brain UI

### Added & Hardened
- **GUNE Universal Node Enrollment (`gajahmada_ai/enrollment/`, `api/gune_routes.py`, `migrations/005_gune_universal_node_enrollment.sql`):** Added automatic fork enrollment (`AUTOMATIC` policy, `ALL — CAPABILITY-BASED` contribution) across Vercel, local, server, GPU, and cloud deployments. Includes 11-state persistent enrollment machine, single-use atomic Ed25519 challenge-response, fork provenance tiers, signed 7-category `CapabilityManifest` with anti-spoofing quarantine, `GUNEPersistentStore` (SQLite WAL + pooled PostgreSQL), `VercelNodeAdapter` + `FileBackedVault`, GIP/2.0 per-operation authorization (`api/v2_routes.py`), `/api/v2/nodes/{enroll,challenge,verify,status,history,heartbeat,jobs/ack,capabilities,credential/renew,credential/revoke,suspend,reactivate}`, dashboard **`UNIVERSAL NODES (GUNE)`** tab & enrollment wizard (`interface/html/index.html`, `gdpacs.js`), A–G security/integration tests (`tests/enrollment/test_gune_suite.py`), 3-process live HTTP multi-node test (`tests/enrollment/test_gune_multinode_live.py`), and 12 GUNE architecture/operator guides.
- **GajahMada Dynamic Pairing & API Credential System (GDPACS, `gajahmada_ai/security/gdpacs/`, `api/gdpacs_routes.py`, `migrations/004_gdpacs_pairing_and_credentials.sql`):** Added ecosystem-wide 10-table pairing & credential authority with credential-type-aware scope isolation (`NODE`, `MODEL`, `SERVICE`, `DEPLOYMENT`, `ADMIN`), fail-closed active registry binding, Ed25519-signed offline claims & policy cache, server-side model health verification, anti-brute-force rate limiting (`429`), query-param credential rejection (`400`), PQC readiness interfaces (`ML-DSA`/`ML-KEM`), and feature-flagged rollback (`GAJAHMADA_GDPACS_ENABLED=false`).
- **3D Luminous Brain Network & Dashboard Fixes (`interface/html/app.js`, `interface/html/index.html`):** Replaced the Home & Dashboard 3D network with an anatomical luminous cyan 3D Brain Network that rotates gently at idle and pulses every node while accelerating during question processing; fixed `openModal('modal-btc-hybrid')` so the **`₿ BITCOIN`** modal opens reliably.
- **Unified Training Survival Core & Bitcoin Integration Bridge (`gajahmada_ai/integration/`, `gajahmada_ai/bitcoin/anchoring.py`):** Added `UnifiedTrainingSurvivalCore`, `ModelTrainingAdapterRegistry`, `BitcoinIntegrationBridge`, persistent retry queue, `BitcoinProofVerifier`, extended 38-byte `GMA1` `OP_RETURN` codes, and `require_independent_eval` gate in `CollaborativeTrainingCoordinator`.
- **Google Search Console Public Verification (`google911ef45bbcb1db67-1.html`, `vercel.json`, `api/server.py`):** Added public `GET`/`HEAD` routes and Vercel static/route configuration for `google911ef45bbcb1db67-1.html` and `google911ef45bbcb1db67.html`.

---

## [2.9.0] - 2026-12-06 — Autonomous Collaborative Training, Exact Recovery, Independent Evaluation, Dataset Governance & Production Quality Gates

### Added & Fixed
- **Training-State Recovery (`gajahmada_ai/gnnm/recovery.py`, `trainer.py`, `train.py`, `bumblecore/streaming_loader.py`, `scripts/train_bumblecore_300m_local.py`):** Implemented 20-item `weights_only=True`-safe checkpointing, `AtomicCheckpointManager` (temp staging + `fsync` + SHA-256 `checkpoint_manifest.json` + N-snapshot fallback), O(1) byte-offset & shuffle-buffer stream recovery, and explicit `exact_resume`, `best_effort_resume`, and `weights_only_resume` modes (`TRAINING_RECOVERY_SPEC.md`).
- **Independent Model Evaluation (`gajahmada_ai/gnnm/evaluation/`, `learning/training_pipeline.py`, `bumblecore/gate_evidence.py`):** Fixed train/validation leakage in `train_bumblecore_300m_local.py` & `training_pipeline.py`, fixed Gate E/G key mismatches in `gate_evidence.py`, added Exact/SimHash/8-gram decontamination, and built `IndependentModelEvaluator` across Suites A–G with real PyTorch inference and full numerator/denominator accounting (`MODEL_EVALUATION_PROTOCOL.md`, `MODEL_EVALUATION_REPORT.md`).
- **Dataset License Governance (`gajahmada_ai/gnnm/governance.py`, `data/huggingface/dataset_mixer.py`, `bumblecore/dataset_governance.py`):** Added 22-field SQLite WAL `DatasetGovernanceRegistry` separating legal vs technical statuses, 12-step approval pipeline with human gate, checkpoint-to-dataset lineage, quarantined `sft_local_id_en_v1`, enforced stream license filtering, and fixed `"MIT"` blanket relabeling in `WeightedDatasetMixer` (`DATASET_LICENSE_GOVERNANCE.md`, `DATASET_GOVERNANCE_REPORT.md`).
- **Automatic Collaborative Training (`gajahmada_ai/learning/collaborative.py`, `node_agent.py`, `safetensors_aggregation.py`, `api/collaborative_routes.py`):** Added persistent SQLite WAL `CollaborativeTrainingCoordinator`, autonomous Ed25519 `NodeTrainingAgent`, compressed chunked `.safetensors.gz` transport, 5 aggregation strategies (`fedavg`, `fedprox`, `coordinate_median`, `trimmed_mean`, `validation_weighted`), lease reaping, quarantine + independent validation, and `ContributionTracker`/`AIBlockchain` integration (`COLLABORATIVE_TRAINING_ARCHITECTURE.md`, `COLLABORATIVE_TRAINING_REPORT.md`).
- **Production Model Quality (`gajahmada_ai/gnnm/quality.py`, `arbitration/model_adapter.py`, `learning/model_registry.py`):** Added 12-point `evaluate_12_point_quality_gate()`, 7-dimension `compare_checkpoint_regression()`, 11-stage `ModelReleaseLifecycleManager` with mandatory operator approval & rollback, and fixed `UniversalModelAdapter.load()` (`BumbleCoreInferenceRuntime`) + Safetensors checksum support (`PRODUCTION_MODEL_QUALITY.md`, `PRODUCTION_MODEL_QUALITY_REPORT.md`, `MIGRATION_NOTES.md`). Status produksi `BumbleCore-300M` tetap **`NOT ESTABLISHED`**.

---

## [2.8.4] - 2026-12-03 — Critical Security & Federated Learning Hardening (P0-1 through P0-4)

### Security
- **P0-1 — Two-Layer Bitcoin Node Identity Ownership (`gajahmada_ai/bitcoin/identity_binding.py`, `gajahmada_ai/api/bitcoin_routes.py`):** Enforced Layer-A Ed25519 signature verification over canonical challenge request payloads (`node_id`, `bitcoin_network`, `bitcoin_address`, `challenge_domain`, `proof_scheme`, `rebind`) before issuing Bitcoin challenges, preventing arbitrary `node_id` hijacking. Blocked silent wallet replacement (`409 Conflict`) unless explicitly requested with an Ed25519-signed `rebind=True` and preserved full replacement history.
- **P0-2 — Real Production BIP-322 Simple Verifier (`gajahmada_ai/bitcoin/bip322.py`, `gajahmada_ai/bitcoin/wallet_adapter.py`):** Implemented pure-Python BIP-322 Simple cryptographic verification for `P2WPKH` (SegWit v0 BIP-143 + ECDSA secp256k1) and `P2TR` (Taproot BIP-341 + BIP-340 Schnorr) with pure-Python RIPEMD-160 fallback, wired directly into production `BitcoinWalletAdapter` and `server.py`. Explicitly rejected unsupported `P2WSH`/`P2SH` scripts (fail closed).
- **P0-3 — Atomic Nonce Lifecycle (`gajahmada_ai/bitcoin/identity_binding.py`):** Separated challenge verification into independent SQLite WAL `BEGIN IMMEDIATE` transactions (`CREATED -> PROCESSING -> CONSUMED | FAILED | EXPIRED`) so failed verification never rolls back nonce consumption, concurrent replay races are atomically blocked, and expired challenges can be swept via `cleanup_expired_challenges()`.
- **P0-4 — Persistent Federated Learning, Real Checkpoint Updates & Signed Governance (`gajahmada_ai/learning/federated.py`, `gajahmada_ai/api/server.py`):** Added SQLite WAL persistence (`federated_learning.db`), Trusted Participant Registry with poisoning quarantine, real BumbleCore/GNNM checkpoint weight-delta application (`model.pt` / `weights.json` + SHA-256 + forward-pass smoke test), Ed25519-signed operator approvals (`sign_operator_approval`), and real checkpoint rollback verifying restored SHA-256.
- **Database Migration & CI Hardening:** Added `gajahmada_ai/storage/migrations/003_bitcoin_identity_and_federated_learning.sql`, dedicated Release 2.8.4 P0 test suite (`tests/bitcoin/test_release_284_p0_hardening.py`), Bitcoin secret-leak patterns in `.github/workflows/ci.yml`, and full security report (`docs/RELEASE_2_8_4_SECURITY_REPORT.md`).

### Added
- **Universal Unified Answer Arbitration Engine (U-UAAE, `gajahmada_ai/arbitration/`, `gajahmada_ai/api/arbitration_routes.py`):**
  - Central non-bypassable answer verification & final decision authority (`ACCEPT`/`REVISE`/`RETRIEVE_MORE`/`ABSTAIN`) across `GNNM-Tiny-01`, `GNNM-BumbleCore-12M`, `GNNM-BumbleCore-300M` (extensible to `OPTICORE`, `TITANFORGE`, `NEUROX`, `CODESTRIKE`), RAG, and AWI.
  - Added model-specific adapters, resource-aware `IntelligentModelRouter` (Scenarios A/B/C/D), independent claim verification, contradiction detection, 6-dimensional confidence calibration (zero parameter-count bias), prompt-injection isolation, quarantine-gated SQLite WAL feedback (`arbitration_feedback.db`), UI model/arbitration badges (`app.js`, `platform.js`, `index.html`), 17-scenario test suite (`tests/arbitration/test_uuaae_suite.py`), and a 1,000-question Indonesian Universal Benchmark (`docs/U_UAAE_ARCHITECTURE_AND_BENCHMARK_REPORT.md`).
  - **Mandatory Final Authority Enforcement (`gajahmada_ai/arbitration/final_authority.py`, `tests/arbitration/test_uuaae_final_authority.py`):** Implemented single `enforce_final_answer(...)` gate, 7-point `verify_response_consistency(...)` integrity check, fail-closed timeout/exception handling, buffered SSE streaming (`POST /api/v2/arbitration/stream`), shadow rollout mode, and eliminated all bypasses across `POST /ai/chat` (including `legacy_style`, dialogue, & symbolic math), `POST /api/v2/intelligence/ask`, and `POST /api/v2/reasoning`.
- **Release GK 1.1 — Shared Knowledge Corpus Expansion (`v1.1`) & Real Checkpoint Validation (`gajahmada_ai/gnnm/shared_knowledge/`, `docs/training/RELEASE_GK_1_1_REPORT.md`):**
  - Fixed `1,446` false-positive contradiction flags (`→ 0`) via entity-identity & measurement-attribute guards and excluded `DISPUTED` records from training splits.
  - Built canonical `GNNM General Knowledge Corpus v1.1` (`25,294` validated records across all 12 domains, `70.3%` ID / `29.7%` EN, `CC-BY-SA-4.0` + `Apache-2.0`, fail-fast without silent fallback, `0` leakage against 1,000-question benchmark, `datasets/gnnm_general_knowledge/manifests/v1.1.json`).
  - Created independent 1,000-question `GNNM GK Benchmark v1.1` (`7` suites) and ran real checkpoint inference evaluations comparing `Original-Tiny-01` (`ppl 594.3`), `Tiny-01-GK-v1.0-20M` (`20.14M` cumulative tokens, `ppl 15.2`, `0` regression, kept experimental), and `BumbleCore-12M-GK-v1.1` (trained on `Tesla T4` GPU to `19.36M` tokens, `val_ppl = 7.733`, benchmark `ppl 1792.5 → 28.66`, `0` regression, published at `Hoedhud/GNNM_bumblecore_12m` with full Apache-2.0 Model Card `docs/training/HF_MODEL_CARD_BUMBLECORE_12M.md` and `LICENSE`).
  - Added Hugging Face Hub auto-download (`GAJAHMADA_HF_MODEL_REPO` via `download_hf_checkpoint()`) to `gajahmada_ai/inference_server/app.py`, a free Gradio HF Space Gateway (`deploy/hf-space/app.py`, `requirements.txt`, `ssr_mode=False` ASGI dispatch, live at `Hoedhud/gajahmada-bumblecore-12m-gateway`) plus optional self-hosted `Dockerfile`, and aligned UI model dropdown labels (`gajahmada_ai/neural/router.py`, `interface/html/index.html`, `brain.js`) with canonical model names.

---

## [2.8.3] - 2026-12-03 — Hybrid Bitcoin Intelligence Network, Apache-2.0 Legal-Tech Licensing & BumbleCore 5-Dataset Indonesian Continuation

### Added
- **Hybrid Bitcoin Intelligence Network (`gajahmada_ai/bitcoin/`, `gajahmada_ai/api/bitcoin_routes.py`, `docker-compose.bitcoin.yml`, default disabled `GAJAHMADA_BITCOIN_ENABLED=false`):**
  - **Phase 1 — Bitcoin Core Connector:** Typed `BitcoinRPCClient` (`.cookie` + `rpcauth`, local-RPC default, connect/read timeouts, DI `transport`) and `BitcoinNodeMonitor` (network mismatch guard, sync/IBD, full/pruned mode, Mainnet financial guard) + `/api/v2/bitcoin/{status,network,node/health}` + Bitcoin secret redaction in `security/logging.py`.
  - **Phase 2 — Hybrid Wallet Identity:** Non-custodial `BitcoinWalletAdapter` (Bech32/Bech32m/Legacy address validation, BIP-322 / `verifymessage`) and SQLite WAL `BitcoinIdentityBindingService` (single-use challenge nonce, TTL, atomic replay block, multi-node per wallet, replacement, revocation, rate limiting) + `/api/v2/bitcoin/identity/*` (keeping Ed25519 node identity and MetaMask SIWE intact).
  - **Phase 3 — Bitcoin-Aware GIP/2.0 Adapter:** Optional sanitized `bitcoin_metadata` on `PeerDiscoveryRegistry` and `BitcoinGIPAdapter` (100% backward-compatible with legacy GIP/2.0 peers) + `GET /api/v2/bitcoin/peers`.
  - **Phase 4 — Federated Learning Coordinator (`gajahmada_ai/learning/federated.py`):** Feature-flagged (`GAJAHMADA_FEDERATED_LEARNING_ENABLED=false`) versioned rounds, architecture/tokenizer compatibility gate, privacy raw-data rejection, poisoning detection (NaN/Inf & L2 norm ceiling), robust `coordinate_median`/`trimmed_mean` aggregation, evaluation gate, mandatory human approval, and rollback.
  - **Phase 5 — Bitcoin Anchoring:** `ConfirmationTracker` (reorg detection) & `BitcoinAnchoringService` (38-byte canonical `OP_RETURN` commitments, off-chain artifacts only, duplicate prevention, full lifecycle `CREATED -> SIGNED -> BROADCAST -> MEMPOOL -> CONFIRMED | REORGED | FAILED`) + `/api/v2/bitcoin/anchoring*`.
  - **Phase 6 — Bitcoin Settlement & Economy:** `BitcoinTransactionVerifier` & `BitcoinSettlementService` (idempotency keys, duplicate-`txid` protection, amount/destination/confirmation checks, reorg/expiry/dispute handling, strict separation from internal PoI `CreditLedger`, optional `LightningPaymentAdapter` ABC) + `/api/v2/bitcoin/settlement/*`.
  - **Phase 7 — Deployment, Dashboard & Docs:** `docker-compose.bitcoin.yml` (Profiles A–E with isolated `gajahmada_btc_internal` network), graceful Dashboard `₿ BITCOIN` status modal, and `docs/{BITCOIN_INTEGRATION,HYBRID_NODE_ARCHITECTURE,DEPLOYMENT_PROFILES}.md`.
- **Legal-Tech Open-Source Compliance:** Migrated primary source license to **Apache License 2.0** (`LICENSE`, `NOTICE`, `package.json`, `setup.py`, HF model cards), separated documentation under **CC BY 4.0** (`LICENSE-DOCS`), separated dataset/regulatory corpus licensing (`datasets/LICENSE-DATA.md`), and added explicit *Not Legal Advice* Legal Disclaimers in `README.md`, `docs/WHITEPAPER.md`, and Hugging Face model cards.
- **BumbleCore-300M 5-Dataset Indonesian Streaming Continuation:** Added `scripts/hf_job_train_bumblecore_id5.py` and `notebooks/train_bumblecore_300m_id5_colab.ipynb` (streaming `mc4/id`, `cc100/id`, `id_newspapers`, `Opus/id`, `Wiki id`), advancing `Hoedhud/GNNM_bumblecore_300m` to `global_step = 760` (`26,869,760` tokens, `val_loss = 5.90179`).

---

## [2.8.2] - 2026-12-02 — Intelligence Reliability, CI Remediation & GIP-ID 1.1 Universal Wallet Connectivity

### Fixed
- **CI Offline Test Isolation (`tests/conftest.py`, `gajahmada_ai/awi/search.py`, `gajahmada_ai/api/server.py`):** Added `GAJAHMADA_AWI_OFFLINE=1` test guard preventing live external HTTP calls during offline CI runs, and prevented AWI from overwriting already-verified high-relevance internal/world-facts answers or natural abstentions (all 6 previously failing CI tests now pass; `329 passed, 16 skipped, 0 failed`).
- **AWI Abstention & Answer Extraction (`gajahmada_ai/awi/{router,validator,fusion,orchestrator}.py`):** Added `ABSTAIN_UNANSWERABLE` for future-year (`> current_year`) and fictional/private queries, 5 separated verification axes (`identity_verified`, `signature_verified`, `data_integrity_verified`, `source_validated`, `fact_corroborated`), direct answer sentence extraction, and controlled lower-temperature retry + quality gating for incoherent native outputs.

### Added
- **GIP-ID 1.1 Universal Wallet Connectivity (`gajahmada_ai/api/gip_id_routes.py`, `gajahmada_ai/security/gip_id.py`, `interface/html/{index.html,app.js}`):**
  - Added WalletConnect v2 (`@walletconnect/ethereum-provider` dynamic ESM loader via `GET /api/v2/gip-id/config` + `GAJAHMADA_WALLETCONNECT_PROJECT_ID`, never hardcoded), EIP-6963 browser wallet discovery, mobile app deep-link handoff, `GET/POST /api/v2/gip-id/session`, `POST /api/v2/gip-id/logout`, `POST /api/v2/gip-id/nonce`, `GET /api/v2/gip-id/wallets`, backend session verification on boot, copy address, and `accountsChanged`/`chainChanged`/`disconnect` lifecycle handlers.
  - Added idempotent node registration, `MANUAL`/`AUTOMATIC`/`HYBRID` provisioning policies, PostgreSQL/Supabase migration `gajahmada_ai/storage/migrations/002_gip_id_sessions.sql`, and `.env.example` updates.

---

## [2.8.1] - 2026-12-02 — Dataset Governance, Mixture Balance, Independent Benchmarks & GIP-ID 1.0

### Security & Governance
- **GKDS Registry Hardening (`gajahmada_ai/gnnm/gkds/registry.py`):**
  - Replaced `INSERT OR REPLACE` with version-preserving `ON CONFLICT(dataset_name) DO UPDATE` (`UPSERT`), blocking re-registration/rollback of `REVOKED` datasets.
  - Enforced atomic `BEGIN IMMEDIATE` transactions with `threading.RLock()` and hash-chained `gkds_audit_log`.
  - Rejected direct registration into `APPROVED`, `TRAINING_READY`, or `RAG_READY` without verified license, provenance, `content_hash`, `document_count > 0`, `token_count > 0`, and `quality_score >= 0.45`.
  - Propagated `revoke_dataset()` to `gkds_ingested_docs.revoked = 1`, `gkds_revocations`, `assert_rag_eligible()`, and revocation hooks.
- **GIP-ID 1.0 MetaMask & Wallet Node Authentication (`gajahmada_ai/security/{eip_crypto,gip_id}.py`, `gajahmada_ai/api/gip_id_routes.py`, `interface/html/platform.js`):**
  - Added pure-Python Keccak-256 + pure-Python `secp256k1` `ecrecover` (zero external crypto dependencies beyond `requirements.txt` / `requirements-vercel.txt`) for SIWE (EIP-4361), EIP-191 `personal_sign`, EIP-712 `eth_signTypedData_v4`, and ERC-1271 contract-wallet verification without gas fees or seed phrases.
  - Bound owner wallets to independent Ed25519 node identities (`GajahMadaIdentityRegistry`) with multi-node ownership, least-privilege roles (`NETWORK_ADMIN`, `NODE_OWNER`, `NODE_OPERATOR`, `VALIDATOR`, `CONTRIBUTOR`, `OBSERVER`), key rotation, revocation, multi-sig ownership transfer, compromise recovery, optional off-chain Polygon checkpointing, and owner-approved 11-step model provisioning.
- **Automatic Web Intelligence (AWI, `gajahmada_ai/awi/`, `gajahmada_ai/api/awi_routes.py`):**
  - Added 11-category Intelligent Query Router (`INTERNAL_FIRST`, `WEB_SEARCH_REQUIRED`, `HYBRID_INTELLIGENCE`), pluggable search adapters (Wikipedia, DuckDuckGo, Brave, Tavily, SearXNG), hop-by-hop SSRF-safe crawler (NAT64/`*.local`/IMDS blocking, MIME/size limits, `robots.txt`, prompt-injection filtering, TTL cache), multi-source validator, evidence fusion + GNNM integration, GKDS-governed ingestion bridge, `/api/v2/awi/*` endpoints, and UI stage indicators & expandable source cards (`ED25519 SIGNED`/`UNSIGNED` separated from `Internal Knowledge`/`Web Verified`/`Hybrid Answer`/`Insufficient Evidence`).

### Fixed & Added
- **Mixture Balance & Phase 3 Expansion (`gajahmada_ai/gnnm/{integrity.py,gkds/standard.py,gkds/curated_pack.py,gkds/expansion.py}`):**
  - Enforced `max_single_source_share = 0.40` in `apply_mixture_weights()`, separated `pretraining` vs `sft` token accounting, isolated `hf_knowledge_base_md_for_rag_1` to `RAG_READY` when `separate_rag_corpus=True`, and added Phase 3 expansion catalog + prompt-only SFT rejection.
- **Independent 3-Suite Benchmarks (`gajahmada_ai/gnnm/gkds/independent_benchmark.py`, `docs/INDEPENDENT_BENCHMARK_REPORT_2_8_1.json`):**
  - Separated Native Model, Independent Retrieval, and End-to-End RAG suites; separated `unsupported_claims_rate` from `fabricated_citations_rate`.
- **Distributed Registry Readiness (`gajahmada_ai/neural/distributed_registry.py`):**
  - Added standalone Ed25519 signature verification, node-to-model ownership, host hardware checks, SSRF-checked download manifests, and owner-gated installation/health orchestration.
- **Command Interface Model Selector (`interface/html/{index.html,app.js,platform.js}`, `gajahmada_ai/api/server.py`, `gajahmada_ai/neural/router.py`):**
  - Added `GET /ai/models` and real `model` routing in `POST /ai/chat`, exposed on Home, Dashboard, Command Dialog, and `/chat`.

---

## [2.8.0] - 2026-12-02 — GNNM Knowledge Dataset Standard, Training Integrity & Native RAG Grounding

### Added
- **GNNM Knowledge Dataset Standard (GKDS, `gajahmada_ai/gnnm/gkds/`):**
  - Implemented explicit 9-state dataset lifecycle (`DISCOVERED`, `LICENSE_REVIEWED`, `APPROVED`, `INGESTED`, `VALIDATED`, `TRAINING_READY`, `RAG_READY`, `REJECTED`, `REVOKED`) in `GKDSRegistry` (`SQLite WAL`, Vercel `/tmp`-safe) with mandatory license & provenance verification before `APPROVED`, incremental document-hash deduplication, dataset versioning, rollback, and revocation.
  - Added multi-domain schemas & validators (`GKDSFactualQARecord`, `GKDSIndonesianNationalRecord` covering all 10 national topics with anti-social-media URL checks), configurable experimental mixture profile (`configs/gkds_mixture_v28.yaml`), and `GKDSQualityGate` (SHA-256 + 64-bit SimHash + 3-gram Jaccard near-dup dedup, secret/credential/malware/toxicity screening, math trace verification, `single_turn` vs `multi_turn` instruction separation, educational medical tagging).
  - Built curated bilingual GKDS dataset pack (`datasets/gkds/`) + evaluated external catalog tracking (`docs/GNNM_KNOWLEDGE_DATASET_STANDARD.md`, `docs/GKDS_DATASET_REGISTRY_AND_PROVENANCE.md`).
- **Phase 1 Training Integrity & Vocabulary Ablation (`gajahmada_ai/gnnm/integrity.py`, `dataset.py`, `scripts/run_gnnm_28_pipeline.py`):**
  - Enforced document-level `train`/`validation`/`test` splitting BEFORE tokenizer training (`split_documents()` + `verify_no_split_leakage()`), training `GNNMBPETokenizer` strictly on `train`-split documents (`tokenizer_trained_on_split="train_only"`), recording corpus/tokenizer/config/model hashes, Git commit, dataset token contributions, exact optimizer steps, and reproducible checkpoint resume (`trainer_state.pt` + deterministic `dataset_manifest_sha256`).
  - Added `run_vocabulary_ablation()` benchmarking `1024` vs `2048` vs `4096` vocab sizes (`1.951` → `4.444` ID bytes/token; `2.679` → `4.052` EN bytes/token) and generated `models/gnnm-01-tiny/README.md`, `run_metadata.json`, `dataset_manifest.json`, and `artifact_manifest.json` (`TRAINED_WITH_PROVENANCE`, `val_loss=4.11866`, `perplexity=61.477`).
- **560-Question Deterministic Held-Out Benchmark (`gajahmada_ai/gnnm/gkds/benchmark.py`):**
  - Created 560 zero-leakage evaluation questions (`40` × `14` categories) across Indonesian/English general knowledge, history/geography, government institutions, science/tech, math, programming, reading comprehension, follow-up dialogue, instruction following, factual QA, grounded citation, unknown-answer handling, and multilingual understanding.
  - Generated `docs/benchmark.json`, `docs/dataset_coverage.json`, `docs/dataset_quality_report.json`, and `docs/model_readiness_report.md` (`Hybrid Overall Acc = 0.8964`, `Recall@5 = 0.9135`, `Citation Correctness = 1.0`, `Hallucination Rate = 0.0`).
- **Sovereign Distributed Model Registry & Vercel-Safe Control-Plane APIs (`gajahmada_ai/neural/distributed_registry.py`, `api/platform_routes.py`, `api/server.py`):**
  - Implemented 14-field `DistributedModelDescriptor` advertisement & discovery with Ed25519 signature verification, SSRF checks, pre-load artifact hash validation, explicit rejection of centralized commercial AI providers, and `GET /api/v2/platform/models/distributed`, `POST /api/v2/platform/models/distributed/{advertise,discover}`, and `GET /api/v2/platform/gkds`.

### Changed
- **Native RAG Grounding & Retrieval Trust/Freshness (`gajahmada_ai/knowledge/{interfaces,context_builder,retriever,controller}.py`, `reasoning/inference.py`, `gnnm/model.py`):**
  - Preserved FAISS/SQLite WAL/Memory/Supabase subsystems while adding automatic `content_hash` propagation, `SourceRegistry` trust scoring (suppressing `REVOKED`/`REJECTED`), temporal freshness decay + `is_stale` flagging, and reranking.
  - Added `verify_citations_against_evidence()` (blocking fabricated bracket/source/URL citations), `grounded_mode` query-overlap & `INSUFFICIENT_EVIDENCE` abstention, conflict/stale escalation, and first-step empty-EOS suppression in `GNNMTransformer`.
- **Comprehensive Documentation Suite:** Added `docs/TRAINING_INTEGRITY_REPORT.md`, `docs/RAG_INTEGRATION_ARCHITECTURE.md`, and `docs/NEXT_STAGE_BUMBLECORE_RECOMMENDATIONS.md`.

---

## [2.7.0] - 2026-12-01 — Distributed Intelligence Hardening

### Added
- **Real Two-Phase GIP/2.0 Distributed Survival Migration (`gajahmada_ai/survival/agent.py`, `state.py`, `migration.py`, `gateway.py`, `security/crypto.py`):**
  - Implemented birational Ed25519 → X25519 recipient-specific key wrapping (`X25519-HKDF-SHA256-AES256GCM`) in `crypto.py` and `StateSerializer.serialize_state_for_recipient()` / `deserialize_state_for_recipient()`, ensuring ephemeral `AES-256-GCM` DEKs are decryptable solely by the intended target peer.
  - Added two-phase authenticated GIP/2.0 migration protocol (`survival_state_transfer` → `MIGRATION_TRANSFER_ACK`/`NACK` → `survival_migration_commit` → `MIGRATION_COMMIT_ACK`) with deterministic per-target `migration_tx_id`, bounded timeout/retries, automatic `SPLIT` partial-failure rollback (`survival_migration_rollback`), encrypted-at-rest `RefugeGuestVault`, and cross-node replica recovery (`POST /api/v2/survival/recover`).
  - Added `POST /api/v2/survival/{assess,peers/profile,recover}` routes and async `/api/v2/survival/approve` execution (`survival_routes.py`), strictly forbidding simulated transfers from marking `MIGRATION_COMMITTED` or recording `NODE_JOINED`.
- **Authenticated GIP/2.0 Distributed Memory Transport (`gajahmada_ai/memory/distributed.py`, `api/v2_routes.py`):**
  - Replaced local boolean callback assumptions with real authenticated GIP/2.0 replication envelopes (`mem_replicate_write`, `mem_replicate_read`, `mem_guest_purge`) requiring Ed25519-signed `MEM_REPLICATE_ACK` receipts from distinct non-revoked `TRUSTED` peers.
  - Added SQLite WAL persistence (`distributed_memory.db`), replay-protected `replication_tx_id` / `envelope_nonce` transaction logs, read-after-write consistent quorum reads (`R + W > N`), total deterministic LWW tie-breaking, dynamic revocation checks, and `POST /api/v2/memory/replicate` + `GET /api/v2/memory/replicated/{record_id}` endpoints.
- **PoI Economy Integrity & Concurrency Safety (`gajahmada_ai/blockchain/contribution.py`, `credit_ledger.py`, `chain.py`, `intelligence_ledger.py`):**
  - Enforced persistent SQLite WAL storage, Ed25519 contributor signatures, `contribution_id` and `(node_id, contribution_type, evidence_hash)` uniqueness, ledger-backed evidence validation, idempotent reward issuance, `RLock`-serialized atomic `spend_credits()` (preventing concurrent double-spends), and auditable `REWARD_REVERSED` / `CREDIT_ADJUSTED` events (`INTERNAL_POI_COMPUTE_CREDIT` internal accounting unit).
  - Added authenticated `POST /api/v2/blockchain/contributions/submit` and `POST /api/v2/blockchain/credits/{spend,reverse,adjust}` routes.
- **Production Observability & Isolated 3-Node Multi-Process E2E Suite (`discovery.py`, `monitor.py`, `observability.py`, `tests/survival/test_p5_three_node_multiprocess_e2e.py`, `test_p6_production_observability.py`):**
  - Tracked real remote peer liveliness via `PeerDiscoveryRegistry.mark_verified_contact()`, preventing local peer registration from falsely inferring remote `HEALTHY` status.
  - Exposed all 9 truthful survival/replication runtime states (`LOCAL_ONLY`, `REPLICATION_PENDING`, `QUORUM_COMMITTED`, `MIGRATION_PREPARING`, `MIGRATION_TRANSFERRING`, `MIGRATION_VERIFIED`, `MIGRATION_COMMITTED`, `MIGRATION_FAILED`, `KILL_SWITCH_ACTIVE`) across `/api/v2/survival/status`, `/api/v2/observatory/overview`, and subsystem health telemetry.
  - Verified all 11 end-to-end distributed scenarios across three live Uvicorn OS processes (`Node A`, `Node B`, `Node C`) communicating over real TCP HTTP + GIP/2.0 sockets, alongside multi-threaded PoI concurrency barriers and adversarial survival security tests.

### Changed
- Enforced single-use approval consumption (`consume_approval`), dual-side sender & recipient re-validation of `PeerConsentConfig`, `["ID"]` geographic sovereignty, and live host/budget resource limits prior to transfer and staging, plus immediate `_in_flight_kill_event` cancellation + rollback during owner shutdown.
- Hardened `CentralizedSecurityLogger` (`security/logging.py`) to scrub `encryption_key`, `wrapped_dek_b64`, `ephemeral_pub_b64`, `wrap_nonce_b64`, and `vault_key` in both structured mappings and inline JSON/text logs, and enforced strict pure-JSON anti-code-execution schema validation on decrypted state snapshots.
- Fixed Dashboard Knowledge Extension (`interface/html/app.js`, `index.html`, `api/server.py`, `cognition/reasoning.py`) to wire `#modal-drop-zone` drag-and-drop, remove fake fallback upload success messages on unauthenticated errors, automatically chunk uploaded `.txt`/`.md`/`.csv`/`.xml`/`.json`/`.html`/`.docx` files into both `LocalKnowledge` RAG and `COLLECTIVE` SQLite WAL External Knowledge, and merge `hybrid_context_block` with `evidence_items` so uploaded files directly answer subsequent `/ai/chat` queries.
- Added optional `GAJAHMADA_DATA_DIR`, `GAJAHMADA_NODE_KEY_PATH`, and `GAJAHMADA_CONFIG_PATH` environment overrides (`api/server.py`) and direct loopback proxy bypass (`trust_env=False` in `network/transport.py`) for multi-node deployments.
- Extended `GNNMCorpusBuilder.load_from_directory()` (`gajahmada_ai/gnnm/dataset.py`) to load `.md` Markdown files alongside `.txt` and `.jsonl`, and re-trained the local CPU reference checkpoint `./models/gnnm-01-tiny` (`984,192` params at `vocab_size=1024`, `18,878` deduplicated docs / `11,194` token blocks from `datasets/hf_knowledge_base_md_for_rag_1`, `600` pretrain + `80` SFT steps, `1,262,460` tokens, `val_loss=4.48763`, `perplexity=88.911`).

---

## [2.6.0] - 2026-12-01

### Added
- **Survival Intelligence & Proof-of-Intelligence (PoI) Economy (`gajahmada_ai/survival/`, `gajahmada_ai/blockchain/`, `gajahmada_ai/memory/distributed.py`, `gajahmada_ai/api/survival_routes.py`):**
  - Deterministic `SelfMonitor` (`0–100` health score, GIP/2.0 heartbeat broadcast) & rule-based `ThreatDetector` (`NOMINAL`, `WARNING`, `CRITICAL`, `TERMINAL`) coupled with `/brain` Observatory visual alert banners (`docs/SURVIVAL_ROADMAP.md`).
  - `AES-256-GCM + ZLIB + Ed25519` `StateSerializer` (`< 50 MB` ceiling), explicit operator opt-in `PeerConsentConfig` (`config.yaml` `survival.allow_refuge: false` default) & `NodeScout` (`["ID"]` jurisdiction bound), and quorum `DistributedMemoryReplicator` (`min_quorum = 3`, signed Last-Write-Wins conflict resolution).
  - `SurvivalAgent` with immutable `HARD_LIMITS` (`max_nodes = 10`, `owner_can_kill = True`), `MigrationPlanner` (`SHADOW`, `FAILOVER`, `SPLIT`), `HumanApprovalGateway` (`300s` safe-stay timeout), and non-negotiable `hard`/`soft` owner kill switch (`POST /api/v2/survival/shutdown`).
  - Hash-chained `IntelligenceLedger`, SQLite WAL `ContributionTracker`, deterministic PoI `CreditLedger` (`/api/v2/blockchain/{contributions,ledger}`), and `AGENT`-scoped `SurvivalMemory` with an explicit `3.28B`-token convergence gate (`PREREQUISITE_NOT_MET_3_28B_TOKENS`) for Phase 5 neural threat forecasting.
- **BumbleCore Native Inference Engine & Vercel Gateway (`gajahmada_ai/gnnm/inference.py`, `gajahmada_ai/inference_server/`, `gajahmada_ai/neural/gateway_backend.py`):**
  - Native PyTorch/Safetensors inference runtime (`BumbleCoreInferenceRuntime`) with checkpoint SHA-256 verification and standalone authenticated FastAPI Inference Server (`GET /health`, `GET /v1/models`, `POST /v1/generate`, `POST /v1/chat/completions`, JSON & SSE streaming).
  - Server-side `RemoteBumbleCoreGatewayBackend` for lightweight Vercel deployments with SSRF validation, circuit-breaker auto-fallback when the local/remote node is offline, and lazy 30-second auto-reconnect.
  - Explicit inference independence modes (`NATIVE_ONLY`, `NATIVE_WITH_KNOWLEDGE`, `EXTERNAL_PROVIDER_DISABLED`), Docker inference packaging (`Dockerfile.inference`, `docker-compose.inference.yml`), and bilingual project whitepaper (`docs/WHITEPAPER.md`).
- **Conversational Intelligence Layer (`gajahmada_ai/conversation/`):**
  - 10-intent response-strategy classifier (`intents.py`), short-term actor/session-isolated conversation memory with follow-up pronoun/`-nya` resolution and long-thread summarization (`memory.py`), heuristic native generation quality gate (`quality.py`), and natural-prose `ResponseComposer` (`composer.py`) separating collapsible source citations from answer bodies while preserving honest `answer_origin` provenance.
  - `fka/prompts.chat` (CC0-1.0, pinned revision) instruction-pool & constraint-evaluation tooling (`prompts_chat.py`, `scripts/prepare_prompts_chat.py`), curated bilingual ID/EN SFT seed dataset (`datasets/conversational/curated_sft_seed.jsonl`), and conversational evaluation harness (`evaluation.py`, `scripts/eval_conversational.py`).
- **Centralized Security Logging & Dual-View Dashboard Logs (`gajahmada_ai/security/logging.py`):**
  - Reusable `CentralizedSecurityLogger` with structured URL/header/mapping/traceback/env-secret redaction and a centralized safe-field allowlist.
  - Filterable Operator View (`GET /node/logs`) and audited admin-only Secure Debug View (`GET /node/logs/debug`), paired with XSS-safe DOM `textContent` log rendering and filter controls in the Dashboard.
- **Hugging Face Dataset Acquisition & Governance (`gajahmada_ai/gnnm/data/huggingface/`):**
  - Hub search & dataset card inspection (`hub_client.py`, `dataset_discovery.py`), resumable HTTP `Range` streaming downloader (`dataset_downloader.py`), 6-tier license validator (`license_validator.py`), and 9-state SQLite WAL dataset registry (`dataset_registry.py`).
  - Streaming text & 4-schema SFT normalization (`normalizer.py`), deterministic language/code classifier (`language_classifier.py`), quality filter (`quality_filter.py`), and SQLite WAL SHA-256 + 64-bit SimHash deduplicator (`deduplicator.py`).
  - Official `GNNMBPETokenizer` token accounting (`token_counter.py`), configurable multi-category corpus mixer (`dataset_mixer.py`, `configs/bumblecore_dataset_mix.yaml`), manifest verification (`dataset_manifest.py`), and single/multi-node shard curation (`dataset_pipeline.py`).
- **BumbleCore 300M Training & Export Tooling (`gajahmada_ai/gnnm/bumblecore/`):**
  - 303.35M-parameter Decoder-Only Transformer configuration (`configs/bumblecore_300m.yaml`), heap-indexed 32K Byte-Level BPE training (`tokenizer.py`), periodic checkpointing (`--save-every`), exact resume (`trainer.py`), cross-stage `--init-from` SFT weight loading (`train.py`), PyTorch/Safetensors export parity verification (`export.py`), and HF Model Card sync CLI (`scripts/sync_bumblecore_hf_card.py`).
  - Published experimental initial GPU checkpoint (`step 60`, `3,932,160` Wikipedia ID+EN tokens, `val_loss = 8.79296`) to [`Hoedhud/GNNM_bumblecore_300m`](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m) with reproducible Google Colab notebook (`notebooks/train_bumblecore_300m_colab.ipynb`).
- **Observatory, Security Tests & CI Hygiene:**
  - Added `/api/v2/observatory/datasets` telemetry endpoint, GitHub Actions CI + `pip-audit` OSV dependency scanning + secret scanning (`.github/workflows/ci.yml`), Dependabot configuration (`.github/dependabot.yml`), `SECURITY.md`, and comprehensive security hardening tests (`tests/security/test_security_hardening_comprehensive.py`).

### Changed
- Enforced strictly read-only execution on unauthenticated `POST /ai/chat` (matching `/api/v2/intelligence/ask`), preventing unauthenticated memory, working-buffer, or ledger writes, while adding backward-compatible `session_id`, `history`, `response_style`, `sources`, and `diagnostic` support.
- Removed raw Supabase project URLs and unredacted error strings from system telemetry logs (`server.py`), `/health`, and `SupabaseKnowledgeStore.health()`, and hardened `public.match_knowledge` in `supabase/schema.sql` with `visibility = 'COLLECTIVE'` and pinned `search_path = public, extensions`.
- Hardened `deploy/cloudflare/start_inference_tunnel.sh` (removed hardcoded default key, fail-closed external secret validation ≥ 24 chars, never prints secret, verifies `/health` auth + model readiness before opening tunnel), switched `Dockerfile.inference` to non-root `appuser`, redacted anonymous `/node/dependencies` exact versions, and added `realpath` + `weights_only=True` guards to `trainer.py` checkpoint resume.
- Extended SSRF validation (`ssrf.py`, `p2p.py`) with DNS A/AAAA inspection, `OSError` resolver fault resilience on serverless runtimes, IPv4-mapped IPv6 unpacking, CGNAT/IMDSv6 blocks, and `follow_redirects=False` on P2P HTTP clients, plus fast `skip_contradiction_scan` bootstrap seeding on Vercel cold starts (`memory/manager.py`, `api/server.py`) and responsive mobile `/brain` layout (`interface/html/brain.css`).
- Restricted `POST /api/v2/knowledge/promote/{record_id}` to block `SESSION`/`AGENT` promotion and require distinct organizations across federated `node_attestations`.
- Redacted internal peer endpoint URLs on unauthenticated network status routes and aligned public documentation (`README.md`, `SECURITY.md`, `docs/CONVERSATIONAL_INTELLIGENCE.md`) with active runtime capabilities.

---

## [2.5.0] - 2026-11-26

### Added
- Hybrid external knowledge retrieval (`gajahmada_ai/knowledge/`): SQLite WAL chunk ingestion, `SourceRegistry` lineage, `FaissLocalProvider` (optional local `faiss-cpu`) + `LightweightRetrievalProvider` fallback, curated offline fact base (`world_facts.py`), and question–answer relevance gate (`answer_relevance.py`).
- Brain Observatory UI (`/brain`) and `/api/v2/observatory/*` inspection routes with RBAC redaction and bounded SSE streaming.
- Analytical parameter calculator and VRAM/FLOPs resource estimator (`resource_estimator.py`) for GNNM model presets.

---

## [2.0.0] - 2026-11-24

### Added
- From-scratch PyTorch `GNNMTransformer` (`RMSNorm + RoPE + GQA + SwiGLU`) and lossless Byte-Level BPE (`GNNMBPETokenizer`), with small local CPU reference checkpoints (`GNNM-01-Tiny` 918K params, `GNNM-01-12M` 11.24M params).
- Symbolic AST math/logic reasoner, evidence scorer, contradiction detector, 5-tier SQLite persistent memory (`MemoryManager`), and 9-scope `MemoryAuthorizationService`.
- Ed25519 `NodeIdentity`, signed GIP/2.0 peer messaging with SQLite WAL replay protection, hash-chained local signed event ledger, and Python SDK (`sdk/gajahmada_sdk/`).
