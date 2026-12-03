# GajahMada AI — Release 2.8.4 Security Audit & Inventory (Phase 0)

**Baseline Commit:** `e156287` (`main`, tag `v2.8.3`)  
**Target Release:** `2.8.4` — Critical Security & Federated Learning Hardening  
**Scope:** Re-verification of all P0 security & integration findings against actual `v2.8.3` source code.

---

## Verified P0 Findings Inventory

| ID | Severity | Vulnerability / Gap | Verified Root Cause in `v2.8.3` | Affected Files | Required Fix |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **P0-1** | **CRITICAL** | Arbitrary `node_id` binding & silent wallet replacement | `POST /api/v2/bitcoin/identity/challenge` accepts caller-supplied `node_id` without verifying Ed25519 control of that `node_id`; `verify_and_bind()` silently marks an existing `VERIFIED` binding as `REPLACED` without explicit authenticated rebind authorization. | `gajahmada_ai/api/bitcoin_routes.py`, `gajahmada_ai/bitcoin/identity_binding.py` | Implement two-layer verification: **Layer A** requires Ed25519 signature over canonical challenge request proving control of `node_id`; **Layer B** verifies Bitcoin proof and blocks silent replacement unless explicit authenticated `rebind=True` is signed by the node's Ed25519 key. |
| **P0-2** | **CRITICAL** | Missing production BIP-322 verifier in default runtime | `server.py` instantiates `BitcoinWalletAdapter(btc_cfg, rpc_client=...)` with `proof_verifier=None`, causing `BIP322` verification for P2WPKH/P2TR to fail with `NO_AUDITED_VERIFIER_CONFIGURED_FOR_BIP322` in production while tests inject a mock verifier. | `gajahmada_ai/bitcoin/wallet_adapter.py`, `gajahmada_ai/api/server.py`, new `gajahmada_ai/bitcoin/bip322.py` | Implement audited pure-Python production **BIP-322 Simple** verifier (Bech32/Bech32m decode + BIP-322 `to_spend`/`to_sign` virtual tx + BIP-143 P2WPKH ECDSA secp256k1 + BIP-341/340 P2TR Schnorr), wire as default in `BitcoinWalletAdapter` & `server.py`, and explicitly mark unsupported script types (`P2WSH`/`P2SH`) as unsupported rather than falling back insecurely. |
| **P0-3** | **CRITICAL** | Nonce consumption rolled back on failed verification | In `identity_binding.py`, `UPDATE bitcoin_identity_challenges SET used = 1` executes inside the same `with self._connect() as conn:` block that raises `BitcoinIntegrationError` on invalid proof, allowing SQLite rollback to leave `used = 0` (reusable nonce). | `gajahmada_ai/bitcoin/identity_binding.py`, `gajahmada_ai/storage/migrations/003_bitcoin_identity_and_federated_learning.sql` | Enforce `CREATED -> PROCESSING -> CONSUMED | FAILED | EXPIRED` lifecycle with an **independent `BEGIN IMMEDIATE` commit** that atomically claims the challenge BEFORE verification; failed verification commits `FAILED` (terminal, non-reusable); add `cleanup_expired_challenges()`. |
| **P0-4** | **CRITICAL** | In-memory-only Federated Learning, no real checkpoint weight update, unauthenticated approval | `gajahmada_ai/learning/federated.py` stores rounds/updates/promotions only in RAM (`self._rounds`), never applies aggregated deltas to a real BumbleCore/GNNM checkpoint (`model.pt`/`model.safetensors`), and `approve_and_promote()` only checks `if not clean_approver`. | `gajahmada_ai/learning/federated.py`, `gajahmada_ai/api/server.py`, `gajahmada_ai/storage/migrations/003_bitcoin_identity_and_federated_learning.sql` | Add SQLite WAL persistence (`federated_learning.db`), Trusted Participant Registry with quarantine, **real checkpoint weight-delta application** (verifying base SHA-256, tensor shapes, saving new checkpoint + SHA-256, verifying reload & inference smoke test), **Ed25519-signed operator approval** over `(round_id, candidate_sha256, eval_report_sha256)`, and real checkpoint rollback. |

---

## Regression Risk & Architecture Preservation

All existing subsystems (`GNNM`, `BumbleCore`, `AWI`, `RAG`, `MemoryManager`, `GIP/2.0`, `Ed25519`, `MetaMask SIWE`, `FederationRegistry`, `IntelligenceLedger`, `CreditLedger`, `docker-compose.inference.yml`, `docker-compose.bitcoin.yml`, Vercel Control Plane) remain preserved with zero breaking API contract changes and zero heavy dependencies added to `requirements-vercel.txt`.
