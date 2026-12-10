# GajahMada AI — Release 2.8.4 Security & Federated Learning Hardening Report

**Baseline:** Release `v2.8.3` (`e156287`)  
**Target Release:** `v2.8.4`  
**Audit Date:** 2026-12-03  
**Scope:** Resolution of all four P0 security & distributed-learning findings (`P0-1` through `P0-4`) without breaking existing GajahMada AI subsystems (`GNNM`, `BumbleCore 300M`, `AWI`, `GKDS`, `GIP/2.0`, `Ed25519`, `SIWE`, `Survival`, `IntelligenceLedger`, `CreditLedger`, Docker profiles, Vercel `<50 MB` control plane).

---

## 1. Original Vulnerabilities & Root Causes

| Finding | Severity | Original Vulnerability | Root Cause in `v2.8.3` |
| :--- | :--- | :--- | :--- |
| **P0-1: Arbitrary `node_id` Hijacking & Silent Wallet Replacement** | **P0** | A requester could submit an arbitrary `node_id` to `POST /api/v2/bitcoin/identity/challenge` or silently overwrite an active node-to-wallet binding without proving Ed25519 control of that node. | `create_challenge()` trusted caller-supplied `node_id` without Layer-A Ed25519 signature verification; `verify_and_bind()` replaced existing `VERIFIED` bindings automatically without an explicit authenticated `rebind=True` intent. |
| **P0-2: Non-Production BIP-322 Proof Verification** | **P0** | Production `BitcoinWalletAdapter` lacked a built-in cryptographic BIP-322 Simple verifier for SegWit v0 (`P2WPKH`) and Taproot (`P2TR`), relying on externally injected verifiers in tests. | `wallet_adapter.py` had no native BIP-322 `to_spend`/`to_sign`, BIP-143 ECDSA, or BIP-341/BIP-340 Schnorr verifier, and did not explicitly reject unsupported `P2WSH`/`P2SH` scripts. |
| **P0-3: Non-Atomic Nonce Consumption & Rollback on Failed Verification** | **P0** | Challenge nonces were verified and marked used inside a single transaction; failed verification or concurrent replay could roll back nonce consumption or race past the single-use check. | Single `with self._connect()` block combined read, external crypto verification, and `UPDATE used_at`, rolling back on exception instead of committing an atomic `CREATED -> PROCESSING -> FAILED | CONSUMED | EXPIRED` state machine. |
| **P0-4: Ephemeral Federated Learning, Simulated Checkpoint Updates & Unsigned Approvals** | **P0** | `FederatedLearningCoordinator` stored rounds in memory (lost on restart), recorded metadata-only promotions without modifying real BumbleCore/GNNM checkpoints, and accepted unsigned operator approval strings. | No SQLite WAL persistence, no trusted participant registry/quarantine, no actual weight-delta application to `model.pt`/`weights.json` + reload smoke test, and no Ed25519 cryptographic signature binding operator approval to `(round_id, candidate_sha256, eval_report_sha256, approver_id, approver_role)`. |

---

## 2. Files Added & Modified

### New Files
- `gajahmada_ai/bitcoin/bip322.py` — Pure-Python production BIP-322 Simple verifier (Bech32/Bech32m, pure-Python RIPEMD-160 fallback for OpenSSL 3 environments, BIP-322 virtual `to_spend`/`to_sign` transactions, BIP-143 SegWit v0 `P2WPKH` ECDSA secp256k1, and BIP-341/BIP-340 Taproot `P2TR` Schnorr verification).
- `gajahmada_ai/storage/migrations/003_bitcoin_identity_and_federated_learning.sql` — Database schema migration for hardened `bitcoin_identity_challenges`, `bitcoin_identity_bindings`, `bitcoin_identity_audit_log`, and persistent Federated Learning tables (`fl_participants`, `fl_rounds`, `fl_updates`, `fl_approvals`, `fl_checkpoints`, `fl_audit_log`).
- `tests/bitcoin/test_release_284_p0_hardening.py` — End-to-end P0 security & cryptographic verification test suite using real ECDSA/Schnorr/Ed25519 keys (zero mock verifiers).
- `docs/RELEASE_2_8_4_SECURITY_REPORT.md` — This verification & readiness report.
- *Phase 0 baseline security inventory (pre-fix findings) is maintained internally and is not published.*

### Modified Files
- `gajahmada_ai/bitcoin/wallet_adapter.py` — Wired `verify_bip322_simple` as default production BIP-322 verifier; explicitly marked `P2WSH` and `P2SH` unsupported (`supported_proof_schemes()` returns `()`).
- `gajahmada_ai/bitcoin/identity_binding.py` — Implemented Layer-A Ed25519 node ownership verification (`build_node_ownership_payload`, `sign_node_ownership_request`), explicit `rebind=True` guard, independent `BEGIN IMMEDIATE` atomic nonce lifecycle (`CREATED -> PROCESSING -> CONSUMED | FAILED | EXPIRED`), rate limiting on both challenge creation and verification, and `cleanup_expired_challenges()`.
- `gajahmada_ai/bitcoin/__init__.py` — Exported `verify_bip322_simple`, `build_node_ownership_payload`, `sign_node_ownership_request`.
- `gajahmada_ai/api/bitcoin_routes.py` — Enforced required `node_id` & `node_ed25519_signature` fields on `POST /api/v2/bitcoin/identity/challenge`, added `rebind` and `expected_address`, mapped `PermissionError -> 403`, `EXISTING_BINDING_REQUIRES_EXPLICIT_REBIND -> 409`, and `RATE_LIMITED -> 429`.
- `gajahmada_ai/learning/federated.py` — Upgraded to persistent SQLite WAL (`federated_learning.db`), Trusted Participant Registry with poisoning quarantine, actual checkpoint weight-delta application (`model.pt` via PyTorch `GNNMTransformer` + forward inference smoke test, and `weights.json` fallback), Ed25519-signed operator approval (`sign_operator_approval`), and real checkpoint rollback verifying restored SHA-256.
- `gajahmada_ai/api/server.py` — Wired `BitcoinWalletAdapter` with production BIP-322 verification and persistent `FederatedLearningCoordinator` into runtime initialization.
- `.github/workflows/ci.yml` — Added dedicated Release 2.8.4 P0 Security & Cryptographic Hardening test step and Bitcoin secret-leak regex patterns (`__cookie__:<hex>`, BIP-32 `xprv`/`tprv`/`yprv`/`zprv`).
- `tests/bitcoin/test_phase2_identity.py`, `tests/bitcoin/test_phase3_gip_adapter.py`, `tests/learning/test_phase4_federated_learning.py` — Updated existing suites to enforce Layer-A Ed25519 node signatures, explicit `rebind=True`, and Ed25519-signed FL operator approvals.
- `README.md`, `CHANGELOG.md` — Updated release version, security report links, and changelog.

---

## 3. Security Design Summary

### P0-1: Two-Layer Node & Wallet Ownership
1. **Layer A (GajahMada Node Ownership):** Before issuing a Bitcoin challenge, `create_challenge()` builds a canonical JSON payload (`node_id`, `bitcoin_network`, `bitcoin_address`, `challenge_domain`, `proof_scheme`, `rebind`) and verifies the caller's Ed25519 signature against `node_id` (which is the node's Ed25519 public key) and checks revocation status. Any missing, forged, or cross-node signature fails closed (`403 Forbidden`) and writes an audit record.
2. **Explicit Rebind Guard:** If `node_id` already has an active `VERIFIED` binding, `create_challenge(..., rebind=False)` is rejected (`409 Conflict`). Replacement requires an explicit Ed25519-signed request with `rebind=True`; on completion, prior bindings are marked `REPLACED` with `replaced_by_binding_id` preserved in history.
3. **Layer B (Bitcoin Wallet Ownership):** `verify_and_bind()` verifies the Bitcoin signature against the exact challenge message, network, domain, and optional `expected_address`.

### P0-2: Real Production BIP-322 Simple Verification (`P2WPKH` & `P2TR`)
- Implemented directly in `gajahmada_ai/bitcoin/bip322.py` with zero external blockchain binaries or heavy packages (preserving the `<50 MB` Vercel footprint):
  - Tagged hash `SHA256(SHA256("BIP0322-signed-message") || SHA256("BIP0322-signed-message") || msg)`
  - Canonical virtual `to_spend` and `to_sign` transactions
  - **P2WPKH (SegWit v0):** Witness `[der_sig || sighash_type, compressed_pubkey]`, verifies `HASH160(pubkey) == witness_program`, BIP-143 sighash, low-S ECDSA secp256k1 verification
  - **P2TR (Taproot v1):** Witness `[64/65-byte Schnorr sig]`, BIP-341 Taproot sighash, BIP-340 Schnorr verification against x-only output key
  - **Fail-Closed Unsupported Scripts:** `P2WSH` and `P2SH` explicitly return `supported_proof_schemes() == ()` and fail closed.

### P0-3: Atomic Nonce Consumption State Machine
- Challenge lifecycle: `CREATED -> PROCESSING -> CONSUMED | FAILED | EXPIRED`.
- **Step 1 (Independent `BEGIN IMMEDIATE` transaction):** Validates existence, state `== 'CREATED'`, expiration, network, domain, and address, then atomically executes `UPDATE ... SET state = 'PROCESSING' WHERE challenge_id = ? AND state = 'CREATED'`. Only one concurrent caller can win `rowcount == 1`. Terminal errors (`EXPIRED`, `FAILED`) commit cleanly before raising exceptions outside the transaction context.
- **Step 2 (Outside DB transaction):** Runs cryptographic verification (`verify_ownership_proof`).
- **Step 3 (Independent `BEGIN IMMEDIATE` transaction):** Commits terminal `FAILED` (permanently unusable; never rolled back) or `CONSUMED` + `VERIFIED` binding atomically, then raises any rejection error after commit.

### P0-4: Persistent, Verifiable Federated Learning & Signed Governance
- **SQLite WAL Persistence:** `federated_learning.db` persists participants, rounds, updates, Ed25519-signed approvals, promoted checkpoints, and audit logs across coordinator restarts.
- **Trusted Participant Registry & Poisoning Quarantine:** Unregistered or quarantined nodes are rejected; NaN/Inf or L2-norm violations trigger automatic quarantine.
- **Real Checkpoint Application & Inference Smoke Test:** `apply_round_to_checkpoint()` applies aggregated deltas to real `model.pt` (PyTorch `GNNMTransformer` state dict + reload + forward pass smoke test) or `weights.json`, computing canonical SHA-256 digests before and after.
- **Ed25519-Signed Operator Approval:** `approve_round()` verifies an Ed25519 signature over canonical `(round_id, candidate_sha256, eval_report_sha256, approver_id, approver_role)` against registered authorized approver keys; unsigned or mismatched-hash approvals fail closed.
- **Real Rollback:** `rollback_to_checkpoint()` restores the prior checkpoint file on disk and verifies the restored SHA-256 matches the immutable checkpoint registry.

---

## 4. Tests Added, Executed & Actual Results

### Tests Added / Hardened
1. `tests/bitcoin/test_release_284_p0_hardening.py`:
   - `test_p0_node_ownership_rebind_and_atomic_nonce_consumption` (Layer-A rejection, cross-node hijack block, silent rebind block, explicit signed rebind, failed-verify `FAILED` persistence, concurrent replay race with `ThreadPoolExecutor`, expired challenge cleanup)
   - `test_production_bip322_p2wpkh_and_p2tr_real_crypto` (real secp256k1 ECDSA P2WPKH & BIP-340 Schnorr P2TR signing/verification, tampered message/signature rejection, wrong-address rejection, `P2WSH`/`P2SH` fail-closed rejection)
   - `test_p0_federated_learning_persistent_checkpoint_and_signed_approval` (SQLite WAL restart persistence, participant quarantine, real checkpoint delta application + SHA-256 verification, forged/unsigned approval rejection, valid Ed25519 approval, and real checkpoint rollback)
2. Updated `tests/bitcoin/test_phase2_identity.py`, `tests/bitcoin/test_phase3_gip_adapter.py`, `tests/learning/test_phase4_federated_learning.py`.

### Actual Test Run Results
Command executed on 2026-12-03:
```bash
python3 -m pytest -q -p no:cacheprovider \
  tests/bitcoin/ \
  tests/learning/ \
  tests/network/ \
  tests/security/test_gip_id_1_0.py \
  tests/awi/test_awi_suite.py \
  tests/release_282/test_release_282_matrix.py \
  tests/survival/
```
- **Result:** **`87 passed, 0 failed`** in `27.01s`.
- **Pre-existing Baseline Note (Unrelated to 2.8.4):** `tests/knowledge/test_hybrid_knowledge_api_endpoints_and_rbac` was already failing at baseline `v2.8.3` (`e156287`) before Release 2.8.4 changes and remains untouched/out-of-scope for this security patch.

---

## 5. Known Limitations
1. **BIP-322 Script Coverage:** `P2WPKH` (SegWit v0) and `P2TR` (Taproot v1) are implemented and cryptographically verified. `P2WSH` and `P2SH` BIP-322 script evaluation are explicitly unsupported and fail closed.
2. **Bitcoin Core Live Regtest/Mainnet Integration:** Unit and mock-transport RPC tests pass, but live `bitcoind` regtest/signet/mainnet daemon integration has not yet been executed inside GitHub Actions CI.
3. **Federated Learning Scale:** End-to-end checkpoint delta application, persistence, signed approval, and rollback are verified locally on disk; distributed multi-node WAN federated training over GIP/2.0 has not yet been benchmarked on a live multi-GPU cluster.
4. **BumbleCore-300M Convergence:** Remains an experimental checkpoint (`global_step = 944`, `32.90M` tokens, `val_loss = 5.3303`) independent of Release 2.8.4 security hardening.

---

## 6. Deployment & Migration Instructions
1. **Database Migration:** Apply `gajahmada_ai/storage/migrations/003_bitcoin_identity_and_federated_learning.sql` (SQLite instances auto-initialize tables and idempotent column upgrades on startup; PostgreSQL/Supabase operators should run migration `003` explicitly).
2. **Feature Flags (Safe Defaults):**
   - `GAJAHMADA_BITCOIN_ENABLED=false` (opt-in; node operates normally without Bitcoin Core)
   - `GAJAHMADA_FEDERATED_LEARNING_ENABLED=false` (opt-in; requires explicit `GAJAHMADA_FL_DB_PATH` and registered Ed25519 approver keys)
3. **Client Breaking Change (Intentional Security Hardening):** Callers of `POST /api/v2/bitcoin/identity/challenge` must now supply `node_id` and `node_ed25519_signature` (signed via `sign_node_ownership_request`) and set `rebind: true` when intentionally replacing an active wallet binding.

---

## 7. Production Readiness Assessment

| Capability | Implemented | Unit Tested | Integration Tested | CI Verified | Production Verified |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **P0-1: Two-Layer Ed25519 Node Ownership & Explicit Rebind** | Yes | Yes | Yes (FastAPI TestClient + SQLite WAL) | Pending PR/Push Run | No (Staging Ready) |
| **P0-2: Real BIP-322 Simple (`P2WPKH` & `P2TR`) Verifier** | Yes | Yes | Yes (Real ECDSA + BIP-340 Schnorr) | Pending PR/Push Run | No (Needs live wallet interop test) |
| **P0-3: Atomic Nonce Lifecycle & Concurrency Guard** | Yes | Yes | Yes (Multi-thread SQLite WAL race) | Pending PR/Push Run | No (Staging Ready) |
| **P0-4: Persistent FL, Real Checkpoint Delta, Signed Approval & Rollback** | Yes | Yes | Yes (Disk restart + SHA-256 + Ed25519) | Pending PR/Push Run | No (Staging Ready; opt-in flag) |
| **CI P0 Gate & Bitcoin Secret Scanner** | Yes | N/A | Local verified | Pending PR/Push Run | No |
