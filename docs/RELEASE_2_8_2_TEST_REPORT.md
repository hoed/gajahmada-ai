# GAJAHMADA AI RELEASE 2.8.2 — TEST & VERIFICATION REPORT

**Date:** 2026-12-02  
**Suite Command:** `python3 -m pytest -q -p no:cacheprovider`  
**Result:** **`329 passed, 16 skipped, 0 failed`** (`85.11s`)  
**Frontend Syntax Check:** `node --check interface/html/app.js interface/html/platform.js interface/html/brain.js` → exit code `0`

---

## 1. Historical CI Failures — Verified Fixed (6/6 Passing)
1. `test_current_president_question_still_answered` — **PASSED** (AWI no longer overwrites already-verified high-relevance internal/world-facts answers).
2. `test_foreign_leader_query_does_not_falsely_match_indonesian_corpus` — **PASSED** (`GAJAHMADA_AWI_OFFLINE=1` prevents live web contamination during offline unit tests).
3. `test_api_unknowable_question_declines` — **PASSED** (`AWIQueryRouter` detects future/unanswerable questions -> `ABSTAIN_UNANSWERABLE`).
4. `test_api_incoherent_native_output_is_not_presented_and_not_claimed` — **PASSED** (controlled lower-temp retry + quality gate rejects incoherent native outputs).
5. `test_conversational_beats_legacy_on_naturalness_and_context` — **PASSED** (honesty, naturalness, context, and provenance thresholds met without lowering thresholds).
6. `test_unknown_fact_is_declined_not_fabricated` — **PASSED** (`ResponseComposer` natural Indonesian abstention preserved).

---

## 2. Verification Status Breakdown (Honest Reporting)

| Category | Status | Details |
|---|---|---|
| **Implemented & Tested (Automated Python + FastAPI)** | **VERIFIED (`329 passed`)** | AWI offline guard, future/fictional abstention, 5-axis verification statuses, direct answer extraction, incoherence retry, GIP-ID 1.1 SIWE/EIP-712/ERC-1271, `/api/v2/gip-id/{nonce,verify,session,logout,wallets,config}`, idempotent node registration, `MANUAL`/`HYBRID`/`AUTOMATIC` provisioning policies, SQL migration `002_gip_id_sessions.sql`. |
| **Implemented & Syntax-Checked (Desktop Browser UI)** | **IMPLEMENTED (JS Syntax OK)** | EIP-6963 multi-wallet discovery, WalletConnect v2 (`@walletconnect/ethereum-provider` dynamic ESM loader), backend `/session` verification on load, `/logout`, copy address, shortened `0x1234...ABCD`, `accountsChanged`/`chainChanged`/`disconnect` handlers, responsive mobile CSS. |
| **Tested on Physical Android / iOS Device** | **NOT YET TESTED ON PHYSICAL HARDWARE** | Mobile deep-link handoff & WalletConnect v2 QR/mobile pairing are implemented in `app.js` and require live testing on a physical Android/iOS device with MetaMask Mobile / Trust Wallet after deployment. |
| **Requires External Configuration** | **CONFIG REQUIRED** | Set `GAJAHMADA_WALLETCONNECT_PROJECT_ID` in Vercel/server `.env` to enable WalletConnect v2 QR modal & mobile relay; optionally apply `gajahmada_ai/storage/migrations/002_gip_id_sessions.sql` in Supabase for cross-instance persistent sessions. |
