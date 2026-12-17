# GAJAHMADA AI — UNIFIED SURVIVAL CORE × BITCOIN RESILIENCE INTEGRATION REPORT

**Date:** `2026-12-07`  
**Release:** `2.9.1`

---

## 1. Architecture Integration Diagram

```
+-----------------------------------------------------------------------------+
|                     GajahMada Control Plane (FastAPI / Vercel)              |
|  /api/v2/collaborative/*   |   /api/v2/bitcoin/*   |   /api/v2/survival/*   |
+-----------------------------------------------------------------------------+
                                      │
                                      ▼
+-----------------------------------------------------------------------------+
|                        UnifiedTrainingSurvivalCore                          |
|  - NodeSurvivalManager        - TrainingJobScheduler                        |
|  - TrainingRecoveryManager    - DatasetContinuityManager                    |
|  - ModelTrainingAdapterRegistry (GNNM-Tiny-01, BumbleCore-12M, 300M, ...)   |
+-----------------------------------------------------------------------------+
           │                                 │
           ▼                                 ▼ (Optional, Fail-Safe Outage Mode)
+------------------------------+   +------------------------------------------+
| Collaborative & Recovery     |   | BitcoinIntegrationBridge                 |
| - CollaborativeCoordinator   |   | - BitcoinAnchorService (SQLite WAL Queue)|
| - AtomicCheckpointManager    |   | - BitcoinProofVerifier & RecoveryEvidence|
| - DatasetGovernanceRegistry  |   | - BitcoinIdentityAdapter (L1/L2 Sep.)    |
| - IndependentModelEvaluator  |   | - BitcoinHealthMonitor & SettlementAdpt  |
| - ModelReleaseLifecycleMgr   |   +------------------------------------------+
+------------------------------+                     │
                                                     ▼
                                   +------------------------------------------+
                                   | Existing gajahmada_ai.bitcoin.*          |
                                   | - BitcoinAnchoringService (38B GMA1 OP_R)|
                                   | - ConfirmationTracker (Reorg Detection)  |
                                   | - BitcoinIdentityBindingService (BIP-322)|
                                   | - BitcoinNodeMonitor (Mainnet Guard)     |
                                   +------------------------------------------+
```

---

## 2. Phase 0 Audit Findings & Bug Fixed

1. **Initialization Order Bug Fixed (`gajahmada_ai/api/server.py`):** `collaborative_coordinator` was previously initialized before `contribution_tracker`, receiving `None`. Moved `collaborative_coordinator` initialization after `contribution_tracker` and wired `BitcoinIntegrationBridge` + `UnifiedTrainingSurvivalCore`.
2. **Existing Modules Reused (Not Rebuilt):** `BitcoinConfig`, `BitcoinRPCClient`, `BitcoinNodeMonitor`, `BitcoinWalletAdapter`, `BitcoinIdentityBindingService`, `BitcoinAnchoringService`, `ConfirmationTracker`, `BitcoinSettlementService`, `GNNMTrainer`, `AtomicCheckpointManager`, `DatasetGovernanceRegistry`, `IndependentModelEvaluator`, `ModelReleaseLifecycleManager`, `CollaborativeTrainingCoordinator`, `NodeTrainingAgent`, `NodeIdentity`, `ContributionTracker`, `AIBlockchain`.
3. **New Modules Added:** `gajahmada_ai/integration/` (`__init__.py`, `bitcoin_bridge.py`, `model_adapters.py`, `survival_core.py`) and `tests/integration/test_survival_bitcoin_resilience_e2e.py`.
4. **Files Changed & Reasons:**
   - `gajahmada_ai/bitcoin/anchoring.py`: Additively extended `ANCHOR_SUBJECT_CODES` with `BC`, `DG`, `AU`, `ER`, `QG`, `RA`, `ML`, `SR` while preserving the 38-byte `GMA1` OP_RETURN format.
   - `gajahmada_ai/learning/collaborative.py`: Added `require_independent_eval` guard (`PENDING_EVALUATION` when validation data is missing).
   - `gajahmada_ai/api/bitcoin_routes.py`: Exposed `/anchoring/{id}/{authorize,broadcast,refresh,verify}` and `/bridge/status` observability endpoints.
   - `gajahmada_ai/api/server.py`: Fixed `collaborative_coordinator` wiring order and mounted `bitcoin_bridge` + `unified_training_survival_core`.

---

## 3. Environment Variables & Bitcoin Regtest Setup

- `GAJAHMADA_BITCOIN_ENABLED=false` (set `true` for Regtest/Testnet)
- `GAJAHMADA_BITCOIN_NETWORK=regtest` (`regtest | testnet | signet | mainnet`)
- `GAJAHMADA_BITCOIN_RPC_URL=http://127.0.0.1:18443`
- `GAJAHMADA_BITCOIN_RPC_USER`, `GAJAHMADA_BITCOIN_RPC_PASSWORD`, `GAJAHMADA_BITCOIN_RPC_COOKIE_FILE`
- `GAJAHMADA_BITCOIN_WALLET_ENABLED=false`, `GAJAHMADA_BITCOIN_IDENTITY_ENABLED=false`, `GAJAHMADA_BITCOIN_ANCHORING_ENABLED=false`, `GAJAHMADA_BITCOIN_SETTLEMENT_ENABLED=false`
- `GAJAHMADA_BITCOIN_ALLOW_MAINNET_FINANCIAL=false` (kept disabled by default; requires explicit operator authorization & fully synced Mainnet node)

**Regtest Setup (when `bitcoind` is installed on target host):**
```bash
bitcoind -regtest -daemon -server=1 -rpcuser=gmuser -rpcpassword=gmpass -txindex=1
bitcoin-cli -regtest -rpcuser=gmuser -rpcpassword=gmpass createwallet "gajahmada_regtest"
bitcoin-cli -regtest -rpcuser=gmuser -rpcpassword=gmpass -generate 101
```

---

## 4. Feature Classification & Known Limitations

| Component / Capability | Classification | Evidence & Notes |
|---|---|---|
| `UnifiedTrainingSurvivalCore` & `BitcoinIntegrationBridge` | **INTEGRATION_TESTED** | Verified anchor queue, outage retry, reorg invalidation, local recovery during Bitcoin outage, and `/api/v2/bitcoin/bridge/status`. |
| Bitcoin Regtest Anchor Lifecycle & Reorg Recovery | **INTEGRATION_TESTED** | Verified via stateful in-process Regtest JSON-RPC simulator (`bitcoind` binary not installed on this Linux host). |
| `ModelTrainingAdapterRegistry` (`GNNM-Tiny-01`, `BumbleCore-12M`, `BumbleCore-300M`) | **RUNTIME_VERIFIED** | Validated architecture/tokenizer on all 3 real on-disk checkpoints (`models/gnnm-01-tiny`, `models/gnnm-01-12m`, `models/bumblecore-300m-card-sync`) + `EXACT_RESUME` recovery. |
| Two-Process Collaborative Training + Mandatory Eval Gate | **INTEGRATION_TESTED** | 2 OS worker subprocesses (`test_collaborative_training_e2e.py`) + `PENDING_EVALUATION` gate (`test_survival_bitcoin_resilience_e2e.py`). |
| Bitcoin Mainnet Financial / Release Anchoring | **IMPLEMENTED (DISABLED BY DEFAULT)** | Guarded behind `GAJAHMADA_BITCOIN_ALLOW_MAINNET_FINANCIAL=false`; requires live `bitcoind` Mainnet sync + security review before enabling. |
| `BumbleCore-300M` Production Model Quality | **NOT PRODUCTION_READY (`NOT ESTABLISHED`)** | Checkpoint on disk at step 60 (`3.93M` tokens); requires GPU convergence + full 7-suite holdout pass + operator approval. |
