# GajahMada AI — Hybrid Bitcoin Integration Guide

**Package:** `gajahmada_ai/bitcoin/` · **API Prefix:** `/api/v2/bitcoin/*` · **Default State:** Disabled (`GAJAHMADA_BITCOIN_ENABLED=false`)

GajahMada AI integrates Bitcoin as an **independent, optional external infrastructure layer** for verifiable identity binding, cryptographic commitment anchoring, and service payment settlement — without replacing GIP/2.0 networking, Ed25519 node identity, MetaMask SIWE (`gip_id.py`), GNNM/BumbleCore inference, or internal PoI `CreditLedger` accounting.

---

## 1. Capability Maturity & Honest Runtime Status

| Capability | Module | Status | Default |
| :--- | :--- | :--- | :--- |
| Bitcoin Core Typed RPC Client (`.cookie` + `rpcauth`) | `gajahmada_ai/bitcoin/rpc_client.py` | **Implemented & Tested** | Disabled (`false`) |
| Node Monitor, Sync/IBD, Pruned/Full, Mainnet Guard | `gajahmada_ai/bitcoin/node_monitor.py` | **Implemented & Tested** | Disabled (`false`) |
| Non-Custodial Wallet Adapter & Address Validator | `gajahmada_ai/bitcoin/wallet_adapter.py` | **Implemented & Tested** | Disabled (`false`) |
| Hybrid Bitcoin ↔ Ed25519 Node Identity Binding | `gajahmada_ai/bitcoin/identity_binding.py` | **Implemented & Tested** | Disabled (`false`) |
| Bitcoin-Aware GIP/2.0 Peer Capability Adapter | `gajahmada_ai/bitcoin/gip_adapter.py` | **Implemented & Tested** | Optional (legacy-safe) |
| Federated Learning Coordinator (Poisoning + Eval Gates) | `gajahmada_ai/learning/federated.py` | **Implemented (Feature-Flagged)** | Disabled (`false`) |
| Off-Chain Commitment Anchoring (`OP_RETURN` 38B) | `gajahmada_ai/bitcoin/anchoring.py` | **Implemented & Tested** | Disabled (`false`) |
| Unified Survival Core × Bitcoin Integration Bridge (Persistent Anchor Queue, Recovery Proof, Model Adapters) | `gajahmada_ai/integration/` (`bitcoin_bridge.py`, `survival_core.py`, `model_adapters.py`) | **Implemented & Integration Tested** | Disabled (`false`, fail-safe offline mode) |
| Confirmation & Reorganization Tracker | `gajahmada_ai/bitcoin/confirmation_tracker.py` | **Implemented & Tested** | Disabled (`false`) |
| On-Chain Bitcoin Settlement & Tx Verifier | `gajahmada_ai/bitcoin/settlement.py` | **Implemented & Tested** | Disabled (`false`) |
| Lightning Network Adapter | `LightningPaymentAdapter` (ABC) | **Optional Interface (Planned)** | Not enabled |

---

## 2. Feature Flags & Environment Variables

All flags default to `false` / `regtest` (safe for Vercel Control Plane and local-only GajahMada nodes):

```bash
GAJAHMADA_BITCOIN_ENABLED=false
GAJAHMADA_BITCOIN_NETWORK=regtest              # regtest | testnet | signet | mainnet
GAJAHMADA_BITCOIN_RPC_URL=http://127.0.0.1:18443
GAJAHMADA_BITCOIN_RPC_USER=
GAJAHMADA_BITCOIN_RPC_PASSWORD=
# GAJAHMADA_BITCOIN_RPC_COOKIE_FILE=/path/to/.bitcoin/regtest/.cookie
GAJAHMADA_BITCOIN_RPC_CONNECT_TIMEOUT_S=3.0
GAJAHMADA_BITCOIN_RPC_REQUEST_TIMEOUT_S=10.0
GAJAHMADA_BITCOIN_ALLOW_REMOTE_RPC=false       # Blocks non-localhost RPC unless explicitly true
GAJAHMADA_BITCOIN_ALLOW_MAINNET_FINANCIAL=false
GAJAHMADA_BITCOIN_WALLET_ENABLED=false
GAJAHMADA_BITCOIN_IDENTITY_ENABLED=false
GAJAHMADA_BITCOIN_ANCHORING_ENABLED=false
GAJAHMADA_BITCOIN_SETTLEMENT_ENABLED=false
GAJAHMADA_FEDERATED_LEARNING_ENABLED=false
```

---

## 3. REST API Endpoints (`/api/v2/bitcoin/*`)

- `GET /api/v2/bitcoin/status` — Truthful subsystem status (`bitcoin_connector_active`, `bitcoin_rpc_connected`, `bitcoin_node_synced`, `bitcoin_wallet_available`, `bitcoin_identity_verified`, `bitcoin_anchoring_active`, `bitcoin_settlement_active`). Never exposes RPC credentials.
- `GET /api/v2/bitcoin/network` — Chain, block/header height, verification progress, IBD, peer count.
- `GET /api/v2/bitcoin/node/health` — Detailed health (`HEALTHY | DEGRADED | UNAVAILABLE | NOT_CONFIGURED`), pruned/full mode, Mainnet readiness.
- `GET /api/v2/bitcoin/wallet/status` — Non-custodial wallet status & supported proof schemes (`BIP322`, `BITCOIN_SIGNED_MESSAGE`).
- `GET /api/v2/bitcoin/peers` — Discovered Bitcoin-aware GIP/2.0 peers.
- `POST /api/v2/bitcoin/identity/challenge` — Issue single-use, time-bounded ownership challenge.
- `POST /api/v2/bitcoin/identity/verify` — Verify proof & bind Bitcoin address to Ed25519 `node_id`.
- `GET /api/v2/bitcoin/identity/bindings` — List verified bindings.
- `DELETE /api/v2/bitcoin/identity/binding` — Revoke binding *(requires `X-API-Key` Operator/Admin)*.
- `GET /api/v2/bitcoin/anchoring` & `GET /api/v2/bitcoin/anchoring/{anchor_id}` — List/inspect anchors.
- `POST /api/v2/bitcoin/anchoring/prepare` — Prepare canonical 38-byte `OP_RETURN` commitment *(requires `X-API-Key` Operator/Admin)*.
- `POST /api/v2/bitcoin/settlement/quote`, `GET /api/v2/bitcoin/settlement/{id}`, `POST /api/v2/bitcoin/settlement/{id}/verify` — Idempotent settlement quote & confirmation-gated payment verification.

---

## 4. Regtest Demonstration Procedure

1. Start Profile B (`regtest` Full Node + GajahMada Node):
   ```bash
   GAJAHMADA_BITCOIN_ENABLED=true \
   GAJAHMADA_BITCOIN_NETWORK=regtest \
   GAJAHMADA_BITCOIN_IDENTITY_ENABLED=true \
   GAJAHMADA_BITCOIN_ANCHORING_ENABLED=true \
   GAJAHMADA_BITCOIN_SETTLEMENT_ENABLED=true \
   GAJAHMADA_BITCOIN_RPC_USER=gm_regtest \
   GAJAHMADA_BITCOIN_RPC_PASSWORD=change_me_local_only \
   docker compose -f docker-compose.bitcoin.yml --profile full-node up -d
   ```
2. Verify health: `curl http://127.0.0.1:8000/api/v2/bitcoin/node/health`
3. Run deterministic offline Regtest test suite:
   ```bash
   python3 -m pytest -q tests/bitcoin/ tests/learning/test_phase4_federated_learning.py
   ```

---

## 5. Rollback Procedure

To disable all Bitcoin & Federated Learning subsystems immediately without touching core GajahMada AI services:
1. Set `GAJAHMADA_BITCOIN_ENABLED=false` and `GAJAHMADA_FEDERATED_LEARNING_ENABLED=false`.
2. Restart the API process (or stop `docker-compose.bitcoin.yml` Bitcoin containers).
3. All `/api/v2/bitcoin/*` read routes gracefully return `NOT_CONFIGURED`, all write routes fail closed (`503`), and GNNM, AWI, GIP/2.0, SIWE, MemoryManager, and PoI `CreditLedger` continue operating normally.
