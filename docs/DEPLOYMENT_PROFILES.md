# GajahMada AI — Hybrid Node Deployment Profiles

All hybrid Bitcoin profiles are defined in [docker-compose.bitcoin.yml](../docker-compose.bitcoin.yml), keeping [docker-compose.inference.yml](../docker-compose.inference.yml) and [vercel.json](../vercel.json) untouched.

## Deployment Profile Matrix

| Profile | Compose Flag | Included Services | Security & Resource Notes |
| :--- | :--- | :--- | :--- |
| **Profile A — AI Node Only** | `--profile ai-node` | `gajahmada-ai-node` | Default `GAJAHMADA_BITCOIN_ENABLED=false`; optional remote Bitcoin adapter. |
| **Profile B — AI + Bitcoin Full Node** | `--profile full-node` | `gajahmada-ai-node`, `bitcoin-core` | Full txindex verification; RPC strictly inside `gajahmada_btc_internal` (`internal: true`); 4 GB RAM cap. |
| **Profile C — AI + Bitcoin Pruned Node** | `--profile pruned-node` | `gajahmada-ai-node`, `bitcoin-core-pruned` | `-prune=2048` cap for low-storage nodes; 2 GB RAM cap; internal RPC only. |
| **Profile D — BumbleCore Inference Node** | `--profile inference-node` | `gajahmada-inference-node` | Non-root `Dockerfile.inference` + optional Bitcoin identity/settlement adapter. |
| **Profile E — Institutional Sovereign Node** | `--profile institutional-node` | `gajahmada-institutional-node` | Bound to `127.0.0.1` behind institutional reverse proxy; settlement & FL disabled by default; anchoring optional. |

## Vercel Control Plane Boundary

Do **not** run Bitcoin Core, PyTorch model training, or heavyweight inference inside Vercel Free. On Vercel, keep `GAJAHMADA_BITCOIN_ENABLED=false` (default) so the control plane remains `<50 MB` and all Bitcoin endpoints return truthful `NOT_CONFIGURED` responses.

## Secret Management Checklist

- Never commit `.env`, `.cookie`, `GAJAHMADA_BITCOIN_RPC_PASSWORD`, `node_key.pem`, or wallet seed phrases.
- Never publish Bitcoin Core RPC ports (`8332`, `18332`, `18443`) to `0.0.0.0` on public host interfaces.
- Keep `GAJAHMADA_BITCOIN_ALLOW_MAINNET_FINANCIAL=false` until explicit operator readiness audit is completed.
