# GUNE — Capability Model (`GUNE_CAPABILITY_MODEL.md`)

**Status:** `Implemented`, `Tested`, `Runtime verified`.

## 1. Contribution Policy: `ALL — CAPABILITY-BASED`

Every eligible node may participate in all GajahMada functions permitted by its verified hardware, runtime, deployment, and authorization state.

## 2. 7 Capability Categories (`gajahmada_ai/enrollment/capabilities.py`)

| Category | Fields |
| :--- | :--- |
| `gateway` | `api_communication`, `request_routing`, `gip_communication`, `node_discovery`, `heartbeat` |
| `knowledge` | `knowledge_sync`, `retrieval`, `rag`, `knowledge_graph`, `approved_contribution` |
| `inference` | `inference_proxy`, `remote_model_access`, `local_model_inference`, `model_health_reporting` |
| `compute` | `cpu_cores`, `ram_mb`, `gpu_available`, `gpu_name`, `vram_mb`, `storage_mb`, `runtime` |
| `training` | `local_training`, `collaborative_eligible`, `federated_eligible`, `checkpoint_submission` |
| `recovery` | `checkpoint_storage`, `recovery_support`, `durable_job_execution` |
| `blockchain` | `bitcoin_rpc_available`, `regtest_capable`, `anchoring_capable` |

## 3. 4 Verification Levels & Anti-Spoofing

- `SELF_REPORTED` → `RUNTIME_VERIFIED` → `HARDWARE_VERIFIED` → `AUTHORIZED`.
- **Anti-Spoofing:** If a `vercel` serverless node claims `gpu_available=true`, `local_training=true`, or `durable_job_execution=true` without an independently attested external compute worker, `CapabilityAssessor` marks the enrollment **`QUARANTINED`** (`FALSE_SERVERLESS_CAPABILITY_DECLARATION`, HTTP `422`) and issues zero credentials.
- **Capability Updates & Downgrades:** `PUT /api/v2/nodes/capabilities` requires a strictly increasing `capability_version` signed by the node and immediately syncs downgraded scopes into `gdpacs_credential_scopes` and `gune_gip_peers`.
