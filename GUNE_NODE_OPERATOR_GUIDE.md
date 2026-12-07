# GUNE — Node Operator Guide (`GUNE_NODE_OPERATOR_GUIDE.md`)

**Status:** `Implemented`, `Tested`, `Runtime verified`.

## 1. Langkah-Langkah Menambahkan Node Enrollment Baru

### Opsi A — Melalui Dashboard UI (`🔐 PAIRING & KEYS`)
1. Buka Dashboard GajahMada, klik tombol **`🔐 PAIRING & KEYS`** di bilah atas, lalu pilih tab **`UNIVERSAL NODES (GUNE)`**.
2. Pada panel **`+ Tambah Node Enrollment Baru`**, isi `deployment_id` (mis. `dpl-fork-01`), `fork_repo` (mis. `username/gajahmada-ai`), dan pilih `runtime_environment` (`vercel`, `server`, `gpu_server`, `local`, atau `cloud`).
3. Klik **`⚡ BUAT PERINTAH ENROLLMENT`** lalu **`📋 COPY SCRIPT`**, dan jalankan perintah tersebut di terminal/server node baru Anda.
4. Klik **`⟳ REFRESH`** pada modal untuk melihat node baru berstatus **`ACTIVE`**, lengkap dengan *capability manifest*, *signed enrollment receipt*, dan riwayat *enrollment*.

### Opsi B — Enrolling Node Lokal, Dedicated Server, atau GPU Server (Python / CLI)

```python
from gajahmada_ai.enrollment import FileBackedVault, VercelNodeAdapter
from gajahmada_ai.security.crypto import NodeIdentity

identity = NodeIdentity(key_path="./node_key.pem")  # 0600 protected PEM
adapter = VercelNodeAdapter(
    central_url="https://your-central-node.example",
    identity=identity,
    vault=FileBackedVault("./knowledge_store/gune_vault.json"),
    deployment_id="server-prod-01",
    fork_repo="your-org/gajahmada-ai",
    runtime_environment="server",  # local | server | gpu_server | cloud | vercel
)
result = adapter.enroll_or_resume()
print("State:", result["state"], "Credential ID:", adapter.credential_id)
```

### Opsi C — Enrolling Fork Independen di Vercel
1. Buat kunci Ed25519 baru (jangan menyalin kunci Central):
   `python3 -c "from gajahmada_ai.security.crypto import NodeIdentity; print(NodeIdentity(key_path=None).export_private_key_b64())"`
2. Simpan outputnya ke Vercel Encrypted Environment Variables sebagai `GAJAHMADA_NODE_PRIVATE_KEY_B64`.
3. Jalankan `VercelNodeAdapter(..., identity=NodeIdentity(key_path=None, allow_env_key_secret=True), runtime_environment="vercel").enroll_or_resume()` dan jadwalkan `send_heartbeat_and_poll_jobs()`.

## 2. Lifecycle Operations

- **Heartbeat & Job Polling:** `adapter.send_heartbeat_and_poll_jobs(job_handler=...)`
- **Credential Rotation:** `adapter.renew_credential(grace_period_sec=120)` (or `↻ ROTATE KEY` in Dashboard `🔐 PAIRING & KEYS → UNIVERSAL NODES (GUNE)`).
- **Suspend / Revoke:** Available via `POST /api/v2/nodes/suspend`, `POST /api/v2/nodes/credential/revoke`, or Dashboard buttons.
- **Re-Enrollment After Key Replacement:** Rotate via `NodeIdentity.rotate_key()` and pass `rotation_certificate` to `POST /api/v2/nodes/enroll`.
