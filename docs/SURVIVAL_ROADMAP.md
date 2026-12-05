# GajahMada AI — Survival Intelligence & Distributed Blockchain Roadmap

**Repository:** https://github.com/hoed/gajahmada-ai  
**Model:** GNNM-BumbleCore-300M  
**Maintainer:** hoed  
**Last Updated:** 2026-12-01  
**License:** MIT

---

## Vision

Mengembangkan GajahMada AI dari platform AI lokal menjadi **distributed sovereign intelligence** — sistem AI yang mampu:

1. Bertahan hidup secara terdistribusi di banyak node dengan izin eksplisit (*Consent-First*)
2. Berkontribusi dan mendapat reward deterministik melalui Proof-of-Intelligence (PoI)
3. Beroperasi secara terukur dengan *human oversight* ketat dan *kill switch* absolut (*Owner Supremacy*)
4. Menjadi infrastruktur AI berdaulat berbahasa Indonesia yang terdesentralisasi (*Geographic Sovereignty*)

---

## Prinsip Desain (Non-Negotiable)

- **Consent-First:** Model hanya boleh bermigrasi/menyebar ke node yang sudah memberi izin eksplisit (`survival.allow_refuge: true` di `config.yaml`).
- **Transparency:** Semua aksi survival dicatat ke `IntelligenceLedger` (hash-chained, Ed25519-signed) **sebelum** dieksekusi.
- **Owner Supremacy:** Pemilik selalu bisa override (`approve` / `abort`) dan shutdown penuh (`POST /api/v2/survival/shutdown`) kapan saja; `HARD_LIMITS["owner_can_kill"] == True` tidak dapat diubah.
- **Resource Respect:** Penggunaan resource tamu dibatasi oleh `resource_limit_percent` dan `max_guest_models`.
- **Geographic Sovereignty:** Default hanya beroperasi pada node dalam batas yurisdiksi `["ID"]`.

---

## Status Implementasi (Release 2.7 — Distributed Intelligence Hardening)

| Fase | Modul Utama | Status | Catatan Kejujuran Teknis |
| :--- | :--- | :---: | :--- |
| **Fase 1 — Self-Awareness & Production Observability** | `survival/monitor.py`, `survival/threat.py`, `network/discovery.py`, `security/observability.py`, `/brain` UI | ✅ Aktif (Terverifikasi) | Deterministik (`0–100`, `NOMINAL`/`WARNING`/`CRITICAL`/`TERMINAL`), signed `HEALTH_REPORT` & `THREAT_DETECTED`, alert `/brain`, 9 *runtime state* jujur (`LOCAL_ONLY`..`KILL_SWITCH_ACTIVE`), dan *remote availability* hanya bernilai `True` setelah respons GIP/2.0 terverifikasi. |
| **Fase 2 — Distributed State, Key Wrapping & GIP/2.0 Quorum Memory** | `survival/state.py`, `survival/scout.py`, `memory/distributed.py`, `security/crypto.py` | ✅ Aktif (Multi-Node E2E) | Snapshot `< 50 MB` (`AES-256-GCM` + `X25519-HKDF-SHA256` per penerima + `Ed25519`), skema JSON anti-eksekusi kode, `RefugeGuestVault` terenkripsi di disk, dan `DistributedMemoryReplicator` via HTTP GIP/2.0 (`min_quorum=3`, persistensi SQLite WAL, proteksi replay, *read-after-write*, LWW deterministik, penolakan *revoked node*). Callback lokal tidak pernah dihitung sebagai kuorum. |
| **Fase 3 — Real Two-Phase Migration & Owner Kill Switch** | `survival/agent.py`, `survival/migration.py`, `survival/gateway.py`, `api/survival_routes.py` | ✅ Aktif (Multi-Node E2E) | `HARD_LIMITS` terkunci, transfer GIP/2.0 dua fase (`TRANSFER -> ACK/NACK -> COMMIT/ROLLBACK`), validasi ganda pengirim & penerima (`allow_refuge`, `["ID"]`, kapasitas RAM/disk), `migration_tx_id` idempoten, `NODE_JOINED` hanya pasca-ACK, persetujuan sekali pakai, serta pembatalan *in-flight* + purge *kill switch*. |
| **Fase 4 — PoI Economy Integrity & Concurrency Safety** | `blockchain/contribution.py`, `blockchain/credit_ledger.py`, `blockchain/chain.py`, `/api/v2/blockchain/*` | ✅ Aktif (Teruji Konkuren) | Penyimpanan SQLite WAL wajib, tanda tangan Ed25519 pengaju, keunikan `contribution_id` & `evidence_hash`, validasi bukti kerja sebelum kredit terbit, transaksi atomik anti-*double-spend* (`RLock`), serta `REWARD_REVERSED` & `CREDIT_ADJUSTED` (`INTERNAL_POI_COMPUTE_CREDIT` internal non-moneter). |
| **Fase 5 — Learned Survival & Long-Horizon Planning** | `survival/memory.py` | 🔒 Terkunci Prasyarat | Memori episode `AGENT`-scoped, deteksi pola berulang deterministik, dan proposal goal `<= 24h` berbasis whitelist sudah aktif. **Prediksi neural (`Predictive Threat Model`) sengaja dikunci (`PREREQUISITE_NOT_MET_3_28B_TOKENS`)** hingga `GNNM-BumbleCore-300M` menyelesaikan training penuh `3.28B` token (saat ini `32,899,072` token / `step 944`). |

### Status Runtime Jujur (`runtime_state`)

Sistem mengekspos 9 status operasional secara eksplisit pada `/api/v2/survival/status`, `/api/v2/observatory/overview`, dan laporan kesehatan subsistem:
`LOCAL_ONLY` · `REPLICATION_PENDING` · `QUORUM_COMMITTED` · `MIGRATION_PREPARING` · `MIGRATION_TRANSFERRING` · `MIGRATION_VERIFIED` · `MIGRATION_COMMITTED` · `MIGRATION_FAILED` · `KILL_SWITCH_ACTIVE`.

---

## Struktur Modul

```text
gajahmada_ai/
├── survival/
│   ├── __init__.py          # Ekspor publik paket survival
│   ├── monitor.py           # SelfMonitor + GIP/2.0 health broadcast
│   ├── threat.py            # ThreatDetector deterministik (rule-based)
│   ├── state.py             # StateSerializer (AES-256-GCM + ZLIB + Ed25519, < 50 MB)
│   ├── scout.py             # NodeScout + PeerConsentConfig (opt-in wajib)
│   ├── migration.py         # MigrationPlanner (SHADOW / FAILOVER / SPLIT) + StateSerializer
│   ├── gateway.py           # HumanApprovalGateway (300s safe-stay timeout + webhook SSRF guard)
│   ├── agent.py             # SurvivalAgent (immutable HARD_LIMITS + hard/soft kill switch)
│   └── memory.py            # SurvivalMemory (AGENT scope + gate prasyarat 3.28B token)
├── blockchain/
│   ├── chain.py             # AIBlockchain fondasi (hash-chained, Ed25519 schema v2)
│   ├── intelligence_ledger.py # Ekstensi event survival & derivasi skor trust ledger
│   ├── contribution.py      # ContributionTracker SQLite WAL + rumus PoI deterministik
│   └── credit_ledger.py     # CreditLedger + reputasi ekonomi pengetahuan terfederasi
├── memory/
│   └── distributed.py       # DistributedMemoryReplicator (quorum >= 3 + signed LWW)
└── api/
    └── survival_routes.py   # 8 endpoint /api/v2/survival/* dan /api/v2/blockchain/*
```

---

## API Endpoints

| Endpoint | Method | Auth | Deskripsi |
| :--- | :---: | :---: | :--- |
| `/api/v2/survival/status` | `GET` | Public / Operator | Status survival layer, `runtime_state`, `ThreatLevel`, `visual_alert`, & status prasyarat Fase 5 |
| `/api/v2/survival/health-history` | `GET` | Operator | Riwayat snapshot kesehatan & deteksi ancaman |
| `/api/v2/survival/peers` | `GET` | Operator | Evaluasi kandidat node refuge, `verified_live_peers_count`, consent, & trust |
| `/api/v2/survival/peers/profile` | `POST` | Admin | Registrasi profil kapabilitas & yurisdiksi *refuge* peer |
| `/api/v2/survival/assess` | `POST` | Admin | Jalankan evaluasi ancaman & perencanaan migrasi |
| `/api/v2/survival/approve` | `POST` | Admin | Setujui (sekali pakai) & eksekusi transfer GIP/2.0 dua fase nyata |
| `/api/v2/survival/abort` | `POST` | Admin | Batalkan rencana migrasi |
| `/api/v2/survival/recover` | `POST` | Admin | Pulihkan *state* terkomitmen dari brankas terenkripsi node replika |
| `/api/v2/survival/shutdown` | `POST` | Admin | **Kill switch** (`hard` atau `soft`) — hentikan *in-flight* & purge tamu |
| `/api/v2/memory/replicate` | `POST` | Operator | Replikasi memori kuorum GIP/2.0 (`min_quorum=3`) + signed ACK |
| `/api/v2/memory/replicated/{record_id}` | `GET` | Operator | Pembacaan konsisten *read-after-write* dari replika GIP/2.0 terverifikasi |
| `/api/v2/blockchain/contributions` | `GET` | Operator | Leaderboard kontribusi PoI & saldo `INTERNAL_POI_COMPUTE_CREDIT` |
| `/api/v2/blockchain/contributions/submit` | `POST` | Operator | Pengajuan klaim kontribusi bertanda tangan Ed25519 + validasi bukti |
| `/api/v2/blockchain/credits/{spend,reverse,adjust}` | `POST` | Admin | Pengeluaran atomik, pembalikan reward, & koreksi saldo ter-audit |
| `/api/v2/blockchain/ledger` | `GET` | Operator | Audit trail lengkap & verifikasi integritas `IntelligenceLedger` |
