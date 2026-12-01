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

## Status Implementasi (Release 2.6)

| Fase | Modul Utama | Status | Catatan Kejujuran Teknis |
| :--- | :--- | :---: | :--- |
| **Fase 1 — Self-Awareness & Health Intelligence** | `survival/monitor.py`, `survival/threat.py`, `blockchain/intelligence_ledger.py`, `/brain` UI | ✅ Aktif | Deterministik (0–100 health score, `NOMINAL`/`WARNING`/`CRITICAL`/`TERMINAL`), signed `HEALTH_REPORT` & `THREAT_DETECTED` di ledger, alert visual di `/brain`. |
| **Fase 2 — Distributed State & Node Discovery** | `survival/state.py`, `survival/scout.py`, `memory/distributed.py`, `config.yaml` | ✅ Aktif | Snapshot terkompresi `< 50 MB` (`AES-256-GCM` + `Ed25519`), `NodeScout` ber-consent, replikasi memori quorum (`min_quorum=3`) + signed LWW. |
| **Fase 3 — Survival Agent & Autonomous Migration** | `survival/agent.py`, `survival/migration.py`, `survival/gateway.py`, `api/survival_routes.py` | ✅ Aktif | `HARD_LIMITS` terkunci, strategi `SHADOW`/`FAILOVER`/`SPLIT`, `HumanApprovalGateway` (timeout 300s → safe abort), hard & soft kill switch. |
| **Fase 4 — Proof-of-Intelligence (PoI) Economy** | `blockchain/contribution.py`, `blockchain/credit_ledger.py`, `/api/v2/blockchain/*` | ✅ Aktif | Kalkulator reward PoI 100% deterministik terintegrasi `relevance_score` & `QualityFilter`, saldo & pengeluaran immutable di `IntelligenceLedger`. |
| **Fase 5 — Learned Survival & Long-Horizon Planning** | `survival/memory.py` | 🔒 Terkunci Prasyarat | Memori episode `AGENT`-scoped, deteksi pola berulang deterministik, dan proposal goal `<= 24h` berbasis whitelist sudah aktif. **Prediksi neural (`Predictive Threat Model`) sengaja dikunci (`PREREQUISITE_NOT_MET_3_28B_TOKENS`)** hingga `GNNM-BumbleCore-300M` menyelesaikan training penuh `3.28B` token (saat ini `3,932,160` token). |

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
| `/api/v2/survival/status` | `GET` | Public / Operator | Status survival layer, `ThreatLevel`, `visual_alert`, & status prasyarat Fase 5 |
| `/api/v2/survival/health-history` | `GET` | Operator | Riwayat snapshot kesehatan & deteksi ancaman |
| `/api/v2/survival/peers` | `GET` | Operator | Evaluasi kandidat node refuge, status consent, & skor trust |
| `/api/v2/survival/approve` | `POST` | Admin | Setujui & eksekusi rencana migrasi yang berstatus `PENDING_APPROVAL` |
| `/api/v2/survival/abort` | `POST` | Admin | Batalkan rencana migrasi |
| `/api/v2/survival/shutdown` | `POST` | Admin | **Kill switch** (`hard` atau `soft`) — menghentikan semua aktivitas survival |
| `/api/v2/blockchain/contributions` | `GET` | Operator | Leaderboard kontribusi PoI & saldo compute credits per node |
| `/api/v2/blockchain/ledger` | `GET` | Operator | Audit trail lengkap & verifikasi integritas `IntelligenceLedger` |
