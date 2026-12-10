<div align="center">

<img src="interface/html/logo.png" alt="GajahMada AI Logo" width="112" />

# GajahMada AI

**Platform Hybrid AI terdesentralisasi asal Indonesia — local AI model, federated knowledge, web intelligence, dan sovereign identity dalam satu node yang bisa di-host sendiri.**

[![CI & Security Checks](https://github.com/hoed/gajahmada-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/hoed/gajahmada-ai/actions/workflows/ci.yml)
[![Release: v2.9.1](https://img.shields.io/badge/Release-v2.9.1-cyan.svg)](CHANGELOG.md)
[![Tests: 484 Passed](https://img.shields.io/badge/Tests-484%20Passed-brightgreen.svg)](docs/TECHNICAL_REFERENCE.md#verification--test-suite)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Docs: CC BY 4.0](https://img.shields.io/badge/Docs-CC%20BY%204.0-lightgrey.svg)](LICENSE-DOCS)
[![Hugging Face: BumbleCore 300M (Experimental)](https://img.shields.io/badge/%F0%9F%A4%97%20HF-BumbleCore%20300M%20(Exp)-yellow.svg)](https://huggingface.co/Hoedhud/GNNM_bumblecore_300m)

[Live Demo](https://gajahmada.vercel.app/) · [Quick Start](#quick-start) · [Features](docs/FEATURES.md) · [Benchmark](#benchmark) · [Architecture](#architecture) · [Roadmap](#roadmap) · [Contributing](#contributing)

</div>

---

## 1. Apa itu GajahMada AI

GajahMada AI adalah platform Hybrid AI terdesentralisasi asal Indonesia yang menggabungkan **local AI model**, **federated knowledge**, **web intelligence**, dan **sovereign identity** — semuanya berjalan di node milik sendiri, tanpa ketergantungan wajib ke API LLM asing.

Satu kalimatnya: **AI yang datanya tinggal di Indonesia, modelnya bisa jalan lokal, dan pengetahuannya bisa dibagi antar-node secara terkendali.**

## 2. Mengapa Indonesia membutuhkan ini

- **Ketergantungan AI asing** — layanan kritis tidak seharusnya mati saat koneksi ke luar negeri terganggu atau harga berubah sepihak.
- **Biaya inference** — model lokal kecil + retrieval membuat banyak kasus pakai jalan di CPU/GPU komoditas, bukan tagihan cloud tak terbatas.
- **Kedaulatan data** — data pemerintah, kampus, dan perusahaan tidak perlu keluar negeri untuk bisa dipakai AI.
- **Bahasa Indonesia** — pipeline training dan evaluasinya memang dibangun untuk korpus Indonesia (mC4-ID, koran Indonesia, Wikipedia ID, dst.), bukan terjemahan belakangan.
- **Federasi pengetahuan lokal** — tiap institusi menyimpan datanya sendiri, berbagi yang diizinkan saja lewat replikasi kuorum dan kontrol visibilitas per-cakupan.

## 3. Fitur utama

- ✅ **Hybrid AI** — chat + API yang menggabungkan model lokal, dokumen yang di-ingest, dan verifikasi web dengan sitasi sumber.
- ✅ **Federated Knowledge** — ingestion sekali, hybrid search (keyword + vektor + knowledge graph), lisensi dan provenance dataset tercatat per sumber.
- ✅ **Sovereign Identity (GIP-ID)** — login dompet kripto tanpa gas fee, dengan binding multi-node.
- ✅ **Local Models (BumbleCore)** — keluarga model Transformer dari nol, dilatih dengan pipeline data berizin dan benchmark independen.
- ✅ **Resilience Layer** — monitoring, failover, migrasi state, dan kill switch (“Survival” di nama kode: `gajahmada_ai/survival/`).

Detail per fitur (bahasa awam + tautan teknis): [docs/FEATURES.md](docs/FEATURES.md).

## 4. Apa yang membuatnya berbeda

| Layanan AI terpusat | GajahMada AI |
|---|---|
| Cloud terpusat | Federated — node milik sendiri |
| Model tertutup | Open source (Apache-2.0) |
| Kontrol eksternal | Sovereign — data dan kunci di tangan operator |
| Memori bersama | Memori ber-cakupan (scoped, RBAC) |
| Ketergantungan vendor | Self-hosted, tanpa API LLM asing yang wajib |

## 5. Status proyek

```text
✅ Core platform (API, web UI, chat, observatorium)
✅ Web intelligence + RAG + memori ber-cakupan
✅ Wallet identity (GIP-ID) + replikasi kuorum
✅ Dataset governance + evaluasi independen
✅ BumbleCore-12M terbit di Hugging Face + gateway live

⚠️ BumbleCore-300M dalam training (checkpoint eksperimental, step 7.496)
⚠️ Pelatihan kolaboratif / konsensus terdistribusi

🚧 Mobile node
🚧 Federation marketplace
```

## 6. Quick Start

Butuh Python 3.12+. Contoh minimal — jalankan control plane lokal:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
# buka http://127.0.0.1:8000/chat
```

Training BumbleCore-300M (kebijakan repo: lokal **hanya Windows + NVIDIA GPU**, selain itu **hanya Google Colab**):

```powershell
# Windows (PowerShell) — satu klik: cek GPU, siapkan venv, install torch CUDA, jalan + upload otomatis
.\scripts\train_bumblecore_300m_windows.ps1
```

```text
# Google Colab — buka dan Run all:
notebooks/colab_train_bumblecore_300m.ipynb
```

Panduan operasi lengkap (instalasi, node enrollment, ingestion, API, dsb.):
[docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md).

## 7. Use cases

- **Pemerintah** — AI lokal untuk layanan publik; data sensitif tidak keluar negeri.
- **Universitas** — federasi pengetahuan antar kampus; masing-masing menyimpan datanya sendiri.
- **Komunitas** — node berbagi data dan kontribusi tercatat (Proof-of-Intelligence).
- **Perusahaan** — hybrid AI internal: dokumen internal + model lokal + verifikasi web, semua di infrastruktur sendiri.

## 8. Benchmark

Angka jujur, semua dari checkpoint terukur (bukan klaim kemampuan umum):

| Model | Parameter | Data training | Hasil terukur |
|---|---|---|---|
| BumbleCore-12M | 11.24M | 19.36M token (Tesla T4) | val perplexity **7.73**; benchmark ppl 1792.5 → **28.66**, 0 regresi |
| BumbleCore-300M | 303.35M | 247.6M token (step 7.496) | val loss **4.18** (ppl ≈ 65.5), terverifikasi independen di korpus held-out disjoint (Δ 7.2e-4); **checkpoint eksperimental, belum konvergen** |
| GNNM-Tiny-01 | 0.98M | 20.14M token (CPU) | benchmark ppl 594.3 → **15.2**, 0 regresi |

Sumber: [MODEL_EVALUATION_REPORT.md](MODEL_EVALUATION_REPORT.md),
[docs/INDEPENDENT_BENCHMARK_REPORT_2_8_1.json](docs/INDEPENDENT_BENCHMARK_REPORT_2_8_1.json),
[reports/BUMBLECORE_300M_HF_CHECKPOINT_AUDIT.md](reports/BUMBLECORE_300M_HF_CHECKPOINT_AUDIT.md).
Belum ada skor MMLU/ARC/TruthfulQA — akan ditambahkan setelah 300M konvergen.

## 9. Architecture

Alur paling sederhana dulu:

```text
User
 ↓
GajahMada Node (control plane + web UI)
 ↓
Knowledge (dokumen + memori ber-cakupan)
 ↓
AI Model (lokal BumbleCore / gateway / symbolic)
 ↓
Federated Network (replikasi kuorum antar-node)
```

Diagram detail 20-komponen, matriks kapabilitas penuh, struktur repo, dan tabel endpoint dipindah ke:
**[docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md)** ·
[ARCHITECTURE.md](ARCHITECTURE.md) ·
[docs/WHITEPAPER.md](docs/WHITEPAPER.md).

## 10. Dokumentasi

- [docs/FEATURES.md](docs/FEATURES.md) — gambaran fitur bahasa awam
- [docs/TECHNICAL_REFERENCE.md](docs/TECHNICAL_REFERENCE.md) — referensi teknis lengkap (pindahan README lama)
- [docs/GNNM_BUMBLECORE_TRAINING_GUIDE.md](docs/GNNM_BUMBLECORE_TRAINING_GUIDE.md) — panduan training
- [MODEL_EVALUATION_PROTOCOL.md](MODEL_EVALUATION_PROTOCOL.md) / [MODEL_EVALUATION_REPORT.md](MODEL_EVALUATION_REPORT.md) — evaluasi
- [DATASET_LICENSE_GOVERNANCE.md](DATASET_LICENSE_GOVERNANCE.md) — tata kelola dataset
- [SECURITY.md](SECURITY.md) — kebijakan keamanan
- [CHANGELOG.md](CHANGELOG.md) — riwayat rilis

## 11. Roadmap

- Selesaikan training BumbleCore-300M (target 3.28B token) → model konvergen + skor benchmark standar (MMLU/ARC/TruthfulQA).
- Kalkulator model 1B–120B (OPTICORE/TITANFORGE) tetap sebagai **estimator analitis** — bukan headline sampai ada weight nyata.
- Pelatihan kolaboratif antar-node, mobile node, federation marketplace.
- Detail: [docs/ROADMAP.md](docs/ROADMAP.md), [docs/SURVIVAL_ROADMAP.md](docs/SURVIVAL_ROADMAP.md).

## 12. Contributing

- Baca [SECURITY.md](SECURITY.md) sebelum menyentuh auth/kunci/log.
- Jangan commit secret: `chmod 600 .env`; test tidak pernah menyentuh infrastruktur live (`tests/conftest.py`).
- Standar commit repo ini memakai trailer `Assisted-by: Cindy (https://cindy.app)` untuk perubahan berbantuan AI.
- Test cepat: `python3 -m pytest -q`.

## Our Team

**GajahMada Research & Engineering**

- Hoed
- Ronald Chandra
- Yunan Nasution

## License & Legal Disclaimer

- **Source Code:** [Apache License 2.0](LICENSE) ([NOTICE](NOTICE)).
- **Docs & Whitepaper:** [CC BY 4.0](LICENSE-DOCS).
- **Datasets:** Public statutes (**CC0 1.0**), curated GajahMada datasets (**CC BY 4.0**), upstream corpora per registry ([datasets/LICENSE-DATA.md](datasets/LICENSE-DATA.md)).

> **Legal Disclaimer:** Outputs from GajahMada AI (BumbleCore, RAG, web intelligence) are for **informational and research reference only**, **do not constitute legal advice** (*bukan nasihat hukum resmi*), and do not create an attorney-client relationship. Always verify laws and regulations with official government sources or licensed legal counsel.
