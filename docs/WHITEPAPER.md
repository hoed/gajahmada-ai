# GajahMada AI: Sovereign Decentralized AI & Web3 Node Architecture
**Technical Whitepaper v0.1 | Repository:** `hoed/gajahmada-ai`  
**Language / Bahasa:** English & Bahasa Indonesia

---

## Table of Contents / Daftar Isi
- [Part I: English Version](#part-i-english-version)
  1. [Executive Summary](#1-executive-summary)
  2. [Background & Problem Statement](#2-background--problem-statement)
  3. [Design Philosophy & Architectural Pillars](#3-design-philosophy--architectural-pillars)
  4. [High-Level System Architecture](#4-high-level-system-architecture)
  5. [Core Technical Mechanisms](#5-core-technical-mechanisms)
  6. [Security & Threat Model](#6-security--threat-model)
  7. [Comparative Advantage](#7-comparative-advantage)
  8. [Technical Roadmap](#8-technical-roadmap)
  9. [Conclusion & Governance](#9-conclusion--governance)
- [Bagian II: Versi Bahasa Indonesia](#bagian-ii-versi-bahasa-indonesia)
  1. [Ringkasan Eksekutif](#1-ringkasan-eksekutif)
  2. [Latar Belakang & Permasalahan](#2-latar-belakang--permasalahan)
  3. [Filosofi Desain & Pilar Arsitektur](#3-filosofi-desain--pilar-arsitektur)
  4. [Arsitektur Sistem Tingkat Tinggi](#4-arsitektur-sistem-tingkat-tinggi)
  5. [Mekanisme Teknis Utama](#5-mekanisme-teknis-utama)
  6. [Model Keamanan & Mitigasi Ancaman](#6-model-keamanan--mitigasi-ancaman)
  7. [Keunggulan Komparatif](#7-keunggulan-komparatif)
  8. [Peta Jalan Pengembangan](#8-peta-jalan-pengembangan)
  9. [Penutup & Tata Kelola](#9-penutup--tata-kelola)

---

# Part I: English Version

## 1. Executive Summary
**GajahMada AI** (`hoed/gajahmada-ai`) is an open-source, sovereign decentralized artificial intelligence and Web3 node architecture engineered in Python. Its core mission is to establish an autonomous, censorship-resistant, and locally verifiable AI compute network tailored for Indonesia’s digital ecosystem—eliminating reliance on centralized hyperscale cloud providers.

By unifying lightweight local neural inference, a **384-dimensional semantic engine**, and a **zero-trust Web3 attestation layer**, GajahMada AI enables community operators and organizations to run sovereign AI nodes on consumer-grade hardware while maintaining cryptographic proof of execution.

### Key Value Propositions
* **Compute Sovereignty:** Empowers independent node operators to host and execute AI workloads locally without external vendor lock-in.
* **Memory & Latency Efficiency:** Standardizes inter-node knowledge representation using compact $d = 384$ semantic embeddings, drastically reducing VRAM and RAM overhead compared to monolithic cloud models.
* **Cryptographic Verifiability:** Separates heavy off-chain neural computation from lightweight on-chain identity, reputation, and execution attestation.

---

## 2. Background & Problem Statement
The rapid adoption of artificial intelligence across Southeast Asia faces three structural bottlenecks:
1. **Infrastructure Centralization:** Frontier AI capabilities are concentrated within a handful of global cloud providers, introducing single points of failure, opaque pricing, and external governance risks.
2. **Data & Linguistic Sovereignty Gaps:** Sensitive institutional data and Indonesian regional linguistic contexts frequently traverse foreign servers during inference, creating privacy and compliance vulnerabilities.
3. **Hardware Barriers to Entry:** Conventional Large Language Models (LLMs) demand enterprise-grade GPU clusters, preventing grassroots developers and regional institutions from participating as infrastructure providers.

GajahMada AI addresses these challenges by shifting the paradigm from *centralized cloud intelligence* to a *federated mesh of autonomous, lightweight AI nodes*.

---

## 3. Design Philosophy & Architectural Pillars
The GajahMada AI node architecture is governed by four foundational principles:

* **Pillar 1 — Edge-First & Lightweight Neural Inference:** Prioritizes deterministic, low-footprint Python execution so nodes can operate reliably on modest CPU/GPU configurations.
* **Pillar 2 — 384-d Semantic Core:** Uses 384-dimensional dense vectors as the universal lingua franca for local Retrieval-Augmented Generation (RAG), agent memory, and semantic task routing across peers.
* **Pillar 3 — Zero-Trust Web3 Coordination:** Assumes nodes operate in an adversarial open network; all task claims and inference outputs are bound by cryptographic signatures, nonces, and verifiable on-chain attestations.
* **Pillar 4 — Model-Agnostic Local Adapters:** Designed to load open-weight models—including Indonesian-language LLMs and compact embedding models—through modular runtime adapters.

---

## 4. High-Level System Architecture

```text
+-------------------------------------------------------------------+
|               1. CLIENT & AUTONOMOUS AGENT LAYER                  |
|      (Local API / CLI / Multi-Agent Task Orchestration)           |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|            2. NEURAL INFERENCE & 384-d SEMANTIC ENGINE            |
|  [Tokenizer] -> [Neural Runtime] -> [L2 Norm 384-d Vector Store]  |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|              3. DECENTRALIZED P2P NODE MESH LAYER                 |
|    (Peer Discovery / Semantic Query Routing / Encrypted RPC)      |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|          4. CRYPTOGRAPHY & WEB3 SETTLEMENT LAYER                  |
|  (Node Keypair / Signed Receipts / On-Chain Attestation & Stake)  |
+-------------------------------------------------------------------+
```

1. **Client & Autonomous Agent Layer:** Exposes controlled interfaces for submitting prompts, embedding requests, and multi-step agent workflows.
2. **Neural Inference & 384-d Semantic Engine:** Executes local forward passes, generates normalized 384-d vectors, and queries local vector indices.
3. **Decentralized P2P Node Mesh Layer:** Handles peer discovery, bandwidth-aware routing, and delegation of specialized queries based on semantic proximity.
4. **Cryptography & Web3 Settlement Layer:** Manages asymmetric node identities, signs inference receipts, and anchors execution proofs and reputation updates on-chain.

---

## 5. Core Technical Mechanisms

### 5.1. The 384-Dimensional Semantic Engine
GajahMada AI adopts $d = 384$ as its baseline semantic embedding dimensionality. In vector space retrieval, a 384-dimensional float32 vector occupies only $384 \times 4 = 1,536\text{ bytes}$ ($1.5\text{ KB}$) per record while preserving strong semantic clustering performance.

* **Processing Pipeline:**
  $$\text{Input Text} \xrightarrow{\text{Tokenize}} \mathbf{T} \xrightarrow{\text{Neural Encoder}} \mathbf{v} \in \mathbb{R}^{384} \xrightarrow{\text{L2 Normalize}} \hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$$
* **Semantic Task Routing:** Each node maintains a lightweight centroid signature of its local knowledge domain. When a query vector $\hat{\mathbf{q}}$ arrives, the node computes cosine similarity ($\hat{\mathbf{q}} \cdot \hat{\mathbf{c}}$) to decide whether to resolve the task locally or route it to a higher-affinity peer.

### 5.2. Task Lifecycle & Web3 Verification (*Off-Chain Compute, On-Chain Trust*)
Executing neural networks directly on a blockchain is computationally prohibitive. GajahMada AI enforces a strict **Off-Chain Compute, On-Chain Trust** workflow:

1. **Task Dispatch:** A requester signs a task payload containing the input hash $H(\text{input})$, a unique `nonce`, and an expiration timestamp $t_{\text{exp}}$.
2. **Off-Chain Execution:** The worker node verifies model integrity, runs inference locally, and produces the output alongside its 384-d semantic fingerprint.
3. **Cryptographic Receipt Generation:** The worker node generates an execution attestation:
   $$\sigma_{\text{node}} = \text{Sign}_{\text{sk}}\Big(H(\text{input}) \parallel H(\text{output}) \parallel \text{nonce} \parallel t_{\text{exec}}\Big)$$
4. **On-Chain Attestation & Reputation:** Compact receipts or batched Merkle roots are submitted to the registry smart contract to update node uptime, reputation scores, and settlement rewards.

---

## 6. Security & Threat Model
Operating autonomous AI nodes in an open Web3 topology introduces distinct attack vectors mitigated by defense-in-depth controls:

* **Model Artifact Integrity:** Every model checkpoint or weight file is verified against an expected cryptographic digest ($\text{SHA-256}$) prior to memory loading to prevent tampered or poisoned model execution.
* **Runtime Sandboxing & Payload Bounds:** Inference workers execute under least-privilege non-root system accounts with strict payload size limits, request timeouts, and rate limiting to prevent resource exhaustion (VRAM/CPU DoS).
* **Tiered Key Management:** Nodes strictly isolate three key domains:
  1. *P2P Transport Key* (ephemeral/session encryption),
  2. *Operational Signing Key* (signing off-chain inference receipts), and
  3. *Treasury/Governance Wallet* (cold/hardware storage for staking and rewards).
* **Replay & Sybil Resistance:** Unique nonces and short expiry windows prevent replay attacks, while economic staking and challenge-based verification deter dishonest nodes from submitting fabricated inference outputs.

---

## 7. Comparative Advantage

| Dimension | GajahMada AI (`hoed/gajahmada-ai`) | Centralized Cloud AI | Monolithic Open-Weight LLMs |
| :--- | :--- | :--- | :--- |
| **Infrastructure Topology** | Decentralized P2P + Web3 Mesh | Centralized Hyperscale Data Centers | Single-Server / Local Standalone |
| **Data Sovereignty** | Full local control at the node edge | Dependent on third-party cloud policies | Full local control (no network layer) |
| **Compute Footprint** | Lightweight (384-d semantic + modular) | Heavy enterprise GPU clusters | High VRAM requirements ($7\text{B}–70\text{B}+$) |
| **Auditability** | Cryptographic receipts & on-chain proofs | Opaque proprietary server logs | Local logs only |
| **Ecosystem Role** | Autonomous coordination & inference mesh | End-to-end SaaS / API provider | Raw foundation model weights |

---

## 8. Technical Roadmap
* **Phase 1 — Core Node & 384-d Engine (`v0.1.0-alpha`):** Release foundational Python node runtime, SHA-256 model loader, and local 384-d semantic embedding pipeline.
* **Phase 2 — P2P Mesh & Cryptographic Receipts (`v0.2.0-beta`):** Implement peer discovery, signed execution receipts, replay protection, and semantic query routing.
* **Phase 3 — Smart Contract Attestation (`v0.3.0`):** Deploy node registry, reputation scoring, and dispute/challenge verification contracts.
* **Phase 4 — Nusantara Model Ecosystem (`v1.0.0`):** Introduce plug-and-play adapters for Indonesian-language foundation models and federated community knowledge bases.

---

## 9. Conclusion & Governance
GajahMada AI establishes a practical blueprint for **sovereign, community-owned AI infrastructure in Indonesia**. By combining compact 384-d semantic inference with verifiable Web3 coordination, the architecture ensures that intelligence remains open, auditable, and resilient against centralized control. Developers, AI researchers, and node operators are invited to contribute via `https://github.com/hoed/gajahmada-ai`.

---
---

# Bagian II: Versi Bahasa Indonesia

## 1. Ringkasan Eksekutif
**GajahMada AI** (`hoed/gajahmada-ai`) adalah arsitektur *node* kecerdasan buatan terdesentralisasi yang berdaulat (*Sovereign Decentralized AI*) dan terintegrasi dengan Web3, yang dikembangkan menggunakan Python. Misi utamanya adalah membangun jaringan komputasi AI yang otonom, tahan sensor, dan dapat diverifikasi secara lokal untuk ekosistem digital Indonesia—tanpa ketergantungan pada penyedia *cloud* terpusat berskala raksasa.

Dengan memadukan inferensi neural lokal yang ringan, **mesin semantik berdimensi 384 (*384-d Semantic Engine*)**, serta **lapisan atestasi Web3 tanpa kepercayaan implisit (*zero-trust*)**, GajahMada AI memungkinkan operator komunitas maupun institusi menjalankan *node* AI mandiri pada perangkat keras standar dengan bukti eksekusi kriptografis yang dapat diaudit.

### Proposisi Nilai Utama
* **Kedaulatan Komputasi (*Compute Sovereignty*):** Memberdayakan operator *node* independen untuk meng-hosting dan mengeksekusi beban kerja AI secara lokal tanpa ketergantungan pada vendor eksternal.
* **Efisiensi Memori & Latensi:** Menstandardisasi representasi pengetahuan antar-*node* menggunakan vektor semantik ringkas $d = 384$, sehingga memangkas kebutuhan VRAM dan RAM secara drastis dibandingkan model *cloud* monolitik.
* **Verifiabilitas Kriptografis:** Memisahkan komputasi neural berat di luar rantai (*off-chain*) dari pencatatan identitas, reputasi, dan bukti eksekusi yang ringan di dalam rantai (*on-chain*).

---

## 2. Latar Belakang & Permasalahan
Adopsi kecerdasan buatan di Asia Tenggara menghadapi tiga hambatan struktural utama:
1. **Sentralisasi Infrastruktur:** Kapabilitas AI mutakhir terkonsentrasi pada segelintir penyedia *cloud* global, sehingga memunculkan titik kegagalan tunggal (*single point of failure*), struktur biaya tertutup, dan risiko tata kelola eksternal.
2. **Kesenjangan Kedaulatan Data & Bahasa:** Data sensitif institusi serta konteks bahasa Indonesia dan bahasa daerah sering kali harus dikirim ke server luar negeri saat proses inferensi, yang menimbulkan kerentanan privasi dan kepatuhan regulasi.
3. **Hambatan Perangkat Keras:** *Large Language Model* (LLM) konvensional menuntut klaster GPU kelas korporasi yang mahal, sehingga menutup peluang pengembang independen dan institusi daerah untuk berpartisipasi sebagai penyedia infrastruktur.

GajahMada AI menjawab tantangan ini dengan menggeser paradigma dari *kecerdasan cloud terpusat* menuju *jaringan terfederasi dari node AI otonom yang ringan*.

---

## 3. Filosofi Desain & Pilar Arsitektur
Arsitektur *node* GajahMada AI bertumpu pada empat pilar desain utama:

* **Pilar 1 — *Edge-First & Lightweight Neural Inference*:** Memprioritaskan eksekusi Python yang deterministik dan hemat sumber daya agar *node* dapat berjalan andal pada konfigurasi CPU/GPU menengah.
* **Pilar 2 — *384-d Semantic Core*:** Menggunakan vektor padat berdimensi 384 sebagai bahasa perantara universal untuk *Retrieval-Augmented Generation* (RAG) lokal, memori agen, dan perutean tugas semantik antar-*peer*.
* **Pilar 3 — *Zero-Trust Web3 Coordination*:** Mengasumsikan *node* beroperasi dalam jaringan terbuka yang berpotensi adversarial; seluruh klaim tugas dan hasil inferensi diikat dengan tanda tangan kriptografis, *nonce*, serta atestasi *on-chain* yang dapat diverifikasi.
* **Pilar 4 — *Model-Agnostic Local Adapters*:** Dirancang untuk memuat bobot model terbuka—termasuk LLM berbahasa Indonesia maupun model *embedding* ringkas—melalui *adapter runtime* yang modular.

---

## 4. Arsitektur Sistem Tingkat Tinggi

```text
+-------------------------------------------------------------------+
|             1. LAPISAN KLIEN & AGEN OTONOM                        |
|      (API Lokal / CLI / Orkestrasi Tugas Multi-Agen)              |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|         2. MESIN INFERENSI NEURAL & SEMANTIK 384-d                |
|  [Tokenizer] -> [Neural Runtime] -> [Penyimpanan Vektor L2 384-d] |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|             3. LAPISAN JARINGAN MESH NODE P2P                     |
|   (Penemuan Peer / Perutean Kueri Semantik / RPC Terenkripsi)     |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|         4. LAPISAN KRIPTOGRAFI & PENYELESAIAN WEB3                |
|  (Kunci Node / Tanda Terima / Atestasi On-Chain & Staking)        |
+-------------------------------------------------------------------+
```

1. **Lapisan Klien & Agen Otonom:** Menyediakan antarmuka terkendali untuk pengiriman *prompt*, permintaan *embedding*, dan alur kerja multi-agen.
2. **Mesin Inferensi Neural & Semantik 384-d:** Menjalankan *forward pass* lokal, menghasilkan vektor 384-d ternormalisasi, dan melakukan pencarian pada indeks vektor lokal.
3. **Lapisan Jaringan Mesh Node P2P:** Mengelola penemuan *peer*, perutean sadar *bandwidth*, serta delegasi kueri spesialis berdasarkan kedekatan semantik.
4. **Lapisan Kriptografi & Penyelesaian Web3:** Mengelola identitas asimetris *node*, menandatangani bukti inferensi, serta mencatat bukti eksekusi dan pembaruan reputasi secara *on-chain*.

---

## 5. Mekanisme Teknis Utama

### 5.1. Mesin Semantik 384 Dimensi (*384-d Semantic Engine*)
GajahMada AI menetapkan $d = 384$ sebagai dimensi dasar representasi semantik. Dalam pencarian ruang vektor, satu vektor *float32* berdimensi 384 hanya memakan memori sebesar $384 \times 4 = 1.536\text{ byte}$ ($1,5\text{ KB}$) per rekaman, namun tetap mempertahankan akurasi pengelompokan makna yang tinggi.

* **Alur Pemrosesan:**
  $$\text{Teks Masukan} \xrightarrow{\text{Tokenisasi}} \mathbf{T} \xrightarrow{\text{Encoder Neural}} \mathbf{v} \in \mathbb{R}^{384} \xrightarrow{\text{Normalisasi L2}} \hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$$
* **Perutean Tugas Semantik:** Setiap *node* menyimpan tanda tangan sentroid ringan yang merepresentasikan domain pengetahuan lokalnya. Ketika vektor kueri $\hat{\mathbf{q}}$ masuk, *node* menghitung kemiripan kosinus ($\hat{\mathbf{q}} \cdot \hat{\mathbf{c}}$) untuk menentukan apakah tugas diselesaikan secara lokal atau diteruskan ke *peer* lain yang lebih relevan.

### 5.2. Siklus Hidup Tugas & Verifikasi Web3 (*Off-Chain Compute, On-Chain Trust*)
Menjalankan jaringan saraf tiruan secara langsung di atas *blockchain* tidak efisien secara komputasi. GajahMada AI menerapkan alur kerja **Komputasi Off-Chain, Kepercayaan On-Chain**:

1. **Pengiriman Tugas:** Pemohon menandatangani *payload* tugas yang memuat *hash* masukan $H(\text{input})$, `nonce` unik, dan batas waktu kedaluwarsa $t_{\text{exp}}$.
2. **Eksekusi Off-Chain:** *Node* pekerja memverifikasi integritas model, menjalankan inferensi secara lokal, dan menghasilkan keluaran beserta sidik jari semantik 384-d.
3. **Pembuatan Tanda Terima Kriptografis:** *Node* pekerja menghasilkan atestasi eksekusi:
   $$\sigma_{\text{node}} = \text{Sign}_{\text{sk}}\Big(H(\text{input}) \parallel H(\text{output}) \parallel \text{nonce} \parallel t_{\text{exec}}\Big)$$
4. **Atestasi On-Chain & Reputasi:** Tanda terima ringkas atau *Merkle root* gabungan dikirim ke kontrak pintar registri untuk memperbarui waktu aktif *node*, skor reputasi, dan imbalan penyelesaian tugas.

---

## 6. Model Keamanan & Mitigasi Ancaman
Mengoperasikan *node* AI otonom dalam topologi Web3 terbuka memunculkan vektor serangan khusus yang dimitigasi melalui pertahanan berlapis:

* **Integritas Artefak Model:** Setiap berkas bobot model diverifikasi terhadap *digest* kriptografis ($\text{SHA-256}$) sebelum dimuat ke memori guna mencegah eksekusi model yang dimodifikasi atau diracuni.
* **Isolasi Runtime & Batas Payload:** Pekerja inferensi dijalankan di bawah akun sistem non-root dengan hak akses minimal, batas ukuran *payload* yang ketat, *timeout* permintaan, dan pembatasan laju (*rate limiting*) untuk mencegah serangan pengurasan VRAM/CPU.
* **Manajemen Kunci Bertingkat:** *Node* memisahkan secara ketat tiga domain kunci:
  1. *Kunci Transpor P2P* (enkripsi sesi/sementara),
  2. *Kunci Penandatanganan Operasional* (menandatangani tanda terima inferensi *off-chain*), dan
  3. *Dompet Treasury/Tata Kelola* (penyimpanan dingin/perangkat keras untuk *staking* dan imbalan).
* **Ketahanan Terhadap Replay & Sybil:** Penggunaan *nonce* unik dan jendela kedaluwarsa singkat mencegah serangan pengulangan (*replay attack*), sedangkan *staking* ekonomi dan verifikasi berbasis tantangan mencegah *node* curang mengirimkan hasil inferensi palsu.

---

## 7. Keunggulan Komparatif

| Dimensi | GajahMada AI (`hoed/gajahmada-ai`) | AI Cloud Terpusat | LLM Open-Weight Monolitik |
| :--- | :--- | :--- | :--- |
| **Topologi Infrastruktur** | Mesh P2P Terdesentralisasi + Web3 | Pusat Data Hyperscale Terpusat | Server Tunggal / Lokal Mandiri |
| **Kedaulatan Data** | Kendali penuh di sisi *node* lokal | Bergantung pada kebijakan *cloud* pihak ketiga | Kendali lokal penuh (tanpa lapisan jaringan) |
| **Jejak Komputasi** | Ringan (semantik 384-d + modular) | Klaster GPU kelas korporasi yang berat | Kebutuhan VRAM tinggi ($7\text{B}–70\text{B}+$) |
| **Auditabilitas** | Tanda terima kriptografis & bukti *on-chain* | Log server internal yang tertutup | Hanya log lokal |
| **Peran Ekosistem** | Jaringan koordinasi & inferensi otonom | Penyedia SaaS / API ujung-ke-ujung | Bobot model fondasi mentah |

---

## 8. Peta Jalan Pengembangan
* **Fase 1 — Inti Node & Mesin 384-d (`v0.1.0-alpha`):** Rilis *runtime* dasar *node* Python, pemuat model terverifikasi SHA-256, dan *pipeline* *embedding* semantik 384-d lokal.
* **Fase 2 — Jaringan P2P & Tanda Terima Kriptografis (`v0.2.0-beta`):** Implementasi penemuan *peer*, tanda terima eksekusi bertanda tangan, perlindungan *replay*, dan perutean kueri semantik.
* **Fase 3 — Atestasi Kontrak Pintar (`v0.3.0`):** Penerapan kontrak pintar registri *node*, penilaian reputasi, dan mekanisme verifikasi tantangan/sengketa.
* **Fase 4 — Ekosistem Model Nusantara (`v1.0.0`):** Peluncuran *adapter* siap pakai untuk model fondasi berbahasa Indonesia dan basis pengetahuan komunitas terfederasi.

---

## 9. Penutup & Tata Kelola
GajahMada AI menghadirkan cetak biru praktis bagi **infrastruktur AI berdaulat yang dimiliki komunitas di Indonesia**. Dengan memadukan inferensi semantik 384-d yang ringkas dan koordinasi Web3 yang dapat diverifikasi, arsitektur ini memastikan kecerdasan buatan tetap terbuka, dapat diaudit, dan tangguh terhadap kendali terpusat. Pengembang, peneliti AI, dan operator *node* diundang untuk berkontribusi melalui `https://github.com/hoed/gajahmada-ai`.
