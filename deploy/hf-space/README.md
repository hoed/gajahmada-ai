---
title: GajahMada BumbleCore-12M Gateway
emoji: 🐘
colorFrom: yellow
colorTo: green
sdk: docker
app_port: 7860
---

# GajahMada AI — BumbleCore-12M-GK-v1.1 Inference Gateway (for Vercel)

Vercel Serverless (`VERCEL=1`) memiliki batas bundle **50 MB (zipped) / 250 MB (unzipped)** sehingga tidak dapat memuat `torch` + bobot `BumbleCore-12M` (`45 MB`) secara langsung di dalam Lambda.

Arsitektur resmi GajahMada AI menghubungkan **Vercel Control Plane** ke **BumbleCore Inference Gateway** yang berjalan di **Hugging Face Spaces (Docker, CPU Basic — GRATIS, 2 vCPU, 16 GB RAM)** dan memuat otomatis checkpoint [`Hoedhud/GNNM_bumblecore_12m`](https://huggingface.co/Hoedhud/GNNM_bumblecore_12m).

## Langkah Deploy (3 Menit)

1. **Buat Space baru di Hugging Face:**
   - Buka https://huggingface.co/new-space
   - **Space name:** `gajahmada-bumblecore-12m-gateway`
   - **SDK:** pilih **Docker** → **Blank**
   - **Hardware:** `CPU basic · 2 vCPU · 16 GB · FREE`
   - **Visibility:** Public (endpoint `/v1/*` tetap diproteksi `GAJAHMADA_INFERENCE_KEY` dengan verifikasi constant-time `hmac.compare_digest`).
2. **Upload file `deploy/hf-space/Dockerfile` & `deploy/hf-space/README.md`** ke root Space tersebut.
3. **Tambahkan Secret di Hugging Face Space (`Settings → Variables and secrets → New secret`):**
   - `GAJAHMADA_INFERENCE_KEY` = `<buat-kunci-acak-minimal-24-karakter>`
   - *(Opsional, sudah default)* `GAJAHMADA_HF_MODEL_REPO` = `Hoedhud/GNNM_bumblecore_12m`
4. **Tunggu status Space menjadi `Running`**, lalu cek `https://<username>-gajahmada-bumblecore-12m-gateway.hf.space/health` → pastikan `"load_status": "LOADED"` dan `"model_id": "GNNM-01-12M"`.
5. **Hubungkan ke Vercel (`Settings → Environment Variables` di proyek Vercel Anda):**
   - `GAJAHMADA_INFERENCE_URL` = `https://<username>-gajahmada-bumblecore-12m-gateway.hf.space`
   - `GAJAHMADA_INFERENCE_KEY` = `<kunci-yang-sama-persis-dengan-HF-Space>`
   - Klik **Redeploy** di Vercel.

Setelah redeploy, dropdown **`BumbleCore Gateway (Remote)`** di `gajahmada.vercel.app` akan otomatis berstatus **`ACTIVE`** dan melayani inferensi neural `BumbleCore-12M-GK-v1.1` langsung di bawah perlindungan **U-UAAE + Hybrid RAG/AWI**.
