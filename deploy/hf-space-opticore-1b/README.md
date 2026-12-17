---
title: GajahMada OptiCore-1B Gateway
emoji: ⚡
colorFrom: amber
colorTo: indigo
sdk: docker
app_port: 7860
---

# GajahMada AI — GNNM-OptiCore-1B Independent Inference Space

Dedicated Hugging Face Docker Space menjalankan **Rust Candle Inference Engine** (`rust/opticore-engine`) untuk model [`Hoedhud/GNNM_opticore_1b`](https://huggingface.co/Hoedhud/GNNM_opticore_1b) (`1,057,581,056` parameter) dengan autentikasi **fail-closed** terisolasi dari BumbleCore 12M/20M/300M.

## 1. Secrets pada Hugging Face Space

Tambahkan di **Space Settings → Variables and secrets**:
- `GAJAHMADA_INFERENCE_KEY_OPTICORE_1B` *(Secret, Wajib)*: Bearer token khusus server-to-server antara Gateway Vercel dan Space OptiCore-1B.
- `HF_TOKEN` *(Secret, Opsional)*: Dibutuhkan hanya jika repository model `Hoedhud/GNNM_opticore_1b` bersifat private.
- `GAJAHMADA_HF_MODEL_REPO_OPTICORE_1B` *(Variable, Default `Hoedhud/GNNM_opticore_1b`)*.

## 2. Environment Variables pada Vercel (Control Plane)

Set di **Vercel Project Settings → Environment Variables**:
- `GAJAHMADA_INFERENCE_URL_OPTICORE_1B` = `https://<username>-gajahmada-opticore-1b-gateway.hf.space`
- `GAJAHMADA_INFERENCE_KEY_OPTICORE_1B` = `<secret yang sama dengan HF Space>`
- `GAJAHMADA_INFERENCE_MODEL_OPTICORE_1B` = `GNNM-OptiCore-1B`

## 3. Verifikasi Health Check

```bash
curl -H "Authorization: Bearer $GAJAHMADA_INFERENCE_KEY_OPTICORE_1B" \
  https://<username>-gajahmada-opticore-1b-gateway.hf.space/health
```

Pastikan respons mengembalikan `"status": "ok"`, `"model_loaded": true`, `"engine": "opticore-rust-engine"`, dan `"auth_mode": "fail_closed_bearer"`.
