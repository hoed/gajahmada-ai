# GajahMada AI — Developer API Guide (Hosted BumbleCore API)

GajahMada AI menyediakan satu platform terpadu (**AI Platform + Developer Platform**) yang memungkinkan developer mengintegrasikan **GNNM BumbleCore 300M** ke aplikasi eksternal melalui endpoint OpenAI-compatible (`/v1/*`) dengan API Key resmi.

---

## 1. Registrasi Akun & Pembuatan API Key

1. Buka **Developer Portal** di `/developer` (atau daftar via `POST /api/v2/developer/auth/register`).
2. Akun baru otomatis memperoleh paket starter **FREE** untuk pengujian.
3. Pada menu **API Keys**, buat kunci baru dengan memilih environment:
   - Production: `gm_live_<secret>`
   - Testing: `gm_test_<secret>`
   - Opsional: batasi izin model per-key (`allowed_models`, mis. `["gnnm-bumblecore-300m"]`), dan izin tersebut tetap dipertahankan saat rotasi key.
4. **Simpan secret segera saat ditampilkan** — sistem hanya menyimpan hash HMAC-SHA256 dan tidak pernah menampilkan secret lengkap lagi.

---

## 2. Autentikasi & Scopes

Kirim Developer API Key melalui header HTTP:

```http
Authorization: Bearer gm_live_YOUR_API_KEY
```

> **Keamanan:** Jangan pernah mengirim API Key di URL query string (`?api_key=...` ditolak dengan `400 QUERY_PARAM_CREDENTIAL_FORBIDDEN`), jangan menyimpan API Key di kode frontend publik, dan jangan mencampur Developer API Key dengan kredensial internal node GDPACS (`gm_node_*`, `gm_model_*`, `gm_service_*`).

Scopes yang didukung:
- `model:inference` — Menjalankan inference pada `POST /v1/chat/completions`
- `model:read` — Membaca daftar dan status model di `GET /v1/models`
- `usage:read` — Membaca statistik & riwayat penggunaan di `GET /v1/usage`
- `billing:read` — Membaca status akun & langganan di `GET /v1/account`
- `billing:manage` — Akses manajemen billing terotorisasi
- `key:manage` — Manajemen API Key terotorisasi

---

## 3. Model yang Tersedia & Isolasi Kredensial

| Model ID | Canonical Name | Hugging Face Repo | Context Length | Max Output | Isolated Server Env |
|---|---|---|---:|---:|---|
| `gnnm-opticore-1b` | `GNNM-OptiCore-1B` | `Hoedhud/GNNM_opticore_1b` | `4096` | `2048` | `GAJAHMADA_INFERENCE_URL_OPTICORE_1B` + `GAJAHMADA_INFERENCE_KEY_OPTICORE_1B` |
| `gnnm-bumblecore-300m` | `GNNM-BumbleCore-300M` | `Hoedhud/GNNM_bumblecore_300m` | `2048` | `1024` | `GAJAHMADA_INFERENCE_URL_300M` + `GAJAHMADA_INFERENCE_KEY_300M` |
| `gnnm-bumblecore-12m` | `GNNM-BumbleCore-12M` | `Hoedhud/GNNM_bumblecore_12m` | `2048` | `512` | `GAJAHMADA_INFERENCE_URL_12M` + `GAJAHMADA_INFERENCE_KEY_12M` |
| `gnnm-bumblecore-20m` | `GNNM-Tiny-01-GK-v1.0-20M` | `Hoedhud/GNNM_tiny_01` | `256` | `256` | `GAJAHMADA_INFERENCE_URL_20M` + `GAJAHMADA_INFERENCE_KEY_20M` |

Setiap model menggunakan kredensial server-to-server dan deployment independen (secret `OptiCore-1B` maupun `300M` tidak pernah dicampur dengan `12M` atau `20M`). Endpoint khusus per model juga tersedia pada `/v1/models/gnnm-opticore-1b/chat/completions`, `/v1/models/gnnm-bumblecore-300m/chat/completions`, serta `GET /v1/models/gnnm-opticore-1b`. Cek ketersediaan runtime aktual melalui `GET /v1/models` (`api_available: true` bila inference runtime aktif, atau `RUNTIME_OFFLINE` bila node inference belum terhubung).

---

## 4. API Endpoints (`/v1/*`)

### `POST /v1/chat/completions`
Menjalankan inference chat terhadap BumbleCore 300M. Dukung header opsional `Idempotency-Key` untuk mencegah double metering saat retry.

**Contoh Request:**
```json
{
  "model": "gnnm-bumblecore-300m",
  "messages": [
    { "role": "user", "content": "Jelaskan apa itu kecerdasan buatan." }
  ],
  "max_tokens": 256,
  "temperature": 0.7,
  "stream": false
}
```

**Contoh Response (`200 OK`):**
```json
{
  "id": "chatcmpl-req_a1b2c3d4e5f6",
  "object": "chat.completion",
  "created": 1796713200,
  "model": "gnnm-bumblecore-300m",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "..."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 48,
    "total_tokens": 60,
    "metering_mode": "actual",
    "tokenizer_source": "GNNMBPETokenizer"
  },
  "gajahmada": {
    "request_id": "req_a1b2c3d4e5f6",
    "timestamp": "2026-12-08T08:00:00+00:00",
    "latency_ms": 412.5,
    "billing_status": "INCLUDED_IN_QUOTA",
    "cost_minor": 0,
    "currency": "IDR",
    "idempotent_replay": false
  }
}
```

### Endpoint Model-Spesifik BumbleCore 300M & Lainnya
- `POST /v1/models/gnnm-bumblecore-300m/chat/completions` — Endpoint inference chat khusus `gnnm-bumblecore-300m` (jika field `model` dikirim dan bukan `gnnm-bumblecore-300m`, mengembalikan `400 MODEL_ID_MISMATCH`).
- `GET /v1/models/gnnm-bumblecore-300m` — Metadata & status ketersediaan aktual khusus BumbleCore 300M.
- `GET /v1/models` — Katalog model & status ketersediaan aktual.
- `GET /v1/usage` — Total request, token, estimasi biaya, kuota bulanan, dan riwayat request.
- `GET /v1/account` — Ringkasan akun, paket aktif, dan metadata API Key (termasuk `allowed_models`).
- Tab **Usage** di Developer Portal menampilkan ringkasan akun, konsumsi per model, serta 100 request terakhir untuk user yang sedang login.

---

## 5. Contoh Integrasi

### Python (`httpx`)
```python
import httpx

resp = httpx.post(
    "https://gajahmada.vercel.app/v1/chat/completions",
    headers={
        "Authorization": "Bearer gm_live_YOUR_API_KEY",
        "Idempotency-Key": "order-12345",
    },
    json={
        "model": "gnnm-bumblecore-300m",
        "messages": [{"role": "user", "content": "Jelaskan apa itu kecerdasan buatan."}],
        "max_tokens": 256,
        "stream": False,
    },
    timeout=30.0,
)
resp.raise_for_status()
data = resp.json()
print(data["choices"][0]["message"]["content"])
```

### JavaScript (`fetch`)
```javascript
const res = await fetch("https://gajahmada.vercel.app/v1/chat/completions", {
  method: "POST",
  headers: {
    "Authorization": "Bearer gm_live_YOUR_API_KEY",
    "Content-Type": "application/json",
  },
  body: JSON.stringify({
    model: "gnnm-bumblecore-300m",
    messages: [{ role: "user", content: "Jelaskan apa itu kecerdasan buatan." }],
    stream: false,
  }),
});
const data = await res.json();
console.log(data.choices[0].message.content);
```

---

## 6. Error Codes, Rate Limits & Billing

| HTTP | Error Code | Penjelasan |
|---|---|---|
| `400` | `QUERY_PARAM_CREDENTIAL_FORBIDDEN` | API Key dikirim lewat query string URL |
| `400` | `MODEL_ID_MISMATCH` | Body `model` tidak cocok dengan endpoint model-spesifik `/v1/models/gnnm-bumblecore-300m/chat/completions` |
| `400` | `CONTEXT_LENGTH_EXCEEDED` | Input melebihi batas konteks model |
| `401` | `INVALID_API_KEY` / `API_KEY_INACTIVE` | Kunci tidak valid, dicabut, atau kedaluwarsa |
| `402` | `INSUFFICIENT_PAYG_BALANCE` | Kuota paket habis dan saldo Pay-As-You-Go tidak cukup |
| `403` | `INSUFFICIENT_SCOPE` / `MODEL_NOT_IN_PLAN` / `MODEL_NOT_ALLOWED_FOR_KEY` | Scope kunci, paket langganan, atau `allowed_models` pada API Key tidak mengizinkan model ini |
| `429` | `RATE_LIMIT_EXCEEDED` / `PLAN_QUOTA_EXCEEDED` | Melebihi batas RPM atau kuota bulanan |
| `503` | `MODEL_RUNTIME_UNAVAILABLE` | Inference node BumbleCore sedang offline (kuota tidak dipotong) |

### Top-up Saldo IDR dengan Midtrans

Portal Developer mendukung top-up saldo akun menggunakan Midtrans Snap. Saldo tersebut dipakai oleh billing PAYG yang sudah ada; pembelian ini **bukan** paket token prabayar. Registrasi tetap memberikan kuota paket `FREE`; setelah kuota habis, saldo top-up dapat membayar pemakaian tambahan dengan tarif PAYG akun. Paket `FREE` mengaktifkan PAYG setelah kuotanya habis; tarifnya mengikuti tarif paket `DEVELOPER` saat migrasi, atau tarif default yang dikonfigurasi.

1. Atur `GAJAHMADA_MIDTRANS_SERVER_KEY` dan `GAJAHMADA_MIDTRANS_CLIENT_KEY` sebagai Vercel Environment Variables. Mulai dari kunci Sandbox. Server Key tidak boleh dikirim ke browser.
2. Admin mengatur status aktif, mode Sandbox/Production, serta batas minimum/maksimum top-up di tab utama **Midtrans Settings** pada Developer Portal. Nilai awal berasal dari `GAJAHMADA_MIDTRANS_TOPUP_MIN_IDR`, `GAJAHMADA_MIDTRANS_TOPUP_MAX_IDR`, dan `GAJAHMADA_MIDTRANS_IS_PRODUCTION`; setelah disimpan, pengaturan Admin yang tersimpan di database menjadi acuan. Daftar pembelian tetap ada di **Admin Console → Pembelian Midtrans**.
3. Di Midtrans MAP, set **Payment Notification URL** menjadi `https://gajahmada.vercel.app/api/v2/developer/payments/webhook/midtrans`.
4. User yang sudah login membuka **Developer Portal → Subscription & Billing**, mengisi nominal, lalu melanjutkan checkout Snap.
5. Backend membuat order dengan nominal server-side dan mengembalikan Snap token. UI Snap success/cancel hanya untuk pengalaman pengguna; saldo tidak dikreditkan dari callback browser.
6. Webhook Midtrans diverifikasi dengan rumus `SHA512(order_id + status_code + gross_amount + ServerKey)`, dicocokkan dengan order dan nominal IDR yang tersimpan, lalu status otoritatif diambil lagi dari Midtrans GET Status API sebelum saldo diubah. Saldo dikreditkan idempotent satu kali pada status `settlement` atau `capture` dengan `fraud_status=accept`; notifikasi pembatalan/reversal setelah pembayaran akan membalik kredit. Partial refund/chargeback ditandai untuk peninjauan admin.

Endpoint checkout dan status pesanan memerlukan sesi Developer:

- `POST /api/v2/developer/payments/topup` dengan body `{"amount_minor": 50000}`
- `GET /api/v2/developer/payments/orders/{order_id}`
- `GET /api/v2/developer/payments/config` mengembalikan konfigurasi publik Snap (Client Key saja)
- `POST /api/v2/developer/payments/webhook/midtrans` menerima notifikasi Midtrans tanpa sesi pengguna
- Admin-only `GET /api/v2/admin/developer/payments/config` menampilkan status tanpa membocorkan key; `PUT /api/v2/admin/developer/payments/config` memperbarui status, mode, dan batas top-up serta mencatat audit log. `GET /api/v2/admin/developer/payments/orders` menampilkan daftar order, pembeli, nominal, dan status.

Uji alur Sandbox dan pastikan webhook dapat dijangkau dari internet sebelum mengaktifkan pembayaran production. Rujukan: [Midtrans Snap integration](https://docs.midtrans.com/docs/snap-snap-integration-guide.md), [HTTP notifications](https://docs.midtrans.com/docs/https-notification-webhooks), dan [transaction status cycle](https://docs.midtrans.com/docs/transaction-status-cycle.md).
