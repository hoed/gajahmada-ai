# GajahMada AI — Developer API Guide (Hosted BumbleCore API)

GajahMada AI menyediakan satu platform terpadu (**AI Platform + Developer Platform**) yang memungkinkan developer mengintegrasikan **GNNM BumbleCore 300M** ke aplikasi eksternal melalui endpoint OpenAI-compatible (`/v1/*`) dengan API Key resmi.

---

## 1. Registrasi Akun & Pembuatan API Key

1. Buka **Developer Portal** di `/developer` (atau daftar via `POST /api/v2/developer/auth/register`).
2. Akun baru otomatis memperoleh paket starter **FREE** untuk pengujian.
3. Pada menu **API Keys**, buat kunci baru dengan memilih environment:
   - Production: `gm_live_<secret>`
   - Testing: `gm_test_<secret>`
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

## 3. Model yang Tersedia

| Model ID | Canonical Name | Context Length | Max Output | Input / Output |
|---|---|---:|---:|---|
| `gnnm-bumblecore-300m` | `GNNM-BumbleCore-300M` | `2048` | `1024` | `text` → `text` |

Cek ketersediaan runtime aktual melalui `GET /v1/models` (`api_available: true` bila inference runtime aktif, atau `RUNTIME_OFFLINE` bila node inference belum terhubung).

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

### Endpoint Lainnya
- `GET /v1/models` — Katalog model & status ketersediaan aktual.
- `GET /v1/usage` — Total request, token, estimasi biaya, kuota bulanan, dan riwayat request.
- `GET /v1/account` — Ringkasan akun, paket aktif, dan metadata API Key.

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
| `400` | `CONTEXT_LENGTH_EXCEEDED` | Input melebihi batas `2048` token model |
| `401` | `INVALID_API_KEY` / `API_KEY_INACTIVE` | Kunci tidak valid, dicabut, atau kedaluwarsa |
| `402` | `INSUFFICIENT_PAYG_BALANCE` | Kuota paket habis dan saldo Pay-As-You-Go tidak cukup |
| `403` | `INSUFFICIENT_SCOPE` / `MODEL_NOT_IN_PLAN` | Scope kunci atau paket tidak mengizinkan operasi/model ini |
| `429` | `RATE_LIMIT_EXCEEDED` / `PLAN_QUOTA_EXCEEDED` | Melebihi batas RPM atau kuota bulanan |
| `503` | `MODEL_RUNTIME_UNAVAILABLE` | Inference node BumbleCore sedang offline (kuota tidak dipotong) |
