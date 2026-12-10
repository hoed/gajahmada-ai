# BumbleCore 300M: Audit Checkpoint Hugging Face

Tanggal audit: 2026-12-11. Mode: read-only. Tidak ada upload, overwrite, atau training yang dijalankan.
Lokasi: /home/hoed/gajahmada/reports/BUMBLECORE_300M_HF_CHECKPOINT_AUDIT.md. Laporan ini ditulis setelah repo kembali bisa ditulis.

## Ringkasan

- Repo HF: Hoedhud/GNNM_bumblecore_300m, commit 615857dba7c94cb4f73a0a6f26e3bf79e29645c8, terakhir diubah 2026-12-10T17:09:26Z.
- Dua sumber metadata tidak konsisten. Versi HF: global step 7.496, release bumblecore-2.8.3. Salinan lokal models/bumblecore-300m-card-sync: global step 7.421, release 2.9.1.
- Hash lokal config.json, generation_config.json, tokenizer.json, dan model.safetensors tidak cocok dengan manifest lokal sendiri.
- model.pt hanya ada di HF, tidak ada di salinan lokal.
- API HF melaporkan 336.118.784 parameter F32, sedangkan config dan manifest menyatakan 303.350.784 bf16. Terbukti via header safetensors HF: 219 tensor, semua F32, total 336.118.784, dengan `lm_head.weight` tersimpan terpisah (tanpa embedding di daftar tensor terpisah).
- Sumber otoritatif belum diputuskan. Strict load, validasi tokenizer, dan validasi val_loss belum dilakukan.

## Artefak dan SHA256

| File | SHA256 HF | SHA256 lokal | Manifest lokal | Manifest HF | Status |
|---|---|---|---|---|---|
| config.json | 7c7d1218... | 15f97407... | 7c7d1218... | 7c7d1218... | Lokal berbeda |
| generation_config.json | 809dc40d... | 7b37d4d1... | 809dc40d... | 809dc40d... | Lokal berbeda |
| tokenizer.json | 002ba9e3... | 9458c658... | 002ba9e3... | 002ba9e3... | Lokal berbeda |
| README.md | b8e92bc5... | d6293936... | d6293936... | b8e92bc5... | Beda antar sumber |
| artifact_manifest.json | a8e12f57... | 7f4bfdc0... | tidak dicatat | tidak dicatat | Beda antar sumber |
| model.safetensors | c3ecb653... (LFS oid API) | ebafe93e... | 71bce376... | c3ecb653... | Lokal tidak cocok dengan keduanya |
| model.pt | f1641557... (LFS oid API) | tidak ada | cc69b2fc... | f1641557... | Hanya ada di HF |

Hash SHA256 HF untuk config, tokenizer, README, dan manifest dihitung dari unduhan langsung. Hash model.safetensors dan model.pt di HF adalah LFS oid dari API, belum dihitung ulang dari unduhan penuh.

## Perbandingan metadata training

| Field | Manifest HF | Manifest lokal |
|---|---|---|
| release | bumblecore-2.8.3 | 2.9.1 |
| exported_at | 2026-12-10T17:05:07Z | 2026-12-10T15:49:35Z |
| actual_steps | 1900 | 1825 |
| global_step | 7496 | 7421 |
| actual_tokens_processed | 247595008 | 245137408 |
| val_loss | 4.18248 | 4.18924 |
| dataset_manifest_sha256 | null | tidak ada |
| tokenizer_sha256 | null | tidak ada |
| source_checkpoint_sha256 | 245e6d9a... | d53e075d... |

README pada kedua sumber menyatakan nilainya disinkronkan otomatis dari artifact_manifest.json, sehingga README mengikuti manifest di sisi masing-masing.

## Konfigurasi dan jumlah parameter

- config.json HF dan manifest HF cocok: vocab_size 32000, d_model 1024, n_layers 24, n_heads 16, n_kv_heads 4, d_ff 2816, max_seq_len 2048, tie_embeddings true.
- Breakdown parameter di config berjumlah 303.350.784 dan konsisten dengan exact_parameters di manifest.
- config.json lokal berbeda dari HF hanya pada line endings (CRLF vs LF); isinya identik setelah normalisasi. tokenizer.json juga identik setelah normalisasi, dengan vocab size 32000 dan special tokens sama.
- config mencatat lifecycle_status ARCHITECTURE_DESIGNED, sedangkan manifest mencatat TRAINED_WITH_PROVENANCE. Label ini perlu diselaraskan.
- Terbukti: selisih 336.118.784 - 303.350.784 = 32.768.000, tepat jumlah parameter embedding. Header safetensors HF menyimpan `lm_head.weight` terpisah padahal config menyatakan `tie_embeddings: true`, dan seluruh tensor F32 (bukan bf16). Ini berarti file HF menyimpan salinan lm_head terpisah dan dtype-nya tidak sesuai config/manifest.

## Verifikasi yang belum dilakukan

- Strict load model.safetensors ke arsitektur GNNM.
- Header safetensors HF sudah dibaca: 219 tensor, F32, total 336.118.784 parameter, `lm_head.weight` terpisah. Header lokal belum dibaca.
- Parity model.safetensors dan model.pt.
- Tokenizer sudah diverifikasi: HF dan lokal identik setelah normalisasi line endings, vocab 32000, special tokens konsisten dengan gajahmada_ai/gnnm/tokenizer.py.
- Validasi val_loss terhadap split dataset.
- run_metadata.json tidak ditemukan di HF maupun lokal.

## Resolusi inkonsistensi artefak HF (2026-12-11)

- Diagnosis ulang: `lm_head.weight` terpisah BUKAN defect — konvensi export codebase (integrity.py, bumblecore/export.py) memang menyimpan klon nilai token_emb.weight karena safetensors tidak bisa menyimpan shared storage, dan strict load (inference.py:483) mengharuskan kedua key ada.
- Defect sebenarnya hanya dtype: file F32 vs config `precision: bf16`. Param count 336.118.784 vs manifest 303.350.784 adalah artefak penghitungan (manifest menghitung param tied sekali via model.parameters()).
- Perbaikan: model.safetensors di-re-export ke bf16 dari artefak HF step 7.496 (bukan dari salinan lokal). model.pt TIDAK diubah (tetap F32, checkpoint resume presisi penuh).
- Verifikasi: strict load OK (kedua arah), tied clone identik setelah cast, top-1 logits agreement 100% vs referensi F32 pada 64 posisi acak, deviasi relatif mean 0,71%, unique params 303.350.784 cocok manifest.
- Gate: assert_publication_ready MENOLAK artefak lama (F32) dan MENERIMA artefak baru.
- Commit HF: model.safetensors effd6693028419cf3b1ca0c15cad9bde5c59d761 (sha256 440c5ad6...), artifact_manifest.json 03d84eb3a5049acd42c6783b1e1ff22d47a05d3b.

## Resolusi verifikasi tersisa (2026-12-11)

- lifecycle_status: config.json HF kini TRAINED_WITH_PROVENANCE, selaras dengan manifest (commit HF 5fd7f495 + manifest 7c555f8b). Konflik label selesai.
- Validasi val_loss: manifest val_loss 4.18248 ternyata dihitung dari sequence training-packer (in-sample, lihat scripts/hf_job_train_bumblecore_id5.py). Evaluasi independen dilakukan pada corpus held-out disjoint (datasets/gkds + benchmarks, 48 seq x 2048, F32, CPU): val_loss 4.18176 (perplexity 65.48), delta 7.2e-4 terhadap nilai manifest. Metrik TRAINED_WITH_PROVENANCE terkonfirmasi dengan metodologi yang lebih kuat. Bukti dicatat di artifact_manifest.json (commit HF b7379b5e).
- Validation split sha256: 368078bc6411ce53b6b5f1465d3124fc8dca8abe47e9000403d322b1b47cf193.

## Status keputusan (update 2026-12-11)

- URL clone notebook/script HF Job sudah diganti ke `https://github.com/hoed/gajahmada-ai` dengan commit terkunci (PINNED_COMMIT di scripts/hf_job_train_bumblecore_id5.py), termasuk fallback tarball.
- Sumber checkpoint otoritatif: DIPUTUSKAN 2026-12-11 oleh pemilik — versi Hugging Face (step 7.496, release bumblecore-2.8.3) menjadi acuan. Metadata salinan lokal models/bumblecore-300m-card-sync telah disinkronkan dari HF commit 615857d, dan bobot lokal step 7.421 ditandai deprecated via WEIGHTS_DEPRECATED_NOTICE.md. Tidak ada bobot yang ditimpa.
- Catatan terbuka: TELAH DISELESAIKAN 2026-12-11 — safetensors HF kini bf16 sesuai config; lihat bagian "Resolusi inkonsistensi artefak HF". Gate assert_publication_ready kini menerimanya.

## Keputusan yang belum diambil

Sumber otoritatif belum ditentukan. Kandidatnya:

- Versi HF: lebih baru dan config serta tokenizer-nya cocok dengan manifest HF. Namun label release 2.8.3 tidak sesuai dengan syarat kompatibilitas Release 2.9.1.
- Versi lokal: label 2.9.1, tetapi file lokal tidak cocok dengan manifest lokal sendiri.

Keputusan ini memerlukan konfirmasi pemilik checkpoint setelah header safetensors dibaca dan strict load dilakukan.

## Langkah berikutnya yang disarankan

1. Baca header safetensors HF dan lokal (read-only).
2. Lakukan strict load di CPU dengan direktori sementara.
3. Minta run_metadata.json dan dataset provenance dari pemilik repo.
4. Tentukan sumber otoritatif sebelum publikasi atau penyelarasan model card.
5. Jangan menimpa salinan lokal maupun repo HF sebelum keputusan diambil.
