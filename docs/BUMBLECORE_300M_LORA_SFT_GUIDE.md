# BumbleCore-300M — Native GNNM LoRA + SFT Guide

Panduan teknis pipeline Supervised Fine-Tuning (SFT) berbasis Native LoRA untuk membangun **BumbleCore-300M-Instruct v1** tanpa mengubah arsitektur `GNNMTransformer`, tokenizer `GNNMBPETokenizer`, maupun pretrained weights `Hoedhud/GNNM_bumblecore_300m`.

## 1. Arsitektur & Target Modul LoRA
Diverifikasi dari `gajahmada_ai/gnnm/model.py` (`GNNMTransformer`, `BUMBLECORE-300M` = `303,350,784` parameter):
- **Target Attention:** `w_q` (`1024→1024`), `w_k` (`1024→256`), `w_v` (`1024→256`), `w_o` (`1024→1024`)
- **Target SwiGLU FFN:** `w_gate` (`1024→2816`), `w_up` (`1024→2816`), `w_down` (`2816→1024`)
- **Dilindungi (Exclude):** `lm_head` dan `token_emb` (weight-tied, tetap frozen).
- Pada `r=16, alpha=32` across 24 layer: `6,979,584` parameter trainable (`2.30%`, ~14 MB BF16).

## 2. Preflight Check (Wajib Sebelum Pilot)
```bash
python3 scripts/train_bumblecore_300m_lora_sft.py \
  --config configs/bumblecore_300m_lora_sft.json \
  --base-checkpoint /content/base_bumblecore_300m \
  --preflight-only
```

## 3. Pilot Training & Recovery Check (Colab T4 / L4 / A100)
1. Unduh base checkpoint secara **read-only** ke folder terpisah:
   ```bash
   hf download Hoedhud/GNNM_bumblecore_300m --local-dir /content/base_bumblecore_300m
   ```
2. Jalankan pilot run:
   ```bash
   python3 scripts/train_bumblecore_300m_lora_sft.py \
     --config configs/bumblecore_300m_lora_sft.json \
     --base-checkpoint /content/base_bumblecore_300m \
     --pilot --export
   ```
3. Uji exact resume dari checkpoint terakhir:
   ```bash
   python3 scripts/train_bumblecore_300m_lora_sft.py \
     --config configs/bumblecore_300m_lora_sft.json \
     --base-checkpoint /content/base_bumblecore_300m \
     --resume --max-steps 74
   ```

## 4. Publikasi Hugging Face (Setelah Persetujuan)
Pipeline hanya menulis artefak lokal ke `bumblecore-300m-instruct/` (tidak pernah auto-upload). Setelah evaluasi Base vs LoRA disetujui, unggah sebagai repository adapter terpisah:
```bash
hf upload Hoedhud/GNNM_bumblecore_300m_instruct ./bumblecore-300m-instruct --repo-type model
```
Base model `Hoedhud/GNNM_bumblecore_300m` tetap terpisah dan tidak pernah ditimpa.
