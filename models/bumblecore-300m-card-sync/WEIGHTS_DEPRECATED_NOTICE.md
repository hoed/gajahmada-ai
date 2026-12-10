# Weights deprecated — use Hugging Face copy

Decision (owner, 2026-12-11): the Hugging Face repo
https://huggingface.co/Hoedhud/GNNM_bumblecore_300m
(commit 615857dba7c94cb4f73a0a6f26e3bf79e29645c8) is the authoritative
source for BumbleCore 300M checkpoints.

The local `model.safetensors` in this directory is the older step-7421
snapshot (release 2.9.1 label, val_loss 4.18924). It is NOT authoritative
and must not be used for training resumes, exports, or publication.
Its metadata files (config.json, generation_config.json, tokenizer.json,
README.md, artifact_manifest.json) have been synced from the HF copy.

Known caveats on the authoritative HF artifact (see
reports/BUMBLECORE_300M_HF_CHECKPOINT_AUDIT.md):
- RESOLVED 2026-12-11: model.safetensors re-exported to bf16 per config
  precision (HF commit effd6693, sha256 440c5ad6...); strict load verified,
  top-1 logits agreement 100% vs F32 reference.
- model.pt remains the full-precision F32 resume checkpoint and is
  intentionally NOT cast to bf16.
- The separate lm_head.weight entry in safetensors is the codebase's tied-
  weight export convention (a value clone of token_emb.weight), not a defect.
