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
- safetensors stores a separate lm_head.weight (F32) despite
  tie_embeddings=true in config;
- total header params 336,118,784 (F32) vs manifest exact_parameters
  303,350,784 (bf16).

Do not delete this notice until the HF artifact dtype/tie-embeddings
inconsistency is resolved.
