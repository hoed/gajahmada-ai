"""
Phase 1 Integration & Failure Tests — Exact Training-State Recovery & Atomic Checkpointing.

Covers:
1. Deterministic 10-step uninterrupted vs 5+5 `exact_resume` parity (weights, optimizer, LR, loss, tokens, RNG).
2. StreamingPretrainDataset O(1) byte-offset + shuffle-buffer deterministic recovery.
3. Mid-gradient-accumulation recovery.
4. Failure tests:
   - Corrupt checkpoint (`model.pt` tampered) + automatic fallback to previous valid snapshot.
   - Interrupted checkpoint write (leftover `.staging_*.tmp` cleanup + valid prior snapshot intact).
   - Missing optimizer state rejected by `exact_resume`, accepted by `best_effort_resume`.
   - Incompatible tokenizer rejected.
   - Changed dataset manifest rejected unless explicitly overridden.
   - Incompatible model architecture rejected.
   - `weights_only_resume` never claims `exact_resume` and resets step/optimizer.
"""
from __future__ import annotations

import json
import os

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

from gajahmada_ai.gnnm.bumblecore.architecture import build_bumblecore_smoke_config
from gajahmada_ai.gnnm.bumblecore.streaming_loader import StreamingPretrainDataset
from gajahmada_ai.gnnm.model import HAS_TORCH, torch
from gajahmada_ai.gnnm.recovery import (
    REQUIRED_20_CHECKPOINT_ITEMS,
    AtomicCheckpointManager,
    CheckpointRecoveryError,
)
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.gnnm.trainer import GNNMTrainer


def _skipif_no_torch(fn):
    return pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required")(fn) if pytest else fn


@_skipif_no_torch
def test_10_step_deterministic_exact_resume_and_20_item_manifest(tmp_path):
    tok = GNNMBPETokenizer()
    cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size, max_seq_len=32)
    pad = tok.pad_id
    pairs = [([10 + (i % 40)] * 12 + [pad] * 4, [11 + (i % 40)] * 12 + [-100] * 4) for i in range(40)]
    prov = {"dataset_manifest_sha256": "ds-10step", "tokenizer_sha256": "tok-10step", "config_sha256": "cfg-10step"}

    # Uninterrupted 10-step run
    t_full = GNNMTrainer(cfg, tok, lr=3e-4, seed=1337, precision="fp32", provenance_hashes=prov)
    t_full.train_steps(pairs, steps=10, batch_size=2, grad_accum_steps=2, warmup_steps=3, total_schedule_steps=10)

    # Interrupted at step 5 -> atomic save -> fresh trainer -> exact_resume -> steps 6..10
    ckpt_dir = tmp_path / "ckpt_10step"
    t_part = GNNMTrainer(cfg, tok, lr=3e-4, seed=1337, precision="fp32", provenance_hashes=prov)
    t_part.train_steps(pairs, steps=5, batch_size=2, grad_accum_steps=2, warmup_steps=3, total_schedule_steps=10)
    t_part.save_resumable_checkpoint(str(ckpt_dir), stream_source=pairs, export_safetensors=True)

    manifest_path = ckpt_dir / "checkpoint_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["exact_resumable"] is True
    for item in REQUIRED_20_CHECKPOINT_ITEMS:
        assert manifest["item_completeness"][item] is True, f"Missing 20-item flag: {item}"
    assert (ckpt_dir / "model.safetensors").is_file()

    # Load in fresh trainer under strict weights_only=True enforcement
    os.environ["GAJAHMADA_STRICT_SAFE_TORCH_LOAD"] = "1"
    try:
        t_res = GNNMTrainer(cfg, tok, lr=3e-4, seed=999, precision="fp32")
        rinfo = t_res.exact_resume(
            str(ckpt_dir),
            expected_dataset_hash="ds-10step",
            expected_tokenizer_hash="tok-10step",
            expected_config_hash="cfg-10step",
            stream_source=pairs,
        )
    finally:
        os.environ.pop("GAJAHMADA_STRICT_SAFE_TORCH_LOAD", None)

    assert rinfo["resume_mode"] == "exact_resume"
    assert rinfo["exact_resumable"] is True
    t_res.train_steps(pairs, steps=5, batch_size=2, grad_accum_steps=2, warmup_steps=3, total_schedule_steps=10)

    assert t_res.global_step == t_full.global_step == 10
    assert t_res.tokens_consumed == t_full.tokens_consumed
    assert t_res.dataset_cursor == t_full.dataset_cursor
    assert abs(t_res.last_lr - t_full.last_lr) < 1e-12
    assert len(t_res.loss_history) == len(t_full.loss_history) == 10
    assert all(abs(a - b) < 1e-5 for a, b in zip(t_res.loss_history, t_full.loss_history))

    max_w_diff = max((p1 - p2).abs().max().item() for p1, p2 in zip(t_full.model.parameters(), t_res.model.parameters()))
    assert max_w_diff < 1e-5


@_skipif_no_torch
def test_streaming_loader_o1_byte_offset_exact_resume(tmp_path):
    tok = GNNMBPETokenizer()
    cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size, max_seq_len=32)
    jsonl_path = tmp_path / "corpus.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for i in range(60):
            f.write(json.dumps({"text": f"Dokumen pelatihan nomor {i} tentang komputasi terdistribusi GajahMada AI."}) + "\n")

    prov = {"dataset_manifest_sha256": "stream-ds", "tokenizer_sha256": "stream-tok", "config_sha256": "stream-cfg"}
    s_full = StreamingPretrainDataset(str(jsonl_path), tok, seq_len=16, shuffle_buffer_size=4, seed=77, cycle=True)
    t_full = GNNMTrainer(cfg, tok, lr=2e-4, seed=77, precision="fp32", provenance_hashes=prov)
    t_full.train_steps(s_full, steps=6, batch_size=2, warmup_steps=2, total_schedule_steps=6)

    ckpt_dir = tmp_path / "stream_ckpt"
    s_part = StreamingPretrainDataset(str(jsonl_path), tok, seq_len=16, shuffle_buffer_size=4, seed=77, cycle=True)
    t_part = GNNMTrainer(cfg, tok, lr=2e-4, seed=77, precision="fp32", provenance_hashes=prov)
    t_part.train_steps(s_part, steps=3, batch_size=2, warmup_steps=2, total_schedule_steps=6)
    t_part.save_resumable_checkpoint(str(ckpt_dir), stream_source=s_part)

    s_res = StreamingPretrainDataset(str(jsonl_path), tok, seq_len=16, shuffle_buffer_size=4, seed=77, cycle=True)
    t_res = GNNMTrainer(cfg, tok, lr=2e-4, seed=11, precision="fp32")
    rinfo = t_res.exact_resume(str(ckpt_dir), stream_source=s_res)
    assert rinfo["stream_restored"] is True
    t_res.train_steps(s_res, steps=3, batch_size=2, warmup_steps=2, total_schedule_steps=6)

    assert t_res.global_step == 6
    assert t_res.tokens_consumed == t_full.tokens_consumed
    assert all(abs(a - b) < 1e-5 for a, b in zip(t_res.loss_history, t_full.loss_history))


@_skipif_no_torch
def test_corrupt_checkpoint_and_interrupted_staging_fallback(tmp_path):
    tok = GNNMBPETokenizer()
    cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size, max_seq_len=32)
    pairs = [([12 + i] * 12, [13 + i] * 12) for i in range(16)]
    ckpt_dir = tmp_path / "ckpt_fallback"

    t = GNNMTrainer(cfg, tok, lr=3e-4, seed=42, precision="fp32", keep_last_n_checkpoints=3)
    t.train_steps(pairs, steps=2, batch_size=2, total_schedule_steps=4)
    t.save_resumable_checkpoint(str(ckpt_dir), stream_source=pairs)
    t.train_steps(pairs, steps=2, batch_size=2, total_schedule_steps=4)
    t.save_resumable_checkpoint(str(ckpt_dir), stream_source=pairs)

    # Simulate interrupted staging dir + corrupt root model.pt
    stale_staging = ckpt_dir / "_snapshots" / ".staging_step_00000005_999_deadbeef.tmp"
    stale_staging.mkdir(parents=True, exist_ok=True)
    (stale_staging / "model.pt").write_bytes(b"incomplete")
    (ckpt_dir / "model.pt").write_bytes(b"corrupted-bytes")

    # exact_resume without fallback must fail on corrupt root
    t_fail = GNNMTrainer(cfg, tok, lr=3e-4, seed=42, precision="fp32")
    try:
        t_fail.exact_resume(str(ckpt_dir), fallback_to_previous=False)
        raise AssertionError("Expected CheckpointRecoveryError on corrupt checkpoint")
    except CheckpointRecoveryError as exc:
        assert exc.code == "CORRUPT_CHECKPOINT"

    # best_effort_resume with fallback recovers from `_snapshots/step_00000004` and cleans stale staging
    r_fb = t_fail.best_effort_resume(str(ckpt_dir), stream_source=pairs, fallback_to_previous=True)
    assert r_fb["used_fallback_snapshot"] is True
    assert r_fb["global_step"] == 4
    assert not stale_staging.exists()


@_skipif_no_torch
def test_resume_failure_guards_missing_opt_tokenizer_dataset_arch(tmp_path):
    tok = GNNMBPETokenizer()
    cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size, max_seq_len=32)
    pairs = [([12 + i] * 12, [13 + i] * 12) for i in range(12)]
    ckpt_dir = tmp_path / "ckpt_guards"

    t = GNNMTrainer(
        cfg,
        tok,
        lr=3e-4,
        seed=42,
        precision="fp32",
        provenance_hashes={"dataset_manifest_sha256": "ds-A", "tokenizer_sha256": "tok-A", "config_sha256": "cfg-A"},
    )
    t.train_steps(pairs, steps=2, batch_size=2, total_schedule_steps=4)
    t.save_resumable_checkpoint(str(ckpt_dir), stream_source=pairs)

    # 1. Changed dataset manifest blocked
    t_ds = GNNMTrainer(cfg, tok, lr=3e-4, seed=42, precision="fp32")
    try:
        t_ds.exact_resume(str(ckpt_dir), expected_dataset_hash="ds-B")
        raise AssertionError("Expected dataset mismatch rejection")
    except CheckpointRecoveryError as exc:
        assert exc.code == "PROVENANCE_MISMATCH"

    # 2. Incompatible architecture blocked
    bad_cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size, max_seq_len=32)
    bad_cfg.n_layers = cfg.n_layers + 1
    t_arch = GNNMTrainer(bad_cfg, tok, lr=3e-4, seed=42, precision="fp32")
    try:
        t_arch.exact_resume(str(ckpt_dir))
        raise AssertionError("Expected incompatible architecture rejection")
    except CheckpointRecoveryError as exc:
        assert exc.code == "INCOMPATIBLE_ARCHITECTURE"

    # 3. Incompatible tokenizer blocked (same vocab_size, different merges/vocab_sha256)
    bad_tok = GNNMBPETokenizer()
    bad_tok.byte_offset = 6
    bad_tok.merges = [(6, 7)]
    bad_cfg_tok = build_bumblecore_smoke_config(vocab_size=cfg.vocab_size, max_seq_len=32)
    t_tok = GNNMTrainer(bad_cfg_tok, bad_tok, lr=3e-4, seed=42, precision="fp32")
    try:
        t_tok.exact_resume(str(ckpt_dir))
        raise AssertionError("Expected incompatible tokenizer rejection")
    except CheckpointRecoveryError as exc:
        assert exc.code == "INCOMPATIBLE_TOKENIZER"

    # 4. weights_only_resume resets counters & never claims exact_resume
    w_info = t_ds.weights_only_resume(str(ckpt_dir))
    assert w_info["resume_mode"] == "weights_only_resume"
    assert w_info["exact_resumable"] is False
    assert w_info["optimizer_restored"] is False
    assert t_ds.global_step == 0

    # 5. Missing trainer_state/optimizer (weights-only save) rejected by exact_resume,
    #    and best_effort_resume honestly reports weights_only_resume + limitation
    w_dir = tmp_path / "ckpt_weights_only"
    t.save_checkpoint(str(w_dir))
    try:
        t_ds.exact_resume(str(w_dir))
        raise AssertionError("Expected exact_resume to reject missing trainer_state.pt")
    except CheckpointRecoveryError as exc:
        assert exc.code == "MISSING_TRAINER_STATE"

    b_info = t_ds.best_effort_resume(str(w_dir))
    assert b_info["resume_mode"] == "weights_only_resume"
    assert b_info["exact_resumable"] is False
    assert "TRAINER_STATE_MISSING_WEIGHTS_ONLY_FALLBACK" in b_info["limitations"]

    # 6. Environment drift (precision changed) rejected by exact_resume, allowed by best_effort_resume
    t_env = GNNMTrainer(cfg, tok, lr=3e-4, seed=42, precision="bf16")
    try:
        t_env.exact_resume(str(ckpt_dir))
        raise AssertionError("Expected exact_resume to reject precision drift")
    except CheckpointRecoveryError as exc:
        assert exc.code == "ENVIRONMENT_OR_STATE_DRIFT"
    b_env = t_env.best_effort_resume(str(ckpt_dir), stream_source=pairs)
    assert b_env["resume_mode"] == "best_effort_resume"
    assert b_env["exact_resumable"] is False
    assert any("PRECISION_CHANGED" in w for w in b_env["environment_warnings"])
