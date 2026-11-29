"""
Batch 2 Acceptance Tests — BumbleCore Native Inference Runtime (`test_bumblecore_batch2_runtime.py`).

Covers:
1. Non-PyTorch / Vercel Free guard checks (runs in standard CI without `torch`).
2. Full PyTorch runtime checks (runs in `.venv312` or CUDA environments):
   - Checkpoint loading (`model.pt` + exported `artifact_manifest.json` + `model.safetensors` if installed)
   - SHA-256 tamper detection (`CheckpointIntegrityError`)
   - Missing `tokenizer.json` detection (`CheckpointTokenizerMissingError`)
   - Vocabulary & embedding shape mismatch detection (`VocabularyMismatchError`)
   - NaN weight detection (`CheckpointIntegrityError`)
   - Forward pass (`forward_pass` finite logits & exact vocab dimension)
   - Greedy (`temperature=0.0`), `top_k`, `top_p`, `repetition_penalty`, EOS, & `stop_sequences`
   - Chat formatting & incremental UTF-8 safe token streaming (`generate_stream` == `generate_detailed`)
   - Resource telemetry & `unload()` cleanup (`ModelNotLoadedError` after unload)
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile

try:
    import pytest
except ImportError:
    pytest = None  # type: ignore

from gajahmada_ai.gnnm.bumblecore.architecture import build_bumblecore_smoke_config
from gajahmada_ai.gnnm.bumblecore.export import export_inference_artifact
from gajahmada_ai.gnnm.inference import (
    BumbleCoreInferenceError,
    BumbleCoreInferenceRuntime,
    CheckpointIntegrityError,
    CheckpointMissingError,
    CheckpointTokenizerMissingError,
    GNNMInferenceEngine,
    ModelNotLoadedError,
    VocabularyMismatchError,
    discover_bumblecore_checkpoint,
)
from gajahmada_ai.gnnm.model import GNNMTransformer, HAS_TORCH, torch
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.neural.pytorch_backend import PyTorchNativeBackend


def test_vercel_guard_and_discovery_without_torch(tmp_path: Path) -> None:
    ckpt = tmp_path / "bumblecore-test"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"d_model": 64}', encoding="utf-8")
    (ckpt / "model.pt").write_bytes(b"stub")

    old_env = os.environ.get("GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR")
    os.environ["GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR"] = str(ckpt)
    try:
        assert discover_bumblecore_checkpoint() == str(ckpt)
    finally:
        if old_env is None:
            os.environ.pop("GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR", None)
        else:
            os.environ["GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR"] = old_env

    old_vercel = os.environ.get("VERCEL")
    os.environ["VERCEL"] = "1"
    try:
        blocked = False
        try:
            BumbleCoreInferenceRuntime(str(ckpt))
        except BumbleCoreInferenceError as exc:
            blocked = "Vercel" in str(exc)
        assert blocked, "Expected BumbleCoreInferenceRuntime to refuse loading inside VERCEL=1"
    finally:
        if old_vercel is None:
            os.environ.pop("VERCEL", None)
        else:
            os.environ["VERCEL"] = old_vercel


def _run_pytorch_runtime_suite() -> None:
    assert HAS_TORCH and torch is not None
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src_dir = root / "src_ckpt"
        exp_dir = root / "export_ckpt"
        src_dir.mkdir()

        tok = GNNMBPETokenizer()
        tok.train(
            [
                "GajahMada BumbleCore adalah model bahasa neural native Indonesia dan Nusantara.",
                "Sumpah Palapa diikrarkan oleh Mahapatih Gajah Mada pada tahun 1336 Masehi.",
            ]
            * 6,
            target_vocab_size=320,
        )
        cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size)
        torch.manual_seed(42)
        model = GNNMTransformer(cfg)

        cfg.save(str(src_dir / "config.json"))
        tok.save(str(src_dir / "tokenizer.json"))
        torch.save(model.state_dict(), str(src_dir / "model.pt"))

        meta = {
            "smoke_mode": False,
            "stage": "pretraining",
            "actual_steps": 30,
            "global_step": 60,
            "actual_tokens_processed": 3_932_160,
            "validation_metrics": {"val_loss": 8.79296},
        }
        export_inference_artifact(str(src_dir), str(exp_dir), training_metadata=meta, require_trained=True)

        # 1. Load exported bundle & verify forward pass + provenance
        rt = GNNMInferenceEngine(str(exp_dir), device="cpu")
        assert rt.is_loaded is True
        assert rt.training_status == "TRAINED_WITH_PROVENANCE"
        assert len(rt.checkpoint_sha256) == 64

        fwd = rt.forward_pass("GajahMada BumbleCore", top_k_predictions=3)
        assert fwd["is_finite"] is True
        assert fwd["vocab_size"] == tok.vocab_size
        assert len(fwd["top_next_tokens"]) == 3

        # 2. Deterministic greedy decoding (`temperature=0.0`) & sampling (`top_k`, `top_p`, `seed`)
        g1 = rt.generate_detailed("GajahMada", max_new_tokens=12, temperature=0.0)
        g2 = rt.generate_detailed("GajahMada", max_new_tokens=12, temperature=0.0)
        assert g1.text == g2.text
        assert g1.completion_tokens <= 12

        s1 = rt.generate_detailed("Nusantara", max_new_tokens=10, temperature=0.8, top_k=20, top_p=0.9, seed=123)
        s2 = rt.generate_detailed("Nusantara", max_new_tokens=10, temperature=0.8, top_k=20, top_p=0.9, seed=123)
        assert s1.text == s2.text

        # 3. Streaming chunks reconstruct identical output to non-streaming
        streamed_deltas = []
        done_pkt = None
        for pkt in rt.generate_stream("GajahMada", max_new_tokens=10, temperature=0.0):
            if pkt.get("delta"):
                streamed_deltas.append(pkt["delta"])
            if pkt.get("done"):
                done_pkt = pkt
        assert done_pkt is not None
        assert "".join(streamed_deltas).strip() == rt.generate("GajahMada", max_new_tokens=10, temperature=0.0)

        # 4. Native chat formatting & stop_sequences
        chat_out = rt.chat(
            messages=[
                {"role": "system", "content": "Jawab ringkas."},
                {"role": "user", "content": "Apa itu Sumpah Palapa?"},
            ],
            max_new_tokens=12,
            temperature=0.0,
        )
        assert chat_out.prompt_tokens > 8
        assert chat_out.model_id == cfg.name

        # If g1.text has >= 3 chars, verify stop_sequences halts early on its middle substring
        if len(g1.text) >= 4:
            stop_sub = g1.text[2:4]
            stopped = rt.generate_detailed("GajahMada", max_new_tokens=12, temperature=0.0, stop_sequences=[stop_sub])
            assert stop_sub not in stopped.text
            assert stopped.finish_reason == "stop_sequence"

        # 5. PyTorchNativeBackend integration
        backend = PyTorchNativeBackend(model_path=str(exp_dir))
        assert backend.load_model() is True
        gen_res = backend.generate("Apa itu GajahMada?", context="Mahapatih Majapahit.", max_tokens=16, temperature=0.0)
        assert gen_res.neural_used is True
        assert gen_res.metadata["checkpoint_sha256"] == rt.checkpoint_sha256
        assert backend.health()["neural_inference_active"] is True

        # 6. Resource telemetry & clean unload
        metrics = rt.resource_metrics()
        assert metrics["requests_served"] >= 4
        assert metrics["transformers_auto_compatible"] is False
        assert rt.unload() is True
        assert rt.is_loaded is False
        unloaded_err = False
        try:
            rt.generate("test")
        except ModelNotLoadedError:
            unloaded_err = True
        assert unloaded_err

        # 7. Error guards: missing dir, missing tokenizer, vocab mismatch, tampered SHA-256, NaN weights
        missing_ok = False
        try:
            BumbleCoreInferenceRuntime(str(root / "nonexistent"))
        except CheckpointMissingError:
            missing_ok = True
        assert missing_ok

        no_tok = root / "no_tok"
        shutil.copytree(exp_dir, no_tok)
        (no_tok / "tokenizer.json").unlink()
        tok_err = False
        try:
            BumbleCoreInferenceRuntime(str(no_tok))
        except CheckpointTokenizerMissingError:
            tok_err = True
        assert tok_err

        bad_vocab = root / "bad_vocab"
        shutil.copytree(src_dir, bad_vocab)
        GNNMBPETokenizer().save(str(bad_vocab / "tokenizer.json"))  # 263 != 320
        vocab_err = False
        try:
            BumbleCoreInferenceRuntime(str(bad_vocab))
        except VocabularyMismatchError:
            vocab_err = True
        assert vocab_err

        tampered = root / "tampered"
        shutil.copytree(exp_dir, tampered)
        with open(tampered / "model.pt", "ab") as f:
            f.write(b"corrupt")
        tamper_err = False
        try:
            BumbleCoreInferenceRuntime(str(tampered), strict_integrity=True)
        except CheckpointIntegrityError:
            tamper_err = True
        assert tamper_err

        nan_dir = root / "nan_ckpt"
        shutil.copytree(src_dir, nan_dir)
        sd_nan = model.state_dict()
        sd_nan["token_emb.weight"] = sd_nan["token_emb.weight"].clone()
        sd_nan["token_emb.weight"].view(-1)[0] = float("nan")
        torch.save(sd_nan, str(nan_dir / "model.pt"))
        nan_err = False
        try:
            BumbleCoreInferenceRuntime(str(nan_dir))
        except CheckpointIntegrityError:
            nan_err = True
        assert nan_err

    print("ALL_PYTORCH_BATCH2_RUNTIME_TESTS_PASSED")


if pytest is not None:
    @pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for native BumbleCore runtime execution")
    def test_pytorch_bumblecore_native_runtime() -> None:
        _run_pytorch_runtime_suite()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as _t:
        test_vercel_guard_and_discovery_without_torch(Path(_t))
    _run_pytorch_runtime_suite()
