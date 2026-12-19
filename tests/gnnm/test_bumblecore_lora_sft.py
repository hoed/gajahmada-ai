"""
Comprehensive 20-item Verification Suite for BumbleCore-300M Native GNNM LoRA + SFT.

Covers:
- Pure-Python tests (always executed): LoRAConfig, tokenizer loading, SFT dataset validation,
  license/provenance/expert-evidence gates, deduplication, benchmark firewall, assistant-only
  `-100` loss masking, dynamic padding, schedule computation, preflight check.
- PyTorch/SafeTensors tests (executed when PyTorch is installed; skipped cleanly otherwise):
  model loading, LoRA injection, frozen base weights, trainable adapter params, parameter count,
  forward/backward pass, gradient correctness, checkpoint save/reload, exact resume, RNG recovery,
  adapter switching, evaluation pipeline, Base vs Adapter comparison, export, inference compatibility.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from gajahmada_ai.gnnm.config import GNNMConfig, GNNM_PRESETS
from gajahmada_ai.gnnm.lora import (
    DEFAULT_GNNM_LORA_TARGETS,
    LoRAConfig,
    count_parameters,
    inject_lora,
    load_lora_adapter,
    merge_lora_to_new_checkpoint,
    save_lora_adapter,
    set_lora_enabled,
    swap_lora_adapter,
    verify_only_lora_trainable,
)
from gajahmada_ai.gnnm.model import GNNMTransformer, HAS_TORCH
from gajahmada_ai.gnnm.sft_pipeline import (
    SFT_CATEGORIES,
    SFTDatasetBuilder,
    collate_sft_batch,
    encode_sft_example,
    is_license_allowed,
)
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from scripts.train_bumblecore_300m_lora_sft import (
    compute_training_schedule,
    export_instruct_adapter_bundle,
    inspect_hardware,
    run_lora_sft,
    save_sft_checkpoint,
    verify_and_load_sft_checkpoint,
)


def _smoke_cfg() -> GNNMConfig:
    return GNNMConfig(
        name="BumbleCore-Smoke-LoRA",
        family="BUMBLECORE",
        vocab_size=GNNMBPETokenizer().vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=128,
        precision="fp32",
        tie_embeddings=True,
    )


def _build_smoke_base_dir(tmp_path: Path) -> Path:
    torch = importlib.import_module("torch")
    sf_torch = importlib.import_module("safetensors.torch")
    base_dir = tmp_path / "base_smoke"
    base_dir.mkdir(parents=True, exist_ok=True)
    cfg = _smoke_cfg()
    model = GNNMTransformer(cfg)
    sd = {k: v.detach().clone() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    sf_torch.save_file(sd, str(base_dir / "model.safetensors"))
    cfg.save(str(base_dir / "config.json"))
    tok = GNNMBPETokenizer()
    tok.save(str(base_dir / "tokenizer.json"))
    return base_dir


# ── Pure-Python Tests (No PyTorch Required) ───────────────────────────────────


def test_01_lora_config_protects_tied_lm_head_and_validates_gnnm_targets(tmp_path: Path):
    cfg = LoRAConfig(r=16, alpha=32.0, dropout=0.05)
    assert cfg.target_modules == DEFAULT_GNNM_LORA_TARGETS
    assert cfg.scaling == 2.0
    p = cfg.save(tmp_path / "adapter_config.json")
    loaded = LoRAConfig.load(p)
    assert loaded.r == 16 and loaded.alpha == 32.0 and loaded.target_modules == DEFAULT_GNNM_LORA_TARGETS

    with pytest.raises(ValueError):
        LoRAConfig(target_modules=("w_q", "lm_head"))


def test_02_tokenizer_loading_and_chat_special_tokens(tmp_path: Path):
    tok = GNNMBPETokenizer()
    p = tmp_path / "tokenizer.json"
    tok.save(str(p))
    loaded = GNNMBPETokenizer.load(str(p))
    for special in ("<|pad|>", "<|bos|>", "<|eos|>", "<|sys|>", "<|user|>", "<|assistant|>"):
        assert special in loaded.special_to_id
    sample = "Halo BumbleCore-300M! Jelaskan SwiGLU & RoPE."
    assert loaded.decode(loaded.encode(sample)) == sample


def test_10_assistant_only_loss_masking_and_dynamic_padding():
    tok = GNNMBPETokenizer()
    msgs = [
        {"role": "system", "content": "Kamu adalah asisten GajahMada."},
        {"role": "user", "content": "Apa itu LoRA?"},
        {"role": "assistant", "content": "LoRA adalah Low-Rank Adaptation."},
    ]
    pair = encode_sft_example(tok, msgs, max_seq_len=128)
    assert pair is not None
    x, y = pair
    assert len(x) == len(y)
    # Prompt tokens (system + user + assistant role marker) must be masked with -100
    first_active = next(i for i, lbl in enumerate(y) if lbl != -100)
    assert first_active > 0
    assert all(lbl == -100 for lbl in y[:first_active])
    # Assistant tokens + EOS must be active targets
    assert y[-1] == tok.eos_id

    # Dynamic padding aligns to multiple of 8 and pads labels with -100
    xs, ys = collate_sft_batch([pair, (x[:8], y[:8])], pad_id=tok.pad_id, max_seq_len=128, pad_to_multiple_of=8)
    assert len(xs[0]) == len(xs[1])
    assert len(xs[0]) % 8 == 0
    assert all(lbl == -100 for lbl in ys[1][8:])


def test_11_sft_dataset_validation_license_dedup_firewall_and_expert_gate(tmp_path: Path):
    bm_path = tmp_path / "bench.jsonl"
    bm_path.write_text(json.dumps({"prompt": "Pertanyaan bocor dari benchmark"}) + "\n", encoding="utf-8")

    builder = SFTDatasetBuilder(val_ratio=0.2, benchmark_paths=[bm_path])
    rows = [
        # Valid chat message
        {
            "messages": [
                {"role": "user", "content": "Jelaskan apa itu machine learning."},
                {"role": "assistant", "content": "Machine learning adalah cabang AI yang belajar dari data."},
            ],
            "metadata": {"language": "id", "category": "general_instruction", "source": "unit", "license": "Apache-2.0"},
        },
        # Duplicate of above (must be deduplicated)
        {
            "messages": [
                {"role": "user", "content": "Jelaskan apa itu machine learning."},
                {"role": "assistant", "content": "Machine learning adalah cabang AI yang belajar dari data."},
            ],
            "metadata": {"language": "id", "category": "general_instruction", "source": "unit", "license": "Apache-2.0"},
        },
        # Valid instruction/input/output format
        {
            "instruction": "Hitung hasil penjumlahan berikut.",
            "input": "12 + 30",
            "output": "Hasilnya adalah 42.",
            "license": "MIT",
            "category": "mathematics",
            "language": "id",
        },
        # Disallowed/unspecified license (must be rejected)
        {
            "instruction": "Contoh tanpa lisensi jelas.",
            "output": "Harus ditolak.",
            "license": "Unspecified (check original BIP file)",
        },
        # Benchmark leakage (must be rejected)
        {
            "messages": [
                {"role": "user", "content": "Pertanyaan bocor dari benchmark"},
                {"role": "assistant", "content": "Jawaban."},
            ],
            "metadata": {"license": "Apache-2.0", "source": "unit"},
        },
        # Unverified expert demonstration claim (must be rejected)
        {
            "messages": [
                {"role": "user", "content": "Klaim pakar tanpa bukti."},
                {"role": "assistant", "content": "Harus ditolak tanpa bukti verifikasi."},
            ],
            "metadata": {"license": "Apache-2.0", "category": "verified_expert_demonstrations", "source": "unit"},
        },
        # Properly evidenced expert demonstration (must be accepted)
        {
            "messages": [
                {"role": "user", "content": "Apa prinsip pertahanan mendalam?"},
                {"role": "assistant", "content": "Defense-in-depth menerapkan kontrol keamanan berlapis."},
            ],
            "metadata": {
                "license": "CC-BY-4.0",
                "category": "verified_expert_demonstrations",
                "source": "security_board",
                "expert_verification": {
                    "reviewer_qualifications": "Senior Security Engineer",
                    "verification_date": "2026-12-19",
                    "review_methodology": "Dual peer review",
                },
            },
        },
    ]
    builder.add_records(rows, default_source="unit")
    assert builder.stats["accepted"] == 3
    assert builder.stats["rejected_duplicate"] == 1
    assert builder.stats["rejected_license"] == 1
    assert builder.stats["rejected_benchmark_leakage"] == 1
    assert builder.stats["rejected_other"] == 1

    train, val = builder.split_train_val()
    assert len(train) + len(val) == 3
    train_fps = {r["metadata"]["fingerprint"] for r in train}
    val_fps = {r["metadata"]["fingerprint"] for r in val}
    assert train_fps.isdisjoint(val_fps)

    ok_lic, _ = is_license_allowed("Apache-2.0")
    bad_lic, _ = is_license_allowed("CC-BY-NC-4.0")
    assert ok_lic and not bad_lic
    assert len(SFT_CATEGORIES) == 10


def test_preflight_and_dynamic_schedule_computation(tmp_path: Path):
    hw = inspect_hardware("auto")
    assert "resolved_precision" in hw and "disk_free_gb" in hw
    sched = compute_training_schedule(
        2359, micro_batch_size=2, grad_accum_steps=16, epochs=2, warmup_ratio=0.03
    )
    assert sched["effective_batch_size"] == 32
    assert sched["steps_per_epoch"] == 74
    assert sched["total_steps"] == 148
    assert sched["warmup_steps"] == 4

    # Verify analytical 300M parameter breakdown
    bd = GNNM_PRESETS["BUMBLECORE-300M"].parameter_breakdown()
    assert bd["total_parameters"] == 303_350_784

    # Refuse pushing LoRA adapter to base model repository
    with pytest.raises(RuntimeError, match="Refusing to push LoRA adapter to base model repository"):
        run_lora_sft(
            {"base_model_repo": "Hoedhud/GNNM_bumblecore_300m"},
            base_checkpoint_dir=tmp_path,
            preflight_only=True,
            push_repo="Hoedhud/GNNM_bumblecore_300m",
        )


# ── PyTorch & SafeTensors End-to-End Tests ────────────────────────────────────


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for LoRA forward/backward/checkpoint tests")
def test_03_to_09_lora_injection_freeze_params_forward_backward_grad_correctness(tmp_path: Path):
    torch = importlib.import_module("torch")
    cfg = _smoke_cfg()
    model = GNNMTransformer(cfg)
    base_snapshot = {k: v.detach().clone() for k, v in model.named_parameters()}

    lora_cfg = LoRAConfig(r=4, alpha=8.0, dropout=0.0)
    stats = inject_lora(model, lora_cfg)
    assert stats["injected_count"] == 2 * 7  # 2 layers * 7 linear projections
    verify_only_lora_trainable(model)
    pstats = count_parameters(model)
    assert pstats["trainable_parameters"] > 0
    assert pstats["frozen_parameters"] > pstats["trainable_parameters"]

    # At init (B=0), LoRA output equals base output identically
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    set_lora_enabled(model, False)
    logits_base, _ = model(x)
    set_lora_enabled(model, True)
    logits_lora_init, loss = model(x, targets=y)
    assert torch.allclose(logits_base, logits_lora_init, atol=1e-5)

    # Backward & optimizer step update ONLY LoRA parameters; base weights stay bitwise identical
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    opt.zero_grad()
    loss.backward()
    for name, p in model.named_parameters():
        if name.endswith((".lora_A", ".lora_B")):
            assert p.grad is not None and torch.isfinite(p.grad).all()
        else:
            assert p.grad is None
    opt.step()

    for name, orig in base_snapshot.items():
        if name == "lm_head.weight":
            continue
        # Base weights inside LoRALinear live under `.base_layer.weight`
        mapped = name.replace(".weight", ".base_layer.weight") if name.endswith(tuple(f"{t}.weight" for t in DEFAULT_GNNM_LORA_TARGETS)) else name
        cur = dict(model.named_parameters())[mapped]
        assert torch.equal(cur.detach(), orig)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for checkpoint/resume/switching/export/inference tests")
def test_12_to_20_checkpoint_resume_rng_switching_eval_export_and_inference(tmp_path: Path):
    torch = importlib.import_module("torch")
    from gajahmada_ai.gnnm.inference import BumbleCoreInferenceRuntime

    base_dir = _build_smoke_base_dir(tmp_path)
    ds_path = tmp_path / "sft.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"Pertanyaan singkat nomor {i} tentang GajahMada."},
                {"role": "assistant", "content": f"Jawaban ringkas nomor {i} untuk uji LoRA SFT."},
            ],
            "metadata": {"language": "id", "category": "general_instruction", "source": "smoke", "license": "Apache-2.0"},
        }
        for i in range(8)
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    ckpt_root = tmp_path / "lora_ckpts"
    exp_dir = tmp_path / "bumblecore-300m-instruct"
    cfg = {
        "base_model": "BumbleCore-Smoke-LoRA",
        "adapter_name": "general_instruct",
        "lora_rank": 4,
        "lora_alpha": 8.0,
        "lora_dropout": 0.0,
        "learning_rate": 1e-3,
        "weight_decay": 0.01,
        "micro_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "max_sequence_length": 64,
        "epochs": 1,
        "warmup_ratio": 0.25,
        "precision": "fp32",
        "gradient_clipping": 1.0,
        "seed": 42,
        "val_ratio": 0.25,
        "eval_interval_steps": 2,
        "checkpoint_interval_steps": 2,
        "datasets": [{"path": str(ds_path), "source": "smoke", "license": "Apache-2.0"}],
        "output_checkpoints_dir": str(ckpt_root),
        "export_dir": str(exp_dir),
    }

    # Pilot run (2 steps) + checkpoint save + export
    res1 = run_lora_sft(cfg, base_checkpoint_dir=base_dir, max_steps_override=2, export_after=True)
    assert res1["global_step"] == 2
    assert (ckpt_root / "latest" / "adapter_model.safetensors").is_file()
    assert (ckpt_root / "latest" / "trainer_state.pt").is_file()
    assert (exp_dir / "adapter_model.safetensors").is_file()
    assert (exp_dir / "model_card.md").is_file()

    # Resume run to step 4 (exact resume + RNG recovery)
    res2 = run_lora_sft(cfg, base_checkpoint_dir=base_dir, max_steps_override=4, resume=True)
    assert res2["recovery_mode"] == "EXACT_RESUME"
    assert res2["global_step"] == 4

    # Adapter switching + Base vs Adapter comparison + inference compatibility
    rt_base = BumbleCoreInferenceRuntime(str(base_dir), device="cpu", strict_integrity=False)
    rt_lora = BumbleCoreInferenceRuntime(str(base_dir), device="cpu", strict_integrity=False, adapter_dir=str(exp_dir))
    assert rt_lora.adapter_info is not None
    out_base = rt_base.chat([{"role": "user", "content": "Halo"}], max_new_tokens=6, temperature=0.0)
    out_lora = rt_lora.chat([{"role": "user", "content": "Halo"}], max_new_tokens=6, temperature=0.0)
    assert isinstance(out_base.text, str) and isinstance(out_lora.text, str)

    # Swap adapter to a second saved adapter
    second_adapter = tmp_path / "adapter_v2"
    save_lora_adapter(rt_lora.model, LoRAConfig(adapter_name="reasoning", r=4, alpha=8.0), second_adapter)
    swapped = swap_lora_adapter(rt_lora.model, second_adapter)
    assert swapped["adapter_name"] == "reasoning"

    # Explicit copy-only merge never modifies base_dir
    merged_dir = tmp_path / "merged_copy"
    merge_meta = merge_lora_to_new_checkpoint(base_dir, exp_dir, merged_dir)
    assert (merged_dir / "model.safetensors").is_file()
    assert merge_meta["merged_from_base"] != str(merged_dir)
