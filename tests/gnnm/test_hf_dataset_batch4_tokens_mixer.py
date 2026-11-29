"""
Batch 4 Acceptance Tests — Official BumbleCore Token Counter & Weighted Multi-Dataset Mixer.

Covers:
1. Official `GNNMBPETokenizer` enforcement (rejects foreign tokenizers & vocab mutation).
2. Exact BPE token accounting (not word-count), zero-overshoot `target_tokens`, SFT `-100`
   `loss_bearing_tokens` vs. `valid_training_tokens`, and strict `validation_tokens` separation.
3. YAML config loading (`configs/bumblecore_dataset_mix.yaml`) & `READY_FOR_TRAINING` gate.
4. Bit-exact seeded mixing reproducibility, dominance cap enforcement, cross-split leakage
   blocking, honest actual-vs-configured distribution reporting, and compatibility with
   `validate_dataset_and_manifest()`.
"""
from __future__ import annotations

import json
import os
import pytest

from gajahmada_ai.gnnm.bumblecore.dataset_governance import validate_dataset_and_manifest
from gajahmada_ai.gnnm.data.huggingface import (
    BumbleCoreTokenCounter,
    DatasetMixConfig,
    DatasetStatus,
    HuggingFaceDatasetRegistry,
    MixDatasetSource,
    WeightedDatasetMixer,
)
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer


def test_token_counter_enforces_official_bumblecore_tokenizer_and_exact_sft_masking(tmp_path):
    # 1. Foreign / fake tokenizer MUST be rejected
    class FakeHFTokenizer:
        vocab_size = 50257

    with pytest.raises(TypeError, match="INCOMPATIBLE_TOKENIZER_OBJECT"):
        BumbleCoreTokenCounter(FakeHFTokenizer())  # type: ignore[arg-type]

    tok = GNNMBPETokenizer()
    tok.train(["Arsitektur GajahMada BumbleCore 300M Nusantara Indonesia"] * 10, target_vocab_size=320)
    counter = BumbleCoreTokenCounter(tok, seq_len=64, target_tokens=150)

    # Prove BPE token count != naive word count
    sample = "Mahapatih Gajah Mada menyatukan Nusantara dengan Sumpah Palapa 1336."
    assert counter.count_text_tokens(sample, add_bos=False, add_eos=False) != len(sample.split())

    # 2. Pretraining JSONL with target_tokens=150 zero-overshoot cap + separate validation split
    tr_jsonl = tmp_path / "train.jsonl"
    va_jsonl = tmp_path / "val.jsonl"
    tr_jsonl.write_text(
        "\n".join(json.dumps({"text": f"Dokumen ilmiah nomor {i} membahas sains dan sejarah Nusantara."}) for i in range(15))
        + "\n"
        + json.dumps({"text": ""})
        + "\n",
        encoding="utf-8",
    )
    va_jsonl.write_text(
        json.dumps({"text": "Dokumen validasi terpisah yang tidak boleh dihitung ke training tokens."}) + "\n",
        encoding="utf-8",
    )

    counter.account_pretrain_jsonl(str(tr_jsonl), dataset_id="ds-pre", split="train")
    counter.account_pretrain_jsonl(str(va_jsonl), dataset_id="ds-pre", split="validation")
    snap = counter.snapshot()

    assert snap["total_consumed_tokens"] == 150  # Zero overshoot!
    assert snap["valid_training_tokens"] == 150
    assert snap["validation_tokens"] > 0
    assert snap["total_rejected_records"] == 1
    assert snap["dataset_token_counts"]["ds-pre"]["consumed_tokens"] == 150

    # 3. SFT JSONL: assistant-only loss_bearing_tokens < valid_training_tokens
    sft_counter = BumbleCoreTokenCounter(tok, seq_len=64)
    sft_jsonl = tmp_path / "sft.jsonl"
    sft_jsonl.write_text(
        json.dumps({
            "instruction": "Jelaskan secara singkat apa itu GNNM BumbleCore 300M di platform GajahMada.",
            "response": "Model fondasi 303 juta parameter.",
        })
        + "\n",
        encoding="utf-8",
    )
    sft_counter.account_sft_jsonl(str(sft_jsonl), dataset_id="ds-sft", split="train")
    sft_snap = sft_counter.snapshot()
    assert 0 < sft_snap["loss_bearing_tokens"] < sft_snap["valid_training_tokens"]

    # 4. Mid-run vocabulary mutation MUST raise RuntimeError
    tok.merges.append((7, 8))
    with pytest.raises(RuntimeError, match="TOKENIZER_VOCAB_MUTATION_FORBIDDEN"):
        sft_counter.count_text_tokens("uji")


def test_weighted_dataset_mixer_reproducibility_dominance_cap_leakage_and_honest_drift(tmp_path):
    # Verify YAML config loads canonical 40/20/15/15/10 defaults
    yaml_cfg = DatasetMixConfig.from_yaml("configs/bumblecore_dataset_mix.yaml")
    assert yaml_cfg.target_training_tokens == 3_276_800_000
    assert yaml_cfg.normalized_weights()["indonesian_language"] == 0.40

    tok = GNNMBPETokenizer()

    # Create two source dataset directories: large Indonesian corpus vs small Reasoning corpus
    ds_id_dir = tmp_path / "ds_id"
    ds_rs_dir = tmp_path / "ds_rs"
    ds_id_dir.mkdir()
    ds_rs_dir.mkdir()

    leaked_line = json.dumps({"text": "Kalimat bocor yang muncul di train dan validation sekaligus.", "source_doc_id": "leak-1", "language": "id"})

    (ds_id_dir / "train.jsonl").write_text(
        leaked_line + "\n" + "\n".join(
            json.dumps({"text": f"Artikel Bahasa Indonesia unik ke-{i} tentang budaya dan teknologi Nusantara.", "source_doc_id": f"id-{i}", "language": "id"})
            for i in range(40)
        ) + "\n",
        encoding="utf-8",
    )
    (ds_id_dir / "validation.jsonl").write_text(
        leaked_line + "\n" + json.dumps({"text": "Artikel validasi Bahasa Indonesia bersih dan independen.", "source_doc_id": "id-val-1", "language": "id"}) + "\n",
        encoding="utf-8",
    )
    (ds_id_dir / "test.jsonl").write_text(
        json.dumps({"text": "Artikel evaluasi uji akhir Bahasa Indonesia independen.", "source_doc_id": "id-test-1", "language": "id"}) + "\n",
        encoding="utf-8",
    )

    # Small reasoning dataset (only 2 docs -> supply will exhaust early, forcing honest drift report!)
    (ds_rs_dir / "train.jsonl").write_text(
        "\n".join(
            json.dumps({"text": f"Reasoning problem {i}: if x + 5 = 12 then x equals 7 by subtraction.", "source_doc_id": f"rs-{i}", "language": "en"})
            for i in range(2)
        ) + "\n",
        encoding="utf-8",
    )
    (ds_rs_dir / "validation.jsonl").write_text("", encoding="utf-8")
    (ds_rs_dir / "test.jsonl").write_text("", encoding="utf-8")

    # Enforce READY_FOR_TRAINING gate on unapproved dataset
    reg = HuggingFaceDatasetRegistry(db_path=str(tmp_path / "reg.db"))
    reg.register_discovered("ds-unready", "org/unready", "r1", "indonesian_language", ["id"], "mit")
    mix_cfg = DatasetMixConfig(
        mix_id="test-mix",
        target_training_tokens=1500,
        target_validation_tokens=500,
        target_test_tokens=500,
        category_weights={"indonesian_language": 0.50, "reasoning": 0.50},
        max_single_dataset_share=0.60,
        distribution_tolerance=0.05,
        seed=123,
    )
    mixer_guarded = WeightedDatasetMixer(mix_cfg, tok, registry=reg)
    with pytest.raises(PermissionError, match="DATASET_NOT_READY_FOR_TRAINING"):
        mixer_guarded.build_mixed_corpus(
            [MixDatasetSource(dataset_id="ds-unready", category="indonesian_language", dataset_dir=str(ds_id_dir))],
            output_dir=str(tmp_path / "blocked_out"),
        )

    # Run deterministic mix twice with same seed -> MUST produce bit-identical split hashes!
    sources = [
        MixDatasetSource(dataset_id="ds-id", category="indonesian_language", dataset_dir=str(ds_id_dir), license="CC-BY-SA-4.0", repository="wikimedia/wikipedia", revision="rev1"),
        MixDatasetSource(dataset_id="ds-rs", category="reasoning", dataset_dir=str(ds_rs_dir), license="MIT", repository="open/math", revision="rev2"),
    ]
    mixer = WeightedDatasetMixer(mix_cfg, tok)
    out_a = tmp_path / "mix_a"
    out_b = tmp_path / "mix_b"
    rep_a = mixer.build_mixed_corpus(sources, str(out_a))
    rep_b = mixer.build_mixed_corpus(sources, str(out_b))

    assert rep_a["split_hashes"] == rep_b["split_hashes"]
    assert rep_a["cross_split_leakage_blocked"] >= 1  # `leaked_line` blocked from validation!
    # Dominance cap (0.60 * 1500 = 900 tokens) prevented `ds-id` from consuming 100% of 1500 tokens,
    # and small `ds-rs` exhausted early -> mixer MUST honestly report divergence!
    assert rep_a["distribution_matches_configured"] is False
    assert rep_a["distribution_status"] == "ACTUAL_DIVERGES_FROM_CONFIGURED_DUE_TO_SUPPLY_OR_CAP"

    # Mixed output directory MUST pass Release 2.6 `validate_dataset_and_manifest()` directly!
    gov = validate_dataset_and_manifest(str(out_a), require_approved=True)
    assert gov["valid"] is True, gov["errors"]
