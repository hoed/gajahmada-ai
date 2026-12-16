"""Tests for GNNM-OptiCore-1B configuration, 300M->1B upcycling, and GajahMada integration."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from gajahmada_ai.arbitration.model_registry import UniversalModelRegistry
from gajahmada_ai.developer.models_catalog import ModelCatalogService
from gajahmada_ai.developer.storage import DeveloperStorage
from gajahmada_ai.gnnm.config import GNNM_PRESETS, GNNMConfig
from gajahmada_ai.gnnm.model import HAS_TORCH
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.neural.router import ModelRouter


def test_opticore_1b_preset_aligns_with_bumblecore_tokenizer():
    cfg = GNNM_PRESETS["OPTICORE-1B"]
    assert cfg.family == "OPTICORE"
    assert cfg.vocab_size == 32000
    assert cfg.d_model == 2048
    assert cfg.n_layers == 22
    assert cfg.n_heads == 16
    assert cfg.n_kv_heads == 4
    assert cfg.d_ff == 5632
    assert cfg.max_seq_len == 4096
    assert cfg.estimate_parameters() == 1_057_581_056


def test_opticore_1b_registered_in_ecosystem_without_breaking_bumblecore(tmp_path: Path):
    router = ModelRouter()
    assert router.registry.get_backend("opticore-1b-gateway") is not None
    assert router.registry.get_backend("bumblecore-300m-gateway") is not None
    assert router.registry.get_backend("bumblecore-gateway") is not None

    db_path = tmp_path / "dev_portal.db"
    storage = DeveloperStorage(db_path=str(db_path))
    storage.seed_defaults()
    catalog = ModelCatalogService(storage)

    assert catalog._MODEL_ALIASES["opticore-1b"] == "gnnm-opticore-1b"
    assert catalog._MODEL_ALIASES["bumblecore-300m"] == "gnnm-bumblecore-300m"
    m_1b = catalog.get_model("opticore-1b")
    m_300m = catalog.get_model("bumblecore-300m")
    assert m_1b is not None and m_1b["family"] == "OPTICORE"
    assert m_300m is not None and m_300m["family"] == "BUMBLECORE"

    arb_reg = UniversalModelRegistry(models_dir=str(tmp_path), auto_discover=False)
    assert arb_reg is not None


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for weight upcycling test")
def test_upcycle_bumblecore_smoke_to_opticore_1b(tmp_path: Path):
    torch = importlib.import_module("torch")
    sf_torch = importlib.import_module("safetensors.torch")
    from gajahmada_ai.gnnm.model import GNNMTransformer
    from scripts.upcycle_bumblecore_to_opticore_1b import upcycle_300m_to_opticore_1b

    src_dir = tmp_path / "src_300m_smoke"
    dst_dir = tmp_path / "dst_1b_smoke"
    src_dir.mkdir()

    src_cfg = GNNMConfig(
        name="GNNM-BumbleCore-Smoke",
        family="BUMBLECORE",
        vocab_size=512,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=384,
        max_seq_len=128,
        precision="fp32",
    )
    src_model = GNNMTransformer(src_cfg)
    sd = {k: v.detach().clone() for k, v in src_model.state_dict().items() if k != "lm_head.weight"}
    sf_torch.save_file(sd, str(src_dir / "model.safetensors"))
    src_cfg.save(str(src_dir / "config.json"))
    tok = GNNMBPETokenizer()
    tok.save(str(src_dir / "tokenizer.json"))

    meta = upcycle_300m_to_opticore_1b(src_dir, dst_dir, precision="fp32", smoke=True)
    assert meta["model_id"] == "gnnm-opticore-1b"
    assert (dst_dir / "model.safetensors").is_file()
    assert (dst_dir / "config.json").is_file()
    assert (dst_dir / "tokenizer.json").is_file()

    out_sd = sf_torch.load_file(str(dst_dir / "model.safetensors"))
    assert tuple(out_sd["token_emb.weight"].shape) == (512, 256)
    assert tuple(out_sd["layers.0.ffn.w_gate.weight"].shape) == (768, 256)
    assert json.loads((dst_dir / "config.json").read_text())["d_model"] == 256
    assert torch.isfinite(out_sd["layers.0.attn.w_q.weight"]).all()


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for golden parity test")
def test_rust_vs_pytorch_golden_parity(tmp_path: Path):
    """Compare token_ids, next-token logits, and greedy decoding between PyTorch and Rust."""
    import subprocess

    bin_path = Path(__file__).resolve().parents[2] / "rust" / "opticore-engine" / "target" / "release" / "opticore-engine"
    if not bin_path.is_file():
        pytest.skip("Rust opticore-engine release binary not built")

    torch = importlib.import_module("torch")
    sf_torch = importlib.import_module("safetensors.torch")
    from gajahmada_ai.gnnm.model import GNNMTransformer

    model_dir = tmp_path / "parity_model"
    model_dir.mkdir()
    cfg = GNNMConfig(
        name="GNNM-OptiCore-Parity-Smoke",
        family="OPTICORE",
        vocab_size=512,
        d_model=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=384,
        max_seq_len=128,
        precision="fp32",
    )
    pt_model = GNNMTransformer(cfg)
    pt_model.eval()
    sd = {k: v.detach().clone() for k, v in pt_model.state_dict().items() if k != "lm_head.weight"}
    sf_torch.save_file(sd, str(model_dir / "model.safetensors"))
    cfg.save(str(model_dir / "config.json"))
    tok = GNNMBPETokenizer()
    tok.save(str(model_dir / "tokenizer.json"))

    prompt = "Halo Indonesia! AI berdaulat."
    pt_ids = tok.encode(prompt, add_bos=True, add_eos=False)

    with torch.no_grad():
        inp = torch.tensor([pt_ids], dtype=torch.long)
        logits, _ = pt_model(inp)
        pt_next_logits = logits[0, -1, :].float().tolist()

        # Greedy decode 6 steps (temperature=0, repetition_penalty=1.0)
        cur = list(pt_ids)
        pt_gen = []
        for _ in range(6):
            step_logits, _ = pt_model(torch.tensor([cur], dtype=torch.long))
            nxt = int(torch.argmax(step_logits[0, -1, :]).item())
            if nxt == tok.eos_id:
                break
            pt_gen.append(nxt)
            cur.append(nxt)

    proc = subprocess.run(
        [str(bin_path), "--model-dir", str(model_dir), "--parity-prompt", prompt, "--parity-steps", "6"],
        check=True,
        text=True,
        capture_output=True,
    )
    rust_out = json.loads(proc.stdout.strip().splitlines()[-1])

    assert rust_out["token_ids"] == pt_ids
    max_diff = max(abs(a - b) for a, b in zip(rust_out["logits"], pt_next_logits))
    assert max_diff < 1e-4, f"Logits mismatch max_diff={max_diff}"
    assert rust_out["generated_ids"] == pt_gen
