#!/usr/bin/env python3
"""
GajahMada GNNM-BumbleCore-300M — Local Colab-Equivalent Runner.

Reproduces all 6 steps of `notebooks/train_bumblecore_300m_id5_colab.ipynb` locally:
  1. Check CUDA GPU, VRAM, and precision support
  2. Verify local repo & Python environment
  3. Authenticate Hugging Face from env or `.env` (or prompt securely)
  4. Run continuation training (5-category mix or id5 Colab mix) with auto-push to HF Hub
  5. Test text generation on the exported checkpoint with `GNNMInferenceEngine`
  6. Download & verify `artifact_manifest.json` on Hugging Face Hub
"""
from __future__ import annotations

import argparse
from getpass import getpass
import importlib
import json
import os
import subprocess
import sys
from typing import Dict, List

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def load_dotenv_file(dotenv_path: str) -> Dict[str, str]:
    loaded: Dict[str, str] = {}
    if not os.path.isfile(dotenv_path):
        return loaded
    with open(dotenv_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and val and key not in os.environ:
                os.environ[key] = val
                loaded[key] = val
    return loaded


def step1_check_gpu() -> float:
    print("\n=== [1/6] Checking GPU & Precision ===")
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not active in PyTorch!")
    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    print(f"GPU: {name} | VRAM: {vram_gb:.1f} GB | bf16: {bf16_ok} | PyTorch: {torch.__version__}")
    return vram_gb


def step2_check_repo() -> None:
    print("\n=== [2/6] Checking Local Workspace & Dependencies ===")
    for pkg in ("safetensors", "huggingface_hub", "datasets", "yaml", "httpx"):
        importlib.import_module(pkg)
    print(f"Workspace ready: {REPO_ROOT}")


def step3_auth_hf(no_push: bool) -> str:
    print("\n=== [3/6] Authenticating Hugging Face ===")
    load_dotenv_file(os.path.join(REPO_ROOT, ".env"))
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token and not no_push:
        hf_token = getpass("Masukkan Hugging Face Write Token (hf_...): ").strip()
    if hf_token:
        if not hf_token.startswith("hf_"):
            raise ValueError("HF_TOKEN must start with 'hf_'.")
        os.environ["HF_TOKEN"] = hf_token
        HfApi = importlib.import_module("huggingface_hub").HfApi
        who = HfApi(token=hf_token).whoami()
        print("Logged in to Hugging Face as:", who.get("name"))
    else:
        print("No HF_TOKEN provided (running local-only without push).")
    return hf_token


def step4_run_training(args: argparse.Namespace, vram_gb: float) -> str:
    print("\n=== [4/6] Running BumbleCore-300M Continuation Training ===")
    if args.micro_batch_size is not None and args.grad_accum is not None and args.seq_len is not None:
        micro_batch, grad_accum, seq_len = args.micro_batch_size, args.grad_accum, args.seq_len
    elif vram_gb < 20.0:
        micro_batch, grad_accum, seq_len = 1, 32, 1024
    else:
        micro_batch, grad_accum, seq_len = 2, 16, 2048

    if args.mix == "id5":
        script = os.path.join(REPO_ROOT, "scripts", "hf_job_train_bumblecore_id5.py")
        work_dir = args.work_dir or os.path.join(REPO_ROOT, "runs", "bumblecore_id5")
        cmd: List[str] = [
            sys.executable,
            script,
            "--repo-id", args.repo_id,
            "--target-tokens", str(args.target_tokens),
            "--micro-batch-size", str(micro_batch),
            "--grad-accum", str(grad_accum),
            "--seq-len", str(seq_len),
            "--push-every-steps", str(args.push_every_steps),
            "--log-every-steps", str(args.log_every_steps),
            "--val-seqs", str(args.val_seqs),
            "--work-dir", work_dir,
        ]
        if args.no_push:
            cmd.append("--no-push")
    else:
        script = os.path.join(REPO_ROOT, "scripts", "train_bumblecore_300m_local.py")
        work_dir = args.work_dir or os.path.join(REPO_ROOT, "runs", "bumblecore_local")
        cmd = [
            sys.executable,
            script,
            "--repo-id", args.repo_id,
            "--target-tokens", str(args.target_tokens),
            "--micro-batch-size", str(micro_batch),
            "--grad-accum", str(grad_accum),
            "--seq-len", str(seq_len),
            "--save-every-steps", str(args.push_every_steps),
            "--log-every-steps", str(args.log_every_steps),
            "--val-seqs", str(args.val_seqs),
            "--work-dir", work_dir,
        ]
        if args.until_total_tokens is not None:
            cmd.extend(["--until-total-tokens", str(args.until_total_tokens)])
        if args.resume_local:
            cmd.append("--resume-local")
        if not args.no_push:
            cmd.append("--push")

    target_desc = (
        f"until_total={args.until_total_tokens:,} tok"
        if (args.mix == "5cat" and args.until_total_tokens is not None)
        else f"target={args.target_tokens:,} tok"
    )
    print(
        f"Config -> mix={args.mix} | {target_desc} | "
        f"micro_batch={micro_batch} | grad_accum={grad_accum} | seq_len={seq_len} | "
        f"push_every={args.push_every_steps} | push={not args.no_push}"
    )
    if not args.skip_train:
        subprocess.run(cmd, check=True, cwd=REPO_ROOT)
    else:
        print("[SKIP] --skip-train set; skipping training step.")
    return os.path.join(work_dir, "export_latest")


def step5_test_generation(export_dir: str) -> None:
    print("\n=== [5/6] Testing Generation from Exported Checkpoint ===")
    if not os.path.isdir(export_dir):
        print(f"[WARN] Export directory not found, skipping generation test: {export_dir}")
        return
    from gajahmada_ai.gnnm.inference import GNNMInferenceEngine

    engine = GNNMInferenceEngine(export_dir)
    prompts = [
        "Indonesia adalah negara kepulauan yang",
        "Kerajaan Majapahit mencapai puncak kejayaan pada masa",
        "Terjemahan Inggris ke Indonesia:\nEN: Good morning, how are you?\nID:",
    ]
    for prompt in prompts:
        print("--- PROMPT ---")
        print(prompt)
        print("--- OUTPUT ---")
        print(engine.generate(prompt, max_new_tokens=64, temperature=0.7))
        print()


def step6_verify_hf_manifest(repo_id: str) -> None:
    print("\n=== [6/6] Verifying Checkpoint & Artifact Manifest on Hugging Face Hub ===")
    hf_hub = importlib.import_module("huggingface_hub")
    manifest_file = hf_hub.hf_hub_download(
        repo_id=repo_id,
        filename="artifact_manifest.json",
        token=os.environ.get("HF_TOKEN") or None,
        force_download=True,
    )
    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    print("Repo:", manifest.get("repo_id"))
    print("Status:", manifest.get("training_status"))
    print("Provenance:", json.dumps(manifest.get("training_provenance"), indent=2))
    print("Exported at:", manifest.get("exported_at"))
    print("Files verified:", list((manifest.get("files_sha256") or {}).keys()))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local Colab-equivalent runner for BumbleCore-300M")
    p.add_argument("--repo-id", default="Hoedhud/GNNM_bumblecore_300m")
    p.add_argument("--mix", choices=("5cat", "id5"), default="5cat", help="5cat (14-stream complete mix) or id5 (Colab 5-Indonesian mix).")
    p.add_argument("--target-tokens", type=int, default=2_000_000)
    p.add_argument(
        "--until-total-tokens",
        type=int,
        default=None,
        help="Optional cumulative token target for --mix 5cat (e.g. 163840000 for 5%% of 3.28B).",
    )
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--push-every-steps", type=int, default=25)
    p.add_argument("--log-every-steps", type=int, default=5)
    p.add_argument("--val-seqs", type=int, default=16)
    p.add_argument("--work-dir", default=None)
    p.add_argument("--resume-local", action="store_true", help="Resume from local export_latest when using --mix 5cat.")
    p.add_argument("--no-push", action="store_true", help="Keep checkpoints local without pushing to Hugging Face.")
    p.add_argument("--skip-train", action="store_true", help="Skip training and run generation + HF verification only.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    vram_gb = step1_check_gpu()
    step2_check_repo()
    step3_auth_hf(args.no_push)
    export_dir = step4_run_training(args, vram_gb)
    step5_test_generation(export_dir)
    step6_verify_hf_manifest(args.repo_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
