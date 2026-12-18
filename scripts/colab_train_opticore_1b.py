#!/usr/bin/env python3
"""
Google Colab Recovery-Safe Launcher for GNNM OptiCore-1B (1.057B params).

- Uses ephemeral `/content/opticore_work` (zero Google Drive FUSE stalls).
- Auto-normalizes `GAJAHMADA_REGISTRY_DATABASE_URL` and enforces PostgreSQL governance.
- Initializes from `Hoedhud/GNNM_bumblecore_300m` (read-only) via weight upcycling,
  resumes automatically from local `/content` or `Hoedhud/GNNM_opticore_1b`,
  and uploads validated checkpoints + README Model Card every `--push-every-steps`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gajahmada_ai.enrollment.storage import _normalize_postgres_url
from gajahmada_ai.gnnm.governance import DatasetGovernanceRegistry, filter_approved_stream_keys
from scripts.train_bumblecore_300m_local import DATASET_STREAMS
from scripts.train_opticore_1b_local import (
    SOURCE_300M_REPO,
    TARGET_1B_REPO,
    build_opticore_dataset_streams,
    inspect_hardware,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Colab launcher for GNNM OptiCore-1B training.")
    p.add_argument("--repo-id", default=TARGET_1B_REPO)
    p.add_argument("--source-repo", default=SOURCE_300M_REPO)
    p.add_argument("--work-dir", default="/content/opticore_work")
    p.add_argument("--target-tokens", type=int, default=50_000_000)
    p.add_argument("--seq-len", type=int, default=0)
    p.add_argument("--micro-batch-size", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=0)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr", type=float, default=2.0e-5)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--push-every-steps", type=int, default=20)
    p.add_argument("--log-every-steps", type=int, default=5)
    p.add_argument("--val-seqs", type=int, default=32)
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--dry-run-check", action="store_true")
    p.add_argument("--allow-low-vram", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    raw_url = os.environ.get("GAJAHMADA_REGISTRY_DATABASE_URL", "").strip()
    if raw_url:
        os.environ["GAJAHMADA_REGISTRY_DATABASE_URL"] = _normalize_postgres_url(raw_url)

    hw = inspect_hardware()
    print("\n========== OPTICORE 1B / COLAB ==========")
    print(f"Repository       : {REPO_ROOT}")
    print(f"Work dir         : {args.work_dir} (ephemeral local, no Google Drive)")
    print(f"Source baseline  : {args.source_repo} (read-only upcycling source)")
    print(f"HF target repo   : {args.repo_id} (upload every {args.push_every_steps} steps, auto-squashed)")
    orch_url = os.environ.get("GAJAHMADA_ORCHESTRATOR_URL", "").strip()
    orch_wid = os.environ.get("GAJAHMADA_WORKER_ID", "").strip()
    print(f"GPU / VRAM       : {hw['gpu_name']} | {hw['vram_gb']} GB | mode={hw['feasible_mode']}")
    print(
        f"Orchestrator     : {orch_url} (worker={orch_wid})"
        if (orch_url and orch_wid)
        else "Orchestrator     : standalone (set GAJAHMADA_ORCHESTRATOR_URL/WORKER_ID/WORKER_TOKEN to enable)"
    )
    print("=========================================\n")

    if args.dry_run_check:
        reg = DatasetGovernanceRegistry(require_postgres=True)
        opticore_streams = build_opticore_dataset_streams()
        stream_dataset_ids = {k: str(v.get("dataset_id") or "") for k, v in opticore_streams.items()}
        approved = filter_approved_stream_keys(list(opticore_streams.keys()), reg, stream_dataset_ids)
        ready = bool(approved) and (hw["cuda_available"] and hw["vram_gb"] >= 10.0)
        print(f"[DRY-RUN] PostgreSQL registry approved {len(approved)}/{len(opticore_streams)} streams.")
        print(f"[DRY-RUN] Hardware GPU ready: {'YES' if (hw['cuda_available'] and hw['vram_gb'] >= 10.0) else 'NO (need >=12GB VRAM Colab T4/L4/A100)'}")
        print(f"[DRY-RUN] Training ready: {'YES' if ready else 'NO'}")
        print(json.dumps({"recommended": hw["recommended"]}, indent=2))
        return 0

    ckpt_dir = Path(args.work_dir) / "checkpoints" / "opticore-1b"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "train_opticore_1b_local.py"),
        "--repo-id", args.repo_id,
        "--source-repo", args.source_repo,
        "--checkpoints-dir", str(ckpt_dir),
        "--target-tokens", str(args.target_tokens),
        "--seq-len", str(args.seq_len),
        "--micro-batch-size", str(args.micro_batch_size),
        "--grad-accum", str(args.grad_accum),
        "--lr", str(args.lr),
        "--min-lr", str(args.min_lr),
        "--warmup-steps", str(args.warmup_steps),
        "--push-every-steps", str(args.push_every_steps),
        "--log-every-steps", str(args.log_every_steps),
        "--val-seqs", str(args.val_seqs),
    ]
    if args.no_push:
        cmd.append("--no-push")
    if args.allow_low_vram:
        cmd.append("--allow-low-vram")

    rc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False).returncode
    if rc != 0:
        oom_hint = " (SIGKILL / System RAM OOM)" if rc in (-9, 137, 247) else ""
        print(f"[ERROR] OptiCore-1B trainer exited with code {rc}{oom_hint}.", file=sys.stderr, flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
