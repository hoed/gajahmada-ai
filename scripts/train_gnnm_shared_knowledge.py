#!/usr/bin/env python3
"""Run reproducible CPT + SFT Shared Knowledge Training for Tiny-01 or BumbleCore-12M."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gajahmada_ai.gnnm.shared_knowledge.pipeline import run_shared_knowledge_training


def main() -> int:
    parser = argparse.ArgumentParser(description="GNNM Shared Knowledge Trainer (CPT + SFT)")
    parser.add_argument("--model", choices=["gnnm-01-tiny", "gnnm-01-12m"], required=True)
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--corpus-root", default="./datasets/gnnm_general_knowledge")
    parser.add_argument("--cpt-steps", type=int, default=8)
    parser.add_argument("--sft-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base_dir = args.base_dir or (f"./models/{args.model}")
    out_dir = args.output_dir or (
        "./models/gnnm-tiny-01-gk-v1.0" if args.model == "gnnm-01-tiny" else "./models/bumblecore-12m-gk-v1.0"
    )
    meta = run_shared_knowledge_training(
        model_profile=args.model,
        base_checkpoint_dir=base_dir,
        output_dir=out_dir,
        corpus_root=args.corpus_root,
        cpt_steps=args.cpt_steps,
        sft_steps=args.sft_steps,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
