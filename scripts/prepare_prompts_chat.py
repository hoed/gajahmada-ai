#!/usr/bin/env python3
"""
Prepare fka/prompts.chat as an instruction resource (no training, no HF upload).

  python3 scripts/prepare_prompts_chat.py --csv /path/prompts.csv        # use a local copy
  python3 scripts/prepare_prompts_chat.py --download                      # fetch pinned revision (network)

Outputs (default `datasets/conversational/generated/`, git-ignored):
  instruction_pool.jsonl   prompt-only records, intent-classified, provenance + CC0 license (sft_ready=false)
  eval_cases.jsonl         prompt-only evaluation cases with machine-checkable constraints
  pool_summary.json        statistics + source sha256
The curated hand-written seed (`curated_sft_seed.jsonl`) is validated; prompt-only rows are rejected from SFT.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gajahmada_ai.conversation import prompts_chat as pc  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="local prompts.csv")
    ap.add_argument("--download", action="store_true", help="download pinned revision (needs network)")
    ap.add_argument("--out", default=str(ROOT / "datasets/conversational/generated"))
    ap.add_argument("--per-bucket", type=int, default=5)
    args = ap.parse_args()

    csv_path = args.csv
    if not csv_path and args.download:
        import httpx

        csv_path = str(Path(args.out) / "prompts.csv")
        Path(args.out).mkdir(parents=True, exist_ok=True)
        with httpx.stream("GET", pc.DOWNLOAD_URL, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with open(csv_path, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
    if not csv_path:
        ap.error("provide --csv or --download")

    sha = pc.file_sha256(csv_path)
    pool = pc.build_instruction_pool(pc.iter_prompts_csv(csv_path), source_sha256=sha)
    evals = pc.build_eval_cases(pool, per_bucket=args.per_bucket)
    out = Path(args.out)
    n_pool = pc.write_jsonl(out / "instruction_pool.jsonl", pool)
    n_eval = pc.write_jsonl(out / "eval_cases.jsonl", evals)

    seed = pc.load_curated_seed(ROOT / "datasets/conversational/curated_sft_seed.jsonl")
    bad = {r["id"]: pc.validate_sft_record(r) for r in seed if pc.validate_sft_record(r)}
    summary = {
        "source": {"dataset": pc.DATASET_ID, "revision": pc.PINNED_REVISION, "license": pc.DATASET_LICENSE, "sha256": sha},
        "pool": pc.summarize_pool(pool),
        "eval_cases": n_eval,
        "curated_seed": {"records": len(seed), "invalid": bad},
        "note": "prompts.chat rows are prompt-only; none are SFT-ready. SFT data comes only from curated_sft_seed.jsonl.",
    }
    (out / "pool_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
