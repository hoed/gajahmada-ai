#!/usr/bin/env python3
"""
Export 1,000-question GK Benchmark v1.1 & run REAL checkpoint evaluation (P3 + P4):
- Original Tiny-01 (`models/gnnm-01-tiny`)
- Tiny-01-GK-v1.0-20M (`models/gnnm-tiny-01-gk-v1.0`)
- Baseline BumbleCore-12M (`models/gnnm-01-12m`)
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gajahmada_ai.gnnm.shared_knowledge.benchmark_v1_1 import (
    evaluate_real_checkpoint,
    export_benchmark_v1_1_jsonl,
)


def main() -> int:
    b_meta = export_benchmark_v1_1_jsonl("./datasets/benchmarks/gnnm_gk_benchmark_v1_1.jsonl")
    print("BENCHMARK_V1_1_EXPORTED:", json.dumps(b_meta, indent=2), flush=True)

    results = {}
    for label, ckpt in [
        ("Original-Tiny-01", "./models/gnnm-01-tiny"),
        ("Tiny-01-GK-v1.0-20M", "./models/gnnm-tiny-01-gk-v1.0"),
        ("Baseline-BumbleCore-12M", "./models/gnnm-01-12m"),
    ]:
        if os.path.isfile(os.path.join(ckpt, "model.pt")):
            res = evaluate_real_checkpoint(
                model_label=label,
                checkpoint_dir=ckpt,
                generation_sample_per_suite=5,
                max_new_tokens=20,
            )
            results[label] = res
            print(f"\n=== {label} ===", flush=True)
            print(json.dumps({k: v for k, v in res.items() if k != "sample_outputs"}, indent=2), flush=True)

    os.makedirs("datasets/gnnm_general_knowledge/reports", exist_ok=True)
    out_path = "datasets/gnnm_general_knowledge/reports/real_checkpoint_eval_v1_1.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"benchmark": b_meta, "evaluations": results}, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full real evaluation report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
