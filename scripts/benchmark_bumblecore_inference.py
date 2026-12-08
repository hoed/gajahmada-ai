#!/usr/bin/env python3
"""
Actual Performance Benchmark for GNNM BumbleCore 300M Native Inference Adapter.

Measures:
- Startup & checkpoint verification time
- First-token latency & total generation latency
- Tokens per second
- CPU RAM & GPU VRAM usage
- Repeated inference stability
- Concurrent requests & queue behavior
- Long prompt handling
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gajahmada_ai.developer.bumblecore_adapter import BumbleCoreInferenceAdapter


def main() -> int:
    ckpt = ROOT / "models" / "bumblecore-300m-card-sync"
    if not (ckpt / "model.safetensors").exists():
        print(f"ERROR: BumbleCore 300M checkpoint not found at {ckpt}", file=sys.stderr)
        return 1

    strict = "--allow-manifest-drift" not in sys.argv
    out_toks = 8
    for arg in sys.argv[1:]:
        if arg.startswith("--max-tokens="):
            out_toks = max(2, int(arg.split("=", 1)[1]))
    adapter = BumbleCoreInferenceAdapter(
        checkpoint_dir=str(ckpt),
        max_concurrent=2,
        max_queue_size=8,
        strict_integrity=strict,
    )
    health = adapter.startup_load_local(str(ckpt))

    # 1. Repeated inference (2 runs)
    repeated = []
    for i in range(2):
        r = adapter.generate_chat(
            messages=[{"role": "user", "content": f"Jelaskan singkat apa itu kecerdasan buatan (tes {i+1})."}],
            max_tokens=out_toks,
            temperature=0.7,
            top_k=40,
            repetition_penalty=1.15,
        )
        repeated.append({
            "run": i + 1,
            "prompt_tokens": r.prompt_tokens,
            "completion_tokens": r.completion_tokens,
            "first_token_latency_ms": r.first_token_latency_ms,
            "latency_ms": r.latency_ms,
            "tokens_per_second": r.tokens_per_second,
            "metering_mode": r.metering_mode,
        })

    # 2. Long prompt handling (~300+ words)
    long_prompt = " ".join(["GajahMada AI adalah platform kecerdasan buatan berdaulat dari Nusantara."] * 35)
    r_long = adapter.generate_chat(
        messages=[{"role": "user", "content": long_prompt}],
        max_tokens=out_toks,
        temperature=0.5,
    )

    # 3. Concurrent requests (2 parallel workers)
    def _worker(idx: int):
        res = adapter.generate_chat(
            messages=[{"role": "user", "content": f"Sebutkan ibu kota Indonesia (worker {idx})."}],
            max_tokens=out_toks,
            temperature=0.7,
        )
        return {"worker": idx, "completion_tokens": res.completion_tokens, "latency_ms": res.latency_ms}

    with ThreadPoolExecutor(max_workers=2) as pool:
        concurrent_res = list(pool.map(_worker, [1, 2]))

    final_health = adapter.health_report()
    report = {
        "model_id": final_health["model_id"],
        "context_length": final_health["context_length"],
        "vocab_size": final_health["vocab_size"],
        "checkpoint_sha256_prefix": final_health["checkpoint_sha256_prefix"],
        "startup_time_ms": health["startup_time_ms"],
        "repeated_inference": repeated,
        "long_prompt": {
            "prompt_tokens": r_long.prompt_tokens,
            "completion_tokens": r_long.completion_tokens,
            "latency_ms": r_long.latency_ms,
            "tokens_per_second": r_long.tokens_per_second,
        },
        "concurrent_2_workers": concurrent_res,
        "resources": final_health["resources"],
    }
    print(json.dumps(report, indent=2))
    adapter.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
