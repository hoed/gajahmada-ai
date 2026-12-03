#!/usr/bin/env python3
"""
GajahMada AI — Standalone BumbleCore Native Inference Node Launcher.

Example:
  GAJAHMADA_INFERENCE_KEY="gm-infer-secret-key-min-16-chars" \
  GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR="./models/bumblecore-300m-export" \
  python3 scripts/run_bumblecore_inference_server.py --host 0.0.0.0 --port 8090
"""
from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import uvicorn
from gajahmada_ai.inference_server.app import InferenceServiceConfig, create_inference_app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run GajahMada BumbleCore Native Inference API Server.")
    parser.add_argument("--host", default=os.environ.get("GAJAHMADA_INFERENCE_HOST", "0.0.0.0"))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT") or os.environ.get("GAJAHMADA_INFERENCE_PORT", "8090")),
    )
    parser.add_argument("--checkpoint-dir", default=None, help="Override GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR.")
    parser.add_argument("--hf-model-repo", default=None, help="Override GAJAHMADA_HF_MODEL_REPO (e.g. Hoedhud/GNNM_bumblecore_12m).")
    parser.add_argument("--device", default=None, help="auto | cpu | cuda")
    parser.add_argument("--precision", default=None, help="auto | fp32 | bf16 | fp16")
    args = parser.parse_args(argv)

    cfg = InferenceServiceConfig.from_env()
    if args.checkpoint_dir:
        cfg.checkpoint_dir = args.checkpoint_dir
    if args.hf_model_repo:
        cfg.hf_model_repo = args.hf_model_repo
    if args.device:
        cfg.device = args.device
    if args.precision:
        cfg.precision = args.precision

    app = create_inference_app(config=cfg)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
