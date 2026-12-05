#!/usr/bin/env python3
"""
GajahMada AI — Federated Contribution CLI (`scripts/contribute_checkpoint.py`).

Allows any contributor who downloaded and continued training `Hoedhud/GNNM_bumblecore_300m`
to validate their local checkpoint and submit it to the Federated Contribution Protocol server.

Usage:
  python3 scripts/contribute_checkpoint.py \
    --checkpoint-dir ./models/bumblecore-300m/sft \
    --hf-token hf_xxx \
    --contribution-server http://localhost:8000 \
    --node-key ./node_key.pem
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from typing import Any, Dict, Optional

import httpx

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from gajahmada_ai.gnnm.contribution.verifier import (
    ContributionVerifier,
    EXPECTED_300M_PARAMS,
    _count_unique_params_from_shapes,
    _find_weight_file,
    _read_safetensors_shapes,
    _sha256_file,
)
from gajahmada_ai.security.crypto import NodeIdentity

logger = logging.getLogger("gajahmada.contribute")


def validate_checkpoint_local(checkpoint_dir: str) -> Dict[str, Any]:
    """
    Validate a local BumbleCore-300M training checkpoint before uploading:
      - Checks `model.safetensors` or `model.pt` and `checkpoint.json`
      - Reads `global_step`, `val_loss`, `tokens_processed`
      - Computes SHA-256 of the model weight file
      - Verifies safetensors parity & parameter count == 303,350,784
    """
    abs_dir = os.path.abspath(checkpoint_dir)
    if not os.path.isdir(abs_dir):
        raise FileNotFoundError(f"Checkpoint directory not found: {abs_dir}")

    weight_path = _find_weight_file(abs_dir)
    if not weight_path:
        raise FileNotFoundError(f"Missing model.safetensors or model.pt in {abs_dir}")

    ckpt_json_path = os.path.join(abs_dir, "checkpoint.json")
    if not os.path.isfile(ckpt_json_path):
        raise FileNotFoundError(f"Missing checkpoint.json in {abs_dir}")

    with open(ckpt_json_path, "r", encoding="utf-8") as f:
        ckpt_meta = json.load(f)

    for req_key in ("global_step", "val_loss", "tokens_processed"):
        if req_key not in ckpt_meta:
            raise ValueError(f"checkpoint.json is missing required field '{req_key}'.")

    global_step = int(ckpt_meta["global_step"])
    val_loss = float(ckpt_meta["val_loss"])
    tokens_processed = int(ckpt_meta["tokens_processed"])

    sha256_model = _sha256_file(weight_path)
    verifier = ContributionVerifier()
    param_check = verifier.verify_parameter_count(abs_dir)
    if not param_check.get("passed"):
        raise ValueError(param_check.get("reason") or "Parameter count verification failed.")

    parity_ok = True
    if weight_path.endswith(".safetensors"):
        parity = verifier.verify_safetensors_parity(abs_dir)
        parity_ok = bool(parity.get("passed"))
        if not parity_ok:
            raise ValueError(parity.get("reason") or "Safetensors parity check failed.")
        shapes = _read_safetensors_shapes(weight_path)
        param_count = _count_unique_params_from_shapes(shapes)
    else:
        param_count = int(param_check.get("actual_parameters") or EXPECTED_300M_PARAMS)

    training_config: Dict[str, Any] = ckpt_meta.get("training_config") or {}
    if not training_config:
        cfg_path = os.path.join(abs_dir, "config.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                training_config = json.load(f)

    return {
        "checkpoint_dir": abs_dir,
        "weight_file": weight_path,
        "global_step": global_step,
        "val_loss": val_loss,
        "tokens_processed": tokens_processed,
        "sha256_model": sha256_model,
        "parameter_count": param_count,
        "training_config": training_config,
        "parity_verified": parity_ok,
    }


def _build_signature_headers(node_key_path: Optional[str], sha256_model: str, global_step: int) -> Dict[str, str]:
    if not node_key_path:
        return {}
    identity = NodeIdentity(key_path=node_key_path)
    ts = str(time.time())
    payload = f"gajahmada-contribute-v1|{identity.node_id}|{sha256_model.lower()}|{global_step}|{ts}".encode("utf-8")
    sig = identity.sign_message(payload)
    return {
        "X-Node-Id": identity.node_id,
        "X-Signature": sig,
        "X-Timestamp": ts,
    }


def upload_contribution(
    metadata: Dict[str, Any],
    checkpoint_dir: str,
    server_url: str,
    hf_token: str,
    *,
    node_key_path: Optional[str] = None,
    contributor_username: Optional[str] = None,
    poll_interval: float = 2.0,
    poll_timeout: float = 180.0,
    http_client: Optional[httpx.Client] = None,
) -> Dict[str, Any]:
    """
    Register a validated checkpoint with `/api/v2/model/contribute`, upload the weight file
    to the returned URL, and poll `/api/v2/model/contribute/{id}/status` until resolved.
    """
    base = server_url.rstrip("/")
    weight_path = metadata.get("weight_file") or _find_weight_file(checkpoint_dir)
    if not weight_path or not os.path.isfile(weight_path):
        raise FileNotFoundError(f"Model weight file not found in {checkpoint_dir}")

    headers: Dict[str, str] = {"X-API-Key": hf_token}
    headers.update(_build_signature_headers(node_key_path, metadata["sha256_model"], int(metadata["global_step"])))

    body = {
        "global_step": int(metadata["global_step"]),
        "val_loss": float(metadata["val_loss"]),
        "tokens_processed": int(metadata["tokens_processed"]),
        "sha256_model": str(metadata["sha256_model"]),
        "parameter_count": int(metadata["parameter_count"]),
        "training_config": metadata.get("training_config") or {},
        "contributor_hf_username": contributor_username or metadata.get("contributor_hf_username") or "hf-contributor",
    }

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=120.0, follow_redirects=True)
    try:
        logger.info("Submitting contribution metadata to %s/api/v2/model/contribute ...", base)
        resp = client.post(f"{base}/api/v2/model/contribute", headers=headers, json=body)
        resp.raise_for_status()
        init_data = resp.json()
        cid = init_data["contribution_id"]
        upload_url = init_data["upload_url"]
        logger.info("Registered contribution_id=%s; uploading %s ...", cid, os.path.basename(weight_path))

        file_size = os.path.getsize(weight_path)

        def _file_chunks():
            sent = 0
            with open(weight_path, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    sent += len(chunk)
                    if file_size > 0 and (sent == file_size or sent % (32 * 1024 * 1024) < len(chunk)):
                        pct = (sent / file_size) * 100.0
                        logger.info("Upload progress: %.1f%% (%d / %d bytes)", pct, sent, file_size)
                    yield chunk

        up_resp = client.put(
            upload_url,
            headers={"X-API-Key": hf_token, "Content-Type": "application/octet-stream"},
            content=_file_chunks(),
        )
        up_resp.raise_for_status()
        logger.info("Upload complete; polling verification status for %s ...", cid)

        deadline = time.time() + max(1.0, float(poll_timeout))
        last_status: Dict[str, Any] = {"contribution_id": cid, "status": "PENDING"}
        while time.time() < deadline:
            st_resp = client.get(f"{base}/api/v2/model/contribute/{cid}/status")
            st_resp.raise_for_status()
            last_status = st_resp.json()
            cur = last_status.get("status")
            if cur in ("ACCEPTED", "REJECTED", "PUSHED_TO_HF", "PENDING_REVIEW"):
                return last_status
            time.sleep(max(0.05, float(poll_interval)))
        return last_status
    finally:
        if owns_client:
            client.close()


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="GajahMada AI — Contribute trained BumbleCore-300M checkpoint to Hugging Face"
    )
    parser.add_argument("--checkpoint-dir", required=True, help="Local trained checkpoint directory.")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""), help="Contributor Hugging Face write token.")
    parser.add_argument(
        "--contribution-server",
        default=os.environ.get("GAJAHMADA_CONTRIBUTION_SERVER", "http://localhost:8000"),
        help="Contribution server base URL (e.g. http://localhost:8000 or https://gajahmada.vercel.app).",
    )
    parser.add_argument("--node-key", default=None, help="Optional Ed25519 node_key.pem path for signature.")
    parser.add_argument("--contributor-username", default="hf-contributor", help="Contributor HF username.")
    parser.add_argument("--poll-interval", type=float, default=2.0, help="Status polling interval in seconds.")
    parser.add_argument("--poll-timeout", type=float, default=180.0, help="Max wait seconds for verification.")
    args = parser.parse_args(argv)

    if not args.hf_token:
        logger.error("Hugging Face write token is required (--hf-token or HF_TOKEN).")
        return 2

    meta = validate_checkpoint_local(args.checkpoint_dir)
    logger.info(
        "Local validation PASSED: params=%s step=%s val_loss=%.5f sha256=%s",
        f"{meta['parameter_count']:,}",
        meta["global_step"],
        meta["val_loss"],
        meta["sha256_model"][:16],
    )
    result = upload_contribution(
        meta,
        args.checkpoint_dir,
        args.contribution_server,
        args.hf_token,
        node_key_path=args.node_key,
        contributor_username=args.contributor_username,
        poll_interval=args.poll_interval,
        poll_timeout=args.poll_timeout,
    )
    logger.info("Final contribution status: %s", json.dumps(result, indent=2))
    return 0 if result.get("status") in ("ACCEPTED", "PUSHED_TO_HF", "PENDING_REVIEW") else 1


if __name__ == "__main__":
    raise SystemExit(main())
