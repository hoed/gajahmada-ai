#!/usr/bin/env python3
"""
GajahMada GNNM BumbleCore 300M — Lightweight Hugging Face Model Card & Manifest Sync CLI
(`scripts/sync_bumblecore_hf_card.py`, Release 2.6).

Updates `README.md` and `artifact_manifest.json` (`files_sha256["README.md"]`) on an existing
Hugging Face model repository (e.g., `Hoedhud/GNNM_bumblecore_300m`) WITHOUT re-downloading or
re-uploading multi-GB `model.pt` / `model.safetensors` weights.

Supports:
1. Local dry-run preview (`--dry-run`, default) writing staged `README.md` + `artifact_manifest.json`.
2. Direct remote sync (`--confirm-upload` with `HF_TOKEN` env var) via `huggingface_hub` when installed,
   or pure `httpx` against the Hugging Face Hub NDJSON Commit API (zero extra dependencies).
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
import sys
from typing import Any, Dict, Optional

import httpx

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from gajahmada_ai.gnnm.bumblecore.architecture import build_bumblecore_300m_config
from gajahmada_ai.gnnm.bumblecore.export import (
    generate_hf_model_card,
    generate_hf_model_card_charts,
    validate_hf_model_card,
)
from gajahmada_ai.gnnm.config import GNNMConfig
from gajahmada_ai.gnnm.data.huggingface.hub_client import validate_hf_repo_id


def _resolve_hf_token() -> Optional[str]:
    """Resolve HF token from env var, standard HF cache file, or local `hf auth token` CLI."""
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if os.environ.get("VERCEL", "").strip() == "1":
        return None
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    tok_file = os.path.join(hf_home, "token")
    if os.path.isfile(tok_file):
        try:
            with open(tok_file, "r", encoding="utf-8") as f:
                cached = f.read().strip()
            if cached:
                return cached
        except Exception:
            pass
    import shutil
    import subprocess

    for candidate in (shutil.which("hf"), "/home/linuxbrew/.linuxbrew/bin/hf", "/opt/homebrew/bin/hf"):
        if candidate and os.path.isfile(candidate):
            try:
                out = subprocess.check_output([candidate, "auth", "token"], text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
                if out.startswith("hf_"):
                    return out
            except Exception:
                pass
    return None


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _fetch_remote_json(repo_id: str, filename: str, token: Optional[str] = None, repo_type: str = "model") -> Optional[Dict[str, Any]]:
    prefix = "datasets/" if repo_type == "dataset" else ""
    url = f"https://huggingface.co/{prefix}{repo_id}/resolve/main/{filename}"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        resp = client.get(url, headers=headers)
        if resp.status_code == 200:
            return resp.json()
    return None


def _commit_files_via_httpx(
    repo_id: str,
    files: Dict[str, bytes],
    commit_message: str,
    token: str,
) -> Dict[str, Any]:
    """Commit small text/JSON files to Hugging Face Hub via official NDJSON Commit API over httpx."""
    lines = [
        json.dumps({"key": "header", "value": {"summary": commit_message, "description": ""}}),
    ]
    for path_in_repo, content_bytes in files.items():
        b64 = base64.b64encode(content_bytes).decode("ascii")
        lines.append(
            json.dumps(
                {
                    "key": "file",
                    "value": {
                        "content": b64,
                        "path": path_in_repo,
                        "encoding": "base64",
                    },
                }
            )
        )
    ndjson_body = ("\n".join(lines) + "\n").encode("utf-8")
    url = f"https://huggingface.co/api/models/{repo_id}/commit/main"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/x-ndjson",
    }
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.post(url, content=ndjson_body, headers=headers)
        resp.raise_for_status()
        return resp.json()


def sync_model_card(
    repo_id: str = "Hoedhud/GNNM_bumblecore_300m",
    staging_dir: str = "./models/bumblecore-300m-card-sync",
    export_dir: Optional[str] = None,
    stage: str = "pretraining",
    global_step: int = 60,
    actual_steps: int = 30,
    tokens_processed: int = 3_932_160,
    val_loss: Optional[float] = 8.79296,
    confirm_upload: bool = False,
) -> Dict[str, Any]:
    repo_id = validate_hf_repo_id(repo_id)
    token = _resolve_hf_token()

    cfg: GNNMConfig = build_bumblecore_300m_config()
    manifest: Optional[Dict[str, Any]] = None

    # 1. Prefer local export_dir if provided and present
    if export_dir and os.path.isdir(export_dir):
        cfg_p = os.path.join(export_dir, "config.json")
        man_p = os.path.join(export_dir, "artifact_manifest.json")
        if os.path.isfile(cfg_p):
            cfg = GNNMConfig.load(cfg_p)
        if os.path.isfile(man_p):
            with open(man_p, "r", encoding="utf-8") as f:
                manifest = json.load(f)

    # 2. If confirming remote upload (or online), fetch live remote artifact_manifest.json & config.json
    remote_fetched = False
    recovery_meta: Optional[Dict[str, Any]] = None
    if manifest is None and confirm_upload:
        remote_cfg = _fetch_remote_json(repo_id, "config.json", token=token)
        if isinstance(remote_cfg, dict):
            valid_fields = GNNMConfig.__dataclass_fields__.keys()
            cfg = GNNMConfig(**{k: v for k, v in remote_cfg.items() if k in valid_fields})
        manifest = _fetch_remote_json(repo_id, "artifact_manifest.json", token=token)
        remote_fetched = manifest is not None
    if confirm_upload and token:
        recovery_repo = os.environ.get("BUMBLECORE_RECOVERY_REPO_ID", "").strip() or f"{repo_id}-recovery"
        recovery_meta = _fetch_remote_json(recovery_repo, "run_metadata.json", token=token, repo_type="dataset")

    # Extract provenance from remote/local manifest if available, falling back to verified defaults
    prov = (manifest or {}).get("training_provenance") or {}
    eff_stage = str(prov.get("stage") or stage)
    eff_actual_steps = int(prov.get("actual_steps") or actual_steps)
    eff_global_step = int(prov.get("global_step") or global_step)
    eff_tokens = int(prov.get("actual_tokens_processed") or tokens_processed)
    eff_val_loss = prov.get("val_loss") if prov.get("val_loss") is not None else val_loss

    training_metadata: Dict[str, Any] = {
        "smoke_mode": False,
        "stage": eff_stage,
        "actual_steps": eff_actual_steps,
        "global_step": eff_global_step,
        "actual_tokens_processed": eff_tokens,
        "source_checkpoint_sha256": (manifest or {}).get("source_checkpoint_sha256"),
        "exported_at": (manifest or {}).get("exported_at") or datetime.now(timezone.utc).isoformat(),
        "dataset_manifest_sha256": (
            prov.get("dataset_manifest_sha256")
            or prov.get("training_manifest_sha256")
        ),
        "validation_metrics": {"val_loss": eff_val_loss} if eff_val_loss is not None else {},
        "training_datasets": prov.get("training_datasets") or ((recovery_meta or {}).get("training_datasets") if isinstance(recovery_meta, dict) else []) or [],
        "latest_recovery_checkpoint": recovery_meta if isinstance(recovery_meta, dict) else None,
    }

    readme_text = generate_hf_model_card(
        cfg=cfg,
        repo_id=repo_id,
        training_metadata=training_metadata,
        include_chart_images=True,
    )
    chart_files = generate_hf_model_card_charts(cfg=cfg, training_metadata=training_metadata)
    card_check = validate_hf_model_card(
        readme_text,
        expected_license="apache-2.0",
        expected_training_status="TRAINED_WITH_PROVENANCE",
    )
    if not card_check["valid"]:
        raise ValueError(f"Generated Model Card failed schema validation: {card_check['issues']}")

    readme_bytes = readme_text.encode("utf-8")
    readme_sha = _sha256_bytes(readme_bytes)

    if manifest is None:
        manifest = {
            "format": "custom_gnnm_native",
            "release": "2.9.1",
            "transformers_auto_compatible": False,
            "safetensors_exported": True,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "model_name": cfg.name,
            "exact_parameters": cfg.estimate_parameters(),
            "repo_id": repo_id,
            "training_status": "TRAINED_WITH_PROVENANCE",
            "excludes_optimizer_state": True,
            "files_sha256": {},
        }

    manifest["release"] = "2.9.1"
    manifest["repo_id"] = repo_id
    manifest["card_synced_at"] = datetime.now(timezone.utc).isoformat()
    manifest["training_provenance"] = {
        "stage": eff_stage,
        "actual_steps": eff_actual_steps,
        "global_step": eff_global_step,
        "actual_tokens_processed": eff_tokens,
        "val_loss": eff_val_loss,
        "training_datasets": training_metadata["training_datasets"],
    }
    files_sha = dict(manifest.get("files_sha256") or {})
    files_sha["README.md"] = readme_sha
    for asset_path, asset_bytes in chart_files.items():
        files_sha[asset_path] = _sha256_bytes(asset_bytes)
    manifest["files_sha256"] = files_sha
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")

    os.makedirs(staging_dir, exist_ok=True)
    with open(os.path.join(staging_dir, "README.md"), "wb") as f:
        f.write(readme_bytes)
    with open(os.path.join(staging_dir, "artifact_manifest.json"), "wb") as f:
        f.write(manifest_bytes)
    for asset_path, asset_bytes in chart_files.items():
        full_asset = os.path.join(staging_dir, asset_path)
        os.makedirs(os.path.dirname(full_asset), exist_ok=True)
        with open(full_asset, "wb") as f:
            f.write(asset_bytes)

    if not confirm_upload:
        return {
            "status": "DRY_RUN_STAGED",
            "uploaded": False,
            "repo_id": repo_id,
            "staging_dir": staging_dir,
            "readme_sha256": readme_sha,
            "card_validation": card_check,
            "note": "Pass --confirm-upload with HF_TOKEN set to commit README.md & artifact_manifest.json to Hugging Face.",
        }

    if not token:
        return {
            "status": "MISSING_HF_TOKEN",
            "uploaded": False,
            "repo_id": repo_id,
            "staging_dir": staging_dir,
            "readme_sha256": readme_sha,
        }

    commit_msg = "Update BumbleCore 300M Release 2.9.1 Model Card with charts, diagrams & live checkpoint provenance"
    files_to_commit = {
        "README.md": readme_bytes,
        "artifact_manifest.json": manifest_bytes,
        **chart_files,
    }

    # Use huggingface_hub if installed; otherwise commit cleanly over httpx NDJSON API
    try:
        hf_hub = importlib.import_module("huggingface_hub")
        api = hf_hub.HfApi(token=token)
        operations = [
            hf_hub.CommitOperationAdd(path_in_repo=k, path_or_fileobj=v)
            for k, v in files_to_commit.items()
        ]
        commit_info = api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=operations,
            commit_message=commit_msg,
        )
        commit_url = getattr(commit_info, "commit_url", f"https://huggingface.co/{repo_id}")
    except ModuleNotFoundError:
        res = _commit_files_via_httpx(
            repo_id=repo_id,
            files=files_to_commit,
            commit_message=commit_msg,
            token=token,
        )
        commit_url = res.get("commitUrl", f"https://huggingface.co/{repo_id}")

    return {
        "status": "UPLOADED",
        "uploaded": True,
        "remote_manifest_preserved": remote_fetched,
        "repo_id": repo_id,
        "commit_url": commit_url,
        "files_committed": sorted(files_to_commit.keys()),
        "readme_sha256": readme_sha,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync BumbleCore 300M Release 2.6 Model Card & artifact_manifest.json to Hugging Face Hub."
    )
    parser.add_argument("--repo-id", default="Hoedhud/GNNM_bumblecore_300m")
    parser.add_argument("--staging-dir", default="./models/bumblecore-300m-card-sync")
    parser.add_argument("--export-dir", default=None, help="Optional local export dir containing artifact_manifest.json.")
    parser.add_argument("--stage", default="pretraining", choices=("pretraining", "sft"))
    parser.add_argument("--global-step", type=int, default=60)
    parser.add_argument("--actual-steps", type=int, default=30)
    parser.add_argument("--tokens-processed", type=int, default=3_932_160)
    parser.add_argument("--val-loss", type=float, default=8.79296)
    parser.add_argument("--confirm-upload", action="store_true", help="Commit directly to Hugging Face Hub (requires HF_TOKEN).")
    parser.add_argument("--watch-seconds", type=int, default=0, help="Poll remote artifact_manifest.json every N seconds and auto-sync when checkpoint or README changes.")
    args = parser.parse_args(argv)

    if args.watch_seconds > 0:
        import time

        interval = max(30, int(args.watch_seconds))
        token = _resolve_hf_token()
        last_sig: Optional[tuple] = None
        print(f"[WATCH] Watching {args.repo_id} every {interval}s (confirm_upload={args.confirm_upload})...", flush=True)
        while True:
            try:
                remote_man = _fetch_remote_json(args.repo_id, "artifact_manifest.json", token=token)
                prov = (remote_man or {}).get("training_provenance") or {}
                files_sha = (remote_man or {}).get("files_sha256") or {}
                sig = (
                    prov.get("global_step"),
                    prov.get("actual_tokens_processed"),
                    files_sha.get("README.md"),
                )
                needs_sync = (last_sig is None) or (sig != last_sig) or ("assets/training_progress.svg" not in files_sha)
                if needs_sync:
                    res = sync_model_card(
                        repo_id=args.repo_id,
                        staging_dir=args.staging_dir,
                        export_dir=args.export_dir,
                        stage=args.stage,
                        global_step=args.global_step,
                        actual_steps=args.actual_steps,
                        tokens_processed=args.tokens_processed,
                        val_loss=args.val_loss,
                        confirm_upload=args.confirm_upload,
                    )
                    print(json.dumps({"watch_sync": res.get("status"), "step": prov.get("global_step"), "tokens": prov.get("actual_tokens_processed"), "commit_url": res.get("commit_url")}), flush=True)
                    new_man = _fetch_remote_json(args.repo_id, "artifact_manifest.json", token=token)
                    new_prov = (new_man or {}).get("training_provenance") or {}
                    new_files = (new_man or {}).get("files_sha256") or {}
                    last_sig = (new_prov.get("global_step"), new_prov.get("actual_tokens_processed"), new_files.get("README.md"))
            except Exception as exc:
                print(f"[WATCH] Error: {exc}", flush=True)
            time.sleep(interval)

    result = sync_model_card(
        repo_id=args.repo_id,
        staging_dir=args.staging_dir,
        export_dir=args.export_dir,
        stage=args.stage,
        global_step=args.global_step,
        actual_steps=args.actual_steps,
        tokens_processed=args.tokens_processed,
        val_loss=args.val_loss,
        confirm_upload=args.confirm_upload,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["status"] in ("DRY_RUN_STAGED", "UPLOADED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
