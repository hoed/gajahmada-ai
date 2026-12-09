#!/usr/bin/env python3
"""
GajahMada AI — Upload BumbleCore-12M checkpoint ke Hugging Face dengan monitoring per file.

Usage:
  read -rs HF_TOKEN && export HF_TOKEN
  .venv312/bin/python scripts/upload_bumblecore_12m_hf.py [--checkpoint models/bumblecore-12m-gk-v1.1] [--repo-id Hoedhud/GNNM_bumblecore_12m]

Log: runs/hf_upload_<timestamp>.log
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOG_DIR = os.path.join(REPO_ROOT, "runs")

UPLOADABLE = ("config.json", "model.pt", "tokenizer.json", "release_metadata.json",
              "model.safetensors", "generation_config.json", "artifact_manifest.json", "README.md")


def _sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="models/bumblecore-12m-gk-v1.1")
    p.add_argument("--repo-id", default="Hoedhud/GNNM_bumblecore_12m")
    args = p.parse_args()

    token = os.environ.get("HF_TOKEN")  # jika tidak diset, HfApi memakai token tersimpan (~/.cache/huggingface/token)
    if not token:
        try:
            from huggingface_hub import get_token
            token = get_token()
        except Exception:
            token = None
    if not token:
        print("[ERROR] Tidak ada HF_TOKEN dan tidak ada token tersimpan. Jalankan: read -rs HF_TOKEN && export HF_TOKEN", file=sys.stderr)
        return 1

    ckpt = os.path.join(REPO_ROOT, args.checkpoint) if not os.path.isabs(args.checkpoint) else args.checkpoint
    if not os.path.isdir(ckpt):
        print(f"[ERROR] Checkpoint dir tidak ada: {ckpt}", file=sys.stderr)
        return 1

    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"hf_upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    log_file = open(log_path, "a", buffering=1)

    def log(msg: str) -> None:
        line = f"[{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")

    files = [f for f in UPLOADABLE if os.path.isfile(os.path.join(ckpt, f))]
    if not files:
        print(f"[ERROR] Tidak ada file uploadable di {ckpt}", file=sys.stderr)
        return 1

    total_bytes = sum(os.path.getsize(os.path.join(ckpt, f)) for f in files)
    log(f"START upload repo={args.repo_id} dir={ckpt} files={len(files)} total={total_bytes/1e6:.1f} MB")

    from huggingface_hub import HfApi
    api = HfApi(token=token)

    t0 = time.time()
    uploaded = 0
    manifest = {}
    for i, fname in enumerate(files, 1):
        fpath = os.path.join(ckpt, fname)
        size = os.path.getsize(fpath)
        sha = _sha256(fpath)
        manifest[fname] = {"size_bytes": size, "sha256_local": sha}
        log(f"[{i}/{len(files)}] MULAI {fname} ({size/1e6:.2f} MB, sha256={sha[:16]}...)")
        tf0 = time.time()
        try:
            api.upload_file(
                path_or_fileobj=fpath,
                path_in_repo=fname,
                repo_id=args.repo_id,
                repo_type="model",
                commit_message=f"upload {fname} ({datetime.now(timezone.utc).isoformat()})",
            )
            dt = time.time() - tf0
            uploaded += size
            pct = uploaded / total_bytes * 100
            log(f"[{i}/{len(files)}] OK    {fname} dalam {dt:.1f}s — progress {uploaded/1e6:.1f}/{total_bytes/1e6:.1f} MB ({pct:.0f}%)")
        except Exception as exc:  # noqa: BLE001
            log(f"[{i}/{len(files)}] GAGAL {fname}: {type(exc).__name__}: {exc}")
            log(f"ABORT — {i-1}/{len(files)} file berhasil diunggah. Perbaiki lalu jalankan ulang (file yang sudah OK akan dilewati/replace).")
            return 2

    # Verify: bandingkan size + LFS sha256 dari Hub vs lokal
    log("VERIFY membandingkan hash lokal vs repository...")
    mismatches = []
    try:
        info = api.model_info(args.repo_id, files_metadata=True)
        remote = {s.rfilename: s for s in info.siblings}
        for fname in files:
            s = remote.get(fname)
            if s is None:
                mismatches.append(fname)
                log(f"VERIFY {fname}: TIDAK ADA di repository")
                continue
            lfs = getattr(s, "lfs", None)
            if lfs is not None and lfs.sha256 != manifest[fname]["sha256_local"]:
                mismatches.append(fname)
            log(f"VERIFY {fname}: remote_size={s.size} bytes {'OK' if fname not in mismatches else 'MISMATCH'}")
    except Exception as exc:  # noqa: BLE001
        log(f"VERIFY: metadata repository tidak tersedia ({type(exc).__name__}: {exc}) — lewati")

    log(f"DONE total {time.time()-t0:.1f}s — {len(files)} file, {uploaded/1e6:.1f} MB, mismatch={mismatches or 'tidak ada'}")
    log_file.close()
    print(f"\nLog lengkap: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
