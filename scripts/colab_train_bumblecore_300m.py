#!/usr/bin/env python3
"""Recovery-safe Colab launcher for GNNM-BumbleCore-300M.

Delegates model/data/training logic to the repository's canonical trainer and
uses its AtomicCheckpointManager + optimizer/RNG/stream-state recovery.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from typing import Any


def _assert_colab() -> None:
    in_colab = (
        "google.colab" in sys.modules
        or bool(os.environ.get("COLAB_GPU"))
        or bool(os.environ.get("COLAB_RELEASE_TAG"))
    )
    if not in_colab:
        raise RuntimeError("This launcher is intended to run inside Google Colab.")


def _repo_root() -> Path:
    root = Path(__file__).resolve().parents[1]
    if not (root / "gajahmada_ai").is_dir():
        raise RuntimeError(
            "Repository not found. Run this from /content/gajahmada-ai/scripts "
            "using the supplied Colab notebook."
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _load_trainer(root: Path) -> Any:
    trainer_path = root / "scripts" / "train_bumblecore_300m_local.py"

    # Patch stale metadata labels in memory without dirtying the git working tree.
    source = trainer_path.read_text(encoding="utf-8")
    source = source.replace('"dataset_mix_local_5cat":', '"dataset_mix_unified":')
    source = source.replace(
        "Continue pretraining BumbleCore-300M 5-category mix ",
        "Continue pretraining BumbleCore-300M unified governance-approved mixture ",
    )

    spec = importlib.util.spec_from_file_location("bumblecore_colab_canonical_trainer", trainer_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load canonical trainer: {trainer_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    compiled = compile(source, str(trainer_path), "exec")
    exec(compiled, module.__dict__)
    return module


def _require_drive(work_dir: str) -> Path:
    drive_root = Path("/content/drive/MyDrive").resolve()
    if not drive_root.exists():
        raise RuntimeError(
            "Google Drive belum ter-mount. Jalankan cell drive.mount('/content/drive') dahulu."
        )
    path = Path(work_dir).expanduser().resolve()
    if path != drive_root and drive_root not in path.parents:
        raise RuntimeError(f"work-dir harus berada di Google Drive: {drive_root}")
    path.mkdir(parents=True, exist_ok=True)
    probe = path / ".gajahmada_write_test"
    probe.write_text("ok", encoding="utf-8")
    probe.unlink()
    return path


def _ensure_token(required: bool) -> None:
    if os.environ.get("HF_TOKEN"):
        return
    try:
        from google.colab import userdata
        token = userdata.get("HF_TOKEN")
    except Exception:
        token = None
    if token:
        os.environ["HF_TOKEN"] = token
        return
    if required:
        raise RuntimeError(
            "HF_TOKEN tidak ditemukan. Tambahkan HF_TOKEN pada Colab > Secrets "
            "dan aktifkan akses notebook."
        )


def _extract_flag_value(argv: list[str], flag: str, default: str) -> str:
    for idx, arg in enumerate(argv):
        if arg == flag and idx + 1 < len(argv):
            return argv[idx + 1]
        if arg.startswith(f"{flag}="):
            return arg.split("=", 1)[1]
    return default


def _has_flag(argv: list[str], flag: str) -> bool:
    return any(arg == flag or arg.startswith(f"{flag}=") for arg in argv)


def main() -> int:
    _assert_colab()
    root = _repo_root()
    os.chdir(root)

    forwarded = list(sys.argv[1:])
    dry_run = _has_flag(forwarded, "--dry-run-check")

    work_dir = _extract_flag_value(
        forwarded,
        "--work-dir",
        "/content/drive/MyDrive/GajahMadaAI/BumbleCore300M",
    )
    if not dry_run:
        _require_drive(work_dir)

    no_push = _has_flag(forwarded, "--no-push")
    _ensure_token(required=(not dry_run and not no_push))

    # Defaults chosen for the Colab workflow. Explicit CLI values take priority.
    defaults = [
        ("--repo-id", "Hoedhud/GNNM_bumblecore_300m"),
        ("--target-tokens", "50000000"),
        ("--micro-batch-size", "2"),
        ("--grad-accum", "16"),
        ("--seq-len", "2048"),
        ("--lr", "2.0e-4"),
        ("--min-lr", "3.0e-5"),
        ("--warmup-steps", "40"),
        ("--val-seqs", "48"),
        # Trainer checkpoint cadence. The wrapper only uploads every 20 steps.
        ("--push-every-steps", "10"),
        ("--log-every-steps", "10"),
        ("--work-dir", work_dir),
    ]
    for flag, default in defaults:
        if not _has_flag(forwarded, flag):
            forwarded.extend([flag, default])
    if not _has_flag(forwarded, "--resume-local") and not _has_flag(forwarded, "--resume-dir"):
        forwarded.append("--resume-local")

    # The canonical trainer currently guards its local entrypoint as Windows-only.
    # This Colab-specific launcher bypasses only that host guard; all training,
    # dataset, governance, checkpoint and recovery code remains canonical.
    trainer = _load_trainer(root)
    if hasattr(trainer, "assert_windows_host"):
        trainer.assert_windows_host = lambda: None

    original_resolver = trainer.resolve_checkpoint_source

    def resolve_checkpoint_source(args):
        from gajahmada_ai.gnnm.recovery import AtomicCheckpointManager

        explicit = getattr(args, "resume_dir", None)
        candidates = [Path(explicit)] if explicit else []
        if getattr(args, "resume_local", False):
            candidates.append(Path(args.work_dir) / "checkpoint_latest")

        for candidate in candidates:
            if not candidate.exists():
                continue
            # Ignore empty directory if a previous session crashed before first checkpoint
            if candidate.is_dir() and not any(candidate.iterdir()):
                continue
            manager = AtomicCheckpointManager(str(candidate), keep_last_n=3)
            try:
                resolved = manager.resolve_recoverable_checkpoint(allow_fallback=True)
            except Exception as exc:
                raise RuntimeError(
                    f"Checkpoint recovery failed at {candidate}; refusing silent weights-only fallback: {exc}"
                ) from exc
            manifest = resolved.get("manifest") or {}
            resolved_dir = Path(resolved["resolved_dir"])
            required = [
                resolved_dir / "model.pt",
                resolved_dir / "config.json",
                resolved_dir / "tokenizer.json",
                resolved_dir / "trainer_state.pt",
                resolved_dir / "stream_state.json",
            ]
            if not manifest.get("exact_resumable") or not all(p.is_file() for p in required):
                raise RuntimeError(
                    f"Checkpoint at {resolved_dir} is not fully resumable. "
                    "No automatic fallback to inference-only weights was made."
                )
            print(
                f"[RECOVERY] Using verified full checkpoint: {resolved_dir} "
                f"(global_step={manifest.get('global_step')}, "
                f"fallback_snapshot={resolved.get('used_fallback_snapshot')})",
                flush=True,
            )
            return str(resolved_dir)

        # No persistent trainer checkpoint yet: start from the HF baseline.
        args.resume_local = False
        return original_resolver(args)

    trainer.resolve_checkpoint_source = resolve_checkpoint_source

    # The canonical trainer invokes export_checkpoint every N steps. It writes
    # the full atomic recovery checkpoint each time. This wrapper suppresses HF
    # upload on odd intervals, publishing the inference artifact every 20 steps.
    original_export = trainer.export_checkpoint

    sys.argv = [str(root / "scripts" / "train_bumblecore_300m_local.py"), *forwarded]
    args = trainer.parse_args()
    upload_every = int(os.environ.get("BUMBLECORE_UPLOAD_EVERY_STEPS", "20"))
    if upload_every < 1:
        raise ValueError("BUMBLECORE_UPLOAD_EVERY_STEPS must be >= 1.")
    tokens_per_step = args.micro_batch_size * args.grad_accum * args.seq_len
    session_steps_target = (
        max(1, (args.target_tokens + tokens_per_step - 1) // tokens_per_step)
        if getattr(args, "until_total_tokens", None) is None
        else None
    )

    def export_with_upload_policy(*pos_args, **kwargs):
        session_step = int(kwargs.get("session_steps", 0))
        until_total = getattr(args, "until_total_tokens", None)
        if until_total is not None:
            is_final = int(kwargs.get("total_tokens_processed", 0)) >= int(until_total)
        else:
            is_final = session_step >= int(session_steps_target or 1)
        should_upload = bool(getattr(args, "push", False)) and (
            session_step % upload_every == 0 or is_final
        )
        kwargs["push"] = should_upload
        if should_upload:
            print(
                f"[HUB POLICY] Uploading inference artifact at session step {session_step}.",
                flush=True,
            )
        else:
            print(
                f"[HUB POLICY] Recovery checkpoint only at session step {session_step}; "
                f"next HF upload every {upload_every} steps.",
                flush=True,
            )
        return original_export(*pos_args, **kwargs)

    trainer.export_checkpoint = export_with_upload_policy

    print("\n========== BUMBLECORE 300M / COLAB ==========")
    print(f"Repository : {root}")
    print(f"Work dir   : {work_dir}")
    print("Recovery   : Google Drive / checkpoint_latest")
    print(f"Checkpoint : every {args.push_every_steps} steps")
    print(f"HF upload  : every {upload_every} steps")
    print("Resume     : full checkpoint preferred; no silent weights-only fallback")
    print("=============================================\n", flush=True)

    return int(trainer.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
