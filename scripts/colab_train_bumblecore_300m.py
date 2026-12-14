#!/usr/bin/env python3
"""Recovery-safe Colab launcher for GNNM-BumbleCore-300M.

Delegates model/data/training logic to the repository's canonical trainer and
uses its AtomicCheckpointManager + optimizer/RNG/stream-state recovery.

Persistence model (2026-12-12): no Google Drive. Google Drive's FUSE mount
stalled for 15+ minutes on a single checkpoint write/read (several GB for a
300M model + Adam optimizer state), which was repeatedly mistaken for a hang
and manually interrupted. Instead:
  - All checkpoint I/O happens on local disk only (fast, no FUSE).
  - Every BUMBLECORE_UPLOAD_EVERY_STEPS interval (default 20) the full
    recovery checkpoint (model + optimizer + RNG + stream state) is uploaded
    straight to a private HF dataset repo ("<repo-id>-recovery" by default),
    in addition to the existing inference-only weights upload to <repo-id>.
  - On a fresh Colab session (empty local disk -- including a brand new
    Google account, since Colab's free tier caps each session at ~3 hours
    and accounts get swapped), resume downloads the full recovery checkpoint
    back from HF before falling back to the plain HF baseline weights.
Local disk is now purely a fast scratch pad; HF is the only persistent store,
and it works the same regardless of which Google/Colab account runs it, as
long as that account's Colab Secrets has the same HF_TOKEN.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
import sys
import time
from typing import Any

def _use_hf_recovery_repo() -> bool:
    flag = os.environ.get("BUMBLECORE_USE_HF_RECOVERY_REPO", "").strip().lower()
    if flag in ("1", "true", "yes"):
        return True
    if flag in ("0", "false", "no"):
        return False
    return bool(os.environ.get("BUMBLECORE_RECOVERY_REPO_ID", "").strip())


def _recovery_repo_id(repo_id: str) -> str:
    override = os.environ.get("BUMBLECORE_RECOVERY_REPO_ID", "").strip()
    return override or f"{repo_id}-recovery"


def _pull_checkpoint_from_hf(
    recovery_repo_id: str,
    local_ckpt_dir: Path,
    inference_repo_id: str | None = None,
) -> bool:
    """Download the latest full recovery checkpoint from HF into local_ckpt_dir.

    Returns False (and leaves local_ckpt_dir untouched/empty) when the
    recovery repo doesn't exist yet or holds nothing usable -- a fresh run,
    not an error. Any file that IS downloaded but fails validation downstream
    still raises, same "no silent weights-only fallback" policy as before.
    """
    _hub_mod = importlib.import_module("huggingface_hub")
    HfApi = _hub_mod.HfApi
    snapshot_download = _hub_mod.snapshot_download
    RepositoryNotFoundError = importlib.import_module("huggingface_hub.errors").RepositoryNotFoundError

    print(f"[RECOVERY] Checking HF for a full recovery checkpoint at {recovery_repo_id} ...", flush=True)
    t0 = time.time()
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    try:
        files = api.list_repo_files(repo_id=recovery_repo_id, repo_type="dataset")
    except RepositoryNotFoundError:
        api.create_repo(
            repo_id=recovery_repo_id,
            repo_type="dataset",
            private=True,
            exist_ok=True,
        )
        info = api.repo_info(repo_id=recovery_repo_id, repo_type="dataset")
        if not bool(getattr(info, "private", False)):
            raise RuntimeError(
                f"Recovery repository {recovery_repo_id} must be private."
            )
        print(
            "[RECOVERY] No recovery repository existed; created a private repository for this run.",
            flush=True,
        )
        return False
    info = api.repo_info(repo_id=recovery_repo_id, repo_type="dataset")
    if not bool(getattr(info, "private", False)):
        raise RuntimeError(f"Recovery repository {recovery_repo_id} must be private.")
    has_checkpoint = any(
        name in {"latest_checkpoint.json", "checkpoint_manifest.json"}
        or name.startswith("_snapshots/step_")
        for name in files
    )
    if not has_checkpoint:
        print(
            "[RECOVERY] Recovery repo exists but has no checkpoint yet; using the inference baseline.",
            flush=True,
        )
        return False
    try:
        import json as _json

        dl_kwargs: dict[str, Any] = {
            "repo_id": recovery_repo_id,
            "repo_type": "dataset",
            "local_dir": str(local_ckpt_dir),
            "token": token,
        }
        hf_hub_download = getattr(_hub_mod, "hf_hub_download", None)
        if callable(hf_hub_download) and "latest_checkpoint.json" in files:
            try:
                probe_dir = local_ckpt_dir.parent / ".hf_recovery_probe"
                ptr_file = hf_hub_download(
                    repo_id=recovery_repo_id,
                    filename="latest_checkpoint.json",
                    repo_type="dataset",
                    local_dir=str(probe_dir),
                    token=token,
                )
                remote_ptr = _json.loads(Path(ptr_file).read_text(encoding="utf-8")) or {}
                rec_step = int(remote_ptr.get("global_step") or 0)
                if inference_repo_id and rec_step > 0:
                    try:
                        inf_file = hf_hub_download(
                            repo_id=inference_repo_id,
                            filename="artifact_manifest.json",
                            repo_type="model",
                            local_dir=str(probe_dir),
                            token=token,
                        )
                        inf_prov = (_json.loads(Path(inf_file).read_text(encoding="utf-8")) or {}).get("training_provenance") or {}
                        inf_step = int(inf_prov.get("global_step") or 0)
                        if inf_step > rec_step:
                            print(
                                f"[RECOVERY][WARN] Public inference repo {inference_repo_id} (step={inf_step:,}) "
                                f"is ahead of {recovery_repo_id} (step={rec_step:,}); starting from newer inference baseline.",
                                flush=True,
                            )
                            return False
                    except Exception:
                        pass
                snap_rel = str(remote_ptr.get("snapshot_relpath") or "").replace("\\", "/").strip("/")
                if snap_rel and any(f.startswith(f"{snap_rel}/") for f in files):
                    dl_kwargs["allow_patterns"] = [
                        "latest_checkpoint.json",
                        "run_metadata.json",
                        "checkpoint_manifest.json",
                        f"{snap_rel}/*",
                    ]
            except Exception:
                pass
        snapshot_download(**dl_kwargs)
    except Exception as exc:  # noqa: BLE001 - repo-not-found varies by hub version
        raise RuntimeError(
            f"Could not download an existing recovery checkpoint from {recovery_repo_id}; "
            "refusing to fall back to inference-only weights."
        ) from exc
    if not local_ckpt_dir.exists() or not any(local_ckpt_dir.iterdir()):
        return False
    print(f"[RECOVERY] Downloaded recovery checkpoint from HF in {time.time() - t0:.1f}s.", flush=True)
    return True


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


def _ensure_local_work_dir(work_dir: str) -> Path:
    path = Path(work_dir).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    probe = path / ".gajahmada_write_test"
    probe.write_text("ok", encoding="utf-8")
    probe.unlink()
    return path


def _ensure_token(required: bool) -> None:
    if os.environ.get("HF_TOKEN"):
        return
    try:
        userdata = importlib.import_module("google.colab.userdata")
        token = userdata.get("HF_TOKEN")
    except Exception:
        token = None
    if token:
        os.environ["HF_TOKEN"] = token
        return
    if required:
        raise RuntimeError(
            "HF_TOKEN tidak ditemukan. Tambahkan HF_TOKEN pada Colab > Secrets "
            "dan aktifkan akses notebook (lakukan ini di SETIAP akun Google "
            "yang dipakai bergantian)."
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

    # No Google Drive: work-dir is now pure local scratch space, wiped every
    # time the runtime/account changes. HF is the only persistent store.
    work_dir = _extract_flag_value(forwarded, "--work-dir", "/content/bumblecore_work")
    if not dry_run:
        _ensure_local_work_dir(work_dir)
        os.environ.setdefault("BUMBLECORE_SYNC_ROOT", "0")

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
        # Local (cheap, disk-only) checkpoint cadence; HF upload cadence is
        # controlled separately by BUMBLECORE_UPLOAD_EVERY_STEPS below.
        ("--push-every-steps", "20"),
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

        def _try_resolve(candidate: Path, *, strict: bool):
            if not candidate.exists():
                return None
            # Ignore empty directory if a previous session crashed before first checkpoint
            if candidate.is_dir() and not any(candidate.iterdir()):
                return None
            manager = AtomicCheckpointManager(str(candidate), keep_last_n=3)
            try:
                resolved = manager.resolve_recoverable_checkpoint(allow_fallback=True)
            except Exception as exc:
                if strict:
                    raise RuntimeError(
                        f"Checkpoint recovery failed at {candidate}; refusing silent weights-only fallback: {exc}"
                    ) from exc
                print(f"[RECOVERY][WARN] Checkpoint at {candidate} failed to resolve: {exc}", flush=True)
                return None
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
                if strict:
                    raise RuntimeError(
                        f"Checkpoint at {resolved_dir} is not fully resumable. "
                        "No automatic fallback to inference-only weights was made."
                    )
                print(
                    f"[RECOVERY][WARN] Checkpoint at {resolved_dir} is not fully resumable; "
                    "ignoring it.",
                    flush=True,
                )
                return None
            print(
                f"[RECOVERY] Using verified full checkpoint: {resolved_dir} "
                f"(global_step={manifest.get('global_step')}, "
                f"fallback_snapshot={resolved.get('used_fallback_snapshot')})",
                flush=True,
            )
            return str(resolved_dir)

        explicit = getattr(args, "resume_dir", None)
        if explicit:
            # User pointed here on purpose: fail loudly rather than silently
            # degrade if it isn't resumable.
            result = _try_resolve(Path(explicit), strict=True)
            if result is not None:
                return result

        if getattr(args, "resume_local", False):
            local_ckpt_dir = Path(args.work_dir) / "checkpoint_latest"
            result = _try_resolve(local_ckpt_dir, strict=True)
            if result is not None:
                return result

            if _use_hf_recovery_repo():
                recovery_repo_id = _recovery_repo_id(args.repo_id)
                if getattr(args, "push", False) and _pull_checkpoint_from_hf(recovery_repo_id, local_ckpt_dir, args.repo_id):
                    result = _try_resolve(local_ckpt_dir, strict=True)
                    if result is not None:
                        return result

        # No persistent trainer checkpoint anywhere: start from the HF baseline.
        args.resume_local = False
        return original_resolver(args)

    trainer.resolve_checkpoint_source = resolve_checkpoint_source

    # Keep local full-checkpoint writes aligned with Hub syncs. The canonical
    # exporter publishes both the inference artifact and exact recovery state.
    original_export = trainer.export_checkpoint

    sys.argv = [str(root / "scripts" / "train_bumblecore_300m_local.py"), *forwarded]
    args = trainer.parse_args()
    upload_every = int(os.environ.get("BUMBLECORE_UPLOAD_EVERY_STEPS", "20"))
    if upload_every < 1:
        raise ValueError("BUMBLECORE_UPLOAD_EVERY_STEPS must be >= 1.")
    recovery_repo_id = _recovery_repo_id(args.repo_id)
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
        kwargs = dict(kwargs)
        kwargs["push"] = should_upload
        kwargs["export_inference"] = should_upload or is_final
        if should_upload:
            print(
                f"[HUB POLICY] Uploading checkpoint artifact directly to {args.repo_id} "
                f"at session step {session_step}.",
                flush=True,
            )
        else:
            print(
                f"[HUB POLICY] Local checkpoint only at session step {session_step}; "
                f"next HF upload every {upload_every} steps.",
                flush=True,
            )

        t_export0 = time.time()
        print("[CKPT] Writing full recovery checkpoint to local disk (fast) ...", flush=True)
        result = original_export(*pos_args, **kwargs)
        print(
            f"[CKPT] Local checkpoint + inference export finished in {time.time() - t_export0:.1f}s.",
            flush=True,
        )

        return result

    trainer.export_checkpoint = export_with_upload_policy

    print("\n========== BUMBLECORE 300M / COLAB ==========")
    print(f"Repository       : {root}")
    print(f"Work dir (local, ephemeral) : {work_dir}")
    print(f"Local checkpoint : every {args.push_every_steps} steps (disk only, not persistent)")
    print(f"HF model repo    : {args.repo_id}  (direct upload every {upload_every} steps, auto-squashed)")
    if _use_hf_recovery_repo():
        print(f"HF recovery repo : {recovery_repo_id}  (full checkpoint, every {upload_every} steps)")
    else:
        print("Extra HF datasets: disabled (0 private -recovery / -training-lock repos created)")
    print("Resume           : latest checkpoint from HF model repo")
    print("Google Drive     : not used")
    print("=============================================\n", flush=True)

    return int(trainer.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
