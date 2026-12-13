"""A Hub-backed lease that prevents concurrent training runs from racing on one model repo."""
from __future__ import annotations

from datetime import datetime, timezone
import importlib
import json
import os
import socket
import threading
import time
import uuid
from typing import Any, Optional


class TrainingLeaseError(RuntimeError):
    """Raised when a shared Hugging Face training lease cannot be safely held."""


class HuggingFaceTrainingLease:
    def __init__(
        self,
        repo_id: str,
        token: str,
        *,
        lease_repo_id: Optional[str] = None,
        lease_seconds: int = 900,
        renew_interval: int = 60,
        api: Any = None,
    ):
        if not token:
            raise TrainingLeaseError("A Hugging Face write token is required to coordinate training.")
        if lease_seconds < 3 * renew_interval:
            raise ValueError("lease_seconds must be at least three times renew_interval.")

        HfApi = importlib.import_module("huggingface_hub").HfApi

        self.repo_id = repo_id
        self.lease_repo_id = lease_repo_id or os.environ.get(
            "BUMBLECORE_TRAINING_LOCK_REPO_ID", ""
        ).strip() or f"{repo_id}-training-lock"
        self.recovery_repo_id = os.environ.get(
            "BUMBLECORE_RECOVERY_REPO_ID", ""
        ).strip() or f"{repo_id}-recovery"
        self.lease_seconds = int(lease_seconds)
        self.renew_interval = int(renew_interval)
        self.api = api or HfApi(token=token)
        self.token = token
        self.owner_id = uuid.uuid4().hex
        self._expires_at = 0.0
        self._lost = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._ensure_private_dataset_repo(self.recovery_repo_id)
        self._ensure_private_dataset_repo(self.lease_repo_id)
        self._commit_lease(acquire=True)
        self._thread = threading.Thread(target=self._renew_loop, name="bumblecore-hf-lease", daemon=True)
        self._thread.start()

    @classmethod
    def acquire(cls, repo_id: str, token: str, **kwargs: Any) -> "HuggingFaceTrainingLease":
        return cls(repo_id, token, **kwargs)

    def _ensure_private_dataset_repo(self, repo_id: str) -> None:
        self.api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
        info = self.api.repo_info(repo_id=repo_id, repo_type="dataset")
        if getattr(info, "private", True) is False:
            raise TrainingLeaseError(
                f"Refusing to use public checkpoint/coordination dataset {repo_id}; "
                "training state must remain private."
            )

    def _read_current_lease(self, revision: str) -> Optional[dict[str, Any]]:
        hf_hub_download = importlib.import_module("huggingface_hub").hf_hub_download

        files = self.api.list_repo_files(
            repo_id=self.lease_repo_id, repo_type="dataset", revision=revision
        )
        if "training_lease.json" not in files:
            return None
        path = hf_hub_download(
            repo_id=self.lease_repo_id,
            filename="training_lease.json",
            repo_type="dataset",
            revision=revision,
            token=self.token,
        )
        with open(path, "r", encoding="utf-8") as fh:
            current = json.load(fh)
        if not isinstance(current, dict):
            raise TrainingLeaseError("The Hub training lease file is malformed.")
        return current

    def _commit_lease(self, *, acquire: bool = False, release: bool = False) -> None:
        _hub_mod = importlib.import_module("huggingface_hub")
        CommitOperationAdd = _hub_mod.CommitOperationAdd
        CommitOperationDelete = _hub_mod.CommitOperationDelete

        info = self.api.repo_info(repo_id=self.lease_repo_id, repo_type="dataset")
        current = self._read_current_lease(info.sha)
        now = time.time()
        if acquire and current and float(current.get("expires_at", 0)) > now:
            expiry = datetime.fromtimestamp(float(current["expires_at"]), timezone.utc).isoformat()
            raise TrainingLeaseError(
                f"Training for {self.repo_id} is already leased by "
                f"{current.get('hostname', 'another worker')} until {expiry}. "
                "Wait for that run to finish; do not train concurrently against the same Hub checkpoint."
            )
        if not acquire and (not current or current.get("owner_id") != self.owner_id):
            raise TrainingLeaseError("This worker no longer owns the Hugging Face training lease.")

        if release:
            operations = [CommitOperationDelete(path_in_repo="training_lease.json")]
        else:
            expires_at = now + self.lease_seconds
            lease = {
                "schema_version": 1,
                "repo_id": self.repo_id,
                "owner_id": self.owner_id,
                "hostname": socket.gethostname(),
                "pid": os.getpid(),
                "started_at": current.get("started_at") if current and current.get("owner_id") == self.owner_id else datetime.now(timezone.utc).isoformat(),
                "renewed_at": datetime.now(timezone.utc).isoformat(),
                "expires_at": expires_at,
            }
            operations = [
                CommitOperationAdd(
                    path_in_repo="training_lease.json",
                    path_or_fileobj=json.dumps(lease, sort_keys=True).encode("utf-8"),
                )
            ]
            self._expires_at = expires_at

        self.api.create_commit(
            repo_id=self.lease_repo_id,
            repo_type="dataset",
            operations=operations,
            commit_message=f"{'Release' if release else 'Acquire/renew'} BumbleCore training lease ({self.owner_id[:8]})",
            parent_commit=info.sha,
        )

    def _renew_loop(self) -> None:
        while not self._stop.wait(self.renew_interval):
            try:
                self._commit_lease()
            except Exception as exc:
                self._lost.set()
                print(
                    f"[TRAINING-LEASE][ERROR] Lease renewal failed; training must stop before "
                    f"another worker can write this repo: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                return

    def assert_owned(self) -> None:
        if self._lost.is_set() or time.time() >= self._expires_at:
            raise TrainingLeaseError(
                "Hugging Face training lease was lost or expired. Stopping to prevent competing "
                "checkpoint uploads; inspect the last verified recovery checkpoint before resuming."
            )

    def release(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        try:
            self._commit_lease(release=True)
        except TrainingLeaseError as exc:
            if "no longer owns" not in str(exc):
                print(f"[TRAINING-LEASE][WARN] Could not release lease: {exc}", flush=True)
        except Exception as exc:
            print(
                f"[TRAINING-LEASE][WARN] Could not release lease; it will expire automatically: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
