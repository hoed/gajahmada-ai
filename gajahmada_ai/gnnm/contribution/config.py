"""
Federated Contribution Protocol — runtime configuration (`gajahmada_ai/gnnm/contribution/config.py`).

All settings come from environment variables so the protocol can be switched off with a
single flag (`CONTRIBUTION_ENABLED=false`, the default) and never runs on Vercel Free.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Optional

DEFAULT_REPO_ID = "Hoedhud/GNNM_bumblecore_300m"
_TRUE = ("1", "true", "yes", "on")


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUE


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


@dataclass
class ContributionConfig:
    enabled: bool = False
    repo_id: str = DEFAULT_REPO_ID
    db_path: str = "./data/contribution_queue.db"
    staging_dir: str = "./data/contribution_staging"
    canonical_config_path: str = "./configs/bumblecore_300m.yaml"
    max_upload_bytes: int = 2 * 1024**3
    upload_ttl_sec: int = 3600
    max_active_per_user: int = 2
    submit_rate_per_hour: int = 6
    # Held-out JSONL ({"text": ...} per line) used for INDEPENDENT loss evaluation.
    eval_dataset_path: Optional[str] = None
    # Without independent evaluation a self-reported val_loss cannot be trusted. By default such
    # contributions stop at PENDING_REVIEW; set True only if you accept pushing unverified weights.
    allow_unverified_autopush: bool = False

    @classmethod
    def from_env(cls) -> "ContributionConfig":
        return cls(
            enabled=_env_bool("CONTRIBUTION_ENABLED", False),
            repo_id=os.environ.get("CONTRIBUTION_HF_REPO_ID", "").strip() or DEFAULT_REPO_ID,
            db_path=os.environ.get("CONTRIBUTION_DB_PATH", "").strip() or cls.db_path,
            staging_dir=os.environ.get("CONTRIBUTION_STAGING_DIR", "").strip() or cls.staging_dir,
            canonical_config_path=os.environ.get("CONTRIBUTION_CANONICAL_CONFIG", "").strip()
            or cls.canonical_config_path,
            max_upload_bytes=_env_int("CONTRIBUTION_MAX_UPLOAD_BYTES", cls.max_upload_bytes),
            upload_ttl_sec=_env_int("CONTRIBUTION_UPLOAD_TTL_SEC", cls.upload_ttl_sec),
            max_active_per_user=_env_int("CONTRIBUTION_MAX_ACTIVE_PER_USER", cls.max_active_per_user),
            submit_rate_per_hour=_env_int("CONTRIBUTION_SUBMIT_RATE_PER_HOUR", cls.submit_rate_per_hour),
            eval_dataset_path=os.environ.get("CONTRIBUTION_EVAL_DATASET", "").strip() or None,
            allow_unverified_autopush=_env_bool("CONTRIBUTION_ALLOW_UNVERIFIED_AUTOPUSH", False),
        )

    @property
    def runtime_blocked_reason(self) -> Optional[str]:
        """Why the protocol cannot serve requests right now (None when it can)."""
        if os.environ.get("VERCEL", "").strip() == "1":
            return "Federated contribution is unavailable on Vercel serverless; run it on a local/GPU server."
        if not self.enabled:
            return "Federated contribution is disabled (set CONTRIBUTION_ENABLED=true to enable)."
        return None
