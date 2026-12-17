"""
External GPU Worker Client for GajahMada Multi-Compute Training Orchestrator.

Connects Colab, Windows 11, or Linux GPU workers to the Control Plane API:
- Claims queued or paused jobs with monotonic fencing tokens
- Sends periodic lease heartbeats
- Signs checkpoint manifests with Ed25519/GQSA envelope and reports metrics
- Hands off cleanly on interrupt/session end (PAUSED_CHECKPOINTED)
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import httpx

from gajahmada_ai.learning.orchestrator import LeaseFencedError, OrchestratorError
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.gdpacs.pqc import sign_artifact_manifest


class OrchestratorWorkerClient:
    """HTTP client for external GPU workers talking to `/api/v2/training/workers/*`."""

    def __init__(
        self,
        base_url: str,
        worker_id: str,
        worker_token: str,
        *,
        identity: Optional[NodeIdentity] = None,
        timeout: float = 15.0,
        http_client: Optional[httpx.Client] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.worker_id = worker_id.strip()
        self.worker_token = worker_token.strip()
        self.identity = identity
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout)
        self.job_id: Optional[str] = None
        self.fencing_token: Optional[int] = None

    @classmethod
    def from_env(
        cls,
        *,
        base_url: Optional[str] = None,
        worker_id: Optional[str] = None,
        worker_token: Optional[str] = None,
    ) -> Optional["OrchestratorWorkerClient"]:
        url = (base_url or os.environ.get("GAJAHMADA_ORCHESTRATOR_URL") or "").strip()
        wid = (worker_id or os.environ.get("GAJAHMADA_WORKER_ID") or "").strip()
        tok = (worker_token or os.environ.get("GAJAHMADA_WORKER_TOKEN") or "").strip()
        if not (url and wid and tok):
            return None
        return cls(url, wid, tok)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.worker_token}",
            "Content-Type": "application/json",
        }

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}{path}" if self.base_url else path
        resp = self._client.post(url, json=payload, headers=self._headers())
        if resp.status_code == 409:
            raise LeaseFencedError(resp.text)
        if resp.status_code >= 400:
            raise OrchestratorError(
                f"Orchestrator API error {resp.status_code}: {resp.text}",
                code="ORCHESTRATOR_HTTP_ERROR",
                status_code=resp.status_code,
            )
        return resp.json()

    def claim_job(
        self,
        *,
        model_profile: Optional[str] = "gnnm-opticore-1b",
        lease_ttl_seconds: int = 300,
    ) -> Optional[Dict[str, Any]]:
        data = self._post(
            f"/api/v2/training/workers/{self.worker_id}/claim",
            {"model_profile": model_profile, "lease_ttl_seconds": int(lease_ttl_seconds)},
        )
        if not data.get("claimed"):
            return None
        assignment = data["assignment"]
        self.job_id = assignment["job"]["job_id"]
        self.fencing_token = int(assignment["lease"]["fencing_token"])
        return assignment

    def heartbeat(self, *, lease_ttl_seconds: int = 300, telemetry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self.job_id or self.fencing_token is None:
            raise OrchestratorError("No active job claimed by worker.", code="NO_ACTIVE_JOB")
        payload: Dict[str, Any] = {
            "job_id": self.job_id,
            "fencing_token": self.fencing_token,
            "lease_ttl_seconds": int(lease_ttl_seconds),
        }
        if telemetry is not None:
            payload["telemetry"] = telemetry
        return self._post(
            f"/api/v2/training/workers/{self.worker_id}/heartbeat",
            payload,
        )

    def report_checkpoint(
        self,
        *,
        step: int,
        tokens_seen: int,
        model_profile: str = "gnnm-opticore-1b",
        train_loss: Optional[float] = None,
        val_loss: Optional[float] = None,
        lr: Optional[float] = None,
        tokens_per_sec: Optional[float] = None,
        peak_vram_gb: Optional[float] = None,
        checkpoint_ref: Optional[str] = None,
        checkpoint_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not self.job_id or self.fencing_token is None:
            raise OrchestratorError("No active job claimed by worker.", code="NO_ACTIVE_JOB")
        signer = self.identity or NodeIdentity(key_path=None)
        manifest_payload = {
            "job_id": self.job_id,
            "worker_id": self.worker_id,
            "model_profile": model_profile,
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "checkpoint_ref": checkpoint_ref,
            "checkpoint_sha256": checkpoint_sha256,
        }
        signed_manifest = sign_artifact_manifest(
            manifest_payload,
            signer,
            artifact_type="checkpoint",
            key_version=1,
        )
        return self._post(
            f"/api/v2/training/workers/{self.worker_id}/checkpoint",
            {
                "job_id": self.job_id,
                "fencing_token": self.fencing_token,
                "step": int(step),
                "tokens_seen": int(tokens_seen),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": lr,
                "tokens_per_sec": tokens_per_sec,
                "peak_vram_gb": peak_vram_gb,
                "checkpoint_ref": checkpoint_ref,
                "checkpoint_sha256": checkpoint_sha256,
                "checkpoint_manifest": signed_manifest,
            },
        )

    def finish(self, *, outcome: str = "PAUSED_CHECKPOINTED") -> Dict[str, Any]:
        if not self.job_id or self.fencing_token is None:
            raise OrchestratorError("No active job claimed by worker.", code="NO_ACTIVE_JOB")
        res = self._post(
            f"/api/v2/training/workers/{self.worker_id}/finish",
            {
                "job_id": self.job_id,
                "fencing_token": self.fencing_token,
                "outcome": outcome,
            },
        )
        self.job_id = None
        self.fencing_token = None
        return res
