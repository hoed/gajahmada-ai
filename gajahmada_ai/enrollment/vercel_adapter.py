"""
GUNE Phase 7 — Lightweight Vercel & Independent Fork Node Adapter (`VercelNodeAdapter`).

Respects all Vercel serverless constraints:
- Loads Ed25519 private key strictly from server-side secrets (`GAJAHMADA_NODE_PRIVATE_KEY_B64` /
  `GAJAHMADA_NODE_PRIVATE_KEY_PEM`) or injected persistent secret provider — NEVER relies on `/tmp`
  for permanent identity and NEVER exposes private keys to browser JS or API responses.
- Outbound HTTPS communication only (no background daemons, no persistent WebSockets, no local GPU).
- Bounded request timeouts + exponential-backoff retry.
- Durable external credential & receipt store interface (`ExternalSecretStore`) so issued GDPACS
  `NODE_API_KEY` survives serverless cold starts and deployment replacements (`VERCEL_DEPLOYMENT_ID`).
- Outbound GIP-compatible signed messaging, scheduled/on-demand heartbeat, durable job polling &
  idempotent acknowledgement, and automatic credential renewal.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlsplit

import httpx

from gajahmada_ai.enrollment.capabilities import (
    CapabilityManifest,
    detect_local_capability_manifest,
)
from gajahmada_ai.enrollment.service import build_gune_challenge_payload
from gajahmada_ai.network.protocol import GIPMessage, GIPMessageType
from gajahmada_ai.security.crypto import NodeIdentity, _b64url_decode, canonical_json_bytes
from gajahmada_ai.security.ssrf import validate_peer_url


def verify_enrollment_receipt(
    receipt_envelope: Any,
    *,
    trusted_authority_node_id: Optional[str],
    expected_node_id: str,
    expected_enrollment_id: Optional[str] = None,
    expected_credential_id: Optional[str] = None,
    expected_state: Optional[str] = None,
    verifier: Optional[NodeIdentity] = None,
) -> Dict[str, Any]:
    """
    Strictly verify a Node 1 GUNE enrollment receipt using Ed25519 (RFC 8032) and
    canonical JSON serialization (`sort_keys=True, separators=(",", ":"), ensure_ascii=False`).

    Fail-closed on missing pin, invalid public key, missing/invalid signature,
    issuer/subject/enrollment/credential/state mismatch, or tampered scopes/payload.
    """
    authority_pin = (trusted_authority_node_id or "").strip()
    if not authority_pin:
        raise RuntimeError(
            "AUTHORITY_PIN_REQUIRED: Trusted GAJAHMADA_AUTHORITY_NODE_ID is required to verify enrollment receipts."
        )
    try:
        raw_pub = _b64url_decode(authority_pin)
    except Exception as exc:
        raise RuntimeError(f"INVALID_AUTHORITY_PUBLIC_KEY: Authority pin is not valid Base64URL: {exc}") from exc
    if len(raw_pub) != 32:
        raise RuntimeError(
            f"INVALID_AUTHORITY_PUBLIC_KEY: Authority pin must decode to 32 raw Ed25519 bytes, got {len(raw_pub)}."
        )

    if not isinstance(receipt_envelope, dict):
        raise RuntimeError("ENROLLMENT_RECEIPT_MISSING: Enrollment receipt envelope is missing or invalid.")
    rcpt_body = receipt_envelope.get("receipt")
    rcpt_sig = receipt_envelope.get("signature")
    if not isinstance(rcpt_body, dict) or not rcpt_body:
        raise RuntimeError("ENROLLMENT_RECEIPT_MISSING: Enrollment receipt body is missing.")
    if not isinstance(rcpt_sig, str) or not rcpt_sig.strip():
        raise RuntimeError("ENROLLMENT_RECEIPT_SIGNATURE_MISSING: Enrollment receipt signature is missing.")

    try:
        raw_sig = _b64url_decode(rcpt_sig)
    except Exception as exc:
        raise RuntimeError(f"AUTHORITY_RECEIPT_SIGNATURE_INVALID: Signature is not valid Base64URL: {exc}") from exc
    if len(raw_sig) != 64:
        raise RuntimeError(
            f"AUTHORITY_RECEIPT_SIGNATURE_INVALID: Ed25519 signature must be 64 bytes, got {len(raw_sig)}."
        )

    issuer_id = str(rcpt_body.get("issuer_node_id") or "").strip()
    if issuer_id != authority_pin:
        raise RuntimeError(
            f"AUTHORITY_PIN_MISMATCH: Receipt issuer_node_id '{issuer_id}' does not match pinned '{authority_pin}'."
        )

    subj_node_id = str(rcpt_body.get("node_id") or "").strip()
    subj_pubkey = str(rcpt_body.get("ed25519_pubkey") or "").strip()
    if subj_node_id != expected_node_id or (subj_pubkey and subj_pubkey != expected_node_id):
        raise RuntimeError(
            f"RECEIPT_NODE_ID_MISMATCH: Receipt subject '{subj_node_id}' does not match local node '{expected_node_id}'."
        )

    if expected_enrollment_id and str(rcpt_body.get("enrollment_id") or "") != expected_enrollment_id:
        raise RuntimeError(
            f"RECEIPT_ENROLLMENT_ID_MISMATCH: Receipt enrollment_id '{rcpt_body.get('enrollment_id')}' "
            f"does not match expected '{expected_enrollment_id}'."
        )
    if expected_credential_id and str(rcpt_body.get("credential_id") or "") != expected_credential_id:
        raise RuntimeError(
            f"RECEIPT_CREDENTIAL_ID_MISMATCH: Receipt credential_id '{rcpt_body.get('credential_id')}' "
            f"does not match expected '{expected_credential_id}'."
        )

    rcpt_state = str(rcpt_body.get("state") or "").strip()
    if not rcpt_state:
        raise RuntimeError("RECEIPT_STATE_MISSING: Enrollment receipt is missing 'state'.")
    if expected_state and rcpt_state != expected_state:
        raise RuntimeError(
            f"RECEIPT_STATE_MISMATCH: Receipt state '{rcpt_state}' does not match expected '{expected_state}'."
        )

    scopes = rcpt_body.get("authorized_scopes")
    if not isinstance(scopes, list) or not scopes or not all(isinstance(s, str) and s.strip() for s in scopes):
        raise RuntimeError("RECEIPT_SCOPES_INVALID: Enrollment receipt must contain non-empty authorized_scopes.")
    issued_at = rcpt_body.get("issued_at")
    if not isinstance(issued_at, str) or not issued_at.strip():
        raise RuntimeError("RECEIPT_ISSUED_AT_MISSING: Enrollment receipt is missing 'issued_at'.")

    canonical_bytes = canonical_json_bytes(rcpt_body)
    v = verifier or NodeIdentity(key_path=None)
    if not v.verify_message(canonical_bytes, rcpt_sig, authority_pin):
        raise RuntimeError(
            "AUTHORITY_RECEIPT_SIGNATURE_INVALID: Enrollment receipt failed Ed25519 verification against pinned authority."
        )
    return rcpt_body


class ExternalCredentialVault(ABC):
    """Pluggable durable server-side storage for enrolled fork node credentials across cold starts."""

    @abstractmethod
    def load_state(self, node_id: str) -> Optional[Dict[str, Any]]: ...

    @abstractmethod
    def save_state(self, node_id: str, state: Dict[str, Any]) -> None: ...


class FileBackedVault(ExternalCredentialVault):
    """Durable file-backed credential vault for local/server nodes or shared persistent volumes."""

    def __init__(self, vault_path: str):
        self.vault_path = os.path.abspath(vault_path)

    def load_state(self, node_id: str) -> Optional[Dict[str, Any]]:
        if not os.path.isfile(self.vault_path):
            return None
        with open(self.vault_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get(node_id)

    def save_state(self, node_id: str, state: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.vault_path), exist_ok=True)
        existing: Dict[str, Any] = {}
        if os.path.isfile(self.vault_path):
            try:
                with open(self.vault_path, "r", encoding="utf-8") as f:
                    existing = json.load(f)
            except Exception:
                existing = {}
        existing[node_id] = state
        tmp = f"{self.vault_path}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(existing, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.vault_path)


class VercelNodeAdapter:
    """
    Serverless-safe GUNE enrollment & GIP client for independent Vercel or fork deployments.
    """

    def __init__(
        self,
        *,
        central_url: str,
        identity: Optional[NodeIdentity] = None,
        vault: Optional[ExternalCredentialVault] = None,
        deployment_id: Optional[str] = None,
        fork_repo: Optional[str] = None,
        repository_url: Optional[str] = None,
        git_commit_sha: Optional[str] = None,
        git_branch: Optional[str] = None,
        deployment_url: Optional[str] = None,
        runtime_environment: str = "vercel",
        software_version: str = "2.9.1",
        timeout_sec: float = 8.0,
        max_retries: int = 2,
        allow_local_central: bool = False,
        http_client: Optional[Any] = None,
        expected_authority_node_id: Optional[str] = None,
    ):
        self.allow_local_central = bool(allow_local_central)
        self.expected_authority_node_id = (
            expected_authority_node_id.strip() or None
            if isinstance(expected_authority_node_id, str)
            else (os.environ.get("GAJAHMADA_AUTHORITY_NODE_ID", "").strip() or None)
        )
        if not self.allow_local_central and not self.expected_authority_node_id:
            raise RuntimeError(
                "AUTHORITY_PIN_REQUIRED: GAJAHMADA_AUTHORITY_NODE_ID (expected_authority_node_id) "
                "must be explicitly configured for non-local Central URLs."
            )
        ok, clean_central = validate_peer_url(central_url, allow_local=allow_local_central)
        if not ok:
            raise ValueError(f"Invalid Central GajahMada URL '{central_url}': {clean_central}")
        self.central_url = clean_central.rstrip("/")
        self._pinned_authority_node_id: Optional[str] = self.expected_authority_node_id
        self.state: str = "UNENROLLED"

        if identity is not None:
            self.identity = identity
        else:
            # On Vercel, require server-side secret (`GAJAHMADA_NODE_PRIVATE_KEY_B64` / `PEM`), never `/tmp`
            if runtime_environment == "vercel" and not (
                os.environ.get("GAJAHMADA_NODE_PRIVATE_KEY_B64", "").strip()
                or os.environ.get("GAJAHMADA_NODE_PRIVATE_KEY_PEM", "").strip()
            ):
                raise RuntimeError(
                    "Vercel node identity requires server-side secret GAJAHMADA_NODE_PRIVATE_KEY_B64 "
                    "or GAJAHMADA_NODE_PRIVATE_KEY_PEM so node_id survives cold starts without /tmp."
                )
            self.identity = NodeIdentity(key_path=None, allow_env_key_secret=True)

        self.vault = vault
        self.deployment_id = (
            deployment_id
            or os.environ.get("VERCEL_DEPLOYMENT_ID", "").strip()
            or os.environ.get("GAJAHMADA_DEPLOYMENT_ID", "").strip()
            or f"dep-{self.identity.node_id[:12]}"
        )
        self.fork_repo = fork_repo or os.environ.get("VERCEL_GIT_REPO_OWNER", "").strip()
        if self.fork_repo and "/" not in self.fork_repo:
            slug = os.environ.get("VERCEL_GIT_REPO_SLUG", "gajahmada-ai").strip()
            self.fork_repo = f"{self.fork_repo}/{slug}"
        self.repository_url = repository_url
        self.git_commit_sha = git_commit_sha or os.environ.get("VERCEL_GIT_COMMIT_SHA", "").strip() or None
        self.git_branch = git_branch or os.environ.get("VERCEL_GIT_COMMIT_REF", "main").strip()
        self.deployment_url = deployment_url
        self.runtime_environment = runtime_environment
        self.software_version = software_version
        self.timeout_sec = max(1.0, min(25.0, float(timeout_sec)))
        self.max_retries = max(0, int(max_retries))
        self._http_client = http_client

        # Hydrate persisted credential if available
        self.enrollment_id: Optional[str] = None
        self.api_key: Optional[str] = os.environ.get("GAJAHMADA_GUNE_NODE_API_KEY", "").strip() or None
        self.credential_id: Optional[str] = None
        self.receipt: Optional[Dict[str, Any]] = None
        self._load_from_vault()

    def _load_from_vault(self) -> None:
        if self.vault is None:
            return
        saved = self.vault.load_state(self.identity.node_id)
        if isinstance(saved, dict):
            self.enrollment_id = saved.get("enrollment_id") or self.enrollment_id
            self.api_key = saved.get("api_key") or self.api_key
            self.credential_id = saved.get("credential_id") or self.credential_id
            self.receipt = saved.get("enrollment_receipt") or self.receipt
            self.state = str(saved.get("state") or self.state)
            if not self._pinned_authority_node_id and saved.get("authority_node_id"):
                self._pinned_authority_node_id = str(saved.get("authority_node_id"))

    def _persist_to_vault(self) -> None:
        if self.vault is None:
            return
        self.vault.save_state(
            self.identity.node_id,
            {
                "node_id": self.identity.node_id,
                "deployment_id": self.deployment_id,
                "enrollment_id": self.enrollment_id,
                "credential_id": self.credential_id,
                "state": self.state,
                "api_key": self.api_key,
                "authority_node_id": self._pinned_authority_node_id,
                "enrollment_receipt": self.receipt,
                "updated_at": time.time(),
            },
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        url = f"{self.central_url}{path}"
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                if self._http_client is not None:
                    resp = self._http_client.request(method, path, json=json_body, headers=hdrs)
                else:
                    host = (urlsplit(self.central_url).hostname or "").lower()
                    trust_env = host not in ("127.0.0.1", "localhost", "::1")
                    with httpx.Client(timeout=self.timeout_sec, follow_redirects=False, trust_env=trust_env) as client:
                        resp = client.request(method, url, json=json_body, headers=hdrs)
                if resp.status_code >= 500 and attempt < self.max_retries:
                    time.sleep(0.15 * (2 ** attempt))
                    continue
                data = resp.json()
                if resp.status_code >= 400:
                    detail = data.get("detail") if isinstance(data, dict) else str(data)
                    raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
                return data
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries and "HTTP 4" not in str(exc):
                    time.sleep(0.15 * (2 ** attempt))
                    continue
                raise
        raise RuntimeError(f"GUNE request failed: {last_err}")

    def enroll_or_resume(
        self,
        *,
        capability_manifest: Optional[CapabilityManifest] = None,
        force_reenroll_on_deployment_change: bool = False,
    ) -> Dict[str, Any]:
        """
        Idempotently enroll this deployment (or re-bind after a Vercel deployment replacement).
        """
        saved = self.vault.load_state(self.identity.node_id) if self.vault else None
        same_deployment = bool(saved and saved.get("deployment_id") == self.deployment_id)
        if self.api_key and same_deployment and not force_reenroll_on_deployment_change:
            saved_state = str((saved or {}).get("state") or "ACTIVE")
            if saved_state != "ACTIVE":
                live = self.poll_enrollment_status()
                return {
                    "node_id": self.identity.node_id,
                    "deployment_id": self.deployment_id,
                    "state": self.state,
                    "resumed_from_vault": True,
                    "credential_id": self.credential_id,
                    "enrollment_receipt": self.receipt,
                }
            # Re-verify vaulted ACTIVE receipt cryptographically on restart recovery
            verify_enrollment_receipt(
                self.receipt,
                trusted_authority_node_id=self._pinned_authority_node_id,
                expected_node_id=self.identity.node_id,
                expected_enrollment_id=self.enrollment_id,
                expected_credential_id=self.credential_id,
                expected_state="ACTIVE",
                verifier=self.identity,
            )
            self.state = "ACTIVE"
            return {
                "node_id": self.identity.node_id,
                "deployment_id": self.deployment_id,
                "state": "ACTIVE",
                "resumed_from_vault": True,
                "credential_id": self.credential_id,
            }

        # Step 1: Request enrollment challenge
        req_res = self._request(
            "POST",
            "/api/v2/nodes/enroll",
            json_body={
                "node_id": self.identity.node_id,
                "ed25519_pubkey": self.identity.node_id,
                "deployment_id": self.deployment_id,
                "runtime_environment": self.runtime_environment,
                "software_version": self.software_version,
                "gip_version": "GIP/2.0",
                "gdpacs_version": "1.0",
                "fork_repo": self.fork_repo,
                "repository_url": self.repository_url,
                "git_commit_sha": self.git_commit_sha,
                "git_branch": self.git_branch,
                "deployment_url": self.deployment_url,
                "key_version": self.identity.key_version,
            },
        )
        chal = req_res["challenge"]
        chal_issuer = str(chal.get("issuer_node_id") or "").strip()
        if self.expected_authority_node_id and chal_issuer != self.expected_authority_node_id:
            raise RuntimeError(
                f"AUTHORITY_PIN_MISMATCH: expected issuer_node_id={self.expected_authority_node_id}, "
                f"got {chal_issuer}"
            )
        effective_authority_pin = self.expected_authority_node_id or (chal_issuer if self.allow_local_central else None)
        if not effective_authority_pin:
            raise RuntimeError(
                "AUTHORITY_PIN_REQUIRED: GAJAHMADA_AUTHORITY_NODE_ID must be configured to verify enrollment."
            )
        chal_bytes = build_gune_challenge_payload(
            challenge_id=chal["challenge_id"],
            nonce=chal["nonce"],
            expires_at_epoch=chal["expires_at_epoch"],
            node_id=self.identity.node_id,
            deployment_id=self.deployment_id,
            issuer_node_id=chal_issuer,
        )
        sig = self.identity.sign_message(chal_bytes)

        manifest = capability_manifest or detect_local_capability_manifest(
            self.identity,
            runtime_environment=self.runtime_environment,
        )

        # Step 2: Submit signed proof + signed capability manifest -> automatic activation or QUARANTINED
        ver_res = self._request(
            "POST",
            "/api/v2/nodes/verify",
            json_body={
                "enrollment_id": req_res["enrollment_id"],
                "challenge_id": chal["challenge_id"],
                "node_id": self.identity.node_id,
                "deployment_id": self.deployment_id,
                "challenge_signature": sig,
                "capability_manifest": manifest.to_dict(),
            },
        )
        ver_enrollment_id = ver_res["enrollment_id"]
        ver_cred_id = ver_res["credential"]["credential_id"]
        ver_state = str(ver_res.get("state") or "")
        ver_receipt = ver_res.get("enrollment_receipt")

        # Fail-closed: verify Ed25519 receipt signature BEFORE persisting/activating credentials
        verify_enrollment_receipt(
            ver_receipt,
            trusted_authority_node_id=effective_authority_pin,
            expected_node_id=self.identity.node_id,
            expected_enrollment_id=ver_enrollment_id,
            expected_credential_id=ver_cred_id,
            expected_state=ver_state,
            verifier=self.identity,
        )

        self._pinned_authority_node_id = effective_authority_pin
        self.enrollment_id = ver_enrollment_id
        self.api_key = ver_res["credential"]["api_key"]
        self.credential_id = ver_cred_id
        self.receipt = ver_receipt
        self.state = ver_state
        self._persist_to_vault()
        return ver_res

    def poll_enrollment_status(self) -> Dict[str, Any]:
        """Safely poll authoritative node state from Node 1 and cryptographically verify receipt before state transition."""
        if not self.api_key:
            raise RuntimeError("Node is not enrolled (missing NODE_API_KEY).")
        res = self._request(
            "GET",
            f"/api/v2/nodes/status/{self.identity.node_id}",
            headers={"X-API-Key": self.api_key},
        )
        remote_state = str(res.get("state") or "").strip()
        remote_receipt = res.get("enrollment_receipt")

        # Never accept ACTIVE (or any enrolled state transition) without verifying the Ed25519 receipt signature
        verify_enrollment_receipt(
            remote_receipt,
            trusted_authority_node_id=self._pinned_authority_node_id,
            expected_node_id=self.identity.node_id,
            expected_enrollment_id=self.enrollment_id or res.get("enrollment_id"),
            expected_credential_id=self.credential_id or res.get("credential_id"),
            expected_state=remote_state,
            verifier=self.identity,
        )
        self.receipt = remote_receipt
        self.state = remote_state
        self._persist_to_vault()
        return res

    def send_heartbeat_and_poll_jobs(
        self,
        *,
        job_handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("Node is not enrolled (missing NODE_API_KEY).")
        ts = round(time.time(), 3)
        hb_bytes = canonical_json_bytes(
            {"domain": "GUNE_HEARTBEAT_V1", "node_id": self.identity.node_id, "deployment_id": self.deployment_id, "timestamp": ts}
        )
        sig = self.identity.sign_message(hb_bytes)
        hb_res = self._request(
            "POST",
            "/api/v2/nodes/heartbeat",
            headers={"X-API-Key": self.api_key},
            json_body={
                "node_id": self.identity.node_id,
                "deployment_id": self.deployment_id,
                "timestamp": ts,
                "signature": sig,
            },
        )
        acked_jobs: List[str] = []
        if job_handler is not None:
            for job in hb_res.get("pending_jobs") or []:
                result = job_handler(job)
                ack_bytes = canonical_json_bytes(
                    {"domain": "GUNE_JOB_ACK_V1", "node_id": self.identity.node_id, "job_id": job["job_id"], "result": result}
                )
                ack_sig = self.identity.sign_message(ack_bytes)
                self._request(
                    "POST",
                    "/api/v2/nodes/jobs/ack",
                    headers={"X-API-Key": self.api_key},
                    json_body={
                        "node_id": self.identity.node_id,
                        "job_id": job["job_id"],
                        "result": result,
                        "signature": ack_sig,
                    },
                )
                acked_jobs.append(job["job_id"])
        return {**hb_res, "acked_jobs": acked_jobs}

    def send_gip_message(
        self,
        message_type: GIPMessageType,
        payload: Dict[str, Any],
        *,
        recipient_node_id: str = "*",
    ) -> Dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("Node is not enrolled (missing NODE_API_KEY).")
        msg = GIPMessage(
            message_type=message_type,
            sender_node_id=self.identity.node_id,
            recipient_node_id=recipient_node_id,
            payload=payload,
        ).sign(self.identity)
        return self._request(
            "POST",
            "/api/v2/network/gip",
            headers={"X-API-Key": self.api_key},
            json_body=msg.model_dump(),
        )

    def renew_credential(self, *, grace_period_sec: int = 120) -> Dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("Node is not enrolled (missing NODE_API_KEY).")
        res = self._request(
            "POST",
            "/api/v2/nodes/credential/renew",
            headers={"X-API-Key": self.api_key},
            json_body={"node_id": self.identity.node_id, "grace_period_sec": grace_period_sec},
        )
        self.api_key = res["credential"]["api_key"]
        self.credential_id = res["credential"]["credential_id"]
        self._persist_to_vault()
        return res
