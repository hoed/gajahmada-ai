"""
GDPACS Pairing Authority — Automatic Node Pairing, Model Pairing & GCID Policy Engine (`Phases 2–3`).

Implements:
- 12-state Automatic Node Pairing with single-use pairing tokens & Ed25519 proof-of-possession.
- Automatic Model Pairing for `GNNM-Tiny-01`, `BumbleCore-12M`, `BumbleCore-300M`, and future models.
- Controlled Intelligence Distribution (`GCIDPolicyEngine`) verifying license, distribution policy,
  checkpoint integrity, and least-privilege scope separation (`model:inference` != `model:checkpoint:export`).
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

from gajahmada_ai.gnnm.config import GNNMConfig
from gajahmada_ai.gnnm.recovery import inspect_safetensors_header, sha256_file
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.gdpacs.credentials import (
    CredentialType,
    GDPACSCredentialStore,
    IdentityType,
)

NODE_PAIRING_STATES: Tuple[str, ...] = (
    "UNREGISTERED",
    "ENROLLMENT_REQUESTED",
    "CHALLENGE_PENDING",
    "IDENTITY_VERIFIED",
    "POLICY_CHECK",
    "APPROVAL_PENDING",
    "AUTHORIZED",
    "ACTIVE",
    "DEGRADED",
    "SUSPENDED",
    "REVOKED",
    "FAILED",
)

DEFAULT_NODE_SCOPES: Tuple[str, ...] = (
    "node:heartbeat",
    "node:discover",
    "node:communicate",
    "node:knowledge:read",
    "node:inference",
)

PRIVILEGED_NODE_SCOPES = frozenset({"node:admin", "node:knowledge:write", "node:checkpoint:submit"})
ALLOWED_NODE_SCOPES = frozenset(
    {
        "node:heartbeat",
        "node:discover",
        "node:communicate",
        "node:communication",
        "node:knowledge:read",
        "node:knowledge:write",
        "node:inference",
        "node:training:participate",
        "node:checkpoint:submit",
        "node:admin",
    }
)

ALLOWED_MODEL_SCOPES = frozenset(
    {
        "model:metadata:read",
        "model:inference",
        "model:stream",
        "model:health",
        "model:training",
        "model:checkpoint:read",
        "model:checkpoint:export",
        "model:admin",
    }
)

INFERENCE_ONLY_MODEL_SCOPES = frozenset({"model:metadata:read", "model:inference", "model:stream", "model:health"})
EXPORT_AND_TRAINING_MODEL_SCOPES = frozenset({"model:training", "model:checkpoint:read", "model:checkpoint:export", "model:admin"})

ALLOWED_MODEL_LICENSES = frozenset(
    {"Apache-2.0", "MIT", "BSD-3-Clause", "BSD-2-Clause", "CC-BY-4.0", "CC-BY-SA-4.0"}
)


class GDPACSPairingError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_pairing_code(code: str) -> str:
    return hashlib.sha256(b"GDPACS_PAIR_CODE_V1|" + code.encode("utf-8")).hexdigest()


def build_node_challenge_message(request_id: str, node_id: str, challenge_nonce: str, expires_at_epoch: float) -> bytes:
    return f"GDPACS_NODE_CHALLENGE_V1|{request_id}|{node_id}|{challenge_nonce}|{int(expires_at_epoch)}".encode("utf-8")


class GCIDPolicyEngine:
    """
    Controlled Intelligence Distribution (GCID) eligibility engine.
    Determines whether a model checkpoint may be distributed/paired for a target deployment policy.
    """

    @staticmethod
    def evaluate_distribution_eligibility(
        *,
        model_id: str,
        model_license: str,
        checkpoint_sha256: str,
        requested_scopes: Sequence[str],
        deployment_tier: str = "inference",
    ) -> Dict[str, Any]:
        reasons: List[str] = []
        if model_license not in ALLOWED_MODEL_LICENSES:
            reasons.append(f"UNAPPROVED_MODEL_LICENSE:{model_license}")
        if not checkpoint_sha256 or len(checkpoint_sha256) != 64:
            reasons.append("INVALID_CHECKPOINT_SHA256")
        req_set = set(requested_scopes)
        invalid_sc = req_set - ALLOWED_MODEL_SCOPES
        if invalid_sc:
            reasons.append(f"UNKNOWN_MODEL_SCOPES:{sorted(invalid_sc)}")
        if deployment_tier == "inference" and (req_set & EXPORT_AND_TRAINING_MODEL_SCOPES):
            reasons.append("EXPORT_OR_TRAINING_FORBIDDEN_ON_INFERENCE_TIER")
        return {
            "eligible": len(reasons) == 0,
            "gcid_status": "GCID_AUTHORIZED" if not reasons else "GCID_DENIED",
            "model_id": model_id,
            "deployment_tier": deployment_tier,
            "reasons": reasons,
        }


class GDPACSPairingAuthority:
    """Unified Pairing Authority for Automatic Node Pairing & Automatic Model Pairing."""

    def __init__(
        self,
        store: GDPACSCredentialStore,
        *,
        authority_identity: Optional[NodeIdentity] = None,
        auto_approve_least_privilege_nodes: bool = False,
        pairing_ttl_sec: int = 300,
    ):
        self.store = store
        self.authority_identity = authority_identity or NodeIdentity(key_path=None)
        self.auto_approve_least_privilege_nodes = bool(auto_approve_least_privilege_nodes)
        self.pairing_ttl_sec = max(30, int(pairing_ttl_sec))

    # ── Automatic Node Pairing (Phase 2) ───────────────────────────────

    def request_node_pairing(
        self,
        *,
        node_id: str,
        ed25519_pubkey: str,
        requested_scopes: Optional[Sequence[str]] = None,
        deployment_id: Optional[str] = None,
        wallet_address: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        ttl_sec: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not node_id or not ed25519_pubkey or node_id != ed25519_pubkey:
            raise GDPACSPairingError("NODE_IDENTITY_MISMATCH", "node_id must match Ed25519 public key identity.")

        scopes = sorted({s.strip() for s in (requested_scopes or DEFAULT_NODE_SCOPES) if s and s.strip()})
        unknown = set(scopes) - ALLOWED_NODE_SCOPES
        if unknown:
            raise GDPACSPairingError("INVALID_NODE_SCOPES", f"Unknown scopes requested: {sorted(unknown)}")
        if "node:admin" in scopes:
            raise GDPACSPairingError("PRIVILEGE_ESCALATION_BLOCKED", "New nodes cannot request node:admin during pairing.")

        req_id = f"pair-node-{uuid.uuid4().hex[:10]}"
        pairing_code = f"gmpair_{secrets.token_urlsafe(18)}"
        challenge_nonce = secrets.token_hex(16)
        exp_ep = float(int(time.time()) + max(30, int(ttl_sec or self.pairing_ttl_sec)))
        now_iso = _utc_now()
        auto_ok = self.auto_approve_least_privilege_nodes and not (set(scopes) & PRIVILEGED_NODE_SCOPES)

        meta = dict(metadata or {})
        meta["deployment_id"] = deployment_id
        meta["wallet_address"] = wallet_address

        with self.store._lock, self.store._connect() as conn:
            conn.execute(
                """
                INSERT INTO gdpacs_pairing_requests (
                    request_id, entity_type, entity_id, pairing_code_hash, challenge_nonce,
                    public_key_or_hash, requested_scopes_json, metadata_json, state,
                    auto_approve_eligible, single_use_consumed, expires_at_epoch, created_at, updated_at
                ) VALUES (?, 'NODE', ?, ?, ?, ?, ?, ?, 'CHALLENGE_PENDING', ?, 0, ?, ?, ?)
                """,
                (
                    req_id,
                    node_id,
                    _hash_pairing_code(pairing_code),
                    challenge_nonce,
                    ed25519_pubkey,
                    json.dumps(scopes),
                    json.dumps(meta, sort_keys=True),
                    1 if auto_ok else 0,
                    exp_ep,
                    now_iso,
                    now_iso,
                ),
            )
            self.store.append_audit(
                conn,
                event_type="NODE_PAIRING_REQUESTED",
                actor_id=node_id,
                target_id=req_id,
                details={"scopes": scopes, "auto_approve_eligible": auto_ok},
            )
            conn.commit()

        return {
            "request_id": req_id,
            "node_id": node_id,
            "state": "CHALLENGE_PENDING",
            "pairing_code": pairing_code,  # Single-use, short-lived, never persisted in plaintext
            "challenge_nonce": challenge_nonce,
            "expires_at_epoch": exp_ep,
            "requested_scopes": scopes,
        }

    def verify_node_pairing(
        self,
        *,
        request_id: str,
        node_id: str,
        pairing_code: str,
        challenge_signature: str,
        now_epoch: Optional[float] = None,
    ) -> Dict[str, Any]:
        cur_ep = now_epoch if now_epoch is not None else time.time()
        with self.store._lock, self.store._connect() as conn:
            req = conn.execute(
                "SELECT * FROM gdpacs_pairing_requests WHERE request_id = ? AND entity_type = 'NODE'",
                (request_id,),
            ).fetchone()
            if req is None:
                raise GDPACSPairingError("PAIRING_REQUEST_NOT_FOUND", f"Pairing request '{request_id}' not found.")
            if int(req["single_use_consumed"]) == 1:
                raise GDPACSPairingError("PAIRING_TOKEN_REPLAY", "Single-use pairing token already consumed.")
            if cur_ep > float(req["expires_at_epoch"]):
                conn.execute("UPDATE gdpacs_pairing_requests SET state = 'FAILED', rejection_reason = 'EXPIRED', updated_at = ? WHERE request_id = ?", (_utc_now(), request_id))
                conn.commit()
                raise GDPACSPairingError("PAIRING_TOKEN_EXPIRED", "Pairing token expired.")
            if req["entity_id"] != node_id:
                raise GDPACSPairingError("NODE_ID_MISMATCH", "node_id does not match pairing request.")
            if not hmac.compare_digest(req["pairing_code_hash"], _hash_pairing_code(pairing_code)):
                raise GDPACSPairingError("INVALID_PAIRING_CODE", "Pairing code verification failed.")

            msg = build_node_challenge_message(request_id, node_id, req["challenge_nonce"], req["expires_at_epoch"])
            if not self.authority_identity.verify_message(msg, challenge_signature, req["public_key_or_hash"]):
                conn.execute("UPDATE gdpacs_pairing_requests SET state = 'FAILED', rejection_reason = 'INVALID_SIGNATURE', updated_at = ? WHERE request_id = ?", (_utc_now(), request_id))
                self.store.append_audit(conn, event_type="NODE_CHALLENGE_FAILED", actor_id=node_id, target_id=request_id, details={})
                conn.commit()
                raise GDPACSPairingError("INVALID_CHALLENGE_SIGNATURE", "Ed25519 proof-of-possession signature invalid.")

            scopes = json.loads(req["requested_scopes_json"])
            meta = json.loads(req["metadata_json"])
            auto_approve = int(req["auto_approve_eligible"]) == 1
            now_iso = _utc_now()
            next_state = "AUTHORIZED" if auto_approve else "APPROVAL_PENDING"

            conn.execute(
                "UPDATE gdpacs_pairing_requests SET state = ?, single_use_consumed = 1, updated_at = ? WHERE request_id = ?",
                (next_state, now_iso, request_id),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO gdpacs_node_registry (
                    node_id, ed25519_pubkey, algorithm_id, key_version, wallet_address,
                    deployment_id, state, scopes_json, metadata_json, created_at, updated_at
                ) VALUES (?, ?, 'ED25519', 1, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    node_id,
                    req["public_key_or_hash"],
                    meta.get("wallet_address"),
                    meta.get("deployment_id"),
                    next_state,
                    json.dumps(scopes),
                    json.dumps(meta, sort_keys=True),
                    now_iso,
                    now_iso,
                ),
            )
            self.store.append_audit(
                conn,
                event_type="NODE_IDENTITY_VERIFIED",
                actor_id=node_id,
                target_id=request_id,
                details={"next_state": next_state, "scopes": scopes},
            )
            conn.commit()

        if auto_approve:
            return self._issue_node_credential_and_activate(request_id, node_id, scopes, approved_by="auto_policy")

        return {
            "request_id": request_id,
            "node_id": node_id,
            "state": "APPROVAL_PENDING",
            "credential": None,
            "message": "Identity verified; awaiting administrator approval.",
        }

    def _issue_node_credential_and_activate(
        self, request_id: str, node_id: str, scopes: Sequence[str], approved_by: str
    ) -> Dict[str, Any]:
        cred = self.store.create_credential(
            credential_type=CredentialType.NODE_API_KEY,
            owner_identity_type=IdentityType.NODE,
            owner_identity_id=node_id,
            bound_resource_id=node_id,
            scopes=scopes,
            issuer_identity=approved_by,
            activate_immediately=True,
        )
        now_iso = _utc_now()
        with self.store._lock, self.store._connect() as conn:
            conn.execute(
                "UPDATE gdpacs_pairing_requests SET state = 'ACTIVE', approved_by = ?, issued_credential_id = ?, updated_at = ? WHERE request_id = ?",
                (approved_by, cred["credential_id"], now_iso, request_id),
            )
            conn.execute(
                "UPDATE gdpacs_node_registry SET state = 'ACTIVE', active_credential_id = ?, last_heartbeat_at = ?, updated_at = ? WHERE node_id = ?",
                (cred["credential_id"], now_iso, now_iso, node_id),
            )
            self.store.append_audit(
                conn,
                event_type="NODE_PAIRING_ACTIVATED",
                actor_id=approved_by,
                target_id=node_id,
                details={"request_id": request_id, "credential_id": cred["credential_id"]},
            )
            conn.commit()
        return {
            "request_id": request_id,
            "node_id": node_id,
            "state": "ACTIVE",
            "credential": cred,  # Contains one-time api_key
        }

    # ── Automatic Model Pairing & GCID (Phase 3) ───────────────────────

    def request_model_pairing(
        self,
        *,
        model_id: str,
        model_family: str,
        model_version: str,
        checkpoint_dir: str,
        model_license: str = "Apache-2.0",
        release_manifest_sha256: str = "",
        deployment_id: str = "default-deployment",
        deployment_tier: str = "inference",
        requested_scopes: Optional[Sequence[str]] = None,
        authorized_nodes: Optional[Sequence[str]] = None,
        runtime_endpoint: Optional[str] = None,
        requested_by: str = "operator",
    ) -> Dict[str, Any]:
        if not os.path.isdir(checkpoint_dir):
            raise GDPACSPairingError("CHECKPOINT_DIR_NOT_FOUND", f"Checkpoint dir not found: {checkpoint_dir}")
        cfg_path = os.path.join(checkpoint_dir, "config.json")
        tok_path = os.path.join(checkpoint_dir, "tokenizer.json")
        st_path = os.path.join(checkpoint_dir, "model.safetensors")
        pt_path = os.path.join(checkpoint_dir, "model.pt")
        if not os.path.isfile(cfg_path) or not os.path.isfile(tok_path):
            raise GDPACSPairingError("MISSING_MODEL_METADATA", "config.json and tokenizer.json are required.")

        cfg = GNNMConfig.load(cfg_path)
        tok = GNNMBPETokenizer.load(tok_path)
        if tok.vocab_size > cfg.vocab_size:
            raise GDPACSPairingError("INCOMPATIBLE_TOKENIZER", f"Tokenizer vocab {tok.vocab_size} > config {cfg.vocab_size}")

        if os.path.isfile(st_path):
            inspect_safetensors_header(st_path)
            ckpt_sha = sha256_file(st_path)
        elif os.path.isfile(pt_path):
            ckpt_sha = sha256_file(pt_path)
        else:
            raise GDPACSPairingError("CHECKPOINT_WEIGHTS_MISSING", "Neither model.safetensors nor model.pt found.")

        scopes = sorted({s.strip() for s in (requested_scopes or INFERENCE_ONLY_MODEL_SCOPES) if s and s.strip()})
        gcid = GCIDPolicyEngine.evaluate_distribution_eligibility(
            model_id=model_id,
            model_license=model_license,
            checkpoint_sha256=ckpt_sha,
            requested_scopes=scopes,
            deployment_tier=deployment_tier,
        )
        if not gcid["eligible"]:
            raise GDPACSPairingError("GCID_POLICY_DENIED", f"GCID rejected model pairing: {gcid['reasons']}")

        req_id = f"pair-model-{uuid.uuid4().hex[:10]}"
        pairing_code = f"gmmpair_{secrets.token_urlsafe(18)}"
        exp_ep = float(int(time.time()) + self.pairing_ttl_sec)
        now_iso = _utc_now()
        arch_meta = {
            "d_model": cfg.d_model,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "n_kv_heads": cfg.n_kv_heads,
            "vocab_size": cfg.vocab_size,
            "max_seq_len": cfg.max_seq_len,
        }
        rel_sha = release_manifest_sha256 or hashlib.sha256(f"{model_id}:{model_version}:{ckpt_sha}".encode()).hexdigest()

        with self.store._lock, self.store._connect() as conn:
            conn.execute(
                """
                INSERT INTO gdpacs_pairing_requests (
                    request_id, entity_type, entity_id, pairing_code_hash, challenge_nonce,
                    public_key_or_hash, requested_scopes_json, metadata_json, state,
                    auto_approve_eligible, single_use_consumed, expires_at_epoch, created_at, updated_at
                ) VALUES (?, 'MODEL', ?, ?, '', ?, ?, ?, 'CHALLENGE_PENDING', 0, 0, ?, ?, ?)
                """,
                (
                    req_id,
                    model_id,
                    _hash_pairing_code(pairing_code),
                    ckpt_sha,
                    json.dumps(scopes),
                    json.dumps({"deployment_id": deployment_id, "deployment_tier": deployment_tier, "checkpoint_dir": os.path.abspath(checkpoint_dir)}),
                    exp_ep,
                    now_iso,
                    now_iso,
                ),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO gdpacs_model_registry (
                    model_id, model_family, model_version, architecture_json, parameter_count,
                    tokenizer_version, checkpoint_sha256, release_manifest_sha256, model_license,
                    gcid_status, deployment_policy_json, authorized_nodes_json, runtime_endpoint,
                    status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
                """,
                (
                    model_id,
                    model_family,
                    model_version,
                    json.dumps(arch_meta, sort_keys=True),
                    int(cfg.estimate_parameters()),
                    f"bpe-v{tok.vocab_size}",
                    ckpt_sha,
                    rel_sha,
                    model_license,
                    gcid["gcid_status"],
                    json.dumps({"deployment_id": deployment_id, "deployment_tier": deployment_tier}),
                    json.dumps(list(authorized_nodes or [])),
                    runtime_endpoint or "",
                    now_iso,
                    now_iso,
                ),
            )
            self.store.append_audit(
                conn,
                event_type="MODEL_PAIRING_REQUESTED",
                actor_id=requested_by,
                target_id=model_id,
                details={"request_id": req_id, "checkpoint_sha256": ckpt_sha, "gcid_status": gcid["gcid_status"]},
            )
            conn.commit()

        return {
            "request_id": req_id,
            "model_id": model_id,
            "model_version": model_version,
            "checkpoint_sha256": ckpt_sha,
            "parameter_count": int(cfg.estimate_parameters()),
            "gcid_status": gcid["gcid_status"],
            "pairing_code": pairing_code,
            "state": "CHALLENGE_PENDING",
        }

    def _verify_model_runtime_health_server_side(
        self,
        *,
        checkpoint_dir: str,
        expected_sha256: str,
        runtime_endpoint: str = "",
        health_probe_fn: Optional[ Any ] = None,
    ) -> None:
        """
        Server-side model health & artifact integrity check (Section 9.4).
        Never trusts client-supplied `runtime_health_verified` flags.
        """
        if not checkpoint_dir or not os.path.isdir(checkpoint_dir):
            raise GDPACSPairingError("RUNTIME_HEALTH_CHECKPOINT_MISSING", f"Server cannot verify checkpoint directory: {checkpoint_dir}")
        cfg_path = os.path.join(checkpoint_dir, "config.json")
        tok_path = os.path.join(checkpoint_dir, "tokenizer.json")
        if not os.path.isfile(cfg_path) or not os.path.isfile(tok_path):
            raise GDPACSPairingError("RUNTIME_HEALTH_METADATA_MISSING", "Server-side health check failed: config.json or tokenizer.json missing.")
        try:
            GNNMConfig.load(cfg_path)
            GNNMBPETokenizer.load(tok_path)
            st_path = os.path.join(checkpoint_dir, "model.safetensors")
            pt_path = os.path.join(checkpoint_dir, "model.pt")
            if os.path.isfile(st_path):
                inspect_safetensors_header(st_path)
                live_sha = sha256_file(st_path)
            elif os.path.isfile(pt_path):
                live_sha = sha256_file(pt_path)
            else:
                raise GDPACSPairingError("RUNTIME_HEALTH_WEIGHTS_MISSING", "Server-side health check failed: model weights missing.")
        except GDPACSPairingError:
            raise
        except Exception as exc:
            raise GDPACSPairingError("RUNTIME_HEALTH_ARTIFACT_INVALID", f"Server-side health check failed: {exc}") from exc

        if not hmac.compare_digest(live_sha.lower(), expected_sha256.lower()):
            raise GDPACSPairingError("RUNTIME_HEALTH_HASH_DRIFT", "Server-side health check failed: live checkpoint SHA-256 drifted.")

        if runtime_endpoint:
            if health_probe_fn is not None:
                if not bool(health_probe_fn(runtime_endpoint)):
                    raise GDPACSPairingError("RUNTIME_ENDPOINT_UNHEALTHY", f"Server-side health probe failed for {runtime_endpoint}")
            else:
                import httpx
                from gajahmada_ai.security.ssrf import validate_peer_url

                ok, clean = validate_peer_url(runtime_endpoint, allow_local=False)
                if not ok:
                    raise GDPACSPairingError("RUNTIME_ENDPOINT_SSRF_BLOCKED", f"Invalid runtime_endpoint: {clean}")
                try:
                    resp = httpx.get(f"{clean.rstrip('/')}/health", timeout=5.0, follow_redirects=False)
                    if resp.status_code != 200:
                        raise GDPACSPairingError("RUNTIME_ENDPOINT_UNHEALTHY", f"Runtime /health returned HTTP {resp.status_code}")
                except GDPACSPairingError:
                    raise
                except Exception as exc:
                    raise GDPACSPairingError("RUNTIME_ENDPOINT_UNREACHABLE", f"Runtime health probe error: {exc}") from exc

    def verify_model_pairing(
        self,
        *,
        request_id: str,
        model_id: str,
        pairing_code: str,
        checkpoint_sha256: str,
        runtime_health_verified: Optional[bool] = None,
        verified_by: str = "operator",
        health_probe_fn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        # Note: `runtime_health_verified` from clients is NEVER trusted as proof of health.
        # Only if a local Python caller explicitly passes False to abort do we reject early;
        # otherwise full server-side artifact + endpoint health verification is mandatory.
        if runtime_health_verified is False:
            raise GDPACSPairingError("RUNTIME_HEALTH_REQUIRED", "Model activation aborted due to failed health status.")
        with self.store._lock, self.store._connect() as conn:
            req = conn.execute(
                "SELECT * FROM gdpacs_pairing_requests WHERE request_id = ? AND entity_type = 'MODEL'",
                (request_id,),
            ).fetchone()
            if req is None or req["entity_id"] != model_id:
                raise GDPACSPairingError("MODEL_PAIRING_NOT_FOUND", f"Model pairing request '{request_id}' not found.")
            if int(req["single_use_consumed"]) == 1:
                raise GDPACSPairingError("PAIRING_TOKEN_REPLAY", "Model pairing token already consumed.")
            if time.time() > float(req["expires_at_epoch"]):
                raise GDPACSPairingError("PAIRING_TOKEN_EXPIRED", "Model pairing token expired.")
            if not hmac.compare_digest(req["pairing_code_hash"], _hash_pairing_code(pairing_code)):
                raise GDPACSPairingError("INVALID_PAIRING_CODE", "Model pairing code invalid.")
            if req["public_key_or_hash"] != checkpoint_sha256.lower():
                raise GDPACSPairingError("CHECKPOINT_HASH_MISMATCH", "Submitted checkpoint SHA-256 does not match registered model artifact.")

            req_meta = json.loads(req["metadata_json"] or "{}")
            mod_row = conn.execute(
                "SELECT runtime_endpoint FROM gdpacs_model_registry WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            runtime_ep = str(mod_row["runtime_endpoint"] or "") if mod_row else ""

        # Mandatory server-side health & integrity verification BEFORE consuming token or issuing credential
        self._verify_model_runtime_health_server_side(
            checkpoint_dir=str(req_meta.get("checkpoint_dir") or ""),
            expected_sha256=req["public_key_or_hash"],
            runtime_endpoint=runtime_ep,
            health_probe_fn=health_probe_fn,
        )

        with self.store._lock, self.store._connect() as conn:
            scopes = json.loads(req["requested_scopes_json"])
            conn.execute(
                "UPDATE gdpacs_pairing_requests SET single_use_consumed = 1, state = 'AUTHORIZED', updated_at = ? WHERE request_id = ?",
                (_utc_now(), request_id),
            )
            conn.commit()

        cred = self.store.create_credential(
            credential_type=CredentialType.MODEL_API_KEY,
            owner_identity_type=IdentityType.MODEL,
            owner_identity_id=model_id,
            bound_resource_id=model_id,
            scopes=scopes,
            issuer_identity=verified_by,
            activate_immediately=True,
        )
        now_iso = _utc_now()
        with self.store._lock, self.store._connect() as conn:
            conn.execute(
                "UPDATE gdpacs_pairing_requests SET state = 'ACTIVE', approved_by = ?, issued_credential_id = ?, updated_at = ? WHERE request_id = ?",
                (verified_by, cred["credential_id"], now_iso, request_id),
            )
            conn.execute(
                "UPDATE gdpacs_model_registry SET status = 'ACTIVE', active_credential_id = ?, updated_at = ? WHERE model_id = ?",
                (cred["credential_id"], now_iso, model_id),
            )
            self.store.append_audit(
                conn,
                event_type="MODEL_PAIRING_ACTIVATED",
                actor_id=verified_by,
                target_id=model_id,
                details={"request_id": request_id, "credential_id": cred["credential_id"], "scopes": scopes},
            )
            conn.commit()

        return {"request_id": request_id, "model_id": model_id, "state": "ACTIVE", "credential": cred}

    # ── Administration (Approve / Reject / Suspend) ────────────────────

    def approve_pairing(self, request_id: str, *, admin_id: str) -> Dict[str, Any]:
        with self.store._connect() as conn:
            req = conn.execute("SELECT * FROM gdpacs_pairing_requests WHERE request_id = ?", (request_id,)).fetchone()
        if req is None:
            raise GDPACSPairingError("PAIRING_REQUEST_NOT_FOUND", f"Request '{request_id}' not found.")
        if req["state"] != "APPROVAL_PENDING":
            raise GDPACSPairingError("INVALID_PAIRING_STATE", f"Request '{request_id}' is in state {req['state']}, not APPROVAL_PENDING.")
        scopes = json.loads(req["requested_scopes_json"])
        return self._issue_node_credential_and_activate(request_id, req["entity_id"], scopes, approved_by=admin_id)

    def reject_pairing(self, request_id: str, *, admin_id: str, reason: str) -> Dict[str, Any]:
        now_iso = _utc_now()
        with self.store._lock, self.store._connect() as conn:
            req = conn.execute("SELECT * FROM gdpacs_pairing_requests WHERE request_id = ?", (request_id,)).fetchone()
            if req is None:
                raise GDPACSPairingError("PAIRING_REQUEST_NOT_FOUND", f"Request '{request_id}' not found.")
            conn.execute(
                "UPDATE gdpacs_pairing_requests SET state = 'FAILED', rejection_reason = ?, approved_by = ?, updated_at = ? WHERE request_id = ?",
                (reason, admin_id, now_iso, request_id),
            )
            if req["entity_type"] == "NODE":
                conn.execute("UPDATE gdpacs_node_registry SET state = 'REVOKED', updated_at = ? WHERE node_id = ?", (now_iso, req["entity_id"]))
            self.store.append_audit(conn, event_type="PAIRING_REJECTED", actor_id=admin_id, target_id=request_id, details={"reason": reason})
            conn.commit()
        return {"request_id": request_id, "state": "FAILED", "reason": reason}

    def suspend_node(self, node_id: str, *, admin_id: str, reason: str) -> Dict[str, Any]:
        now_iso = _utc_now()
        with self.store._lock, self.store._connect() as conn:
            row = conn.execute("SELECT * FROM gdpacs_node_registry WHERE node_id = ?", (node_id,)).fetchone()
            if row is None:
                raise GDPACSPairingError("NODE_NOT_FOUND", f"Node '{node_id}' not found.")
            conn.execute("UPDATE gdpacs_node_registry SET state = 'SUSPENDED', updated_at = ? WHERE node_id = ?", (now_iso, node_id))
            self.store.append_audit(conn, event_type="NODE_SUSPENDED", actor_id=admin_id, target_id=node_id, details={"reason": reason})
            conn.commit()
        if row["active_credential_id"]:
            self.store.suspend_credential(row["active_credential_id"], actor_id=admin_id, reason=reason)
        return {"node_id": node_id, "state": "SUSPENDED", "reason": reason}

    def suspend_model(self, model_id: str, *, admin_id: str, reason: str) -> Dict[str, Any]:
        now_iso = _utc_now()
        with self.store._lock, self.store._connect() as conn:
            row = conn.execute("SELECT * FROM gdpacs_model_registry WHERE model_id = ?", (model_id,)).fetchone()
            if row is None:
                raise GDPACSPairingError("MODEL_NOT_FOUND", f"Model '{model_id}' not found.")
            conn.execute("UPDATE gdpacs_model_registry SET status = 'SUSPENDED', updated_at = ? WHERE model_id = ?", (now_iso, model_id))
            self.store.append_audit(conn, event_type="MODEL_SUSPENDED", actor_id=admin_id, target_id=model_id, details={"reason": reason})
            conn.commit()
        if row["active_credential_id"]:
            self.store.suspend_credential(row["active_credential_id"], actor_id=admin_id, reason=reason)
        return {"model_id": model_id, "status": "SUSPENDED", "reason": reason}

    def get_pairing_status(self, request_id: str) -> Optional[Dict[str, Any]]:
        with self.store._connect() as conn:
            row = conn.execute("SELECT * FROM gdpacs_pairing_requests WHERE request_id = ?", (request_id,)).fetchone()
            if row is None:
                return None
            d = dict(row)
            d.pop("pairing_code_hash", None)
            d["requested_scopes"] = json.loads(d.pop("requested_scopes_json") or "[]")
            d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
            return d

    def list_nodes(self) -> List[Dict[str, Any]]:
        with self.store._connect() as conn:
            rows = conn.execute("SELECT * FROM gdpacs_node_registry ORDER BY updated_at DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["scopes"] = json.loads(d.pop("scopes_json") or "[]")
                d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
                out.append(d)
            return out

    def list_models(self) -> List[Dict[str, Any]]:
        with self.store._connect() as conn:
            rows = conn.execute("SELECT * FROM gdpacs_model_registry ORDER BY updated_at DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["architecture"] = json.loads(d.pop("architecture_json") or "{}")
                d["deployment_policy"] = json.loads(d.pop("deployment_policy_json") or "{}")
                d["authorized_nodes"] = json.loads(d.pop("authorized_nodes_json") or "[]")
                out.append(d)
            return out
