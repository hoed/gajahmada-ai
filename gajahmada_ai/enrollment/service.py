"""
GUNE Phases 3, 4, 6 & Lifecycle — Universal Node Enrollment Orchestrator (`GUNEService`).

Architecture policies:
- Enrollment Policy: AUTOMATIC (strictly eligibility-gated; automatic != blind trust)
- Contribution Policy: ALL — CAPABILITY-BASED
- Identity: Ed25519 (`NodeIdentity`)
- Credential Authority: GDPACS (`GDPACSService`)
- Node Registry: Authoritative `gdpacs_node_registry` + `gune_enrollments`
- Communication: Authenticated GIP/2.0 (`PeerDiscoveryRegistry`, `GIPProtocolValidator`)
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from gajahmada_ai.enrollment.capabilities import (
    CapabilityAssessor,
    CapabilityManifest,
)
from gajahmada_ai.enrollment.storage import GUNEPersistentStore, utc_now_iso
from gajahmada_ai.network.discovery import PeerDiscoveryRegistry, PeerTrustState
from gajahmada_ai.network.protocol import GIPMessage, GIPMessageType
from gajahmada_ai.security.crypto import NodeIdentity, _b64url_decode, canonical_json_bytes
from gajahmada_ai.security.gdpacs import CredentialType, GDPACSService, IdentityType
from gajahmada_ai.security.ssrf import validate_peer_url


GUNE_ENROLLMENT_STATES: Tuple[str, ...] = (
    "REQUESTED",
    "CHALLENGE_ISSUED",
    "IDENTITY_VERIFIED",
    "ASSESSMENT_PENDING",
    "QUARANTINED",
    "ELIGIBLE",
    "ACTIVE",
    "DEGRADED",
    "SUSPENDED",
    "REVOKED",
    "REJECTED",
)

SUPPORTED_RUNTIME_ENVIRONMENTS = frozenset({"vercel", "local", "server", "gpu_server", "cloud"})
SUPPORTED_GIP_VERSIONS = frozenset({"GIP/2.0"})
SUPPORTED_GDPACS_VERSIONS = frozenset({"1.0", "1.1"})
CANONICAL_UPSTREAM_REPO = "hoed/gajahmada-ai"
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:[-+][0-9A-Za-z.-]+)?$")

# Maps GIP message types to required node scope and capability operation
GIP_OPERATION_POLICY: Dict[str, Tuple[str, str]] = {
    GIPMessageType.GIP_IDENTITY.value: ("node:heartbeat", "gateway:gip"),
    GIPMessageType.GIP_DISCOVERY.value: ("node:discover", "gateway:discovery"),
    GIPMessageType.GIP_CAPABILITY.value: ("node:communication", "gateway:gip"),
    GIPMessageType.GIP_SYNC.value: ("node:knowledge:read", "knowledge:sync"),
    GIPMessageType.GIP_KNOWLEDGE.value: ("node:knowledge:read", "knowledge:retrieval"),
    GIPMessageType.GIP_VERIFY.value: ("node:communication", "gateway:gip"),
    GIPMessageType.GIP_TASK.value: ("node:inference", "inference:proxy"),
    GIPMessageType.GIP_CONSENSUS.value: ("node:communication", "gateway:gip"),
}


class GUNEEnrollmentError(ValueError):
    def __init__(self, code: str, message: str, *, http_status: int = 400):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.http_status = http_status


ALLOWED_FEDERATION_JOB_TYPES = frozenset({"health_ping", "capability_refresh"})

_JOB_PAYLOAD_ALLOWED_KEYS: Dict[str, set[str]] = {
    "health_ping": {"ping_id", "nonce", "requested_at"},
    "capability_refresh": {"reason", "include_runtime_probe"},
}


def validate_federation_job_contract(job_type: str, payload: Any) -> Tuple[str, Dict[str, Any]]:
    """Enforce Node 1 authoritative federation job allowlist and strict payload schemas."""
    clean_type = (job_type or "").strip().lower()
    if clean_type not in ALLOWED_FEDERATION_JOB_TYPES:
        raise GUNEEnrollmentError(
            "UNSUPPORTED_JOB_TYPE",
            f"Job type '{clean_type}' is not in authoritative allowlist {sorted(ALLOWED_FEDERATION_JOB_TYPES)}.",
            http_status=400,
        )
    if not isinstance(payload, dict):
        raise GUNEEnrollmentError("INVALID_JOB_PAYLOAD", "Job payload must be a JSON object.", http_status=400)
    allowed_keys = _JOB_PAYLOAD_ALLOWED_KEYS[clean_type]
    extra_keys = set(payload.keys()) - allowed_keys
    if extra_keys:
        raise GUNEEnrollmentError(
            "INVALID_JOB_PAYLOAD",
            f"Unexpected payload keys for '{clean_type}': {sorted(extra_keys)}.",
            http_status=400,
        )
    for k, v in payload.items():
        if v is not None and not isinstance(v, (str, int, float, bool)):
            raise GUNEEnrollmentError(
                "INVALID_JOB_PAYLOAD",
                f"Payload field '{k}' must be a scalar value.",
                http_status=400,
            )
    return clean_type, dict(payload)


def build_gune_challenge_payload(
    *,
    challenge_id: str,
    nonce: str,
    expires_at_epoch: float,
    node_id: str,
    deployment_id: str,
    issuer_node_id: str,
) -> bytes:
    """Deterministic domain-separated challenge message signed by the enrolling node's Ed25519 key."""
    return canonical_json_bytes(
        {
            "domain": "GAJAHMADA_GUNE_ENROLL_V1",
            "challenge_id": challenge_id,
            "nonce": nonce,
            "expires_at_epoch": round(float(expires_at_epoch), 3),
            "node_id": node_id,
            "deployment_id": deployment_id,
            "issuer_node_id": issuer_node_id,
        }
    )


def _is_valid_ed25519_node_id(node_id: str) -> bool:
    try:
        raw = _b64url_decode(node_id)
        return len(raw) == 32
    except Exception:
        return False


def _is_supported_software_version(ver: str) -> bool:
    m = _SEMVER_RE.match((ver or "").strip())
    if not m:
        return False
    major, minor, _patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return major == 2 and minor >= 0


class GUNEService:
    """
    Central GajahMada Universal Node Enrollment (GUNE) Orchestrator.
    Coordinates Ed25519 Identity, GDPACS, Node Registry, Capability Assessment, and GIP.
    """

    def __init__(
        self,
        *,
        gdpacs: GDPACSService,
        store: Optional[GUNEPersistentStore] = None,
        discovery: Optional[PeerDiscoveryRegistry] = None,
        authority_identity: Optional[NodeIdentity] = None,
        challenge_ttl_sec: int = 300,
        heartbeat_degraded_sec: int = 180,
        allow_local_endpoints: bool = False,
        github_metadata_verifier: Optional[Callable[[str, Optional[str]], bool]] = None,
    ):
        self.gdpacs = gdpacs
        self.authority_identity = authority_identity or gdpacs.authority_identity
        self.store = store or GUNEPersistentStore(db_path=gdpacs.credentials.db_path)
        self.discovery = discovery if discovery is not None else PeerDiscoveryRegistry()
        self.assessor = CapabilityAssessor()
        self.challenge_ttl_sec = max(30, int(challenge_ttl_sec))
        self.heartbeat_degraded_sec = max(30, int(heartbeat_degraded_sec))
        self.allow_local_endpoints = allow_local_endpoints
        self.github_metadata_verifier = github_metadata_verifier
        self._verifier = NodeIdentity(key_path=None)
        self.hydrate_gip_peers()

    # ── GIP Peer Hydration & Per-Operation Authorization ───────────────

    def hydrate_gip_peers(self) -> int:
        """Reload registered GUNE GIP peers from persistent storage into `PeerDiscoveryRegistry`."""
        count = 0
        with self.store.read_conn() as conn:
            rows = conn.execute("SELECT * FROM gune_gip_peers").fetchall()
        for r in rows:
            nid = r["node_id"]
            if int(r["revoked"]) == 1 or r["trust_state"] == "REVOKED":
                self.discovery.revoke_peer(nid)
                continue
            ep = str(r["endpoint"] or f"https://outbound-only.{nid[:12].lower()}.gune.invalid")
            ops = json.loads(r["authorized_operations_json"] or "[]")
            t_state = PeerTrustState(r["trust_state"]) if r["trust_state"] in PeerTrustState.__members__ else PeerTrustState.PENDING
            try:
                self.discovery.register_peer(
                    node_id=nid,
                    endpoint=ep,
                    node_name=r["node_name"],
                    capabilities=ops,
                    trust_state=t_state,
                )
                count += 1
            except PermissionError:
                pass
        return count

    def authorize_gip_message(
        self,
        msg: GIPMessage,
        *,
        raw_api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Enforce GDPACS + Capability-Based authorization for every GIP message from an enrolled node.
        A valid GIP connection/signature alone NEVER grants arbitrary operation privileges.
        """
        sender = msg.sender_node_id
        if sender == self.authority_identity.node_id:
            return {"authorized": True, "code": "SELF_AUTHORITY"}

        msg_type = msg.message_type.value if isinstance(msg.message_type, GIPMessageType) else str(msg.message_type)
        req_scope, req_op = GIP_OPERATION_POLICY.get(msg_type, ("node:communication", "gateway:gip"))

        # Write operations on knowledge require explicit node:knowledge:write + knowledge:contribute
        if msg_type == GIPMessageType.GIP_KNOWLEDGE.value and str(msg.payload.get("action") or "").lower() in (
            "write",
            "ingest",
            "contribute",
            "publish",
        ):
            req_scope, req_op = ("node:knowledge:write", "knowledge:contribute")

        with self.store.read_conn() as conn:
            enr = conn.execute("SELECT * FROM gune_enrollments WHERE node_id = ?", (sender,)).fetchone()
            peer = conn.execute("SELECT * FROM gune_gip_peers WHERE node_id = ?", (sender,)).fetchone()

        if enr is not None:
            if enr["state"] not in ("ACTIVE", "DEGRADED"):
                return {"authorized": False, "code": f"NODE_STATE_FORBIDDEN:{enr['state']}"}
            if peer is None or int(peer["revoked"]) == 1 or peer["trust_state"] != "TRUSTED":
                return {"authorized": False, "code": "GIP_PEER_NOT_TRUSTED"}

            auth_scopes = set(json.loads(enr["authorized_scopes_json"] or "[]"))
            if "node:communicate" in auth_scopes or "node:communication" in auth_scopes:
                auth_scopes.update(("node:communicate", "node:communication"))
            if req_scope not in auth_scopes:
                return {"authorized": False, "code": "GIP_SCOPE_DENIED", "required_scope": req_scope}

            auth_ops = set(json.loads(peer["authorized_operations_json"] or "[]"))
            if req_op not in auth_ops:
                return {"authorized": False, "code": "GIP_CAPABILITY_DENIED", "required_operation": req_op}

            # Verify active credential in GDPACS is not revoked/expired
            active_cid = enr["active_credential_id"]
            if not active_cid:
                return {"authorized": False, "code": "NO_ACTIVE_GDPACS_CREDENTIAL"}
            cred_meta = self.gdpacs.credentials.get_credential_metadata(active_cid)
            if cred_meta is None or cred_meta["status"] not in ("ACTIVE", "ROTATING"):
                return {"authorized": False, "code": "GDPACS_CREDENTIAL_INACTIVE"}
            if time.time() > float(cred_meta["expires_at_epoch"]):
                return {"authorized": False, "code": "GDPACS_CREDENTIAL_EXPIRED"}

            if raw_api_key:
                dec = self.gdpacs.authorize(
                    raw_api_key=raw_api_key,
                    required_scope=req_scope,
                    expected_owner_id=sender,
                )
                if not dec.allowed:
                    return {"authorized": False, "code": dec.reason}

            self.discovery.mark_verified_contact(sender, alive=True)
            return {"authorized": True, "code": "OK", "scope": req_scope, "operation": req_op}

        # Non-GUNE legacy manually-registered peer: fall back to PeerDiscoveryRegistry trust check
        if self.discovery.get_trust_state(sender) == PeerTrustState.TRUSTED:
            return {"authorized": True, "code": "LEGACY_TRUSTED_PEER"}
        return {"authorized": False, "code": "UNENROLLED_GIP_PEER"}

    # ── Phase 3 & 4: Enrollment Request & Challenge Issuance ───────────

    def request_enrollment(
        self,
        *,
        node_id: str,
        ed25519_pubkey: str,
        deployment_id: str,
        runtime_environment: str,
        software_version: str,
        gip_version: str = "GIP/2.0",
        gdpacs_version: str = "1.0",
        node_name: str = "gajahmada-fork-node",
        operator_id: Optional[str] = None,
        repository_url: Optional[str] = None,
        upstream_repo: str = CANONICAL_UPSTREAM_REPO,
        fork_repo: Optional[str] = None,
        git_commit_sha: Optional[str] = None,
        git_branch: Optional[str] = "main",
        build_id: Optional[str] = None,
        deployment_url: Optional[str] = None,
        key_version: int = 1,
        idempotency_key: Optional[str] = None,
        replace_deployment_signature: Optional[str] = None,
        rotation_certificate: Optional[Dict[str, Any]] = None,
        client_supplied_status: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Initiate automatic fork enrollment and issue a single-use Ed25519 challenge.
        Never trusts client-supplied `status=ACTIVE`.
        """
        if client_supplied_status and client_supplied_status.strip().upper() == "ACTIVE":
            raise GUNEEnrollmentError(
                "CLIENT_ACTIVE_STATUS_FORBIDDEN",
                "Client-supplied status='ACTIVE' is forbidden; activation is determined solely by Central policy.",
                http_status=400,
            )

        clean_node = (node_id or "").strip()
        clean_pub = (ed25519_pubkey or "").strip()
        clean_dep = (deployment_id or "").strip()
        clean_env = (runtime_environment or "").strip().lower()

        if not clean_node or clean_node != clean_pub or not _is_valid_ed25519_node_id(clean_node):
            raise GUNEEnrollmentError(
                "INVALID_NODE_IDENTITY",
                "node_id must equal ed25519_pubkey and encode a valid 32-byte Ed25519 public key.",
            )
        if clean_node == self.authority_identity.node_id:
            raise GUNEEnrollmentError(
                "CENTRAL_KEY_CLONE_FORBIDDEN",
                "Fork deployment must generate its own Ed25519 keypair, never reuse Central Node identity.",
                http_status=403,
            )
        if clean_node in self.authority_identity.revoked_node_ids or self.discovery.get_trust_state(clean_node) == PeerTrustState.REVOKED:
            raise GUNEEnrollmentError("REVOKED_IDENTITY", "This Ed25519 node identity has been revoked.", http_status=403)
        if not clean_dep or len(clean_dep) < 4 or len(clean_dep) > 128:
            raise GUNEEnrollmentError("INVALID_DEPLOYMENT_ID", "Valid deployment_id (4..128 chars) is required.")
        if clean_env not in SUPPORTED_RUNTIME_ENVIRONMENTS:
            raise GUNEEnrollmentError("UNSUPPORTED_RUNTIME", f"Unsupported runtime_environment '{clean_env}'.")
        if not _is_supported_software_version(software_version):
            raise GUNEEnrollmentError("INCOMPATIBLE_SOFTWARE_VERSION", f"Unsupported software_version '{software_version}' (requires 2.x).")
        if gip_version not in SUPPORTED_GIP_VERSIONS:
            raise GUNEEnrollmentError("INCOMPATIBLE_GIP_VERSION", f"Unsupported GIP version '{gip_version}'.")
        if gdpacs_version not in SUPPORTED_GDPACS_VERSIONS:
            raise GUNEEnrollmentError("INCOMPATIBLE_GDPACS_VERSION", f"Unsupported GDPACS compatibility version '{gdpacs_version}'.")

        clean_url: Optional[str] = None
        if deployment_url and deployment_url.strip():
            ok, validated = validate_peer_url(deployment_url.strip(), allow_local=self.allow_local_endpoints)
            if not ok:
                raise GUNEEnrollmentError("SSRF_INVALID_DEPLOYMENT_URL", f"Deployment URL rejected by SSRF guard: {validated}")
            clean_url = validated

        # Determine provenance tier (fork metadata is provenance only, never proof of ownership)
        prov_tier = "DECLARED_FORK"
        if fork_repo and self.github_metadata_verifier is not None:
            try:
                if self.github_metadata_verifier(fork_repo, git_commit_sha):
                    prov_tier = "METADATA_VERIFIED"
            except Exception:
                prov_tier = "DECLARED_FORK"

        now_iso = utc_now_iso()
        now_ep = time.time()
        exp_ep = round(now_ep + self.challenge_ttl_sec, 3)

        with self.store.transaction() as conn:
            # Handle optional authorized key rotation before checking duplicates
            if rotation_certificate:
                if not NodeIdentity.verify_rotation_certificate(rotation_certificate):
                    raise GUNEEnrollmentError("INVALID_ROTATION_CERTIFICATE", "Dual-signed Ed25519 rotation certificate is invalid.", http_status=403)
                old_nid = str(rotation_certificate["old_node_id"])
                new_nid = str(rotation_certificate["new_node_id"])
                if new_nid != clean_node:
                    raise GUNEEnrollmentError("ROTATION_TARGET_MISMATCH", "Rotation certificate new_node_id does not match enrolling node_id.")
                old_enr = conn.execute("SELECT * FROM gune_enrollments WHERE node_id = ?", (old_nid,)).fetchone()
                if old_enr is None or old_enr["state"] == "REVOKED":
                    raise GUNEEnrollmentError("ROTATION_SOURCE_INVALID", "Previous node_id not found or already revoked.", http_status=403)
                # Retire old identity key and transfer enrollment slot cleanly
                enr_id = old_enr["enrollment_id"]
                new_kv = max(int(old_enr["key_version"]) + 1, int(key_version))
                conn.execute(
                    """
                    INSERT INTO gune_identity_rotations
                        (rotation_id, enrollment_id, previous_node_id, new_node_id, new_ed25519_pubkey, key_version, rotation_certificate_json, rotated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (f"irot-{uuid.uuid4().hex[:10]}", enr_id, old_nid, clean_node, clean_pub, new_kv, json.dumps(rotation_certificate, sort_keys=True), now_iso),
                )
                conn.execute("UPDATE gdpacs_node_registry SET state = 'REVOKED', updated_at = ? WHERE node_id = ?", (now_iso, old_nid))
                conn.execute("UPDATE gune_gip_peers SET trust_state = 'REVOKED', revoked = 1, updated_at = ? WHERE node_id = ?", (now_iso, old_nid))
                self.discovery.revoke_peer(old_nid)
                conn.execute(
                    """
                    UPDATE gune_enrollments
                    SET node_id = ?, ed25519_pubkey = ?, key_version = ?, deployment_id = ?, state = 'CHALLENGE_ISSUED', updated_at = ?
                    WHERE enrollment_id = ?
                    """,
                    (clean_node, clean_pub, new_kv, clean_dep, now_iso, enr_id),
                )
                self.store.append_history(
                    conn,
                    enrollment_id=enr_id,
                    node_id=clean_node,
                    from_state=old_enr["state"],
                    to_state="CHALLENGE_ISSUED",
                    actor_id=clean_node,
                    reason="AUTHORIZED_KEY_ROTATION",
                    metadata={"previous_node_id": old_nid, "key_version": new_kv},
                )
            else:
                # Check idempotency key or existing node/deployment records
                existing_by_node = conn.execute("SELECT * FROM gune_enrollments WHERE node_id = ?", (clean_node,)).fetchone()
                existing_by_dep = conn.execute("SELECT * FROM gune_enrollments WHERE deployment_id = ?", (clean_dep,)).fetchone()

                if existing_by_dep is not None and existing_by_dep["node_id"] != clean_node:
                    raise GUNEEnrollmentError(
                        "DUPLICATE_DEPLOYMENT_ID",
                        f"deployment_id '{clean_dep}' is already bound to another node identity.",
                        http_status=409,
                    )

                if existing_by_node is not None:
                    cur_state = existing_by_node["state"]
                    if cur_state == "REVOKED":
                        raise GUNEEnrollmentError("REVOKED_IDENTITY", "Revoked node cannot re-enroll with the same key.", http_status=403)

                    if existing_by_node["deployment_id"] != clean_dep:
                        # Deployment replacement (e.g., new Vercel deployment ID for the same persistent Ed25519 node key!)
                        # Allowed to proceed into CHALLENGE_ISSUED because ownership of `clean_node` private key MUST be proven in `verify`!
                        enr_id = existing_by_node["enrollment_id"]
                        conn.execute(
                            """
                            UPDATE gune_enrollments
                            SET deployment_id = ?, deployment_url = ?, git_commit_sha = ?, build_id = ?,
                                software_version = ?, runtime_environment = ?, state = 'CHALLENGE_ISSUED', updated_at = ?
                            WHERE enrollment_id = ?
                            """,
                            (
                                clean_dep,
                                clean_url,
                                git_commit_sha,
                                build_id,
                                software_version,
                                clean_env,
                                now_iso,
                                enr_id,
                            ),
                        )
                        self.store.append_history(
                            conn,
                            enrollment_id=enr_id,
                            node_id=clean_node,
                            from_state=cur_state,
                            to_state="CHALLENGE_ISSUED",
                            actor_id=clean_node,
                            reason="DEPLOYMENT_REPLACEMENT_CHALLENGE",
                            metadata={"old_deployment_id": existing_by_node["deployment_id"], "new_deployment_id": clean_dep},
                        )
                    elif cur_state == "ACTIVE":
                        # Idempotent replay for already-ACTIVE node with same deployment_id: do NOT create duplicate node or duplicate credential!
                        if idempotency_key and existing_by_node["idempotency_key"] == idempotency_key:
                            return {
                                "enrollment_id": existing_by_node["enrollment_id"],
                                "node_id": clean_node,
                                "deployment_id": clean_dep,
                                "state": "ACTIVE",
                                "idempotent_replay": True,
                                "active_credential_id": existing_by_node["active_credential_id"],
                            }
                        raise GUNEEnrollmentError(
                            "DUPLICATE_ACTIVE_NODE",
                            "Node is already ACTIVE on this deployment_id. Use heartbeat or credential/renew.",
                            http_status=409,
                        )
                    else:
                        # Retry from REQUESTED / CHALLENGE_ISSUED / QUARANTINED / REJECTED / DEGRADED
                        enr_id = existing_by_node["enrollment_id"]
                        conn.execute(
                            """
                            UPDATE gune_enrollments
                            SET state = 'CHALLENGE_ISSUED', software_version = ?, deployment_url = ?,
                                runtime_environment = ?, fork_provenance_tier = ?, failure_code = NULL,
                                failure_reason = NULL, updated_at = ?
                            WHERE enrollment_id = ?
                            """,
                            (software_version, clean_url, clean_env, prov_tier, now_iso, enr_id),
                        )
                        self.store.append_history(
                            conn,
                            enrollment_id=enr_id,
                            node_id=clean_node,
                            from_state=cur_state,
                            to_state="CHALLENGE_ISSUED",
                            actor_id=clean_node,
                            reason="ENROLLMENT_RETRY_CHALLENGE",
                        )
                else:
                    enr_id = f"gune-{uuid.uuid4().hex[:12]}"
                    conn.execute(
                        """
                        INSERT INTO gune_enrollments (
                            enrollment_id, node_id, ed25519_pubkey, key_version, deployment_id,
                            operator_id, node_name, state, fork_provenance_tier, upstream_repo,
                            fork_repo, repository_url, git_commit_sha, git_branch, software_version,
                            build_id, deployment_url, runtime_environment, gip_version, gdpacs_version,
                            idempotency_key, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'CHALLENGE_ISSUED', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            enr_id,
                            clean_node,
                            clean_pub,
                            int(key_version),
                            clean_dep,
                            operator_id,
                            node_name,
                            prov_tier,
                            upstream_repo or CANONICAL_UPSTREAM_REPO,
                            fork_repo,
                            repository_url,
                            git_commit_sha,
                            git_branch,
                            software_version,
                            build_id,
                            clean_url,
                            clean_env,
                            gip_version,
                            gdpacs_version,
                            idempotency_key,
                            now_iso,
                            now_iso,
                        ),
                    )
                    self.store.append_history(
                        conn,
                        enrollment_id=enr_id,
                        node_id=clean_node,
                        from_state="REQUESTED",
                        to_state="CHALLENGE_ISSUED",
                        actor_id=clean_node,
                        reason="ENROLLMENT_REQUEST_ACCEPTED",
                        metadata={"deployment_id": clean_dep, "runtime": clean_env, "fork_provenance_tier": prov_tier},
                    )

            chal_id = f"gchal-{uuid.uuid4().hex[:12]}"
            nonce = secrets.token_urlsafe(32)
            conn.execute(
                """
                INSERT INTO gune_challenges (
                    challenge_id, enrollment_id, node_id, ed25519_pubkey, deployment_id,
                    nonce, issuer_node_id, issued_at_epoch, expires_at_epoch, consumed, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'ISSUED')
                """,
                (
                    chal_id,
                    enr_id,
                    clean_node,
                    clean_pub,
                    clean_dep,
                    nonce,
                    self.authority_identity.node_id,
                    now_ep,
                    exp_ep,
                ),
            )

        return {
            "enrollment_id": enr_id,
            "state": "CHALLENGE_ISSUED",
            "node_id": clean_node,
            "deployment_id": clean_dep,
            "fork_provenance_tier": prov_tier,
            "challenge": {
                "challenge_id": chal_id,
                "nonce": nonce,
                "expires_at_epoch": exp_ep,
                "intended_node_id": clean_node,
                "deployment_id": clean_dep,
                "issuer_node_id": self.authority_identity.node_id,
            },
        }

    # ── Phase 3, 4, 5 & 6: Challenge Verification, Assessment & Activation ──

    def verify_and_activate(
        self,
        *,
        enrollment_id: str,
        challenge_id: str,
        node_id: str,
        deployment_id: str,
        challenge_signature: str,
        capability_manifest: Dict[str, Any],
        hardware_attestation_verified: bool = False,
        allow_privileged_training: bool = False,
        allow_knowledge_write: bool = False,
        client_supplied_status: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Verify Ed25519 proof-of-possession, assess signed Capability Manifest,
        run AUTOMATIC eligibility policy, issue GDPACS NODE_API_KEY, register Node Registry & GIP peer,
        and return signed Enrollment Receipt.
        """
        if client_supplied_status and client_supplied_status.strip().upper() == "ACTIVE":
            raise GUNEEnrollmentError(
                "CLIENT_ACTIVE_STATUS_FORBIDDEN",
                "Client-supplied status='ACTIVE' is forbidden.",
                http_status=400,
            )

        now_ep = time.time()
        now_iso = utc_now_iso()

        # Step 1: Atomically consume challenge in its own transaction so failed attempts NEVER roll back consumption!
        failure_to_record: Optional[Tuple[str, str, int]] = None
        with self.store.transaction() as conn:
            chal = conn.execute("SELECT * FROM gune_challenges WHERE challenge_id = ?", (challenge_id,)).fetchone()
            enr = conn.execute("SELECT * FROM gune_enrollments WHERE enrollment_id = ?", (enrollment_id,)).fetchone()
            if chal is None or enr is None or chal["enrollment_id"] != enrollment_id:
                raise GUNEEnrollmentError("CHALLENGE_NOT_FOUND", "Enrollment challenge not found.", http_status=404)
            if int(chal["consumed"]) == 1 or chal["status"] != "ISSUED":
                raise GUNEEnrollmentError("CHALLENGE_REPLAY_DETECTED", "Enrollment challenge has already been used.", http_status=403)
            if now_ep > float(chal["expires_at_epoch"]):
                conn.execute("UPDATE gune_challenges SET consumed = 1, status = 'EXPIRED', consumed_at = ? WHERE challenge_id = ?", (now_iso, challenge_id))
                failure_to_record = ("CHALLENGE_EXPIRED", "Enrollment challenge has expired; request a new challenge.", 400)
            else:
                # Consume immediately before signature check
                conn.execute(
                    "UPDATE gune_challenges SET consumed = 1, status = 'CONSUMED', consumed_at = ? WHERE challenge_id = ?",
                    (now_iso, challenge_id),
                )

                if chal["node_id"] != node_id or enr["node_id"] != node_id:
                    self._record_failure(conn, enr, "NODE_ID_MISMATCH", "Challenge node_id mismatch.", to_state="REJECTED")
                    failure_to_record = ("NODE_ID_MISMATCH", "Challenge node_id does not match enrollment identity.", 403)
                elif chal["deployment_id"] != deployment_id or enr["deployment_id"] != deployment_id:
                    self._record_failure(conn, enr, "DEPLOYMENT_BINDING_MISMATCH", "Challenge deployment_id mismatch.", to_state="REJECTED")
                    failure_to_record = ("DEPLOYMENT_BINDING_MISMATCH", "Challenge deployment_id binding mismatch.", 403)
                else:
                    expected_msg = build_gune_challenge_payload(
                        challenge_id=challenge_id,
                        nonce=chal["nonce"],
                        expires_at_epoch=float(chal["expires_at_epoch"]),
                        node_id=node_id,
                        deployment_id=deployment_id,
                        issuer_node_id=chal["issuer_node_id"],
                    )
                    if not self._verifier.verify_message(expected_msg, challenge_signature, enr["ed25519_pubkey"]):
                        conn.execute("UPDATE gune_challenges SET status = 'FAILED' WHERE challenge_id = ?", (challenge_id,))
                        self._record_failure(conn, enr, "INVALID_ED25519_SIGNATURE", "Ed25519 proof-of-possession failed.", to_state="REJECTED")
                        failure_to_record = ("INVALID_ED25519_SIGNATURE", "Invalid Ed25519 challenge signature.", 403)
                    else:
                        conn.execute(
                            "UPDATE gune_enrollments SET state = 'ASSESSMENT_PENDING', fork_provenance_tier = 'RUNTIME_IDENTITY_VERIFIED', updated_at = ? WHERE enrollment_id = ?",
                            (now_iso, enrollment_id),
                        )
                        self.store.append_history(
                            conn,
                            enrollment_id=enrollment_id,
                            node_id=node_id,
                            from_state=enr["state"],
                            to_state="IDENTITY_VERIFIED",
                            actor_id=node_id,
                            reason="ED25519_PROOF_OF_POSSESSION_VERIFIED",
                        )
                        enr_dict = dict(enr)

        if failure_to_record is not None:
            f_code, f_msg, f_status = failure_to_record
            raise GUNEEnrollmentError(f_code, f_msg, http_status=f_status)

        # Step 2: Capability Manifest Assessment (Section 8 & 16)
        manifest = CapabilityManifest.from_dict(capability_manifest)
        assessment = self.assessor.assess_and_authorize(
            manifest,
            expected_node_id=node_id,
            runtime_environment=enr_dict["runtime_environment"],
            hardware_attestation_verified=hardware_attestation_verified,
            allow_privileged_training=allow_privileged_training,
            allow_knowledge_write=allow_knowledge_write,
        )
        if not assessment["valid"]:
            fail_state = "QUARANTINED" if assessment.get("quarantine") else "REJECTED"
            with self.store.transaction() as conn:
                cur_enr = conn.execute("SELECT * FROM gune_enrollments WHERE enrollment_id = ?", (enrollment_id,)).fetchone()
                self._record_failure(conn, cur_enr, assessment["code"], assessment["reason"], to_state=fail_state)
            raise GUNEEnrollmentError(assessment["code"], assessment["reason"], http_status=403 if fail_state == "REJECTED" else 422)

        auth_caps = assessment["authorized_capabilities"]
        auth_ops = assessment["authorized_operations"]
        auth_scopes = assessment["authorized_scopes"]
        require_approval = os.environ.get("GAJAHMADA_GUNE_REQUIRE_ADMIN_APPROVAL", "0").strip().lower() in ("1", "true", "yes")
        target_state = "QUARANTINED" if require_approval else "ACTIVE"
        issued_scopes = ["node:heartbeat"] if require_approval else list(auth_scopes)
        peer_trust = "PENDING" if require_approval else "TRUSTED"

        # Step 3: Register Authoritative Node & Deployment Records BEFORE issuing GDPACS credential
        # (prevents orphaned credentials and satisfies GDPACS active registry binding!)
        prev_cred_id = enr_dict.get("active_credential_id")
        with self.store.transaction() as conn:
            conn.execute("UPDATE gune_enrollments SET state = 'ELIGIBLE', updated_at = ? WHERE enrollment_id = ?", (now_iso, enrollment_id))
            conn.execute(
                """
                INSERT INTO gdpacs_node_registry (
                    node_id, ed25519_pubkey, algorithm_id, key_version, deployment_id,
                    state, scopes_json, last_heartbeat_at, metadata_json, created_at, updated_at
                ) VALUES (?, ?, 'ED25519', ?, ?, 'ACTIVE', ?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    ed25519_pubkey=excluded.ed25519_pubkey,
                    key_version=excluded.key_version,
                    deployment_id=excluded.deployment_id,
                    state='ACTIVE',
                    scopes_json=excluded.scopes_json,
                    last_heartbeat_at=excluded.last_heartbeat_at,
                    metadata_json=excluded.metadata_json,
                    updated_at=excluded.updated_at
                """,
                (
                    node_id,
                    enr_dict["ed25519_pubkey"],
                    int(enr_dict["key_version"]),
                    deployment_id,
                    json.dumps(auth_scopes),
                    now_iso,
                    json.dumps(
                        {
                            "enrollment_id": enrollment_id,
                            "runtime_environment": enr_dict["runtime_environment"],
                            "software_version": enr_dict["software_version"],
                            "fork_repo": enr_dict.get("fork_repo"),
                        },
                        sort_keys=True,
                    ),
                    now_iso,
                    now_iso,
                ),
            )
            conn.execute(
                """
                INSERT INTO gdpacs_deployment_authorizations (
                    deployment_id, environment, owner_identity_id, allowed_models_json, allowed_nodes_json, status, created_at, updated_at
                ) VALUES (?, ?, ?, '[]', ?, 'ACTIVE', ?, ?)
                ON CONFLICT(deployment_id) DO UPDATE SET
                    environment=excluded.environment,
                    owner_identity_id=excluded.owner_identity_id,
                    allowed_nodes_json=excluded.allowed_nodes_json,
                    status='ACTIVE',
                    updated_at=excluded.updated_at
                """,
                (deployment_id, enr_dict["runtime_environment"], node_id, json.dumps([node_id]), now_iso, now_iso),
            )

        # Step 4: Issue GDPACS NODE_API_KEY (rotate if same node_id, or revoke+issue fresh if key rotated to new node_id)
        if prev_cred_id:
            prev_meta = self.gdpacs.credentials.get_credential_metadata(prev_cred_id)
            if prev_meta is not None and prev_meta["owner_identity_id"] == node_id:
                try:
                    cred = self.gdpacs.credentials.rotate_credential(
                        prev_cred_id,
                        rotated_by=f"gune:{self.authority_identity.node_id[:12]}",
                        grace_period_sec=60,
                    )
                except Exception:
                    prev_meta = None
            else:
                if prev_meta is not None and prev_meta["status"] in ("ACTIVE", "ROTATING"):
                    self.gdpacs.credentials.revoke_credential(
                        prev_cred_id,
                        revoked_by=node_id,
                        reason="ED25519_KEY_ROTATION",
                    )
                prev_meta = None
            if prev_meta is None:
                cred = self.gdpacs.credentials.create_credential(
                    credential_type=CredentialType.NODE_API_KEY,
                    owner_identity_type=IdentityType.NODE,
                    owner_identity_id=node_id,
                    bound_resource_id=node_id,
                    scopes=issued_scopes,
                    issuer_identity=f"gune:{self.authority_identity.node_id[:12]}",
                    environment=enr_dict["runtime_environment"],
                    activate_immediately=True,
                )
        else:
            cred = self.gdpacs.credentials.create_credential(
                credential_type=CredentialType.NODE_API_KEY,
                owner_identity_type=IdentityType.NODE,
                owner_identity_id=node_id,
                bound_resource_id=node_id,
                scopes=issued_scopes,
                issuer_identity=f"gune:{self.authority_identity.node_id[:12]}",
                environment=enr_dict["runtime_environment"],
                activate_immediately=True,
            )

        # Step 5: Finalize persistent capability manifest, GIP peer, signed receipt, and ACTIVE state
        # (with compensating credential revocation if DB commit fails -> zero orphaned credentials!)
        comm_mode = "OUTBOUND_POLLING" if enr_dict["runtime_environment"] == "vercel" or not enr_dict.get("deployment_url") else "BIDIRECTIONAL_HTTPS"
        receipt_body = {
            "receipt_id": f"grcpt-{uuid.uuid4().hex[:12]}",
            "enrollment_id": enrollment_id,
            "node_id": node_id,
            "ed25519_pubkey": enr_dict["ed25519_pubkey"],
            "deployment_id": deployment_id,
            "runtime_environment": enr_dict["runtime_environment"],
            "upstream_repo": enr_dict["upstream_repo"],
            "fork_repo": enr_dict.get("fork_repo"),
            "fork_provenance_tier": "RUNTIME_IDENTITY_VERIFIED",
            "software_version": enr_dict["software_version"],
            "gip_version": enr_dict["gip_version"],
            "communication_mode": comm_mode,
            "credential_id": cred["credential_id"],
            "authorized_scopes": issued_scopes,
            "pending_scopes": auth_scopes if require_approval else [],
            "authorized_operations": auth_ops,
            "capability_id": manifest.capability_id,
            "capability_version": manifest.capability_version,
            "issuer_node_id": self.authority_identity.node_id,
            "state": target_state,
            "issued_at": now_iso,
        }
        receipt_sig = self.authority_identity.sign_message(canonical_json_bytes(receipt_body))

        try:
            with self.store.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO gune_capability_manifests (
                        capability_id, node_id, capability_version, manifest_json, manifest_sha256,
                        node_signature, verification_status, authorized_capabilities_json,
                        authorized_operations_json, assessed_by, assessed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(node_id, capability_version) DO UPDATE SET
                        manifest_json=excluded.manifest_json,
                        manifest_sha256=excluded.manifest_sha256,
                        node_signature=excluded.node_signature,
                        verification_status=excluded.verification_status,
                        authorized_capabilities_json=excluded.authorized_capabilities_json,
                        authorized_operations_json=excluded.authorized_operations_json,
                        assessed_at=excluded.assessed_at
                    """,
                    (
                        manifest.capability_id,
                        node_id,
                        int(manifest.capability_version),
                        json.dumps(manifest.to_dict(), sort_keys=True),
                        manifest.manifest_sha256(),
                        manifest.node_signature,
                        assessment["verification_status"],
                        json.dumps(auth_caps, sort_keys=True),
                        json.dumps(auth_ops),
                        self.authority_identity.node_id,
                        now_iso,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO gune_gip_peers (
                        node_id, deployment_id, endpoint, communication_mode, node_name, gip_version,
                        trust_state, authorized_operations_json, remote_verified_alive, last_seen_epoch, revoked, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, 0, ?)
                    ON CONFLICT(node_id) DO UPDATE SET
                        deployment_id=excluded.deployment_id,
                        endpoint=excluded.endpoint,
                        communication_mode=excluded.communication_mode,
                        node_name=excluded.node_name,
                        trust_state=excluded.trust_state,
                        authorized_operations_json=excluded.authorized_operations_json,
                        remote_verified_alive=1,
                        last_seen_epoch=excluded.last_seen_epoch,
                        revoked=0,
                        updated_at=excluded.updated_at
                    """,
                    (
                        node_id,
                        deployment_id,
                        enr_dict.get("deployment_url"),
                        comm_mode,
                        enr_dict["node_name"],
                        enr_dict["gip_version"],
                        peer_trust,
                        json.dumps(auth_ops),
                        now_ep,
                        now_iso,
                    ),
                )
                conn.execute(
                    "UPDATE gdpacs_node_registry SET active_credential_id = ?, state = ?, scopes_json = ?, updated_at = ? WHERE node_id = ?",
                    (cred["credential_id"], "ACTIVE" if not require_approval else "QUARANTINED", json.dumps(issued_scopes), now_iso, node_id),
                )
                conn.execute(
                    """
                    UPDATE gune_enrollments
                    SET state = ?, active_credential_id = ?, capability_id = ?, capability_version = ?,
                        authorized_capabilities_json = ?, authorized_scopes_json = ?, health_status = 'HEALTHY',
                        last_heartbeat_epoch = ?, missed_heartbeats = 0, receipt_json = ?, receipt_signature = ?,
                        updated_at = ?
                    WHERE enrollment_id = ?
                    """,
                    (
                        target_state,
                        cred["credential_id"],
                        manifest.capability_id,
                        int(manifest.capability_version),
                        json.dumps(auth_caps, sort_keys=True),
                        json.dumps(auth_scopes),
                        now_ep,
                        json.dumps(receipt_body, sort_keys=True),
                        receipt_sig,
                        now_iso,
                        enrollment_id,
                    ),
                )
                self.store.append_history(
                    conn,
                    enrollment_id=enrollment_id,
                    node_id=node_id,
                    from_state="ELIGIBLE",
                    to_state=target_state,
                    actor_id=self.authority_identity.node_id,
                    reason="ENROLLMENT_QUARANTINED_AWAITING_ADMIN_APPROVAL" if require_approval else "AUTOMATIC_ENROLLMENT_ACTIVATED",
                    metadata={"credential_id": cred["credential_id"], "scopes": issued_scopes, "communication_mode": comm_mode},
                )
        except Exception:
            self.gdpacs.credentials.revoke_credential(
                cred["credential_id"],
                revoked_by="gune_compensating_rollback",
                reason="ENROLLMENT_FINALIZATION_FAILED",
            )
            raise

        # Register into live GIP PeerDiscoveryRegistry
        peer_ep = enr_dict.get("deployment_url") or f"https://outbound-only.{node_id[:12].lower()}.gune.invalid"
        self.discovery.register_peer(
            node_id=node_id,
            endpoint=peer_ep,
            node_name=enr_dict["node_name"],
            capabilities=auth_ops,
            trust_state=PeerTrustState.PENDING if require_approval else PeerTrustState.TRUSTED,
        )
        self.discovery.mark_verified_contact(node_id, alive=True)

        signed_policy = self.gdpacs.authz.issue_signed_policy()
        signed_claims = (
            None
            if require_approval
            else self.gdpacs.authz.issue_signed_offline_claims(cred["credential_id"])
        )

        return {
            "enrollment_id": enrollment_id,
            "node_id": node_id,
            "deployment_id": deployment_id,
            "state": target_state,
            "authorized_scopes": issued_scopes,
            "credential": cred,  # One-time raw api_key returned ONLY here
            "enrollment_receipt": {"receipt": receipt_body, "signature": receipt_sig},
            "signed_policy": signed_policy,
            "signed_offline_claims": signed_claims,
        }

    def _record_failure(
        self,
        conn: Any,
        enr_row: Any,
        code: str,
        reason: str,
        *,
        to_state: str,
    ) -> None:
        now_iso = utc_now_iso()
        conn.execute(
            "UPDATE gune_enrollments SET state = ?, failure_code = ?, failure_reason = ?, updated_at = ? WHERE enrollment_id = ?",
            (to_state, code, reason, now_iso, enr_row["enrollment_id"]),
        )
        self.store.append_history(
            conn,
            enrollment_id=enr_row["enrollment_id"],
            node_id=enr_row["node_id"],
            from_state=enr_row["state"],
            to_state=to_state,
            actor_id="gune_policy",
            reason=f"{code}: {reason}",
        )

    # ── Phase 8 & Section 13: Heartbeat, Capabilities, Renewal & Lifecycle ──

    def record_heartbeat(
        self,
        *,
        node_id: str,
        deployment_id: str,
        raw_api_key: str,
        timestamp: float,
        signature: str,
        health_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        dec = self.gdpacs.authorize(
            raw_api_key=raw_api_key,
            required_scope="node:heartbeat",
            expected_owner_id=node_id,
        )
        if not dec.allowed:
            raise GUNEEnrollmentError(dec.reason, f"Heartbeat authorization failed: {dec.reason}", http_status=401)

        if abs(time.time() - float(timestamp)) > 300.0:
            raise GUNEEnrollmentError("HEARTBEAT_TIMESTAMP_SKEW", "Heartbeat timestamp outside +/-300s window.", http_status=400)

        hb_payload = canonical_json_bytes(
            {"domain": "GUNE_HEARTBEAT_V1", "node_id": node_id, "deployment_id": deployment_id, "timestamp": round(float(timestamp), 3)}
        )

        now_ep = time.time()
        now_iso = utc_now_iso()
        with self.store.transaction() as conn:
            enr = conn.execute("SELECT * FROM gune_enrollments WHERE node_id = ?", (node_id,)).fetchone()
            if enr is None:
                raise GUNEEnrollmentError("NODE_NOT_ENROLLED", "Node not found in GUNE registry.", http_status=404)
            if enr["deployment_id"] != deployment_id:
                raise GUNEEnrollmentError("DEPLOYMENT_MISMATCH", "Heartbeat deployment_id does not match active deployment.", http_status=403)
            if not self._verifier.verify_message(hb_payload, signature, enr["ed25519_pubkey"]):
                raise GUNEEnrollmentError("INVALID_HEARTBEAT_SIGNATURE", "Invalid Ed25519 heartbeat signature.", http_status=403)
            if enr["state"] not in ("ACTIVE", "DEGRADED"):
                raise GUNEEnrollmentError("NODE_NOT_OPERATIONAL", f"Node cannot heartbeat in state {enr['state']}.", http_status=403)

            next_state = "ACTIVE"
            if enr["state"] == "DEGRADED":
                self.store.append_history(
                    conn,
                    enrollment_id=enr["enrollment_id"],
                    node_id=node_id,
                    from_state="DEGRADED",
                    to_state="ACTIVE",
                    actor_id=node_id,
                    reason="HEARTBEAT_RECOVERED",
                )

            conn.execute(
                """
                UPDATE gune_enrollments
                SET state = ?, health_status = 'HEALTHY', last_heartbeat_epoch = ?, missed_heartbeats = 0, updated_at = ?
                WHERE node_id = ?
                """,
                (next_state, now_ep, now_iso, node_id),
            )
            conn.execute(
                "UPDATE gdpacs_node_registry SET last_heartbeat_at = ?, updated_at = ? WHERE node_id = ?",
                (now_iso, now_iso, node_id),
            )
            conn.execute(
                "UPDATE gune_gip_peers SET remote_verified_alive = 1, last_seen_epoch = ?, updated_at = ? WHERE node_id = ?",
                (now_ep, now_iso, node_id),
            )
            queued_jobs = [
                {
                    "job_id": r["job_id"],
                    "job_type": r["job_type"],
                    "payload": json.loads(r["payload_json"]),
                    "idempotency_key": r["idempotency_key"],
                }
                for r in conn.execute(
                    "SELECT * FROM gune_serverless_jobs WHERE target_node_id = ? AND status = 'QUEUED' ORDER BY created_at_epoch ASC LIMIT 10",
                    (node_id,),
                ).fetchall()
            ]
            for job in queued_jobs:
                conn.execute(
                    "UPDATE gune_serverless_jobs SET status = 'LEASED', leased_until_epoch = ? WHERE job_id = ?",
                    (now_ep + 120.0, job["job_id"]),
                )

        self.discovery.mark_verified_contact(node_id, alive=True)
        return {
            "node_id": node_id,
            "state": "ACTIVE",
            "health_status": "HEALTHY",
            "last_heartbeat_epoch": now_ep,
            "pending_jobs": queued_jobs,
        }

    def evaluate_stale_heartbeats(self, *, now_epoch: Optional[float] = None) -> List[str]:
        """Mark stale ACTIVE nodes as DEGRADED without ever auto-deleting them."""
        cur = now_epoch if now_epoch is not None else time.time()
        cutoff = cur - self.heartbeat_degraded_sec
        degraded_nodes: List[str] = []
        now_iso = utc_now_iso()
        with self.store.transaction() as conn:
            rows = conn.execute(
                "SELECT enrollment_id, node_id, last_heartbeat_epoch FROM gune_enrollments WHERE state = 'ACTIVE' AND last_heartbeat_epoch IS NOT NULL AND last_heartbeat_epoch < ?",
                (cutoff,),
            ).fetchall()
            for r in rows:
                nid = r["node_id"]
                degraded_nodes.append(nid)
                conn.execute(
                    "UPDATE gune_enrollments SET state = 'DEGRADED', health_status = 'STALE_HEARTBEAT', missed_heartbeats = missed_heartbeats + 1, updated_at = ? WHERE enrollment_id = ?",
                    (now_iso, r["enrollment_id"]),
                )
                conn.execute("UPDATE gune_gip_peers SET remote_verified_alive = 0, updated_at = ? WHERE node_id = ?", (now_iso, nid))
                self.store.append_history(
                    conn,
                    enrollment_id=r["enrollment_id"],
                    node_id=nid,
                    from_state="ACTIVE",
                    to_state="DEGRADED",
                    actor_id="gune_lifecycle_monitor",
                    reason="HEARTBEAT_TIMEOUT",
                )
                self.discovery.mark_verified_contact(nid, alive=False, error="HEARTBEAT_TIMEOUT")
        return degraded_nodes

    def update_capabilities(
        self,
        *,
        node_id: str,
        raw_api_key: str,
        capability_manifest: Dict[str, Any],
        hardware_attestation_verified: bool = False,
        allow_privileged_training: bool = False,
        allow_knowledge_write: bool = False,
    ) -> Dict[str, Any]:
        dec = self.gdpacs.authorize(raw_api_key=raw_api_key, required_scope="node:heartbeat", expected_owner_id=node_id)
        if not dec.allowed:
            raise GUNEEnrollmentError(dec.reason, f"Capability update unauthorized: {dec.reason}", http_status=401)

        with self.store.read_conn() as conn:
            enr = conn.execute("SELECT * FROM gune_enrollments WHERE node_id = ?", (node_id,)).fetchone()
        if enr is None:
            raise GUNEEnrollmentError("NODE_NOT_ENROLLED", "Node not found.", http_status=404)

        manifest = CapabilityManifest.from_dict(capability_manifest)
        if int(manifest.capability_version) <= int(enr["capability_version"]):
            raise GUNEEnrollmentError(
                "STALE_CAPABILITY_VERSION",
                f"capability_version ({manifest.capability_version}) must exceed current ({enr['capability_version']}).",
            )

        assessment = self.assessor.assess_and_authorize(
            manifest,
            expected_node_id=node_id,
            runtime_environment=enr["runtime_environment"],
            hardware_attestation_verified=hardware_attestation_verified,
            allow_privileged_training=allow_privileged_training,
            allow_knowledge_write=allow_knowledge_write,
        )
        now_iso = utc_now_iso()
        if not assessment["valid"]:
            if assessment.get("quarantine"):
                self.suspend_node(node_id=node_id, actor_id="gune_policy", reason=assessment["code"])
            raise GUNEEnrollmentError(assessment["code"], assessment["reason"], http_status=422)

        auth_caps = assessment["authorized_capabilities"]
        auth_ops = assessment["authorized_operations"]
        auth_scopes = assessment["authorized_scopes"]
        require_approval = os.environ.get("GAJAHMADA_GUNE_REQUIRE_ADMIN_APPROVAL", "0").strip().lower() in ("1", "true", "yes")
        target_state = "QUARANTINED" if require_approval else "ACTIVE"
        issued_scopes = ["node:heartbeat"] if require_approval else list(auth_scopes)
        peer_trust = "PENDING" if require_approval else "TRUSTED"

        with self.store.transaction() as conn:
            conn.execute(
                """
                INSERT INTO gune_capability_manifests (
                    capability_id, node_id, capability_version, manifest_json, manifest_sha256,
                    node_signature, verification_status, authorized_capabilities_json,
                    authorized_operations_json, assessed_by, assessed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    manifest.capability_id,
                    node_id,
                    int(manifest.capability_version),
                    json.dumps(manifest.to_dict(), sort_keys=True),
                    manifest.manifest_sha256(),
                    manifest.node_signature,
                    assessment["verification_status"],
                    json.dumps(auth_caps, sort_keys=True),
                    json.dumps(auth_ops),
                    self.authority_identity.node_id,
                    now_iso,
                ),
            )
            conn.execute(
                """
                UPDATE gune_enrollments
                SET capability_id = ?, capability_version = ?, authorized_capabilities_json = ?, authorized_scopes_json = ?, updated_at = ?
                WHERE node_id = ?
                """,
                (manifest.capability_id, int(manifest.capability_version), json.dumps(auth_caps, sort_keys=True), json.dumps(auth_scopes), now_iso, node_id),
            )
            conn.execute(
                "UPDATE gdpacs_node_registry SET scopes_json = ?, updated_at = ? WHERE node_id = ?",
                (json.dumps(auth_scopes), now_iso, node_id),
            )
            conn.execute(
                "UPDATE gune_gip_peers SET authorized_operations_json = ?, updated_at = ? WHERE node_id = ?",
                (json.dumps(auth_ops), now_iso, node_id),
            )
            # Sync active credential scopes in GDPACS (including capability downgrades!)
            active_cid = enr["active_credential_id"]
            if active_cid:
                conn.execute("DELETE FROM gdpacs_credential_scopes WHERE credential_id = ?", (active_cid,))
                for sc in auth_scopes:
                    conn.execute("INSERT INTO gdpacs_credential_scopes (credential_id, scope) VALUES (?, ?)", (active_cid, sc))
            self.store.append_history(
                conn,
                enrollment_id=enr["enrollment_id"],
                node_id=node_id,
                from_state=enr["state"],
                to_state=enr["state"],
                actor_id=node_id,
                reason="CAPABILITY_MANIFEST_UPDATED",
                metadata={"capability_version": manifest.capability_version, "scopes": auth_scopes},
            )

        self.hydrate_gip_peers()
        return {
            "node_id": node_id,
            "capability_version": manifest.capability_version,
            "authorized_scopes": auth_scopes,
            "authorized_operations": auth_ops,
            "authorized_capabilities": auth_caps,
        }

    def renew_node_credential(
        self,
        *,
        node_id: str,
        raw_api_key: str,
        grace_period_sec: int = 120,
    ) -> Dict[str, Any]:
        dec = self.gdpacs.authorize(raw_api_key=raw_api_key, required_scope="node:heartbeat", expected_owner_id=node_id)
        if not dec.allowed:
            raise GUNEEnrollmentError(dec.reason, f"Credential renewal unauthorized: {dec.reason}", http_status=401)

        with self.store.read_conn() as conn:
            enr = conn.execute("SELECT * FROM gune_enrollments WHERE node_id = ?", (node_id,)).fetchone()
        if enr is None or not enr["active_credential_id"]:
            raise GUNEEnrollmentError("NODE_NOT_ENROLLED", "Enrolled node or active credential not found.", http_status=404)

        rotated = self.gdpacs.credentials.rotate_credential(
            enr["active_credential_id"],
            rotated_by=node_id,
            grace_period_sec=grace_period_sec,
        )
        now_iso = utc_now_iso()
        with self.store.transaction() as conn:
            conn.execute("UPDATE gune_enrollments SET active_credential_id = ?, updated_at = ? WHERE node_id = ?", (rotated["credential_id"], now_iso, node_id))
            conn.execute("UPDATE gdpacs_node_registry SET active_credential_id = ?, updated_at = ? WHERE node_id = ?", (rotated["credential_id"], now_iso, node_id))
            self.store.append_history(
                conn,
                enrollment_id=enr["enrollment_id"],
                node_id=node_id,
                from_state=enr["state"],
                to_state=enr["state"],
                actor_id=node_id,
                reason="NODE_CREDENTIAL_ROTATED",
                metadata={"old_credential_id": enr["active_credential_id"], "new_credential_id": rotated["credential_id"]},
            )
        signed_claims = self.gdpacs.authz.issue_signed_offline_claims(rotated["credential_id"])
        return {"node_id": node_id, "credential": rotated, "signed_offline_claims": signed_claims}

    def suspend_node(self, *, node_id: str, actor_id: str, reason: str) -> Dict[str, Any]:
        now_iso = utc_now_iso()
        with self.store.transaction() as conn:
            enr = conn.execute("SELECT * FROM gune_enrollments WHERE node_id = ?", (node_id,)).fetchone()
            if enr is None:
                raise GUNEEnrollmentError("NODE_NOT_ENROLLED", "Node not found.", http_status=404)
            conn.execute("UPDATE gune_enrollments SET state = 'SUSPENDED', health_status = 'SUSPENDED', updated_at = ? WHERE node_id = ?", (now_iso, node_id))
            conn.execute("UPDATE gdpacs_node_registry SET state = 'SUSPENDED', updated_at = ? WHERE node_id = ?", (now_iso, node_id))
            conn.execute("UPDATE gune_gip_peers SET trust_state = 'PENDING', remote_verified_alive = 0, updated_at = ? WHERE node_id = ?", (now_iso, node_id))
            self.store.append_history(conn, enrollment_id=enr["enrollment_id"], node_id=node_id, from_state=enr["state"], to_state="SUSPENDED", actor_id=actor_id, reason=reason)
        if enr["active_credential_id"]:
            try:
                self.gdpacs.credentials.suspend_credential(enr["active_credential_id"], actor_id=actor_id, reason=reason)
            except Exception:
                pass
        try:
            self.discovery.set_trust_state(node_id, PeerTrustState.PENDING)
        except KeyError:
            pass
        self.gdpacs.authz.issue_signed_policy()
        return {"node_id": node_id, "state": "SUSPENDED", "reason": reason}

    def revoke_node(self, *, node_id: str, actor_id: str, reason: str) -> Dict[str, Any]:
        now_iso = utc_now_iso()
        with self.store.transaction() as conn:
            enr = conn.execute("SELECT * FROM gune_enrollments WHERE node_id = ?", (node_id,)).fetchone()
            if enr is None:
                raise GUNEEnrollmentError("NODE_NOT_ENROLLED", "Node not found.", http_status=404)
            conn.execute("UPDATE gune_enrollments SET state = 'REVOKED', health_status = 'REVOKED', updated_at = ? WHERE node_id = ?", (now_iso, node_id))
            conn.execute("UPDATE gdpacs_node_registry SET state = 'REVOKED', updated_at = ? WHERE node_id = ?", (now_iso, node_id))
            conn.execute("UPDATE gune_gip_peers SET trust_state = 'REVOKED', revoked = 1, remote_verified_alive = 0, updated_at = ? WHERE node_id = ?", (now_iso, node_id))
            self.store.append_history(conn, enrollment_id=enr["enrollment_id"], node_id=node_id, from_state=enr["state"], to_state="REVOKED", actor_id=actor_id, reason=reason)
        if enr["active_credential_id"]:
            try:
                self.gdpacs.credentials.revoke_credential(enr["active_credential_id"], revoked_by=actor_id, reason=reason)
            except Exception:
                pass
        self.discovery.revoke_peer(node_id)
        self.authority_identity.revoked_node_ids.add(node_id)
        self.gdpacs.authz.issue_signed_policy()
        return {"node_id": node_id, "state": "REVOKED", "reason": reason}

    def reactivate_node(self, *, node_id: str, admin_id: str, reason: str = "ADMIN_REACTIVATED") -> Dict[str, Any]:
        now_iso = utc_now_iso()
        with self.store.transaction() as conn:
            enr = conn.execute("SELECT * FROM gune_enrollments WHERE node_id = ?", (node_id,)).fetchone()
            if enr is None:
                raise GUNEEnrollmentError("NODE_NOT_ENROLLED", "Node not found.", http_status=404)
            if enr["state"] == "REVOKED":
                raise GUNEEnrollmentError("CANNOT_REACTIVATE_REVOKED", "Revoked identity requires key rotation & re-enrollment.", http_status=403)
            conn.execute("UPDATE gune_enrollments SET state = 'ACTIVE', health_status = 'HEALTHY', updated_at = ? WHERE node_id = ?", (now_iso, node_id))
            conn.execute("UPDATE gdpacs_node_registry SET state = 'ACTIVE', updated_at = ? WHERE node_id = ?", (now_iso, node_id))
            conn.execute("UPDATE gune_gip_peers SET trust_state = 'TRUSTED', revoked = 0, updated_at = ? WHERE node_id = ?", (now_iso, node_id))
            self.store.append_history(conn, enrollment_id=enr["enrollment_id"], node_id=node_id, from_state=enr["state"], to_state="ACTIVE", actor_id=admin_id, reason=reason)
        if enr["active_credential_id"]:
            try:
                self.gdpacs.credentials.activate_credential(enr["active_credential_id"], actor_id=admin_id)
            except Exception:
                pass
        self.hydrate_gip_peers()
        return {"node_id": node_id, "state": "ACTIVE"}

    # ── Durable Serverless Job Queue (Section 11.1 & 12.1) ─────────────

    def enqueue_serverless_job(
        self,
        *,
        target_node_id: str,
        job_type: str,
        payload: Dict[str, Any],
        idempotency_key: Optional[str] = None,
        strict_allowlist: bool = False,
    ) -> Dict[str, Any]:
        if strict_allowlist:
            clean_type, clean_payload = validate_federation_job_contract(job_type, payload)
        else:
            clean_type = (job_type or "").strip()
            clean_payload = dict(payload or {})
        idem = idempotency_key or f"jobidem-{uuid.uuid4().hex[:14]}"
        job_id = f"gjob-{uuid.uuid4().hex[:12]}"
        now_ep = time.time()
        with self.store.transaction() as conn:
            existing = conn.execute("SELECT * FROM gune_serverless_jobs WHERE idempotency_key = ?", (idem,)).fetchone()
            if existing is not None:
                return {"job_id": existing["job_id"], "status": existing["status"], "idempotent_replay": True}
            conn.execute(
                """
                INSERT INTO gune_serverless_jobs
                    (job_id, target_node_id, job_type, payload_json, status, idempotency_key, created_at_epoch)
                VALUES (?, ?, ?, ?, 'QUEUED', ?, ?)
                """,
                (job_id, target_node_id, clean_type, json.dumps(clean_payload, sort_keys=True), idem, now_ep),
            )
        return {
            "job_id": job_id,
            "target_node_id": target_node_id,
            "job_type": clean_type,
            "status": "QUEUED",
            "idempotency_key": idem,
        }

    def acknowledge_serverless_job(
        self,
        *,
        node_id: str,
        raw_api_key: str,
        job_id: str,
        result: Dict[str, Any],
        signature: str,
    ) -> Dict[str, Any]:
        dec = self.gdpacs.authorize(raw_api_key=raw_api_key, required_scope="node:heartbeat", expected_owner_id=node_id)
        if not dec.allowed:
            raise GUNEEnrollmentError(dec.reason, "Job acknowledgement unauthorized.", http_status=401)
        ack_msg = canonical_json_bytes({"domain": "GUNE_JOB_ACK_V1", "node_id": node_id, "job_id": job_id, "result": result})
        now_ep = time.time()
        with self.store.transaction() as conn:
            enr = conn.execute("SELECT ed25519_pubkey FROM gune_enrollments WHERE node_id = ?", (node_id,)).fetchone()
            job = conn.execute("SELECT * FROM gune_serverless_jobs WHERE job_id = ? AND target_node_id = ?", (job_id, node_id)).fetchone()
            if enr is None or job is None:
                raise GUNEEnrollmentError("JOB_NOT_FOUND", "Job not found for node.", http_status=404)
            if not self._verifier.verify_message(ack_msg, signature, enr["ed25519_pubkey"]):
                raise GUNEEnrollmentError("INVALID_JOB_ACK_SIGNATURE", "Invalid Ed25519 job ack signature.", http_status=403)
            if job["status"] == "ACKED":
                return {"job_id": job_id, "status": "ACKED", "idempotent_replay": True}
            conn.execute(
                "UPDATE gune_serverless_jobs SET status = 'ACKED', ack_signature = ?, result_json = ?, acked_at_epoch = ? WHERE job_id = ?",
                (signature, json.dumps(result, sort_keys=True), now_ep, job_id),
            )
        return {"job_id": job_id, "status": "ACKED", "idempotent_replay": False}

    def approve_node(
        self,
        *,
        node_id: str,
        admin_id: str,
        reason: str = "ADMIN_APPROVED_FEDERATION_NODE",
    ) -> Dict[str, Any]:
        """Promote a QUARANTINED/PENDING enrolled node to ACTIVE after verifying identity & PoP completion."""
        now_iso = utc_now_iso()
        with self.store.transaction() as conn:
            enr = conn.execute("SELECT * FROM gune_enrollments WHERE node_id = ?", (node_id,)).fetchone()
            if enr is None:
                raise GUNEEnrollmentError("NODE_NOT_FOUND", "Node not found.", http_status=404)
            cur_state = str(enr["state"])
            if cur_state not in ("QUARANTINED", "ASSESSMENT_PENDING", "ELIGIBLE", "SUSPENDED", "DEGRADED"):
                if cur_state == "ACTIVE":
                    return {
                        "node_id": node_id,
                        "state": "ACTIVE",
                        "authorized_scopes": json.loads(enr["authorized_scopes_json"] or "[]"),
                        "already_active": True,
                    }
                raise GUNEEnrollmentError(
                    "INVALID_APPROVAL_STATE",
                    f"Cannot approve node in state '{cur_state}'.",
                    http_status=409,
                )
            # Approval must NEVER bypass Ed25519 proof-of-possession or capability verification
            if not (enr["ed25519_pubkey"] and enr["capability_id"] and enr["active_credential_id"]):
                raise GUNEEnrollmentError(
                    "PROOF_OF_POSSESSION_REQUIRED",
                    "Node has not completed Ed25519 proof-of-possession and capability verification.",
                    http_status=409,
                )
            full_scopes = json.loads(enr["authorized_scopes_json"] or "[]")
            cred_id = enr["active_credential_id"]
            for sc in full_scopes:
                conn.execute(
                    "INSERT INTO gdpacs_credential_scopes (credential_id, scope) VALUES (?, ?) ON CONFLICT(credential_id, scope) DO NOTHING",
                    (cred_id, sc),
                )
            receipt_body = json.loads(enr["receipt_json"]) if enr["receipt_json"] else None
            if not isinstance(receipt_body, dict) or not receipt_body:
                raise GUNEEnrollmentError(
                    "RECEIPT_MISSING",
                    "Cannot approve node without a verified initial enrollment receipt.",
                    http_status=409,
                )

            active_issuer = str(getattr(self.authority_identity, "node_id", "") or "").strip()
            if not active_issuer:
                raise GUNEEnrollmentError(
                    "AUTHORITY_IDENTITY_UNAVAILABLE",
                    "Active authority Ed25519 identity is unavailable for receipt signing.",
                    http_status=503,
                )
            prev_issuer = str(receipt_body.get("issuer_node_id") or "").strip()
            if prev_issuer and prev_issuer != active_issuer:
                prev_keys = set(getattr(self.authority_identity, "previous_node_ids", []) or [])
                if prev_issuer not in prev_keys:
                    raise GUNEEnrollmentError(
                        "AUTHORITY_KEY_ROTATION_MISMATCH",
                        f"Initial receipt issuer '{prev_issuer}' does not match active authority '{active_issuer}' "
                        "and is not recorded in authority key rotation history.",
                        http_status=409,
                    )

            receipt_body["issuer_node_id"] = active_issuer
            receipt_body["state"] = "ACTIVE"
            receipt_body["authorized_scopes"] = full_scopes
            receipt_body["pending_scopes"] = []
            receipt_body["approved_at"] = now_iso
            receipt_body["approved_by"] = admin_id
            canonical_rcpt = canonical_json_bytes(receipt_body)
            receipt_sig = self.authority_identity.sign_message(canonical_rcpt)
            if not self.authority_identity.verify_message(canonical_rcpt, receipt_sig, active_issuer):
                raise GUNEEnrollmentError(
                    "RECEIPT_SIGNATURE_SELF_CHECK_FAILED",
                    "Generated ACTIVE enrollment receipt failed Ed25519 self-verification.",
                    http_status=500,
                )

            conn.execute(
                "UPDATE gdpacs_node_registry SET state = 'ACTIVE', scopes_json = ?, updated_at = ? WHERE node_id = ?",
                (json.dumps(full_scopes), now_iso, node_id),
            )
            conn.execute(
                "UPDATE gune_gip_peers SET trust_state = 'TRUSTED', revoked = 0, updated_at = ? WHERE node_id = ?",
                (now_iso, node_id),
            )
            conn.execute(
                "UPDATE gune_enrollments SET state = 'ACTIVE', health_status = 'HEALTHY', receipt_json = ?, receipt_signature = ?, updated_at = ? WHERE node_id = ?",
                (json.dumps(receipt_body, sort_keys=True), receipt_sig, now_iso, node_id),
            )
            self.store.append_history(
                conn,
                enrollment_id=enr["enrollment_id"],
                node_id=node_id,
                from_state=cur_state,
                to_state="ACTIVE",
                actor_id=admin_id,
                reason=reason,
                metadata={"unlocked_scopes": full_scopes, "receipt_issuer_node_id": active_issuer},
            )
        self.hydrate_gip_peers()
        return {
            "node_id": node_id,
            "previous_state": cur_state,
            "state": "ACTIVE",
            "authorized_scopes": full_scopes,
            "approved_by": admin_id,
            "enrollment_receipt": {"receipt": receipt_body, "signature": receipt_sig},
        }

    def get_serverless_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a single federation job record for Control Plane or target node inspection."""
        with self.store.read_conn() as conn:
            r = conn.execute("SELECT * FROM gune_serverless_jobs WHERE job_id = ?", (job_id,)).fetchone()
            if r is None:
                return None
            return {
                "job_id": r["job_id"],
                "target_node_id": r["target_node_id"],
                "job_type": r["job_type"],
                "payload": json.loads(r["payload_json"] or "{}"),
                "status": r["status"],
                "idempotency_key": r["idempotency_key"],
                "result": json.loads(r["result_json"]) if r["result_json"] else None,
                "created_at_epoch": r["created_at_epoch"],
                "leased_until_epoch": r["leased_until_epoch"],
                "acked_at_epoch": r["acked_at_epoch"],
            }

    def sweep_stale_nodes_and_leases(self, *, heartbeat_timeout_sec: float = 180.0) -> Dict[str, Any]:
        """Mark silent ACTIVE nodes as DEGRADED and requeue expired LEASED jobs back to QUEUED."""
        now_ep = time.time()
        now_iso = utc_now_iso()
        cutoff = now_ep - max(1.0, float(heartbeat_timeout_sec))
        degraded_nodes: List[str] = []
        requeued_jobs: List[str] = []
        with self.store.transaction() as conn:
            stale = conn.execute(
                "SELECT enrollment_id, node_id, missed_heartbeats FROM gune_enrollments "
                "WHERE state = 'ACTIVE' AND last_heartbeat_epoch IS NOT NULL AND last_heartbeat_epoch < ?",
                (cutoff,),
            ).fetchall()
            for r in stale:
                nid = str(r["node_id"])
                missed = int(r["missed_heartbeats"] or 0) + 1
                conn.execute(
                    "UPDATE gune_enrollments SET state = 'DEGRADED', health_status = 'STALE', missed_heartbeats = ?, updated_at = ? WHERE node_id = ?",
                    (missed, now_iso, nid),
                )
                self.store.append_history(
                    conn,
                    enrollment_id=r["enrollment_id"],
                    node_id=nid,
                    from_state="ACTIVE",
                    to_state="DEGRADED",
                    actor_id=f"reaper:{self.authority_identity.node_id[:12]}",
                    reason="HEARTBEAT_TIMEOUT",
                    metadata={"missed_heartbeats": missed, "heartbeat_timeout_sec": heartbeat_timeout_sec},
                )
                degraded_nodes.append(nid)

            expired = conn.execute(
                "SELECT job_id FROM gune_serverless_jobs WHERE status = 'LEASED' AND leased_until_epoch IS NOT NULL AND leased_until_epoch < ?",
                (now_ep,),
            ).fetchall()
            for jr in expired:
                jid = str(jr["job_id"])
                conn.execute(
                    "UPDATE gune_serverless_jobs SET status = 'QUEUED', leased_until_epoch = NULL WHERE job_id = ?",
                    (jid,),
                )
                requeued_jobs.append(jid)
        return {
            "degraded_nodes": degraded_nodes,
            "requeued_jobs": requeued_jobs,
            "checked_at": now_iso,
        }

    # ── Status, Receipt & History Queries (Never Exposes Raw Secrets) ──

    def get_node_status(self, node_id: str) -> Optional[Dict[str, Any]]:
        with self.store.read_conn() as conn:
            r = conn.execute("SELECT * FROM gune_enrollments WHERE node_id = ?", (node_id,)).fetchone()
            if r is None:
                return None
            cred_status = None
            if r["active_credential_id"]:
                cm = self.gdpacs.credentials.get_credential_metadata(r["active_credential_id"])
                cred_status = cm["status"] if cm else "MISSING"
            return self._format_enrollment_row(r, cred_status=cred_status)

    def list_enrolled_nodes(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.store.read_conn() as conn:
            rows = conn.execute("SELECT * FROM gune_enrollments ORDER BY updated_at DESC LIMIT ?", (int(limit),)).fetchall()
        out = []
        for r in rows:
            cred_status = None
            if r["active_credential_id"]:
                cm = self.gdpacs.credentials.get_credential_metadata(r["active_credential_id"])
                cred_status = cm["status"] if cm else "MISSING"
            out.append(self._format_enrollment_row(r, cred_status=cred_status))
        return out

    def get_enrollment_history(self, node_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self.store.read_conn() as conn:
            if node_id:
                rows = conn.execute(
                    "SELECT * FROM gune_enrollment_history WHERE node_id = ? ORDER BY created_at DESC LIMIT ?",
                    (node_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM gune_enrollment_history ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [
            {
                "history_id": r["history_id"],
                "enrollment_id": r["enrollment_id"],
                "node_id": r["node_id"],
                "from_state": r["from_state"],
                "to_state": r["to_state"],
                "actor_id": r["actor_id"],
                "reason": r["reason"],
                "metadata": json.loads(r["metadata_json"] or "{}"),
                "event_hash": r["event_hash"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def _format_enrollment_row(self, r: Any, *, cred_status: Optional[str]) -> Dict[str, Any]:
        caps = json.loads(r["authorized_capabilities_json"] or "{}")
        scopes = json.loads(r["authorized_scopes_json"] or "[]")
        receipt = json.loads(r["receipt_json"]) if r["receipt_json"] else None
        return {
            "enrollment_id": r["enrollment_id"],
            "node_id": r["node_id"],
            "ed25519_pubkey": r["ed25519_pubkey"],
            "key_version": r["key_version"],
            "deployment_id": r["deployment_id"],
            "operator_id": r["operator_id"],
            "node_name": r["node_name"],
            "state": r["state"],
            "fork_provenance_tier": r["fork_provenance_tier"],
            "upstream_repo": r["upstream_repo"],
            "fork_repo": r["fork_repo"],
            "repository_url": r["repository_url"],
            "git_commit_sha": r["git_commit_sha"],
            "git_branch": r["git_branch"],
            "software_version": r["software_version"],
            "gip_version": r["gip_version"],
            "gdpacs_version": r["gdpacs_version"],
            "runtime_environment": r["runtime_environment"],
            "deployment_url": r["deployment_url"],
            "capability_id": r["capability_id"],
            "capability_version": r["capability_version"],
            "authorized_capabilities": caps,
            "authorized_scopes": scopes,
            "credential_id": r["active_credential_id"],
            "credential_status": cred_status,
            "health_status": r["health_status"],
            "last_heartbeat_epoch": r["last_heartbeat_epoch"],
            "inference_available": "node:inference" in scopes,
            "knowledge_participation": "node:knowledge:read" in scopes,
            "training_eligible": "node:training:participate" in scopes,
            "revoked": r["state"] == "REVOKED",
            "failure_code": r["failure_code"],
            "failure_reason": r["failure_reason"],
            "enrollment_receipt": {"receipt": receipt, "signature": r["receipt_signature"]} if receipt else None,
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }
