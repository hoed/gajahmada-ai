"""
GDPACS Unified Authorization Service & Distributed Offline Policy Cache (`Phases 1 & 5` + GUNE `Phase 1`).

Implements:
- Canonical 6-stage pipeline:
  Authentication -> Identity Binding -> Authorization -> Scope Verification -> Resource Access -> Audit.
- Credential-type-aware scope resolution (`NODE_API_KEY` -> `node:*`, `MODEL_API_KEY` -> `model:*`,
  `SERVICE_API_KEY` -> `service:*`, `DEPLOYMENT_API_KEY` -> `deployment:*`, `ADMIN_API_KEY` -> `admin:*`)
  preventing scope confusion or privilege cross-over.
- Strict fail-closed registry binding: unknown or orphaned `NODE`, `MODEL`, `SERVICE`, or `DEPLOYMENT`
  identities are denied immediately.
- Ed25519-signed offline credential claims (`issue_signed_offline_claims`) + `DistributedAuthPolicyCache`
  rejecting raw unsigned claim dictionaries and enforcing issuer signature, resource binding, scope,
  expiration, policy version, and revocation freshness.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import time
from typing import Any, Dict, Optional, Set

from gajahmada_ai.security.crypto import NodeIdentity, canonical_json_bytes
from gajahmada_ai.security.gdpacs.credentials import (
    CREDENTIAL_TYPE_SCOPE_PREFIXES,
    CredentialType,
    GDPACSCredentialStore,
)


OPERATION_SCOPE_MAP: Dict[str, Dict[str, str]] = {
    "inference": {
        CredentialType.MODEL_API_KEY.value: "model:inference",
        CredentialType.NODE_API_KEY.value: "node:inference",
        CredentialType.SERVICE_API_KEY.value: "service:inference",
    },
    "inference:stream": {
        CredentialType.MODEL_API_KEY.value: "model:stream",
        CredentialType.NODE_API_KEY.value: "node:inference",
        CredentialType.SERVICE_API_KEY.value: "service:inference",
    },
    "inference:metadata": {
        CredentialType.MODEL_API_KEY.value: "model:metadata:read",
        CredentialType.NODE_API_KEY.value: "node:inference",
        CredentialType.SERVICE_API_KEY.value: "service:inference",
    },
    "inference:health": {
        CredentialType.MODEL_API_KEY.value: "model:health",
        CredentialType.NODE_API_KEY.value: "node:inference",
        CredentialType.SERVICE_API_KEY.value: "service:inference",
        CredentialType.DEPLOYMENT_API_KEY.value: "deployment:health",
    },
    "heartbeat": {
        CredentialType.NODE_API_KEY.value: "node:heartbeat",
        CredentialType.DEPLOYMENT_API_KEY.value: "deployment:health",
    },
    "discover": {
        CredentialType.NODE_API_KEY.value: "node:discover",
        CredentialType.SERVICE_API_KEY.value: "service:communicate",
    },
    "communicate": {
        CredentialType.NODE_API_KEY.value: "node:communication",
        CredentialType.SERVICE_API_KEY.value: "service:communicate",
    },
    "knowledge:read": {
        CredentialType.NODE_API_KEY.value: "node:knowledge:read",
        CredentialType.SERVICE_API_KEY.value: "service:knowledge",
    },
    "knowledge:write": {
        CredentialType.NODE_API_KEY.value: "node:knowledge:write",
        CredentialType.SERVICE_API_KEY.value: "service:knowledge",
    },
    "training:participate": {
        CredentialType.NODE_API_KEY.value: "node:training:participate",
    },
    "checkpoint:submit": {
        CredentialType.NODE_API_KEY.value: "node:checkpoint:submit",
    },
}


def resolve_scope_for_credential_type(credential_type: str, operation: str) -> Optional[str]:
    """Resolve the exact required scope for `(credential_type, operation)` without cross-type fallback."""
    op_map = OPERATION_SCOPE_MAP.get(operation)
    if not op_map:
        return None
    return op_map.get(credential_type)


def credential_type_from_token_prefix(raw_token: str) -> Optional[CredentialType]:
    if raw_token.startswith("gm_node_"):
        return CredentialType.NODE_API_KEY
    if raw_token.startswith("gm_model_"):
        return CredentialType.MODEL_API_KEY
    if raw_token.startswith("gm_service_"):
        return CredentialType.SERVICE_API_KEY
    if raw_token.startswith("gm_deploy_"):
        return CredentialType.DEPLOYMENT_API_KEY
    if raw_token.startswith("gm_admin_"):
        return CredentialType.ADMIN_API_KEY
    return None


class GDPACSAuthorizationService:
    """Central authorization, registry-binding verifier & signed policy/claim issuer for GDPACS."""

    def __init__(
        self,
        store: GDPACSCredentialStore,
        *,
        authority_identity: Optional[NodeIdentity] = None,
        offline_grace_sec: int = 900,
    ):
        self.store = store
        self.authority_identity = authority_identity or NodeIdentity(key_path=None)
        self.offline_grace_sec = max(60, int(offline_grace_sec))

    def _verify_active_registry_binding(
        self,
        *,
        credential_type: str,
        owner_identity_id: str,
        bound_resource_id: str,
    ) -> Optional[str]:
        """
        Enforce Section 9.2 Registry Binding (fail-closed):
        Every resource credential MUST correspond to an existing ACTIVE registry record.
        Returns `None` if valid, or an explicit error code string if missing/inactive.
        """
        with self.store._connect() as conn:
            if credential_type == CredentialType.NODE_API_KEY.value:
                node = conn.execute(
                    "SELECT state FROM gdpacs_node_registry WHERE node_id = ?",
                    (owner_identity_id,),
                ).fetchone()
                if node is None:
                    return "UNKNOWN_OR_ORPHANED_NODE"
                if node["state"] != "ACTIVE":
                    return f"NODE_NOT_ACTIVE:{node['state']}"
                return None

            if credential_type == CredentialType.MODEL_API_KEY.value:
                model_key = bound_resource_id or owner_identity_id
                model = conn.execute(
                    "SELECT status FROM gdpacs_model_registry WHERE model_id = ?",
                    (model_key,),
                ).fetchone()
                if model is None:
                    return "UNKNOWN_OR_ORPHANED_MODEL"
                if model["status"] != "ACTIVE":
                    return f"MODEL_NOT_ACTIVE:{model['status']}"
                return None

            if credential_type == CredentialType.SERVICE_API_KEY.value:
                svc_key = bound_resource_id or owner_identity_id
                svc = conn.execute(
                    "SELECT status FROM gdpacs_service_registry WHERE service_id = ?",
                    (svc_key,),
                ).fetchone()
                if svc is None:
                    return "UNKNOWN_OR_ORPHANED_SERVICE"
                if svc["status"] != "ACTIVE":
                    return f"SERVICE_NOT_ACTIVE:{svc['status']}"
                return None

            if credential_type == CredentialType.DEPLOYMENT_API_KEY.value:
                dep_key = bound_resource_id or owner_identity_id
                dep = conn.execute(
                    "SELECT status FROM gdpacs_deployment_authorizations WHERE deployment_id = ?",
                    (dep_key,),
                ).fetchone()
                if dep is None:
                    return "UNKNOWN_OR_ORPHANED_DEPLOYMENT"
                if dep["status"] != "ACTIVE":
                    return f"DEPLOYMENT_NOT_ACTIVE:{dep['status']}"
                return None

        return None

    def authorize(
        self,
        *,
        raw_token: str,
        required_scope: Optional[str] = None,
        operation: Optional[str] = None,
        expected_resource_id: Optional[str] = None,
        expected_owner_id: Optional[str] = None,
        from_query_param: bool = False,
        now_epoch: Optional[float] = None,
    ) -> Dict[str, Any]:
        if from_query_param:
            return {"authorized": False, "code": "QUERY_PARAM_CREDENTIAL_FORBIDDEN"}

        res = self.store.validate_token(
            raw_token,
            required_scope=None,  # Checked after credential-type scope resolution below
            expected_resource_id=expected_resource_id,
            expected_owner_id=expected_owner_id,
            now_epoch=now_epoch,
        )
        if not res.get("valid"):
            return {"authorized": False, **res}

        cred_type = str(res["credential_type"])
        expected_pfx = CREDENTIAL_TYPE_SCOPE_PREFIXES.get(CredentialType(cred_type), "")

        effective_scope = required_scope
        if operation and not effective_scope:
            effective_scope = resolve_scope_for_credential_type(cred_type, operation)
            if not effective_scope:
                return {
                    "authorized": False,
                    "code": "CREDENTIAL_TYPE_FORBIDDEN_FOR_OPERATION",
                    "credential_id": res["credential_id"],
                    "credential_type": cred_type,
                    "operation": operation,
                }

        if effective_scope:
            if expected_pfx and not effective_scope.startswith(expected_pfx):
                return {
                    "authorized": False,
                    "code": "SCOPE_CREDENTIAL_TYPE_MISMATCH",
                    "credential_id": res["credential_id"],
                    "credential_type": cred_type,
                    "required_scope": effective_scope,
                }
            scope_set = set(res.get("scopes") or [])
            if "node:communicate" in scope_set or "node:communication" in scope_set:
                scope_set.update(("node:communicate", "node:communication"))
            if effective_scope not in scope_set:
                return {
                    "authorized": False,
                    "code": "INSUFFICIENT_SCOPE",
                    "credential_id": res["credential_id"],
                    "required_scope": effective_scope,
                }

        # Enforce strict active registry binding (fail-closed on unknown or orphaned entities)
        reg_err = self._verify_active_registry_binding(
            credential_type=cred_type,
            owner_identity_id=res["owner_identity_id"],
            bound_resource_id=res["bound_resource_id"],
        )
        if reg_err is not None:
            return {
                "authorized": False,
                "code": reg_err,
                "credential_id": res["credential_id"],
            }

        return {"authorized": True, **res}

    def issue_signed_policy(self) -> Dict[str, Any]:
        """Generate an Ed25519-signed authorization policy snapshot for distributed/offline nodes."""
        now_ep = time.time()
        with self.store._lock, self.store._connect() as conn:
            ver_row = conn.execute("SELECT MAX(policy_version) AS mv FROM gdpacs_authorization_policy_versions").fetchone()
            next_ver = int(ver_row["mv"] or 0) + 1
            revoked_creds = [r["credential_id"] for r in conn.execute("SELECT credential_id FROM gdpacs_api_credentials WHERE status IN ('REVOKED', 'SUSPENDED', 'EXPIRED')").fetchall()]
            suspended_nodes = [r["node_id"] for r in conn.execute("SELECT node_id FROM gdpacs_node_registry WHERE state IN ('SUSPENDED', 'REVOKED', 'FAILED')").fetchall()]
            suspended_models = [r["model_id"] for r in conn.execute("SELECT model_id FROM gdpacs_model_registry WHERE status IN ('SUSPENDED', 'REVOKED', 'FAILED')").fetchall()]

            policy_body = {
                "policy_version": next_ver,
                "issued_at_epoch": now_ep,
                "offline_grace_sec": self.offline_grace_sec,
                "issuer_node_id": self.authority_identity.node_id,
                "algorithm_id": "ED25519",
                "revoked_credential_ids": sorted(revoked_creds),
                "suspended_nodes": sorted(suspended_nodes),
                "suspended_models": sorted(suspended_models),
            }
            canonical = canonical_json_bytes(policy_body)
            sig = self.authority_identity.sign_message(canonical)
            p_sha = hashlib.sha256(canonical).hexdigest()

            conn.execute(
                """
                INSERT INTO gdpacs_authorization_policy_versions
                    (policy_version, policy_json, policy_sha256, issuer_node_id, signature, algorithm_id, created_at)
                VALUES (?, ?, ?, ?, ?, 'ED25519', ?)
                """,
                (
                    next_ver,
                    json.dumps(policy_body, sort_keys=True),
                    p_sha,
                    self.authority_identity.node_id,
                    sig,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
        return {"policy": policy_body, "policy_sha256": p_sha, "signature": sig}

    def issue_signed_offline_claims(self, credential_id: str) -> Dict[str, Any]:
        """
        Issue an Ed25519-signed offline credential claim bundle bound to the current policy version.
        Cached claims are never trusted unless signed by `authority_identity`.
        """
        meta = self.store.get_credential_metadata(credential_id)
        if meta is None:
            raise ValueError(f"Credential '{credential_id}' not found.")
        if meta["status"] != "ACTIVE":
            raise ValueError(f"Credential '{credential_id}' is not ACTIVE (status={meta['status']}).")

        reg_err = self._verify_active_registry_binding(
            credential_type=meta["credential_type"],
            owner_identity_id=meta["owner_identity_id"],
            bound_resource_id=meta["bound_resource_id"],
        )
        if reg_err is not None:
            raise ValueError(f"Cannot issue offline claims for unbound/inactive resource: {reg_err}")

        with self.store._connect() as conn:
            ver_row = conn.execute("SELECT MAX(policy_version) AS mv FROM gdpacs_authorization_policy_versions").fetchone()
            cur_ver = int(ver_row["mv"] or 0)
        if cur_ver == 0:
            cur_ver = self.issue_signed_policy()["policy"]["policy_version"]

        claims = {
            "issuer_node_id": self.authority_identity.node_id,
            "algorithm_id": "ED25519",
            "credential_id": meta["credential_id"],
            "credential_type": meta["credential_type"],
            "owner_identity_type": meta["owner_identity_type"],
            "owner_identity_id": meta["owner_identity_id"],
            "bound_resource_id": meta["bound_resource_id"],
            "scopes": sorted(meta["scopes"]),
            "expires_at_epoch": float(meta["expires_at_epoch"]),
            "policy_version": cur_ver,
            "issued_at_epoch": time.time(),
        }
        sig = self.authority_identity.sign_message(canonical_json_bytes(claims))
        return {"claims": claims, "signature": sig}


class DistributedAuthPolicyCache:
    """
    Local node authorization cache supporting temporary offline operation within
    `offline_grace_sec` while strictly enforcing Ed25519 signatures on BOTH the
    policy snapshot AND the cached credential claims bundle.
    """

    def __init__(self, authority_pubkey_node_id: str):
        self.authority_pubkey_node_id = authority_pubkey_node_id
        self._verifier = NodeIdentity(key_path=None)
        self.policy_version: int = 0
        self.last_sync_epoch: float = 0.0
        self.offline_grace_sec: int = 0
        self.revoked_credential_ids: Set[str] = set()
        self.suspended_nodes: Set[str] = set()
        self.suspended_models: Set[str] = set()

    def sync_signed_policy(self, signed_bundle: Dict[str, Any]) -> Dict[str, Any]:
        policy = signed_bundle.get("policy")
        sig = str(signed_bundle.get("signature") or "")
        if not isinstance(policy, dict) or not sig:
            raise ValueError("Malformed signed policy bundle.")
        if policy.get("issuer_node_id") != self.authority_pubkey_node_id:
            raise ValueError("Policy issuer_node_id does not match trusted Central Control authority.")
        if not self._verifier.verify_message(canonical_json_bytes(policy), sig, self.authority_pubkey_node_id):
            raise ValueError("Invalid Ed25519 signature on authorization policy.")
        new_ver = int(policy.get("policy_version") or 0)
        if new_ver < self.policy_version:
            raise ValueError(f"Policy rollback rejected: version {new_ver} < cached {self.policy_version}.")

        self.policy_version = new_ver
        self.last_sync_epoch = float(policy.get("issued_at_epoch") or time.time())
        self.offline_grace_sec = int(policy.get("offline_grace_sec") or 0)
        self.revoked_credential_ids = set(policy.get("revoked_credential_ids") or [])
        self.suspended_nodes = set(policy.get("suspended_nodes") or [])
        self.suspended_models = set(policy.get("suspended_models") or [])
        return {"synced": True, "policy_version": self.policy_version, "revoked_count": len(self.revoked_credential_ids)}

    def validate_offline(
        self,
        *,
        signed_claims_bundle: Optional[Dict[str, Any]] = None,
        cached_credential_claims: Optional[Dict[str, Any]] = None,
        required_scope: Optional[str] = None,
        expected_resource_id: Optional[str] = None,
        now_epoch: Optional[float] = None,
    ) -> Dict[str, Any]:
        cur_ep = now_epoch if now_epoch is not None else time.time()
        if self.policy_version == 0:
            return {"authorized": False, "code": "NO_SYNCED_POLICY"}
        if (cur_ep - self.last_sync_epoch) > self.offline_grace_sec:
            return {"authorized": False, "code": "OFFLINE_GRACE_PERIOD_EXPIRED"}

        bundle = signed_claims_bundle if signed_claims_bundle is not None else cached_credential_claims
        if not isinstance(bundle, dict) or not isinstance(bundle.get("claims"), dict) or not bundle.get("signature"):
            return {"authorized": False, "code": "UNSIGNED_OFFLINE_CLAIMS_REJECTED"}

        claims = bundle["claims"]
        sig = str(bundle["signature"])
        if claims.get("issuer_node_id") != self.authority_pubkey_node_id:
            return {"authorized": False, "code": "UNTRUSTED_CLAIMS_ISSUER"}
        if not self._verifier.verify_message(canonical_json_bytes(claims), sig, self.authority_pubkey_node_id):
            return {"authorized": False, "code": "INVALID_OFFLINE_CLAIMS_SIGNATURE"}

        claim_policy_ver = int(claims.get("policy_version") or 0)
        if claim_policy_ver <= 0 or claim_policy_ver > self.policy_version:
            return {"authorized": False, "code": "CLAIMS_POLICY_VERSION_MISMATCH"}

        cred_id = str(claims.get("credential_id") or "")
        if not cred_id:
            return {"authorized": False, "code": "MISSING_CREDENTIAL_ID"}
        if cred_id in self.revoked_credential_ids:
            return {"authorized": False, "code": "CREDENTIAL_REVOKED_IN_POLICY"}
        if cur_ep > float(claims.get("expires_at_epoch") or 0.0):
            return {"authorized": False, "code": "CREDENTIAL_EXPIRED"}

        bound_res = str(claims.get("bound_resource_id") or "")
        if not bound_res:
            return {"authorized": False, "code": "MISSING_RESOURCE_BINDING"}
        if expected_resource_id and bound_res != expected_resource_id:
            return {"authorized": False, "code": "RESOURCE_BINDING_MISMATCH"}

        owner_type = claims.get("owner_identity_type")
        owner_id = str(claims.get("owner_identity_id") or "")
        if owner_type == "NODE" and owner_id in self.suspended_nodes:
            return {"authorized": False, "code": "NODE_SUSPENDED_IN_POLICY"}
        if owner_type == "MODEL" and (owner_id in self.suspended_models or bound_res in self.suspended_models):
            return {"authorized": False, "code": "MODEL_SUSPENDED_IN_POLICY"}

        cred_type = str(claims.get("credential_type") or "")
        scopes = set(claims.get("scopes") or [])
        if "node:communicate" in scopes or "node:communication" in scopes:
            scopes.update(("node:communicate", "node:communication"))
        if required_scope:
            try:
                pfx = CREDENTIAL_TYPE_SCOPE_PREFIXES[CredentialType(cred_type)]
                if not required_scope.startswith(pfx):
                    return {"authorized": False, "code": "SCOPE_CREDENTIAL_TYPE_MISMATCH"}
            except ValueError:
                return {"authorized": False, "code": "INVALID_CREDENTIAL_TYPE"}
            if required_scope not in scopes:
                return {"authorized": False, "code": "INSUFFICIENT_SCOPE"}

        return {"authorized": True, "code": "OK_OFFLINE_POLICY", "policy_version": self.policy_version}
