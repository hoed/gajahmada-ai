"""
GDPACS Unified Authorization Service & Distributed Offline Policy Cache (`Phases 1 & 5`).

Implements:
- Canonical 6-stage pipeline:
  Authentication -> Identity Binding -> Authorization -> Scope Verification -> Resource Access -> Audit.
- Rejects credentials passed via URL query parameters.
- Verifies credential validity, owner, resource binding, scope, expiration, revocation,
  and live node/model ACTIVE status.
- Signed Authorization Policy export (`Ed25519`) + `DistributedAuthPolicyCache` for
  graceful offline node validation with configurable grace period and revocation sync.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import time
from typing import Any, Dict, List, Optional, Set

from gajahmada_ai.security.crypto import NodeIdentity, canonical_json_bytes
from gajahmada_ai.security.gdpacs.credentials import GDPACSCredentialStore


class GDPACSAuthorizationService:
    """Central authorization & signed policy issuer for GDPACS."""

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

    def authorize(
        self,
        *,
        raw_token: str,
        required_scope: Optional[str] = None,
        expected_resource_id: Optional[str] = None,
        expected_owner_id: Optional[str] = None,
        from_query_param: bool = False,
        now_epoch: Optional[float] = None,
    ) -> Dict[str, Any]:
        if from_query_param:
            return {"authorized": False, "code": "QUERY_PARAM_CREDENTIAL_FORBIDDEN"}

        res = self.store.validate_token(
            raw_token,
            required_scope=required_scope,
            expected_resource_id=expected_resource_id,
            expected_owner_id=expected_owner_id,
            now_epoch=now_epoch,
        )
        if not res.get("valid"):
            return {"authorized": False, **res}

        # Verify live entity status (NODE or MODEL must be ACTIVE)
        owner_type = res["owner_identity_type"]
        owner_id = res["owner_identity_id"]
        with self.store._connect() as conn:
            if owner_type == "NODE":
                node = conn.execute("SELECT state FROM gdpacs_node_registry WHERE node_id = ?", (owner_id,)).fetchone()
                if node is not None and node["state"] != "ACTIVE":
                    return {"authorized": False, "code": f"NODE_NOT_ACTIVE:{node['state']}", "credential_id": res["credential_id"]}
            elif owner_type == "MODEL":
                model = conn.execute("SELECT status FROM gdpacs_model_registry WHERE model_id = ?", (owner_id,)).fetchone()
                if model is not None and model["status"] != "ACTIVE":
                    return {"authorized": False, "code": f"MODEL_NOT_ACTIVE:{model['status']}", "credential_id": res["credential_id"]}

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


class DistributedAuthPolicyCache:
    """
    Local node authorization cache supporting temporary offline operation within
    `offline_grace_sec` while strictly enforcing Ed25519 policy signatures,
    credential expiration, scope checks, and local revocation lists.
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
        cached_credential_claims: Dict[str, Any],
        required_scope: Optional[str] = None,
        now_epoch: Optional[float] = None,
    ) -> Dict[str, Any]:
        cur_ep = now_epoch if now_epoch is not None else time.time()
        if self.policy_version == 0:
            return {"authorized": False, "code": "NO_SYNCED_POLICY"}
        if (cur_ep - self.last_sync_epoch) > self.offline_grace_sec:
            return {"authorized": False, "code": "OFFLINE_GRACE_PERIOD_EXPIRED"}
        cred_id = str(cached_credential_claims.get("credential_id") or "")
        if cred_id in self.revoked_credential_ids:
            return {"authorized": False, "code": "CREDENTIAL_REVOKED_IN_POLICY"}
        if cur_ep > float(cached_credential_claims.get("expires_at_epoch") or 0.0):
            return {"authorized": False, "code": "CREDENTIAL_EXPIRED"}
        owner_type = cached_credential_claims.get("owner_identity_type")
        owner_id = str(cached_credential_claims.get("owner_identity_id") or "")
        if owner_type == "NODE" and owner_id in self.suspended_nodes:
            return {"authorized": False, "code": "NODE_SUSPENDED_IN_POLICY"}
        if owner_type == "MODEL" and owner_id in self.suspended_models:
            return {"authorized": False, "code": "MODEL_SUSPENDED_IN_POLICY"}
        scopes = set(cached_credential_claims.get("scopes") or [])
        if required_scope and required_scope not in scopes:
            return {"authorized": False, "code": "INSUFFICIENT_SCOPE"}
        return {"authorized": True, "code": "OK_OFFLINE_POLICY", "policy_version": self.policy_version}
