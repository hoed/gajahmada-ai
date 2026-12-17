"""
GajahMada Dynamic Pairing & API Credential System (GDPACS).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Any, Dict, Optional

from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.gdpacs.authorization import (
    DistributedAuthPolicyCache,
    GDPACSAuthorizationService,
    credential_type_from_token_prefix,
    resolve_scope_for_credential_type,
)
from gajahmada_ai.security.gdpacs.credentials import (
    ALL_CREDENTIAL_PREFIXES,
    CREDENTIAL_PREFIXES,
    CredentialType,
    GDPACSCredentialError,
    GDPACSCredentialStore,
    IdentityType,
    generate_api_token,
    hash_credential_token,
)
from gajahmada_ai.security.gdpacs.pairing import (
    ALLOWED_MODEL_SCOPES,
    ALLOWED_NODE_SCOPES,
    DEFAULT_NODE_SCOPES,
    GCIDPolicyEngine,
    GDPACSPairingAuthority,
    GDPACSPairingError,
    NODE_PAIRING_STATES,
    build_node_challenge_message,
)
from gajahmada_ai.security.gdpacs.pqc import (
    CryptoAlgorithm,
    CryptoPolicyNegotiator,
    DowngradeAttackError,
    Ed25519SignatureAdapter,
    HybridKEMAdapter,
    HybridSignatureAdapter,
    KeyRevocationError,
    MLDSASignatureAdapter,
    MLKEMAdapter,
    PQCProviderUnavailableError,
    PersistentPQCKeyManager,
    X25519KEMAdapter,
    detect_pqc_provider_status,
    sign_artifact_manifest,
    verify_artifact_manifest,
)


@dataclass(frozen=True)
class AuthorizationDecision:
    allowed: bool
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)


class GDPACSService:
    """Facade combining Credential Store, Pairing Authority, Authorization Service, and PQC Negotiator."""

    def __init__(
        self,
        *,
        db_path: str = "./knowledge_store/gdpacs.db",
        authority_identity: Optional[NodeIdentity] = None,
        auto_approve_least_privilege_nodes: bool = False,
        offline_grace_sec: int = 900,
        shared_store: Optional[Any] = None,
    ):
        self.enabled = os.environ.get("GAJAHMADA_GDPACS_ENABLED", "true").strip().lower() not in ("0", "false", "no")
        self.authority_identity = authority_identity or NodeIdentity(key_path=None)
        self.credentials = GDPACSCredentialStore(db_path=db_path, shared_store=shared_store)
        self.pairing = GDPACSPairingAuthority(
            self.credentials,
            authority_identity=self.authority_identity,
            auto_approve_least_privilege_nodes=auto_approve_least_privilege_nodes,
        )
        self.authz = GDPACSAuthorizationService(
            self.credentials,
            authority_identity=self.authority_identity,
            offline_grace_sec=offline_grace_sec,
        )
        self.pqc_negotiator = CryptoPolicyNegotiator()

    def authorize(
        self,
        *,
        raw_api_key: str,
        required_scope: Optional[str] = None,
        operation: Optional[str] = None,
        model_id: Optional[str] = None,
        expected_resource_id: Optional[str] = None,
        expected_owner_id: Optional[str] = None,
        from_query_param: bool = False,
        now_epoch: Optional[float] = None,
    ) -> AuthorizationDecision:
        res = self.authz.authorize(
            raw_token=raw_api_key,
            required_scope=required_scope,
            operation=operation,
            expected_resource_id=expected_resource_id or model_id,
            expected_owner_id=expected_owner_id,
            from_query_param=from_query_param,
            now_epoch=now_epoch,
        )
        allowed = bool(res.get("authorized"))
        reason = "OK" if allowed else str(res.get("code") or res.get("error") or "UNAUTHORIZED")
        return AuthorizationDecision(allowed=allowed, reason=reason, details=res)

    def status_summary(self) -> Dict[str, Any]:
        nodes = self.pairing.list_nodes()
        models = self.pairing.list_models()
        creds = self.credentials.list_credentials()
        with self.credentials._connect() as conn:
            pending_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM gdpacs_pairing_requests WHERE state IN ('APPROVAL_PENDING', 'CHALLENGE_PENDING', 'ENROLLMENT_REQUESTED', 'IDENTITY_VERIFIED', 'POLICY_CHECK')"
                ).fetchone()["c"]
            )
        return {
            "enabled": self.enabled,
            "authority_node_id": self.authority_identity.node_id,
            "active_nodes": sum(1 for n in nodes if n.get("state") == "ACTIVE"),
            "total_nodes": len(nodes),
            "active_models": sum(1 for m in models if m.get("status") == "ACTIVE"),
            "total_models": len(models),
            "active_credentials": sum(1 for c in creds if c.get("status") == "ACTIVE"),
            "total_credentials": len(creds),
            "pending_pairing_requests": pending_cnt,
            "crypto_mode": "ED25519_X25519_COMPATIBILITY",
            "pqc_readiness": "INTERFACE_READY_NOT_QUANTUM_SAFE",
            "gqsa_pqc": detect_pqc_provider_status(),
        }


__all__ = [
    "ALL_CREDENTIAL_PREFIXES",
    "ALLOWED_MODEL_SCOPES",
    "ALLOWED_NODE_SCOPES",
    "CREDENTIAL_PREFIXES",
    "CredentialType",
    "CryptoAlgorithm",
    "CryptoPolicyNegotiator",
    "DEFAULT_NODE_SCOPES",
    "DistributedAuthPolicyCache",
    "DowngradeAttackError",
    "Ed25519SignatureAdapter",
    "GCIDPolicyEngine",
    "GDPACSAuthorizationService",
    "GDPACSCredentialError",
    "GDPACSCredentialStore",
    "GDPACSPairingAuthority",
    "GDPACSPairingError",
    "GDPACSService",
    "HybridKEMAdapter",
    "HybridSignatureAdapter",
    "IdentityType",
    "KeyRevocationError",
    "MLDSASignatureAdapter",
    "MLKEMAdapter",
    "NODE_PAIRING_STATES",
    "PQCProviderUnavailableError",
    "PersistentPQCKeyManager",
    "X25519KEMAdapter",
    "build_node_challenge_message",
    "credential_type_from_token_prefix",
    "detect_pqc_provider_status",
    "generate_api_token",
    "hash_credential_token",
    "resolve_scope_for_credential_type",
    "sign_artifact_manifest",
    "verify_artifact_manifest",
]
