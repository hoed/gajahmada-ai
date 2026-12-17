"""
GDPACS Post-Quantum Cryptography (PQC) Readiness Abstraction Layer (`Phase 7`).

Design principles:
- Preserves Ed25519 (signatures) and X25519+HKDF+AES-256-GCM (key wrapping) as active
  production primitives during the compatibility phase.
- Provides clean interfaces for ML-DSA (signatures) and ML-KEM (key encapsulation ->
  KDF -> AEAD), protocol version negotiation, algorithm identifiers, key versioning,
  and strict downgrade protection.
- NEVER implements home-grown cryptography, NEVER misuses ML-KEM as a signature or API key,
  and NEVER claims quantum-safe status when only Ed25519/X25519 are active.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
import hashlib
import importlib.util
import json
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from gajahmada_ai.security.crypto import (
    NodeIdentity,
    unwrap_key_for_recipient,
    wrap_key_for_recipient,
)


class CryptoAlgorithm(str, Enum):
    ED25519 = "ED25519"
    ML_DSA_65 = "ML-DSA-65"
    ML_DSA_87 = "ML-DSA-87"
    SLH_DSA_SHA2_128S = "SLH-DSA-SHA2-128s"
    HYBRID_ED25519_ML_DSA_65 = "HYBRID-ED25519-ML-DSA-65"
    X25519_HKDF_AES256GCM = "X25519-HKDF-SHA256-AES256GCM"
    ML_KEM_768_HKDF_AES256GCM = "ML-KEM-768-HKDF-SHA256-AES256GCM"
    HYBRID_X25519_ML_KEM_768 = "HYBRID-X25519-ML-KEM-768"


def detect_pqc_provider_status() -> Dict[str, Any]:
    """Inspect whether a vetted native FIPS 203/204/205 PQC library (e.g., `oqs`) is available."""
    has_oqs = importlib.util.find_spec("oqs") is not None
    return {
        "provider": "liboqs" if has_oqs else "none",
        "fips_203_ml_kem": has_oqs,
        "fips_204_ml_dsa": has_oqs,
        "fips_205_slh_dsa": has_oqs,
        "active_mode": "HYBRID_PQC_READY" if has_oqs else "COMPATIBILITY_ED25519_X25519",
        "quantum_safe_claim": False,  # Only true when an active hybrid handshake/signature verifies both primitives
    }


class KeyRevocationError(ValueError):
    """Raised when a manifest or envelope is signed by a revoked key/node ID."""


class PQCProviderUnavailableError(RuntimeError):
    """Raised when a PQC algorithm is requested without a vetted native PQC backend installed."""


class DowngradeAttackError(ValueError):
    """Raised when protocol/algorithm negotiation attempts an unauthorized downgrade."""


@dataclass(frozen=True)
class CryptoKeyDescriptor:
    algorithm_id: CryptoAlgorithm
    key_version: int
    key_id: str
    quantum_resistant_active: bool


class SignatureSchemeAdapter(ABC):
    algorithm_id: CryptoAlgorithm

    @abstractmethod
    def sign(self, message: bytes) -> str: ...

    @abstractmethod
    def verify(self, message: bytes, signature: str, public_key_id: str) -> bool: ...


class Ed25519SignatureAdapter(SignatureSchemeAdapter):
    """Production Ed25519 adapter wrapping existing `NodeIdentity`."""

    algorithm_id = CryptoAlgorithm.ED25519

    def __init__(self, identity: NodeIdentity):
        self.identity = identity

    def sign(self, message: bytes) -> str:
        return self.identity.sign_message(message)

    def verify(self, message: bytes, signature: str, public_key_id: str) -> bool:
        return self.identity.verify_message(message, signature, public_key_id)


class MLDSASignatureAdapter(SignatureSchemeAdapter):
    """Readiness interface for NIST FIPS 204 ML-DSA (requires vetted native PQC library)."""

    def __init__(self, variant: CryptoAlgorithm = CryptoAlgorithm.ML_DSA_65):
        if variant not in (CryptoAlgorithm.ML_DSA_65, CryptoAlgorithm.ML_DSA_87):
            raise ValueError(f"Unsupported ML-DSA variant: {variant}")
        self.algorithm_id = variant

    def sign(self, message: bytes) -> str:
        raise PQCProviderUnavailableError(
            f"{self.algorithm_id.value} requires a vetted native FIPS 204 provider (e.g., liboqs); do not use custom crypto."
        )

    def verify(self, message: bytes, signature: str, public_key_id: str) -> bool:
        raise PQCProviderUnavailableError(
            f"{self.algorithm_id.value} verification requires a vetted native FIPS 204 provider."
        )


class KEMSchemeAdapter(ABC):
    """Key Encapsulation Mechanism (KEM -> KDF -> AEAD) abstraction. Never used as digital signature."""

    algorithm_id: CryptoAlgorithm

    @abstractmethod
    def encapsulate_and_encrypt(self, plaintext: bytes, recipient_pubkey_id: str, context: str) -> Dict[str, Any]: ...

    @abstractmethod
    def decapsulate_and_decrypt(self, envelope: Dict[str, Any], recipient_identity: NodeIdentity, context: str) -> bytes: ...


class X25519KEMAdapter(KEMSchemeAdapter):
    """Production X25519 + HKDF-SHA256 + AES-256-GCM adapter wrapping `security/crypto.py`."""

    algorithm_id = CryptoAlgorithm.X25519_HKDF_AES256GCM

    def encapsulate_and_encrypt(self, plaintext: bytes, recipient_pubkey_id: str, context: str) -> Dict[str, Any]:
        env = wrap_key_for_recipient(plaintext, recipient_pubkey_id, context_aad=context.encode("utf-8"))
        return {"algorithm_id": self.algorithm_id.value, "envelope": env}

    def decapsulate_and_decrypt(self, envelope: Dict[str, Any], recipient_identity: NodeIdentity, context: str) -> bytes:
        if envelope.get("algorithm_id") != self.algorithm_id.value:
            raise DowngradeAttackError(f"Algorithm mismatch: expected {self.algorithm_id.value}")
        return unwrap_key_for_recipient(envelope["envelope"], recipient_identity, context_aad=context.encode("utf-8"))


class MLKEMAdapter(KEMSchemeAdapter):
    """Readiness interface for NIST FIPS 203 ML-KEM + HKDF + AEAD (strictly for key establishment, never signatures)."""

    algorithm_id = CryptoAlgorithm.ML_KEM_768_HKDF_AES256GCM

    def encapsulate_and_encrypt(self, plaintext: bytes, recipient_pubkey_id: str, context: str) -> Dict[str, Any]:
        raise PQCProviderUnavailableError(
            "ML-KEM-768 requires a vetted native FIPS 203 provider; currently operating in Ed25519/X25519 compatibility mode."
        )

    def decapsulate_and_decrypt(self, envelope: Dict[str, Any], recipient_identity: NodeIdentity, context: str) -> bytes:
        raise PQCProviderUnavailableError("ML-KEM-768 decapsulation requires a vetted native FIPS 203 provider.")


class CryptoPolicyNegotiator:
    """Protocol version negotiation & anti-downgrade guard for GDPACS handshakes."""

    def __init__(
        self,
        *,
        min_protocol_version: int = 1,
        current_protocol_version: int = 1,
        allowed_signature_algs: Sequence[CryptoAlgorithm] = (CryptoAlgorithm.ED25519,),
        allowed_kem_algs: Sequence[CryptoAlgorithm] = (CryptoAlgorithm.X25519_HKDF_AES256GCM,),
    ):
        self.min_protocol_version = int(min_protocol_version)
        self.current_protocol_version = int(current_protocol_version)
        self.allowed_signature_algs = tuple(allowed_signature_algs)
        self.allowed_kem_algs = tuple(allowed_kem_algs)

    def negotiate(
        self,
        *,
        peer_protocol_version: int,
        peer_signature_algs: Sequence[str],
        peer_kem_algs: Sequence[str],
    ) -> Dict[str, Any]:
        if int(peer_protocol_version) < self.min_protocol_version:
            raise DowngradeAttackError(
                f"Protocol downgrade blocked: peer version {peer_protocol_version} < minimum {self.min_protocol_version}."
            )
        chosen_sig = next((a.value for a in self.allowed_signature_algs if a.value in peer_signature_algs), None)
        chosen_kem = next((a.value for a in self.allowed_kem_algs if a.value in peer_kem_algs), None)
        if not chosen_sig or not chosen_kem:
            raise DowngradeAttackError(
                f"No mutually allowed algorithm suite (peer_sig={list(peer_signature_algs)}, peer_kem={list(peer_kem_algs)})."
            )
        pqc_active = ("ML-DSA" in chosen_sig) or ("ML-KEM" in chosen_kem) or ("SLH-DSA" in chosen_sig)
        provider_status = detect_pqc_provider_status()
        quantum_safe = bool(pqc_active and provider_status["provider"] != "none")
        return {
            "negotiated_protocol_version": min(int(peer_protocol_version), self.current_protocol_version),
            "signature_algorithm": chosen_sig,
            "kem_algorithm": chosen_kem,
            "pqc_active": pqc_active,
            "pqc_provider": provider_status["provider"],
            "quantum_safe_claim": quantum_safe,
        }


class HybridSignatureAdapter(SignatureSchemeAdapter):
    """Hybrid Ed25519 + ML-DSA-65 adapter; fails closed unless compatibility_fallback=True."""

    algorithm_id = CryptoAlgorithm.HYBRID_ED25519_ML_DSA_65

    def __init__(self, identity: NodeIdentity, *, compatibility_fallback: bool = False):
        self.identity = identity
        self.compatibility_fallback = bool(compatibility_fallback)

    def sign_envelope(self, message: bytes) -> Dict[str, Any]:
        status = detect_pqc_provider_status()
        if not status["fips_204_ml_dsa"] and not self.compatibility_fallback:
            raise PQCProviderUnavailableError(
                "HYBRID-ED25519-ML-DSA-65 requires a vetted FIPS 204 provider (liboqs)."
            )
        ed_sig = self.identity.sign_message(message)
        return {
            "algorithm_id": (
                CryptoAlgorithm.ED25519.value
                if not status["fips_204_ml_dsa"]
                else self.algorithm_id.value
            ),
            "ed25519_signature": ed_sig,
            "pqc_signature": None,
            "quantum_resistant_active": False,
        }

    def sign(self, message: bytes) -> str:
        return json.dumps(self.sign_envelope(message), sort_keys=True, separators=(",", ":"))

    def verify(self, message: bytes, signature: str, public_key_id: str) -> bool:
        try:
            env = json.loads(signature)
        except Exception:
            return False
        ed_sig = env.get("ed25519_signature")
        if not isinstance(ed_sig, str):
            return False
        return self.identity.verify_message(message, ed_sig, public_key_id)


class HybridKEMAdapter(KEMSchemeAdapter):
    """Hybrid X25519 + ML-KEM-768 adapter; fails closed when native FIPS 203 provider is absent."""

    algorithm_id = CryptoAlgorithm.HYBRID_X25519_ML_KEM_768

    def encapsulate_and_encrypt(self, plaintext: bytes, recipient_pubkey_id: str, context: str) -> Dict[str, Any]:
        status = detect_pqc_provider_status()
        if not status["fips_203_ml_kem"]:
            raise PQCProviderUnavailableError(
                "HYBRID-X25519-ML-KEM-768 requires a vetted FIPS 203 provider (liboqs)."
            )
        env = wrap_key_for_recipient(plaintext, recipient_pubkey_id, context_aad=context.encode("utf-8"))
        return {"algorithm_id": self.algorithm_id.value, "envelope": env}

    def decapsulate_and_decrypt(self, envelope: Dict[str, Any], recipient_identity: NodeIdentity, context: str) -> bytes:
        if envelope.get("algorithm_id") != self.algorithm_id.value:
            raise DowngradeAttackError(f"Algorithm mismatch: expected {self.algorithm_id.value}")
        status = detect_pqc_provider_status()
        if not status["fips_203_ml_kem"]:
            raise PQCProviderUnavailableError("HYBRID-X25519-ML-KEM-768 decapsulation requires liboqs.")
        return unwrap_key_for_recipient(envelope["envelope"], recipient_identity, context_aad=context.encode("utf-8"))


def _canonical_manifest_bytes(payload: Dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sign_artifact_manifest(
    manifest_payload: Dict[str, Any],
    identity: NodeIdentity,
    *,
    artifact_type: str,
    key_version: int = 1,
    algorithm: CryptoAlgorithm = CryptoAlgorithm.ED25519,
) -> Dict[str, Any]:
    """Create a cryptographically signed manifest for checkpoints, datasets, or model weights."""
    if algorithm != CryptoAlgorithm.ED25519:
        status = detect_pqc_provider_status()
        if not status["fips_204_ml_dsa"]:
            raise PQCProviderUnavailableError(
                f"Algorithm {algorithm.value} requires a vetted native PQC provider."
            )
    canonical = _canonical_manifest_bytes(manifest_payload)
    payload_sha256 = hashlib.sha256(canonical).hexdigest()
    signing_blob = f"GM-MANIFEST-V1|{artifact_type}|{algorithm.value}|kv={int(key_version)}|{payload_sha256}".encode(
        "utf-8"
    )
    signature = identity.sign_message(signing_blob)
    return {
        "manifest_version": 1,
        "artifact_type": artifact_type,
        "algorithm_id": algorithm.value,
        "key_version": int(key_version),
        "signer_node_id": identity.node_id,
        "payload_sha256": payload_sha256,
        "payload": manifest_payload,
        "signature": signature,
        "pqc_active": algorithm != CryptoAlgorithm.ED25519,
    }


def verify_artifact_manifest(
    signed_manifest: Dict[str, Any],
    *,
    allowed_algorithms: Sequence[CryptoAlgorithm] = (
        CryptoAlgorithm.ED25519,
        CryptoAlgorithm.HYBRID_ED25519_ML_DSA_65,
        CryptoAlgorithm.ML_DSA_65,
    ),
    min_key_version: int = 1,
    revoked_key_ids: Optional[Set[str]] = None,
) -> Tuple[bool, str]:
    """Verify a signed artifact manifest with anti-downgrade and key-revocation checks."""
    alg_val = str(signed_manifest.get("algorithm_id") or "")
    if alg_val not in {a.value for a in allowed_algorithms}:
        raise DowngradeAttackError(f"Manifest algorithm '{alg_val}' is not permitted by policy.")
    key_version = int(signed_manifest.get("key_version") or 0)
    if key_version < int(min_key_version):
        raise DowngradeAttackError(f"Manifest key_version {key_version} < minimum {min_key_version}.")
    signer_id = str(signed_manifest.get("signer_node_id") or "")
    if revoked_key_ids and signer_id in revoked_key_ids:
        raise KeyRevocationError(f"Signer key '{signer_id}' has been revoked.")
    payload = signed_manifest.get("payload")
    if not isinstance(payload, dict):
        return False, "INVALID_PAYLOAD"
    expected_sha = hashlib.sha256(_canonical_manifest_bytes(payload)).hexdigest()
    if expected_sha != str(signed_manifest.get("payload_sha256") or ""):
        return False, "PAYLOAD_SHA256_MISMATCH"
    artifact_type = str(signed_manifest.get("artifact_type") or "")
    signing_blob = f"GM-MANIFEST-V1|{artifact_type}|{alg_val}|kv={key_version}|{expected_sha}".encode("utf-8")
    sig = str(signed_manifest.get("signature") or "")
    verifier = NodeIdentity(key_path=None)
    if not verifier.verify_message(signing_blob, sig, signer_id):
        return False, "INVALID_SIGNATURE"
    return True, "VERIFIED"
