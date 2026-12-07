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
from typing import Any, Dict, List, Optional, Sequence, Tuple

from gajahmada_ai.security.crypto import (
    NodeIdentity,
    unwrap_key_for_recipient,
    wrap_key_for_recipient,
)


class CryptoAlgorithm(str, Enum):
    ED25519 = "ED25519"
    ML_DSA_65 = "ML-DSA-65"
    ML_DSA_87 = "ML-DSA-87"
    HYBRID_ED25519_ML_DSA_65 = "HYBRID-ED25519-ML-DSA-65"
    X25519_HKDF_AES256GCM = "X25519-HKDF-SHA256-AES256GCM"
    ML_KEM_768_HKDF_AES256GCM = "ML-KEM-768-HKDF-SHA256-AES256GCM"
    HYBRID_X25519_ML_KEM_768 = "HYBRID-X25519-ML-KEM-768"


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
        pqc_active = ("ML-DSA" in chosen_sig) or ("ML-KEM" in chosen_kem)
        return {
            "negotiated_protocol_version": min(int(peer_protocol_version), self.current_protocol_version),
            "signature_algorithm": chosen_sig,
            "kem_algorithm": chosen_kem,
            "pqc_active": pqc_active,
            "quantum_safe_claim": False,  # Honest reporting: never claim quantum-safe without verified hybrid PQC
        }
