"""
GajahMada Universal Node Enrollment (GUNE) Package.
"""
from gajahmada_ai.enrollment.capabilities import (
    CAPABILITY_CATEGORIES,
    CapabilityAssessor,
    CapabilityManifest,
    CapabilityVerificationLevel,
    detect_local_capability_manifest,
)
from gajahmada_ai.enrollment.service import (
    CANONICAL_UPSTREAM_REPO,
    GUNE_ENROLLMENT_STATES,
    GUNEEnrollmentError,
    GUNEService,
    build_gune_challenge_payload,
)
from gajahmada_ai.enrollment.storage import GUNEPersistentStore, GUNEStorageError
from gajahmada_ai.enrollment.vercel_adapter import (
    ExternalCredentialVault,
    FileBackedVault,
    VercelNodeAdapter,
)

__all__ = [
    "CANONICAL_UPSTREAM_REPO",
    "CAPABILITY_CATEGORIES",
    "CapabilityAssessor",
    "CapabilityManifest",
    "CapabilityVerificationLevel",
    "ExternalCredentialVault",
    "FileBackedVault",
    "GUNEEnrollmentError",
    "GUNEPersistentStore",
    "GUNEService",
    "GUNEStorageError",
    "GUNE_ENROLLMENT_STATES",
    "VercelNodeAdapter",
    "build_gune_challenge_payload",
    "detect_local_capability_manifest",
]
