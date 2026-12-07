"""
GUNE Phase 5 — Signed Versioned Capability Manifest & Capability-Based Authorization (`ALL — CAPABILITY-BASED`).

7 Capability Categories:
  1. gateway    (api_communication, request_routing, gip_communication, node_discovery, heartbeat)
  2. knowledge  (knowledge_sync, retrieval, rag, knowledge_graph, approved_contribution)
  3. inference  (inference_proxy, remote_model_access, local_model_inference, model_health_reporting)
  4. compute    (cpu_available, ram_mb, gpu_available, vram_mb, storage_mb, runtime_compatible)
  5. training   (local_training, collaborative_eligible, federated_eligible, checkpoint_submission)
  6. recovery   (checkpoint_storage, recovery_support, durable_job_execution)
  7. blockchain (bitcoin_rpc_available, regtest_capable, anchoring_capable)

4 Verification Levels:
  - SELF_REPORTED
  - RUNTIME_VERIFIED
  - HARDWARE_VERIFIED
  - AUTHORIZED

Security invariant:
  Self-reported capabilities NEVER automatically grant privileged scopes.
  Serverless (`vercel`) deployments claiming permanent local GPU, continuous training,
  or durable local worker execution without an independently verified external worker
  are flagged as false declarations (`QUARANTINED`) or downgraded safely.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import os
import shutil
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from gajahmada_ai.security.crypto import NodeIdentity, canonical_json_bytes


class CapabilityVerificationLevel(str, Enum):
    SELF_REPORTED = "SELF_REPORTED"
    RUNTIME_VERIFIED = "RUNTIME_VERIFIED"
    HARDWARE_VERIFIED = "HARDWARE_VERIFIED"
    AUTHORIZED = "AUTHORIZED"


CAPABILITY_CATEGORIES: Tuple[str, ...] = (
    "gateway",
    "knowledge",
    "inference",
    "compute",
    "training",
    "recovery",
    "blockchain",
)


@dataclass
class CapabilityManifest:
    node_id: str
    capability_id: str
    capability_version: int
    supported_operations: List[str]
    hardware_profile: Dict[str, Any]
    supported_model_formats: List[str]
    network_limitations: Dict[str, Any]
    execution_limits: Dict[str, Any]
    categories: Dict[str, Dict[str, Any]]
    verification_status: str = CapabilityVerificationLevel.SELF_REPORTED.value
    last_assessment_timestamp: float = field(default_factory=lambda: round(time.time(), 3))
    node_signature: str = ""

    def signable_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "capability_id": self.capability_id,
            "capability_version": int(self.capability_version),
            "supported_operations": sorted(set(self.supported_operations)),
            "hardware_profile": self.hardware_profile,
            "supported_model_formats": sorted(set(self.supported_model_formats)),
            "network_limitations": self.network_limitations,
            "execution_limits": self.execution_limits,
            "categories": self.categories,
            "verification_status": self.verification_status,
            "last_assessment_timestamp": self.last_assessment_timestamp,
        }

    def manifest_sha256(self) -> str:
        return hashlib.sha256(canonical_json_bytes(self.signable_dict())).hexdigest()

    def sign(self, identity: NodeIdentity) -> "CapabilityManifest":
        self.node_id = identity.node_id
        self.node_signature = identity.sign_message(canonical_json_bytes(self.signable_dict()))
        return self

    def verify_signature(self, expected_pubkey_node_id: str) -> bool:
        if not self.node_signature or self.node_id != expected_pubkey_node_id:
            return False
        verifier = NodeIdentity(key_path=None)
        return verifier.verify_message(
            canonical_json_bytes(self.signable_dict()),
            self.node_signature,
            expected_pubkey_node_id,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {**self.signable_dict(), "node_signature": self.node_signature}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CapabilityManifest":
        return cls(
            node_id=str(data.get("node_id") or ""),
            capability_id=str(data.get("capability_id") or f"cap-{uuid.uuid4().hex[:10]}"),
            capability_version=int(data.get("capability_version") or 1),
            supported_operations=list(data.get("supported_operations") or []),
            hardware_profile=dict(data.get("hardware_profile") or {}),
            supported_model_formats=list(data.get("supported_model_formats") or []),
            network_limitations=dict(data.get("network_limitations") or {}),
            execution_limits=dict(data.get("execution_limits") or {}),
            categories=dict(data.get("categories") or {}),
            verification_status=str(data.get("verification_status") or CapabilityVerificationLevel.SELF_REPORTED.value),
            last_assessment_timestamp=float(data.get("last_assessment_timestamp") or time.time()),
            node_signature=str(data.get("node_signature") or ""),
        )


def detect_local_capability_manifest(
    identity: NodeIdentity,
    *,
    runtime_environment: Optional[str] = None,
    capability_version: int = 1,
    has_remote_inference_gateway: Optional[bool] = None,
    bitcoin_rpc_enabled: Optional[bool] = None,
) -> CapabilityManifest:
    """Detect honest local node capabilities without exaggerating serverless limits."""
    is_vercel = (runtime_environment or "").lower() == "vercel" or (
        runtime_environment is None and os.environ.get("VERCEL") == "1"
    )
    env_label = runtime_environment or ("vercel" if is_vercel else "local")

    cpu_cores = os.cpu_count() or 1
    ram_mb = 512 if is_vercel else 2048
    try:
        import psutil

        ram_mb = int(psutil.virtual_memory().total // (1024 * 1024))
    except Exception:
        pass

    storage_mb = 512
    try:
        usage = shutil.disk_usage("/tmp" if is_vercel else ".")
        storage_mb = int(usage.free // (1024 * 1024))
    except Exception:
        pass

    gpu_available = False
    gpu_name = None
    vram_mb = 0
    has_torch = False
    if not is_vercel:
        try:
            import torch  # type: ignore

            has_torch = True
            if torch.cuda.is_available():
                gpu_available = True
                idx = torch.cuda.current_device()
                props = torch.cuda.get_device_properties(idx)
                gpu_name = props.name
                vram_mb = int(props.total_memory // (1024 * 1024))
        except Exception:
            pass

    remote_gw = (
        bool(os.environ.get("GAJAHMADA_INFERENCE_URL", "").strip())
        if has_remote_inference_gateway is None
        else bool(has_remote_inference_gateway)
    )
    btc_enabled = (
        os.environ.get("GAJAHMADA_BITCOIN_ENABLED", "false").strip().lower() in ("1", "true", "yes")
        if bitcoin_rpc_enabled is None
        else bool(bitcoin_rpc_enabled)
    )

    categories: Dict[str, Dict[str, Any]] = {
        "gateway": {
            "api_communication": True,
            "request_routing": True,
            "gip_communication": True,
            "node_discovery": True,
            "heartbeat": True,
            "verification": CapabilityVerificationLevel.SELF_REPORTED.value,
        },
        "knowledge": {
            "knowledge_sync": True,
            "retrieval": True,
            "rag": True,
            "knowledge_graph": True,
            "approved_contribution": False,  # Requires explicit central authorization
            "verification": CapabilityVerificationLevel.SELF_REPORTED.value,
        },
        "inference": {
            "inference_proxy": True,
            "remote_model_access": remote_gw,
            "local_model_inference": bool((not is_vercel) and has_torch),
            "model_health_reporting": True,
            "verification": CapabilityVerificationLevel.SELF_REPORTED.value,
        },
        "compute": {
            "cpu_cores": cpu_cores,
            "ram_mb": ram_mb,
            "gpu_available": gpu_available,
            "gpu_name": gpu_name,
            "vram_mb": vram_mb,
            "storage_mb": storage_mb,
            "runtime_compatible": True,
            "verification": CapabilityVerificationLevel.SELF_REPORTED.value,
        },
        "training": {
            "local_training": bool((not is_vercel) and has_torch),
            "collaborative_eligible": bool((not is_vercel) and has_torch),
            "federated_eligible": bool((not is_vercel) and has_torch),
            "checkpoint_submission": False,  # Privileged: never self-granted
            "verification": CapabilityVerificationLevel.SELF_REPORTED.value,
        },
        "recovery": {
            "checkpoint_storage": not is_vercel,
            "recovery_support": not is_vercel,
            "durable_job_execution": not is_vercel,
            "verification": CapabilityVerificationLevel.SELF_REPORTED.value,
        },
        "blockchain": {
            "bitcoin_rpc_available": bool((not is_vercel) and btc_enabled),
            "regtest_capable": bool((not is_vercel) and btc_enabled),
            "anchoring_capable": bool((not is_vercel) and btc_enabled),
            "verification": CapabilityVerificationLevel.SELF_REPORTED.value,
        },
    }

    ops = [
        "gateway:api",
        "gateway:routing",
        "gateway:gip",
        "gateway:discovery",
        "gateway:heartbeat",
        "knowledge:retrieval",
        "knowledge:rag",
        "knowledge:sync",
        "inference:proxy",
        "inference:health",
    ]
    if remote_gw or ((not is_vercel) and has_torch):
        ops.append("inference:execute")
    if (not is_vercel) and has_torch:
        ops.extend(["training:local", "training:collaborative", "recovery:checkpoint"])
    if (not is_vercel) and btc_enabled:
        ops.append("blockchain:anchoring")

    manifest = CapabilityManifest(
        node_id=identity.node_id,
        capability_id=f"cap-{uuid.uuid4().hex[:12]}",
        capability_version=int(capability_version),
        supported_operations=sorted(set(ops)),
        hardware_profile={
            "cpu_cores": cpu_cores,
            "ram_mb": ram_mb,
            "gpu_available": gpu_available,
            "gpu_name": gpu_name,
            "vram_mb": vram_mb,
            "storage_mb": storage_mb,
            "runtime": env_label,
        },
        supported_model_formats=["safetensors", "gmweights"] if not is_vercel else ["remote_gateway_only"],
        network_limitations={
            "inbound_persistent_tcp": not is_vercel,
            "websocket_daemon": not is_vercel,
            "outbound_https": True,
            "serverless_ephemeral": is_vercel,
        },
        execution_limits={
            "max_function_duration_sec": 30 if is_vercel else 3600,
            "ephemeral_filesystem": is_vercel,
        },
        categories=categories,
    )
    return manifest.sign(identity)


class CapabilityAssessor:
    """
    Central capability verifier & scope deriver (`ALL — CAPABILITY-BASED`).
    Never trusts self-reported privileged claims without verification.
    """

    def assess_and_authorize(
        self,
        manifest: CapabilityManifest,
        *,
        expected_node_id: str,
        runtime_environment: str,
        hardware_attestation_verified: bool = False,
        allow_privileged_training: bool = False,
        allow_knowledge_write: bool = False,
    ) -> Dict[str, Any]:
        if not manifest.verify_signature(expected_node_id):
            return {
                "valid": False,
                "quarantine": False,
                "reject": True,
                "code": "INVALID_CAPABILITY_SIGNATURE",
                "reason": "Capability manifest signature failed Ed25519 verification.",
            }

        env = runtime_environment.strip().lower()
        is_serverless = env == "vercel"
        hw = manifest.hardware_profile or {}
        cats = manifest.categories or {}
        comp = cats.get("compute") or {}
        trn = cats.get("training") or {}
        rec = cats.get("recovery") or {}

        # Anti-spoofing: detect false declarations on Vercel serverless deployments
        claimed_gpu = bool(hw.get("gpu_available") or comp.get("gpu_available") or int(hw.get("vram_mb") or 0) > 0)
        claimed_local_train = bool(trn.get("local_training") or "training:local" in manifest.supported_operations)
        claimed_durable_local = bool(rec.get("durable_job_execution"))
        attached_verified_worker = bool(hw.get("verified_external_compute_worker") and hardware_attestation_verified)

        if is_serverless and (claimed_gpu or claimed_local_train or claimed_durable_local) and not attached_verified_worker:
            return {
                "valid": False,
                "quarantine": True,
                "reject": False,
                "code": "FALSE_SERVERLESS_CAPABILITY_DECLARATION",
                "reason": "Vercel serverless deployment declared local GPU/training/durable-worker capability without verified external worker.",
            }

        # Determine effective verification level
        if hardware_attestation_verified:
            ver_level = CapabilityVerificationLevel.HARDWARE_VERIFIED.value
        else:
            ver_level = CapabilityVerificationLevel.RUNTIME_VERIFIED.value

        # Build authorized capability set (downgrading any unverified privileged claims)
        auth_cats: Dict[str, Dict[str, Any]] = {
            "gateway": {
                "api_communication": True,
                "request_routing": True,
                "gip_communication": True,
                "node_discovery": True,
                "heartbeat": True,
                "verification": CapabilityVerificationLevel.AUTHORIZED.value,
            },
            "knowledge": {
                "knowledge_sync": bool((cats.get("knowledge") or {}).get("knowledge_sync", True)),
                "retrieval": bool((cats.get("knowledge") or {}).get("retrieval", True)),
                "rag": bool((cats.get("knowledge") or {}).get("rag", True)),
                "knowledge_graph": bool((cats.get("knowledge") or {}).get("knowledge_graph", True)),
                "approved_contribution": bool(allow_knowledge_write),
                "verification": CapabilityVerificationLevel.AUTHORIZED.value,
            },
            "inference": {
                "inference_proxy": bool((cats.get("inference") or {}).get("inference_proxy", True)),
                "remote_model_access": bool((cats.get("inference") or {}).get("remote_model_access", False)),
                "local_model_inference": bool((not is_serverless) and (cats.get("inference") or {}).get("local_model_inference", False)),
                "model_health_reporting": True,
                "verification": CapabilityVerificationLevel.AUTHORIZED.value,
            },
            "compute": {
                "cpu_cores": max(1, int(hw.get("cpu_cores") or comp.get("cpu_cores") or 1)),
                "ram_mb": max(128, int(hw.get("ram_mb") or comp.get("ram_mb") or 512)),
                "gpu_available": bool(claimed_gpu and hardware_attestation_verified and not is_serverless),
                "vram_mb": int(hw.get("vram_mb") or 0) if (hardware_attestation_verified and not is_serverless) else 0,
                "storage_mb": max(64, int(hw.get("storage_mb") or comp.get("storage_mb") or 256)),
                "runtime": env,
                "verification": ver_level,
            },
            "training": {
                "local_training": bool((not is_serverless) and claimed_local_train and (hardware_attestation_verified or allow_privileged_training)),
                "collaborative_eligible": bool((not is_serverless) and trn.get("collaborative_eligible") and allow_privileged_training),
                "federated_eligible": bool((not is_serverless) and trn.get("federated_eligible") and allow_privileged_training),
                "checkpoint_submission": bool((not is_serverless) and allow_privileged_training and hardware_attestation_verified),
                "verification": CapabilityVerificationLevel.AUTHORIZED.value if allow_privileged_training else ver_level,
            },
            "recovery": {
                "checkpoint_storage": bool((not is_serverless) and rec.get("checkpoint_storage", False)),
                "recovery_support": bool((not is_serverless) and rec.get("recovery_support", False)),
                "durable_job_execution": bool((not is_serverless) and rec.get("durable_job_execution", False)),
                "verification": ver_level,
            },
            "blockchain": {
                "bitcoin_rpc_available": bool((not is_serverless) and (cats.get("blockchain") or {}).get("bitcoin_rpc_available", False)),
                "regtest_capable": bool((not is_serverless) and (cats.get("blockchain") or {}).get("regtest_capable", False)),
                "anchoring_capable": bool((not is_serverless) and (cats.get("blockchain") or {}).get("anchoring_capable", False)),
                "verification": ver_level,
            },
        }

        # Derive authorized operations & strictly scoped GDPACS NODE_API_KEY scopes
        auth_ops: Set[str] = {
            "gateway:api",
            "gateway:routing",
            "gateway:gip",
            "gateway:discovery",
            "gateway:heartbeat",
        }
        scopes: Set[str] = {
            "node:heartbeat",
            "node:discover",
            "node:communication",
            "node:communicate",
        }

        if auth_cats["knowledge"]["retrieval"] or auth_cats["knowledge"]["knowledge_sync"]:
            auth_ops.update(("knowledge:retrieval", "knowledge:rag", "knowledge:sync"))
            scopes.add("node:knowledge:read")
        if auth_cats["knowledge"]["approved_contribution"]:
            auth_ops.add("knowledge:contribute")
            scopes.add("node:knowledge:write")

        if (
            auth_cats["inference"]["inference_proxy"]
            or auth_cats["inference"]["remote_model_access"]
            or auth_cats["inference"]["local_model_inference"]
        ):
            auth_ops.update(("inference:proxy", "inference:health"))
            scopes.add("node:inference")
            if auth_cats["inference"]["remote_model_access"] or auth_cats["inference"]["local_model_inference"]:
                auth_ops.add("inference:execute")

        if auth_cats["training"]["collaborative_eligible"] or auth_cats["training"]["local_training"]:
            auth_ops.append("training:participate") if isinstance(auth_ops, list) else auth_ops.add("training:participate")
            scopes.add("node:training:participate")
        if auth_cats["training"]["checkpoint_submission"]:
            auth_ops.add("training:checkpoint_submit")
            scopes.add("node:checkpoint:submit")

        if auth_cats["recovery"]["recovery_support"]:
            auth_ops.add("recovery:checkpoint")
        if auth_cats["blockchain"]["anchoring_capable"]:
            auth_ops.add("blockchain:anchoring")

        return {
            "valid": True,
            "quarantine": False,
            "reject": False,
            "verification_status": CapabilityVerificationLevel.AUTHORIZED.value,
            "authorized_capabilities": auth_cats,
            "authorized_operations": sorted(auth_ops),
            "authorized_scopes": sorted(scopes),
        }
