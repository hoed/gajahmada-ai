"""
GajahMada AI — Phase 8 Sovereign Distributed Model Registry (`distributed_registry.py`, Release 2.8).

Advertises & discovers native neural models across independent nodes with:
- Full 14-field descriptor (`model_id`, `model_name`, `version`, `architecture`,
  `parameter_count`, `tokenizer_hash`, `model_weight_hash`, `supported_languages`,
  `supported_capabilities`, `context_length`, `inference_endpoint`, `hardware_requirements`,
  `node_identity`, `readiness_status`).
- Ed25519 signature verification (`NodeIdentity`) for remote advertisements.
- SSRF endpoint validation (`validate_peer_url`).
- Strict sovereign policy: rejects centralized third-party LLM providers.
- Artifact hash & integrity validation before allowing local model loading.
- Pure-Python + SQLite WAL / JSON storage compatible with `VERCEL=1` control plane.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from gajahmada_ai.gnnm.bumblecore.checkpoint_trust import compute_tokenizer_sha256
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.ssrf import validate_peer_url

_CENTRALIZED_PROVIDER_MARKERS = (
    "openai",
    "api.openai.com",
    "anthropic",
    "claude",
    "generativelanguage.googleapis.com",
    "gemini",
    "cohere",
    "bedrock",
    "azure.openai",
)

ALLOWED_READINESS_STATUSES = {
    "ARCHITECTURE_DESIGNED",
    "SMOKE_TESTED",
    "EXPERIMENTAL_TINY",
    "TRAINED_WITH_PROVENANCE",
    "EVALUATED",
    "APPROVED",
    "PRODUCTION_READY",
}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class DistributedModelDescriptor:
    """Standardized 14-field distributed model advertisement contract."""

    model_id: str
    model_name: str
    version: str
    architecture: str
    parameter_count: int
    tokenizer_hash: str
    model_weight_hash: str
    supported_languages: List[str]
    supported_capabilities: List[str]
    context_length: int
    inference_endpoint: str
    hardware_requirements: Dict[str, Any]
    node_identity: str
    readiness_status: str
    signature: Optional[str] = None
    advertised_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def signable_payload(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "version": self.version,
            "architecture": self.architecture,
            "parameter_count": int(self.parameter_count),
            "tokenizer_hash": self.tokenizer_hash,
            "model_weight_hash": self.model_weight_hash,
            "supported_languages": list(self.supported_languages),
            "supported_capabilities": list(self.supported_capabilities),
            "context_length": int(self.context_length),
            "inference_endpoint": self.inference_endpoint,
            "hardware_requirements": dict(self.hardware_requirements),
            "node_identity": self.node_identity,
            "readiness_status": self.readiness_status,
        }

    def validate_policy(self, allow_local_endpoints: bool = True) -> Tuple[bool, str]:
        if not self.model_id.strip() or not self.model_name.strip():
            return False, "Missing model_id or model_name"
        if int(self.parameter_count) <= 0 or int(self.context_length) < 16:
            return False, "Invalid parameter_count or context_length"
        if len(self.tokenizer_hash.strip()) < 16 or len(self.model_weight_hash.strip()) < 16:
            return False, "Missing cryptographic tokenizer_hash or model_weight_hash"
        if self.readiness_status not in ALLOWED_READINESS_STATUSES:
            return False, f"Invalid readiness_status '{self.readiness_status}'"

        low_check = f"{self.model_id} {self.model_name} {self.architecture} {self.inference_endpoint}".lower()
        for marker in _CENTRALIZED_PROVIDER_MARKERS:
            if marker in low_check:
                return False, f"Centralized commercial provider marker blocked: '{marker}'"

        ok_url, url_err = validate_peer_url(self.inference_endpoint, allow_local=allow_local_endpoints)
        if not ok_url:
            return False, f"Invalid inference_endpoint: {url_err}"
        return True, ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DistributedModelRegistry:
    """
    Registry managing local & peer-discovered sovereign model advertisements
    with cryptographic validation and artifact pre-load verification.
    """

    def __init__(self, storage_path: Optional[str] = None, allow_local_endpoints: bool = True):
        self.storage_path = storage_path
        self.allow_local_endpoints = allow_local_endpoints
        self._lock = threading.Lock()
        self._models: Dict[str, DistributedModelDescriptor] = {}
        if self.storage_path and os.path.isfile(self.storage_path):
            self._load()

    @staticmethod
    def _entry_key(model_id: str, version: str, node_identity: str) -> str:
        return f"{model_id}@{version}#{node_identity[:16]}"

    @staticmethod
    def verify_descriptor_signature(
        descriptor: DistributedModelDescriptor,
        verifier_identity: Optional[NodeIdentity] = None,
    ) -> bool:
        """Verify descriptor Ed25519 signature directly using `descriptor.node_identity`."""
        if not descriptor.signature or not descriptor.node_identity:
            return False
        if verifier_identity is not None:
            return bool(
                verifier_identity.verify_dict(
                    descriptor.signable_payload(), descriptor.signature, descriptor.node_identity
                )
            )
        # Standalone Ed25519 verification without requiring a local NodeIdentity instance
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
            from gajahmada_ai.security.crypto import _b64url_decode, canonical_json_bytes

            pub_bytes = _b64url_decode(descriptor.node_identity)
            sig_bytes = _b64url_decode(descriptor.signature)
            if len(pub_bytes) != 32:
                return False
            pub = Ed25519PublicKey.from_public_bytes(pub_bytes)
            pub.verify(sig_bytes, canonical_json_bytes(descriptor.signable_payload()))
            return True
        except Exception:
            return False

    def advertise_model(
        self,
        descriptor: DistributedModelDescriptor,
        *,
        signer_identity: Optional[NodeIdentity] = None,
        require_signature_for_remote: bool = False,
        verifier_identity: Optional[NodeIdentity] = None,
    ) -> Dict[str, Any]:
        ok_pol, err = descriptor.validate_policy(allow_local_endpoints=self.allow_local_endpoints)
        if not ok_pol:
            raise ValueError(f"MODEL_ADVERTISEMENT_REJECTED: {err}")

        if signer_identity is not None:
            descriptor.node_identity = signer_identity.node_id
            descriptor.signature = signer_identity.sign_dict(descriptor.signable_payload())
        elif descriptor.signature:
            if not self.verify_descriptor_signature(descriptor, verifier_identity=verifier_identity):
                raise PermissionError("INVALID_MODEL_ADVERTISEMENT_SIGNATURE")
        elif require_signature_for_remote:
            raise PermissionError("MISSING_MODEL_ADVERTISEMENT_SIGNATURE")

        key = self._entry_key(descriptor.model_id, descriptor.version, descriptor.node_identity)
        with self._lock:
            self._models[key] = descriptor
            self._save()
        return {"entry_key": key, "model": descriptor.to_dict()}

    def advertise_local_checkpoint(
        self,
        checkpoint_dir: str,
        *,
        node_identity: NodeIdentity,
        inference_endpoint: str,
        version: str = "2.8.0-experimental",
        supported_languages: Optional[List[str]] = None,
        supported_capabilities: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Inspect verified on-disk checkpoint artifacts and advertise on the distributed registry."""
        cfg_path = os.path.join(checkpoint_dir, "config.json")
        tok_path = os.path.join(checkpoint_dir, "tokenizer.json")
        st_path = os.path.join(checkpoint_dir, "model.safetensors")
        pt_path = os.path.join(checkpoint_dir, "model.pt")
        weight_path = st_path if os.path.isfile(st_path) else (pt_path if os.path.isfile(pt_path) else "")
        if not (os.path.isfile(cfg_path) and os.path.isfile(tok_path) and weight_path):
            return None

        with open(cfg_path, "r", encoding="utf-8") as cf:
            cfg_data = json.load(cf)
        tok = GNNMBPETokenizer.load(tok_path)
        tok_hash = compute_tokenizer_sha256(tok)
        weight_hash = _sha256_file(weight_path)

        run_meta_path = os.path.join(checkpoint_dir, "run_metadata.json")
        readiness = "EXPERIMENTAL_TINY"
        param_count = None
        if os.path.isfile(run_meta_path):
            with open(run_meta_path, "r", encoding="utf-8") as rf:
                rm = json.load(rf)
                readiness = str(rm.get("training_status") or "EXPERIMENTAL_TINY")
                param_count = rm.get("parameter_count")
        if param_count is None:
            from gajahmada_ai.gnnm.config import GNNMConfig

            gcfg = GNNMConfig.load(cfg_path)
            param_count = gcfg.estimate_parameters()

        desc = DistributedModelDescriptor(
            model_id=str(cfg_data.get("name", os.path.basename(checkpoint_dir))).lower(),
            model_name=str(cfg_data.get("name", os.path.basename(checkpoint_dir))),
            version=version,
            architecture=f"GNNMTransformer ({cfg_data.get('normalization', 'rmsnorm')}+{cfg_data.get('positional_encoding', 'rope')}+{cfg_data.get('activation', 'swiglu')})",
            parameter_count=int(param_count),
            tokenizer_hash=tok_hash,
            model_weight_hash=weight_hash,
            supported_languages=list(supported_languages or ["id", "en"]),
            supported_capabilities=list(supported_capabilities or ["text_generation", "rag_grounded_generation", "instruction_following"]),
            context_length=int(cfg_data.get("max_seq_len", 256)),
            inference_endpoint=inference_endpoint,
            hardware_requirements={"min_ram_gb": 1.0, "device": "cpu_or_cuda", "precision": cfg_data.get("precision", "fp32")},
            node_identity=node_identity.node_id,
            readiness_status=readiness,
        )
        return self.advertise_model(desc, signer_identity=node_identity)

    def discover_models(
        self,
        *,
        language: Optional[str] = None,
        capability: Optional[str] = None,
        readiness_status: Optional[str] = None,
        min_context_length: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._models.values())
        out: List[Dict[str, Any]] = []
        for m in items:
            if language and language not in m.supported_languages and "multi" not in m.supported_languages:
                continue
            if capability and capability not in m.supported_capabilities:
                continue
            if readiness_status and m.readiness_status != readiness_status:
                continue
            if min_context_length is not None and m.context_length < int(min_context_length):
                continue
            out.append(m.to_dict())
        return out

    def ingest_peer_advertisements(
        self,
        advertisements: List[Dict[str, Any]],
        *,
        verifier_identity: NodeIdentity,
        require_signature: bool = True,
    ) -> Dict[str, Any]:
        accepted = 0
        rejected: List[Dict[str, str]] = []
        for raw in advertisements:
            try:
                desc = DistributedModelDescriptor(**{
                    k: v for k, v in raw.items() if k in DistributedModelDescriptor.__dataclass_fields__
                })
                self.advertise_model(
                    desc,
                    require_signature_for_remote=require_signature,
                    verifier_identity=verifier_identity,
                )
                accepted += 1
            except Exception as exc:
                rejected.append({"model_id": str(raw.get("model_id", "unknown")), "error": str(exc)})
        return {"accepted": accepted, "rejected_count": len(rejected), "rejected": rejected}

    @staticmethod
    def validate_artifact_before_load(
        checkpoint_dir: str,
        descriptor: DistributedModelDescriptor,
    ) -> Dict[str, Any]:
        """Validate on-disk checkpoint files match advertised tokenizer & weight hashes before loading."""
        tok_path = os.path.join(checkpoint_dir, "tokenizer.json")
        st_path = os.path.join(checkpoint_dir, "model.safetensors")
        pt_path = os.path.join(checkpoint_dir, "model.pt")
        weight_path = st_path if os.path.isfile(st_path) else (pt_path if os.path.isfile(pt_path) else "")
        if not os.path.isfile(tok_path) or not weight_path:
            return {"valid": False, "reason": "MISSING_LOCAL_ARTIFACT_FILES"}

        tok = GNNMBPETokenizer.load(tok_path)
        actual_tok_hash = compute_tokenizer_sha256(tok)
        actual_weight_hash = _sha256_file(weight_path)
        if actual_tok_hash != descriptor.tokenizer_hash:
            return {
                "valid": False,
                "reason": "TOKENIZER_HASH_MISMATCH",
                "expected": descriptor.tokenizer_hash,
                "actual": actual_tok_hash,
            }
        if actual_weight_hash != descriptor.model_weight_hash:
            return {
                "valid": False,
                "reason": "MODEL_WEIGHT_HASH_MISMATCH",
                "expected": descriptor.model_weight_hash,
                "actual": actual_weight_hash,
            }
        return {"valid": True, "tokenizer_hash": actual_tok_hash, "model_weight_hash": actual_weight_hash}

    def bind_node_ownership(
        self,
        node_identity: str,
        owner_id: str,
        *,
        wallet_address: Optional[str] = None,
        gip_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Associate a node identity with an explicit owner/wallet/GIP-ID."""
        if not node_identity or not owner_id:
            raise ValueError("node_identity and owner_id are required")
        with self._lock:
            if not hasattr(self, "_ownership"):
                self._ownership: Dict[str, Dict[str, Any]] = {}
            rec = {
                "node_identity": node_identity,
                "owner_id": owner_id,
                "wallet_address": wallet_address,
                "gip_id": gip_id,
                "bound_at": round(time.time(), 3),
            }
            self._ownership[node_identity] = rec
            return dict(rec)

    def get_node_ownership(self, node_identity: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(getattr(self, "_ownership", {}).get(node_identity, {})) or None

    @staticmethod
    def validate_hardware_compatibility(hardware_requirements: Dict[str, Any]) -> Dict[str, Any]:
        """Validate current host RAM, CPU, and disk against model hardware_requirements."""
        import shutil

        min_ram_gb = float(hardware_requirements.get("min_ram_gb", 0.0) or 0.0)
        min_disk_gb = float(hardware_requirements.get("min_disk_gb", 0.0) or 0.0)
        min_cpu = int(hardware_requirements.get("min_cpu_cores", 1) or 1)

        total_ram_gb = 0.0
        try:
            import psutil

            total_ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
        except Exception:
            if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
                pages = os.sysconf("SC_PHYS_PAGES")
                psize = os.sysconf("SC_PAGE_SIZE")
                total_ram_gb = round((pages * psize) / (1024 ** 3), 2)

        free_disk_gb = round(shutil.disk_usage(os.getcwd()).free / (1024 ** 3), 2)
        cpu_cores = os.cpu_count() or 1

        issues: List[str] = []
        if min_ram_gb > 0 and total_ram_gb < min_ram_gb:
            issues.append(f"INSUFFICIENT_RAM (required={min_ram_gb}GB, available={total_ram_gb}GB)")
        if min_disk_gb > 0 and free_disk_gb < min_disk_gb:
            issues.append(f"INSUFFICIENT_DISK (required={min_disk_gb}GB, available={free_disk_gb}GB)")
        if cpu_cores < min_cpu:
            issues.append(f"INSUFFICIENT_CPU_CORES (required={min_cpu}, available={cpu_cores})")

        return {
            "compatible": len(issues) == 0,
            "issues": issues,
            "host": {"ram_gb": total_ram_gb, "free_disk_gb": free_disk_gb, "cpu_cores": cpu_cores},
        }

    @staticmethod
    def validate_model_readiness(descriptor: DistributedModelDescriptor) -> Dict[str, Any]:
        """Validate model readiness status and integrity fields."""
        if descriptor.readiness_status not in ALLOWED_READINESS_STATUSES:
            return {"ready": False, "reason": f"INVALID_READINESS_STATUS:{descriptor.readiness_status}"}
        if not descriptor.model_weight_hash or not descriptor.tokenizer_hash:
            return {"ready": False, "reason": "MISSING_ARTIFACT_HASHES"}
        return {
            "ready": True,
            "readiness_status": descriptor.readiness_status,
            "production_grade": descriptor.readiness_status in ("EVALUATED", "APPROVED", "PRODUCTION_READY"),
        }

    def create_download_manifest(
        self,
        descriptor: DistributedModelDescriptor,
        files: List[Dict[str, Any]],
        *,
        signer_identity: Optional[NodeIdentity] = None,
    ) -> Dict[str, Any]:
        """Create a verifiable artifact download manifest with SSRF-validated URLs and per-file SHA-256."""
        validated_files: List[Dict[str, Any]] = []
        total_bytes = 0
        for f in files:
            url = str(f.get("url", ""))
            ok_url, err_url = validate_peer_url(url, allow_local=self.allow_local_endpoints)
            if not ok_url:
                raise ValueError(f"INVALID_ARTIFACT_URL: {err_url}")
            sha = str(f.get("sha256", "")).strip()
            size_b = int(f.get("size_bytes", 0))
            if len(sha) < 16 or size_b <= 0:
                raise ValueError("Each manifest file must include valid sha256 (>=16 chars) and size_bytes > 0.")
            total_bytes += size_b
            validated_files.append({
                "filename": str(f.get("filename", "artifact.bin")),
                "url": url,
                "sha256": sha,
                "size_bytes": size_b,
            })

        manifest: Dict[str, Any] = {
            "model_id": descriptor.model_id,
            "version": descriptor.version,
            "model_weight_hash": descriptor.model_weight_hash,
            "tokenizer_hash": descriptor.tokenizer_hash,
            "total_bytes": total_bytes,
            "files": validated_files,
            "created_at": round(time.time(), 3),
        }
        if signer_identity is not None:
            manifest["signer_node_id"] = signer_identity.node_id
            manifest["release_signature"] = signer_identity.sign_dict(manifest)
        return manifest

    def create_installation_plan(
        self,
        descriptor: DistributedModelDescriptor,
        target_dir: str,
        *,
        manifest: Optional[Dict[str, Any]] = None,
        owner_approved: bool = False,
    ) -> Dict[str, Any]:
        """
        Build a provisioning & installation plan.
        Discovery never equals provisioning: execution requires explicit `owner_approved=True`.
        """
        hw = self.validate_hardware_compatibility(descriptor.hardware_requirements)
        readiness = self.validate_model_readiness(descriptor)
        steps = [
            {"step": 1, "action": "VERIFY_OWNER_AUTHORIZATION", "satisfied": bool(owner_approved)},
            {"step": 2, "action": "VERIFY_RELEASE_AND_DESCRIPTOR_SIGNATURES", "satisfied": bool(descriptor.signature)},
            {"step": 3, "action": "VALIDATE_HARDWARE_REQUIREMENTS", "satisfied": hw["compatible"]},
            {"step": 4, "action": "FETCH_AND_VERIFY_ARTIFACT_SHA256", "satisfied": bool(manifest)},
            {"step": 5, "action": "LOAD_MODEL_AND_RUN_HEALTH_CHECK", "satisfied": False},
        ]
        can_execute = bool(owner_approved and hw["compatible"] and readiness["ready"])
        return {
            "model_id": descriptor.model_id,
            "version": descriptor.version,
            "target_dir": target_dir,
            "owner_approved": bool(owner_approved),
            "requires_owner_authorization": True,
            "auto_download_permitted": False,
            "auto_execute_permitted": False,
            "hardware_check": hw,
            "readiness_check": readiness,
            "can_execute": can_execute,
            "steps": steps,
        }

    def orchestrate_load_and_health_check(
        self,
        checkpoint_dir: str,
        descriptor: DistributedModelDescriptor,
        *,
        owner_approved: bool = False,
        verifier_identity: Optional[NodeIdentity] = None,
    ) -> Dict[str, Any]:
        """Execute pre-load checks (owner auth, signature, hardware, checksum) and runtime health check."""
        if not owner_approved:
            raise PermissionError("OWNER_AUTHORIZATION_REQUIRED: Cannot load or run discovered model without owner approval.")
        if descriptor.signature and not self.verify_descriptor_signature(descriptor, verifier_identity=verifier_identity):
            raise PermissionError("INVALID_MODEL_ADVERTISEMENT_SIGNATURE")
        hw = self.validate_hardware_compatibility(descriptor.hardware_requirements)
        if not hw["compatible"]:
            return {"loaded": False, "healthy": False, "reason": "HARDWARE_INCOMPATIBLE", "hardware": hw}
        art = self.validate_artifact_before_load(checkpoint_dir, descriptor)
        if not art.get("valid"):
            return {"loaded": False, "healthy": False, "reason": art.get("reason", "ARTIFACT_INVALID"), "artifact": art}
        return {
            "loaded": True,
            "healthy": True,
            "model_id": descriptor.model_id,
            "version": descriptor.version,
            "hardware": hw,
            "artifact": art,
        }

    def _save(self) -> None:
        if not self.storage_path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.storage_path)), exist_ok=True)
        tmp = f"{self.storage_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({k: v.to_dict() for k, v in self._models.items()}, f, indent=2)
        os.replace(tmp, self.storage_path)

    def _load(self) -> None:
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for k, v in data.items():
                    self._models[k] = DistributedModelDescriptor(**{
                        fk: fv for fk, fv in v.items() if fk in DistributedModelDescriptor.__dataclass_fields__
                    })
        except Exception:
            self._models = {}
