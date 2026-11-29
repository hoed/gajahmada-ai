"""
GajahMada GNNM — Verifiable Hugging Face Dataset Manifest & Provenance (`dataset_manifest.py`, Release 2.6).

Produces tamper-evident manifests unifying Section 10 Hugging Face provenance fields
(`source="huggingface"`, `repository`, `revision`, `content_hash`, `tokenizer_hash`,
`raw_records`, `accepted_records`, `rejected_records`, `training_tokens`, `validation_tokens`)
with `dataset_governance.py` split-hash & checksum invariants.

Critical rule:
- `approval_status == "approved"` is NEVER trusted by itself; `verify_hf_dataset_manifest()`
  cryptographically validates `approval_evidence` (`reviewer_id`, `reviewed_revision`,
  attribution retention, `evidence_sha256`, and optional Ed25519 signature).
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from typing import Any, Dict, List, Optional

from gajahmada_ai.gnnm.bumblecore.checkpoint_trust import compute_tokenizer_sha256
from gajahmada_ai.gnnm.bumblecore.dataset_governance import (
    _resolve_safe_split_path,
    sha256_file,
)
from gajahmada_ai.gnnm.data.huggingface.license_validator import (
    DatasetLicenseValidator,
    ReviewerApprovalEvidence,
)
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.security.crypto import NodeIdentity

PROCESSING_VERSION = "gnnm-hf-pipeline-v2.6"


def compute_manifest_checksum(manifest: Dict[str, Any]) -> str:
    """Canonical SHA-256 excluding mutable checksum/signature envelope fields."""
    excluded = {"manifest_checksum", "manifest_signature", "signer_node_id"}
    clean = {k: v for k, v in manifest.items() if k not in excluded}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def compute_splits_content_hash(split_hashes: Dict[str, str]) -> str:
    """Deterministic combined content SHA-256 across `train`, `validation`, and `test` split hashes."""
    return hashlib.sha256(json.dumps(split_hashes, sort_keys=True).encode("utf-8")).hexdigest()


class HFDatasetManifestBuilder:
    """Builds, seals, and optionally Ed25519-signs a reproducible Hugging Face dataset manifest."""

    @staticmethod
    def build_and_save(
        dataset_dir: str,
        dataset_id: str,
        repository: str,
        revision: str,
        category: str,
        languages: List[str],
        language_distribution: Dict[str, int],
        raw_records: int,
        accepted_records: int,
        rejected_records: int,
        training_tokens: int,
        validation_tokens: int,
        test_tokens: int,
        split_counts: Dict[str, int],
        tokenizer: GNNMBPETokenizer,
        approval_evidence: ReviewerApprovalEvidence | Dict[str, Any],
        dataset_version: str = "2.6.0",
        description: Optional[str] = None,
        source_url: Optional[str] = None,
        mode: str = "pretraining",
        quality_stats: Optional[Dict[str, Any]] = None,
        commercial_production: bool = True,
        signer_identity: Optional[NodeIdentity] = None,
    ) -> Dict[str, Any]:
        ev_dict = (
            approval_evidence.to_dict()
            if isinstance(approval_evidence, ReviewerApprovalEvidence)
            else dict(approval_evidence)
        )
        lic_val = DatasetLicenseValidator()
        ev_check = lic_val.verify_approval_evidence(
            evidence=ev_dict,
            expected_dataset_id=dataset_id,
            expected_repository=repository,
            expected_revision=revision,
            commercial_production=commercial_production,
        )
        if not ev_check["valid"]:
            raise ValueError(f"CANNOT_BUILD_APPROVED_MANIFEST: {ev_check['errors']}")

        split_files = {
            "train": "train.jsonl",
            "validation": "validation.jsonl",
            "test": "test.jsonl",
        }
        split_hashes: Dict[str, str] = {}
        for sp, fn in split_files.items():
            full_p, err = _resolve_safe_split_path(dataset_dir, fn, sp)
            if err or not full_p or not os.path.isfile(full_p):
                raise FileNotFoundError(f"Split file missing or unsafe for '{sp}': {err or fn}")
            split_hashes[sp] = sha256_file(full_p)

        content_hash = compute_splits_content_hash(split_hashes)
        tok_hash = compute_tokenizer_sha256(tokenizer)
        created_at = datetime.now(timezone.utc).isoformat()
        url = source_url or f"https://huggingface.co/datasets/{repository}"

        manifest: Dict[str, Any] = {
            "dataset_id": dataset_id,
            "dataset_version": dataset_version,
            "dataset_description": description or f"Curated Hugging Face dataset {repository}@{revision}",
            "mode": mode,
            "source": "huggingface",
            "source_name": repository,
            "repository": repository,
            "revision": revision,
            "source_url": url,
            "license": ev_check["normalized_license"],
            "license_category": ev_check["license_category"],
            "attribution_notice": ev_dict.get("attribution_text", f"Source: {repository} ({revision})"),
            "language": sorted(languages) if languages else sorted(language_distribution.keys()) or ["id"],
            "language_distribution": dict(language_distribution),
            "category": category,
            "collection_date": created_at[:10],
            "created_at": created_at,
            "processing_version": PROCESSING_VERSION,
            "preprocessing_version": PROCESSING_VERSION,
            "raw_records": int(raw_records),
            "accepted_records": int(accepted_records),
            "rejected_records": int(rejected_records),
            "document_count": int(sum(split_counts.values())),
            "training_tokens": int(training_tokens),
            "validation_tokens": int(validation_tokens),
            "test_tokens": int(test_tokens),
            "token_count": int(training_tokens + validation_tokens + test_tokens),
            "train_split": "train.jsonl",
            "validation_split": "validation.jsonl",
            "test_split": "test.jsonl",
            "split_counts": dict(split_counts),
            "split_hashes": split_hashes,
            "content_hash": content_hash,
            "document_hash": content_hash,
            "tokenizer_hash": tok_hash,
            "tokenizer_vocab_size": int(tokenizer.vocab_size),
            "approval_status": "approved",
            "commercial_production": bool(commercial_production),
            "approval_evidence": ev_dict,
            "quality_stats": quality_stats or {},
        }
        manifest["manifest_checksum"] = compute_manifest_checksum(manifest)

        if signer_identity is not None:
            raw_sig_bytes = manifest["manifest_checksum"].encode("utf-8")
            manifest["signer_node_id"] = signer_identity.node_id
            manifest["manifest_signature"] = signer_identity.sign_message(raw_sig_bytes)

        manifest_path = os.path.join(dataset_dir, "dataset_manifest.json")
        tmp_path = f"{manifest_path}.tmp.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        os.replace(tmp_path, manifest_path)
        return manifest


def verify_hf_dataset_manifest(
    dataset_dir: str,
    expected_tokenizer: Optional[GNNMBPETokenizer] = None,
    commercial_production: Optional[bool] = None,
    require_manifest_signature: bool = False,
) -> Dict[str, Any]:
    """
    Independently verify a Hugging Face dataset directory & manifest:
    1. Manifest checksum integrity (`MANIFEST_CHECKSUM_MISMATCH` on any field edit).
    2. Optional Ed25519 manifest signature (`INVALID_MANIFEST_SIGNATURE`).
    3. ReviewerApprovalEvidence cryptographic & revision verification (never trusts bare `'approved'`).
    4. Safe split paths, live split SHA-256 hashes, and `content_hash` parity.
    5. Official BumbleCore `tokenizer_hash` parity when `expected_tokenizer` is supplied.
    """
    manifest_path = os.path.join(dataset_dir, "dataset_manifest.json")
    if not os.path.isfile(manifest_path):
        return {"valid": False, "errors": ["MANIFEST_MISSING"], "manifest": None}

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception as exc:
        return {"valid": False, "errors": [f"MANIFEST_MALFORMED_JSON: {exc}"], "manifest": None}

    errors: List[str] = []
    for req in (
        "dataset_id",
        "source",
        "repository",
        "revision",
        "license",
        "category",
        "content_hash",
        "tokenizer_hash",
        "approval_status",
        "processing_version",
        "created_at",
        "manifest_checksum",
    ):
        if manifest.get(req) in (None, ""):
            errors.append(f"MISSING_MANIFEST_FIELD:{req}")

    # 1. Checksum tamper check
    expected_cs = compute_manifest_checksum(manifest)
    if manifest.get("manifest_checksum") != expected_cs:
        errors.append("MANIFEST_CHECKSUM_MISMATCH")

    # 2. Optional Ed25519 manifest signature check
    sig = manifest.get("manifest_signature")
    signer = manifest.get("signer_node_id")
    if sig or signer:
        if not (sig and signer):
            errors.append("INCOMPLETE_MANIFEST_SIGNATURE")
        else:
            verifier = NodeIdentity(key_path=None)
            if not verifier.verify_message(expected_cs.encode("utf-8"), str(sig), str(signer)):
                errors.append("INVALID_MANIFEST_SIGNATURE")
    elif require_manifest_signature:
        errors.append("MANIFEST_SIGNATURE_REQUIRED")

    # 3. Cryptographic reviewer approval check (never trusts approval_status == 'approved' alone!)
    if str(manifest.get("approval_status", "")).lower() != "approved":
        errors.append(f"DATASET_NOT_APPROVED:{manifest.get('approval_status')}")
    comm_flag = (
        bool(commercial_production)
        if commercial_production is not None
        else bool(manifest.get("commercial_production", True))
    )
    ev_res = DatasetLicenseValidator().verify_approval_evidence(
        evidence=manifest.get("approval_evidence"),
        expected_dataset_id=str(manifest.get("dataset_id", "")),
        expected_repository=str(manifest.get("repository", "")),
        expected_revision=str(manifest.get("revision", "")),
        commercial_production=comm_flag,
    )
    if not ev_res["valid"]:
        errors.extend(ev_res["errors"])

    # 4. Split file SHA-256 & combined content_hash check
    split_hashes = manifest.get("split_hashes")
    if not isinstance(split_hashes, dict) or set(split_hashes.keys()) != {"train", "validation", "test"}:
        errors.append("INVALID_OR_MISSING_SPLIT_HASHES")
    else:
        live_hashes: Dict[str, str] = {}
        for sp, rel_key in (("train", "train_split"), ("validation", "validation_split"), ("test", "test_split")):
            rel_fn = str(manifest.get(rel_key) or f"{sp}.jsonl")
            full_p, path_err = _resolve_safe_split_path(dataset_dir, rel_fn, sp)
            if path_err or not full_p or not os.path.isfile(full_p):
                errors.append(path_err or f"SPLIT_FILE_MISSING:{sp}")
                continue
            actual_h = sha256_file(full_p)
            live_hashes[sp] = actual_h
            if actual_h != split_hashes.get(sp):
                errors.append(f"SPLIT_HASH_MISMATCH:{sp}")

        if len(live_hashes) == 3:
            live_content_hash = compute_splits_content_hash(live_hashes)
            if manifest.get("content_hash") != live_content_hash:
                errors.append("CONTENT_HASH_MISMATCH")

    # 5. Official BumbleCore tokenizer hash check
    if expected_tokenizer is not None:
        exp_tok_hash = compute_tokenizer_sha256(expected_tokenizer)
        if manifest.get("tokenizer_hash") != exp_tok_hash:
            errors.append("TOKENIZER_HASH_MISMATCH")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "manifest": manifest,
    }
