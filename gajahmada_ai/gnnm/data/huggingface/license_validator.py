"""
GajahMada GNNM — License & Data Governance Validator (`license_validator.py`, Release 2.6).

Classifies dataset licenses into 6 explicit tiers:
- `PERMISSIVE`
- `ATTRIBUTION_REQUIRED`
- `NON_COMMERCIAL`
- `RESEARCH_ONLY`
- `RESTRICTED`
- `UNKNOWN`

Enforces:
1. Missing or unrecognized licenses ALWAYS yield `REQUIRES_REVIEW` (never assumed permissive).
2. `NON_COMMERCIAL` and `RESEARCH_ONLY` datasets are strictly blocked from commercial production corpora.
3. `RESTRICTED` / no-derivatives / proprietary licenses are rejected (`REJECTED`).
4. Manual approval requires verifiable `ReviewerApprovalEvidence` (reviewer ID, timestamp,
   reviewed license & revision, rationale, and deterministic SHA-256 / optional Ed25519 signature).
5. Original source attribution (`source_url`, `repository`, `attribution_notice`) is preserved.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from typing import Any, Dict, List, Optional, Tuple

from gajahmada_ai.security.crypto import NodeIdentity


class LicenseCategory(str, Enum):
    PERMISSIVE = "permissive"
    ATTRIBUTION_REQUIRED = "attribution_required"
    NON_COMMERCIAL = "non_commercial"
    RESEARCH_ONLY = "research_only"
    RESTRICTED = "restricted"
    UNKNOWN = "unknown"


_LICENSE_MAP: Dict[str, Tuple[str, LicenseCategory]] = {
    # Permissive
    "mit": ("MIT", LicenseCategory.PERMISSIVE),
    "apache-2.0": ("Apache-2.0", LicenseCategory.PERMISSIVE),
    "apache 2.0": ("Apache-2.0", LicenseCategory.PERMISSIVE),
    "bsd-2-clause": ("BSD-2-Clause", LicenseCategory.PERMISSIVE),
    "bsd-3-clause": ("BSD-3-Clause", LicenseCategory.PERMISSIVE),
    "bsd": ("BSD-3-Clause", LicenseCategory.PERMISSIVE),
    "cc0-1.0": ("CC0-1.0", LicenseCategory.PERMISSIVE),
    "cc0": ("CC0-1.0", LicenseCategory.PERMISSIVE),
    "public-domain": ("CC0-1.0", LicenseCategory.PERMISSIVE),
    "unlicense": ("Unlicense", LicenseCategory.PERMISSIVE),
    "isc": ("ISC", LicenseCategory.PERMISSIVE),
    "odc-pddl": ("ODC-PDDL-1.0", LicenseCategory.PERMISSIVE),
    # Attribution required (commercial allowed with attribution / share-alike)
    "cc-by-4.0": ("CC-BY-4.0", LicenseCategory.ATTRIBUTION_REQUIRED),
    "cc-by-3.0": ("CC-BY-3.0", LicenseCategory.ATTRIBUTION_REQUIRED),
    "cc-by": ("CC-BY-4.0", LicenseCategory.ATTRIBUTION_REQUIRED),
    "cc-by-sa-4.0": ("CC-BY-SA-4.0", LicenseCategory.ATTRIBUTION_REQUIRED),
    "cc-by-sa-3.0": ("CC-BY-SA-3.0", LicenseCategory.ATTRIBUTION_REQUIRED),
    "cc-by-sa": ("CC-BY-SA-4.0", LicenseCategory.ATTRIBUTION_REQUIRED),
    "odc-by": ("ODC-By-1.0", LicenseCategory.ATTRIBUTION_REQUIRED),
    "odc-by-1.0": ("ODC-By-1.0", LicenseCategory.ATTRIBUTION_REQUIRED),
    "odbl": ("ODbL-1.0", LicenseCategory.ATTRIBUTION_REQUIRED),
    "mpl-2.0": ("MPL-2.0", LicenseCategory.ATTRIBUTION_REQUIRED),
    # Non-commercial
    "cc-by-nc-4.0": ("CC-BY-NC-4.0", LicenseCategory.NON_COMMERCIAL),
    "cc-by-nc-3.0": ("CC-BY-NC-3.0", LicenseCategory.NON_COMMERCIAL),
    "cc-by-nc": ("CC-BY-NC-4.0", LicenseCategory.NON_COMMERCIAL),
    "cc-by-nc-sa-4.0": ("CC-BY-NC-SA-4.0", LicenseCategory.NON_COMMERCIAL),
    "cc-by-nc-sa": ("CC-BY-NC-SA-4.0", LicenseCategory.NON_COMMERCIAL),
    "non-commercial": ("NON-COMMERCIAL", LicenseCategory.NON_COMMERCIAL),
    # Research only
    "research-only": ("RESEARCH-ONLY", LicenseCategory.RESEARCH_ONLY),
    "academic-only": ("RESEARCH-ONLY", LicenseCategory.RESEARCH_ONLY),
    "rail-r": ("RAIL-Research", LicenseCategory.RESEARCH_ONLY),
    # Restricted / No-Derivatives / Incompatible
    "cc-by-nd-4.0": ("CC-BY-ND-4.0", LicenseCategory.RESTRICTED),
    "cc-by-nd": ("CC-BY-ND-4.0", LicenseCategory.RESTRICTED),
    "cc-by-nc-nd-4.0": ("CC-BY-NC-ND-4.0", LicenseCategory.RESTRICTED),
    "cc-by-nc-nd": ("CC-BY-NC-ND-4.0", LicenseCategory.RESTRICTED),
    "proprietary": ("PROPRIETARY", LicenseCategory.RESTRICTED),
    "all-rights-reserved": ("ALL-RIGHTS-RESERVED", LicenseCategory.RESTRICTED),
    "gpl-3.0": ("GPL-3.0", LicenseCategory.RESTRICTED),
    "agpl-3.0": ("AGPL-3.0", LicenseCategory.RESTRICTED),
}


@dataclass
class ReviewerApprovalEvidence:
    """Auditable human governance approval record (cannot be faked by a bare `'approved'` string)."""

    dataset_id: str
    repository: str
    reviewed_revision: str
    reviewed_license: str
    reviewer_id: str
    decision: str  # "APPROVED" or "REJECTED"
    rationale: str
    attribution_text: str
    commercial_use_intended: bool = True
    approved_at: str = ""
    evidence_sha256: str = ""
    signer_node_id: Optional[str] = None
    signature: Optional[str] = None

    def _canonical_bytes(self) -> bytes:
        payload = {
            "dataset_id": self.dataset_id,
            "repository": self.repository,
            "reviewed_revision": self.reviewed_revision,
            "reviewed_license": self.reviewed_license,
            "reviewer_id": self.reviewer_id,
            "decision": self.decision,
            "rationale": self.rationale,
            "attribution_text": self.attribution_text,
            "commercial_use_intended": self.commercial_use_intended,
            "approved_at": self.approved_at,
        }
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def seal(self, identity: Optional[NodeIdentity] = None) -> "ReviewerApprovalEvidence":
        if not self.approved_at:
            self.approved_at = datetime.now(timezone.utc).isoformat()
        raw = self._canonical_bytes()
        self.evidence_sha256 = hashlib.sha256(raw).hexdigest()
        if identity is not None:
            self.signer_node_id = identity.node_id
            self.signature = identity.sign_message(raw)
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReviewerApprovalEvidence":
        return cls(**data)


class DatasetLicenseValidator:
    """Evaluates raw Hugging Face licenses, enforces commercial/attribution rules, and verifies approvals."""

    @staticmethod
    def classify_license(raw_license: Optional[str | List[str]]) -> Dict[str, Any]:
        candidates: List[str] = []
        if isinstance(raw_license, str) and raw_license.strip():
            candidates = [raw_license.strip()]
        elif isinstance(raw_license, list):
            candidates = [str(x).strip() for x in raw_license if str(x).strip()]

        if not candidates:
            return {
                "raw_licenses": [],
                "normalized_license": "UNSPECIFIED",
                "license_category": LicenseCategory.UNKNOWN.value,
                "commercial_allowed": False,
                "attribution_required": True,
                "initial_governance_status": "REQUIRES_REVIEW",
                "reasons": ["MISSING_LICENSE_INFORMATION"],
            }

        # Evaluate every declared license; adopt the most restrictive category found
        severity = {
            LicenseCategory.PERMISSIVE: 1,
            LicenseCategory.ATTRIBUTION_REQUIRED: 2,
            LicenseCategory.NON_COMMERCIAL: 3,
            LicenseCategory.RESEARCH_ONLY: 4,
            LicenseCategory.UNKNOWN: 5,
            LicenseCategory.RESTRICTED: 6,
        }
        chosen_norm = candidates[0]
        chosen_cat: Optional[LicenseCategory] = None
        reasons: List[str] = []

        for cand in candidates:
            key = cand.lower().strip()
            if key.startswith("license:"):
                key = key.split(":", 1)[1].strip()
            if key in ("other", "unknown", "custom", "unspecified", "none"):
                cat = LicenseCategory.UNKNOWN
                norm = "UNSPECIFIED"
                reasons.append(f"AMBIGUOUS_LICENSE_TAG:{cand}")
            elif key in _LICENSE_MAP:
                norm, cat = _LICENSE_MAP[key]
            else:
                cat = LicenseCategory.UNKNOWN
                norm = cand
                reasons.append(f"UNRECOGNIZED_LICENSE:{cand}")

            if chosen_cat is None or severity[cat] >= severity[chosen_cat]:
                chosen_cat = cat
                chosen_norm = norm

        assert chosen_cat is not None

        commercial_ok = chosen_cat in (LicenseCategory.PERMISSIVE, LicenseCategory.ATTRIBUTION_REQUIRED)
        attr_req = chosen_cat != LicenseCategory.PERMISSIVE

        if chosen_cat == LicenseCategory.RESTRICTED:
            gov_status = "REJECTED"
            reasons.append(f"INCOMPATIBLE_RESTRICTED_LICENSE:{chosen_norm}")
        elif chosen_cat == LicenseCategory.UNKNOWN:
            gov_status = "REQUIRES_REVIEW"
        else:
            gov_status = "PENDING_REVIEW"

        return {
            "raw_licenses": candidates,
            "normalized_license": chosen_norm,
            "license_category": chosen_cat.value,
            "commercial_allowed": commercial_ok,
            "attribution_required": attr_req,
            "initial_governance_status": gov_status,
            "reasons": reasons,
        }

    def evaluate_for_corpus(
        self,
        repository: str,
        revision: str,
        raw_license: Optional[str | List[str]],
        commercial_production: bool = True,
        source_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Determine whether a dataset's license permits inclusion in the target corpus."""
        cls_res = self.classify_license(raw_license)
        cat = LicenseCategory(cls_res["license_category"])
        errors: List[str] = list(cls_res["reasons"])
        eligible_for_approval = True

        if cat == LicenseCategory.RESTRICTED:
            eligible_for_approval = False
        elif cat == LicenseCategory.UNKNOWN:
            eligible_for_approval = False
            if "MISSING_LICENSE_INFORMATION" not in errors:
                errors.append("REQUIRES_EXPLICIT_LICENSE_VERIFICATION")
        elif commercial_production and cat == LicenseCategory.NON_COMMERCIAL:
            eligible_for_approval = False
            errors.append("NON_COMMERCIAL_FORBIDDEN_IN_COMMERCIAL_CORPUS")
        elif commercial_production and cat == LicenseCategory.RESEARCH_ONLY:
            eligible_for_approval = False
            errors.append("RESEARCH_ONLY_FORBIDDEN_IN_COMMERCIAL_CORPUS")

        url = source_url or f"https://huggingface.co/datasets/{repository}"
        attribution = f"Source: {repository} (rev {revision}) — {url} — License: {cls_res['normalized_license']}"

        return {
            "repository": repository,
            "revision": revision,
            "source_url": url,
            "normalized_license": cls_res["normalized_license"],
            "license_category": cat.value,
            "commercial_production": commercial_production,
            "eligible_for_approval": eligible_for_approval,
            "governance_status": (
                "REJECTED"
                if cat == LicenseCategory.RESTRICTED or (commercial_production and cat in (LicenseCategory.NON_COMMERCIAL, LicenseCategory.RESEARCH_ONLY))
                else ("REQUIRES_REVIEW" if cat == LicenseCategory.UNKNOWN else "PENDING_REVIEW")
            ),
            "attribution_notice": attribution,
            "errors": errors,
        }

    def verify_approval_evidence(
        self,
        evidence: Optional[Dict[str, Any] | ReviewerApprovalEvidence],
        expected_dataset_id: str,
        expected_repository: str,
        expected_revision: str,
        commercial_production: bool = True,
        require_signature: bool = False,
    ) -> Dict[str, Any]:
        """
        Verify reviewer identity, cryptographic evidence hash/signature, revision match,
        attribution retention, and license compatibility. Bare `'approved'` strings NEVER pass.
        """
        if evidence is None or not isinstance(evidence, (dict, ReviewerApprovalEvidence)):
            return {"valid": False, "errors": ["APPROVAL_EVIDENCE_MISSING"]}

        try:
            ev = evidence if isinstance(evidence, ReviewerApprovalEvidence) else ReviewerApprovalEvidence.from_dict(evidence)
        except Exception as exc:
            return {"valid": False, "errors": [f"MALFORMED_APPROVAL_EVIDENCE: {exc}"]}

        errors: List[str] = []
        if not ev.reviewer_id or len(ev.reviewer_id.strip()) < 2:
            errors.append("REVIEWER_IDENTITY_MISSING")
        if not ev.rationale or len(ev.rationale.strip()) < 5:
            errors.append("APPROVAL_RATIONALE_TOO_SHORT")
        if not ev.attribution_text or expected_repository not in ev.attribution_text:
            errors.append("SOURCE_ATTRIBUTION_MISSING_OR_STRIPPED")
        if ev.dataset_id != expected_dataset_id:
            errors.append(f"DATASET_ID_MISMATCH: {ev.dataset_id} != {expected_dataset_id}")
        if ev.repository != expected_repository:
            errors.append(f"REPOSITORY_MISMATCH: {ev.repository} != {expected_repository}")
        if ev.reviewed_revision != expected_revision:
            errors.append(f"REVISION_CHANGED_SINCE_APPROVAL: {ev.reviewed_revision} != {expected_revision}")
        if ev.decision != "APPROVED":
            errors.append(f"DECISION_NOT_APPROVED: {ev.decision}")

        expected_hash = hashlib.sha256(ev._canonical_bytes()).hexdigest()
        if not ev.evidence_sha256 or ev.evidence_sha256 != expected_hash:
            errors.append("APPROVAL_EVIDENCE_HASH_TAMPERED")

        if ev.signature or ev.signer_node_id:
            if not (ev.signature and ev.signer_node_id):
                errors.append("INCOMPLETE_APPROVAL_SIGNATURE")
            else:
                verifier = NodeIdentity(key_path=None)
                if not verifier.verify_message(ev._canonical_bytes(), ev.signature, ev.signer_node_id):
                    errors.append("INVALID_APPROVAL_ED25519_SIGNATURE")
        elif require_signature:
            errors.append("APPROVAL_SIGNATURE_REQUIRED")

        lic_eval = self.evaluate_for_corpus(
            repository=expected_repository,
            revision=expected_revision,
            raw_license=ev.reviewed_license,
            commercial_production=commercial_production,
        )
        if not lic_eval["eligible_for_approval"]:
            errors.extend(lic_eval["errors"])

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "reviewer_id": ev.reviewer_id,
            "normalized_license": lic_eval["normalized_license"],
            "license_category": lic_eval["license_category"],
        }
