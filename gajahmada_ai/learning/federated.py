"""
GajahMada AI — Feature-Flagged Federated Learning Coordinator (Phase 4).

Strictly separate from GIP knowledge synchronization:
- Knowledge sync exchanges verifiable evidence records (`UNVERIFIED` -> `VERIFIED`).
- Federated learning coordinates versioned model-delta rounds (`OPEN` -> `AGGREGATED`
  -> `EVAL_PASSED` / `EVAL_FAILED` -> `PROMOTED` / `ROLLED_BACK`) behind explicit
  feature flag `GAJAHMADA_FEDERATED_LEARNING_ENABLED=false` (disabled by default).

Security & Governance Invariants:
- Compatible GNNM architecture hash & tokenizer SHA-256 strictly required.
- Eligible/trusted Ed25519 participant nodes only; signatures & update hashes verified.
- Private training examples are NEVER uploaded or accepted (only numeric weight deltas).
- Rejects non-finite (`NaN`/`Inf`) or norm-exploding poisoned updates.
- Robust aggregation (`coordinate_median` / `trimmed_mean`) resists outliers.
- Explicit evaluation gate & mandatory human approval before promotion; instant rollback.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import statistics
import threading
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple

from gajahmada_ai.security.crypto import NodeIdentity, canonical_json_bytes


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def _l2_norm(deltas: Dict[str, List[float]]) -> float:
    sq_sum = 0.0
    for vec in deltas.values():
        for v in vec:
            if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError("NON_FINITE_WEIGHT_DELTA")
            sq_sum += float(v) * float(v)
    return math.sqrt(sq_sum)


@dataclass
class FederatedRoundConfig:
    base_model_id: str
    model_architecture_hash: str
    tokenizer_sha256: str
    min_participants: int = 3
    max_update_l2_norm: float = 5.0
    aggregation_method: str = "coordinate_median"  # coordinate_median | trimmed_mean
    max_eval_loss: float = 6.0
    min_eval_score: float = 0.65
    require_human_approval: bool = True
    eligible_node_ids: Set[str] = field(default_factory=set)


@dataclass
class FederatedParticipantUpdate:
    round_id: str
    node_id: str
    model_architecture_hash: str
    tokenizer_sha256: str
    sample_count: int
    local_loss: float
    weight_deltas: Dict[str, List[float]]
    update_sha256: str = ""
    signature: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def signable_payload(self) -> Dict[str, Any]:
        return {
            "round_id": self.round_id,
            "node_id": self.node_id,
            "model_architecture_hash": self.model_architecture_hash,
            "tokenizer_sha256": self.tokenizer_sha256,
            "sample_count": int(self.sample_count),
            "local_loss": round(float(self.local_loss), 6),
            "weight_deltas": self.weight_deltas,
        }

    def compute_digest(self) -> str:
        return _sha256_canonical(self.signable_payload())

    def sign(self, identity: NodeIdentity) -> "FederatedParticipantUpdate":
        self.node_id = identity.node_id
        self.update_sha256 = self.compute_digest()
        self.signature = identity.sign_message(canonical_json_bytes(self.signable_payload()))
        return self


_FORBIDDEN_PRIVACY_KEYS = frozenset({
    "raw_texts", "training_texts", "private_samples", "documents", "prompts", "dataset_rows"
})


class FederatedLearningCoordinator:
    """Versioned, poisoning-resistant federated learning round coordinator."""

    def __init__(
        self,
        local_identity: Optional[NodeIdentity] = None,
        *,
        enabled: Optional[bool] = None,
    ):
        if enabled is None:
            raw = os.environ.get("GAJAHMADA_FEDERATED_LEARNING_ENABLED", "false")
            self.enabled = raw.strip().lower() in ("1", "true", "yes", "on")
        else:
            self.enabled = bool(enabled)
        self.local_identity = local_identity or NodeIdentity()
        self._lock = threading.Lock()
        self._rounds: Dict[str, Dict[str, Any]] = {}
        self._active_promoted_round_id: Optional[str] = None
        self._promotion_history: List[Dict[str, Any]] = []
        self._audit_log: List[Dict[str, Any]] = []

    def _require_enabled(self) -> None:
        if not self.enabled:
            raise RuntimeError(
                "Federated learning is disabled (set GAJAHMADA_FEDERATED_LEARNING_ENABLED=true)."
            )

    def _audit(self, event_type: str, round_id: str, details: Dict[str, Any]) -> None:
        self._audit_log.append(
            {
                "event_id": f"flaud-{uuid.uuid4().hex[:12]}",
                "event_type": event_type,
                "round_id": round_id,
                "details": details,
                "timestamp": _utc_now(),
            }
        )

    def status(self) -> Dict[str, Any]:
        completed = sum(1 for r in self._rounds.values() if r["state"] in ("EVAL_PASSED", "PROMOTED"))
        active_open = [rid for rid, r in self._rounds.items() if r["state"] == "OPEN"]
        return {
            "federated_learning_enabled": self.enabled,
            "federated_learning_active": bool(self.enabled and (active_open or completed > 0)),
            "total_rounds": len(self._rounds),
            "completed_rounds_count": completed,
            "open_round_ids": active_open,
            "active_promoted_round_id": self._active_promoted_round_id,
            "promotion_history_count": len(self._promotion_history),
        }

    def start_round(self, cfg: FederatedRoundConfig, round_id: Optional[str] = None) -> Dict[str, Any]:
        self._require_enabled()
        rid = round_id or f"fl-round-{uuid.uuid4().hex[:10]}"
        with self._lock:
            if rid in self._rounds:
                raise ValueError(f"Round '{rid}' already exists.")
            rec = {
                "round_id": rid,
                "state": "OPEN",
                "config": cfg,
                "accepted_updates": {},
                "rejected_updates": [],
                "aggregated_deltas": None,
                "candidate_checkpoint_sha256": None,
                "evaluation": None,
                "approval": None,
                "created_at": _utc_now(),
                "updated_at": _utc_now(),
            }
            self._rounds[rid] = rec
            self._audit("ROUND_STARTED", rid, {"base_model_id": cfg.base_model_id, "min_participants": cfg.min_participants})
            return self._public_round(rec)

    def submit_update(self, update: FederatedParticipantUpdate) -> Dict[str, Any]:
        self._require_enabled()
        with self._lock:
            rec = self._rounds.get(update.round_id)
            if rec is None:
                return {"accepted": False, "reason": "ROUND_NOT_FOUND"}
            if rec["state"] != "OPEN":
                return {"accepted": False, "reason": f"ROUND_NOT_OPEN:{rec['state']}"}

            cfg: FederatedRoundConfig = rec["config"]

            # 1. Privacy gate: reject raw training examples in metadata
            bad_priv = {k.lower() for k in (update.metadata or {}).keys()} & _FORBIDDEN_PRIVACY_KEYS
            if bad_priv:
                return self._reject(rec, update.node_id, f"PRIVACY_VIOLATION_RAW_DATA:{sorted(bad_priv)}")

            # 2. Participant eligibility & revocation check
            if self.local_identity.is_revoked(update.node_id):
                return self._reject(rec, update.node_id, "PARTICIPANT_REVOKED")
            if cfg.eligible_node_ids and update.node_id not in cfg.eligible_node_ids:
                return self._reject(rec, update.node_id, "PARTICIPANT_NOT_ELIGIBLE")
            if update.node_id in rec["accepted_updates"]:
                return self._reject(rec, update.node_id, "DUPLICATE_PARTICIPANT_SUBMISSION")

            # 3. Model architecture & tokenizer compatibility
            if update.model_architecture_hash != cfg.model_architecture_hash:
                return self._reject(rec, update.node_id, "INCOMPATIBLE_MODEL_ARCHITECTURE")
            if update.tokenizer_sha256 != cfg.tokenizer_sha256:
                return self._reject(rec, update.node_id, "INCOMPATIBLE_TOKENIZER")

            # 4. Digest & Ed25519 signature verification
            expected_digest = update.compute_digest()
            if update.update_sha256 and update.update_sha256 != expected_digest:
                return self._reject(rec, update.node_id, "UPDATE_DIGEST_MISMATCH")
            if not update.signature or not self.local_identity.verify_message(
                canonical_json_bytes(update.signable_payload()),
                update.signature,
                update.node_id,
            ):
                return self._reject(rec, update.node_id, "INVALID_ED25519_SIGNATURE")

            # 5. Poisoning / finiteness / L2 norm ceiling check
            if not update.weight_deltas or update.sample_count <= 0:
                return self._reject(rec, update.node_id, "EMPTY_OR_INVALID_UPDATE")
            try:
                norm = _l2_norm(update.weight_deltas)
            except ValueError as exc:
                return self._reject(rec, update.node_id, f"POISONED_UPDATE:{exc}")

            if norm > cfg.max_update_l2_norm:
                return self._reject(
                    rec,
                    update.node_id,
                    f"POISONED_UPDATE_NORM_EXCEEDED:norm={norm:.4f}>max={cfg.max_update_l2_norm}",
                )

            rec["accepted_updates"][update.node_id] = {
                "node_id": update.node_id,
                "sample_count": int(update.sample_count),
                "local_loss": float(update.local_loss),
                "l2_norm": round(norm, 6),
                "update_sha256": expected_digest,
                "weight_deltas": update.weight_deltas,
                "submitted_at": _utc_now(),
            }
            rec["updated_at"] = _utc_now()
            self._audit("UPDATE_ACCEPTED", update.round_id, {"node_id": update.node_id, "l2_norm": round(norm, 6)})
            return {"accepted": True, "reason": "ACCEPTED", "l2_norm": round(norm, 6)}

    def _reject(self, rec: Dict[str, Any], node_id: str, reason: str) -> Dict[str, Any]:
        rec["rejected_updates"].append({"node_id": node_id, "reason": reason, "timestamp": _utc_now()})
        self._audit("UPDATE_REJECTED", rec["round_id"], {"node_id": node_id, "reason": reason})
        return {"accepted": False, "reason": reason}

    def aggregate_round(self, round_id: str) -> Dict[str, Any]:
        """Run robust outlier-resistant aggregation (`coordinate_median` or `trimmed_mean`)."""
        self._require_enabled()
        with self._lock:
            rec = self._rounds.get(round_id)
            if rec is None:
                raise KeyError(f"Round '{round_id}' not found.")
            cfg: FederatedRoundConfig = rec["config"]
            updates = list(rec["accepted_updates"].values())
            if len(updates) < cfg.min_participants:
                rec["state"] = "AGGREGATION_FAILED"
                self._audit(
                    "AGGREGATION_FAILED",
                    round_id,
                    {"accepted": len(updates), "required": cfg.min_participants},
                )
                return {"status": "AGGREGATION_FAILED", "reason": "INSUFFICIENT_PARTICIPANTS", "accepted": len(updates)}

            # Verify identical tensor key shapes across all accepted updates
            ref_keys = set(updates[0]["weight_deltas"].keys())
            ref_lens = {k: len(updates[0]["weight_deltas"][k]) for k in ref_keys}
            for u in updates[1:]:
                if set(u["weight_deltas"].keys()) != ref_keys:
                    rec["state"] = "AGGREGATION_FAILED"
                    return {"status": "AGGREGATION_FAILED", "reason": "TENSOR_KEY_MISMATCH"}
                for k in ref_keys:
                    if len(u["weight_deltas"][k]) != ref_lens[k]:
                        rec["state"] = "AGGREGATION_FAILED"
                        return {"status": "AGGREGATION_FAILED", "reason": f"TENSOR_SHAPE_MISMATCH:{k}"}

            agg: Dict[str, List[float]] = {}
            for k in sorted(ref_keys):
                dim = ref_lens[k]
                out_vec: List[float] = []
                for idx in range(dim):
                    vals = sorted(float(u["weight_deltas"][k][idx]) for u in updates)
                    if cfg.aggregation_method == "trimmed_mean" and len(vals) >= 3:
                        trimmed = vals[1:-1]
                        out_vec.append(round(sum(trimmed) / len(trimmed), 8))
                    else:
                        out_vec.append(round(float(statistics.median(vals)), 8))
                agg[k] = out_vec

            cand_sha = _sha256_canonical(
                {
                    "round_id": round_id,
                    "base_model_id": cfg.base_model_id,
                    "model_architecture_hash": cfg.model_architecture_hash,
                    "tokenizer_sha256": cfg.tokenizer_sha256,
                    "aggregated_deltas": agg,
                }
            )
            rec["aggregated_deltas"] = agg
            rec["candidate_checkpoint_sha256"] = cand_sha
            rec["state"] = "AGGREGATED"
            rec["updated_at"] = _utc_now()
            self._audit("ROUND_AGGREGATED", round_id, {"participants": len(updates), "candidate_sha256": cand_sha})
            return {
                "status": "AGGREGATED",
                "round_id": round_id,
                "participants": len(updates),
                "candidate_checkpoint_sha256": cand_sha,
                "aggregated_deltas": agg,
            }

    def evaluate_candidate(self, round_id: str, *, eval_loss: float, eval_score: float) -> Dict[str, Any]:
        """Apply explicit evaluation gate before human promotion approval."""
        self._require_enabled()
        with self._lock:
            rec = self._rounds.get(round_id)
            if rec is None:
                raise KeyError(f"Round '{round_id}' not found.")
            if rec["state"] != "AGGREGATED":
                raise RuntimeError(f"Cannot evaluate round in state '{rec['state']}'.")
            cfg: FederatedRoundConfig = rec["config"]
            passed = (float(eval_loss) <= cfg.max_eval_loss) and (float(eval_score) >= cfg.min_eval_score)
            rec["evaluation"] = {
                "eval_loss": float(eval_loss),
                "eval_score": float(eval_score),
                "max_eval_loss": cfg.max_eval_loss,
                "min_eval_score": cfg.min_eval_score,
                "passed": passed,
                "evaluated_at": _utc_now(),
            }
            rec["state"] = "EVAL_PASSED" if passed else "EVAL_FAILED"
            rec["updated_at"] = _utc_now()
            self._audit("CANDIDATE_EVALUATED", round_id, rec["evaluation"])
            return {"round_id": round_id, "state": rec["state"], "evaluation": rec["evaluation"]}

    def approve_and_promote(self, round_id: str, *, approver_id: str, reason: str = "") -> Dict[str, Any]:
        """Promote an `EVAL_PASSED` candidate only with explicit human approval."""
        self._require_enabled()
        clean_approver = (approver_id or "").strip()
        if not clean_approver:
            raise PermissionError("Explicit human approver_id is required for model promotion.")
        with self._lock:
            rec = self._rounds.get(round_id)
            if rec is None:
                raise KeyError(f"Round '{round_id}' not found.")
            if rec["state"] != "EVAL_PASSED":
                raise RuntimeError(f"Cannot promote round in state '{rec['state']}' (must be EVAL_PASSED).")
            prev_id = self._active_promoted_round_id
            rec["approval"] = {
                "approver_id": clean_approver,
                "reason": reason,
                "approved_at": _utc_now(),
                "previous_promoted_round_id": prev_id,
            }
            rec["state"] = "PROMOTED"
            rec["updated_at"] = _utc_now()
            self._active_promoted_round_id = round_id
            self._promotion_history.append(
                {
                    "round_id": round_id,
                    "candidate_checkpoint_sha256": rec["candidate_checkpoint_sha256"],
                    "approver_id": clean_approver,
                    "previous_promoted_round_id": prev_id,
                    "promoted_at": _utc_now(),
                }
            )
            self._audit("CANDIDATE_PROMOTED", round_id, rec["approval"])
            return {
                "status": "PROMOTED",
                "round_id": round_id,
                "candidate_checkpoint_sha256": rec["candidate_checkpoint_sha256"],
                "previous_promoted_round_id": prev_id,
            }

    def rollback_promotion(self, *, operator_id: str, reason: str = "OPERATOR_ROLLBACK") -> Dict[str, Any]:
        """Roll back the active promoted federated round to the previous promoted round (or base model)."""
        self._require_enabled()
        with self._lock:
            cur_id = self._active_promoted_round_id
            if not cur_id:
                return {"status": "NO_ACTIVE_PROMOTION", "active_promoted_round_id": None}
            rec = self._rounds[cur_id]
            prev_id = (rec.get("approval") or {}).get("previous_promoted_round_id")
            rec["state"] = "ROLLED_BACK"
            rec["updated_at"] = _utc_now()
            self._active_promoted_round_id = prev_id
            self._audit(
                "PROMOTION_ROLLED_BACK",
                cur_id,
                {"operator_id": operator_id, "reason": reason, "restored_round_id": prev_id},
            )
            return {
                "status": "ROLLED_BACK",
                "rolled_back_round_id": cur_id,
                "active_promoted_round_id": prev_id,
            }

    @staticmethod
    def _public_round(rec: Dict[str, Any]) -> Dict[str, Any]:
        cfg: FederatedRoundConfig = rec["config"]
        return {
            "round_id": rec["round_id"],
            "state": rec["state"],
            "base_model_id": cfg.base_model_id,
            "model_architecture_hash": cfg.model_architecture_hash,
            "tokenizer_sha256": cfg.tokenizer_sha256,
            "accepted_count": len(rec["accepted_updates"]),
            "rejected_count": len(rec["rejected_updates"]),
            "candidate_checkpoint_sha256": rec["candidate_checkpoint_sha256"],
            "evaluation": rec["evaluation"],
            "approval": rec["approval"],
        }
