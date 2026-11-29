"""
GajahMada GNNM — Persistent Hugging Face Dataset Registry (`dataset_registry.py`, Release 2.6).

Tracks every dataset across the strict 9-state governance lifecycle:
  `DISCOVERED` -> `PENDING_REVIEW` -> `APPROVED` / `REJECTED` ->
  `DOWNLOADING` -> `PROCESSING` -> `VALIDATED` -> `READY_FOR_TRAINING` -> `ARCHIVED`

Non-negotiable gate:
- ONLY datasets with `status == READY_FOR_TRAINING` may enter the training pipeline.
- Explicitly separates `discovered`, `downloaded`, `processed`, `approved`, and
  `actually_consumed_in_training` metrics so Observatory never conflates discovery with training.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import json
import os
import sqlite3
from typing import Any, Dict, List, Optional

from gajahmada_ai.gnnm.data.huggingface.license_validator import (
    DatasetLicenseValidator,
    ReviewerApprovalEvidence,
)


class DatasetStatus(str, Enum):
    DISCOVERED = "DISCOVERED"
    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    DOWNLOADING = "DOWNLOADING"
    PROCESSING = "PROCESSING"
    VALIDATED = "VALIDATED"
    READY_FOR_TRAINING = "READY_FOR_TRAINING"
    ARCHIVED = "ARCHIVED"


_ALLOWED_TRANSITIONS: Dict[DatasetStatus, set[DatasetStatus]] = {
    DatasetStatus.DISCOVERED: {DatasetStatus.PENDING_REVIEW, DatasetStatus.REJECTED, DatasetStatus.ARCHIVED},
    DatasetStatus.PENDING_REVIEW: {DatasetStatus.APPROVED, DatasetStatus.REJECTED, DatasetStatus.ARCHIVED},
    DatasetStatus.APPROVED: {DatasetStatus.DOWNLOADING, DatasetStatus.PROCESSING, DatasetStatus.REJECTED, DatasetStatus.ARCHIVED},
    DatasetStatus.REJECTED: {DatasetStatus.PENDING_REVIEW, DatasetStatus.ARCHIVED},
    DatasetStatus.DOWNLOADING: {DatasetStatus.PROCESSING, DatasetStatus.APPROVED, DatasetStatus.REJECTED, DatasetStatus.ARCHIVED},
    DatasetStatus.PROCESSING: {DatasetStatus.VALIDATED, DatasetStatus.APPROVED, DatasetStatus.REJECTED, DatasetStatus.ARCHIVED},
    DatasetStatus.VALIDATED: {DatasetStatus.READY_FOR_TRAINING, DatasetStatus.REJECTED, DatasetStatus.ARCHIVED},
    DatasetStatus.READY_FOR_TRAINING: {DatasetStatus.ARCHIVED, DatasetStatus.REJECTED},
    DatasetStatus.ARCHIVED: set(),
}


class HuggingFaceDatasetRegistry:
    """SQLite WAL-backed governance registry for Hugging Face datasets."""

    def __init__(self, db_path: Optional[str] = None):
        env_db = os.environ.get("GAJAHMADA_HF_REGISTRY_DB", "").strip()
        is_vercel = os.environ.get("VERCEL", "").strip() == "1"
        if db_path:
            self.db_path = db_path
            self.storage_mode = "EPHEMERAL_VERCEL_TMP" if (is_vercel and db_path.startswith("/tmp")) else "PERSISTENT_SQLITE_WAL"
        elif env_db:
            self.db_path = env_db
            self.storage_mode = "PERSISTENT_SQLITE_WAL"
        elif is_vercel:
            self.db_path = "/tmp/hf_dataset_registry.db"
            self.storage_mode = "EPHEMERAL_VERCEL_TMP"
        else:
            self.db_path = "knowledge_store/hf_dataset_registry.db"
            self.storage_mode = "PERSISTENT_SQLITE_WAL"
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self.license_validator = DatasetLicenseValidator()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hf_datasets (
                    dataset_id TEXT PRIMARY KEY,
                    repository TEXT NOT NULL,
                    revision TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    category TEXT NOT NULL,
                    languages_json TEXT NOT NULL,
                    raw_license TEXT NOT NULL,
                    normalized_license TEXT NOT NULL,
                    license_category TEXT NOT NULL,
                    attribution_notice TEXT NOT NULL,
                    commercial_production INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL,
                    governance_note TEXT NOT NULL DEFAULT '',
                    approval_evidence_json TEXT,
                    raw_records INTEGER NOT NULL DEFAULT 0,
                    accepted_records INTEGER NOT NULL DEFAULT 0,
                    rejected_records INTEGER NOT NULL DEFAULT 0,
                    training_tokens INTEGER NOT NULL DEFAULT 0,
                    validation_tokens INTEGER NOT NULL DEFAULT 0,
                    consumed_training_tokens INTEGER NOT NULL DEFAULT 0,
                    quality_score REAL NOT NULL DEFAULT 0.0,
                    download_progress REAL NOT NULL DEFAULT 0.0,
                    filtering_progress REAL NOT NULL DEFAULT 0.0,
                    manifest_path TEXT,
                    content_hash TEXT,
                    tokenizer_hash TEXT,
                    discovered_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    history_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def register_discovered(
        self,
        dataset_id: str,
        repository: str,
        revision: str,
        category: str,
        languages: Optional[List[str]] = None,
        raw_license: Optional[str | List[str]] = None,
        source_url: Optional[str] = None,
        commercial_production: bool = True,
    ) -> Dict[str, Any]:
        """Register a newly discovered dataset (`DISCOVERED`, or `REJECTED` if restricted license)."""
        now = datetime.now(timezone.utc).isoformat()
        lic_eval = self.license_validator.evaluate_for_corpus(
            repository=repository,
            revision=revision,
            raw_license=raw_license,
            commercial_production=commercial_production,
            source_url=source_url,
        )
        initial_status = (
            DatasetStatus.REJECTED
            if lic_eval["governance_status"] == "REJECTED"
            else DatasetStatus.DISCOVERED
        )
        note = "; ".join(lic_eval["errors"]) if lic_eval["errors"] else lic_eval["governance_status"]
        raw_lic_str = (
            raw_license
            if isinstance(raw_license, str)
            else (", ".join(raw_license) if isinstance(raw_license, list) else "")
        )
        history = [{"at": now, "from": None, "to": initial_status.value, "note": note}]

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO hf_datasets (
                    dataset_id, repository, revision, source_url, category, languages_json,
                    raw_license, normalized_license, license_category, attribution_notice,
                    commercial_production, status, governance_note, approval_evidence_json,
                    discovered_at, updated_at, history_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
                """,
                (
                    dataset_id,
                    repository,
                    revision,
                    lic_eval["source_url"],
                    category,
                    json.dumps(languages or []),
                    raw_lic_str,
                    lic_eval["normalized_license"],
                    lic_eval["license_category"],
                    lic_eval["attribution_notice"],
                    1 if commercial_production else 0,
                    initial_status.value,
                    note,
                    now,
                    now,
                    json.dumps(history),
                ),
            )
            conn.commit()
        return self.get(dataset_id)  # type: ignore[return-value]

    def submit_for_review(self, dataset_id: str, note: str = "Submitted for manual license & card review") -> Dict[str, Any]:
        return self._transition(dataset_id, DatasetStatus.PENDING_REVIEW, note=note)

    def approve_dataset(
        self,
        dataset_id: str,
        evidence: ReviewerApprovalEvidence | Dict[str, Any],
        require_signature: bool = False,
    ) -> Dict[str, Any]:
        """Validate manual `ReviewerApprovalEvidence` before transitioning to `APPROVED`."""
        rec = self.get(dataset_id)
        if rec is None:
            raise KeyError(f"Dataset '{dataset_id}' not found in registry.")

        cur_status = DatasetStatus(rec["status"])
        if cur_status == DatasetStatus.DISCOVERED:
            self._transition(dataset_id, DatasetStatus.PENDING_REVIEW, note="Auto-queued for approval verification")
            rec = self.get(dataset_id)  # type: ignore[assignment]

        check = self.license_validator.verify_approval_evidence(
            evidence=evidence,
            expected_dataset_id=dataset_id,
            expected_repository=rec["repository"],
            expected_revision=rec["revision"],
            commercial_production=bool(rec["commercial_production"]),
            require_signature=require_signature,
        )
        if not check["valid"]:
            raise ValueError(f"DATASET_APPROVAL_REJECTED: {check['errors']}")

        ev_dict = evidence.to_dict() if isinstance(evidence, ReviewerApprovalEvidence) else dict(evidence)
        return self._transition(
            dataset_id,
            DatasetStatus.APPROVED,
            note=f"Approved by {check['reviewer_id']} ({check['normalized_license']})",
            updates={
                "approval_evidence_json": json.dumps(ev_dict),
                "normalized_license": check["normalized_license"],
                "license_category": check["license_category"],
            },
        )

    def reject_dataset(self, dataset_id: str, reason: str) -> Dict[str, Any]:
        return self._transition(dataset_id, DatasetStatus.REJECTED, note=reason)

    def update_processing_progress(
        self,
        dataset_id: str,
        status: DatasetStatus,
        download_progress: Optional[float] = None,
        filtering_progress: Optional[float] = None,
        raw_records: Optional[int] = None,
        accepted_records: Optional[int] = None,
        rejected_records: Optional[int] = None,
        training_tokens: Optional[int] = None,
        validation_tokens: Optional[int] = None,
        quality_score: Optional[float] = None,
        manifest_path: Optional[str] = None,
        content_hash: Optional[str] = None,
        tokenizer_hash: Optional[str] = None,
        note: str = "",
    ) -> Dict[str, Any]:
        updates: Dict[str, Any] = {}
        if download_progress is not None:
            updates["download_progress"] = round(max(0.0, min(1.0, float(download_progress))), 4)
        if filtering_progress is not None:
            updates["filtering_progress"] = round(max(0.0, min(1.0, float(filtering_progress))), 4)
        if raw_records is not None:
            updates["raw_records"] = int(raw_records)
        if accepted_records is not None:
            updates["accepted_records"] = int(accepted_records)
        if rejected_records is not None:
            updates["rejected_records"] = int(rejected_records)
        if training_tokens is not None:
            updates["training_tokens"] = int(training_tokens)
        if validation_tokens is not None:
            updates["validation_tokens"] = int(validation_tokens)
        if quality_score is not None:
            updates["quality_score"] = round(float(quality_score), 4)
        if manifest_path is not None:
            updates["manifest_path"] = manifest_path
        if content_hash is not None:
            updates["content_hash"] = content_hash
        if tokenizer_hash is not None:
            updates["tokenizer_hash"] = tokenizer_hash

        rec = self.get(dataset_id)
        if rec is None:
            raise KeyError(f"Dataset '{dataset_id}' not found.")
        if DatasetStatus(rec["status"]) == status:
            return self._apply_updates(dataset_id, updates)
        return self._transition(dataset_id, status, note=note or f"Moved to {status.value}", updates=updates)

    def mark_ready_for_training(self, dataset_id: str) -> Dict[str, Any]:
        """Promote a `VALIDATED` dataset with verified manifest & content hash to `READY_FOR_TRAINING`."""
        rec = self.get(dataset_id)
        if rec is None:
            raise KeyError(f"Dataset '{dataset_id}' not found.")
        if DatasetStatus(rec["status"]) != DatasetStatus.VALIDATED:
            raise ValueError(f"Dataset '{dataset_id}' must be VALIDATED before READY_FOR_TRAINING (current={rec['status']}).")
        if int(rec["accepted_records"]) <= 0 or not rec["content_hash"] or not rec["manifest_path"]:
            raise ValueError("READY_FOR_TRAINING requires accepted_records > 0, content_hash, and manifest_path.")
        if not rec["approval_evidence"]:
            raise ValueError("READY_FOR_TRAINING requires verified ReviewerApprovalEvidence.")
        return self._transition(dataset_id, DatasetStatus.READY_FOR_TRAINING, note="Validated & cleared for GNNM training")

    def record_actual_training_consumption(self, dataset_id: str, tokens_consumed: int) -> Dict[str, Any]:
        """Record tokens ACTUALLY consumed by GNNMTrainer (separate from prepared dataset token count)."""
        self.assert_ready_for_training(dataset_id)
        rec = self.get(dataset_id)
        assert rec is not None
        new_total = int(rec["consumed_training_tokens"]) + max(0, int(tokens_consumed))
        return self._apply_updates(dataset_id, {"consumed_training_tokens": new_total})

    def assert_ready_for_training(self, dataset_id: str) -> Dict[str, Any]:
        rec = self.get(dataset_id)
        if rec is None:
            raise KeyError(f"Dataset '{dataset_id}' not registered.")
        if rec["status"] != DatasetStatus.READY_FOR_TRAINING.value:
            raise PermissionError(
                f"DATASET_NOT_READY_FOR_TRAINING: '{dataset_id}' has status '{rec['status']}' "
                "(only READY_FOR_TRAINING datasets may enter training)."
            )
        return rec

    def get_training_ready_datasets(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        all_ready = self.list_datasets(status=DatasetStatus.READY_FOR_TRAINING)
        if category:
            return [d for d in all_ready if d["category"] == category]
        return all_ready

    def get(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM hf_datasets WHERE dataset_id = ?", (dataset_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def list_datasets(self, status: Optional[DatasetStatus | str] = None) -> List[Dict[str, Any]]:
        st_val = status.value if isinstance(status, DatasetStatus) else status
        with self._connect() as conn:
            if st_val:
                rows = conn.execute("SELECT * FROM hf_datasets WHERE status = ? ORDER BY updated_at DESC", (st_val,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM hf_datasets ORDER BY updated_at DESC").fetchall()
        return [self._row_to_dict(r) for r in rows]

    def summary_telemetry(self, target_token_budget: int = 3_276_800_000) -> Dict[str, Any]:
        """Honest Observatory summary strictly distinguishing discovered vs. approved vs. ready vs. consumed."""
        items = self.list_datasets()
        by_status: Dict[str, int] = {s.value: 0 for s in DatasetStatus}
        by_category: Dict[str, int] = {}
        by_language: Dict[str, int] = {}

        raw_total = 0
        accepted_total = 0
        rejected_total = 0
        prepared_train_tokens = 0
        prepared_val_tokens = 0
        consumed_tokens = 0

        for it in items:
            st = it["status"]
            by_status[st] = by_status.get(st, 0) + 1
            raw_total += int(it["raw_records"])
            accepted_total += int(it["accepted_records"])
            rejected_total += int(it["rejected_records"])
            if st == DatasetStatus.READY_FOR_TRAINING.value:
                prepared_train_tokens += int(it["training_tokens"])
                prepared_val_tokens += int(it["validation_tokens"])
            consumed_tokens += int(it["consumed_training_tokens"])
            cat = it["category"]
            by_category[cat] = by_category.get(cat, 0) + int(it["training_tokens"])
            for lg in it["languages"]:
                by_language[lg] = by_language.get(lg, 0) + 1

        q_scores = [float(it["quality_score"]) for it in items if float(it["quality_score"]) > 0.0]
        avg_quality = round(sum(q_scores) / len(q_scores), 4) if q_scores else 0.0
        downloaded_cnt = sum(1 for it in items if float(it["download_progress"]) >= 1.0)
        processed_cnt = sum(
            by_status[s.value]
            for s in (DatasetStatus.VALIDATED, DatasetStatus.READY_FOR_TRAINING)
        )
        consumed_ds_cnt = sum(1 for it in items if int(it["consumed_training_tokens"]) > 0)

        return {
            "storage_mode": self.storage_mode,
            "registered_total": len(items),
            "status_counts": by_status,
            "lifecycle_breakdown": {
                "discovered": len(items),
                "downloaded": downloaded_cnt,
                "processed": processed_cnt,
                "approved": sum(
                    by_status[s.value]
                    for s in (
                        DatasetStatus.APPROVED,
                        DatasetStatus.DOWNLOADING,
                        DatasetStatus.PROCESSING,
                        DatasetStatus.VALIDATED,
                        DatasetStatus.READY_FOR_TRAINING,
                    )
                ),
                "actually_consumed_in_training": consumed_ds_cnt,
            },
            "discovered_only_count": by_status[DatasetStatus.DISCOVERED.value] + by_status[DatasetStatus.PENDING_REVIEW.value],
            "approved_count": sum(
                by_status[s.value]
                for s in (
                    DatasetStatus.APPROVED,
                    DatasetStatus.DOWNLOADING,
                    DatasetStatus.PROCESSING,
                    DatasetStatus.VALIDATED,
                    DatasetStatus.READY_FOR_TRAINING,
                )
            ),
            "rejected_count": by_status[DatasetStatus.REJECTED.value],
            "pending_review_count": by_status[DatasetStatus.PENDING_REVIEW.value],
            "ready_for_training_count": by_status[DatasetStatus.READY_FOR_TRAINING.value],
            "avg_quality_score": avg_quality,
            "records": {
                "raw_records": raw_total,
                "accepted_records": accepted_total,
                "rejected_records": rejected_total,
            },
            "tokens": {
                "target_pretraining_budget": target_token_budget,
                "ready_training_tokens": prepared_train_tokens,
                "ready_validation_tokens": prepared_val_tokens,
                "actually_consumed_in_training_tokens": consumed_tokens,
                "prepared_budget_coverage_ratio": round(min(1.0, prepared_train_tokens / max(1, target_token_budget)), 6),
                "consumed_budget_progress_ratio": round(min(1.0, consumed_tokens / max(1, target_token_budget)), 6),
            },
            "category_token_distribution": by_category,
            "language_dataset_counts": by_language,
        }

    def _apply_updates(self, dataset_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
        if not updates:
            return self.get(dataset_id)  # type: ignore[return-value]
        updates = dict(updates)
        updates["updated_at"] = datetime.now(timezone.utc).isoformat()
        cols = ", ".join(f"{k} = ?" for k in updates)
        vals = list(updates.values()) + [dataset_id]
        with self._connect() as conn:
            conn.execute(f"UPDATE hf_datasets SET {cols} WHERE dataset_id = ?", vals)
            conn.commit()
        return self.get(dataset_id)  # type: ignore[return-value]

    def _transition(
        self,
        dataset_id: str,
        target: DatasetStatus,
        note: str = "",
        updates: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        rec = self.get(dataset_id)
        if rec is None:
            raise KeyError(f"Dataset '{dataset_id}' not found.")
        cur = DatasetStatus(rec["status"])
        if target not in _ALLOWED_TRANSITIONS.get(cur, set()):
            raise ValueError(f"INVALID_DATASET_TRANSITION: cannot move '{dataset_id}' from {cur.value} to {target.value}")

        now = datetime.now(timezone.utc).isoformat()
        hist = list(rec["history"])
        hist.append({"at": now, "from": cur.value, "to": target.value, "note": note})
        merged = dict(updates or {})
        merged["status"] = target.value
        merged["governance_note"] = note
        merged["history_json"] = json.dumps(hist)
        return self._apply_updates(dataset_id, merged)

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["languages"] = json.loads(d.pop("languages_json") or "[]")
        ev_raw = d.pop("approval_evidence_json")
        d["approval_evidence"] = json.loads(ev_raw) if ev_raw else None
        d["history"] = json.loads(d.pop("history_json") or "[]")
        d["commercial_production"] = bool(d["commercial_production"])
        return d
