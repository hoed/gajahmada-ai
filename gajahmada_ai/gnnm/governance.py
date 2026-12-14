"""
GajahMada AI — Central Dataset License Governance, 12-Step Approval Pipeline & Checkpoint Lineage (`Phase 3`).

Features:
1. Supabase PostgreSQL canonical registry, with SQLite WAL available for isolated local tests.
2. Strict separation of **legal approval status** (`UNKNOWN`, `LICENSE_PENDING`,
   `LICENSE_REVIEW_REQUIRED`, `LICENSE_REJECTED`, `LICENSE_REVIEWED`,
   `APPROVED_FOR_TRAINING`, `APPROVED_FOR_COMMERCIAL_USE`) from **technical status**
   (`TECHNICAL_UNVERIFIED`, `TECHNICAL_VALIDATED`, `TECHNICAL_FAILED`).
3. Source-level license validation — NEVER assigns a blanket license to a multi-source corpus.
4. Enforced 12-step Dataset Approval Pipeline with mandatory human approval gate for
   non-trivial/ambiguous legal status and immutable SQLite audit log.
5. Versioned structured dataset manifests (dataset changes automatically bump manifest version).
6. Checkpoint-to-Dataset Lineage (`checkpoint_lineage` table) linking every checkpoint SHA-256
   to exact dataset IDs, versions, hashes, preprocessing version, config, contributors, step, and tokens.
7. Hard Training Eligibility Gate (`assert_training_eligible()`, `filter_approved_stream_keys()`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from contextlib import contextmanager
import hashlib
import json
import os
import sqlite3
import threading
import uuid
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

LEGAL_APPROVAL_STATUSES: Tuple[str, ...] = (
    "UNKNOWN",
    "LICENSE_PENDING",
    "LICENSE_REVIEW_REQUIRED",
    "LICENSE_REJECTED",
    "LICENSE_REVIEWED",
    "APPROVED_FOR_TRAINING",
    "APPROVED_FOR_COMMERCIAL_USE",
)

TECHNICAL_STATUSES: Tuple[str, ...] = (
    "TECHNICAL_UNVERIFIED",
    "TECHNICAL_VALIDATED",
    "TECHNICAL_FAILED",
)

ELIGIBLE_TRAINING_STATUSES = {"APPROVED_FOR_TRAINING", "APPROVED_FOR_COMMERCIAL_USE"}
ELIGIBLE_COMMERCIAL_STATUSES = {"APPROVED_FOR_COMMERCIAL_USE"}

APPROVAL_PIPELINE_STEPS: Tuple[str, ...] = (
    "dataset_discovery",
    "source_verification",
    "license_extraction",
    "license_compatibility_review",
    "attribution_requirement_check",
    "privacy_and_sensitive_data_review",
    "content_quality_assessment",
    "duplicate_detection",
    "dataset_fingerprinting",
    "human_approval",
    "dataset_manifest_generation",
    "training_eligibility_validation",
)

# Canonical SPDX / license classification for source-level review
PERMISSIVE_COMMERCIAL_LICENSES = {
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "0BSD",
    "CC0-1.0",
    "Unlicense",
}
ATTRIBUTION_OR_SHAREALIKE_TRAINING = {
    "CC-BY-4.0",
    "CC-BY-3.0",
    "CC-BY-SA-4.0",
    "CC-BY-SA-3.0",
    "ODbL-1.0",
    "ODC-By-1.0",
    "Open-Government-ID",
    "CDLA-Permissive-2.0",
    "OpenRAIL",  # Responsible AI License: permissive for training with use-based restrictions
}
RESTRICTED_OR_NON_COMMERCIAL = {
    "CC-BY-NC-4.0",
    "CC-BY-NC-SA-4.0",
    "CC-BY-ND-4.0",
    "GPL-3.0",
    "AGPL-3.0",
    "PROPRIETARY",
    "COPYRIGHTED_UNLICENSED",
}


class DatasetGovernanceError(ValueError):
    """Raised when a dataset fails license governance or training eligibility checks."""

    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.details = details or {}


class _PostgresRegistryConnection:
    def __init__(self, connection: Any):
        self._connection = connection

    def execute(self, query: str, params: Sequence[Any] = ()) -> Any:
        return self._connection.execute(query.replace("?", "%s"), tuple(params))

    def commit(self) -> None:
        self._connection.commit()

    def rollback(self) -> None:
        self._connection.rollback()

    def close(self) -> None:
        self._connection.close()


@dataclass
class DatasetSourceRecord:
    """All 22+ required metadata fields for a single dataset source."""

    dataset_id: str
    dataset_name: str
    source_url: str
    publisher_owner: str
    version: str
    download_timestamp: str
    license_identifier: str
    license_url: str
    copyright_info: str
    terms_of_use: str
    attribution_requirements: str
    commercial_use_permission: str  # ALLOWED | PROHIBITED | REQUIRES_REVIEW | UNKNOWN
    redistribution_permission: str  # ALLOWED | PROHIBITED | REQUIRES_REVIEW | UNKNOWN
    derivative_work_permission: str  # ALLOWED | PROHIBITED | REQUIRES_REVIEW | UNKNOWN
    data_processing_method: str
    language: str
    domain_category: str
    dataset_hash: str
    dataset_size_bytes: int
    record_count: int
    approval_status: str = "UNKNOWN"
    technical_status: str = "TECHNICAL_UNVERIFIED"
    reviewer: str = ""
    review_timestamp: str = ""
    manifest_version: int = 1
    pipeline_steps_json: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class DatasetGovernanceRegistry:
    """
    Dataset Governance Registry enforcing source-level licensing,
    the 12-step approval pipeline, versioned manifests, and checkpoint data lineage.

    Set ``GAJAHMADA_REGISTRY_DATABASE_URL`` to use the canonical PostgreSQL registry.
    SQLite is retained for isolated local development and tests; production training
    must request PostgreSQL explicitly.
    """

    def __init__(
        self,
        db_path: str = "./data/dataset_governance.db",
        *,
        db_url: Optional[str] = None,
        require_postgres: bool = False,
    ):
        self.db_path = os.path.abspath(db_path)
        raw_url = db_url or os.environ.get("GAJAHMADA_REGISTRY_DATABASE_URL", "").strip()
        if not raw_url and not require_postgres:
            raw_url = os.environ.get("DATABASE_URL", "").strip()
        try:
            from gajahmada_ai.enrollment.storage import _normalize_postgres_url

            self.db_url = _normalize_postgres_url(raw_url)
        except Exception:
            self.db_url = raw_url
        self.backend = "sqlite"
        self._psycopg = None
        self._dict_row = None
        if self.db_url:
            if not self.db_url.startswith(("postgres://", "postgresql://")):
                raise DatasetGovernanceError(
                    "INVALID_REGISTRY_DATABASE_URL",
                    "The dataset governance registry URL must use PostgreSQL.",
                )
            try:
                import psycopg
                from psycopg.rows import dict_row
            except ImportError as exc:
                raise DatasetGovernanceError(
                    "POSTGRES_DRIVER_MISSING",
                    "Install psycopg[binary] to use the PostgreSQL dataset governance registry.",
                ) from exc
            self.backend = "postgresql"
            self._psycopg = psycopg
            self._dict_row = dict_row
        elif require_postgres:
            raise DatasetGovernanceError(
                "POSTGRES_REGISTRY_REQUIRED",
                "Training requires GAJAHMADA_REGISTRY_DATABASE_URL for the canonical PostgreSQL registry.",
            )
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        if self.backend == "postgresql":
            conn = self._psycopg.connect(
                self.db_url,
                autocommit=False,
                prepare_threshold=None,
                row_factory=self._dict_row,
            )
            try:
                yield _PostgresRegistryConnection(conn)
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
            return

        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        if self.backend == "postgresql":
            try:
                with self._connect() as conn:
                    tables = conn.execute(
                        """
                        SELECT
                            to_regclass('public.dataset_sources') AS dataset_sources,
                            to_regclass('public.dataset_manifests') AS dataset_manifests,
                            to_regclass('public.checkpoint_lineage') AS checkpoint_lineage,
                            to_regclass('public.governance_audit_log') AS governance_audit_log
                        """
                    ).fetchone()
                if not tables or any(value is None for value in tables.values()):
                    raise DatasetGovernanceError(
                        "GOVERNANCE_SCHEMA_MISSING",
                        "Apply the Supabase dataset governance schema before using the PostgreSQL registry.",
                    )
            except DatasetGovernanceError:
                raise
            except Exception as exc:
                raise DatasetGovernanceError(
                    "GOVERNANCE_DATABASE_UNAVAILABLE",
                    "Could not connect to the configured PostgreSQL dataset governance registry.",
                ) from exc
            return

        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS dataset_sources (
                    dataset_id TEXT PRIMARY KEY,
                    dataset_name TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    publisher_owner TEXT NOT NULL,
                    version TEXT NOT NULL,
                    download_timestamp TEXT NOT NULL,
                    license_identifier TEXT NOT NULL,
                    license_url TEXT NOT NULL,
                    copyright_info TEXT NOT NULL,
                    terms_of_use TEXT NOT NULL,
                    attribution_requirements TEXT NOT NULL,
                    commercial_use_permission TEXT NOT NULL,
                    redistribution_permission TEXT NOT NULL,
                    derivative_work_permission TEXT NOT NULL,
                    data_processing_method TEXT NOT NULL,
                    language TEXT NOT NULL,
                    domain_category TEXT NOT NULL,
                    dataset_hash TEXT NOT NULL,
                    dataset_size_bytes INTEGER NOT NULL,
                    record_count INTEGER NOT NULL,
                    approval_status TEXT NOT NULL,
                    technical_status TEXT NOT NULL,
                    reviewer TEXT NOT NULL DEFAULT '',
                    review_timestamp TEXT NOT NULL DEFAULT '',
                    manifest_version INTEGER NOT NULL DEFAULT 1,
                    pipeline_steps_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dataset_manifests (
                    manifest_id TEXT PRIMARY KEY,
                    dataset_id TEXT NOT NULL,
                    manifest_version INTEGER NOT NULL,
                    manifest_sha256 TEXT NOT NULL,
                    manifest_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(dataset_id, manifest_version)
                );

                CREATE TABLE IF NOT EXISTS checkpoint_lineage (
                    lineage_id TEXT PRIMARY KEY,
                    checkpoint_sha256 TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    dataset_ids_json TEXT NOT NULL,
                    dataset_versions_json TEXT NOT NULL,
                    dataset_hashes_json TEXT NOT NULL,
                    training_manifest_sha256 TEXT NOT NULL,
                    preprocessing_version TEXT NOT NULL,
                    training_config_json TEXT NOT NULL,
                    node_contributors_json TEXT NOT NULL,
                    global_step INTEGER NOT NULL,
                    tokens_processed INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS governance_audit_log (
                    event_id TEXT PRIMARY KEY,
                    dataset_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    prev_event_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_governance_audit_source_action
                    ON governance_audit_log (dataset_id, action, created_at DESC, event_id DESC);

                CREATE TRIGGER IF NOT EXISTS governance_audit_log_no_update
                BEFORE UPDATE ON governance_audit_log
                BEGIN
                    SELECT RAISE(ABORT, 'governance audit log is append-only');
                END;

                CREATE TRIGGER IF NOT EXISTS governance_audit_log_no_delete
                BEFORE DELETE ON governance_audit_log
                BEGIN
                    SELECT RAISE(ABORT, 'governance audit log is append-only');
                END;
                """
            )
            conn.commit()

    def _append_audit(self, conn: Any, dataset_id: str, action: str, actor: str, details: Dict[str, Any]) -> str:
        if self.backend == "postgresql":
            conn.execute("SELECT pg_advisory_xact_lock(hashtext('dataset_governance_audit_log'))")
        row = conn.execute(
            "SELECT event_hash, created_at FROM governance_audit_log "
            "ORDER BY created_at DESC, event_id DESC LIMIT 1"
        ).fetchone()
        prev_hash = row["event_hash"] if row else ("0" * 64)
        created_at = _utc_now()
        if row and created_at <= row["created_at"]:
            created_at = (
                datetime.fromisoformat(row["created_at"]) + timedelta(microseconds=1)
            ).isoformat()
        event_id = f"gov-{uuid.uuid4().hex[:12]}"
        payload = {
            "event_id": event_id,
            "dataset_id": dataset_id,
            "action": action,
            "actor": actor,
            "details": details,
            "prev_event_hash": prev_hash,
            "created_at": created_at,
        }
        ev_hash = _canonical_sha256(payload)
        conn.execute(
            """
            INSERT INTO governance_audit_log (
                event_id, dataset_id, action, actor, details_json, prev_event_hash, event_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (event_id, dataset_id, action, actor, json.dumps(details, sort_keys=True), prev_hash, ev_hash, created_at),
        )
        return ev_hash

    def register_source(self, record: DatasetSourceRecord, actor: str = "system") -> DatasetSourceRecord:
        if record.approval_status not in LEGAL_APPROVAL_STATUSES:
            raise DatasetGovernanceError("INVALID_APPROVAL_STATUS", f"Unknown approval status: {record.approval_status}")
        if record.technical_status not in TECHNICAL_STATUSES:
            raise DatasetGovernanceError("INVALID_TECHNICAL_STATUS", f"Unknown technical status: {record.technical_status}")

        now = _utc_now()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT dataset_hash, manifest_version FROM dataset_sources WHERE dataset_id = ?",
                (record.dataset_id,),
            ).fetchone()
            if existing is not None:
                if existing["dataset_hash"] != record.dataset_hash:
                    record.manifest_version = int(existing["manifest_version"]) + 1
                else:
                    record.manifest_version = int(existing["manifest_version"])

            conn.execute(
                """
                INSERT INTO dataset_sources (
                    dataset_id, dataset_name, source_url, publisher_owner, version,
                    download_timestamp, license_identifier, license_url, copyright_info,
                    terms_of_use, attribution_requirements, commercial_use_permission,
                    redistribution_permission, derivative_work_permission, data_processing_method,
                    language, domain_category, dataset_hash, dataset_size_bytes, record_count,
                    approval_status, technical_status, reviewer, review_timestamp,
                    manifest_version, pipeline_steps_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    dataset_name = excluded.dataset_name,
                    source_url = excluded.source_url,
                    publisher_owner = excluded.publisher_owner,
                    version = excluded.version,
                    download_timestamp = excluded.download_timestamp,
                    license_identifier = excluded.license_identifier,
                    license_url = excluded.license_url,
                    copyright_info = excluded.copyright_info,
                    terms_of_use = excluded.terms_of_use,
                    attribution_requirements = excluded.attribution_requirements,
                    commercial_use_permission = excluded.commercial_use_permission,
                    redistribution_permission = excluded.redistribution_permission,
                    derivative_work_permission = excluded.derivative_work_permission,
                    data_processing_method = excluded.data_processing_method,
                    language = excluded.language,
                    domain_category = excluded.domain_category,
                    dataset_hash = excluded.dataset_hash,
                    dataset_size_bytes = excluded.dataset_size_bytes,
                    record_count = excluded.record_count,
                    approval_status = excluded.approval_status,
                    technical_status = excluded.technical_status,
                    reviewer = excluded.reviewer,
                    review_timestamp = excluded.review_timestamp,
                    manifest_version = excluded.manifest_version,
                    pipeline_steps_json = excluded.pipeline_steps_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record.dataset_id,
                    record.dataset_name,
                    record.source_url,
                    record.publisher_owner,
                    record.version,
                    record.download_timestamp,
                    record.license_identifier,
                    record.license_url,
                    record.copyright_info,
                    record.terms_of_use,
                    record.attribution_requirements,
                    record.commercial_use_permission,
                    record.redistribution_permission,
                    record.derivative_work_permission,
                    record.data_processing_method,
                    record.language,
                    record.domain_category,
                    record.dataset_hash,
                    int(record.dataset_size_bytes),
                    int(record.record_count),
                    record.approval_status,
                    record.technical_status,
                    record.reviewer,
                    record.review_timestamp,
                    int(record.manifest_version),
                    json.dumps(record.pipeline_steps_json, sort_keys=True),
                    now,
                ),
            )
            self._append_audit(
                conn,
                record.dataset_id,
                "REGISTER_SOURCE",
                actor,
                {
                    "license_identifier": record.license_identifier,
                    "approval_status": record.approval_status,
                    "technical_status": record.technical_status,
                    "manifest_version": record.manifest_version,
                },
            )
            conn.commit()
        return record

    def get_source(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM dataset_sources WHERE dataset_id = ?", (dataset_id,)).fetchone()
            if row is None:
                return None
            d = dict(row)
            d["pipeline_steps"] = json.loads(d.pop("pipeline_steps_json") or "{}")
            return d

    def list_sources(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM dataset_sources ORDER BY dataset_id").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["pipeline_steps"] = json.loads(d.pop("pipeline_steps_json") or "{}")
                out.append(d)
            return out

    def run_approval_pipeline(
        self,
        dataset_id: str,
        *,
        privacy_reviewed: bool = True,
        quality_passed: bool = True,
        duplicates_checked: bool = True,
        actor: str = "governance_pipeline",
    ) -> Dict[str, Any]:
        """
        Execute automated Steps 1–9 of the 12-step Dataset Approval Pipeline.
        NEVER auto-promotes `UNKNOWN`, `PENDING`, or legally ambiguous sources to
        `APPROVED_FOR_TRAINING` / `APPROVED_FOR_COMMERCIAL_USE` without explicit `human_approval()`.
        """
        src = self.get_source(dataset_id)
        if src is None:
            raise DatasetGovernanceError("DATASET_NOT_FOUND", f"Dataset '{dataset_id}' not registered.")

        lic = str(src["license_identifier"] or "").strip()
        steps: Dict[str, Dict[str, Any]] = {}
        steps["dataset_discovery"] = {"passed": bool(src["dataset_id"] and src["dataset_name"])}
        steps["source_verification"] = {"passed": bool(src["source_url"] and src["publisher_owner"])}
        steps["license_extraction"] = {
            "passed": bool(
                lic
                and lic.upper() not in ("UNKNOWN", "NONE", "")
                and str(src["license_url"] or "").strip()
            ),
            "license_identifier": lic,
            "license_url": src["license_url"],
        }

        if lic in RESTRICTED_OR_NON_COMMERCIAL:
            legal_compat = False
            new_legal_status = "LICENSE_REJECTED"
            compat_reason = f"Restricted/non-commercial/unlicensed identifier '{lic}'"
        elif lic in PERMISSIVE_COMMERCIAL_LICENSES or lic in ATTRIBUTION_OR_SHAREALIKE_TRAINING:
            legal_compat = True
            new_legal_status = "LICENSE_REVIEWED"
            compat_reason = f"SPDX license '{lic}' reviewed; awaiting human approval gate"
        else:
            legal_compat = False
            new_legal_status = "LICENSE_REVIEW_REQUIRED" if lic and lic.upper() != "UNKNOWN" else "UNKNOWN"
            compat_reason = f"License '{lic}' requires manual legal review (no automated legal certainty)"

        steps["license_compatibility_review"] = {"passed": legal_compat, "reason": compat_reason}
        steps["attribution_requirement_check"] = {
            "passed": bool(src["attribution_requirements"]) or (lic in PERMISSIVE_COMMERCIAL_LICENSES)
        }
        steps["privacy_and_sensitive_data_review"] = {"passed": bool(privacy_reviewed)}
        steps["content_quality_assessment"] = {"passed": bool(quality_passed and int(src["record_count"]) > 0)}
        steps["duplicate_detection"] = {"passed": bool(duplicates_checked)}
        steps["dataset_fingerprinting"] = {"passed": bool(src["dataset_hash"] and len(str(src["dataset_hash"])) >= 16)}
        steps["dataset_fingerprinting"]["dataset_hash"] = src["dataset_hash"]

        tech_ok = all(
            steps[s]["passed"]
            for s in (
                "dataset_discovery",
                "source_verification",
                "privacy_and_sensitive_data_review",
                "content_quality_assessment",
                "duplicate_detection",
                "dataset_fingerprinting",
            )
        )
        new_tech_status = "TECHNICAL_VALIDATED" if tech_ok else "TECHNICAL_FAILED"

        # Preserve prior human rejection or prior human approval only if hash unchanged
        cur_legal = src["approval_status"]
        if cur_legal == "LICENSE_REJECTED":
            new_legal_status = "LICENSE_REJECTED"
        elif cur_legal in ELIGIBLE_TRAINING_STATUSES and legal_compat and tech_ok:
            new_legal_status = cur_legal

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE dataset_sources
                SET approval_status = ?, technical_status = ?, pipeline_steps_json = ?, updated_at = ?
                WHERE dataset_id = ?
                """,
                (new_legal_status, new_tech_status, json.dumps(steps, sort_keys=True), _utc_now(), dataset_id),
            )
            self._append_audit(
                conn,
                dataset_id,
                "RUN_APPROVAL_PIPELINE",
                actor,
                {"approval_status": new_legal_status, "technical_status": new_tech_status, "steps": steps},
            )
            conn.commit()

        return {
            "dataset_id": dataset_id,
            "approval_status": new_legal_status,
            "technical_status": new_tech_status,
            "steps": steps,
            "human_approval_required": new_legal_status not in ELIGIBLE_TRAINING_STATUSES,
        }

    def human_approve(
        self,
        dataset_id: str,
        *,
        reviewer: str,
        target_status: str,
        notes: str = "",
    ) -> Dict[str, Any]:
        """Step 10: Explicit human operator legal approval or rejection gate."""
        if not reviewer.strip():
            raise DatasetGovernanceError("REVIEWER_REQUIRED", "Non-empty reviewer identity is required.")
        if target_status not in LEGAL_APPROVAL_STATUSES:
            raise DatasetGovernanceError("INVALID_APPROVAL_STATUS", f"Invalid target_status: {target_status}")
        src = self.get_source(dataset_id)
        if src is None:
            raise DatasetGovernanceError("DATASET_NOT_FOUND", f"Dataset '{dataset_id}' not found.")

        if target_status in ELIGIBLE_TRAINING_STATUSES:
            if src["technical_status"] != "TECHNICAL_VALIDATED":
                raise DatasetGovernanceError(
                    "TECHNICAL_VALIDATION_REQUIRED",
                    f"Dataset '{dataset_id}' has technical_status={src['technical_status']}; validate technically before approval.",
                )
            lic = str(src["license_identifier"] or "").strip()
            if lic in RESTRICTED_OR_NON_COMMERCIAL or not lic or lic.upper() == "UNKNOWN":
                raise DatasetGovernanceError(
                    "INELIGIBLE_LICENSE",
                    f"Cannot approve dataset '{dataset_id}' with license '{lic}' for training.",
                )
            if target_status == "APPROVED_FOR_COMMERCIAL_USE" and src["commercial_use_permission"] != "ALLOWED":
                raise DatasetGovernanceError(
                    "COMMERCIAL_USE_NOT_PERMITTED",
                    f"Dataset '{dataset_id}' has commercial_use_permission={src['commercial_use_permission']}.",
                )

        now = _utc_now()
        steps = dict(src.get("pipeline_steps") or {})
        steps["human_approval"] = {
            "passed": target_status in ELIGIBLE_TRAINING_STATUSES,
            "reviewer": reviewer,
            "decision": target_status,
            "dataset_hash": src["dataset_hash"],
            "notes": notes,
            "timestamp": now,
        }
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE dataset_sources
                SET approval_status = ?, reviewer = ?, review_timestamp = ?, pipeline_steps_json = ?, updated_at = ?
                WHERE dataset_id = ?
                """,
                (target_status, reviewer, now, json.dumps(steps, sort_keys=True), now, dataset_id),
            )
            self._append_audit(
                conn,
                dataset_id,
                "HUMAN_APPROVAL_DECISION",
                reviewer,
                {
                    "target_status": target_status,
                    "notes": notes,
                    "dataset_hash": src["dataset_hash"],
                    "license_identifier": src["license_identifier"],
                    "license_url": src["license_url"],
                },
            )
            conn.commit()
        return {"dataset_id": dataset_id, "approval_status": target_status, "reviewer": reviewer, "review_timestamp": now}

    def generate_dataset_manifest(self, dataset_id: str, actor: str = "governance_pipeline") -> Dict[str, Any]:
        """Step 11: Generate structured, versioned Dataset Manifest."""
        src = self.get_source(dataset_id)
        if src is None:
            raise DatasetGovernanceError("DATASET_NOT_FOUND", f"Dataset '{dataset_id}' not found.")
        ver = int(src["manifest_version"])
        manifest = {
            "dataset_id": src["dataset_id"],
            "dataset_name": src["dataset_name"],
            "source": src["source_url"],
            "publisher": src["publisher_owner"],
            "version": src["version"],
            "manifest_version": ver,
            "license": {
                "spdx_id": src["license_identifier"],
                "license_url": src["license_url"],
                "verification_status": src["approval_status"],
                "commercial_use": src["commercial_use_permission"],
                "redistribution": src["redistribution_permission"],
                "derivative_work": src["derivative_work_permission"],
                "attribution_requirements": src["attribution_requirements"],
            },
            "technical": {
                "status": src["technical_status"],
                "language": src["language"],
                "domain_category": src["domain_category"],
                "record_count": src["record_count"],
                "size_bytes": src["dataset_size_bytes"],
                "processing_method": src["data_processing_method"],
            },
            "approval": {
                "status": src["approval_status"],
                "approved_by": src["reviewer"] or None,
                "reviewed_at": src["review_timestamp"] or None,
            },
            "integrity": {
                "sha256": src["dataset_hash"],
            },
            "generated_at": _utc_now(),
        }
        m_sha = _canonical_sha256(manifest)
        manifest["integrity"]["manifest_sha256"] = m_sha
        manifest_id = f"{dataset_id}:v{ver}:{m_sha[:10]}"

        steps = dict(src.get("pipeline_steps") or {})
        steps["dataset_manifest_generation"] = {"passed": True, "manifest_id": manifest_id, "manifest_sha256": m_sha}
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO dataset_manifests (
                    manifest_id, dataset_id, manifest_version, manifest_sha256, manifest_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id, manifest_version) DO UPDATE SET
                    manifest_id = excluded.manifest_id,
                    manifest_sha256 = excluded.manifest_sha256,
                    manifest_json = excluded.manifest_json,
                    created_at = excluded.created_at
                """,
                (manifest_id, dataset_id, ver, m_sha, json.dumps(manifest, indent=2, sort_keys=True), _utc_now()),
            )
            conn.execute(
                "UPDATE dataset_sources SET pipeline_steps_json = ?, updated_at = ? WHERE dataset_id = ?",
                (json.dumps(steps, sort_keys=True), _utc_now(), dataset_id),
            )
            self._append_audit(
                conn, dataset_id, "GENERATE_MANIFEST", actor, {"manifest_id": manifest_id, "manifest_sha256": m_sha}
            )
            conn.commit()
        return manifest

    def assert_training_eligible(
        self,
        dataset_ids: Sequence[str],
        *,
        require_commercial: bool = False,
        actor: str = "training_gate",
    ) -> Dict[str, Any]:
        """Step 12: Hard Training Eligibility Gate blocking UNKNOWN, PENDING, REVIEW_REQUIRED, or REJECTED."""
        allowed = ELIGIBLE_COMMERCIAL_STATUSES if require_commercial else ELIGIBLE_TRAINING_STATUSES
        blocked: Dict[str, str] = {}
        approved_sources: List[Dict[str, Any]] = []

        unique_dataset_ids = list(dict.fromkeys(dataset_ids))
        if not unique_dataset_ids:
            raise DatasetGovernanceError("EMPTY_DATASET_LIST", "At least one approved dataset_id is required for training.")

        placeholders = ", ".join("?" for _ in unique_dataset_ids)
        with self._connect() as conn:
            source_rows = conn.execute(
                f"SELECT * FROM dataset_sources WHERE dataset_id IN ({placeholders})",
                unique_dataset_ids,
            ).fetchall()
            audit_rows = conn.execute(
                f"""
                SELECT dataset_id, action, actor, details_json
                FROM governance_audit_log
                WHERE dataset_id IN ({placeholders})
                  AND action IN (?, ?)
                ORDER BY dataset_id, action, created_at DESC, event_id DESC
                """,
                (*unique_dataset_ids, "RUN_APPROVAL_PIPELINE", "HUMAN_APPROVAL_DECISION"),
            ).fetchall()

        source_by_id: Dict[str, Dict[str, Any]] = {}
        for row in source_rows:
            source = dict(row)
            source["pipeline_steps"] = json.loads(source.pop("pipeline_steps_json") or "{}")
            source_by_id[source["dataset_id"]] = source

        latest_audit: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for row in audit_rows:
            audit_key = (row["dataset_id"], row["action"])
            if audit_key not in latest_audit:
                latest_audit[audit_key] = {
                    "actor": row["actor"],
                    "details": json.loads(row["details_json"] or "{}"),
                }

        required_technical_steps = (
            "dataset_discovery",
            "source_verification",
            "privacy_and_sensitive_data_review",
            "content_quality_assessment",
            "duplicate_detection",
            "dataset_fingerprinting",
        )
        required_license_steps = (
            "license_extraction",
            "license_compatibility_review",
            "attribution_requirement_check",
        )

        for ds_id in unique_dataset_ids:
            src = source_by_id.get(ds_id)
            if src is None:
                blocked[ds_id] = "UNREGISTERED_DATASET"
                continue
            pipeline_steps = src.get("pipeline_steps") or {}
            failed_technical_steps = [
                step for step in required_technical_steps
                if not (pipeline_steps.get(step) or {}).get("passed")
            ]
            if src["technical_status"] != "TECHNICAL_VALIDATED" or failed_technical_steps:
                blocked[ds_id] = (
                    f"TECHNICAL_NOT_VALIDATED({src['technical_status']};"
                    f" failed_steps={','.join(failed_technical_steps)})"
                )
                continue
            if any(not (pipeline_steps.get(step) or {}).get("passed") for step in required_license_steps):
                blocked[ds_id] = "LICENSE_VERIFICATION_INCOMPLETE"
                continue
            if (
                not str(src["license_identifier"] or "").strip()
                or str(src["license_identifier"]).strip().upper() in ("UNKNOWN", "NONE")
                or src["license_identifier"] in RESTRICTED_OR_NON_COMMERCIAL
            ):
                blocked[ds_id] = f"LICENSE_INELIGIBLE({src['license_identifier']})"
                continue
            if src["approval_status"] not in allowed:
                blocked[ds_id] = f"LEGAL_INELIGIBLE({src['approval_status']})"
                continue
            approval = pipeline_steps.get("human_approval") or {}
            if (
                not approval.get("passed")
                or approval.get("decision") != src["approval_status"]
                or approval.get("dataset_hash") != src["dataset_hash"]
                or approval.get("reviewer") != src["reviewer"]
                or approval.get("timestamp") != src["review_timestamp"]
                or not str(src["reviewer"] or "").strip()
                or not str(src["review_timestamp"] or "").strip()
            ):
                blocked[ds_id] = "HUMAN_APPROVAL_EVIDENCE_MISSING_OR_STALE"
                continue
            pipeline_audit = latest_audit.get((ds_id, "RUN_APPROVAL_PIPELINE"))
            pipeline_details = pipeline_audit["details"] if pipeline_audit else {}
            audited_steps = pipeline_details.get("steps") or {}
            if (
                pipeline_details.get("technical_status") != "TECHNICAL_VALIDATED"
                or audited_steps.get("dataset_fingerprinting", {}).get("dataset_hash") != src["dataset_hash"]
                or audited_steps.get("license_extraction", {}).get("license_identifier") != src["license_identifier"]
                or audited_steps.get("license_extraction", {}).get("license_url") != src["license_url"]
                or not all((audited_steps.get(step) or {}).get("passed") for step in required_technical_steps)
                or not all((audited_steps.get(step) or {}).get("passed") for step in required_license_steps)
            ):
                blocked[ds_id] = "TECHNICAL_VALIDATION_AUDIT_EVIDENCE_MISSING_OR_STALE"
                continue
            human_audit = latest_audit.get((ds_id, "HUMAN_APPROVAL_DECISION"))
            human_details = human_audit["details"] if human_audit else {}
            if (
                not human_audit
                or human_audit["actor"] != src["reviewer"]
                or human_details.get("target_status") != src["approval_status"]
                or human_details.get("dataset_hash") != src["dataset_hash"]
                or human_details.get("license_identifier") != src["license_identifier"]
                or human_details.get("license_url") != src["license_url"]
            ):
                blocked[ds_id] = "HUMAN_APPROVAL_AUDIT_EVIDENCE_MISSING_OR_STALE"
                continue
            if require_commercial and src["commercial_use_permission"] != "ALLOWED":
                blocked[ds_id] = f"COMMERCIAL_USE_NOT_PERMITTED({src['commercial_use_permission']})"
                continue
            approved_sources.append(src)

        if blocked:
            with self._lock, self._connect() as conn:
                self._append_audit(
                    conn,
                    ",".join(unique_dataset_ids[:4]),
                    "TRAINING_ELIGIBILITY_BLOCKED",
                    actor,
                    {
                        "blocked": blocked,
                        "eligible_dataset_ids": [source["dataset_id"] for source in approved_sources],
                        "require_commercial": require_commercial,
                    },
                )
                conn.commit()
            raise DatasetGovernanceError(
                "TRAINING_ELIGIBILITY_FAILED",
                f"Training blocked by Dataset License Governance: {blocked}",
                details={
                    "blocked": blocked,
                    "eligible_dataset_ids": [source["dataset_id"] for source in approved_sources],
                },
            )

        with self._lock, self._connect() as conn:
            self._append_audit(
                conn,
                ",".join(unique_dataset_ids[:4]),
                "TRAINING_ELIGIBILITY_CONFIRMED",
                actor,
                {"dataset_ids": unique_dataset_ids, "require_commercial": require_commercial},
            )
            conn.commit()

        return {
            "eligible": True,
            "require_commercial": require_commercial,
            "dataset_count": len(approved_sources),
            "dataset_ids": [s["dataset_id"] for s in approved_sources],
            "dataset_hashes": {s["dataset_id"]: s["dataset_hash"] for s in approved_sources},
        }

    def record_checkpoint_lineage(
        self,
        *,
        checkpoint_sha256: str,
        model_name: str,
        dataset_ids: Sequence[str],
        training_manifest_sha256: str,
        preprocessing_version: str,
        training_config: Dict[str, Any],
        node_contributors: Sequence[str],
        global_step: int,
        tokens_processed: int,
    ) -> Dict[str, Any]:
        """Bind a saved/promoted checkpoint SHA-256 to its exact dataset lineage."""
        versions: Dict[str, str] = {}
        hashes: Dict[str, str] = {}
        for ds_id in dataset_ids:
            src = self.get_source(ds_id)
            if src is not None:
                versions[ds_id] = str(src["version"])
                hashes[ds_id] = str(src["dataset_hash"])
            else:
                versions[ds_id] = "UNKNOWN"
                hashes[ds_id] = "UNKNOWN"

        lineage_id = f"lin-{checkpoint_sha256[:12]}-s{global_step}"
        created_at = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO checkpoint_lineage (
                    lineage_id, checkpoint_sha256, model_name, dataset_ids_json,
                    dataset_versions_json, dataset_hashes_json, training_manifest_sha256,
                    preprocessing_version, training_config_json, node_contributors_json,
                    global_step, tokens_processed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lineage_id) DO UPDATE SET
                    checkpoint_sha256 = excluded.checkpoint_sha256,
                    model_name = excluded.model_name,
                    dataset_ids_json = excluded.dataset_ids_json,
                    dataset_versions_json = excluded.dataset_versions_json,
                    dataset_hashes_json = excluded.dataset_hashes_json,
                    training_manifest_sha256 = excluded.training_manifest_sha256,
                    preprocessing_version = excluded.preprocessing_version,
                    training_config_json = excluded.training_config_json,
                    node_contributors_json = excluded.node_contributors_json,
                    global_step = excluded.global_step,
                    tokens_processed = excluded.tokens_processed,
                    created_at = excluded.created_at
                """,
                (
                    lineage_id,
                    checkpoint_sha256,
                    model_name,
                    json.dumps(list(dataset_ids)),
                    json.dumps(versions, sort_keys=True),
                    json.dumps(hashes, sort_keys=True),
                    training_manifest_sha256,
                    preprocessing_version,
                    json.dumps(training_config, sort_keys=True),
                    json.dumps(list(node_contributors)),
                    int(global_step),
                    int(tokens_processed),
                    created_at,
                ),
            )
            self._append_audit(
                conn,
                ",".join(dataset_ids[:4]) or "unknown",
                "RECORD_CHECKPOINT_LINEAGE",
                model_name,
                {"lineage_id": lineage_id, "checkpoint_sha256": checkpoint_sha256, "global_step": global_step},
            )
            conn.commit()
        return {
            "lineage_id": lineage_id,
            "checkpoint_sha256": checkpoint_sha256,
            "dataset_ids": list(dataset_ids),
            "dataset_versions": versions,
            "dataset_hashes": hashes,
            "global_step": int(global_step),
            "tokens_processed": int(tokens_processed),
        }

    def get_checkpoint_lineage(self, checkpoint_sha256: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM checkpoint_lineage WHERE checkpoint_sha256 = ? ORDER BY created_at DESC LIMIT 1",
                (checkpoint_sha256,),
            ).fetchone()
            if row is None:
                return None
            return {
                "lineage_id": row["lineage_id"],
                "checkpoint_sha256": row["checkpoint_sha256"],
                "model_name": row["model_name"],
                "dataset_ids": json.loads(row["dataset_ids_json"]),
                "dataset_versions": json.loads(row["dataset_versions_json"]),
                "dataset_hashes": json.loads(row["dataset_hashes_json"]),
                "training_manifest_sha256": row["training_manifest_sha256"],
                "preprocessing_version": row["preprocessing_version"],
                "training_config": json.loads(row["training_config_json"]),
                "node_contributors": json.loads(row["node_contributors_json"]),
                "global_step": row["global_step"],
                "tokens_processed": row["tokens_processed"],
                "created_at": row["created_at"],
            }

    def list_audit_log(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM governance_audit_log ORDER BY created_at DESC, event_id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]


def filter_approved_stream_keys(
    stream_keys: Sequence[str],
    registry: DatasetGovernanceRegistry,
    stream_dataset_ids: Mapping[str, str],
) -> List[str]:
    """Return streams whose dataset records pass the live registry eligibility gate."""
    dataset_ids: Dict[str, str] = {}
    for stream_key in stream_keys:
        dataset_id = str(stream_dataset_ids.get(stream_key, "")).strip()
        if not dataset_id:
            raise DatasetGovernanceError(
                "STREAM_DATASET_ID_MISSING",
                f"Training stream '{stream_key}' has no canonical dataset_id.",
            )
        dataset_ids[stream_key] = dataset_id

    unique_ids = list(dict.fromkeys(dataset_ids.values()))
    try:
        eligibility = registry.assert_training_eligible(unique_ids, actor="training_stream_filter")
        eligible_ids = set(eligibility["dataset_ids"])
    except DatasetGovernanceError as exc:
        if exc.code != "TRAINING_ELIGIBILITY_FAILED":
            raise
        blocked_ids = set((exc.details.get("blocked") or {}).keys())
        eligible_ids = set(unique_ids) - blocked_ids

    return [stream_key for stream_key in stream_keys if dataset_ids[stream_key] in eligible_ids]
