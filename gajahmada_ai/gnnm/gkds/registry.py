"""
GajahMada AI — GKDS Dataset Registry (`registry.py`, Release 2.8).

SQLite WAL-backed governance registry managing:
- Explicit 9 GKDS states: DISCOVERED -> LICENSE_REVIEWED -> APPROVED -> INGESTED ->
  VALIDATED -> TRAINING_READY / RAG_READY (plus REJECTED & REVOKED).
- Mandatory license & provenance gate before APPROVED.
- Full 15-field metadata contract, dataset versioning, incremental ingestion hashes,
  rollback to prior version, and dataset revocation.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import sqlite3
from typing import Any, Dict, List, Optional

from gajahmada_ai.gnnm.data.huggingface.license_validator import DatasetLicenseValidator
from gajahmada_ai.gnnm.gkds.standard import (
    GKDS_ALLOWED_TRANSITIONS,
    GKDS_EVALUATED_SOURCE_CATALOG,
    GKDSDatasetMetadata,
    GKDSDatasetState,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class GKDSRegistry:
    """SQLite WAL-backed registry enforcing the GNNM Knowledge Dataset Standard (GKDS)."""

    def __init__(self, db_path: Optional[str] = None):
        env_db = os.environ.get("GAJAHMADA_GKDS_DB", "").strip()
        is_vercel = os.environ.get("VERCEL", "").strip() == "1"
        if db_path:
            self.db_path = db_path
            self.storage_mode = (
                "EPHEMERAL_VERCEL_TMP" if (is_vercel and db_path.startswith("/tmp")) else "PERSISTENT_SQLITE_WAL"
            )
        elif env_db:
            self.db_path = env_db
            self.storage_mode = "PERSISTENT_SQLITE_WAL"
        elif is_vercel:
            self.db_path = "/tmp/gkds_registry.db"
            self.storage_mode = "EPHEMERAL_VERCEL_TMP"
        else:
            self.db_path = "knowledge_store/gkds_registry.db"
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
                CREATE TABLE IF NOT EXISTS gkds_datasets (
                    dataset_name TEXT PRIMARY KEY,
                    publisher TEXT NOT NULL,
                    original_url TEXT NOT NULL,
                    license TEXT NOT NULL,
                    license_verification_status TEXT NOT NULL,
                    language TEXT NOT NULL,
                    domain_category TEXT NOT NULL,
                    document_count INTEGER NOT NULL DEFAULT 0,
                    token_count INTEGER NOT NULL DEFAULT 0,
                    content_hash TEXT NOT NULL DEFAULT '',
                    download_date TEXT NOT NULL DEFAULT '',
                    processing_version TEXT NOT NULL DEFAULT 'gkds-v2.8',
                    training_eligible INTEGER NOT NULL DEFAULT 0,
                    rag_eligible INTEGER NOT NULL DEFAULT 0,
                    quality_score REAL NOT NULL DEFAULT 0.0,
                    state TEXT NOT NULL,
                    dataset_version TEXT NOT NULL DEFAULT '1.0.0',
                    intended_roles_json TEXT NOT NULL,
                    provenance_notes TEXT NOT NULL DEFAULT '',
                    versions_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gkds_ingested_docs (
                    dataset_name TEXT NOT NULL,
                    doc_hash TEXT NOT NULL,
                    source_version TEXT NOT NULL,
                    split TEXT NOT NULL,
                    ingested_at TEXT NOT NULL,
                    PRIMARY KEY (dataset_name, doc_hash)
                )
                """
            )
            conn.commit()

    def register_dataset(self, meta: GKDSDatasetMetadata) -> Dict[str, Any]:
        if meta.state == GKDSDatasetState.APPROVED and meta.license_verification_status != "VERIFIED":
            raise PermissionError("Cannot register dataset as APPROVED before license & provenance verification.")

        now = _now_iso()
        initial_snap = {
            "version": meta.dataset_version,
            "state": meta.state.value,
            "content_hash": meta.content_hash,
            "document_count": meta.document_count,
            "token_count": meta.token_count,
            "quality_score": meta.quality_score,
            "recorded_at": now,
            "note": "Registered in GKDS registry",
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO gkds_datasets (
                    dataset_name, publisher, original_url, license, license_verification_status,
                    language, domain_category, document_count, token_count, content_hash,
                    download_date, processing_version, training_eligible, rag_eligible,
                    quality_score, state, dataset_version, intended_roles_json,
                    provenance_notes, versions_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meta.dataset_name,
                    meta.publisher,
                    meta.original_url,
                    meta.license,
                    meta.license_verification_status,
                    meta.language,
                    meta.domain_category,
                    int(meta.document_count),
                    int(meta.token_count),
                    meta.content_hash,
                    meta.download_date or now[:10],
                    meta.processing_version,
                    1 if meta.training_eligible else 0,
                    1 if meta.rag_eligible else 0,
                    float(meta.quality_score),
                    meta.state.value,
                    meta.dataset_version,
                    json.dumps(meta.intended_roles),
                    meta.provenance_notes,
                    json.dumps([initial_snap]),
                    now,
                ),
            )
            conn.commit()
        return self.get_dataset(meta.dataset_name) or {}

    def verify_license_and_provenance(
        self,
        dataset_name: str,
        reviewer_id: str,
        commercial_production: bool = True,
        allow_attribution_open: bool = True,
        rationale: str = "",
    ) -> Dict[str, Any]:
        row = self.get_dataset(dataset_name)
        if not row:
            raise KeyError(f"Dataset '{dataset_name}' not found in GKDSRegistry.")

        lic_check = self.license_validator.classify_license(row["license"])
        has_prov = bool(row["publisher"] and row["original_url"] and row["original_url"].startswith(("http://", "https://", "local://")))
        is_special_public = row["license"] in ("GOI_OPEN_DATA_PUBLIC_DOMAIN", "CC-BY-SA-3.0")
        lic_cat = lic_check.get("license_category", "unknown")
        permitted = (lic_cat in ("permissive", "attribution_required") and allow_attribution_open) or is_special_public
        if lic_cat in ("restricted", "non_commercial") and commercial_production:
            permitted = False

        new_lic_status = "VERIFIED" if (permitted and has_prov) else "REJECTED"
        new_state = GKDSDatasetState.LICENSE_REVIEWED.value if permitted and has_prov else GKDSDatasetState.REJECTED.value

        versions = list(row["versions"])
        versions.append({
            "version": row["dataset_version"],
            "state": new_state,
            "reviewer_id": reviewer_id,
            "license_verification_status": new_lic_status,
            "rationale": rationale or "; ".join(lic_check.get("reasons") or [f"category={lic_cat}"]),
            "recorded_at": _now_iso(),
        })
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE gkds_datasets
                SET license_verification_status = ?, state = ?, versions_json = ?, updated_at = ?
                WHERE dataset_name = ?
                """,
                (new_lic_status, new_state, json.dumps(versions), _now_iso(), dataset_name),
            )
            conn.commit()
        return self.get_dataset(dataset_name) or {}

    def transition_state(
        self,
        dataset_name: str,
        target_state: GKDSDatasetState,
        *,
        note: str = "",
        dataset_version: Optional[str] = None,
        document_count: Optional[int] = None,
        token_count: Optional[int] = None,
        content_hash: Optional[str] = None,
        quality_score: Optional[float] = None,
        training_eligible: Optional[bool] = None,
        rag_eligible: Optional[bool] = None,
    ) -> Dict[str, Any]:
        row = self.get_dataset(dataset_name)
        if not row:
            raise KeyError(f"Dataset '{dataset_name}' not found in GKDSRegistry.")

        cur = GKDSDatasetState(row["state"])
        if target_state != cur and target_state not in GKDS_ALLOWED_TRANSITIONS.get(cur, set()):
            raise ValueError(f"Invalid GKDS state transition: {cur.value} -> {target_state.value}")

        if target_state in (
            GKDSDatasetState.APPROVED,
            GKDSDatasetState.TRAINING_READY,
            GKDSDatasetState.RAG_READY,
        ):
            if row["license_verification_status"] != "VERIFIED":
                raise PermissionError(
                    f"Cannot move '{dataset_name}' to {target_state.value}: license_verification_status={row['license_verification_status']}"
                )

        new_ver = dataset_version or row["dataset_version"]
        new_docs = int(document_count if document_count is not None else row["document_count"])
        new_toks = int(token_count if token_count is not None else row["token_count"])
        new_hash = content_hash if content_hash is not None else row["content_hash"]
        new_qual = float(quality_score if quality_score is not None else row["quality_score"])
        new_tr = (
            False
            if target_state in (GKDSDatasetState.REJECTED, GKDSDatasetState.REVOKED)
            else bool(training_eligible if training_eligible is not None else (row["training_eligible"] or target_state == GKDSDatasetState.TRAINING_READY))
        )
        new_rag = (
            False
            if target_state in (GKDSDatasetState.REJECTED, GKDSDatasetState.REVOKED)
            else bool(rag_eligible if rag_eligible is not None else (row["rag_eligible"] or target_state == GKDSDatasetState.RAG_READY))
        )

        versions = list(row["versions"])
        versions.append({
            "version": new_ver,
            "state": target_state.value,
            "content_hash": new_hash,
            "document_count": new_docs,
            "token_count": new_toks,
            "quality_score": new_qual,
            "note": note,
            "recorded_at": _now_iso(),
        })
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE gkds_datasets
                SET state = ?, dataset_version = ?, document_count = ?, token_count = ?,
                    content_hash = ?, quality_score = ?, training_eligible = ?, rag_eligible = ?,
                    versions_json = ?, updated_at = ?
                WHERE dataset_name = ?
                """,
                (
                    target_state.value,
                    new_ver,
                    new_docs,
                    new_toks,
                    new_hash,
                    new_qual,
                    1 if new_tr else 0,
                    1 if new_rag else 0,
                    json.dumps(versions),
                    _now_iso(),
                    dataset_name,
                ),
            )
            conn.commit()
        return self.get_dataset(dataset_name) or {}

    def rollback_dataset(self, dataset_name: str, target_version: str, reason: str = "") -> Dict[str, Any]:
        row = self.get_dataset(dataset_name)
        if not row:
            raise KeyError(f"Dataset '{dataset_name}' not found.")
        match = next((v for v in reversed(row["versions"]) if v.get("version") == target_version), None)
        if match is None:
            raise KeyError(f"Version '{target_version}' not found for '{dataset_name}'.")

        versions = list(row["versions"])
        versions.append({
            "version": target_version,
            "state": match["state"],
            "content_hash": match.get("content_hash", ""),
            "document_count": match.get("document_count", 0),
            "token_count": match.get("token_count", 0),
            "quality_score": match.get("quality_score", 0.0),
            "note": f"Rollback to v{target_version}: {reason}".strip(),
            "recorded_at": _now_iso(),
        })
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE gkds_datasets
                SET dataset_version = ?, state = ?, content_hash = ?, document_count = ?,
                    token_count = ?, quality_score = ?, versions_json = ?, updated_at = ?
                WHERE dataset_name = ?
                """,
                (
                    target_version,
                    match["state"],
                    match.get("content_hash", ""),
                    int(match.get("document_count", 0)),
                    int(match.get("token_count", 0)),
                    float(match.get("quality_score", 0.0)),
                    json.dumps(versions),
                    _now_iso(),
                    dataset_name,
                ),
            )
            conn.commit()
        return self.get_dataset(dataset_name) or {}

    def revoke_dataset(self, dataset_name: str, reason: str) -> Dict[str, Any]:
        if not reason.strip():
            raise ValueError("Revocation requires an explicit audit reason.")
        return self.transition_state(
            dataset_name,
            GKDSDatasetState.REVOKED,
            note=f"REVOKED: {reason}",
            training_eligible=False,
            rag_eligible=False,
        )

    def record_incremental_document(
        self, dataset_name: str, doc_hash: str, source_version: str, split: str
    ) -> bool:
        """
        Record a processed document hash. Returns True if newly ingested,
        or False if already seen (preventing silent duplicate re-ingestion).
        """
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT 1 FROM gkds_ingested_docs WHERE dataset_name = ? AND doc_hash = ?",
                (dataset_name, doc_hash),
            ).fetchone()
            if cur is not None:
                return False
            conn.execute(
                """
                INSERT INTO gkds_ingested_docs (dataset_name, doc_hash, source_version, split, ingested_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (dataset_name, doc_hash, source_version, split, _now_iso()),
            )
            conn.commit()
            return True

    def assert_training_eligible(self, dataset_name: str) -> Dict[str, Any]:
        row = self.get_dataset(dataset_name)
        if not row:
            raise KeyError(f"Dataset '{dataset_name}' not found.")
        if row["state"] != GKDSDatasetState.TRAINING_READY.value or not row["training_eligible"]:
            raise PermissionError(
                f"Dataset '{dataset_name}' is not TRAINING_READY (state={row['state']}, eligible={row['training_eligible']})."
            )
        return row

    def seed_evaluated_catalog(self) -> int:
        """Populate catalog entries truthfully at DISCOVERED / LICENSE_REVIEWED without faking ingestion."""
        added = 0
        for item in GKDS_EVALUATED_SOURCE_CATALOG:
            if self.get_dataset(item["name"]) is not None:
                continue
            init_state = GKDSDatasetState(item["initial_state"])
            lic_verified = "VERIFIED" if init_state == GKDSDatasetState.LICENSE_REVIEWED else "UNREVIEWED"
            meta = GKDSDatasetMetadata(
                dataset_name=item["name"],
                publisher=item["publisher"],
                original_url=item["original_url"],
                license=item["license"],
                license_verification_status=lic_verified,
                language=item["language"],
                domain_category=item["domain_category"],
                state=init_state,
                intended_roles=list(item.get("intended_roles", ["rag"])),
                provenance_notes=item.get("commercial_note", ""),
            )
            self.register_dataset(meta)
            added += 1
        return added

    def _row_to_dict(self, r: sqlite3.Row) -> Dict[str, Any]:
        return {
            "dataset_name": r["dataset_name"],
            "publisher": r["publisher"],
            "original_url": r["original_url"],
            "license": r["license"],
            "license_verification_status": r["license_verification_status"],
            "language": r["language"],
            "domain_category": r["domain_category"],
            "document_count": int(r["document_count"]),
            "token_count": int(r["token_count"]),
            "content_hash": r["content_hash"],
            "download_date": r["download_date"],
            "processing_version": r["processing_version"],
            "training_eligible": bool(r["training_eligible"]),
            "rag_eligible": bool(r["rag_eligible"]),
            "quality_score": float(r["quality_score"]),
            "state": r["state"],
            "dataset_version": r["dataset_version"],
            "intended_roles": json.loads(r["intended_roles_json"] or "[]"),
            "provenance_notes": r["provenance_notes"],
            "versions": json.loads(r["versions_json"] or "[]"),
            "updated_at": r["updated_at"],
        }

    def get_dataset(self, dataset_name: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM gkds_datasets WHERE dataset_name = ?", (dataset_name,)
            ).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def list_datasets(self, state: Optional[str] = None, category: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM gkds_datasets ORDER BY dataset_name").fetchall()
        out = [self._row_to_dict(r) for r in rows]
        if state:
            out = [d for d in out if d["state"] == state]
        if category:
            out = [d for d in out if d["domain_category"] == category]
        return out

    def summary_report(self) -> Dict[str, Any]:
        all_ds = self.list_datasets()
        by_state: Dict[str, int] = {s.value: 0 for s in GKDSDatasetState}
        for d in all_ds:
            by_state[d["state"]] = by_state.get(d["state"], 0) + 1
        return {
            "total_datasets": len(all_ds),
            "storage_mode": self.storage_mode,
            "state_counts": by_state,
            "training_ready_count": sum(1 for d in all_ds if d["state"] == GKDSDatasetState.TRAINING_READY.value),
            "rag_ready_count": sum(1 for d in all_ds if d["state"] == GKDSDatasetState.RAG_READY.value),
            "total_verified_documents": sum(d["document_count"] for d in all_ds),
            "total_verified_tokens": sum(d["token_count"] for d in all_ds),
        }
