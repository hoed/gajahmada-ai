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

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
import sqlite3
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional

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
        self._lock = threading.RLock()
        self._revocation_hooks: List[Callable[[str, str], None]] = []
        self._init_db()

    def register_revocation_hook(self, hook: Callable[[str, str], None]) -> None:
        """Register callback `(dataset_name, reason)` invoked when a dataset is revoked."""
        with self._lock:
            self._revocation_hooks.append(hook)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    @contextmanager
    def _atomic_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def _init_db(self) -> None:
        with self._atomic_tx() as conn:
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
                    revoked INTEGER NOT NULL DEFAULT 0,
                    ingested_at TEXT NOT NULL,
                    PRIMARY KEY (dataset_name, doc_hash)
                )
                """
            )
            # Migrate older databases lacking the `revoked` column on gkds_ingested_docs
            cols = {r[1] for r in conn.execute("PRAGMA table_info(gkds_ingested_docs)").fetchall()}
            if "revoked" not in cols:
                conn.execute("ALTER TABLE gkds_ingested_docs ADD COLUMN revoked INTEGER NOT NULL DEFAULT 0")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gkds_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_name TEXT NOT NULL,
                    action TEXT NOT NULL,
                    from_state TEXT,
                    to_state TEXT,
                    actor_id TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gkds_revocations (
                    dataset_name TEXT PRIMARY KEY,
                    reason TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    revoked_docs_count INTEGER NOT NULL DEFAULT 0,
                    propagated_targets_json TEXT NOT NULL DEFAULT '[]',
                    revoked_at TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def _has_valid_provenance(publisher: str, original_url: str) -> bool:
        return bool(
            publisher
            and str(publisher).strip()
            and original_url
            and str(original_url).startswith(("http://", "https://", "local://"))
        )

    def _is_license_permitted(
        self,
        license_name: str,
        *,
        commercial_production: bool = True,
        allow_attribution_open: bool = True,
    ) -> tuple[bool, Dict[str, Any]]:
        lic_check = self.license_validator.classify_license(license_name)
        is_special_public = license_name in ("GOI_OPEN_DATA_PUBLIC_DOMAIN", "CC-BY-SA-3.0")
        lic_cat = lic_check.get("license_category", "unknown")
        permitted = (lic_cat in ("permissive", "attribution_required") and allow_attribution_open) or is_special_public
        if lic_cat in ("restricted", "non_commercial") and commercial_production:
            permitted = False
        return permitted, lic_check

    def _validate_promotion_prerequisites(
        self,
        *,
        dataset_name: str,
        target_state: GKDSDatasetState,
        license_name: str,
        license_verification_status: str,
        publisher: str,
        original_url: str,
        content_hash: str,
        document_count: int,
        token_count: int,
        quality_score: float,
        intended_roles: List[str],
        strict_direct_register: bool = False,
    ) -> None:
        if target_state == GKDSDatasetState.REVOKED:
            return
        if target_state in (
            GKDSDatasetState.APPROVED,
            GKDSDatasetState.INGESTED,
            GKDSDatasetState.VALIDATED,
            GKDSDatasetState.TRAINING_READY,
            GKDSDatasetState.RAG_READY,
        ):
            if not license_name or not self._has_valid_provenance(publisher, original_url):
                raise PermissionError(
                    f"Cannot promote '{dataset_name}' to {target_state.value}: missing verified license or provenance."
                )
            if license_verification_status != "VERIFIED":
                raise PermissionError(
                    f"Cannot move '{dataset_name}' to {target_state.value}: license_verification_status={license_verification_status}"
                )
            permitted, _ = self._is_license_permitted(license_name)
            if not permitted:
                raise PermissionError(
                    f"Cannot move '{dataset_name}' to {target_state.value}: license '{license_name}' is not permitted."
                )

        if target_state in (
            GKDSDatasetState.VALIDATED,
            GKDSDatasetState.TRAINING_READY,
            GKDSDatasetState.RAG_READY,
        ):
            if not content_hash or len(str(content_hash).strip()) < 4:
                raise ValueError(
                    f"Cannot promote '{dataset_name}' to {target_state.value}: content_hash is required."
                )
            if int(document_count) <= 0:
                raise ValueError(
                    f"Cannot promote '{dataset_name}' to {target_state.value}: document_count must be > 0."
                )
            if strict_direct_register and int(token_count) <= 0:
                raise ValueError(
                    f"Cannot register '{dataset_name}' directly as {target_state.value}: token_count must be > 0."
                )
            if strict_direct_register and float(quality_score) < 0.45:
                raise ValueError(
                    f"Cannot register '{dataset_name}' directly as {target_state.value}: quality_score={quality_score:.3f} below 0.45."
                )
            if float(quality_score) > 0.0 and float(quality_score) < 0.45:
                raise ValueError(
                    f"Cannot promote '{dataset_name}' to {target_state.value}: quality_score={quality_score:.3f} below 0.45."
                )

        if strict_direct_register and target_state == GKDSDatasetState.TRAINING_READY:
            roles = {str(r).lower() for r in (intended_roles or [])}
            if roles and not (roles & {"pretraining", "sft", "training", "evaluation"}):
                raise PermissionError(
                    f"Dataset '{dataset_name}' intended_roles={sorted(roles)} does not permit direct TRAINING_READY."
                )
        if strict_direct_register and target_state == GKDSDatasetState.RAG_READY:
            roles = {str(r).lower() for r in (intended_roles or [])}
            if roles and "rag" not in roles:
                raise PermissionError(
                    f"Dataset '{dataset_name}' intended_roles={sorted(roles)} does not permit direct RAG_READY."
                )

    def _append_audit_unlocked(
        self,
        conn: sqlite3.Connection,
        *,
        dataset_name: str,
        action: str,
        from_state: Optional[str],
        to_state: Optional[str],
        actor_id: str,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        prev = conn.execute("SELECT entry_hash FROM gkds_audit_log ORDER BY id DESC LIMIT 1").fetchone()
        prev_hash = prev["entry_hash"] if prev is not None else "GENESIS"
        now = _now_iso()
        meta_json = json.dumps(metadata or {}, sort_keys=True, ensure_ascii=False)
        body = f"{prev_hash}|{dataset_name}|{action}|{from_state or ''}|{to_state or ''}|{actor_id}|{reason}|{meta_json}|{now}"
        entry_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
        conn.execute(
            """
            INSERT INTO gkds_audit_log (
                dataset_name, action, from_state, to_state, actor_id, reason,
                metadata_json, prev_hash, entry_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (dataset_name, action, from_state, to_state, actor_id, reason, meta_json, prev_hash, entry_hash, now),
        )

    def register_dataset(self, meta: GKDSDatasetMetadata, *, actor_id: str = "system") -> Dict[str, Any]:
        # Reject direct registration into privileged/ready states unless all prerequisites are verified
        if meta.state == GKDSDatasetState.REVOKED:
            raise PermissionError("Cannot register a dataset directly in REVOKED state.")
        if meta.state in (
            GKDSDatasetState.APPROVED,
            GKDSDatasetState.INGESTED,
            GKDSDatasetState.VALIDATED,
            GKDSDatasetState.TRAINING_READY,
            GKDSDatasetState.RAG_READY,
        ):
            self._validate_promotion_prerequisites(
                dataset_name=meta.dataset_name,
                target_state=meta.state,
                license_name=meta.license,
                license_verification_status=meta.license_verification_status,
                publisher=meta.publisher,
                original_url=meta.original_url,
                content_hash=meta.content_hash,
                document_count=meta.document_count,
                token_count=meta.token_count,
                quality_score=meta.quality_score,
                intended_roles=meta.intended_roles,
                strict_direct_register=True,
            )
        if meta.training_eligible and meta.state != GKDSDatasetState.TRAINING_READY:
            raise PermissionError("Cannot set training_eligible=True unless state is verified TRAINING_READY.")
        if meta.rag_eligible and meta.state != GKDSDatasetState.RAG_READY:
            # Allow rag_eligible=True when state is TRAINING_READY only if 'rag' is in intended_roles and verified
            if not (meta.state == GKDSDatasetState.TRAINING_READY and "rag" in meta.intended_roles and meta.license_verification_status == "VERIFIED"):
                raise PermissionError("Cannot set rag_eligible=True unless state is verified RAG_READY.")

        now = _now_iso()
        snap = {
            "version": meta.dataset_version,
            "state": meta.state.value,
            "content_hash": meta.content_hash,
            "document_count": int(meta.document_count),
            "token_count": int(meta.token_count),
            "quality_score": float(meta.quality_score),
            "recorded_at": now,
            "note": "Registered in GKDS registry",
        }
        with self._atomic_tx() as conn:
            existing = conn.execute(
                "SELECT * FROM gkds_datasets WHERE dataset_name = ?",
                (meta.dataset_name,),
            ).fetchone()
            if existing is not None:
                if existing["state"] == GKDSDatasetState.REVOKED.value:
                    raise PermissionError(
                        f"Cannot re-register or overwrite REVOKED dataset '{meta.dataset_name}'."
                    )
                prev_versions = json.loads(existing["versions_json"] or "[]")
                prev_versions.append({**snap, "note": "Updated via version-preserving UPSERT"})
                versions_to_save = prev_versions
                prev_state = existing["state"]
                action = "UPSERT_UPDATE"
            else:
                versions_to_save = [snap]
                prev_state = None
                action = "REGISTER"

            conn.execute(
                """
                INSERT INTO gkds_datasets (
                    dataset_name, publisher, original_url, license, license_verification_status,
                    language, domain_category, document_count, token_count, content_hash,
                    download_date, processing_version, training_eligible, rag_eligible,
                    quality_score, state, dataset_version, intended_roles_json,
                    provenance_notes, versions_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_name) DO UPDATE SET
                    publisher = excluded.publisher,
                    original_url = excluded.original_url,
                    license = excluded.license,
                    license_verification_status = excluded.license_verification_status,
                    language = excluded.language,
                    domain_category = excluded.domain_category,
                    document_count = excluded.document_count,
                    token_count = excluded.token_count,
                    content_hash = excluded.content_hash,
                    download_date = excluded.download_date,
                    processing_version = excluded.processing_version,
                    training_eligible = excluded.training_eligible,
                    rag_eligible = excluded.rag_eligible,
                    quality_score = excluded.quality_score,
                    state = excluded.state,
                    dataset_version = excluded.dataset_version,
                    intended_roles_json = excluded.intended_roles_json,
                    provenance_notes = excluded.provenance_notes,
                    versions_json = excluded.versions_json,
                    updated_at = excluded.updated_at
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
                    json.dumps(versions_to_save),
                    now,
                ),
            )
            self._append_audit_unlocked(
                conn,
                dataset_name=meta.dataset_name,
                action=action,
                from_state=prev_state,
                to_state=meta.state.value,
                actor_id=actor_id,
                reason=meta.provenance_notes,
                metadata={"version": meta.dataset_version, "content_hash": meta.content_hash},
            )
            row = conn.execute("SELECT * FROM gkds_datasets WHERE dataset_name = ?", (meta.dataset_name,)).fetchone()
            return self._row_to_dict(row) if row is not None else {}

    def verify_license_and_provenance(
        self,
        dataset_name: str,
        reviewer_id: str,
        commercial_production: bool = True,
        allow_attribution_open: bool = True,
        rationale: str = "",
    ) -> Dict[str, Any]:
        with self._atomic_tx() as conn:
            raw = conn.execute("SELECT * FROM gkds_datasets WHERE dataset_name = ?", (dataset_name,)).fetchone()
            if raw is None:
                raise KeyError(f"Dataset '{dataset_name}' not found in GKDSRegistry.")
            row = self._row_to_dict(raw)
            if row["state"] == GKDSDatasetState.REVOKED.value:
                raise PermissionError(f"Cannot review/verify REVOKED dataset '{dataset_name}'.")

            has_prov = self._has_valid_provenance(row["publisher"], row["original_url"])
            permitted, lic_check = self._is_license_permitted(
                row["license"],
                commercial_production=commercial_production,
                allow_attribution_open=allow_attribution_open,
            )
            lic_cat = lic_check.get("license_category", "unknown")

            new_lic_status = "VERIFIED" if (permitted and has_prov) else "REJECTED"
            new_state = GKDSDatasetState.LICENSE_REVIEWED.value if (permitted and has_prov) else GKDSDatasetState.REJECTED.value
            note = rationale or "; ".join(lic_check.get("reasons") or [f"category={lic_cat}"])

            versions = list(row["versions"])
            versions.append({
                "version": row["dataset_version"],
                "state": new_state,
                "reviewer_id": reviewer_id,
                "license_verification_status": new_lic_status,
                "rationale": note,
                "recorded_at": _now_iso(),
            })
            conn.execute(
                """
                UPDATE gkds_datasets
                SET license_verification_status = ?, state = ?,
                    training_eligible = CASE WHEN ? = 'REJECTED' THEN 0 ELSE training_eligible END,
                    rag_eligible = CASE WHEN ? = 'REJECTED' THEN 0 ELSE rag_eligible END,
                    versions_json = ?, updated_at = ?
                WHERE dataset_name = ?
                """,
                (new_lic_status, new_state, new_state, new_state, json.dumps(versions), _now_iso(), dataset_name),
            )
            self._append_audit_unlocked(
                conn,
                dataset_name=dataset_name,
                action="LICENSE_REVIEW",
                from_state=row["state"],
                to_state=new_state,
                actor_id=reviewer_id,
                reason=note,
                metadata={"license_verification_status": new_lic_status, "license": row["license"]},
            )
            updated = conn.execute("SELECT * FROM gkds_datasets WHERE dataset_name = ?", (dataset_name,)).fetchone()
            return self._row_to_dict(updated) if updated is not None else {}

    def _transition_state_unlocked(
        self,
        conn: sqlite3.Connection,
        row: Dict[str, Any],
        target_state: GKDSDatasetState,
        *,
        actor_id: str = "system",
        note: str = "",
        dataset_version: Optional[str] = None,
        document_count: Optional[int] = None,
        token_count: Optional[int] = None,
        content_hash: Optional[str] = None,
        quality_score: Optional[float] = None,
        training_eligible: Optional[bool] = None,
        rag_eligible: Optional[bool] = None,
    ) -> Dict[str, Any]:
        dataset_name = row["dataset_name"]
        cur = GKDSDatasetState(row["state"])
        if cur == GKDSDatasetState.REVOKED:
            raise ValueError(f"Invalid GKDS state transition: REVOKED dataset '{dataset_name}' is terminal.")
        if target_state != cur and target_state not in GKDS_ALLOWED_TRANSITIONS.get(cur, set()):
            raise ValueError(f"Invalid GKDS state transition: {cur.value} -> {target_state.value}")

        new_ver = dataset_version or row["dataset_version"]
        new_docs = int(document_count if document_count is not None else row["document_count"])
        new_toks = int(token_count if token_count is not None else row["token_count"])
        new_hash = content_hash if content_hash is not None else row["content_hash"]
        new_qual = float(quality_score if quality_score is not None else row["quality_score"])

        self._validate_promotion_prerequisites(
            dataset_name=dataset_name,
            target_state=target_state,
            license_name=row["license"],
            license_verification_status=row["license_verification_status"],
            publisher=row["publisher"],
            original_url=row["original_url"],
            content_hash=new_hash,
            document_count=new_docs,
            token_count=new_toks,
            quality_score=new_qual,
            intended_roles=row.get("intended_roles", []),
        )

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
            "actor_id": actor_id,
            "note": note,
            "recorded_at": _now_iso(),
        })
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
        self._append_audit_unlocked(
            conn,
            dataset_name=dataset_name,
            action="STATE_TRANSITION",
            from_state=cur.value,
            to_state=target_state.value,
            actor_id=actor_id,
            reason=note,
            metadata={"version": new_ver, "document_count": new_docs, "token_count": new_toks},
        )
        updated = conn.execute("SELECT * FROM gkds_datasets WHERE dataset_name = ?", (dataset_name,)).fetchone()
        return self._row_to_dict(updated) if updated is not None else {}

    def transition_state(
        self,
        dataset_name: str,
        target_state: GKDSDatasetState,
        *,
        actor_id: str = "system",
        note: str = "",
        dataset_version: Optional[str] = None,
        document_count: Optional[int] = None,
        token_count: Optional[int] = None,
        content_hash: Optional[str] = None,
        quality_score: Optional[float] = None,
        training_eligible: Optional[bool] = None,
        rag_eligible: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._atomic_tx() as conn:
            raw = conn.execute("SELECT * FROM gkds_datasets WHERE dataset_name = ?", (dataset_name,)).fetchone()
            if raw is None:
                raise KeyError(f"Dataset '{dataset_name}' not found in GKDSRegistry.")
            return self._transition_state_unlocked(
                conn,
                self._row_to_dict(raw),
                target_state,
                actor_id=actor_id,
                note=note,
                dataset_version=dataset_version,
                document_count=document_count,
                token_count=token_count,
                content_hash=content_hash,
                quality_score=quality_score,
                training_eligible=training_eligible,
                rag_eligible=rag_eligible,
            )

    def rollback_dataset(self, dataset_name: str, target_version: str, reason: str = "", *, actor_id: str = "system") -> Dict[str, Any]:
        with self._atomic_tx() as conn:
            raw = conn.execute("SELECT * FROM gkds_datasets WHERE dataset_name = ?", (dataset_name,)).fetchone()
            if raw is None:
                raise KeyError(f"Dataset '{dataset_name}' not found.")
            row = self._row_to_dict(raw)
            if row["state"] == GKDSDatasetState.REVOKED.value:
                raise PermissionError(f"Cannot rollback REVOKED dataset '{dataset_name}'.")
            match = next((v for v in reversed(row["versions"]) if v.get("version") == target_version), None)
            if match is None:
                raise KeyError(f"Version '{target_version}' not found for '{dataset_name}'.")
            if match.get("state") == GKDSDatasetState.REVOKED.value:
                raise PermissionError(f"Cannot rollback to a REVOKED snapshot of '{dataset_name}'.")

            target_st = GKDSDatasetState(match["state"])
            tr_flag = 1 if target_st == GKDSDatasetState.TRAINING_READY else 0
            rag_flag = 1 if target_st == GKDSDatasetState.RAG_READY else 0

            versions = list(row["versions"])
            versions.append({
                "version": target_version,
                "state": match["state"],
                "content_hash": match.get("content_hash", ""),
                "document_count": match.get("document_count", 0),
                "token_count": match.get("token_count", 0),
                "quality_score": match.get("quality_score", 0.0),
                "actor_id": actor_id,
                "note": f"Rollback to v{target_version}: {reason}".strip(),
                "recorded_at": _now_iso(),
            })
            conn.execute(
                """
                UPDATE gkds_datasets
                SET dataset_version = ?, state = ?, content_hash = ?, document_count = ?,
                    token_count = ?, quality_score = ?, training_eligible = ?, rag_eligible = ?,
                    versions_json = ?, updated_at = ?
                WHERE dataset_name = ?
                """,
                (
                    target_version,
                    match["state"],
                    match.get("content_hash", ""),
                    int(match.get("document_count", 0)),
                    int(match.get("token_count", 0)),
                    float(match.get("quality_score", 0.0)),
                    tr_flag,
                    rag_flag,
                    json.dumps(versions),
                    _now_iso(),
                    dataset_name,
                ),
            )
            self._append_audit_unlocked(
                conn,
                dataset_name=dataset_name,
                action="ROLLBACK",
                from_state=row["state"],
                to_state=match["state"],
                actor_id=actor_id,
                reason=reason or f"Rollback to v{target_version}",
                metadata={"target_version": target_version},
            )
            updated = conn.execute("SELECT * FROM gkds_datasets WHERE dataset_name = ?", (dataset_name,)).fetchone()
            return self._row_to_dict(updated) if updated is not None else {}

    def revoke_dataset(self, dataset_name: str, reason: str, *, actor_id: str = "system") -> Dict[str, Any]:
        if not reason.strip():
            raise ValueError("Revocation requires an explicit audit reason.")
        with self._atomic_tx() as conn:
            raw = conn.execute("SELECT * FROM gkds_datasets WHERE dataset_name = ?", (dataset_name,)).fetchone()
            if raw is None:
                raise KeyError(f"Dataset '{dataset_name}' not found in GKDSRegistry.")
            row = self._row_to_dict(raw)
            res = self._transition_state_unlocked(
                conn,
                row,
                GKDSDatasetState.REVOKED,
                actor_id=actor_id,
                note=f"REVOKED: {reason}",
                training_eligible=False,
                rag_eligible=False,
            )
            cur = conn.execute(
                "UPDATE gkds_ingested_docs SET revoked = 1 WHERE dataset_name = ?",
                (dataset_name,),
            )
            revoked_docs = int(cur.rowcount or 0)
            propagated_targets = ["gkds_datasets", "gkds_ingested_docs"]
            conn.execute(
                """
                INSERT INTO gkds_revocations (
                    dataset_name, reason, actor_id, revoked_docs_count, propagated_targets_json, revoked_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_name) DO UPDATE SET
                    reason = excluded.reason,
                    actor_id = excluded.actor_id,
                    revoked_docs_count = excluded.revoked_docs_count,
                    propagated_targets_json = excluded.propagated_targets_json,
                    revoked_at = excluded.revoked_at
                """,
                (dataset_name, reason, actor_id, revoked_docs, json.dumps(propagated_targets), _now_iso()),
            )
            self._append_audit_unlocked(
                conn,
                dataset_name=dataset_name,
                action="REVOKE_PROPAGATE",
                from_state=row["state"],
                to_state=GKDSDatasetState.REVOKED.value,
                actor_id=actor_id,
                reason=reason,
                metadata={"revoked_docs_count": revoked_docs, "targets": propagated_targets},
            )
        for hook in list(self._revocation_hooks):
            try:
                hook(dataset_name, reason)
            except Exception:
                pass
        return res

    def is_document_revoked(self, doc_hash: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM gkds_ingested_docs WHERE doc_hash = ? AND revoked = 1 LIMIT 1",
                (doc_hash,),
            ).fetchone()
            return row is not None

    def record_incremental_document(
        self, dataset_name: str, doc_hash: str, source_version: str, split: str
    ) -> bool:
        """
        Record a processed document hash. Returns True if newly ingested,
        or False if already seen (preventing silent duplicate re-ingestion).
        """
        with self._atomic_tx() as conn:
            ds = conn.execute("SELECT state FROM gkds_datasets WHERE dataset_name = ?", (dataset_name,)).fetchone()
            if ds is not None and ds["state"] == GKDSDatasetState.REVOKED.value:
                raise PermissionError(f"Cannot ingest documents into REVOKED dataset '{dataset_name}'.")
            cur = conn.execute(
                "INSERT OR IGNORE INTO gkds_ingested_docs (dataset_name, doc_hash, source_version, split, revoked, ingested_at) VALUES (?, ?, ?, ?, 0, ?)",
                (dataset_name, doc_hash, source_version, split, _now_iso()),
            )
            return bool(cur.rowcount and cur.rowcount > 0)

    def assert_training_eligible(self, dataset_name: str) -> Dict[str, Any]:
        row = self.get_dataset(dataset_name)
        if not row:
            raise KeyError(f"Dataset '{dataset_name}' not found.")
        if row["state"] == GKDSDatasetState.REVOKED.value:
            raise PermissionError(f"Dataset '{dataset_name}' is REVOKED and cannot be used for training.")
        if row["state"] != GKDSDatasetState.TRAINING_READY.value or not row["training_eligible"]:
            raise PermissionError(
                f"Dataset '{dataset_name}' is not TRAINING_READY (state={row['state']}, eligible={row['training_eligible']})."
            )
        if row["license_verification_status"] != "VERIFIED":
            raise PermissionError(f"Dataset '{dataset_name}' license is not VERIFIED.")
        return row

    def assert_rag_eligible(self, dataset_name: str) -> Dict[str, Any]:
        row = self.get_dataset(dataset_name)
        if not row:
            raise KeyError(f"Dataset '{dataset_name}' not found.")
        if row["state"] == GKDSDatasetState.REVOKED.value:
            raise PermissionError(f"Dataset '{dataset_name}' is REVOKED and cannot be used for retrieval.")
        if row["state"] not in (GKDSDatasetState.RAG_READY.value, GKDSDatasetState.TRAINING_READY.value) or not row["rag_eligible"]:
            raise PermissionError(
                f"Dataset '{dataset_name}' is not RAG_READY (state={row['state']}, rag_eligible={row['rag_eligible']})."
            )
        if row["license_verification_status"] != "VERIFIED":
            raise PermissionError(f"Dataset '{dataset_name}' license is not VERIFIED.")
        return row

    def get_audit_log(self, dataset_name: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if dataset_name:
                rows = conn.execute(
                    "SELECT * FROM gkds_audit_log WHERE dataset_name = ? ORDER BY id ASC LIMIT ?",
                    (dataset_name, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM gkds_audit_log ORDER BY id ASC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [
            {
                "id": r["id"],
                "dataset_name": r["dataset_name"],
                "action": r["action"],
                "from_state": r["from_state"],
                "to_state": r["to_state"],
                "actor_id": r["actor_id"],
                "reason": r["reason"],
                "metadata": json.loads(r["metadata_json"] or "{}"),
                "prev_hash": r["prev_hash"],
                "entry_hash": r["entry_hash"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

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
        verified_states = {
            GKDSDatasetState.APPROVED.value,
            GKDSDatasetState.INGESTED.value,
            GKDSDatasetState.VALIDATED.value,
            GKDSDatasetState.TRAINING_READY.value,
            GKDSDatasetState.RAG_READY.value,
        }
        verified_ds = [
            d for d in all_ds
            if d["state"] in verified_states and d.get("license_verification_status") == "VERIFIED"
        ]
        return {
            "total_datasets": len(all_ds),
            "storage_mode": self.storage_mode,
            "state_counts": by_state,
            "training_ready_count": sum(1 for d in all_ds if d["state"] == GKDSDatasetState.TRAINING_READY.value),
            "rag_ready_count": sum(1 for d in all_ds if d["state"] == GKDSDatasetState.RAG_READY.value),
            "revoked_count": sum(1 for d in all_ds if d["state"] == GKDSDatasetState.REVOKED.value),
            "total_verified_documents": sum(d["document_count"] for d in verified_ds),
            "total_verified_tokens": sum(d["token_count"] for d in verified_ds),
        }
