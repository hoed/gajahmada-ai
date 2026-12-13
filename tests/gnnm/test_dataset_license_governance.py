"""
Phase 3 Tests — Dataset License Governance, 12-Step Approval Pipeline & Checkpoint Lineage.
"""
from __future__ import annotations

import sqlite3
import sys
from types import ModuleType

from gajahmada_ai.gnnm.governance import (
    DatasetGovernanceError,
    DatasetGovernanceRegistry,
    DatasetSourceRecord,
    filter_approved_stream_keys,
)


def _sample_record(ds_id: str = "ds-mit-01", license_id: str = "MIT", commercial: str = "ALLOWED") -> DatasetSourceRecord:
    return DatasetSourceRecord(
        dataset_id=ds_id,
        dataset_name="Sample Indonesian Corpus",
        source_url="https://huggingface.co/datasets/example/id-corpus",
        publisher_owner="example-org",
        version="1.0.0",
        download_timestamp="2026-12-06T00:00:00Z",
        license_identifier=license_id,
        license_url="https://opensource.org/licenses/MIT",
        copyright_info="Copyright (c) 2026 example-org",
        terms_of_use="Permissive open-source terms",
        attribution_requirements="Retain copyright notice",
        commercial_use_permission=commercial,
        redistribution_permission="ALLOWED",
        derivative_work_permission="ALLOWED",
        data_processing_method="utf8_normalize_dedup",
        language="id",
        domain_category="indonesian_language",
        dataset_hash="a" * 64,
        dataset_size_bytes=102400,
        record_count=500,
    )


def test_source_level_governance_12_step_pipeline_and_lineage(tmp_path):
    reg = DatasetGovernanceRegistry(db_path=str(tmp_path / "gov.db"))

    # 1. Register permissive MIT source -> automated pipeline leaves it LICENSE_REVIEWED (human gate required)
    rec = _sample_record("ds-mit-01", "MIT", "ALLOWED")
    reg.register_source(rec)
    pipe = reg.run_approval_pipeline("ds-mit-01")
    assert pipe["technical_status"] == "TECHNICAL_VALIDATED"
    assert pipe["approval_status"] == "LICENSE_REVIEWED"
    assert pipe["human_approval_required"] is True

    # Training gate MUST block LICENSE_REVIEWED before human approval
    try:
        reg.assert_training_eligible(["ds-mit-01"])
        raise AssertionError("Expected DatasetGovernanceError before human approval")
    except DatasetGovernanceError as exc:
        assert exc.code == "TRAINING_ELIGIBILITY_FAILED"

    # 2. Human approval -> APPROVED_FOR_COMMERCIAL_USE -> manifest -> eligible
    reg.human_approve("ds-mit-01", reviewer="lead-operator", target_status="APPROVED_FOR_COMMERCIAL_USE")
    manifest = reg.generate_dataset_manifest("ds-mit-01")
    assert manifest["manifest_version"] == 1
    assert manifest["approval"]["approved_by"] == "lead-operator"

    elig = reg.assert_training_eligible(["ds-mit-01"], require_commercial=True)
    assert elig["eligible"] is True

    # 3. Dataset content hash change automatically bumps manifest version
    rec_v2 = _sample_record("ds-mit-01", "MIT", "ALLOWED")
    rec_v2.dataset_hash = "b" * 64
    reg.register_source(rec_v2)
    m2 = reg.generate_dataset_manifest("ds-mit-01")
    assert m2["manifest_version"] == 2

    # 4. Checkpoint lineage binding
    lin = reg.record_checkpoint_lineage(
        checkpoint_sha256="c" * 64,
        model_name="GNNM-BumbleCore-300M",
        dataset_ids=["ds-mit-01"],
        training_manifest_sha256=m2["integrity"]["manifest_sha256"],
        preprocessing_version="2.9.0",
        training_config={"lr": 1.5e-4, "seq_len": 1024},
        node_contributors=["node-alpha"],
        global_step=100,
        tokens_processed=6553600,
    )
    fetched = reg.get_checkpoint_lineage("c" * 64)
    assert fetched is not None
    assert fetched["lineage_id"] == lin["lineage_id"]
    assert fetched["dataset_hashes"]["ds-mit-01"] == "b" * 64


def test_unknown_noncommercial_and_rejected_sources_blocked(tmp_path):
    reg = DatasetGovernanceRegistry(db_path=str(tmp_path / "gov_block.db"))

    # Unknown license -> UNKNOWN / LICENSE_REVIEW_REQUIRED -> blocked
    reg.register_source(_sample_record("ds-unk", "UNKNOWN", "UNKNOWN"))
    p_unk = reg.run_approval_pipeline("ds-unk")
    assert p_unk["approval_status"] == "UNKNOWN"

    # Non-commercial -> LICENSE_REJECTED -> cannot human-approve for training
    reg.register_source(_sample_record("ds-nc", "CC-BY-NC-4.0", "PROHIBITED"))
    p_nc = reg.run_approval_pipeline("ds-nc")
    assert p_nc["approval_status"] == "LICENSE_REJECTED"

    for bad_id in ("ds-unk", "ds-nc"):
        try:
            reg.assert_training_eligible([bad_id])
            raise AssertionError(f"Expected {bad_id} to be blocked")
        except DatasetGovernanceError as exc:
            assert exc.code == "TRAINING_ELIGIBILITY_FAILED"

    approved = _sample_record("ds-approved", "MIT", "ALLOWED")
    reg.register_source(approved)
    reg.run_approval_pipeline("ds-approved")
    reg.human_approve(
        "ds-approved",
        reviewer="lead-operator",
        target_status="APPROVED_FOR_TRAINING",
    )

    technically_invalid = _sample_record("ds-invalid", "MIT", "ALLOWED")
    reg.register_source(technically_invalid)
    reg.run_approval_pipeline("ds-invalid", quality_passed=False)

    filtered = filter_approved_stream_keys(
        ["gsm8k", "community", "not_registered"],
        reg,
        {
            "gsm8k": "ds-approved",
            "community": "ds-invalid",
            "not_registered": "ds-missing",
        },
    )
    assert filtered == ["gsm8k"]
    with reg._connect() as conn:
        conn.execute(
            "UPDATE dataset_sources SET dataset_hash = ? WHERE dataset_id = ?",
            ("b" * 64, "ds-approved"),
        )
    assert filter_approved_stream_keys(
        ["gsm8k"], reg, {"gsm8k": "ds-approved"}
    ) == []

    try:
        filter_approved_stream_keys(["unmapped"], reg, {})
        raise AssertionError("Expected missing stream dataset ID to block filtering")
    except DatasetGovernanceError as exc:
        assert exc.code == "STREAM_DATASET_ID_MISSING"

    try:
        with reg._connect() as conn:
            conn.execute("UPDATE governance_audit_log SET action = 'TAMPERED'")
        raise AssertionError("Expected the audit log to be append-only")
    except sqlite3.IntegrityError as exc:
        assert "append-only" in str(exc)

    assert len(reg.list_audit_log()) >= 4


def test_training_eligibility_requires_postgres_registry_url(monkeypatch):
    monkeypatch.delenv("GAJAHMADA_REGISTRY_DATABASE_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    try:
        DatasetGovernanceRegistry(require_postgres=True)
        raise AssertionError("Expected training to require the canonical PostgreSQL registry")
    except DatasetGovernanceError as exc:
        assert exc.code == "POSTGRES_REGISTRY_REQUIRED"


def test_postgres_registry_requires_preapplied_supabase_schema(monkeypatch):
    executed = []

    class _Cursor:
        def fetchone(self):
            return {
                "dataset_sources": "dataset_sources",
                "dataset_manifests": None,
                "checkpoint_lineage": "checkpoint_lineage",
                "governance_audit_log": "governance_audit_log",
            }

    class _Connection:
        def execute(self, query, _params=()):
            executed.append(query)
            return _Cursor()

        def commit(self):
            pass

        def rollback(self):
            pass

        def close(self):
            pass

    fake_psycopg = ModuleType("psycopg")
    fake_psycopg.__path__ = []
    fake_psycopg.connect = lambda *_args, **_kwargs: _Connection()
    fake_rows = ModuleType("psycopg.rows")
    fake_rows.dict_row = object()
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
    monkeypatch.setitem(sys.modules, "psycopg.rows", fake_rows)

    try:
        DatasetGovernanceRegistry(
            db_url="postgresql://registry.invalid/test",
            require_postgres=True,
        )
        raise AssertionError("Expected missing PostgreSQL schema to block registry startup")
    except DatasetGovernanceError as exc:
        assert exc.code == "GOVERNANCE_SCHEMA_MISSING"
    assert not any("CREATE TABLE" in query.upper() for query in executed)


def test_postgres_registry_connection_supports_commit_during_stream_filtering(monkeypatch):
    executed = []
    commits = []

    class _Cursor:
        def __init__(self, query):
            self.query = query

        def fetchone(self):
            if "to_regclass" in self.query:
                return {
                    "dataset_sources": "dataset_sources",
                    "dataset_manifests": "dataset_manifests",
                    "checkpoint_lineage": "checkpoint_lineage",
                    "governance_audit_log": "governance_audit_log",
                }
            return None

        def fetchall(self):
            return []

    class _Connection:
        def execute(self, query, params=()):
            executed.append((query, params))
            return _Cursor(query)

        def commit(self):
            commits.append(True)

        def rollback(self):
            pass

        def close(self):
            pass

    fake_psycopg = ModuleType("psycopg")
    fake_psycopg.__path__ = []
    fake_psycopg.connect = lambda *_args, **_kwargs: _Connection()
    fake_rows = ModuleType("psycopg.rows")
    fake_rows.dict_row = object()
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
    monkeypatch.setitem(sys.modules, "psycopg.rows", fake_rows)

    reg = DatasetGovernanceRegistry(
        db_url="postgresql://registry.invalid/test",
        require_postgres=True,
    )
    approved = filter_approved_stream_keys(
        ["fineweb2_id"],
        reg,
        {"fineweb2_id": "HuggingFaceFW/fineweb-2"},
    )
    assert approved == []
    assert len(commits) >= 2
    assert any("INSERT INTO governance_audit_log" in q for q, _ in executed)
    assert any("%s" in q for q, _ in executed)
