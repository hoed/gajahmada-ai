"""
Regression tests for test-suite database isolation.

Background (root cause of the order-dependent GUNE/Runtime-Control failures):
`gajahmada_ai.storage.supabase_store.load_dotenv_file()` injected the developer
`.env` into `os.environ`, which put a live `DATABASE_URL` (Supabase PostgreSQL)
into every test process. `GUNEPersistentStore` prefers an ambient PostgreSQL URL
over an explicitly passed `db_path`, so tests that asked for `tmp_path/...`
silently talked to the production database, leaking state (versions, deployment
ids, enrollments) between tests.

These tests lock in the guard rails:
1. `.env` loading can be disabled (`GAJAHMADA_DISABLE_DOTENV=1`).
2. The pytest environment never carries an ambient PostgreSQL URL.
3. A test that reaches for an ambient PostgreSQL registry fails fast, before any
   network connection is attempted.
"""
from __future__ import annotations

import os

import pytest

from gajahmada_ai.enrollment.storage import GUNEPersistentStore
from gajahmada_ai.storage.supabase_store import load_dotenv_file

_AMBIENT_DB_VARS = (
    "DATABASE_URL",
    "GAJAHMADA_REGISTRY_DATABASE_URL",
    "GAJAHMADA_REGISTRY_DB_PATH",
    "GAJAHMADA_GDPACS_DB_PATH",
)


def test_dotenv_loader_honours_disable_flag(tmp_path, monkeypatch):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("GAJAHMADA_TEST_SENTINEL_KEY=sentinel-value\n", encoding="utf-8")
    monkeypatch.delenv("GAJAHMADA_TEST_SENTINEL_KEY", raising=False)

    monkeypatch.setenv("GAJAHMADA_DISABLE_DOTENV", "1")
    load_dotenv_file(str(dotenv_path))
    assert "GAJAHMADA_TEST_SENTINEL_KEY" not in os.environ

    monkeypatch.delenv("GAJAHMADA_DISABLE_DOTENV", raising=False)
    load_dotenv_file(str(dotenv_path))
    assert os.environ.get("GAJAHMADA_TEST_SENTINEL_KEY") == "sentinel-value"


def test_test_environment_carries_no_ambient_database_configuration():
    leaked = [name for name in _AMBIENT_DB_VARS if os.environ.get(name)]
    assert leaked == [], (
        f"Test environment leaked production database configuration: {leaked}. "
        "The suite would read and write a live registry instead of per-test temp files."
    )


def test_registry_refuses_ambient_postgres_url_in_tests(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@127.0.0.1:5432/prod")
    with pytest.raises(Exception) as excinfo:
        GUNEPersistentStore(db_path=str(tmp_path / "isolated.db"), require_durable=False)
    assert "postgres" in str(excinfo.value).lower()


def test_registry_uses_explicit_sqlite_path_when_environment_is_clean(tmp_path):
    db_file = tmp_path / "isolated.db"
    store = GUNEPersistentStore(db_path=str(db_file), require_durable=False)
    assert store.backend_type == "sqlite_wal"
    assert os.path.abspath(str(db_file)) == store.db_path
    assert db_file.exists()
