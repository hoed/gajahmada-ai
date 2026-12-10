"""Global pytest fixtures preventing offline tests from accidentally calling live external services
or a live production database.

Two contamination vectors are closed here:

1. `.env` autoloading: `gajahmada_ai.storage.supabase_store.load_dotenv_file()` used to inject the
   developer `.env` into `os.environ`, which carried a live `DATABASE_URL` (Supabase PostgreSQL)
   into every test process. Tests that passed `db_path=tmp_path/...` were silently redirected to
   that production database, leaking registry rows, runtime-control versions and deployment ids
   between tests (order-dependent failures).
2. Ambient registry configuration from the developer shell (`GAJAHMADA_REGISTRY_DB_PATH`,
   `GAJAHMADA_GDPACS_DB_PATH`, `GAJAHMADA_REQUIRE_DURABLE_STORAGE`).

Tests that genuinely need a PostgreSQL backend can pass an explicit `db_url=` argument; reaching
for an *ambient* URL fails fast instead of touching a live server.
"""
import os
import shutil
import tempfile

import pytest

# Prevent live Wikipedia/DuckDuckGo/CoinGecko HTTP requests during CI & unit tests.
# Tests exercising AWI use deterministic mock/stub providers or MockTransport.
os.environ.setdefault("GAJAHMADA_AWI_OFFLINE", "1")

# Never load the developer `.env` inside tests (would inject production secrets/DATABASE_URL).
os.environ["GAJAHMADA_DISABLE_DOTENV"] = "1"

_AMBIENT_DB_ENV_VARS = (
    "DATABASE_URL",
    "GAJAHMADA_REGISTRY_DATABASE_URL",
    "GAJAHMADA_REGISTRY_DB_PATH",
    "GAJAHMADA_GDPACS_DB_PATH",
    "GAJAHMADA_REQUIRE_DURABLE_STORAGE",
)
for _var in _AMBIENT_DB_ENV_VARS:
    os.environ.pop(_var, None)

# Keep every SQLite store, ledger, source registry and generated admin key inside a throwaway
# directory instead of the developer's real `knowledge_store/` (shared mutable state between
# tests was the other source of order-dependent failures and polluted real data).
_TEST_DATA_DIR = ""
if not os.environ.get("GAJAHMADA_DATA_DIR", "").strip():
    _TEST_DATA_DIR = tempfile.mkdtemp(prefix="gajahmada-tests-")
    os.environ["GAJAHMADA_DATA_DIR"] = _TEST_DATA_DIR


def pytest_sessionfinish(session, exitstatus):
    if _TEST_DATA_DIR:
        shutil.rmtree(_TEST_DATA_DIR, ignore_errors=True)


@pytest.fixture(scope="session", autouse=True)
def _isolate_registry_database_backend():
    """Fail fast when a test would reach an ambient PostgreSQL registry instead of its temp database."""
    from gajahmada_ai.enrollment.storage import GUNEPersistentStore

    original_init = GUNEPersistentStore.__init__

    def guarded_init(self, *args, **kwargs):
        if not str(kwargs.get("db_url") or "").strip():
            ambient = (
                os.environ.get("GAJAHMADA_REGISTRY_DATABASE_URL", "").strip()
                or os.environ.get("DATABASE_URL", "").strip()
            )
            if ambient.startswith(("postgres://", "postgresql://")):
                raise RuntimeError(
                    "Ambient PostgreSQL registry URL detected in the test environment; refusing to "
                    "connect. Unset DATABASE_URL/GAJAHMADA_REGISTRY_DATABASE_URL, or pass an explicit "
                    "db_url= to opt into a PostgreSQL backend for this test."
                )
        return original_init(self, *args, **kwargs)

    GUNEPersistentStore.__init__ = guarded_init
    try:
        yield
    finally:
        GUNEPersistentStore.__init__ = original_init


@pytest.fixture(autouse=True)
def _reset_server_rate_limiter():
    """Prevent shared in-memory TestClient IP rate-limit exhaustion across unrelated test functions."""
    import sys

    srv = sys.modules.get("gajahmada_ai.api.server")
    rl = getattr(srv, "rate_limiter", None) if srv is not None else None
    if rl is not None and hasattr(rl, "_buckets"):
        rl._buckets.clear()
    yield
