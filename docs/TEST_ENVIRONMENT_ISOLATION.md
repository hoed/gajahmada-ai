# Test Environment & Database Isolation (`docs/TEST_ENVIRONMENT_ISOLATION.md`)

This document records how the pytest suite is isolated from live infrastructure, why the isolation
exists, and how to verify it. It is the authoritative reference for anyone running or extending the
suite, and it explains one production bug that the investigation uncovered.

---

## 1. The invariant

**A test run never reads or writes live infrastructure.** Concretely:

- No PostgreSQL/Supabase connection is opened by the test suite.
- No SQLite database inside the repository's `knowledge_store/` is opened by the test suite.
- No administrative credential from a developer `.env` reaches a test process.

Each test uses its own throwaway database under pytest's `tmp_path`.

---

## 2. What went wrong (pre-fix behaviour)

Before the fix, a full run reported `8 failed, 470 passed`. The failures looked order-dependent and
were initially misdiagnosed as leaked module-level singletons. They were not. Three separate
mechanisms combined:

### 2.1 `.env` autoloading injected production credentials into test processes

The repository's `.env` contains a live `DATABASE_URL` pointing at a Supabase PostgreSQL instance.
Two loaders wrote it into `os.environ`:

| Loader | Called from | Existing guard |
| :--- | :--- | :--- |
| `gajahmada_ai/storage/supabase_store.py::load_dotenv_file()` | `SupabaseKnowledgeStore.__init__`, i.e. on import | **None** — the `PYTEST_CURRENT_TEST` check was only in `api/server.py` |
| Inline loader in `gajahmada_ai/api/server.py` | module import | `PYTEST_CURRENT_TEST` |

The first loader had no guard at all, so importing anything that reached `SupabaseKnowledgeStore`
placed a production database URL into the environment.

### 2.2 `GUNEPersistentStore` preferred an ambient URL over its explicit argument

`gajahmada_ai/enrollment/storage.py` resolved its backend in this order:

```python
raw_db_url = db_url or os.environ["GAJAHMADA_REGISTRY_DATABASE_URL"] or os.environ["DATABASE_URL"]
```

An explicitly passed `db_path=` argument was consulted **after** the ambient environment. A test
that asked for `db_path=tmp_path/"x.db"` was therefore redirected to the live PostgreSQL registry.

Observed consequence on the live database: 10 test enrollments (`dpl_vercel_fork_v1`, `dep-a1`,
`dep-infer-node`, `dep-concurrent-0..5`, `dpl-unified-01`), 19 test rows in
`runtime_control_audit`, and runtime-control versions drifted to `14` and `7`. A test asserting
`expected_version=1` then failed against a real database that had been mutated by earlier tests.

### 2.3 The suite shared the repository's real data directory

Without `GAJAHMADA_DATA_DIR`, the control plane resolves storage to `<repo>/knowledge_store/`
(see `api/server.py`, `data_root`). The suite therefore appended to the developer's real
`source_registry.json`, `external_knowledge.db`, and generated admin key file.

---

## 3. The guard rails

### 3.1 `GAJAHMADA_DISABLE_DOTENV`

Both `.env` loaders now honour this flag. Set it to `1`/`true`/`yes`/`on` to skip loading entirely.
Production behaviour is unchanged when the flag is absent: local and server deployments still read
`.env`.

### 3.2 `tests/conftest.py`

Applied before test modules are imported:

| Setting | Effect |
| :--- | :--- |
| `GAJAHMADA_DISABLE_DOTENV=1` | Blocks both `.env` loaders |
| `DATABASE_URL`, `GAJAHMADA_REGISTRY_DATABASE_URL`, `GAJAHMADA_REGISTRY_DB_PATH`, `GAJAHMADA_GDPACS_DB_PATH`, `GAJAHMADA_REQUIRE_DURABLE_STORAGE` removed | No ambient backend selection |
| `GAJAHMADA_DATA_DIR=<fresh temp dir>` | Keeps every SQLite store and generated key out of the repository; removed at session end |
| `GAJAHMADA_AWI_OFFLINE=1` | No outbound web calls (pre-existing) |

A session-scoped autouse fixture additionally wraps `GUNEPersistentStore.__init__` and **fails fast**
if an ambient PostgreSQL URL is present, instead of connecting. Tests that genuinely need PostgreSQL
opt in explicitly with `db_url=`.

### 3.3 `.env` file permissions

The local `.env` should be owner-readable only:

```bash
chmod 600 .env
```

The generated `knowledge_store/admin_api.key` is already written with `0600`.

---

## 4. Verified result

```
pytest -q
484 passed, 27 skipped, 0 failed
```

Reproduced twice consecutively (196s and 273s), plus a reversed module order
(`tests/runtime_controls`, `tests/knowledge`, `tests/enrollment`) to check for residual ordering
sensitivity: 49 passed.

`pytest-randomly` is not installed, so randomised ordering is not yet part of verification. If you
add it, run the suite twice with different seeds and treat any failure as real.

---

## 5. Related production fix: ingestion deduplication

While tracing the knowledge-test failure, a genuine data-loss bug surfaced.

`KnowledgeIngestionPipeline.ingest_text()` registers a source **before** embedding and indexing its
chunks. Deduplication matched on the SHA-256 hash alone:

```python
existing = self.source_registry.find_by_hash(doc_hash)
if existing is not None:
    return {"status": "DUPLICATE_SKIPPED", ...}
```

An ingest interrupted between registration and indexing (crash, storage error, lost chunk store)
left a registry entry with zero chunks. Every later attempt to ingest the same content returned
`DUPLICATE_SKIPPED`, so that document could never be indexed again — permanently.

Fix: deduplication now requires the source to own indexed chunks
(`HybridKnowledgeRetriever.count_records_for_source`). If the registry entry is an orphan,
`SourceRegistry.discard()` removes it and the document is re-ingested normally.

Covered by `tests/knowledge/test_ingestion_dedup_repair.py`.

---

## 6. Cleaning a polluted registry

If a database was written by an older test run, the leftover rows are identifiable by fixed test
deployment identifiers. `scripts/cleanup_test_data_20261210.sql` removes them in one transaction,
aborts if any targeted enrollment is `ACTIVE`, and restores runtime-control flags to the seeded
state.

Back up first. The script does not touch genuine data (`developer_accounts`,
`developer_sessions`, `developer_request_logs`, `developer_usage_records`, `developer_api_keys`,
`developer_admin_audit_logs`, `knowledge_records`, `ledger_blocks`).
