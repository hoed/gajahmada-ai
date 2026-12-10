-- Migration 010: Hugging Face Global Model Intelligence & Independent Model Deployment Registry.
-- Idempotent DDL compatible with SQLite WAL (local) and PostgreSQL/Supabase (Vercel).

CREATE TABLE IF NOT EXISTS hf_model_registry (
    repo_id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    author TEXT NOT NULL,
    pipeline_tag TEXT,
    library_name TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    license TEXT,
    visibility TEXT NOT NULL DEFAULT 'public',
    downloads INTEGER NOT NULL DEFAULT 0,
    downloads_all_time INTEGER,
    downloads_last_week INTEGER,
    likes INTEGER NOT NULL DEFAULT 0,
    last_modified TEXT,
    files_json TEXT NOT NULL DEFAULT '[]',
    card_metadata_json TEXT NOT NULL DEFAULT '{}',
    linked_catalog_model_id TEXT,
    is_stale INTEGER NOT NULL DEFAULT 0,
    last_synced_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hf_model_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    repo_id TEXT NOT NULL,
    downloads INTEGER NOT NULL DEFAULT 0,
    downloads_last_week INTEGER,
    likes INTEGER NOT NULL DEFAULT 0,
    captured_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hf_deployment_registry (
    deployment_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL UNIQUE,
    repo_id TEXT,
    provider TEXT NOT NULL DEFAULT 'gajahmada_hosted_api',
    endpoint_url TEXT,
    credential_env_key TEXT,
    remote_model_id TEXT,
    is_enabled INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'UNCONFIGURED',
    timeout_sec REAL NOT NULL DEFAULT 60.0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hf_endpoint_health (
    health_id TEXT PRIMARY KEY,
    deployment_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'UNKNOWN',
    latency_ms REAL,
    error_rate REAL NOT NULL DEFAULT 0.0,
    model_loaded INTEGER NOT NULL DEFAULT 0,
    active_model_name TEXT,
    last_error_code TEXT,
    last_error_message TEXT,
    last_checked_at TEXT NOT NULL,
    last_success_at TEXT
);

CREATE TABLE IF NOT EXISTS hf_sync_history (
    sync_id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    trigger_type TEXT NOT NULL DEFAULT 'manual',
    actor_id TEXT,
    models_discovered INTEGER NOT NULL DEFAULT 0,
    models_updated INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'OK',
    error_message TEXT,
    duration_ms REAL NOT NULL DEFAULT 0.0,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_hf_snapshots_repo_ts ON hf_model_snapshots (repo_id, captured_at);
CREATE INDEX IF NOT EXISTS idx_hf_health_model_ts ON hf_endpoint_health (model_id, last_checked_at);
CREATE INDEX IF NOT EXISTS idx_hf_sync_started ON hf_sync_history (started_at);
