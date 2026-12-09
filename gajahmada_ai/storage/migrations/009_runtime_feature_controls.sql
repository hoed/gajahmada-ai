-- Migration 009: runtime feature controls for U-UAAE and AWI (persistent, cross-instance).
-- Idempotent: safe to run on SQLite and PostgreSQL/Supabase.

CREATE TABLE IF NOT EXISTS runtime_feature_controls (
    control_key TEXT PRIMARY KEY,
    enabled INTEGER NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL,
    updated_by TEXT,
    reason TEXT
);

CREATE TABLE IF NOT EXISTS runtime_control_audit (
    audit_id TEXT PRIMARY KEY,
    control_key TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    previous_enabled INTEGER,
    new_enabled INTEGER NOT NULL,
    request_id TEXT,
    client_ip_hash TEXT,
    reason TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runtime_control_audit_key_created
    ON runtime_control_audit (control_key, created_at);
