-- 016_pqc_key_lifecycle.sql
-- Persistent Post-Quantum Key Lifecycle, Rotation, and Revocation Registry

CREATE TABLE IF NOT EXISTS pqc_key_lifecycle (
    key_id TEXT PRIMARY KEY,
    node_id TEXT NOT NULL,
    algorithm_id TEXT NOT NULL,
    key_version INTEGER NOT NULL DEFAULT 1,
    public_key_pem TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    rotated_to_key_id TEXT,
    revoked_reason TEXT,
    expires_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pqc_keys_node_status ON pqc_key_lifecycle (node_id, status, key_version);
