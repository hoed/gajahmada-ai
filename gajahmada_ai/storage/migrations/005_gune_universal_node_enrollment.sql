-- Migration 005: GajahMada Universal Node Enrollment (GUNE) & GDPACS Service Registry
-- Compatible with both SQLite WAL (local / multi-worker) and PostgreSQL (shared multi-instance / Vercel).

CREATE TABLE IF NOT EXISTS gdpacs_service_registry (
    service_id TEXT PRIMARY KEY,
    service_name TEXT NOT NULL,
    owner_identity_id TEXT NOT NULL,
    environment TEXT NOT NULL DEFAULT 'production',
    status TEXT NOT NULL, -- ACTIVE | SUSPENDED | REVOKED
    active_credential_id TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gune_enrollments (
    enrollment_id TEXT PRIMARY KEY,
    node_id TEXT NOT NULL UNIQUE,
    ed25519_pubkey TEXT NOT NULL UNIQUE,
    key_version INTEGER NOT NULL DEFAULT 1,
    deployment_id TEXT NOT NULL UNIQUE,
    operator_id TEXT,
    node_name TEXT NOT NULL DEFAULT 'gajahmada-fork-node',
    state TEXT NOT NULL, -- REQUESTED | CHALLENGE_ISSUED | IDENTITY_VERIFIED | ASSESSMENT_PENDING | QUARANTINED | ELIGIBLE | ACTIVE | DEGRADED | SUSPENDED | REVOKED | REJECTED
    fork_provenance_tier TEXT NOT NULL DEFAULT 'DECLARED_FORK', -- DECLARED_FORK | METADATA_VERIFIED | RUNTIME_IDENTITY_VERIFIED
    upstream_repo TEXT NOT NULL DEFAULT 'hoed/gajahmada-ai',
    fork_repo TEXT,
    repository_url TEXT,
    git_commit_sha TEXT,
    git_branch TEXT,
    software_version TEXT NOT NULL,
    build_id TEXT,
    deployment_url TEXT,
    runtime_environment TEXT NOT NULL, -- vercel | local | server | gpu_server | cloud
    gip_version TEXT NOT NULL DEFAULT 'GIP/2.0',
    gdpacs_version TEXT NOT NULL DEFAULT '1.0',
    active_credential_id TEXT,
    capability_id TEXT,
    capability_version INTEGER NOT NULL DEFAULT 0,
    authorized_capabilities_json TEXT NOT NULL DEFAULT '{}',
    authorized_scopes_json TEXT NOT NULL DEFAULT '[]',
    health_status TEXT NOT NULL DEFAULT 'UNKNOWN',
    last_heartbeat_epoch REAL,
    missed_heartbeats INTEGER NOT NULL DEFAULT 0,
    failure_code TEXT,
    failure_reason TEXT,
    idempotency_key TEXT UNIQUE,
    receipt_json TEXT,
    receipt_signature TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_gune_enrollments_state ON gune_enrollments(state);
CREATE INDEX IF NOT EXISTS idx_gune_enrollments_deploy ON gune_enrollments(deployment_id);

CREATE TABLE IF NOT EXISTS gune_challenges (
    challenge_id TEXT PRIMARY KEY,
    enrollment_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    ed25519_pubkey TEXT NOT NULL,
    deployment_id TEXT NOT NULL,
    nonce TEXT NOT NULL UNIQUE,
    issuer_node_id TEXT NOT NULL,
    issued_at_epoch REAL NOT NULL,
    expires_at_epoch REAL NOT NULL,
    consumed INTEGER NOT NULL DEFAULT 0,
    consumed_at TEXT,
    status TEXT NOT NULL -- ISSUED | CONSUMED | EXPIRED | FAILED
);

CREATE INDEX IF NOT EXISTS idx_gune_challenges_node ON gune_challenges(node_id);

CREATE TABLE IF NOT EXISTS gune_capability_manifests (
    capability_id TEXT PRIMARY KEY,
    node_id TEXT NOT NULL,
    capability_version INTEGER NOT NULL,
    manifest_json TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    node_signature TEXT NOT NULL,
    verification_status TEXT NOT NULL, -- SELF_REPORTED | RUNTIME_VERIFIED | HARDWARE_VERIFIED | AUTHORIZED
    authorized_capabilities_json TEXT NOT NULL DEFAULT '{}',
    authorized_operations_json TEXT NOT NULL DEFAULT '[]',
    assessed_by TEXT NOT NULL,
    assessed_at TEXT NOT NULL,
    UNIQUE(node_id, capability_version)
);

CREATE TABLE IF NOT EXISTS gune_gip_peers (
    node_id TEXT PRIMARY KEY,
    deployment_id TEXT NOT NULL,
    endpoint TEXT,
    communication_mode TEXT NOT NULL DEFAULT 'OUTBOUND_POLLING', -- BIDIRECTIONAL_HTTPS | OUTBOUND_POLLING
    node_name TEXT NOT NULL,
    gip_version TEXT NOT NULL DEFAULT 'GIP/2.0',
    trust_state TEXT NOT NULL, -- PENDING | AUTHENTICATED | TRUSTED | REVOKED
    authorized_operations_json TEXT NOT NULL DEFAULT '[]',
    remote_verified_alive INTEGER NOT NULL DEFAULT 0,
    last_seen_epoch REAL NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gune_enrollment_history (
    history_id TEXT PRIMARY KEY,
    enrollment_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    from_state TEXT,
    to_state TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    prev_hash TEXT NOT NULL,
    event_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_gune_history_node ON gune_enrollment_history(node_id);

CREATE TABLE IF NOT EXISTS gune_identity_rotations (
    rotation_id TEXT PRIMARY KEY,
    enrollment_id TEXT NOT NULL,
    previous_node_id TEXT NOT NULL,
    new_node_id TEXT NOT NULL,
    new_ed25519_pubkey TEXT NOT NULL,
    key_version INTEGER NOT NULL,
    rotation_certificate_json TEXT NOT NULL,
    rotated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gune_serverless_jobs (
    job_id TEXT PRIMARY KEY,
    target_node_id TEXT NOT NULL,
    job_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL, -- QUEUED | LEASED | ACKED | FAILED
    idempotency_key TEXT NOT NULL UNIQUE,
    ack_signature TEXT,
    result_json TEXT,
    created_at_epoch REAL NOT NULL,
    leased_until_epoch REAL,
    acked_at_epoch REAL
);

CREATE INDEX IF NOT EXISTS idx_gune_jobs_target ON gune_serverless_jobs(target_node_id, status);
