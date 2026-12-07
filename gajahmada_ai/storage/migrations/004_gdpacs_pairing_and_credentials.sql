-- Migration 004: GajahMada Dynamic Pairing & API Credential System (GDPACS)
-- Additive, backward-compatible schema for SQLite WAL & PostgreSQL.

CREATE TABLE IF NOT EXISTS gdpacs_pairing_requests (
    request_id TEXT PRIMARY KEY,
    entity_type TEXT NOT NULL, -- NODE | MODEL
    entity_id TEXT NOT NULL,
    pairing_code_hash TEXT NOT NULL,
    challenge_nonce TEXT,
    public_key_or_hash TEXT,
    requested_scopes_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    state TEXT NOT NULL,
    auto_approve_eligible INTEGER NOT NULL DEFAULT 0,
    single_use_consumed INTEGER NOT NULL DEFAULT 0,
    expires_at_epoch REAL NOT NULL,
    approved_by TEXT,
    rejection_reason TEXT,
    issued_credential_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gdpacs_node_registry (
    node_id TEXT PRIMARY KEY,
    ed25519_pubkey TEXT NOT NULL,
    algorithm_id TEXT NOT NULL DEFAULT 'ED25519',
    key_version INTEGER NOT NULL DEFAULT 1,
    wallet_address TEXT,
    deployment_id TEXT,
    state TEXT NOT NULL,
    scopes_json TEXT NOT NULL DEFAULT '[]',
    active_credential_id TEXT,
    last_heartbeat_at TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gdpacs_model_registry (
    model_id TEXT PRIMARY KEY,
    model_family TEXT NOT NULL,
    model_version TEXT NOT NULL,
    architecture_json TEXT NOT NULL,
    parameter_count INTEGER NOT NULL,
    tokenizer_version TEXT NOT NULL,
    checkpoint_sha256 TEXT NOT NULL,
    release_manifest_sha256 TEXT NOT NULL,
    model_license TEXT NOT NULL,
    gcid_status TEXT NOT NULL,
    deployment_policy_json TEXT NOT NULL DEFAULT '{}',
    authorized_nodes_json TEXT NOT NULL DEFAULT '[]',
    runtime_endpoint TEXT,
    status TEXT NOT NULL,
    active_credential_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gdpacs_api_credentials (
    credential_id TEXT PRIMARY KEY,
    credential_type TEXT NOT NULL, -- NODE_API_KEY | MODEL_API_KEY | SERVICE_API_KEY | ADMIN_API_KEY | DEPLOYMENT_API_KEY
    prefix TEXT NOT NULL,
    token_hash TEXT NOT NULL UNIQUE,
    owner_identity_type TEXT NOT NULL, -- NODE | MODEL | OPERATOR | DEPLOYMENT | WALLET
    owner_identity_id TEXT NOT NULL,
    bound_resource_id TEXT NOT NULL,
    issuer_identity TEXT NOT NULL,
    environment TEXT NOT NULL DEFAULT 'production',
    status TEXT NOT NULL, -- CREATED | ACTIVE | ROTATING | SUSPENDED | REVOKED | EXPIRED
    created_at TEXT NOT NULL,
    expires_at_epoch REAL NOT NULL,
    grace_expires_at_epoch REAL,
    last_used_at TEXT,
    usage_count INTEGER NOT NULL DEFAULT 0,
    audit_ref TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gdpacs_credential_scopes (
    credential_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    PRIMARY KEY (credential_id, scope)
);

CREATE TABLE IF NOT EXISTS gdpacs_credential_rotation_history (
    rotation_id TEXT PRIMARY KEY,
    old_credential_id TEXT NOT NULL,
    new_credential_id TEXT NOT NULL,
    owner_identity_id TEXT NOT NULL,
    bound_resource_id TEXT NOT NULL,
    grace_period_sec INTEGER NOT NULL,
    rotated_by TEXT NOT NULL,
    rotated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gdpacs_credential_revocations (
    revocation_id TEXT PRIMARY KEY,
    credential_id TEXT NOT NULL,
    owner_identity_id TEXT NOT NULL,
    revoked_by TEXT NOT NULL,
    reason TEXT NOT NULL,
    revoked_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gdpacs_deployment_authorizations (
    deployment_id TEXT PRIMARY KEY,
    environment TEXT NOT NULL,
    owner_identity_id TEXT NOT NULL,
    allowed_models_json TEXT NOT NULL DEFAULT '[]',
    allowed_nodes_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gdpacs_pairing_audit_logs (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    details_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    event_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gdpacs_authorization_policy_versions (
    policy_version INTEGER PRIMARY KEY,
    policy_json TEXT NOT NULL,
    policy_sha256 TEXT NOT NULL,
    issuer_node_id TEXT NOT NULL,
    signature TEXT NOT NULL,
    algorithm_id TEXT NOT NULL DEFAULT 'ED25519',
    created_at TEXT NOT NULL
);
