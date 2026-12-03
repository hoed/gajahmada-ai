-- GajahMada AI Release 2.8.4 — Critical Security & Federated Learning Persistence Migration
-- Covers:
--   1. Atomic Bitcoin identity challenge lifecycle (CREATED -> PROCESSING -> CONSUMED | FAILED | EXPIRED)
--   2. Two-layer Ed25519 Node Ownership + Bitcoin Wallet Binding + immutable audit history
--   3. Persistent Federated Learning participant registry, rounds, updates, checkpoints, signed approvals, & rollbacks

CREATE TABLE IF NOT EXISTS bitcoin_identity_challenges (
    challenge_id TEXT PRIMARY KEY,
    node_id TEXT NOT NULL,
    node_ed25519_pubkey TEXT NOT NULL,
    bitcoin_network TEXT NOT NULL,
    bitcoin_address TEXT NOT NULL,
    address_type TEXT NOT NULL,
    proof_scheme TEXT NOT NULL,
    wallet_provider TEXT NOT NULL,
    rebind_requested INTEGER NOT NULL DEFAULT 0,
    challenge_nonce TEXT NOT NULL UNIQUE,
    challenge_domain TEXT NOT NULL,
    challenge_message TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'CREATED', -- CREATED | PROCESSING | CONSUMED | FAILED | EXPIRED
    issued_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    claimed_at REAL,
    completed_at REAL,
    failure_reason TEXT
);

CREATE INDEX IF NOT EXISTS idx_btc_ch_state_exp ON bitcoin_identity_challenges(state, expires_at);
CREATE INDEX IF NOT EXISTS idx_btc_ch_node ON bitcoin_identity_challenges(node_id, state);

CREATE TABLE IF NOT EXISTS bitcoin_identity_bindings (
    binding_id TEXT PRIMARY KEY,
    node_id TEXT NOT NULL,
    node_ed25519_pubkey TEXT NOT NULL,
    bitcoin_network TEXT NOT NULL,
    bitcoin_address TEXT NOT NULL,
    address_type TEXT NOT NULL,
    proof_scheme TEXT NOT NULL,
    wallet_provider TEXT NOT NULL,
    challenge_nonce TEXT NOT NULL UNIQUE,
    challenge_domain TEXT NOT NULL,
    verified_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    status TEXT NOT NULL, -- VERIFIED | REVOKED | REPLACED
    revoked_at REAL,
    revocation_reason TEXT,
    replaced_by_binding_id TEXT
);

CREATE INDEX IF NOT EXISTS idx_btc_bind_node ON bitcoin_identity_bindings(node_id, status);
CREATE INDEX IF NOT EXISTS idx_btc_bind_addr ON bitcoin_identity_bindings(bitcoin_address, status);

CREATE TABLE IF NOT EXISTS bitcoin_identity_audit (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    node_id TEXT NOT NULL,
    bitcoin_address TEXT,
    bitcoin_network TEXT NOT NULL,
    outcome TEXT NOT NULL,
    details_json TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS fl_participants (
    node_id TEXT PRIMARY KEY,
    ed25519_pubkey TEXT NOT NULL,
    model_architecture_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    tokenizer_sha256 TEXT NOT NULL,
    dataset_provenance_json TEXT NOT NULL,
    trust_status TEXT NOT NULL DEFAULT 'TRUSTED', -- TRUSTED | QUARANTINED | REVOKED
    participation_count INTEGER NOT NULL DEFAULT 0,
    rejected_count INTEGER NOT NULL DEFAULT 0,
    registered_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS fl_rounds (
    round_id TEXT PRIMARY KEY,
    state TEXT NOT NULL, -- OPEN | AGGREGATED | AGGREGATION_FAILED | EVAL_PASSED | EVAL_FAILED | PROMOTED | ROLLED_BACK
    config_json TEXT NOT NULL,
    base_checkpoint_dir TEXT,
    base_checkpoint_sha256 TEXT,
    candidate_checkpoint_dir TEXT,
    candidate_checkpoint_sha256 TEXT,
    aggregated_deltas_json TEXT,
    evaluation_json TEXT,
    approval_json TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS fl_updates (
    update_id TEXT PRIMARY KEY,
    round_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    accepted INTEGER NOT NULL,
    reason TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    local_loss REAL NOT NULL,
    l2_norm REAL,
    update_sha256 TEXT NOT NULL,
    weight_deltas_json TEXT,
    validation_metrics_json TEXT,
    submitted_at REAL NOT NULL,
    UNIQUE (round_id, node_id, accepted)
);

CREATE TABLE IF NOT EXISTS fl_promotions (
    promotion_id TEXT PRIMARY KEY,
    round_id TEXT NOT NULL,
    candidate_checkpoint_dir TEXT NOT NULL,
    candidate_checkpoint_sha256 TEXT NOT NULL,
    previous_promoted_round_id TEXT,
    previous_checkpoint_dir TEXT,
    approver_id TEXT NOT NULL,
    approver_role TEXT NOT NULL,
    approval_signature TEXT NOT NULL,
    evaluation_report_sha256 TEXT NOT NULL,
    status TEXT NOT NULL, -- ACTIVE | ROLLED_BACK
    promoted_at REAL NOT NULL,
    rolled_back_at REAL,
    rollback_reason TEXT
);

CREATE TABLE IF NOT EXISTS fl_audit_log (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    round_id TEXT NOT NULL,
    details_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
