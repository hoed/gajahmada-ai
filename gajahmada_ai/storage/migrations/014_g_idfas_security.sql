-- Migration 014: GajahMada Intrusion Detection, Firewall & Real-Time Security Alert System (G-IDFAS)
-- Additive, idempotent schema for SQLite WAL & PostgreSQL/Supabase.

CREATE TABLE IF NOT EXISTS security_events (
    event_id TEXT PRIMARY KEY,
    event_fingerprint TEXT UNIQUE NOT NULL,
    ray_id TEXT,
    source TEXT NOT NULL,
    category TEXT NOT NULL,
    cve_id TEXT,
    rule_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    risk_score INTEGER NOT NULL DEFAULT 0,
    action_taken TEXT NOT NULL,
    source_ip TEXT NOT NULL,
    asn TEXT,
    country TEXT,
    target_host TEXT,
    http_method TEXT,
    request_path TEXT,
    user_agent TEXT,
    origin_status TEXT,
    incident_id TEXT,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sec_events_created ON security_events (created_at);
CREATE INDEX IF NOT EXISTS idx_sec_events_ip ON security_events (source_ip, created_at);
CREATE INDEX IF NOT EXISTS idx_sec_events_severity ON security_events (severity, created_at);
CREATE INDEX IF NOT EXISTS idx_sec_events_incident ON security_events (incident_id);

CREATE TABLE IF NOT EXISTS security_incidents (
    incident_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    severity TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN',
    source_ip TEXT,
    asn TEXT,
    country TEXT,
    cve_id TEXT,
    rule_id TEXT,
    event_count INTEGER NOT NULL DEFAULT 1,
    risk_score INTEGER NOT NULL DEFAULT 0,
    origin_status TEXT,
    assigned_to TEXT,
    resolution_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    closed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_sec_incidents_status ON security_incidents (status, severity, updated_at);

CREATE TABLE IF NOT EXISTS threat_indicators (
    indicator_id TEXT PRIMARY KEY,
    indicator_type TEXT NOT NULL, -- IP | ASN | ENDPOINT
    indicator_value TEXT NOT NULL,
    hit_count INTEGER NOT NULL DEFAULT 1,
    cumulative_risk INTEGER NOT NULL DEFAULT 0,
    reputation_state TEXT NOT NULL DEFAULT 'OBSERVED', -- OBSERVED | SUSPICIOUS | TEMP_BLOCKED | ALLOWLISTED
    is_allowlisted INTEGER NOT NULL DEFAULT 0,
    last_category TEXT,
    last_country TEXT,
    last_asn TEXT,
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    UNIQUE (indicator_type, indicator_value)
);

CREATE INDEX IF NOT EXISTS idx_threat_ind_type_val ON threat_indicators (indicator_type, indicator_value);

CREATE TABLE IF NOT EXISTS firewall_actions (
    action_id TEXT PRIMARY KEY,
    incident_id TEXT,
    target_type TEXT NOT NULL, -- IP | RULE
    target_value TEXT NOT NULL,
    action_type TEXT NOT NULL, -- MONITOR | CHALLENGE | RATE_LIMIT | BLOCK | ROLLBACK
    provider TEXT NOT NULL DEFAULT 'local', -- cloudflare | local
    external_rule_id TEXT,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING', -- PENDING | ACTIVE | EXPIRED | ROLLBACK_PENDING | ROLLED_BACK | FAILED
    retry_count INTEGER NOT NULL DEFAULT 0,
    expires_at TEXT,
    rollback_by TEXT,
    rollback_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_fw_actions_target ON firewall_actions (target_value, status);

CREATE TABLE IF NOT EXISTS notification_logs (
    notification_id TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL,
    dedup_key TEXT NOT NULL,
    channel TEXT NOT NULL, -- telegram | email | discord | dashboard
    severity TEXT NOT NULL,
    status TEXT NOT NULL, -- SENT | FAILED | SKIPPED | DEAD_LETTER
    attempts INTEGER NOT NULL DEFAULT 1,
    error_message TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_notif_dedup ON notification_logs (dedup_key, channel, created_at);

CREATE TABLE IF NOT EXISTS security_rules (
    rule_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    severity TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    auto_action TEXT NOT NULL DEFAULT 'MONITOR',
    threshold_count INTEGER NOT NULL DEFAULT 3,
    window_seconds INTEGER NOT NULL DEFAULT 300,
    block_ttl_seconds INTEGER NOT NULL DEFAULT 900,
    description TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS admin_security_audit (
    audit_id TEXT PRIMARY KEY,
    actor_id TEXT NOT NULL,
    action TEXT NOT NULL,
    target_id TEXT,
    reason TEXT,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sec_audit_created ON admin_security_audit (created_at);

CREATE TABLE IF NOT EXISTS incident_evidence (
    evidence_id TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL,
    event_id TEXT,
    evidence_type TEXT NOT NULL,
    summary TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_inc_evidence_inc ON incident_evidence (incident_id, created_at);

CREATE TABLE IF NOT EXISTS webhook_replay_nonces (
    nonce_key TEXT PRIMARY KEY,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_webhook_replay_exp ON webhook_replay_nonces (expires_at);
