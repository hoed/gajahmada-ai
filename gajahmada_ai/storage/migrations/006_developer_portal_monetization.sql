-- Migration 006: GajahMada AI Unified Developer Portal, Hosted API Gateway & BumbleCore Monetization
-- Compatible with both SQLite WAL (local / multi-worker) and PostgreSQL (shared multi-instance / Vercel).

CREATE TABLE IF NOT EXISTS developer_schema_migrations (
    version TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS developer_accounts (
    user_id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'developer', -- user | developer | admin
    status TEXT NOT NULL DEFAULT 'ACTIVE', -- ACTIVE | SUSPENDED | DISABLED
    wallet_address TEXT,
    balance_minor INTEGER NOT NULL DEFAULT 0, -- smallest currency unit (e.g. IDR Rupiah)
    currency TEXT NOT NULL DEFAULT 'IDR',
    failed_login_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until_epoch REAL,
    last_login_at TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dev_accounts_email ON developer_accounts(email);
CREATE INDEX IF NOT EXISTS idx_dev_accounts_role_status ON developer_accounts(role, status);

CREATE TABLE IF NOT EXISTS developer_sessions (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES developer_accounts(user_id) ON DELETE CASCADE,
    token_hash TEXT NOT NULL UNIQUE,
    ip_hash TEXT,
    user_agent TEXT,
    expires_at_epoch REAL NOT NULL,
    revoked_at TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dev_sessions_user ON developer_sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_dev_sessions_hash ON developer_sessions(token_hash);

CREATE TABLE IF NOT EXISTS developer_api_keys (
    key_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES developer_accounts(user_id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    environment TEXT NOT NULL DEFAULT 'live', -- live | test
    key_prefix TEXT NOT NULL, -- gm_live_ | gm_test_
    key_hint TEXT NOT NULL, -- last 4 chars only, never full secret
    token_hash TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL DEFAULT 'ACTIVE', -- ACTIVE | ROTATED | REVOKED | EXPIRED
    monthly_token_limit INTEGER, -- optional per-key cap
    monthly_request_limit INTEGER, -- optional per-key cap
    rpm_limit INTEGER, -- optional per-key RPM override (capped by plan)
    last_used_at TEXT,
    expires_at TEXT,
    rotated_from_key_id TEXT,
    revoked_at TEXT,
    revoked_by TEXT,
    revoke_reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dev_keys_user_status ON developer_api_keys(user_id, status);
CREATE INDEX IF NOT EXISTS idx_dev_keys_hash ON developer_api_keys(token_hash);

CREATE TABLE IF NOT EXISTS developer_api_key_scopes (
    key_id TEXT NOT NULL REFERENCES developer_api_keys(key_id) ON DELETE CASCADE,
    scope TEXT NOT NULL, -- model:inference | model:read | usage:read | billing:read | billing:manage | key:manage
    granted_at TEXT NOT NULL,
    PRIMARY KEY (key_id, scope)
);

CREATE INDEX IF NOT EXISTS idx_dev_key_scopes_scope ON developer_api_key_scopes(scope);

CREATE TABLE IF NOT EXISTS developer_catalog_models (
    model_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    family TEXT NOT NULL,
    canonical_name TEXT NOT NULL,
    hf_repo TEXT,
    context_length INTEGER NOT NULL DEFAULT 2048,
    max_output_tokens INTEGER NOT NULL DEFAULT 1024,
    supports_streaming INTEGER NOT NULL DEFAULT 1,
    input_modalities_json TEXT NOT NULL DEFAULT '["text"]',
    output_modalities_json TEXT NOT NULL DEFAULT '["text"]',
    status TEXT NOT NULL DEFAULT 'ACTIVE', -- ACTIVE | BETA | DEPRECATED | DISABLED
    input_price_per_1k_minor INTEGER NOT NULL DEFAULT 0,
    output_price_per_1k_minor INTEGER NOT NULL DEFAULT 0,
    currency TEXT NOT NULL DEFAULT 'IDR',
    min_plan_tier TEXT NOT NULL DEFAULT 'FREE',
    documentation_url TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS developer_pricing_plans (
    plan_code TEXT PRIMARY KEY, -- FREE | DEVELOPER | PRO | BUSINESS | ENTERPRISE
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    price_minor INTEGER NOT NULL DEFAULT 0,
    currency TEXT NOT NULL DEFAULT 'IDR',
    billing_cycle_days INTEGER NOT NULL DEFAULT 30,
    monthly_token_quota INTEGER NOT NULL DEFAULT 0,
    monthly_request_quota INTEGER NOT NULL DEFAULT 0,
    rpm_limit INTEGER NOT NULL DEFAULT 10,
    max_api_keys INTEGER NOT NULL DEFAULT 3,
    allowed_models_json TEXT NOT NULL DEFAULT '["gnnm-bumblecore-300m"]',
    payg_enabled INTEGER NOT NULL DEFAULT 0,
    payg_input_per_1k_minor INTEGER NOT NULL DEFAULT 0,
    payg_output_per_1k_minor INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ACTIVE', -- ACTIVE | INACTIVE | ARCHIVED
    sort_order INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS developer_subscriptions (
    subscription_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES developer_accounts(user_id) ON DELETE CASCADE,
    plan_code TEXT NOT NULL REFERENCES developer_pricing_plans(plan_code),
    status TEXT NOT NULL DEFAULT 'ACTIVE', -- ACTIVE | PAST_DUE | CANCELED | EXPIRED | TRIAL
    current_period_start TEXT NOT NULL,
    current_period_end TEXT NOT NULL,
    period_tokens_used INTEGER NOT NULL DEFAULT 0,
    period_requests_used INTEGER NOT NULL DEFAULT 0,
    custom_token_quota INTEGER,
    custom_request_quota INTEGER,
    custom_rpm_limit INTEGER,
    auto_renew INTEGER NOT NULL DEFAULT 1,
    activated_by TEXT,
    payment_provider TEXT,
    external_subscription_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dev_subs_user_status ON developer_subscriptions(user_id, status);

CREATE TABLE IF NOT EXISTS developer_usage_records (
    usage_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL REFERENCES developer_accounts(user_id) ON DELETE CASCADE,
    key_id TEXT REFERENCES developer_api_keys(key_id) ON DELETE SET NULL,
    model_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    status TEXT NOT NULL, -- SUCCEEDED | FAILED | ABORTED | RATE_LIMITED | QUOTA_EXCEEDED
    http_status INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    metering_mode TEXT NOT NULL DEFAULT 'none', -- actual | estimated | none
    tokenizer_source TEXT NOT NULL DEFAULT 'none',
    latency_ms REAL NOT NULL DEFAULT 0.0,
    cost_minor INTEGER NOT NULL DEFAULT 0,
    currency TEXT NOT NULL DEFAULT 'IDR',
    billing_status TEXT NOT NULL DEFAULT 'UNBILLED_ERROR', -- INCLUDED_IN_QUOTA | BILLED_PAYG | FREE | UNBILLED_ERROR | REFUNDED
    error_code TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dev_usage_user_time ON developer_usage_records(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_dev_usage_key_time ON developer_usage_records(key_id, created_at);
CREATE INDEX IF NOT EXISTS idx_dev_usage_model_status ON developer_usage_records(model_id, status);

CREATE TABLE IF NOT EXISTS developer_invoices (
    invoice_id TEXT PRIMARY KEY,
    invoice_number TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL REFERENCES developer_accounts(user_id) ON DELETE CASCADE,
    subscription_id TEXT REFERENCES developer_subscriptions(subscription_id) ON DELETE SET NULL,
    period_start TEXT NOT NULL,
    period_end TEXT NOT NULL,
    subtotal_minor INTEGER NOT NULL DEFAULT 0,
    tax_minor INTEGER NOT NULL DEFAULT 0,
    total_minor INTEGER NOT NULL DEFAULT 0,
    currency TEXT NOT NULL DEFAULT 'IDR',
    status TEXT NOT NULL DEFAULT 'OPEN', -- DRAFT | OPEN | PAID | VOID | REFUNDED
    line_items_json TEXT NOT NULL DEFAULT '[]',
    paid_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dev_invoices_user ON developer_invoices(user_id, created_at);

CREATE TABLE IF NOT EXISTS developer_billing_transactions (
    tx_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL REFERENCES developer_accounts(user_id) ON DELETE CASCADE,
    subscription_id TEXT REFERENCES developer_subscriptions(subscription_id) ON DELETE SET NULL,
    usage_id TEXT REFERENCES developer_usage_records(usage_id) ON DELETE SET NULL,
    invoice_id TEXT REFERENCES developer_invoices(invoice_id) ON DELETE SET NULL,
    tx_type TEXT NOT NULL, -- TOPUP | SUBSCRIPTION_CHARGE | PAYG_USAGE_CHARGE | REFUND | ADMIN_ADJUSTMENT
    amount_minor INTEGER NOT NULL,
    balance_after_minor INTEGER NOT NULL,
    currency TEXT NOT NULL DEFAULT 'IDR',
    reference TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    actor_id TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dev_tx_user_time ON developer_billing_transactions(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_dev_tx_type ON developer_billing_transactions(tx_type);

CREATE TABLE IF NOT EXISTS developer_payment_events (
    event_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    external_event_id TEXT NOT NULL UNIQUE,
    user_id TEXT REFERENCES developer_accounts(user_id) ON DELETE SET NULL,
    invoice_id TEXT REFERENCES developer_invoices(invoice_id) ON DELETE SET NULL,
    event_type TEXT NOT NULL,
    amount_minor INTEGER NOT NULL DEFAULT 0,
    currency TEXT NOT NULL DEFAULT 'IDR',
    status TEXT NOT NULL DEFAULT 'RECEIVED', -- RECEIVED | VERIFIED | REJECTED | APPLIED
    signature_verified INTEGER NOT NULL DEFAULT 0,
    raw_payload_hash TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dev_pay_events_provider ON developer_payment_events(provider, status);

CREATE TABLE IF NOT EXISTS developer_request_logs (
    log_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    user_id TEXT,
    key_id TEXT,
    model_id TEXT,
    method TEXT NOT NULL,
    path TEXT NOT NULL,
    http_status INTEGER NOT NULL,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    error_code TEXT,
    client_ip_hash TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dev_req_logs_time ON developer_request_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_dev_req_logs_user ON developer_request_logs(user_id, created_at);

CREATE TABLE IF NOT EXISTS developer_admin_audit_logs (
    audit_id TEXT PRIMARY KEY,
    actor_id TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    action TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dev_audit_time ON developer_admin_audit_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_dev_audit_target ON developer_admin_audit_logs(target_type, target_id);
