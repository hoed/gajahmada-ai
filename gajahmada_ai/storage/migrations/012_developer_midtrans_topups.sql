CREATE TABLE IF NOT EXISTS developer_payment_orders (
    order_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES developer_accounts(user_id) ON DELETE CASCADE,
    provider TEXT NOT NULL,
    amount_minor BIGINT NOT NULL CHECK (amount_minor > 0),
    currency TEXT NOT NULL DEFAULT 'IDR',
    status TEXT NOT NULL DEFAULT 'CREATING',
    provider_transaction_id TEXT,
    transaction_status TEXT,
    payment_type TEXT,
    snap_token TEXT,
    redirect_url TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dev_payment_orders_user_time
    ON developer_payment_orders(user_id, created_at);

CREATE INDEX IF NOT EXISTS idx_dev_payment_orders_provider_status
    ON developer_payment_orders(provider, status);
