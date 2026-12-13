CREATE TABLE IF NOT EXISTS developer_midtrans_settings (
    provider TEXT PRIMARY KEY CHECK (provider = 'midtrans'),
    enabled INTEGER NOT NULL DEFAULT 1,
    is_production INTEGER NOT NULL DEFAULT 0,
    min_amount_minor BIGINT NOT NULL DEFAULT 10000 CHECK (min_amount_minor > 0),
    max_amount_minor BIGINT NOT NULL DEFAULT 10000000 CHECK (max_amount_minor >= min_amount_minor),
    updated_by TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
