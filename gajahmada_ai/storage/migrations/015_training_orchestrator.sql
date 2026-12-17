-- 015_training_orchestrator.sql
-- Multi-Compute Training Orchestrator: Workers, Jobs, Fencing Leases, and Experiment Metrics

CREATE TABLE IF NOT EXISTS compute_workers (
    worker_id TEXT PRIMARY KEY,
    worker_name TEXT NOT NULL,
    provider_type TEXT NOT NULL,
    node_id TEXT,
    gpu_name TEXT,
    vram_gb REAL NOT NULL DEFAULT 0.0,
    precision_support TEXT NOT NULL DEFAULT 'bf16',
    token_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'REGISTERED',
    current_job_id TEXT,
    last_heartbeat_at TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_compute_workers_status ON compute_workers (status, updated_at);

CREATE TABLE IF NOT EXISTS training_jobs (
    job_id TEXT PRIMARY KEY,
    model_profile TEXT NOT NULL,
    target_repo_id TEXT NOT NULL,
    base_checkpoint_ref TEXT,
    dataset_manifest_sha256 TEXT,
    dataset_manifest_sig_json TEXT NOT NULL DEFAULT '{}',
    target_tokens INTEGER NOT NULL DEFAULT 0,
    checkpoint_interval INTEGER NOT NULL DEFAULT 20,
    max_steps INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'QUEUED',
    current_step INTEGER NOT NULL DEFAULT 0,
    tokens_seen INTEGER NOT NULL DEFAULT 0,
    best_val_loss REAL,
    latest_checkpoint_ref TEXT,
    latest_checkpoint_sha256 TEXT,
    latest_checkpoint_manifest_json TEXT NOT NULL DEFAULT '{}',
    fencing_token INTEGER NOT NULL DEFAULT 0,
    assigned_worker_id TEXT,
    created_by TEXT NOT NULL DEFAULT 'admin',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_training_jobs_status ON training_jobs (status, model_profile, updated_at);

CREATE TABLE IF NOT EXISTS training_job_leases (
    lease_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    worker_id TEXT NOT NULL,
    fencing_token INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_training_leases_job ON training_job_leases (job_id, status, expires_at);

CREATE TABLE IF NOT EXISTS training_experiment_metrics (
    metric_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    worker_id TEXT NOT NULL,
    fencing_token INTEGER NOT NULL,
    step INTEGER NOT NULL,
    tokens_seen INTEGER NOT NULL,
    train_loss REAL,
    val_loss REAL,
    lr REAL,
    tokens_per_sec REAL,
    peak_vram_gb REAL,
    checkpoint_sha256 TEXT,
    checkpoint_manifest_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_training_metrics_job_step ON training_experiment_metrics (job_id, step);
