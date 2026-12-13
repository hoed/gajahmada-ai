-- Canonical dataset governance registry for BumbleCore training.
-- Apply once to the Supabase PostgreSQL project before training.

CREATE TABLE IF NOT EXISTS public.dataset_sources (
    dataset_id TEXT PRIMARY KEY,
    dataset_name TEXT NOT NULL,
    source_url TEXT NOT NULL,
    publisher_owner TEXT NOT NULL,
    version TEXT NOT NULL,
    download_timestamp TEXT NOT NULL,
    license_identifier TEXT NOT NULL,
    license_url TEXT NOT NULL,
    copyright_info TEXT NOT NULL,
    terms_of_use TEXT NOT NULL,
    attribution_requirements TEXT NOT NULL,
    commercial_use_permission TEXT NOT NULL,
    redistribution_permission TEXT NOT NULL,
    derivative_work_permission TEXT NOT NULL,
    data_processing_method TEXT NOT NULL,
    language TEXT NOT NULL,
    domain_category TEXT NOT NULL,
    dataset_hash TEXT NOT NULL,
    dataset_size_bytes BIGINT NOT NULL,
    record_count BIGINT NOT NULL,
    approval_status TEXT NOT NULL,
    technical_status TEXT NOT NULL,
    reviewer TEXT NOT NULL DEFAULT '',
    review_timestamp TEXT NOT NULL DEFAULT '',
    manifest_version INTEGER NOT NULL DEFAULT 1,
    pipeline_steps_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS public.dataset_manifests (
    manifest_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL REFERENCES public.dataset_sources(dataset_id),
    manifest_version INTEGER NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    manifest_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (dataset_id, manifest_version)
);

CREATE TABLE IF NOT EXISTS public.checkpoint_lineage (
    lineage_id TEXT PRIMARY KEY,
    checkpoint_sha256 TEXT NOT NULL,
    model_name TEXT NOT NULL,
    dataset_ids_json TEXT NOT NULL,
    dataset_versions_json TEXT NOT NULL,
    dataset_hashes_json TEXT NOT NULL,
    training_manifest_sha256 TEXT NOT NULL,
    preprocessing_version TEXT NOT NULL,
    training_config_json TEXT NOT NULL,
    node_contributors_json TEXT NOT NULL,
    global_step BIGINT NOT NULL,
    tokens_processed BIGINT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS public.governance_audit_log (
    event_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    details_json TEXT NOT NULL,
    prev_event_hash TEXT NOT NULL,
    event_hash TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dataset_sources_approval
    ON public.dataset_sources (approval_status, technical_status);
CREATE INDEX IF NOT EXISTS idx_governance_audit_created_at
    ON public.governance_audit_log (created_at DESC, event_id DESC);
CREATE INDEX IF NOT EXISTS idx_governance_audit_source_action
    ON public.governance_audit_log (dataset_id, action, created_at DESC, event_id DESC);
CREATE INDEX IF NOT EXISTS idx_checkpoint_lineage_checkpoint
    ON public.checkpoint_lineage (checkpoint_sha256, created_at DESC);

CREATE OR REPLACE FUNCTION public.reject_governance_audit_mutation()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    RAISE EXCEPTION 'governance_audit_log is append-only'
        USING ERRCODE = '55000';
END;
$$;

DROP TRIGGER IF EXISTS governance_audit_log_append_only
    ON public.governance_audit_log;
CREATE TRIGGER governance_audit_log_append_only
    BEFORE UPDATE OR DELETE ON public.governance_audit_log
    FOR EACH ROW EXECUTE FUNCTION public.reject_governance_audit_mutation();

ALTER TABLE public.dataset_sources ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.dataset_manifests ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.checkpoint_lineage ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.governance_audit_log ENABLE ROW LEVEL SECURITY;

REVOKE ALL ON public.dataset_sources FROM anon, authenticated;
REVOKE ALL ON public.dataset_manifests FROM anon, authenticated;
REVOKE ALL ON public.checkpoint_lineage FROM anon, authenticated;
REVOKE ALL ON public.governance_audit_log FROM anon, authenticated;

GRANT SELECT, INSERT, UPDATE ON public.dataset_sources TO service_role;
GRANT SELECT, INSERT, UPDATE ON public.dataset_manifests TO service_role;
GRANT SELECT, INSERT, UPDATE ON public.checkpoint_lineage TO service_role;
GRANT SELECT, INSERT ON public.governance_audit_log TO service_role;
