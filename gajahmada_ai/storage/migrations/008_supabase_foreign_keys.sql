-- Migration 008 (PostgreSQL / Supabase): Relational Foreign Key Connections across
-- Developer Platform (`developer_*`), GDPACS (`gdpacs_*`), and GUNE (`gune_*`) tables.
-- Idempotent: safely skips any constraint that already exists or tables not present.

DO $$
BEGIN
    -- 1. Developer Platform relational links
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_dev_usage_model') THEN
        ALTER TABLE public.developer_usage_records
            ADD CONSTRAINT fk_dev_usage_model
            FOREIGN KEY (model_id) REFERENCES public.developer_catalog_models(model_id)
            ON DELETE RESTRICT NOT VALID;
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_dev_req_logs_user') THEN
        ALTER TABLE public.developer_request_logs
            ADD CONSTRAINT fk_dev_req_logs_user
            FOREIGN KEY (user_id) REFERENCES public.developer_accounts(user_id)
            ON DELETE SET NULL NOT VALID;
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_dev_req_logs_key') THEN
        ALTER TABLE public.developer_request_logs
            ADD CONSTRAINT fk_dev_req_logs_key
            FOREIGN KEY (key_id) REFERENCES public.developer_api_keys(key_id)
            ON DELETE SET NULL NOT VALID;
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_dev_req_logs_model') THEN
        ALTER TABLE public.developer_request_logs
            ADD CONSTRAINT fk_dev_req_logs_model
            FOREIGN KEY (model_id) REFERENCES public.developer_catalog_models(model_id)
            ON DELETE SET NULL NOT VALID;
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_dev_keys_rotated_from') THEN
        ALTER TABLE public.developer_api_keys
            ADD CONSTRAINT fk_dev_keys_rotated_from
            FOREIGN KEY (rotated_from_key_id) REFERENCES public.developer_api_keys(key_id)
            ON DELETE SET NULL NOT VALID;
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_dev_models_min_plan') THEN
        ALTER TABLE public.developer_catalog_models
            ADD CONSTRAINT fk_dev_models_min_plan
            FOREIGN KEY (min_plan_tier) REFERENCES public.developer_pricing_plans(plan_code)
            ON DELETE RESTRICT NOT VALID;
    END IF;

    -- 2. GDPACS Credential & Registry relational links
    IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public' AND tablename = 'gdpacs_credential_scopes')
       AND NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_gdpacs_scopes_cred') THEN
        ALTER TABLE public.gdpacs_credential_scopes
            ADD CONSTRAINT fk_gdpacs_scopes_cred
            FOREIGN KEY (credential_id) REFERENCES public.gdpacs_api_credentials(credential_id)
            ON DELETE CASCADE NOT VALID;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public' AND tablename = 'gdpacs_credential_rotation_history')
       AND NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_gdpacs_rot_old_cred') THEN
        ALTER TABLE public.gdpacs_credential_rotation_history
            ADD CONSTRAINT fk_gdpacs_rot_old_cred
            FOREIGN KEY (old_credential_id) REFERENCES public.gdpacs_api_credentials(credential_id)
            ON DELETE CASCADE NOT VALID;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public' AND tablename = 'gdpacs_credential_rotation_history')
       AND NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_gdpacs_rot_new_cred') THEN
        ALTER TABLE public.gdpacs_credential_rotation_history
            ADD CONSTRAINT fk_gdpacs_rot_new_cred
            FOREIGN KEY (new_credential_id) REFERENCES public.gdpacs_api_credentials(credential_id)
            ON DELETE CASCADE NOT VALID;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public' AND tablename = 'gdpacs_credential_revocations')
       AND NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_gdpacs_rev_cred') THEN
        ALTER TABLE public.gdpacs_credential_revocations
            ADD CONSTRAINT fk_gdpacs_rev_cred
            FOREIGN KEY (credential_id) REFERENCES public.gdpacs_api_credentials(credential_id)
            ON DELETE CASCADE NOT VALID;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public' AND tablename = 'gdpacs_node_registry')
       AND NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_gdpacs_node_active_cred') THEN
        ALTER TABLE public.gdpacs_node_registry
            ADD CONSTRAINT fk_gdpacs_node_active_cred
            FOREIGN KEY (active_credential_id) REFERENCES public.gdpacs_api_credentials(credential_id)
            ON DELETE SET NULL NOT VALID;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public' AND tablename = 'gdpacs_model_registry')
       AND NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_gdpacs_model_active_cred') THEN
        ALTER TABLE public.gdpacs_model_registry
            ADD CONSTRAINT fk_gdpacs_model_active_cred
            FOREIGN KEY (active_credential_id) REFERENCES public.gdpacs_api_credentials(credential_id)
            ON DELETE SET NULL NOT VALID;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public' AND tablename = 'gdpacs_service_registry')
       AND NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_gdpacs_service_active_cred') THEN
        ALTER TABLE public.gdpacs_service_registry
            ADD CONSTRAINT fk_gdpacs_service_active_cred
            FOREIGN KEY (active_credential_id) REFERENCES public.gdpacs_api_credentials(credential_id)
            ON DELETE SET NULL NOT VALID;
    END IF;

    -- 3. GUNE Enrollment relational links
    IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public' AND tablename = 'gune_challenges')
       AND NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_gune_challenges_enrollment') THEN
        ALTER TABLE public.gune_challenges
            ADD CONSTRAINT fk_gune_challenges_enrollment
            FOREIGN KEY (enrollment_id) REFERENCES public.gune_enrollments(enrollment_id)
            ON DELETE CASCADE NOT VALID;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public' AND tablename = 'gune_capability_manifests')
       AND NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_gune_caps_node') THEN
        ALTER TABLE public.gune_capability_manifests
            ADD CONSTRAINT fk_gune_caps_node
            FOREIGN KEY (node_id) REFERENCES public.gune_enrollments(node_id)
            ON DELETE CASCADE NOT VALID;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public' AND tablename = 'gune_gip_peers')
       AND NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_gune_peers_node') THEN
        ALTER TABLE public.gune_gip_peers
            ADD CONSTRAINT fk_gune_peers_node
            FOREIGN KEY (node_id) REFERENCES public.gune_enrollments(node_id)
            ON DELETE CASCADE NOT VALID;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public' AND tablename = 'gune_serverless_jobs')
       AND NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_gune_jobs_node') THEN
        ALTER TABLE public.gune_serverless_jobs
            ADD CONSTRAINT fk_gune_jobs_node
            FOREIGN KEY (target_node_id) REFERENCES public.gune_enrollments(node_id)
            ON DELETE CASCADE NOT VALID;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public' AND tablename = 'gune_enrollment_history')
       AND NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_gune_hist_enrollment') THEN
        ALTER TABLE public.gune_enrollment_history
            ADD CONSTRAINT fk_gune_hist_enrollment
            FOREIGN KEY (enrollment_id) REFERENCES public.gune_enrollments(enrollment_id)
            ON DELETE CASCADE NOT VALID;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public' AND tablename = 'gune_identity_rotations')
       AND NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_gune_rot_enrollment') THEN
        ALTER TABLE public.gune_identity_rotations
            ADD CONSTRAINT fk_gune_rot_enrollment
            FOREIGN KEY (enrollment_id) REFERENCES public.gune_enrollments(enrollment_id)
            ON DELETE CASCADE NOT VALID;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'public' AND tablename = 'gune_enrollments')
       AND NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_gune_enroll_active_cred') THEN
        ALTER TABLE public.gune_enrollments
            ADD CONSTRAINT fk_gune_enroll_active_cred
            FOREIGN KEY (active_credential_id) REFERENCES public.gdpacs_api_credentials(credential_id)
            ON DELETE SET NULL NOT VALID;
    END IF;
END $$;
