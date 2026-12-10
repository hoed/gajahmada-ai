-- One-off cleanup: remove test artifacts left in the Supabase registry by the
-- pre-fix test suite (tests wrote to this database because .env DATABASE_URL
-- overrode each test's tmp_path).
--
-- Root cause is fixed in commit that adds GAJAHMADA_DISABLE_DOTENV + test isolation,
-- so this cleanup only needs to run once.
--
-- Verified targets (all from test runs on 2026-12-07 and 2026-12-09):
--   * gune_enrollments: 10 rows, every one a fixed test deployment id, none ACTIVE
--     (dpl_vercel_fork_v1, dep-a1, dep-infer-node, dep-concurrent-0..5, dpl-unified-01)
--   * gune_challenges: 10 rows, all linked to those enrollments
--   * gune_enrollment_history: 11 rows, all linked to those enrollments
--   * runtime_control_audit: 19 rows, reason 'matrix init' / 'test awi off' /
--     'both off' / 'test uuaae off' / 'restore default' / 'verify cross-instance persistence'
--
-- NOT touched by this script (genuine data): developer_accounts,
-- developer_sessions, developer_request_logs, developer_usage_records,
-- developer_api_keys, developer_admin_audit_logs, knowledge_records, ledger_blocks.
--
-- Backup of every row this script deletes:
--   /tmp/gajahmada-supabase-backup-20261210.json
--
-- Run with:  psql "$DATABASE_URL" -f scripts/cleanup_test_data_20261210.sql

BEGIN;

CREATE TEMP TABLE _test_enrollment_ids ON COMMIT DROP AS
SELECT enrollment_id
FROM gune_enrollments
WHERE deployment_id IN (
    'dpl_vercel_fork_v1',
    'dep-a1',
    'dep-infer-node',
    'dep-concurrent-0',
    'dep-concurrent-1',
    'dep-concurrent-2',
    'dep-concurrent-3',
    'dep-concurrent-4',
    'dep-concurrent-5',
    'dpl-unified-01'
);

-- Safety: refuse to continue if any targeted enrollment is not a leftover challenge.
DO $$
DECLARE live_count int;
BEGIN
    SELECT COUNT(*) INTO live_count
    FROM gune_enrollments
    WHERE enrollment_id IN (SELECT enrollment_id FROM _test_enrollment_ids)
      AND state = 'ACTIVE';
    IF live_count > 0 THEN
        RAISE EXCEPTION 'Aborting: % targeted enrollment(s) are ACTIVE.', live_count;
    END IF;
END $$;

DELETE FROM gune_enrollment_history WHERE enrollment_id IN (SELECT enrollment_id FROM _test_enrollment_ids);
DELETE FROM gune_challenges       WHERE enrollment_id IN (SELECT enrollment_id FROM _test_enrollment_ids);
DELETE FROM gune_enrollments      WHERE enrollment_id IN (SELECT enrollment_id FROM _test_enrollment_ids);

DELETE FROM runtime_control_audit
WHERE actor_id IN ('admin:2b0207c3', 'system:supabase-verify');

-- Restore the seeded default state (version 1, both flags enabled).
UPDATE runtime_feature_controls
SET version = 1,
    enabled = 1,
    updated_by = 'system:default',
    reason = 'initial default'
WHERE version > 1;

COMMIT;

-- Verification:
--   SELECT count(*) FROM gune_enrollments;          -- expect 0
--   SELECT count(*) FROM runtime_control_audit;     -- expect 0
--   SELECT control_key, enabled, version FROM runtime_feature_controls;  -- expect (1, 1) for both
