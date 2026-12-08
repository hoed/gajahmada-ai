-- Migration 007 (PostgreSQL / Supabase ONLY): Enable Row Level Security (RLS) on all developer_*, gdpacs_*, and gune_* tables
-- Locks down PostgREST `anon` and `authenticated` public roles so ONLY backend `postgres` / `service_role` can access these tables.

DO $$
DECLARE
    tbl TEXT;
BEGIN
    FOR tbl IN
        SELECT tablename
        FROM pg_tables
        WHERE schemaname = 'public'
          AND (
              tablename LIKE 'developer_%'
              OR tablename LIKE 'gdpacs_%'
              OR tablename LIKE 'gune_%'
          )
    LOOP
        EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY;', tbl);
        EXECUTE format('ALTER TABLE public.%I FORCE ROW LEVEL SECURITY;', tbl);
        EXECUTE format('REVOKE ALL ON TABLE public.%I FROM anon, authenticated;', tbl);
    END LOOP;
END $$;
