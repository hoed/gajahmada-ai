-- Rollback for Migration 006: GajahMada AI Unified Developer Portal & Monetization
-- Drops ONLY Migration 006 developer_* tables without touching any existing GajahMada / GDPACS / GUNE tables.

DROP TABLE IF EXISTS developer_admin_audit_logs;
DROP TABLE IF EXISTS developer_request_logs;
DROP TABLE IF EXISTS developer_payment_events;
DROP TABLE IF EXISTS developer_billing_transactions;
DROP TABLE IF EXISTS developer_invoices;
DROP TABLE IF EXISTS developer_usage_records;
DROP TABLE IF EXISTS developer_subscriptions;
DROP TABLE IF EXISTS developer_pricing_plans;
DROP TABLE IF EXISTS developer_catalog_models;
DROP TABLE IF EXISTS developer_api_key_scopes;
DROP TABLE IF EXISTS developer_api_keys;
DROP TABLE IF EXISTS developer_sessions;
DROP TABLE IF EXISTS developer_accounts;
DELETE FROM developer_schema_migrations WHERE version = '006';
