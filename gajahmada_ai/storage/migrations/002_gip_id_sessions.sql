-- GajahMada AI Release 2.8.2 — Migration 002: GIP-ID 1.1 Persistent Sessions & Node Identity
-- Compatible with PostgreSQL / Supabase (RLS-enabled).

CREATE TABLE IF NOT EXISTS public.gip_id_nonces (
    nonce TEXT PRIMARY KEY,
    issued_at DOUBLE PRECISION NOT NULL,
    expires_at DOUBLE PRECISION NOT NULL,
    used INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS public.gip_id_sessions (
    token_hash TEXT PRIMARY KEY,
    wallet_address TEXT NOT NULL,
    chain_id INTEGER NOT NULL,
    auth_scheme TEXT NOT NULL,
    issued_at DOUBLE PRECISION NOT NULL,
    expires_at DOUBLE PRECISION NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_gip_id_sessions_wallet
    ON public.gip_id_sessions (wallet_address);

CREATE TABLE IF NOT EXISTS public.gip_id_nodes (
    node_id TEXT PRIMARY KEY,
    owner_wallet_address TEXT NOT NULL,
    node_public_key TEXT NOT NULL,
    network_id TEXT NOT NULL,
    node_role TEXT NOT NULL,
    authorization_status TEXT NOT NULL DEFAULT 'ACTIVE',
    provisioning_policy TEXT NOT NULL DEFAULT 'HYBRID',
    require_owner_approval INTEGER NOT NULL DEFAULT 1,
    multisig_signers_json TEXT NOT NULL DEFAULT '[]',
    multisig_threshold INTEGER NOT NULL DEFAULT 1,
    registered_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_gip_id_nodes_owner
    ON public.gip_id_nodes (owner_wallet_address);

ALTER TABLE public.gip_id_nonces ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.gip_id_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.gip_id_nodes ENABLE ROW LEVEL SECURITY;
