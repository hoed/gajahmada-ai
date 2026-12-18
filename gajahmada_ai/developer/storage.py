"""
Persistent storage for GajahMada AI Developer Portal, API Gateway, Usage Metering & Billing.

Reuses `GUNEPersistentStore` (shared PostgreSQL pooled connection on Vercel/production or
transactional SQLite WAL locally, honoring `GAJAHMADA_REQUIRE_DURABLE_STORAGE=1`) and applies
Migration `006_developer_portal_monetization.sql` idempotently.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from typing import Any, Dict, Iterator, List, Optional

from gajahmada_ai.enrollment.storage import GUNEPersistentStore, utc_now_iso


def _load_default_plans_config() -> List[Dict[str, Any]]:
    """
    Load initial configurable pricing plans from optional `GAJAHMADA_PRICING_PLANS_JSON` env var,
    falling back to neutral starter defaults that administrators can modify at runtime via DB/Admin API.
    """
    env_json = os.environ.get("GAJAHMADA_PRICING_PLANS_JSON", "").strip()
    if env_json:
        try:
            parsed = json.loads(env_json)
            if isinstance(parsed, list) and parsed:
                return parsed
        except Exception:
            pass

    currency = os.environ.get("GAJAHMADA_BILLING_CURRENCY", "IDR").strip().upper() or "IDR"
    return [
        {
            "plan_code": "FREE",
            "name": "Free Trial",
            "description": "Kuota percobaan untuk evaluasi GNNM BumbleCore API.",
            "price_minor": int(os.environ.get("GAJAHMADA_PLAN_FREE_PRICE", "0")),
            "currency": currency,
            "billing_cycle_days": 30,
            "monthly_token_quota": int(os.environ.get("GAJAHMADA_PLAN_FREE_TOKENS", "50000")),
            "monthly_request_quota": int(os.environ.get("GAJAHMADA_PLAN_FREE_REQUESTS", "200")),
            "rpm_limit": int(os.environ.get("GAJAHMADA_PLAN_FREE_RPM", "10")),
            "max_api_keys": 2,
            "allowed_models": ["gnnm-bumblecore-300m", "gnnm-bumblecore-12m", "gnnm-bumblecore-20m"],
            "payg_enabled": True,
            "payg_input_per_1k_minor": int(os.environ.get("GAJAHMADA_PAYG_INPUT_1K", "15")),
            "payg_output_per_1k_minor": int(os.environ.get("GAJAHMADA_PAYG_OUTPUT_1K", "30")),
            "status": "ACTIVE",
            "sort_order": 1,
        },
        {
            "plan_code": "DEVELOPER",
            "name": "Developer",
            "description": "Paket bulanan untuk integrasi aplikasi & pengembangan API BumbleCore.",
            "price_minor": int(os.environ.get("GAJAHMADA_PLAN_DEV_PRICE", "149000")),
            "currency": currency,
            "billing_cycle_days": 30,
            "monthly_token_quota": int(os.environ.get("GAJAHMADA_PLAN_DEV_TOKENS", "1000000")),
            "monthly_request_quota": int(os.environ.get("GAJAHMADA_PLAN_DEV_REQUESTS", "5000")),
            "rpm_limit": int(os.environ.get("GAJAHMADA_PLAN_DEV_RPM", "30")),
            "max_api_keys": 5,
            "allowed_models": ["gnnm-bumblecore-300m", "gnnm-bumblecore-12m", "gnnm-bumblecore-20m"],
            "payg_enabled": True,
            "payg_input_per_1k_minor": int(os.environ.get("GAJAHMADA_PAYG_INPUT_1K", "15")),
            "payg_output_per_1k_minor": int(os.environ.get("GAJAHMADA_PAYG_OUTPUT_1K", "30")),
            "status": "ACTIVE",
            "sort_order": 2,
        },
        {
            "plan_code": "PRO",
            "name": "Pro",
            "description": "Kuota produksi lebih besar, rate limit lebih tinggi, dan monitoring lengkap.",
            "price_minor": int(os.environ.get("GAJAHMADA_PLAN_PRO_PRICE", "499000")),
            "currency": currency,
            "billing_cycle_days": 30,
            "monthly_token_quota": int(os.environ.get("GAJAHMADA_PLAN_PRO_TOKENS", "5000000")),
            "monthly_request_quota": int(os.environ.get("GAJAHMADA_PLAN_PRO_REQUESTS", "25000")),
            "rpm_limit": int(os.environ.get("GAJAHMADA_PLAN_PRO_RPM", "60")),
            "max_api_keys": 15,
            "allowed_models": ["gnnm-bumblecore-300m", "gnnm-bumblecore-12m", "gnnm-bumblecore-20m"],
            "payg_enabled": True,
            "payg_input_per_1k_minor": int(os.environ.get("GAJAHMADA_PAYG_INPUT_1K", "12")),
            "payg_output_per_1k_minor": int(os.environ.get("GAJAHMADA_PAYG_OUTPUT_1K", "24")),
            "status": "ACTIVE",
            "sort_order": 3,
        },
        {
            "plan_code": "BUSINESS",
            "name": "Business",
            "description": "Kuota bisnis fleksibel untuk tim dan multi-aplikasi dengan kontrol penggunaan.",
            "price_minor": int(os.environ.get("GAJAHMADA_PLAN_BIZ_PRICE", "1499000")),
            "currency": currency,
            "billing_cycle_days": 30,
            "monthly_token_quota": int(os.environ.get("GAJAHMADA_PLAN_BIZ_TOKENS", "20000000")),
            "monthly_request_quota": int(os.environ.get("GAJAHMADA_PLAN_BIZ_REQUESTS", "100000")),
            "rpm_limit": int(os.environ.get("GAJAHMADA_PLAN_BIZ_RPM", "120")),
            "max_api_keys": 50,
            "allowed_models": ["gnnm-bumblecore-300m", "gnnm-bumblecore-12m", "gnnm-bumblecore-20m"],
            "payg_enabled": True,
            "payg_input_per_1k_minor": int(os.environ.get("GAJAHMADA_PAYG_INPUT_1K", "10")),
            "payg_output_per_1k_minor": int(os.environ.get("GAJAHMADA_PAYG_OUTPUT_1K", "20")),
            "status": "ACTIVE",
            "sort_order": 4,
        },
        {
            "plan_code": "ENTERPRISE",
            "name": "Enterprise",
            "description": "Kuota kustom, tarif kustom, dan opsi deployment terdedikasi sesuai kontrak.",
            "price_minor": int(os.environ.get("GAJAHMADA_PLAN_ENT_PRICE", "0")),
            "currency": currency,
            "billing_cycle_days": 30,
            "monthly_token_quota": int(os.environ.get("GAJAHMADA_PLAN_ENT_TOKENS", "100000000")),
            "monthly_request_quota": int(os.environ.get("GAJAHMADA_PLAN_ENT_REQUESTS", "500000")),
            "rpm_limit": int(os.environ.get("GAJAHMADA_PLAN_ENT_RPM", "300")),
            "max_api_keys": 200,
            "allowed_models": ["gnnm-bumblecore-300m", "gnnm-bumblecore-12m", "gnnm-bumblecore-20m"],
            "payg_enabled": True,
            "payg_input_per_1k_minor": int(os.environ.get("GAJAHMADA_PAYG_INPUT_1K", "8")),
            "payg_output_per_1k_minor": int(os.environ.get("GAJAHMADA_PAYG_OUTPUT_1K", "16")),
            "status": "ACTIVE",
            "sort_order": 5,
            "metadata": {"custom_pricing": True, "dedicated_deployment_option": True},
        },
    ]


class DeveloperStorage:
    """Shared transactional persistence layer for Developer Portal & Monetization."""

    def __init__(
        self,
        *,
        shared_store: Optional[GUNEPersistentStore] = None,
        db_path: str = "./knowledge_store/gdpacs.db",
        db_url: Optional[str] = None,
        require_durable: Optional[bool] = None,
    ):
        self._store = shared_store or GUNEPersistentStore(
            db_path=db_path,
            db_url=db_url,
            require_durable=require_durable,
        )
        self.apply_migrations()
        self.seed_defaults()

    @property
    def backend_type(self) -> str:
        return self._store.backend_type

    @property
    def db_path(self) -> str:
        return self._store.db_path

    @contextmanager
    def transaction(self) -> Iterator[Any]:
        with self._store.transaction() as conn:
            yield conn

    @contextmanager
    def read_conn(self) -> Iterator[Any]:
        with self._store.read_conn() as conn:
            yield conn

    def _migration_sql_path(self, filename: str) -> str:
        return os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "storage",
            "migrations",
            filename,
        )

    def apply_migrations(self) -> None:
        if self.backend_type == "postgresql_pooled":
            try:
                with self.transaction() as conn:
                    row = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM developer_schema_migrations "
                        "WHERE version IN ('006', '010', '011', '012', '013')"
                    ).fetchone()
                    if row is not None:
                        cnt = int(row["cnt"] if isinstance(row, dict) else row[0])
                        if cnt >= 5:
                            return
            except Exception:
                pass
        migrations = (
            "006_developer_portal_monetization.sql",
            "010_hf_global_model_intelligence.sql",
            "012_developer_midtrans_topups.sql",
            "013_midtrans_admin_settings.sql",
        )
        with self.transaction() as conn:
            for mig_name in migrations:
                sql_path = self._migration_sql_path(mig_name)
                if not os.path.isfile(sql_path):
                    continue
                with open(sql_path, "r", encoding="utf-8") as fh:
                    ddl = fh.read()
                if self.backend_type == "postgresql_pooled":
                    for stmt in (s.strip() for s in ddl.split(";") if s.strip()):
                        conn.execute(stmt)
                else:
                    conn.executescript(ddl)
            # Migration 011 (idempotent): per-key allowed_models_json column on developer_api_keys
            if self.backend_type == "postgresql_pooled":
                conn.execute("ALTER TABLE developer_api_keys ADD COLUMN IF NOT EXISTS allowed_models_json TEXT")
            else:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(developer_api_keys)").fetchall()}
                if "allowed_models_json" not in cols:
                    conn.execute("ALTER TABLE developer_api_keys ADD COLUMN allowed_models_json TEXT")
            if self.backend_type == "postgresql_pooled":
                # Always enforce Row Level Security & relational FKs on PostgreSQL/Supabase tables
                for pg_mig in ("007_supabase_enable_rls.sql", "008_supabase_foreign_keys.sql"):
                    mig_path = self._migration_sql_path(pg_mig)
                    if os.path.isfile(mig_path):
                        with open(mig_path, "r", encoding="utf-8") as rfh:
                            conn.execute(rfh.read())
                for hf_tbl in (
                    "hf_model_registry",
                    "hf_model_snapshots",
                    "hf_deployment_registry",
                    "hf_endpoint_health",
                    "hf_sync_history",
                ):
                    try:
                        conn.execute(f"ALTER TABLE public.{hf_tbl} ENABLE ROW LEVEL SECURITY")
                        conn.execute(f"ALTER TABLE public.{hf_tbl} FORCE ROW LEVEL SECURITY")
                        conn.execute(f"REVOKE ALL ON TABLE public.{hf_tbl} FROM anon, authenticated")
                    except Exception:
                        pass
            now = utc_now_iso()
            for ver, desc in (
                ("006", "GajahMada Developer Portal, API Gateway, Metering & Monetization"),
                ("010", "Hugging Face Global Model Intelligence & Independent Deployments"),
                ("011", "Per-Key Model Permissions (allowed_models_json)"),
                ("012", "Midtrans wallet top-ups and FREE PAYG balance"),
                ("013", "Admin-managed Midtrans mode, enablement, and top-up limits"),
            ):
                existing = conn.execute(
                    "SELECT version FROM developer_schema_migrations WHERE version = ?",
                    (ver,),
                ).fetchone()
                if not existing:
                    if ver == "012":
                        developer_plan = conn.execute(
                            """
                            SELECT payg_input_per_1k_minor, payg_output_per_1k_minor
                            FROM developer_pricing_plans WHERE plan_code = 'DEVELOPER'
                            """
                        ).fetchone()
                        input_rate = int(
                            developer_plan["payg_input_per_1k_minor"]
                            if developer_plan and developer_plan["payg_input_per_1k_minor"] > 0
                            else os.environ.get("GAJAHMADA_PAYG_INPUT_1K", "15")
                        )
                        output_rate = int(
                            developer_plan["payg_output_per_1k_minor"]
                            if developer_plan and developer_plan["payg_output_per_1k_minor"] > 0
                            else os.environ.get("GAJAHMADA_PAYG_OUTPUT_1K", "30")
                        )
                        conn.execute(
                            """
                            UPDATE developer_pricing_plans
                            SET payg_enabled = 1,
                                payg_input_per_1k_minor = CASE
                                    WHEN payg_input_per_1k_minor <= 0 THEN ?
                                    ELSE payg_input_per_1k_minor
                                END,
                                payg_output_per_1k_minor = CASE
                                    WHEN payg_output_per_1k_minor <= 0 THEN ?
                                    ELSE payg_output_per_1k_minor
                                END
                            WHERE plan_code = 'FREE'
                            """,
                            (input_rate, output_rate),
                        )
                    conn.execute(
                        "INSERT INTO developer_schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                        (ver, desc, now),
                    )

    def rollback_migration_006(self) -> None:
        """Execute safe rollback SQL for Migration 006 (drops only developer_* tables)."""
        sql_path = self._migration_sql_path("006_developer_portal_monetization_rollback.sql")
        with open(sql_path, "r", encoding="utf-8") as fh:
            ddl = fh.read()
        with self.transaction() as conn:
            if self.backend_type == "postgresql_pooled":
                for stmt in (s.strip() for s in ddl.split(";") if s.strip()):
                    conn.execute(stmt)
            else:
                conn.executescript(ddl)

    def seed_defaults(self) -> None:
        """Seed initial model catalog and configurable plans only if absent (never overwrites admin edits)."""
        if self.backend_type == "postgresql_pooled":
            try:
                with self.transaction() as conn:
                    row = conn.execute(
                        "SELECT "
                        "(SELECT COUNT(*) FROM developer_catalog_models WHERE model_id = 'gnnm-opticore-1b') AS m, "
                        "(SELECT COUNT(*) FROM developer_pricing_plans) AS p"
                    ).fetchone()
                    if row is not None:
                        m_cnt = int(row["m"] if isinstance(row, dict) else row[0])
                        p_cnt = int(row["p"] if isinstance(row, dict) else row[1])
                        if m_cnt >= 1 and p_cnt >= 5:
                            return
            except Exception:
                pass
        now = utc_now_iso()
        currency = os.environ.get("GAJAHMADA_BILLING_CURRENCY", "IDR").strip().upper() or "IDR"
        with self.transaction() as conn:
            existing_model = conn.execute(
                "SELECT model_id FROM developer_catalog_models WHERE model_id = ?",
                ("gnnm-bumblecore-300m",),
            ).fetchone()
            if not existing_model:
                conn.execute(
                    """
                    INSERT INTO developer_catalog_models (
                        model_id, display_name, family, canonical_name, hf_repo,
                        context_length, max_output_tokens, supports_streaming,
                        input_modalities_json, output_modalities_json, status,
                        input_price_per_1k_minor, output_price_per_1k_minor, currency,
                        min_plan_tier, documentation_url, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "gnnm-bumblecore-300m",
                        "GNNM BumbleCore 300M",
                        "BUMBLECORE",
                        "GNNM-BumbleCore-300M",
                        os.environ.get("GAJAHMADA_HF_MODEL_REPO", "Hoedhud/GNNM_bumblecore_300m"),
                        2048,
                        1024,
                        1,
                        json.dumps(["text"]),
                        json.dumps(["text"]),
                        "ACTIVE",
                        int(os.environ.get("GAJAHMADA_MODEL_BC300M_INPUT_1K", "15")),
                        int(os.environ.get("GAJAHMADA_MODEL_BC300M_OUTPUT_1K", "30")),
                        currency,
                        "FREE",
                        "/documentation",
                        json.dumps({
                            "architecture": "Custom GNNM Decoder-Only Transformer (GQA 4:1, SwiGLU, RoPE)",
                            "parameters": 303350784,
                            "tokenizer": "GNNMBPETokenizer (32K Byte-Level BPE)",
                        }),
                        now,
                        now,
                    ),
                )

            existing_model_20m = conn.execute(
                "SELECT model_id FROM developer_catalog_models WHERE model_id = ?",
                ("gnnm-bumblecore-20m",),
            ).fetchone()
            if not existing_model_20m:
                conn.execute(
                    """
                    INSERT INTO developer_catalog_models (
                        model_id, display_name, family, canonical_name, hf_repo,
                        context_length, max_output_tokens, supports_streaming,
                        input_modalities_json, output_modalities_json, status,
                        input_price_per_1k_minor, output_price_per_1k_minor, currency,
                        min_plan_tier, documentation_url, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "gnnm-bumblecore-20m",
                        "GNNM BumbleCore 20M (Tiny-01-GK-v1.0)",
                        "BUMBLECORE",
                        "GNNM-Tiny-01-GK-v1.0-20M",
                        os.environ.get("GAJAHMADA_HF_MODEL_REPO_20M", "Hoedhud/GNNM_tiny_01"),
                        256,
                        256,
                        1,
                        json.dumps(["text"]),
                        json.dumps(["text"]),
                        "ACTIVE",
                        int(os.environ.get("GAJAHMADA_MODEL_BC20M_INPUT_1K", "2")),
                        int(os.environ.get("GAJAHMADA_MODEL_BC20M_OUTPUT_1K", "5")),
                        currency,
                        "FREE",
                        "/documentation",
                        json.dumps({
                            "architecture": "Custom GNNM Decoder-Only Transformer (MHA, SwiGLU, RoPE, RMSNorm)",
                            "parameters": 984192,
                            "training_tokens": 20138391,
                            "tokenizer": "GNNMBPETokenizer (1024 BPE)",
                            "release_version": "GNNM-Tiny-01-GK-v1.0-20M",
                        }),
                        now,
                        now,
                    ),
                )

            existing_model_opticore_1b = conn.execute(
                "SELECT model_id FROM developer_catalog_models WHERE model_id = ?",
                ("gnnm-opticore-1b",),
            ).fetchone()
            if not existing_model_opticore_1b:
                conn.execute(
                    """
                    INSERT INTO developer_catalog_models (
                        model_id, display_name, family, canonical_name, hf_repo,
                        context_length, max_output_tokens, supports_streaming,
                        input_modalities_json, output_modalities_json, status,
                        input_price_per_1k_minor, output_price_per_1k_minor, currency,
                        min_plan_tier, documentation_url, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "gnnm-opticore-1b",
                        "GNNM OptiCore 1B (Rust Engine)",
                        "OPTICORE",
                        "GNNM-OptiCore-1B",
                        os.environ.get("GAJAHMADA_HF_MODEL_REPO_OPTICORE_1B", "Hoedhud/GNNM_opticore_1b"),
                        4096,
                        2048,
                        1,
                        json.dumps(["text"]),
                        json.dumps(["text"]),
                        "ACTIVE",
                        int(os.environ.get("GAJAHMADA_MODEL_OPTICORE1B_INPUT_1K", "25")),
                        int(os.environ.get("GAJAHMADA_MODEL_OPTICORE1B_OUTPUT_1K", "50")),
                        currency,
                        "FREE",
                        "/documentation",
                        json.dumps({
                            "architecture": "Custom GNNM Decoder-Only Transformer (GQA 4:1, SwiGLU, RoPE, RMSNorm)",
                            "parameters": 1057581056,
                            "tokenizer": "GNNMBPETokenizer (32K Byte-Level BPE)",
                            "runtime": "opticore-rust-engine (candle + safetensors)",
                            "adapted_from": "GNNM-BumbleCore-300M",
                        }),
                        now,
                        now,
                    ),
                )

            for plan in _load_default_plans_config():
                code = str(plan["plan_code"]).strip().upper()
                exists = conn.execute(
                    "SELECT plan_code, allowed_models_json FROM developer_pricing_plans WHERE plan_code = ?",
                    (code,),
                ).fetchone()
                if not exists:
                    conn.execute(
                        """
                        INSERT INTO developer_pricing_plans (
                            plan_code, name, description, price_minor, currency,
                            billing_cycle_days, monthly_token_quota, monthly_request_quota,
                            rpm_limit, max_api_keys, allowed_models_json,
                            payg_enabled, payg_input_per_1k_minor, payg_output_per_1k_minor,
                            status, sort_order, metadata_json, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            code,
                            str(plan["name"]),
                            str(plan.get("description") or ""),
                            int(plan.get("price_minor") or 0),
                            str(plan.get("currency") or currency),
                            int(plan.get("billing_cycle_days") or 30),
                            int(plan.get("monthly_token_quota") or 0),
                            int(plan.get("monthly_request_quota") or 0),
                            int(plan.get("rpm_limit") or 10),
                            int(plan.get("max_api_keys") or 3),
                            json.dumps(list(plan.get("allowed_models") or ["gnnm-bumblecore-300m"])),
                            1 if plan.get("payg_enabled") else 0,
                            int(plan.get("payg_input_per_1k_minor") or 0),
                            int(plan.get("payg_output_per_1k_minor") or 0),
                            str(plan.get("status") or "ACTIVE"),
                            int(plan.get("sort_order") or 0),
                            json.dumps(dict(plan.get("metadata") or {})),
                            now,
                            now,
                        ),
                    )
                else:
                    # Only upgrade unmodified prior default allowed_models lists to include gnnm-bumblecore-20m
                    try:
                        cur_allowed = json.loads(dict(exists).get("allowed_models_json") or "[]")
                    except Exception:
                        cur_allowed = []
                    if cur_allowed in (
                        ["gnnm-bumblecore-300m"],
                        ["gnnm-bumblecore-300m", "gnnm-bumblecore-12m"],
                    ):
                        upgraded = list(cur_allowed) + ["gnnm-bumblecore-20m"]
                        conn.execute(
                            "UPDATE developer_pricing_plans SET allowed_models_json = ?, updated_at = ? WHERE plan_code = ?",
                            (json.dumps(upgraded), now, code),
                        )

            # Seed independent deployment records for 12M, 20M, and 300M if absent (never overwrites admin edits)
            seed_deployments = [
                (
                    "dep_bc_12m",
                    "gnnm-bumblecore-12m",
                    "Hoedhud/GNNM_bumblecore_12m",
                    "gajahmada_hosted_api",
                    os.environ.get("GAJAHMADA_INFERENCE_URL_12M", "").strip()
                    or os.environ.get("GAJAHMADA_INFERENCE_URL", "").strip()
                    or None,
                    "GAJAHMADA_INFERENCE_KEY_12M",
                    os.environ.get("GAJAHMADA_INFERENCE_MODEL_12M", "").strip() or None,
                ),
                (
                    "dep_bc_20m",
                    "gnnm-bumblecore-20m",
                    "Hoedhud/GNNM_tiny_01",
                    "gajahmada_hosted_api",
                    os.environ.get("GAJAHMADA_INFERENCE_URL_20M", "").strip() or None,
                    "GAJAHMADA_INFERENCE_KEY_20M",
                    os.environ.get("GAJAHMADA_INFERENCE_MODEL_20M", "").strip() or None,
                ),
                (
                    "dep_bc_300m",
                    "gnnm-bumblecore-300m",
                    "Hoedhud/GNNM_bumblecore_300m",
                    "gajahmada_hosted_api",
                    os.environ.get("GAJAHMADA_INFERENCE_URL_300M", "").strip() or None,
                    "GAJAHMADA_INFERENCE_KEY_300M",
                    os.environ.get("GAJAHMADA_INFERENCE_MODEL_300M", "GNNM-BumbleCore-300M").strip() or None,
                ),
                (
                    "dep_opticore_1b",
                    "gnnm-opticore-1b",
                    "Hoedhud/GNNM_opticore_1b",
                    "gajahmada_hosted_api",
                    os.environ.get("GAJAHMADA_INFERENCE_URL_OPTICORE_1B", "").strip() or None,
                    "GAJAHMADA_INFERENCE_KEY_OPTICORE_1B",
                    os.environ.get("GAJAHMADA_INFERENCE_MODEL_OPTICORE_1B", "GNNM-OptiCore-1B").strip() or None,
                ),
            ]
            for dep_id, mid, repo_id, prov, ep_url, cred_key, r_mid in seed_deployments:
                dep_exists = conn.execute(
                    "SELECT model_id FROM hf_deployment_registry WHERE model_id = ?",
                    (mid,),
                ).fetchone()
                if not dep_exists:
                    conn.execute(
                        """
                        INSERT INTO hf_deployment_registry (
                            deployment_id, model_id, repo_id, provider, endpoint_url,
                            credential_env_key, remote_model_id, is_enabled, status,
                            timeout_sec, metadata_json, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            dep_id,
                            mid,
                            repo_id,
                            prov,
                            ep_url,
                            cred_key,
                            r_mid,
                            1,
                            "CONFIGURED" if ep_url else "UNCONFIGURED",
                            60.0,
                            json.dumps({"seeded": True}),
                            now,
                            now,
                        ),
                    )

    def storage_info(self) -> Dict[str, Any]:
        return {
            "backend_type": self.backend_type,
            "durable_enforced": bool(self._store.require_durable),
            "is_vercel": bool(self._store.is_vercel),
        }
