"""
Configurable Pricing Plans, Subscription Management, Double-Entry Idempotent Billing Ledger & Invoices.

- Pricing is NEVER hardcoded in billing calculations; all rates are read from `developer_pricing_plans`
  and `developer_catalog_models` in the persistent database and editable by administrators.
- Strict idempotency (`idempotency_key UNIQUE`) prevents double charging.
- Every balance mutation produces an auditable `developer_billing_transactions` record.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
import uuid
from typing import Any, Dict, List, Optional

from gajahmada_ai.developer.storage import DeveloperStorage
from gajahmada_ai.enrollment.storage import utc_now_iso


class BillingError(RuntimeError):
    def __init__(self, message: str, *, code: str = "BILLING_ERROR", status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class DeveloperBillingService:
    """Manages configurable plans, subscriptions, balance ledger, invoices, and admin adjustments."""

    def __init__(self, storage: DeveloperStorage):
        self.storage = storage

    @staticmethod
    def _format_plan(row: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "plan_code": row["plan_code"],
            "name": row["name"],
            "description": row.get("description") or "",
            "price_minor": int(row["price_minor"]),
            "currency": row["currency"],
            "billing_cycle_days": int(row["billing_cycle_days"]),
            "monthly_token_quota": int(row["monthly_token_quota"]),
            "monthly_request_quota": int(row["monthly_request_quota"]),
            "rpm_limit": int(row["rpm_limit"]),
            "max_api_keys": int(row["max_api_keys"]),
            "allowed_models": json.loads(row.get("allowed_models_json") or '["gnnm-bumblecore-300m"]'),
            "payg_enabled": bool(row.get("payg_enabled")),
            "payg_input_per_1k_minor": int(row.get("payg_input_per_1k_minor") or 0),
            "payg_output_per_1k_minor": int(row.get("payg_output_per_1k_minor") or 0),
            "status": row["status"],
            "sort_order": int(row.get("sort_order") or 0),
            "metadata": json.loads(row.get("metadata_json") or "{}"),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_plans(self, *, include_inactive: bool = False) -> List[Dict[str, Any]]:
        with self.storage.read_conn() as conn:
            if include_inactive:
                rows = conn.execute(
                    "SELECT * FROM developer_pricing_plans ORDER BY sort_order ASC, plan_code ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM developer_pricing_plans WHERE status = 'ACTIVE' ORDER BY sort_order ASC, plan_code ASC"
                ).fetchall()
            return [self._format_plan(dict(r)) for r in rows]

    def get_plan(self, plan_code: str) -> Optional[Dict[str, Any]]:
        code = (plan_code or "").strip().upper()
        with self.storage.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM developer_pricing_plans WHERE plan_code = ?",
                (code,),
            ).fetchone()
            return self._format_plan(dict(row)) if row else None

    def upsert_plan(
        self,
        payload: Dict[str, Any],
        *,
        actor_id: str,
        actor_role: str = "admin",
    ) -> Dict[str, Any]:
        code = str(payload.get("plan_code") or "").strip().upper()
        if not code or len(code) > 32:
            raise BillingError("plan_code wajib diisi (maks 32 karakter).", code="INVALID_PLAN_CODE", status_code=400)
        now = utc_now_iso()
        with self.storage.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM developer_pricing_plans WHERE plan_code = ?",
                (code,),
            ).fetchone()
            if existing:
                old = dict(existing)
                conn.execute(
                    """
                    UPDATE developer_pricing_plans
                    SET name = ?, description = ?, price_minor = ?, currency = ?,
                        billing_cycle_days = ?, monthly_token_quota = ?, monthly_request_quota = ?,
                        rpm_limit = ?, max_api_keys = ?, allowed_models_json = ?,
                        payg_enabled = ?, payg_input_per_1k_minor = ?, payg_output_per_1k_minor = ?,
                        status = ?, sort_order = ?, metadata_json = ?, updated_at = ?
                    WHERE plan_code = ?
                    """,
                    (
                        str(payload.get("name") or old["name"]),
                        str(payload.get("description", old["description"])),
                        int(payload.get("price_minor", old["price_minor"])),
                        str(payload.get("currency") or old["currency"]).upper(),
                        max(1, int(payload.get("billing_cycle_days", old["billing_cycle_days"]))),
                        max(0, int(payload.get("monthly_token_quota", old["monthly_token_quota"]))),
                        max(0, int(payload.get("monthly_request_quota", old["monthly_request_quota"]))),
                        max(1, int(payload.get("rpm_limit", old["rpm_limit"]))),
                        max(1, int(payload.get("max_api_keys", old["max_api_keys"]))),
                        json.dumps(
                            list(payload["allowed_models"])
                            if "allowed_models" in payload and payload["allowed_models"] is not None
                            else json.loads(old["allowed_models_json"])
                        ),
                        1 if payload.get("payg_enabled", bool(old["payg_enabled"])) else 0,
                        max(0, int(payload.get("payg_input_per_1k_minor", old["payg_input_per_1k_minor"]))),
                        max(0, int(payload.get("payg_output_per_1k_minor", old["payg_output_per_1k_minor"]))),
                        str(payload.get("status") or old["status"]).upper(),
                        int(payload.get("sort_order", old["sort_order"])),
                        json.dumps(
                            dict(payload["metadata"])
                            if "metadata" in payload and payload["metadata"] is not None
                            else json.loads(old.get("metadata_json") or "{}")
                        ),
                        now,
                        code,
                    ),
                )
            else:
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
                        str(payload.get("name") or code),
                        str(payload.get("description") or ""),
                        max(0, int(payload.get("price_minor") or 0)),
                        str(payload.get("currency") or "IDR").upper(),
                        max(1, int(payload.get("billing_cycle_days") or 30)),
                        max(0, int(payload.get("monthly_token_quota") or 0)),
                        max(0, int(payload.get("monthly_request_quota") or 0)),
                        max(1, int(payload.get("rpm_limit") or 10)),
                        max(1, int(payload.get("max_api_keys") or 3)),
                        json.dumps(list(payload.get("allowed_models") or ["gnnm-bumblecore-300m"])),
                        1 if payload.get("payg_enabled") else 0,
                        max(0, int(payload.get("payg_input_per_1k_minor") or 0)),
                        max(0, int(payload.get("payg_output_per_1k_minor") or 0)),
                        str(payload.get("status") or "ACTIVE").upper(),
                        int(payload.get("sort_order") or 10),
                        json.dumps(dict(payload.get("metadata") or {})),
                        now,
                        now,
                    ),
                )
            conn.execute(
                """
                INSERT INTO developer_admin_audit_logs (
                    audit_id, actor_id, actor_role, action, target_type, target_id, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"aud_{uuid.uuid4().hex[:16]}",
                    actor_id,
                    actor_role,
                    "plan.upsert",
                    "pricing_plan",
                    code,
                    json.dumps(payload),
                    now,
                ),
            )
        return self.get_plan(code) or {}

    def get_active_subscription(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self.storage.read_conn() as conn:
            row = conn.execute(
                """
                SELECT s.*, p.name AS plan_name, p.price_minor, p.currency,
                       p.monthly_token_quota, p.monthly_request_quota, p.rpm_limit,
                       p.max_api_keys, p.allowed_models_json, p.payg_enabled,
                       p.payg_input_per_1k_minor, p.payg_output_per_1k_minor,
                       p.billing_cycle_days
                FROM developer_subscriptions s
                JOIN developer_pricing_plans p ON p.plan_code = s.plan_code
                WHERE s.user_id = ? AND s.status IN ('ACTIVE', 'TRIAL')
                ORDER BY s.created_at DESC LIMIT 1
                """,
                (user_id,),
            ).fetchone()
            if not row:
                return None
            r = dict(row)
            eff_tokens = int(r["custom_token_quota"]) if r.get("custom_token_quota") is not None else int(r["monthly_token_quota"])
            eff_reqs = int(r["custom_request_quota"]) if r.get("custom_request_quota") is not None else int(r["monthly_request_quota"])
            eff_rpm = int(r["custom_rpm_limit"]) if r.get("custom_rpm_limit") is not None else int(r["rpm_limit"])
            used_tokens = int(r["period_tokens_used"] or 0)
            used_reqs = int(r["period_requests_used"] or 0)
            return {
                "subscription_id": r["subscription_id"],
                "user_id": r["user_id"],
                "plan_code": r["plan_code"],
                "plan_name": r["plan_name"],
                "status": r["status"],
                "price_minor": int(r["price_minor"]),
                "currency": r["currency"],
                "current_period_start": r["current_period_start"],
                "current_period_end": r["current_period_end"],
                "monthly_token_quota": eff_tokens,
                "monthly_request_quota": eff_reqs,
                "period_tokens_used": used_tokens,
                "period_requests_used": used_reqs,
                "remaining_tokens": max(0, eff_tokens - used_tokens),
                "remaining_requests": max(0, eff_reqs - used_reqs),
                "rpm_limit": eff_rpm,
                "max_api_keys": int(r["max_api_keys"]),
                "allowed_models": json.loads(r.get("allowed_models_json") or '["gnnm-bumblecore-300m"]'),
                "payg_enabled": bool(r.get("payg_enabled")),
                "payg_input_per_1k_minor": int(r.get("payg_input_per_1k_minor") or 0),
                "payg_output_per_1k_minor": int(r.get("payg_output_per_1k_minor") or 0),
                "auto_renew": bool(r.get("auto_renew")),
                "payment_provider": r.get("payment_provider"),
                "activated_by": r.get("activated_by"),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }

    def activate_subscription(
        self,
        *,
        user_id: str,
        plan_code: str,
        actor_id: str,
        actor_role: str = "admin",
        payment_provider: str = "manual_admin",
        custom_token_quota: Optional[int] = None,
        custom_request_quota: Optional[int] = None,
        custom_rpm_limit: Optional[int] = None,
        charge_balance: bool = False,
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        code = (plan_code or "").strip().upper()
        now = utc_now_iso()
        now_dt = datetime.now(timezone.utc)
        sub_id = f"sub_{uuid.uuid4().hex[:16]}"
        inv_id = f"inv_{uuid.uuid4().hex[:16]}"
        inv_num = f"GM-INV-{now_dt.strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"

        with self.storage.transaction() as conn:
            acc_row = conn.execute("SELECT * FROM developer_accounts WHERE user_id = ?", (user_id,)).fetchone()
            if not acc_row:
                raise BillingError("Akun tidak ditemukan.", code="ACCOUNT_NOT_FOUND", status_code=404)
            acc = dict(acc_row)

            plan_row = conn.execute(
                "SELECT * FROM developer_pricing_plans WHERE plan_code = ? AND status = 'ACTIVE'",
                (code,),
            ).fetchone()
            if not plan_row:
                raise BillingError(f"Paket '{code}' tidak tersedia atau tidak aktif.", code="PLAN_NOT_FOUND", status_code=404)
            plan = dict(plan_row)

            price = int(plan["price_minor"])
            balance = int(acc["balance_minor"] or 0)
            if charge_balance and price > 0:
                if balance < price:
                    raise BillingError(
                        f"Saldo tidak mencukupi untuk paket {code} (butuh {price} {plan['currency']}, saldo {balance}).",
                        code="INSUFFICIENT_BALANCE",
                        status_code=402,
                    )

            period_end = (now_dt + timedelta(days=int(plan["billing_cycle_days"] or 30))).isoformat()
            # Cancel previous active subscriptions cleanly
            conn.execute(
                "UPDATE developer_subscriptions SET status = 'CANCELED', updated_at = ? WHERE user_id = ? AND status IN ('ACTIVE', 'TRIAL')",
                (now, user_id),
            )
            conn.execute(
                """
                INSERT INTO developer_subscriptions (
                    subscription_id, user_id, plan_code, status,
                    current_period_start, current_period_end,
                    period_tokens_used, period_requests_used,
                    custom_token_quota, custom_request_quota, custom_rpm_limit,
                    auto_renew, activated_by, payment_provider,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sub_id,
                    user_id,
                    code,
                    "ACTIVE",
                    now,
                    period_end,
                    0,
                    0,
                    int(custom_token_quota) if custom_token_quota is not None else None,
                    int(custom_request_quota) if custom_request_quota is not None else None,
                    int(custom_rpm_limit) if custom_rpm_limit is not None else None,
                    1,
                    actor_id,
                    payment_provider,
                    now,
                    now,
                ),
            )

            # Create invoice for paid plan activation
            if price > 0:
                inv_status = "PAID" if (charge_balance or payment_provider in ("manual_admin", "webhook_verified")) else "OPEN"
                conn.execute(
                    """
                    INSERT INTO developer_invoices (
                        invoice_id, invoice_number, user_id, subscription_id,
                        period_start, period_end, subtotal_minor, tax_minor, total_minor,
                        currency, status, line_items_json, paid_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        inv_id,
                        inv_num,
                        user_id,
                        sub_id,
                        now,
                        period_end,
                        price,
                        0,
                        price,
                        plan["currency"],
                        inv_status,
                        json.dumps([{"description": f"Langganan Paket {plan['name']} ({code})", "amount_minor": price}]),
                        now if inv_status == "PAID" else None,
                        now,
                        now,
                    ),
                )
                if charge_balance:
                    new_bal = balance - price
                    idem = idempotency_key or f"sub-charge:{sub_id}"
                    conn.execute(
                        "UPDATE developer_accounts SET balance_minor = ?, updated_at = ? WHERE user_id = ?",
                        (new_bal, now, user_id),
                    )
                    conn.execute(
                        """
                        INSERT INTO developer_billing_transactions (
                            tx_id, idempotency_key, user_id, subscription_id, usage_id, invoice_id,
                            tx_type, amount_minor, balance_after_minor, currency, reference,
                            description, actor_id, metadata_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"tx_{uuid.uuid4().hex[:16]}",
                            idem,
                            user_id,
                            sub_id,
                            None,
                            inv_id,
                            "SUBSCRIPTION_CHARGE",
                            -price,
                            new_bal,
                            plan["currency"],
                            inv_num,
                            f"Aktivasi paket {plan['name']} ({code})",
                            actor_id,
                            json.dumps({"plan_code": code, "provider": payment_provider}),
                            now,
                        ),
                    )

            if actor_role == "admin":
                conn.execute(
                    """
                    INSERT INTO developer_admin_audit_logs (
                        audit_id, actor_id, actor_role, action, target_type, target_id, details_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"aud_{uuid.uuid4().hex[:16]}",
                        actor_id,
                        actor_role,
                        "subscription.activate",
                        "developer_subscription",
                        sub_id,
                        json.dumps({
                            "user_id": user_id,
                            "plan_code": code,
                            "payment_provider": payment_provider,
                            "custom_token_quota": custom_token_quota,
                            "custom_request_quota": custom_request_quota,
                        }),
                        now,
                    ),
                )

        return self.get_active_subscription(user_id) or {}

    def record_balance_transaction(
        self,
        *,
        user_id: str,
        tx_type: str,
        amount_minor: int,
        idempotency_key: str,
        reference: str,
        description: str,
        actor_id: str,
        actor_role: str = "system",
        subscription_id: Optional[str] = None,
        usage_id: Optional[str] = None,
        invoice_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Idempotent balance credit/debit mutation with full audit trail (zero double billing)."""
        if tx_type not in ("TOPUP", "SUBSCRIPTION_CHARGE", "PAYG_USAGE_CHARGE", "REFUND", "ADMIN_ADJUSTMENT"):
            raise BillingError(f"Jenis transaksi tidak valid: {tx_type}", code="INVALID_TX_TYPE", status_code=400)
        if not idempotency_key or not idempotency_key.strip():
            raise BillingError("idempotency_key wajib diisi.", code="MISSING_IDEMPOTENCY_KEY", status_code=400)

        now = utc_now_iso()
        with self.storage.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM developer_billing_transactions WHERE idempotency_key = ?",
                (idempotency_key.strip(),),
            ).fetchone()
            if existing:
                rec = dict(existing)
                rec["idempotent_replay"] = True
                return rec

            acc_row = conn.execute("SELECT * FROM developer_accounts WHERE user_id = ?", (user_id,)).fetchone()
            if not acc_row:
                raise BillingError("Akun tidak ditemukan.", code="ACCOUNT_NOT_FOUND", status_code=404)
            acc = dict(acc_row)
            current_bal = int(acc["balance_minor"] or 0)
            new_bal = current_bal + int(amount_minor)
            if tx_type in ("SUBSCRIPTION_CHARGE", "PAYG_USAGE_CHARGE") and new_bal < 0:
                raise BillingError("Saldo akun tidak mencukupi.", code="INSUFFICIENT_BALANCE", status_code=402)

            tx_id = f"tx_{uuid.uuid4().hex[:16]}"
            conn.execute(
                "UPDATE developer_accounts SET balance_minor = ?, updated_at = ? WHERE user_id = ?",
                (new_bal, now, user_id),
            )
            conn.execute(
                """
                INSERT INTO developer_billing_transactions (
                    tx_id, idempotency_key, user_id, subscription_id, usage_id, invoice_id,
                    tx_type, amount_minor, balance_after_minor, currency, reference,
                    description, actor_id, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tx_id,
                    idempotency_key.strip(),
                    user_id,
                    subscription_id,
                    usage_id,
                    invoice_id,
                    tx_type,
                    int(amount_minor),
                    new_bal,
                    acc.get("currency") or "IDR",
                    reference,
                    description,
                    actor_id,
                    json.dumps(metadata or {}),
                    now,
                ),
            )
            if actor_role == "admin" and tx_type in ("REFUND", "ADMIN_ADJUSTMENT", "TOPUP"):
                conn.execute(
                    """
                    INSERT INTO developer_admin_audit_logs (
                        audit_id, actor_id, actor_role, action, target_type, target_id, details_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"aud_{uuid.uuid4().hex[:16]}",
                        actor_id,
                        actor_role,
                        f"billing.{tx_type.lower()}",
                        "developer_account",
                        user_id,
                        json.dumps({"tx_id": tx_id, "amount_minor": amount_minor, "balance_after_minor": new_bal, "reference": reference}),
                        now,
                    ),
                )
            row = dict(conn.execute("SELECT * FROM developer_billing_transactions WHERE tx_id = ?", (tx_id,)).fetchone())
            row["idempotent_replay"] = False
            return row

    @staticmethod
    def calculate_payg_cost_minor(
        *,
        input_tokens: int,
        output_tokens: int,
        input_rate_per_1k: int,
        output_rate_per_1k: int,
    ) -> int:
        if input_tokens <= 0 and output_tokens <= 0:
            return 0
        in_cost = math.ceil((max(0, input_tokens) * max(0, input_rate_per_1k)) / 1000.0) if input_rate_per_1k > 0 else 0
        out_cost = math.ceil((max(0, output_tokens) * max(0, output_rate_per_1k)) / 1000.0) if output_rate_per_1k > 0 else 0
        return int(in_cost + out_cost)

    def get_billing_summary(self, user_id: str) -> Dict[str, Any]:
        sub = self.get_active_subscription(user_id)
        with self.storage.read_conn() as conn:
            acc = conn.execute(
                "SELECT balance_minor, currency FROM developer_accounts WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            txs = conn.execute(
                "SELECT * FROM developer_billing_transactions WHERE user_id = ? ORDER BY created_at DESC LIMIT 50",
                (user_id,),
            ).fetchall()
            invs = conn.execute(
                "SELECT * FROM developer_invoices WHERE user_id = ? ORDER BY created_at DESC LIMIT 50",
                (user_id,),
            ).fetchall()
            spend_row = conn.execute(
                """
                SELECT COALESCE(SUM(cost_minor), 0) AS total_usage_cost
                FROM developer_usage_records
                WHERE user_id = ? AND status = 'SUCCEEDED'
                """,
                (user_id,),
            ).fetchone()
        return {
            "balance_minor": int(acc["balance_minor"]) if acc else 0,
            "currency": (acc["currency"] if acc else "IDR") or "IDR",
            "subscription": sub,
            "total_usage_charges_minor": int(spend_row["total_usage_cost"] if spend_row else 0),
            "transactions": [dict(t) for t in txs],
            "invoices": [
                {**dict(i), "line_items": json.loads(i["line_items_json"] or "[]")}
                for i in invs
            ],
        }
