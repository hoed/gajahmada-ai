"""
Automatic Idempotent Usage Metering, Honest Token Accounting & Quota Enforcement.

Guarantees:
- Never claims estimated token counts as actual tokenizer counts (`metering_mode: 'actual' | 'estimated' | 'none'`).
- Uses `GNNMBPETokenizer` or upstream BumbleCore token counts when available (`actual`).
- Zero double billing via `request_id UNIQUE` in `developer_usage_records` and idempotent ledger keys.
- Separates failed/aborted/rate-limited requests from succeeded billed requests.
- Never deducts quota before validation succeeds.
"""
from __future__ import annotations

import hashlib
import math
import uuid
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from gajahmada_ai.developer.billing import BillingError, DeveloperBillingService
from gajahmada_ai.developer.storage import DeveloperStorage
from gajahmada_ai.enrollment.storage import utc_now_iso


_PROMO_FREE_THROUGH = date(2027, 1, 11)


def _is_promo_free_active(now: Optional[datetime] = None) -> bool:
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return current.astimezone(timezone.utc).date() <= _PROMO_FREE_THROUGH


class QuotaError(RuntimeError):
    def __init__(self, message: str, *, code: str = "QUOTA_EXCEEDED", status_code: int = 429):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def count_tokens_honest(
    *,
    prompt_text: str,
    completion_text: str,
    upstream_usage: Optional[Dict[str, Any]] = None,
    tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Determine input/output/total tokens honestly, explicitly tagging `metering_mode`
    as `actual` (when real BumbleCore tokenizer / upstream counts are present) vs `estimated`.
    """
    if isinstance(upstream_usage, dict):
        p_tok = upstream_usage.get("prompt_tokens")
        c_tok = upstream_usage.get("completion_tokens")
        if isinstance(p_tok, int) and isinstance(c_tok, int) and p_tok >= 0 and c_tok >= 0:
            return {
                "input_tokens": p_tok,
                "output_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
                "metering_mode": "actual",
                "tokenizer_source": str(upstream_usage.get("tokenizer_source") or "bumblecore_upstream_runtime"),
            }

    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            in_tok = len(tokenizer.encode(prompt_text or ""))
            out_tok = len(tokenizer.encode(completion_text or ""))
            return {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
                "metering_mode": "actual",
                "tokenizer_source": type(tokenizer).__name__,
            }
        except Exception:
            pass

    # Fallback when BumbleCore tokenizer is not loaded in the control-plane runtime (e.g., Vercel)
    in_est = max(1, math.ceil(len((prompt_text or "").encode("utf-8")) / 4.0)) if (prompt_text or "").strip() else 0
    out_est = max(1, math.ceil(len((completion_text or "").encode("utf-8")) / 4.0)) if (completion_text or "").strip() else 0
    return {
        "input_tokens": in_est,
        "output_tokens": out_est,
        "total_tokens": in_est + out_est,
        "metering_mode": "estimated",
        "tokenizer_source": "utf8_bytes_div4_estimate",
    }


class UsageMeteringService:
    """Quota validation, idempotent usage recording, and analytics."""

    def __init__(self, storage: DeveloperStorage, billing: DeveloperBillingService):
        self.storage = storage
        self.billing = billing

    def check_quota_and_model_access(
        self,
        *,
        user_id: str,
        key_info: Dict[str, Any],
        model_id: str,
        estimated_input_tokens: int = 0,
    ) -> Dict[str, Any]:
        """Validate model allowlist, subscription quota, per-key caps, and PAYG balance before inference."""
        is_free_period = _is_promo_free_active()
        sub = self.billing.get_active_subscription(user_id)
        if not sub:
            raise QuotaError(
                "Tidak ada paket langganan aktif pada akun Anda.",
                code="NO_ACTIVE_SUBSCRIPTION",
                status_code=403,
            )

        allowed_models = [m.lower() for m in (sub.get("allowed_models") or [])]
        if "*" not in allowed_models and model_id.lower() not in allowed_models:
            raise QuotaError(
                f"Paket '{sub['plan_code']}' Anda tidak memiliki akses ke model '{model_id}'.",
                code="MODEL_NOT_IN_PLAN",
                status_code=403,
            )

        key_allowed = key_info.get("allowed_models")
        if key_allowed is not None:
            key_allowed_norm = [str(m).lower() for m in key_allowed]
            if "*" not in key_allowed_norm and model_id.lower() not in key_allowed_norm:
                raise QuotaError(
                    f"API Key ini tidak memiliki izin untuk model '{model_id}'.",
                    code="MODEL_NOT_ALLOWED_FOR_KEY",
                    status_code=403,
                )

        # Check per-key monthly caps if configured
        key_tok_cap = key_info.get("monthly_token_limit")
        key_req_cap = key_info.get("monthly_request_limit")
        if key_tok_cap is not None or key_req_cap is not None:
            with self.storage.read_conn() as conn:
                krow = conn.execute(
                    """
                    SELECT COALESCE(SUM(total_tokens), 0) AS tok_used,
                           COUNT(*) AS req_used
                    FROM developer_usage_records
                    WHERE key_id = ? AND status = 'SUCCEEDED' AND created_at >= ?
                    """,
                    (key_info["key_id"], sub["current_period_start"]),
                ).fetchone()
                k_tok = int(krow["tok_used"] if krow else 0)
                k_req = int(krow["req_used"] if krow else 0)
                if key_req_cap is not None and k_req >= int(key_req_cap):
                    raise QuotaError(
                        "Batas penggunaan request untuk API Key ini telah tercapai.",
                        code="KEY_REQUEST_LIMIT_EXCEEDED",
                        status_code=429,
                    )
                if key_tok_cap is not None and (k_tok + estimated_input_tokens) > int(key_tok_cap):
                    raise QuotaError(
                        "Batas penggunaan token untuk API Key ini telah tercapai.",
                        code="KEY_TOKEN_LIMIT_EXCEEDED",
                        status_code=429,
                    )

        # Check plan monthly quota; if exceeded, allow ONLY when PAYG is enabled and user has positive balance
        over_req_quota = sub["monthly_request_quota"] > 0 and sub["period_requests_used"] >= sub["monthly_request_quota"]
        over_tok_quota = sub["monthly_token_quota"] > 0 and (sub["period_tokens_used"] + estimated_input_tokens) > sub["monthly_token_quota"]

        will_use_payg = False
        if over_req_quota or over_tok_quota:
            if not sub.get("payg_enabled"):
                raise QuotaError(
                    f"Kuota bulanan paket {sub['plan_code']} telah habis. Upgrade paket untuk melanjutkan.",
                    code="PLAN_QUOTA_EXCEEDED",
                    status_code=429,
                )
            if is_free_period:
                will_use_payg = True
            else:
                min_est_cost = self.billing.calculate_payg_cost_minor(
                    input_tokens=max(1, estimated_input_tokens),
                    output_tokens=1,
                    input_rate_per_1k=int(sub.get("payg_input_per_1k_minor") or 0),
                    output_rate_per_1k=int(sub.get("payg_output_per_1k_minor") or 0),
                )
                if int(key_info.get("balance_minor") or 0) < max(1, min_est_cost):
                    raise QuotaError(
                        "Kuota paket habis dan saldo Pay-As-You-Go tidak mencukupi. Silakan top-up saldo.",
                        code="INSUFFICIENT_PAYG_BALANCE",
                        status_code=402,
                    )
                will_use_payg = True

        return {
            "subscription": sub,
            "will_use_payg": will_use_payg,
            "effective_rpm_limit": min(
                int(sub["rpm_limit"]),
                int(key_info["rpm_limit"]) if key_info.get("rpm_limit") else int(sub["rpm_limit"]),
            ),
        }

    def record_usage_idempotent(
        self,
        *,
        request_id: str,
        user_id: str,
        key_id: Optional[str],
        model_id: str,
        endpoint: str,
        status: str,
        http_status: int,
        input_tokens: int,
        output_tokens: int,
        metering_mode: str,
        tokenizer_source: str,
        latency_ms: float,
        error_code: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Atomically record usage & update subscription quota / PAYG billing once per `request_id`.
        Failed / aborted / rate-limited requests NEVER deduct quota or charge balance.
        """
        now = utc_now_iso()
        total_tokens = max(0, int(input_tokens)) + max(0, int(output_tokens))
        sub = self.billing.get_active_subscription(user_id)
        currency = (sub["currency"] if sub else "IDR") or "IDR"

        # Determine billing status and PAYG charge ONLY for SUCCEEDED requests
        billing_status = "UNBILLED_ERROR"
        cost_minor = 0
        if status == "SUCCEEDED" and sub is not None:
            if _is_promo_free_active():
                billing_status = "PROMO_FREE"
            else:
                within_quota = (
                    (sub["monthly_request_quota"] <= 0 or sub["period_requests_used"] < sub["monthly_request_quota"])
                    and (sub["monthly_token_quota"] <= 0 or (sub["period_tokens_used"] + total_tokens) <= sub["monthly_token_quota"])
                )
                if within_quota:
                    billing_status = "FREE" if sub["plan_code"] == "FREE" else "INCLUDED_IN_QUOTA"
                elif sub.get("payg_enabled"):
                    cost_minor = self.billing.calculate_payg_cost_minor(
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        input_rate_per_1k=int(sub.get("payg_input_per_1k_minor") or 0),
                        output_rate_per_1k=int(sub.get("payg_output_per_1k_minor") or 0),
                    )
                    billing_status = "BILLED_PAYG" if cost_minor > 0 else "INCLUDED_IN_QUOTA"
                else:
                    billing_status = "INCLUDED_IN_QUOTA"

        usage_id = f"usg_{uuid.uuid4().hex[:16]}"
        with self.storage.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM developer_usage_records WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if existing:
                rec = dict(existing)
                rec["idempotent_replay"] = True
                return rec

            conn.execute(
                """
                INSERT INTO developer_usage_records (
                    usage_id, request_id, user_id, key_id, model_id, endpoint,
                    status, http_status, input_tokens, output_tokens, total_tokens,
                    metering_mode, tokenizer_source, latency_ms, cost_minor, currency,
                    billing_status, error_code, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    usage_id,
                    request_id,
                    user_id,
                    key_id,
                    model_id,
                    endpoint,
                    status,
                    int(http_status),
                    max(0, int(input_tokens)),
                    max(0, int(output_tokens)),
                    total_tokens,
                    metering_mode,
                    tokenizer_source,
                    round(float(latency_ms), 2),
                    int(cost_minor),
                    currency,
                    billing_status,
                    error_code,
                    now,
                ),
            )
            if status == "SUCCEEDED" and sub is not None:
                conn.execute(
                    """
                    UPDATE developer_subscriptions
                    SET period_tokens_used = period_tokens_used + ?,
                        period_requests_used = period_requests_used + 1,
                        updated_at = ?
                    WHERE subscription_id = ?
                    """,
                    (total_tokens, now, sub["subscription_id"]),
                )

        # Deduct PAYG balance idempotently outside the usage insert transaction if applicable
        if status == "SUCCEEDED" and billing_status == "BILLED_PAYG" and cost_minor > 0:
            try:
                self.billing.record_balance_transaction(
                    user_id=user_id,
                    tx_type="PAYG_USAGE_CHARGE",
                    amount_minor=-cost_minor,
                    idempotency_key=f"payg:{request_id}",
                    reference=request_id,
                    description=f"Pay-As-You-Go {model_id} ({total_tokens} tokens, {metering_mode})",
                    actor_id="system:metering",
                    actor_role="system",
                    subscription_id=sub["subscription_id"] if sub else None,
                    usage_id=usage_id,
                    metadata={
                        "model_id": model_id,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "metering_mode": metering_mode,
                    },
                )
            except BillingError:
                pass

        with self.storage.read_conn() as conn:
            row = dict(conn.execute("SELECT * FROM developer_usage_records WHERE usage_id = ?", (usage_id,)).fetchone())
            row["idempotent_replay"] = False
            return row

    def record_request_log(
        self,
        *,
        request_id: str,
        user_id: Optional[str],
        key_id: Optional[str],
        model_id: Optional[str],
        method: str,
        path: str,
        http_status: int,
        latency_ms: float,
        error_code: Optional[str] = None,
        client_ip: Optional[str] = None,
    ) -> None:
        ip_hash = hashlib.sha256(f"gm-req-ip:{client_ip}".encode("utf-8")).hexdigest()[:24] if client_ip else None
        with self.storage.transaction() as conn:
            conn.execute(
                """
                INSERT INTO developer_request_logs (
                    log_id, request_id, user_id, key_id, model_id, method, path,
                    http_status, latency_ms, error_code, client_ip_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"rlog_{uuid.uuid4().hex[:16]}",
                    request_id,
                    user_id,
                    key_id,
                    model_id,
                    method,
                    path,
                    int(http_status),
                    round(float(latency_ms), 2),
                    error_code,
                    ip_hash,
                    utc_now_iso(),
                ),
            )

    def get_user_usage_summary(self, user_id: str, *, limit: int = 50) -> Dict[str, Any]:
        sub = self.billing.get_active_subscription(user_id)
        with self.storage.read_conn() as conn:
            totals = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_requests,
                    COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN 1 ELSE 0 END), 0) AS succeeded_requests,
                    COALESCE(SUM(CASE WHEN status != 'SUCCEEDED' THEN 1 ELSE 0 END), 0) AS failed_requests,
                    COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN input_tokens ELSE 0 END), 0) AS input_tokens,
                    COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN output_tokens ELSE 0 END), 0) AS output_tokens,
                    COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN total_tokens ELSE 0 END), 0) AS total_tokens,
                    COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN cost_minor ELSE 0 END), 0) AS total_cost_minor,
                    COALESCE(AVG(CASE WHEN status = 'SUCCEEDED' THEN latency_ms END), 0.0) AS avg_latency_ms
                FROM developer_usage_records
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()
            by_model = conn.execute(
                """
                SELECT model_id,
                       COUNT(*) AS requests,
                       COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN total_tokens ELSE 0 END), 0) AS tokens,
                       COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN cost_minor ELSE 0 END), 0) AS cost_minor
                FROM developer_usage_records
                WHERE user_id = ?
                GROUP BY model_id
                ORDER BY tokens DESC
                """,
                (user_id,),
            ).fetchall()
            history = conn.execute(
                """
                SELECT usage_id, request_id, key_id, model_id, endpoint, status, http_status,
                       input_tokens, output_tokens, total_tokens, metering_mode, tokenizer_source,
                       latency_ms, cost_minor, currency, billing_status, error_code, created_at
                FROM developer_usage_records
                WHERE user_id = ?
                ORDER BY created_at DESC LIMIT ?
                """,
                (user_id, max(1, min(200, int(limit)))),
            ).fetchall()

        t = dict(totals) if totals else {}
        return {
            "total_requests": int(t.get("total_requests") or 0),
            "succeeded_requests": int(t.get("succeeded_requests") or 0),
            "failed_requests": int(t.get("failed_requests") or 0),
            "input_tokens": int(t.get("input_tokens") or 0),
            "output_tokens": int(t.get("output_tokens") or 0),
            "total_tokens": int(t.get("total_tokens") or 0),
            "estimated_spending_minor": int(t.get("total_cost_minor") or 0),
            "currency": (sub["currency"] if sub else "IDR") or "IDR",
            "avg_latency_ms": round(float(t.get("avg_latency_ms") or 0.0), 2),
            "monthly_quota": {
                "plan_code": sub["plan_code"] if sub else None,
                "token_quota": sub["monthly_token_quota"] if sub else 0,
                "tokens_used": sub["period_tokens_used"] if sub else 0,
                "tokens_remaining": sub["remaining_tokens"] if sub else 0,
                "request_quota": sub["monthly_request_quota"] if sub else 0,
                "requests_used": sub["period_requests_used"] if sub else 0,
                "requests_remaining": sub["remaining_requests"] if sub else 0,
            },
            "by_model": [dict(r) for r in by_model],
            "history": [dict(h) for h in history],
        }

    def get_admin_analytics(self) -> Dict[str, Any]:
        with self.storage.read_conn() as conn:
            users_cnt = conn.execute("SELECT COUNT(*) AS cnt FROM developer_accounts").fetchone()
            keys_cnt = conn.execute("SELECT COUNT(*) AS cnt FROM developer_api_keys WHERE status = 'ACTIVE'").fetchone()
            usage_agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_requests,
                    COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN 1 ELSE 0 END), 0) AS succeeded_requests,
                    COALESCE(SUM(CASE WHEN status != 'SUCCEEDED' THEN 1 ELSE 0 END), 0) AS error_requests,
                    COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN total_tokens ELSE 0 END), 0) AS total_tokens,
                    COALESCE(AVG(CASE WHEN status = 'SUCCEEDED' THEN latency_ms END), 0.0) AS avg_latency_ms
                FROM developer_usage_records
                """
            ).fetchone()
            rev_agg = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN tx_type IN ('SUBSCRIPTION_CHARGE', 'PAYG_USAGE_CHARGE') THEN ABS(amount_minor) ELSE 0 END), 0) AS gross_revenue_minor,
                    COALESCE(SUM(CASE WHEN tx_type = 'REFUND' THEN ABS(amount_minor) ELSE 0 END), 0) AS total_refunds_minor,
                    COALESCE(SUM(CASE WHEN tx_type = 'TOPUP' THEN amount_minor ELSE 0 END), 0) AS total_topups_minor
                FROM developer_billing_transactions
                """
            ).fetchone()
            by_model = conn.execute(
                """
                SELECT model_id,
                       COUNT(*) AS requests,
                       COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN 1 ELSE 0 END), 0) AS succeeded_requests,
                       COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN total_tokens ELSE 0 END), 0) AS tokens,
                       COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN cost_minor ELSE 0 END), 0) AS revenue_minor,
                       COALESCE(SUM(CASE WHEN status != 'SUCCEEDED' THEN 1 ELSE 0 END), 0) AS errors,
                       COALESCE(AVG(CASE WHEN status = 'SUCCEEDED' THEN latency_ms END), 0.0) AS avg_latency_ms
                FROM developer_usage_records
                GROUP BY model_id
                ORDER BY tokens DESC
                """
            ).fetchall()
            active_users_row = conn.execute(
                "SELECT COUNT(DISTINCT user_id) AS cnt FROM developer_usage_records"
            ).fetchone()
            by_developer = conn.execute(
                """
                SELECT a.user_id, a.email, a.display_name, a.role, a.status, a.balance_minor,
                       COUNT(u.usage_id) AS requests,
                       COALESCE(SUM(CASE WHEN u.status = 'SUCCEEDED' THEN u.total_tokens ELSE 0 END), 0) AS tokens,
                       COALESCE(SUM(CASE WHEN u.status = 'SUCCEEDED' THEN u.cost_minor ELSE 0 END), 0) AS revenue_minor,
                       COALESCE(SUM(CASE WHEN u.status != 'SUCCEEDED' THEN 1 ELSE 0 END), 0) AS errors,
                       COALESCE(AVG(CASE WHEN u.status = 'SUCCEEDED' THEN u.latency_ms END), 0.0) AS avg_latency_ms
                FROM developer_accounts a
                LEFT JOIN developer_usage_records u ON a.user_id = u.user_id
                GROUP BY a.user_id, a.email, a.display_name, a.role, a.status, a.balance_minor
                ORDER BY tokens DESC, requests DESC
                LIMIT 100
                """
            ).fetchall()
            usage_trend = conn.execute(
                """
                SELECT SUBSTR(created_at, 1, 10) AS day,
                       COUNT(*) AS requests,
                       COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN total_tokens ELSE 0 END), 0) AS tokens,
                       COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN cost_minor ELSE 0 END), 0) AS revenue_minor
                FROM developer_usage_records
                GROUP BY SUBSTR(created_at, 1, 10)
                ORDER BY day DESC
                LIMIT 30
                """
            ).fetchall()
            recent_errors = conn.execute(
                """
                SELECT request_id, user_id, key_id, model_id, http_status, error_code, latency_ms, created_at
                FROM developer_usage_records
                WHERE status != 'SUCCEEDED'
                ORDER BY created_at DESC LIMIT 30
                """
            ).fetchall()

        ua = dict(usage_agg) if usage_agg else {}
        ra = dict(rev_agg) if rev_agg else {}
        gross = int(ra.get("gross_revenue_minor") or 0)
        refunds = int(ra.get("total_refunds_minor") or 0)
        model_rows = []
        for r in by_model:
            rd = dict(r)
            req_n = int(rd.get("requests") or 0)
            err_n = int(rd.get("errors") or 0)
            rd["avg_latency_ms"] = round(float(rd.get("avg_latency_ms") or 0.0), 2)
            rd["error_rate_pct"] = round((err_n / req_n) * 100.0, 2) if req_n > 0 else 0.0
            model_rows.append(rd)
        dev_rows = []
        for d in by_developer:
            dd = dict(d)
            dd["avg_latency_ms"] = round(float(dd.get("avg_latency_ms") or 0.0), 2)
            dev_rows.append(dd)
        return {
            "total_users": int(users_cnt["cnt"] if users_cnt else 0),
            "active_users": int(active_users_row["cnt"] if active_users_row else 0),
            "active_api_keys": int(keys_cnt["cnt"] if keys_cnt else 0),
            "total_requests": int(ua.get("total_requests") or 0),
            "succeeded_requests": int(ua.get("succeeded_requests") or 0),
            "error_requests": int(ua.get("error_requests") or 0),
            "total_tokens": int(ua.get("total_tokens") or 0),
            "avg_latency_ms": round(float(ua.get("avg_latency_ms") or 0.0), 2),
            "actual_gross_revenue_minor": gross,
            "actual_refunds_minor": refunds,
            "actual_net_revenue_minor": max(0, gross - refunds),
            "total_topups_minor": int(ra.get("total_topups_minor") or 0),
            "by_model": model_rows,
            "by_developer": dev_rows,
            "usage_trend": list(reversed([dict(t) for t in usage_trend])),
            "recent_errors": [dict(e) for e in recent_errors],
        }
