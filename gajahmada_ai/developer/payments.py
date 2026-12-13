"""
Payment checkout and server-side webhook verification for Developer Portal billing.

- Never trusts browser callbacks as payment confirmation.
- Verifies provider signatures server-side with constant-time comparison.
- Enforces replay protection via `developer_payment_events.external_event_id UNIQUE`.
- Implements Midtrans Snap checkout and its SHA-512 notification signature.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from decimal import Decimal, InvalidOperation
import hashlib
import hmac
import json
import os
import uuid
from typing import Any, Dict, Optional

import httpx

from gajahmada_ai.developer.billing import BillingError, DeveloperBillingService
from gajahmada_ai.developer.storage import DeveloperStorage
from gajahmada_ai.enrollment.storage import utc_now_iso


class PaymentProvider(ABC):
    provider_name: str = "base"

    @abstractmethod
    def verify_webhook_signature(self, raw_body: bytes, signature_header: Optional[str]) -> bool:
        raise NotImplementedError


class ManualAdminPaymentProvider(PaymentProvider):
    """Stage-1 provider allowing audited admin-verified plan activation and balance top-ups."""

    provider_name = "manual_admin"

    def verify_webhook_signature(self, raw_body: bytes, signature_header: Optional[str]) -> bool:
        return False  # Manual admin actions go through RBAC admin API, never public webhooks


class SignedWebhookPaymentProvider(PaymentProvider):
    """
    HMAC-SHA256 signed webhook provider abstraction for compatible custom gateway relays.
    """

    def __init__(self, *, provider_name: str = "indonesia_gateway", secret_env: str = "GAJAHMADA_PAYMENT_WEBHOOK_SECRET"):
        self.provider_name = provider_name
        self.secret_env = secret_env

    def _get_secret(self) -> Optional[str]:
        sec = os.environ.get(self.secret_env, "").strip()
        return sec or None

    def verify_webhook_signature(self, raw_body: bytes, signature_header: Optional[str]) -> bool:
        secret = self._get_secret()
        sig = (signature_header or "").strip()
        if not secret or not sig:
            return False
        if sig.lower().startswith("sha256="):
            sig = sig[7:].strip()
        expected = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected.lower(), sig.lower())


class PaymentWebhookProcessor:
    """Server-side idempotent payment webhook processor with fail-closed signature verification."""

    def __init__(self, storage: DeveloperStorage, billing: DeveloperBillingService):
        self.storage = storage
        self.billing = billing
        self.providers: Dict[str, PaymentProvider] = {
            "manual_admin": ManualAdminPaymentProvider(),
            "indonesia_gateway": SignedWebhookPaymentProvider(provider_name="indonesia_gateway"),
            "xendit": SignedWebhookPaymentProvider(provider_name="xendit", secret_env="GAJAHMADA_XENDIT_WEBHOOK_SECRET"),
        }

    def midtrans_config(self) -> Dict[str, Any]:
        server_key = os.environ.get("GAJAHMADA_MIDTRANS_SERVER_KEY", "").strip()
        client_key = os.environ.get("GAJAHMADA_MIDTRANS_CLIENT_KEY", "").strip()
        is_production = os.environ.get("GAJAHMADA_MIDTRANS_IS_PRODUCTION", "").strip().lower() in {
            "1", "true", "yes",
        }
        min_amount = int(os.environ.get("GAJAHMADA_MIDTRANS_TOPUP_MIN_IDR", "10000"))
        max_amount = int(os.environ.get("GAJAHMADA_MIDTRANS_TOPUP_MAX_IDR", "10000000"))
        configured_enabled = True
        with self.storage.read_conn() as conn:
            row = conn.execute(
                "SELECT enabled, is_production, min_amount_minor, max_amount_minor "
                "FROM developer_midtrans_settings WHERE provider = 'midtrans'"
            ).fetchone()
        if row:
            configured_enabled = bool(row["enabled"])
            is_production = bool(row["is_production"])
            min_amount = int(row["min_amount_minor"])
            max_amount = int(row["max_amount_minor"])
        if min_amount <= 0 or max_amount < min_amount:
            raise BillingError(
                "Batas nominal top-up Midtrans tidak valid.",
                code="INVALID_MIDTRANS_TOPUP_LIMITS",
                status_code=500,
            )
        return {
            "enabled": bool(configured_enabled and server_key and client_key),
            "configured_enabled": configured_enabled,
            "client_key": client_key or None,
            "is_production": is_production,
            "min_amount_minor": min_amount,
            "max_amount_minor": max_amount,
        }

    def create_midtrans_topup(self, *, user: Dict[str, Any], amount_minor: int) -> Dict[str, Any]:
        config = self.midtrans_config()
        server_key = os.environ.get("GAJAHMADA_MIDTRANS_SERVER_KEY", "").strip()
        if not config["enabled"] or not server_key:
            raise BillingError(
                "Pembayaran Midtrans belum dikonfigurasi.",
                code="MIDTRANS_NOT_CONFIGURED",
                status_code=503,
            )
        amount = int(amount_minor)
        if not config["min_amount_minor"] <= amount <= config["max_amount_minor"]:
            raise BillingError(
                f"Nominal top-up harus antara IDR {config['min_amount_minor']:,} dan IDR {config['max_amount_minor']:,}.",
                code="INVALID_TOPUP_AMOUNT",
                status_code=400,
            )

        order_id = f"gm-topup-{uuid.uuid4().hex}"
        now = utc_now_iso()
        with self.storage.transaction() as conn:
            conn.execute(
                """
                INSERT INTO developer_payment_orders (
                    order_id, user_id, provider, amount_minor, currency, status,
                    created_at, updated_at
                ) VALUES (?, ?, 'midtrans', ?, 'IDR', 'CREATING', ?, ?)
                """,
                (order_id, user["user_id"], amount, now, now),
            )

        is_production = bool(config["is_production"])
        endpoint = (
            "https://app.midtrans.com/snap/v1/transactions"
            if is_production
            else "https://app.sandbox.midtrans.com/snap/v1/transactions"
        )
        try:
            response = httpx.post(
                endpoint,
                auth=(server_key, ""),
                json={
                    "transaction_details": {"order_id": order_id, "gross_amount": amount},
                    "customer_details": {
                        "email": user["email"],
                        "first_name": user.get("display_name") or user["email"].split("@")[0],
                    },
                },
                timeout=15.0,
            )
            response.raise_for_status()
            result = response.json()
            if not isinstance(result, dict):
                raise ValueError("Midtrans response is not a JSON object.")
            snap_token = str(result.get("token") or "").strip()
            redirect_url = str(result.get("redirect_url") or "").strip()
            if not snap_token or not redirect_url:
                raise ValueError("Midtrans response is missing Snap token or redirect URL.")
        except (httpx.HTTPError, ValueError) as exc:
            with self.storage.transaction() as conn:
                conn.execute(
                    "UPDATE developer_payment_orders SET status = 'FAILED', updated_at = ? WHERE order_id = ?",
                    (utc_now_iso(), order_id),
                )
            raise BillingError(
                "Midtrans gagal membuat sesi pembayaran. Silakan coba lagi.",
                code="MIDTRANS_CHECKOUT_FAILED",
                status_code=502,
            ) from exc

        with self.storage.transaction() as conn:
            conn.execute(
                """
                UPDATE developer_payment_orders
                SET status = 'PENDING', snap_token = ?, redirect_url = ?, updated_at = ?
                WHERE order_id = ? AND user_id = ?
                """,
                (snap_token, redirect_url, utc_now_iso(), order_id, user["user_id"]),
            )

        return {
            "order_id": order_id,
            "amount_minor": amount,
            "currency": "IDR",
            "status": "PENDING",
            "snap_token": snap_token,
            "redirect_url": redirect_url,
            "is_production": is_production,
        }

    def get_midtrans_topup(self, *, user_id: str, order_id: str) -> Dict[str, Any]:
        with self.storage.read_conn() as conn:
            row = conn.execute(
                """
                SELECT order_id, amount_minor, currency, status, provider_transaction_id,
                       transaction_status, payment_type, created_at, updated_at
                FROM developer_payment_orders
                WHERE order_id = ? AND user_id = ? AND provider = 'midtrans'
                """,
                (order_id, user_id),
            ).fetchone()
        if not row:
            raise BillingError("Pesanan pembayaran tidak ditemukan.", code="PAYMENT_ORDER_NOT_FOUND", status_code=404)
        return dict(row)

    def handle_midtrans_webhook(self, *, raw_body: bytes) -> Dict[str, Any]:
        config = self.midtrans_config()
        server_key = os.environ.get("GAJAHMADA_MIDTRANS_SERVER_KEY", "").strip()
        if not server_key:
            raise BillingError(
                "Webhook Midtrans belum dikonfigurasi.",
                code="MIDTRANS_NOT_CONFIGURED",
                status_code=503,
            )
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BillingError("Payload webhook bukan JSON yang valid.", code="INVALID_WEBHOOK_JSON", status_code=400) from exc
        if not isinstance(payload, dict):
            raise BillingError("Payload webhook Midtrans harus berupa objek JSON.", code="INVALID_WEBHOOK_JSON", status_code=400)

        order_id = str(payload.get("order_id") or "").strip()
        status_code = str(payload.get("status_code") or "").strip()
        gross_amount = str(payload.get("gross_amount") or "").strip()
        signature = str(payload.get("signature_key") or "").strip()
        if not all((order_id, status_code, gross_amount, signature)):
            raise BillingError("Field notifikasi Midtrans wajib tidak lengkap.", code="INVALID_MIDTRANS_NOTIFICATION", status_code=400)

        expected = hashlib.sha512(
            f"{order_id}{status_code}{gross_amount}{server_key}".encode("utf-8")
        ).hexdigest()
        if not hmac.compare_digest(expected, signature.lower()):
            raise BillingError(
                "Verifikasi signature notifikasi Midtrans gagal.",
                code="INVALID_WEBHOOK_SIGNATURE",
                status_code=401,
            )

        try:
            amount_decimal = Decimal(gross_amount)
        except InvalidOperation as exc:
            raise BillingError("gross_amount Midtrans tidak valid.", code="INVALID_MIDTRANS_AMOUNT", status_code=400) from exc
        if not amount_decimal.is_finite() or amount_decimal != amount_decimal.to_integral_value():
            raise BillingError("gross_amount harus berupa nominal IDR bulat.", code="INVALID_MIDTRANS_AMOUNT", status_code=400)
        amount = int(amount_decimal)
        currency = str(payload.get("currency") or "IDR").strip().upper()
        raw_hash = hashlib.sha256(raw_body).hexdigest()

        with self.storage.read_conn() as conn:
            order_row = conn.execute(
                "SELECT * FROM developer_payment_orders WHERE order_id = ? AND provider = 'midtrans'",
                (order_id,),
            ).fetchone()
        if not order_row:
            raise BillingError("Pesanan Midtrans tidak dikenal.", code="PAYMENT_ORDER_NOT_FOUND", status_code=404)
        order = dict(order_row)
        if currency != order["currency"] or amount != int(order["amount_minor"]):
            raise BillingError(
                "Nominal atau mata uang notifikasi Midtrans tidak cocok dengan pesanan.",
                code="MIDTRANS_ORDER_MISMATCH",
                status_code=400,
            )

        is_production = bool(config["is_production"])
        status_base = (
            "https://api.midtrans.com"
            if is_production
            else "https://api.sandbox.midtrans.com"
        )
        try:
            status_response = httpx.get(
                f"{status_base}/v2/{order_id}/status",
                auth=(server_key, ""),
                timeout=10.0,
            )
            status_response.raise_for_status()
            status_payload = status_response.json()
            if not isinstance(status_payload, dict):
                raise ValueError("Midtrans status response is not a JSON object.")
        except (httpx.HTTPError, ValueError) as exc:
            raise BillingError(
                "Status transaksi belum dapat diverifikasi ke Midtrans.",
                code="MIDTRANS_STATUS_UNAVAILABLE",
                status_code=502,
            ) from exc

        authoritative_order_id = str(status_payload.get("order_id") or "").strip()
        transaction_id = str(status_payload.get("transaction_id") or "").strip()
        transaction_status = str(status_payload.get("transaction_status") or "").strip().lower()
        if authoritative_order_id != order_id or not transaction_id or not transaction_status:
            raise BillingError(
                "Respons status Midtrans tidak cocok dengan pesanan.",
                code="INVALID_MIDTRANS_STATUS",
                status_code=502,
            )
        try:
            status_amount = Decimal(str(status_payload.get("gross_amount") or ""))
        except InvalidOperation as exc:
            raise BillingError("gross_amount status Midtrans tidak valid.", code="INVALID_MIDTRANS_STATUS", status_code=502) from exc
        status_currency = str(status_payload.get("currency") or "IDR").strip().upper()
        if (
            not status_amount.is_finite()
            or status_amount != Decimal(amount)
            or status_currency != order["currency"]
        ):
            raise BillingError(
                "Nominal atau mata uang status Midtrans tidak cocok dengan pesanan.",
                code="MIDTRANS_ORDER_MISMATCH",
                status_code=502,
            )
        fraud_status = str(status_payload.get("fraud_status") or "").strip().lower()
        payment_type = status_payload.get("payment_type")

        event_id = f"midtrans:{transaction_id}:{transaction_status}"
        now = utc_now_iso()
        with self.storage.transaction() as conn:
            conn.execute(
                """
                INSERT INTO developer_payment_events (
                    event_id, provider, external_event_id, user_id, invoice_id,
                    event_type, amount_minor, currency, status, signature_verified,
                    raw_payload_hash, metadata_json, created_at
                ) VALUES (?, 'midtrans', ?, ?, NULL, ?, ?, ?, 'VERIFIED', 1, ?, ?, ?)
                ON CONFLICT (external_event_id) DO NOTHING
                """,
                (
                    f"pevt_{uuid.uuid4().hex[:16]}",
                    event_id,
                    order["user_id"],
                    f"transaction.{transaction_status}",
                    amount,
                    currency,
                    raw_hash,
                    json.dumps({
                        "transaction_id": transaction_id,
                        "payment_type": payment_type,
                        "fraud_status": fraud_status,
                    }),
                    now,
                ),
            )
            existing = conn.execute(
                "SELECT status FROM developer_payment_events WHERE external_event_id = ?",
                (event_id,),
            ).fetchone()

        if existing and existing["status"] == "APPLIED":
            return {"status": "ALREADY_PROCESSED", "order_id": order_id}

        is_paid = transaction_status == "settlement" or (
            transaction_status == "capture" and fraud_status == "accept"
        )
        current_status = str(order["status"]).upper()
        applied: Dict[str, Any] = {}
        event_applied = False
        if is_paid and current_status not in {"PAID", "REVERSED", "REFUNDED"}:
            applied = self.billing.record_balance_transaction(
                user_id=order["user_id"],
                tx_type="TOPUP",
                amount_minor=amount,
                idempotency_key=f"midtrans:topup:{order_id}",
                reference=order_id,
                description="Top-up saldo terverifikasi via Midtrans",
                actor_id="webhook:midtrans",
                actor_role="system",
                metadata={
                    "provider": "midtrans",
                    "order_id": order_id,
                    "transaction_id": transaction_id,
                },
            )
            current_status = "PAID"
            event_applied = True
        elif is_paid and current_status == "PAID":
            event_applied = True
        elif transaction_status in {"deny", "cancel", "refund", "chargeback"} and current_status in {
            "PAID", "REVIEW_REQUIRED",
        }:
            applied = self.billing.record_balance_transaction(
                user_id=order["user_id"],
                tx_type="REFUND",
                amount_minor=-amount,
                idempotency_key=f"midtrans:reversal:{order_id}:{transaction_id}:{transaction_status}",
                reference=order_id,
                description=f"Pembalikan top-up Midtrans ({transaction_status})",
                actor_id="webhook:midtrans",
                actor_role="system",
                metadata={
                    "provider": "midtrans",
                    "order_id": order_id,
                    "transaction_id": transaction_id,
                    "transaction_status": transaction_status,
                },
            )
            current_status = "REFUNDED" if transaction_status == "refund" else "REVERSED"
            event_applied = True
        elif transaction_status in {"partial_refund", "partial_chargeback"}:
            current_status = "REVIEW_REQUIRED"
        elif current_status not in {"PAID", "REVERSED", "REFUNDED"}:
            if transaction_status == "expire":
                current_status = "EXPIRED"
            elif transaction_status in {"deny", "cancel", "failure"}:
                current_status = "FAILED"
            elif transaction_status in {"pending", "authorize"}:
                current_status = "PENDING"
            else:
                current_status = "REVIEW_REQUIRED"

        with self.storage.transaction() as conn:
            conn.execute(
                """
                UPDATE developer_payment_orders
                SET status = ?, provider_transaction_id = ?, transaction_status = ?,
                    payment_type = ?, updated_at = ?
                WHERE order_id = ? AND provider = 'midtrans'
                """,
                (
                    current_status,
                    transaction_id,
                    transaction_status,
                    payload.get("payment_type"),
                    now,
                    order_id,
                ),
            )
            if event_applied:
                conn.execute(
                    "UPDATE developer_payment_events SET status = 'APPLIED' WHERE external_event_id = ?",
                    (event_id,),
                )

        return {
            "status": "APPLIED" if event_applied else current_status,
            "order_id": order_id,
            "transaction_status": transaction_status,
            "signature_verified": True,
            "applied": applied,
        }

    def handle_webhook(
        self,
        *,
        provider: str,
        raw_body: bytes,
        signature_header: Optional[str],
    ) -> Dict[str, Any]:
        prov_key = (provider or "").strip().lower()
        adapter = self.providers.get(prov_key)
        if adapter is None:
            raise BillingError(f"Payment provider tidak dikenal: '{prov_key}'.", code="UNKNOWN_PAYMENT_PROVIDER", status_code=400)

        now = utc_now_iso()
        raw_hash = hashlib.sha256(raw_body or b"").hexdigest()
        sig_ok = adapter.verify_webhook_signature(raw_body or b"", signature_header)

        try:
            payload = json.loads((raw_body or b"{}").decode("utf-8"))
        except Exception as exc:
            raise BillingError("Payload webhook bukan JSON yang valid.", code="INVALID_WEBHOOK_JSON", status_code=400) from exc

        ext_id = str(payload.get("event_id") or payload.get("id") or f"evt-{raw_hash[:16]}").strip()
        event_type = str(payload.get("event_type") or payload.get("type") or "unknown").strip()
        user_id = str(payload.get("user_id") or "").strip() or None
        amount_minor = int(payload.get("amount_minor") or 0)
        currency = str(payload.get("currency") or "IDR").strip().upper()
        plan_code = str(payload.get("plan_code") or "").strip().upper() or None
        event_pk = f"pevt_{uuid.uuid4().hex[:16]}"

        if not sig_ok:
            # Record rejected forgery attempt in payment_events (never apply!)
            with self.storage.transaction() as conn:
                exists = conn.execute(
                    "SELECT event_id FROM developer_payment_events WHERE external_event_id = ?",
                    (f"rejected:{ext_id}:{raw_hash[:8]}",),
                ).fetchone()
                if not exists:
                    conn.execute(
                        """
                        INSERT INTO developer_payment_events (
                            event_id, provider, external_event_id, user_id, invoice_id,
                            event_type, amount_minor, currency, status, signature_verified,
                            raw_payload_hash, metadata_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            event_pk,
                            prov_key,
                            f"rejected:{ext_id}:{raw_hash[:8]}",
                            user_id,
                            None,
                            event_type,
                            amount_minor,
                            currency,
                            "REJECTED",
                            0,
                            raw_hash,
                            json.dumps({"reason": "INVALID_WEBHOOK_SIGNATURE"}),
                            now,
                        ),
                    )
            raise BillingError(
                "Verifikasi signature webhook gagal. Pembayaran ditolak.",
                code="INVALID_WEBHOOK_SIGNATURE",
                status_code=401,
            )

        # Replay protection: external_event_id is UNIQUE
        with self.storage.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM developer_payment_events WHERE external_event_id = ?",
                (ext_id,),
            ).fetchone()
            if existing:
                return {"status": "ALREADY_PROCESSED", "event": dict(existing)}

            conn.execute(
                """
                INSERT INTO developer_payment_events (
                    event_id, provider, external_event_id, user_id, invoice_id,
                    event_type, amount_minor, currency, status, signature_verified,
                    raw_payload_hash, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_pk,
                    prov_key,
                    ext_id,
                    user_id,
                    payload.get("invoice_id"),
                    event_type,
                    amount_minor,
                    currency,
                    "VERIFIED",
                    1,
                    raw_hash,
                    json.dumps(payload),
                    now,
                ),
            )

        applied_result: Dict[str, Any] = {}
        if event_type == "payment.topup.succeeded" and user_id and amount_minor > 0:
            applied_result = self.billing.record_balance_transaction(
                user_id=user_id,
                tx_type="TOPUP",
                amount_minor=amount_minor,
                idempotency_key=f"webhook:{prov_key}:{ext_id}",
                reference=ext_id,
                description=f"Top-up saldo terverifikasi via {prov_key}",
                actor_id=f"webhook:{prov_key}",
                actor_role="system",
                metadata={"provider": prov_key, "external_event_id": ext_id},
            )
        elif event_type == "payment.subscription.succeeded" and user_id and plan_code:
            applied_result = self.billing.activate_subscription(
                user_id=user_id,
                plan_code=plan_code,
                actor_id=f"webhook:{prov_key}",
                actor_role="system",
                payment_provider=f"webhook:{prov_key}",
                charge_balance=False,
                idempotency_key=f"webhook:{prov_key}:{ext_id}",
            )

        with self.storage.transaction() as conn:
            conn.execute(
                "UPDATE developer_payment_events SET status = 'APPLIED' WHERE event_id = ?",
                (event_pk,),
            )

        return {
            "status": "APPLIED",
            "event_id": event_pk,
            "external_event_id": ext_id,
            "provider": prov_key,
            "signature_verified": True,
            "applied": applied_result,
        }
