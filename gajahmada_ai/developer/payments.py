"""
Payment Provider Abstraction & Server-Side Webhook Verification for GajahMada AI Monetization.

- Never trusts browser callbacks as payment confirmation.
- Verifies provider HMAC-SHA256 webhook signatures server-side with constant-time comparison.
- Enforces replay protection via `developer_payment_events.external_event_id UNIQUE`.
- Supports Manual Admin Activation today and plugs cleanly into Indonesian gateways
  (Midtrans, Xendit, Duitku) or Stripe without changing core billing logic.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import hmac
import json
import os
import uuid
from typing import Any, Dict, Optional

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
    HMAC-SHA256 signed webhook provider abstraction compatible with Indonesian payment gateways
    (e.g., Xendit/Midtrans/custom gateway relay) using `GAJAHMADA_PAYMENT_WEBHOOK_SECRET`.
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
            "midtrans": SignedWebhookPaymentProvider(provider_name="midtrans", secret_env="GAJAHMADA_MIDTRANS_WEBHOOK_SECRET"),
            "xendit": SignedWebhookPaymentProvider(provider_name="xendit", secret_env="GAJAHMADA_XENDIT_WEBHOOK_SECRET"),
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
