"""
GajahMada AI Unified Developer Platform & BumbleCore API Monetization Facade.
"""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, Optional

from gajahmada_ai.developer.auth import DeveloperAuthError, DeveloperAuthService
from gajahmada_ai.developer.billing import BillingError, DeveloperBillingService
from gajahmada_ai.developer.bumblecore_adapter import (
    BumbleCoreAdapterError,
    BumbleCoreGenerationResponse,
    BumbleCoreInferenceAdapter,
    SUPPORTED_GENERATION_PARAMS,
)
from gajahmada_ai.developer.gateway import DeveloperAPIGateway, GatewayError
from gajahmada_ai.developer.hf_intelligence import (
    DEPLOYMENT_PROVIDERS,
    HuggingFaceGlobalIntelligenceService,
)
from gajahmada_ai.developer.keys import (
    ALLOWED_DEVELOPER_SCOPES,
    DEFAULT_DEVELOPER_SCOPES,
    DeveloperAPIKeyService,
    DeveloperKeyError,
)
from gajahmada_ai.developer.metering import QuotaError, UsageMeteringService
from gajahmada_ai.developer.models_catalog import ModelCatalogService
from gajahmada_ai.developer.payments import PaymentWebhookProcessor
from gajahmada_ai.developer.storage import DeveloperStorage
from gajahmada_ai.enrollment.storage import GUNEPersistentStore


class DeveloperPlatformService:
    """Single facade coordinating auth, API keys, model catalog, gateway, metering, billing & payments."""

    def __init__(
        self,
        *,
        shared_store: Optional[GUNEPersistentStore] = None,
        db_path: str = "./knowledge_store/gdpacs.db",
        db_url: Optional[str] = None,
        require_durable: Optional[bool] = None,
        runtime_ctx_getter: Optional[Callable[[], Dict[str, Any]]] = None,
    ):
        self.storage = DeveloperStorage(
            shared_store=shared_store,
            db_path=db_path,
            db_url=db_url,
            require_durable=require_durable,
        )
        self.auth = DeveloperAuthService(self.storage)
        self.keys = DeveloperAPIKeyService(self.storage)
        _url_300m = os.environ.get("GAJAHMADA_INFERENCE_URL_300M", "").strip()
        self.bumblecore_adapter = BumbleCoreInferenceAdapter(
            model_id="gnnm-bumblecore-300m",
            canonical_name="GNNM-BumbleCore-300M",
            default_context_length=2048,
            default_vocab_size=32000,
            checkpoint_dir=os.environ.get("GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR", "").strip() or None,
            remote_url=_url_300m or None,
            remote_api_key=(
                os.environ.get("GAJAHMADA_INFERENCE_KEY_300M", "").strip() or None
                if _url_300m
                else None
            ),
            auto_load_local=(os.environ.get("GAJAHMADA_BUMBLECORE_AUTOLOAD", "0").strip() == "1"),
            remote_model_id=os.environ.get("GAJAHMADA_INFERENCE_MODEL_300M", "GNNM-BumbleCore-300M").strip(),
            allow_default_env_remote=False,
            runtime_ctx_getter=runtime_ctx_getter,
        )
        self.bumblecore_adapter_12m = BumbleCoreInferenceAdapter(
            model_id="gnnm-bumblecore-12m",
            canonical_name="GNNM-01-12M",
            default_context_length=512,
            default_vocab_size=1619,
            remote_url=(
                os.environ.get("GAJAHMADA_INFERENCE_URL_12M", "").strip()
                or os.environ.get("GAJAHMADA_INFERENCE_URL", "").strip()
                or None
            ),
            remote_api_key=(
                os.environ.get("GAJAHMADA_INFERENCE_KEY_12M", "").strip()
                or os.environ.get("GAJAHMADA_INFERENCE_KEY", "").strip()
                or None
            ),
            # Unset by default: the 12M node resolves its own primary runtime
            # (advertises `GNNM-01-12M`), so we must not pin the 300M model name.
            remote_model_id=os.environ.get("GAJAHMADA_INFERENCE_MODEL_12M", "").strip() or None,
            auto_load_local=False,
            runtime_ctx_getter=runtime_ctx_getter,
        )
        _url_20m = os.environ.get("GAJAHMADA_INFERENCE_URL_20M", "").strip()
        self.bumblecore_adapter_20m = BumbleCoreInferenceAdapter(
            model_id="gnnm-bumblecore-20m",
            canonical_name="GNNM-Tiny-01-GK-v1.0-20M",
            default_context_length=256,
            default_vocab_size=1024,
            checkpoint_dir=(
                os.environ.get("GAJAHMADA_BUMBLECORE_20M_CHECKPOINT_DIR", "").strip()
                or "./models/gnnm-tiny-01-gk-v1.0"
            ),
            remote_url=_url_20m or None,
            remote_api_key=(
                (
                    os.environ.get("GAJAHMADA_INFERENCE_KEY_20M", "").strip()
                    or os.environ.get("GAJAHMADA_INFERENCE_KEY", "").strip()
                )
                if _url_20m
                else None
            ),
            remote_model_id=os.environ.get("GAJAHMADA_INFERENCE_MODEL_20M", "").strip() or None,
            auto_load_local=(os.environ.get("GAJAHMADA_BUMBLECORE_20M_AUTOLOAD", "0").strip() == "1"),
            allow_default_env_remote=False,
            allow_shared_native_runtime=False,
            runtime_ctx_getter=runtime_ctx_getter,
        )
        self.hf_intelligence = HuggingFaceGlobalIntelligenceService(
            self.storage,
            runtime_ctx_getter=runtime_ctx_getter,
        )
        self.catalog = ModelCatalogService(
            self.storage,
            runtime_ctx_getter=runtime_ctx_getter,
            bumblecore_adapter=self.bumblecore_adapter,
            bumblecore_adapter_12m=self.bumblecore_adapter_12m,
            bumblecore_adapter_20m=self.bumblecore_adapter_20m,
            hf_intelligence=self.hf_intelligence,
        )
        self.billing = DeveloperBillingService(self.storage)
        self.payments = PaymentWebhookProcessor(self.storage, self.billing)
        self.metering = UsageMeteringService(self.storage, self.billing)
        self.gateway = DeveloperAPIGateway(
            keys=self.keys,
            catalog=self.catalog,
            metering=self.metering,
            runtime_ctx_getter=runtime_ctx_getter,
            bumblecore_adapter=self.bumblecore_adapter,
            bumblecore_adapter_12m=self.bumblecore_adapter_12m,
            bumblecore_adapter_20m=self.bumblecore_adapter_20m,
            hf_intelligence=self.hf_intelligence,
        )

    def get_user_overview(self, user_id: str) -> Dict[str, Any]:
        account = self.auth.get_account(user_id)
        usage = self.metering.get_user_usage_summary(user_id, limit=30)
        billing = self.billing.get_billing_summary(user_id)
        keys = self.keys.list_keys(user_id=user_id)
        active_keys = sum(1 for k in keys if k["status"] == "ACTIVE")
        runtime = self.catalog.probe_inference_runtime()
        return {
            "account": account,
            "active_api_keys": active_keys,
            "total_api_keys": len(keys),
            "usage": usage,
            "billing": {
                "balance_minor": billing["balance_minor"],
                "currency": billing["currency"],
                "subscription": billing["subscription"],
                "total_usage_charges_minor": billing["total_usage_charges_minor"],
            },
            "api_service_status": {
                "gateway_status": "ONLINE",
                "inference_ready": runtime["inference_ready"],
                "runtime_mode": runtime["runtime_mode"],
                "authorized_inference_nodes": runtime["authorized_inference_nodes"],
                "storage": self.storage.storage_info(),
            },
        }


__all__ = [
    "ALLOWED_DEVELOPER_SCOPES",
    "BillingError",
    "DEFAULT_DEVELOPER_SCOPES",
    "DeveloperAPIGateway",
    "DeveloperAPIKeyService",
    "DeveloperAuthError",
    "DeveloperAuthService",
    "DeveloperBillingService",
    "DeveloperKeyError",
    "DeveloperPlatformService",
    "DeveloperStorage",
    "GatewayError",
    "ModelCatalogService",
    "PaymentWebhookProcessor",
    "QuotaError",
    "UsageMeteringService",
]
