"""
GajahMada AI — Hybrid Bitcoin REST API Router (`/api/v2/bitcoin/*`, Phases 1–2).

Endpoints:
  GET    /api/v2/bitcoin/status
  GET    /api/v2/bitcoin/network
  GET    /api/v2/bitcoin/node/health
  GET    /api/v2/bitcoin/wallet/status
  POST   /api/v2/bitcoin/identity/challenge
  POST   /api/v2/bitcoin/identity/verify
  GET    /api/v2/bitcoin/identity/bindings
  DELETE /api/v2/bitcoin/identity/binding

Never exposes RPC passwords, cookie contents, private keys, or seed phrases.
Degrades gracefully when Bitcoin integration or identity binding is disabled.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from gajahmada_ai.bitcoin.anchoring import BitcoinAnchoringService
from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.exceptions import (
    BitcoinDisabledError,
    BitcoinIntegrationError,
    BitcoinNetworkMismatchError,
)
from gajahmada_ai.bitcoin.identity_binding import BitcoinIdentityBindingService
from gajahmada_ai.bitcoin.node_monitor import BitcoinNodeMonitor
from gajahmada_ai.bitcoin.settlement import BitcoinSettlementService
from gajahmada_ai.bitcoin.wallet_adapter import BitcoinWalletAdapter


class BitcoinChallengeRequest(BaseModel):
    node_id: str = Field(..., min_length=8, max_length=128)
    node_ed25519_signature: str = Field(..., min_length=16, max_length=512)
    bitcoin_address: str = Field(..., min_length=14, max_length=90)
    challenge_domain: str = Field(default="gajahmada.local", max_length=128)
    proof_scheme: str = Field(default="BIP322", max_length=32)
    wallet_provider: str = Field(default="generic-bitcoin-wallet", max_length=64)
    rebind: bool = False


class BitcoinVerifyRequest(BaseModel):
    challenge_nonce: str = Field(..., min_length=8, max_length=128)
    signature: str = Field(..., min_length=16, max_length=1024)
    expected_domain: Optional[str] = Field(default=None, max_length=128)
    expected_address: Optional[str] = Field(default=None, max_length=90)


class BitcoinRevokeRequest(BaseModel):
    node_id: Optional[str] = Field(default=None, max_length=128)
    reason: str = Field(default="OPERATOR_REVOKED", max_length=128)


class BitcoinAnchorPrepareRequest(BaseModel):
    subject_type: str = Field(..., max_length=48)
    artifact_sha256: str = Field(..., min_length=64, max_length=64)
    artifact_ref: str = Field(..., min_length=1, max_length=160)
    required_confirmations: Optional[int] = Field(default=None, ge=1, le=100)


class BitcoinSettlementQuoteRequest(BaseModel):
    idempotency_key: str = Field(..., min_length=4, max_length=128)
    service_category: str = Field(..., max_length=48)
    requester_id: str = Field(default="anonymous", max_length=128)
    destination_address: str = Field(..., min_length=14, max_length=90)
    amount_sats: int = Field(..., gt=0)
    ttl_seconds: int = Field(default=900, ge=60, le=86400)
    required_confirmations: Optional[int] = Field(default=None, ge=1, le=100)
    allow_zero_conf: bool = False


class BitcoinSettlementVerifyRequest(BaseModel):
    txid: str = Field(..., min_length=64, max_length=64)


def create_bitcoin_router(get_runtime: Callable[[], Dict[str, Any]]) -> APIRouter:
    router = APIRouter(prefix="/api/v2/bitcoin", tags=["bitcoin"])

    def _monitor() -> BitcoinNodeMonitor:
        rt = get_runtime()
        mon = rt.get("bitcoin_monitor")
        if mon is None:
            return BitcoinNodeMonitor(BitcoinConfig.from_env())
        return mon

    def _wallet_adapter() -> BitcoinWalletAdapter:
        rt = get_runtime()
        wa = rt.get("bitcoin_wallet_adapter")
        if wa is None:
            mon = _monitor()
            return BitcoinWalletAdapter(mon.config, rpc_client=mon.rpc)
        return wa

    def _identity_service() -> BitcoinIdentityBindingService:
        rt = get_runtime()
        svc = rt.get("bitcoin_identity_service")
        if svc is None:
            mon = _monitor()
            return BitcoinIdentityBindingService(mon.config, _wallet_adapter())
        return svc

    def _anchoring_service() -> BitcoinAnchoringService:
        rt = get_runtime()
        anc = rt.get("bitcoin_anchoring_service")
        if anc is None:
            mon = _monitor()
            return BitcoinAnchoringService(mon.config, mon)
        return anc

    def _settlement_service() -> BitcoinSettlementService:
        rt = get_runtime()
        st = rt.get("bitcoin_settlement_service")
        if st is None:
            mon = _monitor()
            return BitcoinSettlementService(mon.config, mon)
        return st

    def _default_node_id() -> str:
        rt = get_runtime()
        ident = rt.get("identity")
        return str(ident.node_id) if ident is not None else "local-node"

    def _require_admin_or_operator(x_api_key: Optional[str]) -> None:
        import hmac as _hmac

        rt = get_runtime()
        auth = rt.get("auth")
        if auth is None:
            raise HTTPException(status_code=503, detail="Auth service unavailable")
        if not x_api_key:
            raise HTTPException(status_code=401, detail="Operator or Admin X-API-Key required")

        # 1. Legacy AuthManager constant-time check (admin / operator roles)
        tokens_map = getattr(auth, "_tokens", None) or {}
        for tok, meta in tokens_map.items():
            role = meta.get("role", "") if isinstance(meta, dict) else ""
            if role in ("admin", "operator") and _hmac.compare_digest(x_api_key, tok):
                return
        for legacy_attr in ("admin_api_key", "operator_api_key"):
            legacy_val = getattr(auth, legacy_attr, None)
            if legacy_val and _hmac.compare_digest(x_api_key, str(legacy_val)):
                return

        # 2. Additive GDPACS credential check (ADMIN_API_KEY / admin scope)
        gdpacs = rt.get("gdpacs_service")
        if gdpacs is not None and x_api_key.startswith(("gm_admin_", "gm_service_")):
            decision = gdpacs.authorize(
                raw_api_key=x_api_key,
                required_scope="admin:bitcoin",
            )
            if decision.allowed:
                return
            decision_any = gdpacs.authorize(
                raw_api_key=x_api_key,
                required_scope="admin:pairing",
            )
            if decision_any.allowed:
                return

        raise HTTPException(status_code=401, detail="Operator or Admin X-API-Key required")

    @router.get("/status")
    def bitcoin_status():
        mon = _monitor()
        svc = _identity_service()
        active_binding = svc.get_active_binding(_default_node_id()) if mon.config.enabled else None
        return mon.get_subsystem_status(
            identity_verified=bool(active_binding),
            anchoring_active=bool(mon.config.enabled and mon.config.anchoring_enabled),
            settlement_active=bool(mon.config.enabled and mon.config.settlement_enabled),
        ).model_dump()

    @router.get("/network")
    def bitcoin_network():
        return _monitor().get_network_summary().model_dump()

    @router.get("/node/health")
    def bitcoin_node_health():
        return _monitor().check_health().model_dump()

    @router.get("/wallet/status")
    def bitcoin_wallet_status():
        return _wallet_adapter().status()

    @router.get("/peers")
    def bitcoin_peers(
        network: Optional[str] = None,
        require_verified_identity: bool = False,
        trusted_only: bool = False,
    ):
        rt = get_runtime()
        disc = rt.get("discovery")
        if disc is None:
            return {"count": 0, "peers": []}
        peers = disc.find_bitcoin_peers(
            network=network,
            require_verified_identity=require_verified_identity,
            trusted_only=trusted_only,
        )
        return {"count": len(peers), "peers": [p.to_dict() for p in peers]}

    @router.post("/identity/challenge")
    def bitcoin_identity_challenge(req: BitcoinChallengeRequest):
        svc = _identity_service()
        try:
            return svc.create_challenge(
                node_id=req.node_id,
                node_ed25519_signature=req.node_ed25519_signature,
                bitcoin_address=req.bitcoin_address,
                challenge_domain=req.challenge_domain,
                proof_scheme=req.proof_scheme,
                wallet_provider=req.wallet_provider,
                rebind=req.rebind,
            )
        except BitcoinDisabledError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail="Node ownership verification failed.") from exc
        except (ValueError, BitcoinNetworkMismatchError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except BitcoinIntegrationError as exc:
            msg = str(exc)
            status = 429 if "RATE_LIMITED" in msg else (409 if "EXISTING_BINDING" in msg else 400)
            raise HTTPException(status_code=status, detail=msg) from exc

    @router.post("/identity/verify")
    def bitcoin_identity_verify(req: BitcoinVerifyRequest):
        svc = _identity_service()
        try:
            return svc.verify_and_bind(
                challenge_nonce=req.challenge_nonce,
                signature=req.signature,
                expected_domain=req.expected_domain,
                expected_address=req.expected_address,
            )
        except BitcoinDisabledError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (ValueError, BitcoinNetworkMismatchError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except BitcoinIntegrationError as exc:
            msg = str(exc)
            status = 401 if "OWNERSHIP_PROOF_INVALID" in msg else (409 if ("REPLAY" in msg or "EXISTING_BINDING" in msg) else (429 if "RATE_LIMITED" in msg else 400))
            raise HTTPException(status_code=status, detail=msg) from exc

    @router.get("/identity/bindings")
    def bitcoin_identity_bindings(
        node_id: Optional[str] = None,
        bitcoin_address: Optional[str] = None,
        include_inactive: bool = False,
    ):
        svc = _identity_service()
        items = svc.list_bindings(
            node_id=node_id,
            bitcoin_address=bitcoin_address,
            include_inactive=include_inactive,
        )
        return {"count": len(items), "bindings": items}

    @router.delete("/identity/binding")
    def bitcoin_identity_revoke(
        req: Optional[BitcoinRevokeRequest] = None,
        node_id: Optional[str] = None,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ):
        _require_admin_or_operator(x_api_key)
        svc = _identity_service()
        target_node = (req.node_id if req and req.node_id else node_id) or _default_node_id()
        reason = req.reason if req else "OPERATOR_REVOKED"
        try:
            return svc.revoke_binding(node_id=target_node, reason=reason)
        except BitcoinDisabledError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @router.get("/anchoring")
    def bitcoin_anchoring_list(
        status: Optional[str] = None,
        subject_type: Optional[str] = None,
        limit: int = 50,
    ):
        anc = _anchoring_service()
        items = anc.list_anchors(status=status, subject_type=subject_type, limit=limit)
        return {"count": len(items), "anchors": items}

    @router.post("/anchoring/prepare")
    def bitcoin_anchoring_prepare(
        req: BitcoinAnchorPrepareRequest,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ):
        _require_admin_or_operator(x_api_key)
        anc = _anchoring_service()
        try:
            return anc.prepare_anchor(
                subject_type=req.subject_type,
                artifact_sha256=req.artifact_sha256,
                artifact_ref=req.artifact_ref,
                required_confirmations=req.required_confirmations,
            )
        except BitcoinDisabledError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except BitcoinIntegrationError as exc:
            code = 409 if "DUPLICATE_ANCHOR" in str(exc) else 400
            raise HTTPException(status_code=code, detail=str(exc)) from exc

    @router.get("/anchoring/{anchor_id}")
    def bitcoin_anchoring_get(anchor_id: str):
        anc = _anchoring_service()
        item = anc.get_anchor(anchor_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Anchor not found")
        return item

    @router.post("/anchoring/{anchor_id}/authorize")
    def bitcoin_anchoring_authorize(
        anchor_id: str,
        req: Dict[str, Any],
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ):
        _require_admin_or_operator(x_api_key)
        anc = _anchoring_service()
        try:
            return anc.authorize_and_sign(
                anchor_id,
                operator_id=str(req.get("operator_id") or "operator"),
                signed_tx_hex=str(req.get("signed_tx_hex") or ""),
            )
        except BitcoinDisabledError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/anchoring/{anchor_id}/broadcast")
    def bitcoin_anchoring_broadcast(
        anchor_id: str,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ):
        _require_admin_or_operator(x_api_key)
        anc = _anchoring_service()
        try:
            return anc.broadcast_anchor(anchor_id)
        except BitcoinDisabledError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/anchoring/{anchor_id}/refresh")
    def bitcoin_anchoring_refresh(anchor_id: str):
        anc = _anchoring_service()
        try:
            return anc.refresh_status(anchor_id)
        except BitcoinDisabledError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/anchoring/{anchor_id}/verify")
    def bitcoin_anchoring_verify(anchor_id: str, artifact_sha256: str):
        anc = _anchoring_service()
        try:
            return anc.verify_anchor_proof(anchor_id, artifact_sha256)
        except BitcoinDisabledError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/bridge/status")
    def bitcoin_bridge_status():
        rt = get_runtime()
        core = rt.get("unified_training_survival_core")
        if core is not None:
            return core.status_summary(node_id=_default_node_id())
        bridge = rt.get("bitcoin_bridge")
        if bridge is not None:
            return bridge.get_observability_status(node_id=_default_node_id())
        return {"bitcoin_connectivity": {"status": "DISABLED"}, "survival_core_status": "DISABLED"}

    @router.post("/settlement/quote")
    def bitcoin_settlement_quote(req: BitcoinSettlementQuoteRequest):
        st = _settlement_service()
        try:
            return st.create_quote(
                idempotency_key=req.idempotency_key,
                service_category=req.service_category,
                requester_id=req.requester_id,
                destination_address=req.destination_address,
                amount_sats=req.amount_sats,
                ttl_seconds=req.ttl_seconds,
                required_confirmations=req.required_confirmations,
                allow_zero_conf=req.allow_zero_conf,
            )
        except BitcoinDisabledError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (ValueError, BitcoinNetworkMismatchError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except BitcoinIntegrationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @router.get("/settlement/{settlement_id}")
    def bitcoin_settlement_get(settlement_id: str):
        st = _settlement_service()
        item = st.get_settlement(settlement_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Settlement not found")
        return item

    @router.post("/settlement/{settlement_id}/verify")
    def bitcoin_settlement_verify(settlement_id: str, req: BitcoinSettlementVerifyRequest):
        st = _settlement_service()
        try:
            return st.verify_payment(settlement_id, txid=req.txid)
        except BitcoinDisabledError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except BitcoinIntegrationError as exc:
            code = 409 if "DUPLICATE_PAYMENT_TXID" in str(exc) else 400
            raise HTTPException(status_code=code, detail=str(exc)) from exc

    return router
