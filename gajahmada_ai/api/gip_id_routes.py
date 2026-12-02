"""
GajahMada AI — GIP-ID 1.0 Wallet Authentication & Multi-Node API Router (`/api/v2/gip-id/*`).
"""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Request

from gajahmada_ai.security.gip_id import GIPIDRole, GajahMadaIdentityRegistry


def create_gip_id_router(get_runtime: Callable[[], Dict[str, Any]]) -> APIRouter:
    router = APIRouter(prefix="/api/v2/gip-id", tags=["gip-id"])

    def _reg() -> GajahMadaIdentityRegistry:
        rt = get_runtime()
        reg = rt.get("gip_id_registry")
        if reg is None:
            raise HTTPException(status_code=503, detail="GIP-ID registry not initialized")
        return reg

    def _require_wallet_session(request: Request) -> Dict[str, Any]:
        reg = _reg()
        tok = request.headers.get("X-GIP-ID-Session", "").strip()
        if not tok:
            auth_hdr = request.headers.get("Authorization", "")
            if auth_hdr.startswith("Bearer gip1-"):
                tok = auth_hdr[7:].strip()
        sess = reg.validate_session(tok)
        if sess is None:
            raise HTTPException(status_code=401, detail="Valid GIP-ID wallet session required.")
        return sess

    @router.get("/nonce")
    @router.post("/nonce")
    def get_nonce(ttl_seconds: int = 300):
        return _reg().generate_nonce(ttl_seconds=ttl_seconds)

    @router.get("/config")
    def gip_id_config():
        wc_pid = os.environ.get("GAJAHMADA_WALLETCONNECT_PROJECT_ID", "").strip()
        return {
            "gip_id_version": "1.1",
            "siwe_standard": "EIP-4361",
            "walletconnect_configured": bool(wc_pid),
            "walletconnect_project_id": wc_pid or None,
            "supported_chains": [1, 137, 8453, 42161, 10],
            "gas_fee_required": False,
        }

    @router.get("/wallets")
    def list_wallets():
        return {"wallets": _reg().list_supported_wallets()}

    @router.get("/session")
    @router.post("/session")
    def check_session(request: Request):
        sess = _require_wallet_session(request)
        return {"authenticated": True, **sess}

    @router.post("/logout")
    def logout(request: Request):
        tok = request.headers.get("X-GIP-ID-Session", "").strip()
        if not tok:
            auth_hdr = request.headers.get("Authorization", "")
            if auth_hdr.startswith("Bearer gip1-"):
                tok = auth_hdr[7:].strip()
        revoked = _reg().logout_session(tok)
        return {"logged_out": True, "session_revoked": revoked}

    @router.post("/verify")
    def verify_wallet(payload: Dict[str, Any]):
        reg = _reg()
        try:
            if "message" in payload and "signature" in payload:
                return reg.authenticate_siwe(
                    str(payload["message"]),
                    str(payload["signature"]),
                    expected_domain=payload.get("expected_domain"),
                    expected_uri=payload.get("expected_uri"),
                    expected_chain_id=payload.get("expected_chain_id"),
                )
            if "typed_data" in payload and "signature" in payload:
                return reg.authenticate_typed_data(
                    dict(payload["typed_data"]),
                    str(payload["signature"]),
                    expected_chain_id=payload.get("expected_chain_id"),
                )
            raise HTTPException(status_code=400, detail="Provide either SIWE (message + signature) or EIP-712 (typed_data + signature).")
        except (ValueError, PermissionError) as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

    @router.post("/nodes/register")
    def register_node(payload: Dict[str, Any], request: Request):
        sess = _require_wallet_session(request)
        reg = _reg()
        try:
            role_str = str(payload.get("node_role", "NODE_OWNER"))
            role = GIPIDRole(role_str)
            return reg.register_node(
                owner_wallet_address=str(payload.get("owner_wallet_address") or sess["wallet_address"]),
                node_id=str(payload.get("node_id", "")),
                node_public_key=str(payload.get("node_public_key", "")),
                authenticated_wallet=sess["wallet_address"],
                network_id=payload.get("network_id"),
                node_role=role,
                require_owner_approval=bool(payload.get("require_owner_approval", True)),
                multisig_signers=payload.get("multisig_signers"),
                multisig_threshold=int(payload.get("multisig_threshold", 1)),
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/nodes")
    def list_nodes(request: Request):
        sess = _require_wallet_session(request)
        nodes = _reg().list_nodes_by_wallet(sess["wallet_address"])
        return {"wallet_address": sess["wallet_address"], "count": len(nodes), "nodes": nodes}

    @router.post("/nodes/{node_id}/rotate")
    def rotate_node(node_id: str, payload: Dict[str, Any], request: Request):
        sess = _require_wallet_session(request)
        try:
            return _reg().rotate_node_key(node_id, str(payload.get("new_node_public_key", "")), sess["wallet_address"])
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/nodes/{node_id}/revoke")
    def revoke_node(node_id: str, payload: Dict[str, Any], request: Request):
        sess = _require_wallet_session(request)
        try:
            return _reg().revoke_node(node_id, str(payload.get("reason", "")), sess["wallet_address"])
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/nodes/{node_id}/transfer")
    def transfer_node(node_id: str, payload: Dict[str, Any], request: Request):
        sess = _require_wallet_session(request)
        try:
            return _reg().transfer_node_ownership(
                node_id,
                str(payload.get("new_owner_wallet", "")),
                sess["wallet_address"],
                approver_wallets=payload.get("approver_wallets"),
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/compromise")
    def report_compromise(payload: Dict[str, Any], request: Request):
        sess = _require_wallet_session(request)
        try:
            return _reg().handle_wallet_compromise(
                sess["wallet_address"],
                recovery_wallet=payload.get("recovery_wallet"),
                approver_wallets=payload.get("approver_wallets"),
                reason=str(payload.get("reason", "Wallet compromise reported")),
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @router.get("/audit")
    def audit_log(request: Request, limit: int = 100):
        _require_wallet_session(request)
        return {"events": _reg().get_audit_log(limit=limit)}

    return router
