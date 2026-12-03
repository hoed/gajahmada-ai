"""
Typed, fail-closed Bitcoin Core JSON-RPC client (`gajahmada_ai/bitcoin/rpc_client.py`).

Security invariants:
- Supports Bitcoin Core `.cookie` auth and `rpcuser`/`rpcpassword` (`rpcauth`).
- Defaults to local-only RPC (`127.0.0.1` / `localhost` / `::1`) unless explicitly allowed.
- Enforces separate connect and request timeouts.
- Never logs or includes passwords, cookie contents, or Authorization headers in errors.
- Supports dependency injection (`transport`) for deterministic offline/Regtest tests.
"""
from __future__ import annotations

import itertools
import os
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote
import httpx

from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.exceptions import (
    BitcoinDisabledError,
    BitcoinRPCAuthError,
    BitcoinRPCConnectionError,
    BitcoinRPCResponseError,
    BitcoinRPCTimeoutError,
)


class BitcoinRPCClient:
    """Typed JSON-RPC client for Bitcoin Core."""

    def __init__(
        self,
        config: BitcoinConfig,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self.config = config
        self._transport = transport
        self._id_counter = itertools.count(1)

    def _resolve_auth(self) -> Optional[Tuple[str, str]]:
        """Resolve RPC Basic auth tuple from cookie file or configured credentials."""
        if self.config.rpc_cookie_file:
            cookie_path = self.config.rpc_cookie_file
            if not os.path.isfile(cookie_path):
                raise BitcoinRPCAuthError("Bitcoin Core RPC cookie file not found.")
            try:
                with open(cookie_path, "r", encoding="utf-8") as fh:
                    raw = fh.read().strip()
            except OSError as exc:
                raise BitcoinRPCAuthError(f"Unable to read Bitcoin Core RPC cookie file: {type(exc).__name__}") from exc
            if ":" not in raw:
                raise BitcoinRPCAuthError("Malformed Bitcoin Core RPC cookie format.")
            user, pwd = raw.split(":", 1)
            return (user, pwd)

        if self.config.rpc_user or self.config.rpc_password:
            return (self.config.rpc_user, self.config.rpc_password)

        return None

    def _target_url(self, wallet_name: Optional[str] = None) -> str:
        base = self.config.sanitized_rpc_endpoint().rstrip("/")
        if not self.config.is_local_rpc() and not self.config.allow_remote_rpc:
            raise BitcoinRPCConnectionError(
                "Remote Bitcoin RPC endpoint rejected (set GAJAHMADA_BITCOIN_ALLOW_REMOTE_RPC=true to allow)."
            )
        w = wallet_name if wallet_name is not None else self.config.wallet_name
        if w:
            return f"{base}/wallet/{quote(str(w), safe='')}"
        return base

    def call(
        self,
        method: str,
        params: Optional[List[Any]] = None,
        *,
        wallet_name: Optional[str] = None,
        require_enabled: bool = True,
    ) -> Any:
        """Execute a single JSON-RPC call against Bitcoin Core."""
        if require_enabled and not self.config.enabled:
            raise BitcoinDisabledError("Bitcoin integration is disabled (GAJAHMADA_BITCOIN_ENABLED=false).")

        url = self._target_url(wallet_name=wallet_name)
        auth = self._resolve_auth()
        req_id = next(self._id_counter)
        payload = {
            "jsonrpc": "1.0",
            "id": f"gm-{req_id}",
            "method": method,
            "params": list(params) if params is not None else [],
        }
        timeout = httpx.Timeout(
            connect=self.config.connect_timeout_s,
            read=self.config.request_timeout_s,
            write=self.config.request_timeout_s,
            pool=self.config.connect_timeout_s,
        )

        try:
            with httpx.Client(timeout=timeout, transport=self._transport) as client:
                resp = client.post(
                    url,
                    json=payload,
                    auth=auth,
                    headers={"Content-Type": "application/json"},
                )
        except httpx.TimeoutException as exc:
            raise BitcoinRPCTimeoutError(f"Bitcoin RPC '{method}' timed out.") from exc
        except httpx.HTTPError as exc:
            raise BitcoinRPCConnectionError(
                f"Bitcoin RPC '{method}' connection failed: {type(exc).__name__}"
            ) from exc

        if resp.status_code in (401, 403):
            raise BitcoinRPCAuthError(f"Bitcoin RPC authentication failed (HTTP {resp.status_code}).")

        try:
            data = resp.json()
        except Exception as exc:
            raise BitcoinRPCResponseError(
                f"Bitcoin RPC '{method}' returned non-JSON response (HTTP {resp.status_code})."
            ) from exc

        if not isinstance(data, dict):
            raise BitcoinRPCResponseError(f"Bitcoin RPC '{method}' returned unexpected payload type.")

        rpc_error = data.get("error")
        if rpc_error is not None:
            if isinstance(rpc_error, dict):
                code = rpc_error.get("code")
                msg = str(rpc_error.get("message") or "Unknown Bitcoin RPC error")
            else:
                code = None
                msg = str(rpc_error)
            raise BitcoinRPCResponseError(f"Bitcoin RPC '{method}' error: {msg}", code=code)

        if resp.status_code >= 400:
            raise BitcoinRPCResponseError(
                f"Bitcoin RPC '{method}' failed with HTTP {resp.status_code}."
            )

        if "result" not in data:
            raise BitcoinRPCResponseError(f"Bitcoin RPC '{method}' missing 'result' field.")

        return data["result"]

    # ── Typed Convenience Methods (Version-Compatible) ────────────────────────

    def get_blockchain_info(self) -> Dict[str, Any]:
        res = self.call("getblockchaininfo")
        if not isinstance(res, dict):
            raise BitcoinRPCResponseError("getblockchaininfo did not return an object.")
        return res

    def get_network_info(self) -> Dict[str, Any]:
        res = self.call("getnetworkinfo")
        if not isinstance(res, dict):
            raise BitcoinRPCResponseError("getnetworkinfo did not return an object.")
        return res

    def get_wallet_info(self, wallet_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Return wallet info if wallet subsystem is loaded, or None if wallet is unavailable/disabled."""
        try:
            res = self.call("getwalletinfo", wallet_name=wallet_name)
            return res if isinstance(res, dict) else None
        except BitcoinRPCResponseError as exc:
            # -18: wallet not found/loaded; -32601: wallet compiled out / disabled; -19: wallet error
            if exc.code in (-18, -19, -32601):
                return None
            raise

    def get_block_count(self) -> int:
        res = self.call("getblockcount")
        if not isinstance(res, int):
            raise BitcoinRPCResponseError("getblockcount did not return an integer.")
        return res
