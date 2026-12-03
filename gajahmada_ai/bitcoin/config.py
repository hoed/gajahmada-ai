"""
Feature-flagged, fail-closed configuration for GajahMada Bitcoin integration.

All Bitcoin subsystems default to disabled (`false`) and `regtest` so existing
GajahMada nodes and the Vercel control plane operate identically without Bitcoin Core.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

from gajahmada_ai.bitcoin.models import BitcoinNetwork


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw.strip())
        return val if val > 0 else default
    except ValueError:
        return default


def _default_port_for_network(network: BitcoinNetwork) -> int:
    return {
        BitcoinNetwork.REGTEST: 18443,
        BitcoinNetwork.TESTNET: 18332,
        BitcoinNetwork.SIGNET: 38332,
        BitcoinNetwork.MAINNET: 8332,
    }[network]


@dataclass
class BitcoinConfig:
    enabled: bool = False
    network: BitcoinNetwork = BitcoinNetwork.REGTEST
    rpc_url: str = "http://127.0.0.1:18443"
    rpc_user: str = ""
    rpc_password: str = ""
    rpc_cookie_file: Optional[str] = None
    connect_timeout_s: float = 3.0
    request_timeout_s: float = 10.0
    allow_remote_rpc: bool = False
    allow_mainnet_financial: bool = False
    wallet_enabled: bool = False
    identity_enabled: bool = False
    anchoring_enabled: bool = False
    settlement_enabled: bool = False
    federated_learning_enabled: bool = False
    wallet_name: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.network, str):
            self.network = BitcoinNetwork.from_rpc_chain(self.network)
        self.rpc_url = (self.rpc_url or f"http://127.0.0.1:{_default_port_for_network(self.network)}").strip()
        if self.connect_timeout_s <= 0:
            self.connect_timeout_s = 3.0
        if self.request_timeout_s <= 0:
            self.request_timeout_s = 10.0

    @classmethod
    def from_env(cls) -> "BitcoinConfig":
        raw_net = os.environ.get("GAJAHMADA_BITCOIN_NETWORK", "regtest").strip() or "regtest"
        try:
            network = BitcoinNetwork.from_rpc_chain(raw_net)
        except ValueError:
            network = BitcoinNetwork.REGTEST

        default_url = f"http://127.0.0.1:{_default_port_for_network(network)}"
        rpc_url = os.environ.get("GAJAHMADA_BITCOIN_RPC_URL", default_url).strip() or default_url
        cookie_file = os.environ.get("GAJAHMADA_BITCOIN_RPC_COOKIE_FILE", "").strip() or None
        wallet_name = os.environ.get("GAJAHMADA_BITCOIN_WALLET_NAME", "").strip() or None

        return cls(
            enabled=_env_bool("GAJAHMADA_BITCOIN_ENABLED", False),
            network=network,
            rpc_url=rpc_url,
            rpc_user=os.environ.get("GAJAHMADA_BITCOIN_RPC_USER", "").strip(),
            rpc_password=os.environ.get("GAJAHMADA_BITCOIN_RPC_PASSWORD", ""),
            rpc_cookie_file=cookie_file,
            connect_timeout_s=_env_float("GAJAHMADA_BITCOIN_RPC_CONNECT_TIMEOUT_S", 3.0),
            request_timeout_s=_env_float("GAJAHMADA_BITCOIN_RPC_REQUEST_TIMEOUT_S", 10.0),
            allow_remote_rpc=_env_bool("GAJAHMADA_BITCOIN_ALLOW_REMOTE_RPC", False),
            allow_mainnet_financial=_env_bool("GAJAHMADA_BITCOIN_ALLOW_MAINNET_FINANCIAL", False),
            wallet_enabled=_env_bool("GAJAHMADA_BITCOIN_WALLET_ENABLED", False),
            identity_enabled=_env_bool("GAJAHMADA_BITCOIN_IDENTITY_ENABLED", False),
            anchoring_enabled=_env_bool("GAJAHMADA_BITCOIN_ANCHORING_ENABLED", False),
            settlement_enabled=_env_bool("GAJAHMADA_BITCOIN_SETTLEMENT_ENABLED", False),
            federated_learning_enabled=_env_bool("GAJAHMADA_FEDERATED_LEARNING_ENABLED", False),
            wallet_name=wallet_name,
        )

    def is_local_rpc(self) -> bool:
        parsed = urlsplit(self.rpc_url)
        host = (parsed.hostname or "").strip().lower()
        return host in ("127.0.0.1", "localhost", "::1")

    def sanitized_rpc_endpoint(self) -> str:
        """Return scheme + host + port without credentials or path secrets."""
        parsed = urlsplit(self.rpc_url)
        scheme = parsed.scheme or "http"
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or _default_port_for_network(self.network)
        return f"{scheme}://{host}:{port}"

    def auth_mode(self) -> str:
        if self.rpc_cookie_file:
            return "cookie"
        if self.rpc_user and self.rpc_password:
            return "rpcauth"
        return "none"

    def feature_flags_dict(self) -> Dict[str, bool]:
        return {
            "bitcoin_enabled": self.enabled,
            "bitcoin_wallet_enabled": self.enabled and self.wallet_enabled,
            "bitcoin_identity_enabled": self.enabled and self.identity_enabled,
            "bitcoin_anchoring_enabled": self.enabled and self.anchoring_enabled,
            "bitcoin_settlement_enabled": self.enabled and self.settlement_enabled,
            "mainnet_financial_enabled": self.enabled and self.allow_mainnet_financial,
            "federated_learning_enabled": self.federated_learning_enabled,
        }

    def safe_dict(self) -> Dict[str, Any]:
        """Public-safe configuration summary (NEVER exposes passwords, cookies, or usernames)."""
        return {
            "enabled": self.enabled,
            "network": self.network.value,
            "rpc_local_only": self.is_local_rpc(),
            "allow_remote_rpc": self.allow_remote_rpc,
            "auth_mode": self.auth_mode(),
            "connect_timeout_s": self.connect_timeout_s,
            "request_timeout_s": self.request_timeout_s,
            "allow_mainnet_financial": self.allow_mainnet_financial,
            "wallet_configured": bool(self.wallet_name),
        }
