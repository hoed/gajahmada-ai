"""
Typed Pydantic models for GajahMada Bitcoin integration (Phase 1).
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class BitcoinNetwork(str, Enum):
    REGTEST = "regtest"
    TESTNET = "testnet"
    SIGNET = "signet"
    MAINNET = "mainnet"

    @classmethod
    def from_rpc_chain(cls, chain: str) -> "BitcoinNetwork":
        """Normalize Bitcoin Core `getblockchaininfo().chain` values."""
        norm = (chain or "").strip().lower()
        mapping = {
            "regtest": cls.REGTEST,
            "test": cls.TESTNET,
            "testnet": cls.TESTNET,
            "testnet3": cls.TESTNET,
            "testnet4": cls.TESTNET,
            "signet": cls.SIGNET,
            "main": cls.MAINNET,
            "mainnet": cls.MAINNET,
        }
        if norm not in mapping:
            raise ValueError(f"Unsupported Bitcoin chain identifier: {chain!r}")
        return mapping[norm]


class BitcoinNodeHealth(BaseModel):
    enabled: bool = False
    connected: bool = False
    status: str = "NOT_CONFIGURED"  # HEALTHY | DEGRADED | UNAVAILABLE | NOT_CONFIGURED
    configured_network: str = "regtest"
    reported_network: Optional[str] = None
    network_matches: bool = False
    core_version: Optional[int] = None
    subversion: Optional[str] = None
    block_height: Optional[int] = None
    header_height: Optional[int] = None
    verification_progress: Optional[float] = None
    initial_block_download: Optional[bool] = None
    synced: bool = False
    pruned: Optional[bool] = None
    node_mode: str = "unknown"  # full | pruned | unknown
    peer_count: Optional[int] = None
    wallet_available: bool = False
    wallet_name: Optional[str] = None
    mainnet_financial_ready: bool = False
    last_successful_rpc_check: Optional[str] = None
    error: Optional[str] = None


class BitcoinNetworkInfo(BaseModel):
    enabled: bool = False
    connected: bool = False
    configured_network: str = "regtest"
    reported_network: Optional[str] = None
    network_matches: bool = False
    block_height: Optional[int] = None
    header_height: Optional[int] = None
    verification_progress: Optional[float] = None
    initial_block_download: Optional[bool] = None
    synced: bool = False
    peer_count: Optional[int] = None
    core_version: Optional[int] = None
    subversion: Optional[str] = None
    pruned: Optional[bool] = None
    error: Optional[str] = None


class BitcoinSubsystemStatus(BaseModel):
    module: str = "GajahMada Hybrid Bitcoin Integration"
    bitcoin_connector_active: bool = False
    bitcoin_rpc_connected: bool = False
    bitcoin_node_synced: bool = False
    bitcoin_wallet_available: bool = False
    bitcoin_identity_verified: bool = False
    bitcoin_anchoring_active: bool = False
    bitcoin_settlement_active: bool = False
    mainnet_financial_enabled: bool = False
    mainnet_financial_ready: bool = False
    configured_network: str = "regtest"
    reported_network: Optional[str] = None
    health_status: str = "NOT_CONFIGURED"
    feature_flags: Dict[str, bool] = Field(default_factory=dict)
    config_summary: Dict[str, Any] = Field(default_factory=dict)
    last_successful_rpc_check: Optional[str] = None
    error: Optional[str] = None
