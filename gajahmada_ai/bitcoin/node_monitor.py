"""
Bitcoin Core Node Monitor & Network Readiness Guard (`gajahmada_ai/bitcoin/node_monitor.py`).

Provides truthful, fail-closed status reporting for Bitcoin Core connectivity,
synchronization state, network matching, pruned/full-node detection, wallet
availability, and Mainnet financial readiness gates.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.exceptions import (
    BitcoinDisabledError,
    BitcoinIntegrationError,
    BitcoinMainnetGuardError,
    BitcoinNetworkMismatchError,
)
from gajahmada_ai.bitcoin.models import (
    BitcoinNetwork,
    BitcoinNetworkInfo,
    BitcoinNodeHealth,
    BitcoinSubsystemStatus,
)
from gajahmada_ai.bitcoin.rpc_client import BitcoinRPCClient


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class BitcoinNodeMonitor:
    """Monitors Bitcoin Core health, sync progress, network match, and readiness."""

    def __init__(
        self,
        config: BitcoinConfig,
        rpc_client: Optional[BitcoinRPCClient] = None,
    ):
        self.config = config
        self.rpc = rpc_client or BitcoinRPCClient(config)
        self._last_successful_check: Optional[str] = None
        self._last_health: Optional[BitcoinNodeHealth] = None

    @staticmethod
    def _is_synced(
        ibd: Optional[bool],
        verification_progress: Optional[float],
        blocks: Optional[int],
        headers: Optional[int],
        network: Optional[BitcoinNetwork],
    ) -> bool:
        if ibd is True:
            return False
        if network == BitcoinNetwork.REGTEST:
            # Regtest with 0 blocks or matching headers is considered locally synced
            if blocks is not None and headers is not None:
                return blocks >= headers
            return True
        if verification_progress is not None and verification_progress >= 0.999:
            return True
        if blocks is not None and headers is not None and headers > 0:
            return blocks >= headers
        return False

    def _compute_mainnet_financial_ready(self, health: BitcoinNodeHealth) -> bool:
        if self.config.network != BitcoinNetwork.MAINNET:
            return False
        return bool(
            self.config.enabled
            and self.config.allow_mainnet_financial
            and health.connected
            and health.network_matches
            and health.synced
            and health.initial_block_download is False
        )

    def check_health(self, *, strict_network: bool = False) -> BitcoinNodeHealth:
        """Query Bitcoin Core and return truthful health & sync status."""
        if not self.config.enabled:
            health = BitcoinNodeHealth(
                enabled=False,
                connected=False,
                status="NOT_CONFIGURED",
                configured_network=self.config.network.value,
                last_successful_rpc_check=self._last_successful_check,
            )
            self._last_health = health
            return health

        try:
            chain_info = self.rpc.get_blockchain_info()
            net_info = self.rpc.get_network_info()
            wallet_info = self.rpc.get_wallet_info() if self.config.wallet_enabled else None
        except BitcoinIntegrationError as exc:
            health = BitcoinNodeHealth(
                enabled=True,
                connected=False,
                status="UNAVAILABLE",
                configured_network=self.config.network.value,
                last_successful_rpc_check=self._last_successful_check,
                error=str(exc),
            )
            self._last_health = health
            return health

        raw_chain = str(chain_info.get("chain") or "")
        try:
            reported_net = BitcoinNetwork.from_rpc_chain(raw_chain)
            reported_net_str = reported_net.value
        except ValueError:
            reported_net = None
            reported_net_str = raw_chain or "unknown"

        network_matches = reported_net == self.config.network
        blocks = chain_info.get("blocks") if isinstance(chain_info.get("blocks"), int) else None
        headers = chain_info.get("headers") if isinstance(chain_info.get("headers"), int) else None
        raw_prog = chain_info.get("verificationprogress")
        ver_prog = round(float(raw_prog), 6) if isinstance(raw_prog, (int, float)) else None
        ibd = chain_info.get("initialblockdownload")
        ibd_bool = bool(ibd) if isinstance(ibd, bool) else None
        pruned = chain_info.get("pruned")
        pruned_bool = bool(pruned) if isinstance(pruned, bool) else None
        node_mode = "pruned" if pruned_bool is True else ("full" if pruned_bool is False else "unknown")

        synced = self._is_synced(ibd_bool, ver_prog, blocks, headers, reported_net)
        peer_count = net_info.get("connections") if isinstance(net_info.get("connections"), int) else None
        core_version = net_info.get("version") if isinstance(net_info.get("version"), int) else None
        subversion = str(net_info.get("subversion") or "") or None

        wallet_available = isinstance(wallet_info, dict)
        wallet_name = str(wallet_info.get("walletname") or "") or None if wallet_available else None

        now_iso = _utc_now_iso()
        self._last_successful_check = now_iso

        mismatch_err: Optional[str] = None
        if not network_matches:
            mismatch_err = (
                f"Bitcoin network mismatch: configured={self.config.network.value}, "
                f"node_reported={reported_net_str}"
            )
            status = "DEGRADED"
        elif not synced:
            status = "DEGRADED"
        else:
            status = "HEALTHY"

        health = BitcoinNodeHealth(
            enabled=True,
            connected=True,
            status=status,
            configured_network=self.config.network.value,
            reported_network=reported_net_str,
            network_matches=network_matches,
            core_version=core_version,
            subversion=subversion,
            block_height=blocks,
            header_height=headers,
            verification_progress=ver_prog,
            initial_block_download=ibd_bool,
            synced=synced,
            pruned=pruned_bool,
            node_mode=node_mode,
            peer_count=peer_count,
            wallet_available=wallet_available,
            wallet_name=wallet_name,
            last_successful_rpc_check=now_iso,
            error=mismatch_err,
        )
        health.mainnet_financial_ready = self._compute_mainnet_financial_ready(health)
        self._last_health = health

        if strict_network and not network_matches:
            raise BitcoinNetworkMismatchError(mismatch_err or "Bitcoin network mismatch.")

        return health

    def get_network_summary(self) -> BitcoinNetworkInfo:
        h = self.check_health()
        return BitcoinNetworkInfo(
            enabled=h.enabled,
            connected=h.connected,
            configured_network=h.configured_network,
            reported_network=h.reported_network,
            network_matches=h.network_matches,
            block_height=h.block_height,
            header_height=h.header_height,
            verification_progress=h.verification_progress,
            initial_block_download=h.initial_block_download,
            synced=h.synced,
            peer_count=h.peer_count,
            core_version=h.core_version,
            subversion=h.subversion,
            pruned=h.pruned,
            error=h.error,
        )

    def get_subsystem_status(
        self,
        *,
        identity_verified: bool = False,
        anchoring_active: bool = False,
        settlement_active: bool = False,
    ) -> BitcoinSubsystemStatus:
        h = self.check_health()
        return BitcoinSubsystemStatus(
            bitcoin_connector_active=bool(h.enabled and h.connected and h.network_matches),
            bitcoin_rpc_connected=h.connected,
            bitcoin_node_synced=h.synced,
            bitcoin_wallet_available=h.wallet_available,
            bitcoin_identity_verified=bool(h.enabled and self.config.identity_enabled and identity_verified),
            bitcoin_anchoring_active=bool(h.enabled and self.config.anchoring_enabled and anchoring_active),
            bitcoin_settlement_active=bool(h.enabled and self.config.settlement_enabled and settlement_active),
            mainnet_financial_enabled=bool(self.config.enabled and self.config.allow_mainnet_financial),
            mainnet_financial_ready=h.mainnet_financial_ready,
            configured_network=h.configured_network,
            reported_network=h.reported_network,
            health_status=h.status,
            feature_flags=self.config.feature_flags_dict(),
            config_summary=self.config.safe_dict(),
            last_successful_rpc_check=h.last_successful_rpc_check,
            error=h.error,
        )

    def assert_financial_operation_allowed(self) -> BitcoinNodeHealth:
        """Fail-closed readiness guard before any funds-bearing Bitcoin operation."""
        if not self.config.enabled:
            raise BitcoinDisabledError("Bitcoin integration is disabled.")
        health = self.check_health(strict_network=True)
        if not health.connected:
            raise BitcoinIntegrationError(health.error or "Bitcoin node unavailable.")
        if self.config.network == BitcoinNetwork.MAINNET and not health.mainnet_financial_ready:
            raise BitcoinMainnetGuardError(
                "Mainnet financial operations are blocked until GAJAHMADA_BITCOIN_ALLOW_MAINNET_FINANCIAL=true "
                "and the Bitcoin Core node is fully synchronized."
            )
        return health
