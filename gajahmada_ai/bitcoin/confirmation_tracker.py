"""
Bitcoin Transaction Confirmation & Reorganization Tracker (Phase 5).

Distinguishes truthfully between:
  - MEMPOOL (0 confirmations — NEVER treated as final)
  - CONFIRMED (confirmations >= required_confirmations)
  - REORGED (conflicted/negative confirmations or block_hash changed on chain reorg)
  - UNKNOWN / RPC_UNAVAILABLE (recoverable transient RPC interruption)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from gajahmada_ai.bitcoin.exceptions import (
    BitcoinIntegrationError,
    BitcoinRPCResponseError,
)
from gajahmada_ai.bitcoin.rpc_client import BitcoinRPCClient


@dataclass
class ConfirmationStatus:
    txid: str
    state: str  # MEMPOOL | CONFIRMED | REORGED | NOT_FOUND | RPC_UNAVAILABLE
    confirmations: int = 0
    required_confirmations: int = 1
    block_hash: Optional[str] = None
    reorg_detected: bool = False
    previous_block_hash: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "txid": self.txid,
            "state": self.state,
            "confirmations": self.confirmations,
            "required_confirmations": self.required_confirmations,
            "block_hash": self.block_hash,
            "reorg_detected": self.reorg_detected,
            "previous_block_hash": self.previous_block_hash,
            "error": self.error,
        }


class ConfirmationTracker:
    """Tracks on-chain confirmations and detects Bitcoin block reorganizations."""

    def __init__(self, rpc_client: BitcoinRPCClient):
        self.rpc = rpc_client

    def _fetch_tx_info(self, txid: str) -> Optional[Dict[str, Any]]:
        """Query `getrawtransaction(txid, True)` with fallback to `gettransaction(txid)`."""
        try:
            res = self.rpc.call("getrawtransaction", [txid, True])
            if isinstance(res, dict):
                return res
        except BitcoinRPCResponseError as exc:
            # -5: No such mempool or blockchain transaction -> try wallet gettransaction
            if exc.code != -5:
                raise

        try:
            res2 = self.rpc.call("gettransaction", [txid])
            if isinstance(res2, dict):
                return res2
        except BitcoinRPCResponseError as exc:
            if exc.code in (-5, -18, -19, -32601):
                return None
            raise
        return None

    def check_transaction(
        self,
        txid: str,
        *,
        required_confirmations: int = 1,
        known_block_hash: Optional[str] = None,
    ) -> ConfirmationStatus:
        """Return current confirmation state and reorg detection for `txid`."""
        req_conf = max(1, int(required_confirmations))
        try:
            info = self._fetch_tx_info(txid)
        except BitcoinIntegrationError as exc:
            return ConfirmationStatus(
                txid=txid,
                state="RPC_UNAVAILABLE",
                confirmations=0,
                required_confirmations=req_conf,
                previous_block_hash=known_block_hash,
                error=str(exc),
            )

        if info is None:
            # Previously confirmed in a known block, now vanished -> reorged out
            if known_block_hash:
                return ConfirmationStatus(
                    txid=txid,
                    state="REORGED",
                    confirmations=0,
                    required_confirmations=req_conf,
                    block_hash=None,
                    reorg_detected=True,
                    previous_block_hash=known_block_hash,
                    error="Previously confirmed transaction missing after chain reorganization.",
                )
            return ConfirmationStatus(
                txid=txid,
                state="NOT_FOUND",
                confirmations=0,
                required_confirmations=req_conf,
            )

        confs = int(info.get("confirmations") or 0)
        block_hash = str(info.get("blockhash") or "") or None

        # Negative confirmations (Bitcoin Core wallet conflict) or changed block_hash => REORGED
        if confs < 0:
            return ConfirmationStatus(
                txid=txid,
                state="REORGED",
                confirmations=confs,
                required_confirmations=req_conf,
                block_hash=block_hash,
                reorg_detected=True,
                previous_block_hash=known_block_hash,
                error="Transaction conflicted or orphaned by chain reorganization.",
            )

        if known_block_hash and block_hash and block_hash != known_block_hash:
            return ConfirmationStatus(
                txid=txid,
                state="REORGED",
                confirmations=confs,
                required_confirmations=req_conf,
                block_hash=block_hash,
                reorg_detected=True,
                previous_block_hash=known_block_hash,
                error=f"Block hash changed from {known_block_hash[:12]}... to {block_hash[:12]}... (reorg detected).",
            )

        if known_block_hash and confs == 0:
            return ConfirmationStatus(
                txid=txid,
                state="REORGED",
                confirmations=0,
                required_confirmations=req_conf,
                block_hash=None,
                reorg_detected=True,
                previous_block_hash=known_block_hash,
                error="Previously confirmed transaction returned to mempool after reorg.",
            )

        if confs == 0:
            return ConfirmationStatus(
                txid=txid,
                state="MEMPOOL",
                confirmations=0,
                required_confirmations=req_conf,
                block_hash=None,
            )

        state = "CONFIRMED" if confs >= req_conf else "MEMPOOL"
        return ConfirmationStatus(
            txid=txid,
            state=state,
            confirmations=confs,
            required_confirmations=req_conf,
            block_hash=block_hash,
        )
