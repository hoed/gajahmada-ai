"""
Bitcoin On-Chain Payment & Transaction Verifier (Phase 6).

Verifies destination address, exact satoshi amount, confirmation threshold,
and reorganization status against Bitcoin Core RPC without ever trusting
unconfirmed mempool transactions as final payment.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from gajahmada_ai.bitcoin.confirmation_tracker import ConfirmationTracker
from gajahmada_ai.bitcoin.exceptions import BitcoinIntegrationError
from gajahmada_ai.bitcoin.rpc_client import BitcoinRPCClient


@dataclass
class PaymentVerificationResult:
    txid: str
    valid: bool
    status: str  # AUTHORIZED | MEMPOOL_PENDING | AMOUNT_MISMATCH | DESTINATION_MISMATCH | REORGED | NOT_FOUND | RPC_UNAVAILABLE
    received_sats: int = 0
    expected_sats: int = 0
    confirmations: int = 0
    required_confirmations: int = 1
    block_hash: Optional[str] = None
    reorg_detected: bool = False
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "txid": self.txid,
            "valid": self.valid,
            "status": self.status,
            "received_sats": self.received_sats,
            "expected_sats": self.expected_sats,
            "confirmations": self.confirmations,
            "required_confirmations": self.required_confirmations,
            "block_hash": self.block_hash,
            "reorg_detected": self.reorg_detected,
            "reason": self.reason,
        }


def _extract_vout_addresses(vout: Dict[str, Any]) -> List[str]:
    spk = vout.get("scriptPubKey") or {}
    addrs: List[str] = []
    if isinstance(spk.get("address"), str) and spk["address"].strip():
        addrs.append(spk["address"].strip())
    if isinstance(spk.get("addresses"), list):
        for a in spk["addresses"]:
            if isinstance(a, str) and a.strip() and a.strip() not in addrs:
                addrs.append(a.strip())
    return addrs


class BitcoinTransactionVerifier:
    """Verifies on-chain Bitcoin payments against quote expectations."""

    def __init__(
        self,
        rpc_client: BitcoinRPCClient,
        confirmation_tracker: Optional[ConfirmationTracker] = None,
    ):
        self.rpc = rpc_client
        self.tracker = confirmation_tracker or ConfirmationTracker(rpc_client)

    def verify_payment(
        self,
        *,
        txid: str,
        expected_address: str,
        expected_sats: int,
        required_confirmations: int = 1,
        allow_zero_conf: bool = False,
        known_block_hash: Optional[str] = None,
    ) -> PaymentVerificationResult:
        req_conf = max(1, int(required_confirmations))
        conf_status = self.tracker.check_transaction(
            txid,
            required_confirmations=req_conf,
            known_block_hash=known_block_hash,
        )

        if conf_status.state == "RPC_UNAVAILABLE":
            return PaymentVerificationResult(
                txid=txid,
                valid=False,
                status="RPC_UNAVAILABLE",
                expected_sats=expected_sats,
                required_confirmations=req_conf,
                reason=conf_status.error or "Bitcoin RPC unavailable.",
            )

        if conf_status.state == "NOT_FOUND":
            return PaymentVerificationResult(
                txid=txid,
                valid=False,
                status="NOT_FOUND",
                expected_sats=expected_sats,
                required_confirmations=req_conf,
                reason="Transaction not found in mempool or blockchain.",
            )

        if conf_status.state == "REORGED":
            return PaymentVerificationResult(
                txid=txid,
                valid=False,
                status="REORGED",
                expected_sats=expected_sats,
                confirmations=conf_status.confirmations,
                required_confirmations=req_conf,
                block_hash=conf_status.block_hash,
                reorg_detected=True,
                reason=conf_status.error or "Chain reorganization detected.",
            )

        # Inspect transaction outputs for exact destination & satoshi value
        try:
            raw_tx = self.rpc.call("getrawtransaction", [txid, True])
        except BitcoinIntegrationError as exc:
            return PaymentVerificationResult(
                txid=txid,
                valid=False,
                status="RPC_UNAVAILABLE",
                expected_sats=expected_sats,
                required_confirmations=req_conf,
                reason=str(exc),
            )

        vouts = raw_tx.get("vout") if isinstance(raw_tx, dict) else None
        if not isinstance(vouts, list):
            return PaymentVerificationResult(
                txid=txid,
                valid=False,
                status="DESTINATION_MISMATCH",
                expected_sats=expected_sats,
                required_confirmations=req_conf,
                reason="Transaction missing outputs (vout).",
            )

        target_norm = expected_address.strip().lower() if expected_address.strip().lower().startswith(("bc1", "tb1", "bcrt1")) else expected_address.strip()
        matched_sats = 0
        matched_any_output = False
        for out in vouts:
            if not isinstance(out, dict):
                continue
            addrs = _extract_vout_addresses(out)
            norm_addrs = [a.lower() if a.lower().startswith(("bc1", "tb1", "bcrt1")) else a for a in addrs]
            if target_norm in norm_addrs:
                matched_any_output = True
                val_btc = float(out.get("value") or 0.0)
                matched_sats += int(round(val_btc * 100_000_000))

        if not matched_any_output:
            return PaymentVerificationResult(
                txid=txid,
                valid=False,
                status="DESTINATION_MISMATCH",
                received_sats=0,
                expected_sats=expected_sats,
                confirmations=conf_status.confirmations,
                required_confirmations=req_conf,
                block_hash=conf_status.block_hash,
                reason="Transaction does not pay the expected destination Bitcoin address.",
            )

        if matched_sats < int(expected_sats):
            return PaymentVerificationResult(
                txid=txid,
                valid=False,
                status="AMOUNT_MISMATCH",
                received_sats=matched_sats,
                expected_sats=expected_sats,
                confirmations=conf_status.confirmations,
                required_confirmations=req_conf,
                block_hash=conf_status.block_hash,
                reason=f"Received {matched_sats} sats < expected {expected_sats} sats.",
            )

        if conf_status.state == "CONFIRMED" or (allow_zero_conf and conf_status.state == "MEMPOOL"):
            return PaymentVerificationResult(
                txid=txid,
                valid=True,
                status="AUTHORIZED",
                received_sats=matched_sats,
                expected_sats=expected_sats,
                confirmations=conf_status.confirmations,
                required_confirmations=req_conf,
                block_hash=conf_status.block_hash,
                reason="Payment verified and meets confirmation policy.",
            )

        return PaymentVerificationResult(
            txid=txid,
            valid=False,
            status="MEMPOOL_PENDING",
            received_sats=matched_sats,
            expected_sats=expected_sats,
            confirmations=conf_status.confirmations,
            required_confirmations=req_conf,
            block_hash=conf_status.block_hash,
            reason=f"Awaiting confirmations ({conf_status.confirmations}/{req_conf}).",
        )
