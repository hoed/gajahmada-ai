"""
Bitcoin Wallet Adapter & Proof-of-Ownership Verifier (`gajahmada_ai/bitcoin/wallet_adapter.py`).

Security invariants:
- Never requests, accepts, or stores seed phrases, mnemonics, or private keys.
- Never signs transactions automatically.
- Validates Bitcoin address syntax, address type, and network compatibility.
- Supports pluggable proof-of-ownership verification (BIP-322 audited verifier
  or Bitcoin Core `verifymessage` for compatible address types) — strictly fail-closed.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, Optional, Tuple

from gajahmada_ai.bitcoin.bip322 import verify_bip322_simple
from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.exceptions import (
    BitcoinDisabledError,
    BitcoinIntegrationError,
    BitcoinNetworkMismatchError,
)
from gajahmada_ai.bitcoin.models import BitcoinNetwork
from gajahmada_ai.bitcoin.rpc_client import BitcoinRPCClient

# Base58Check alphabet (excludes 0, O, I, l)
_B58_CHARS = r"[1-9A-HJ-NP-Za-km-z]"
# Bech32 / Bech32m data alphabet
_BECH32_CHARS = r"[02-9ac-hj-np-z]"

_ADDR_PATTERNS: Tuple[Tuple[re.Pattern[str], str, Tuple[BitcoinNetwork, ...]], ...] = (
    # Taproot (Bech32m, witness v1 = 'p')
    (re.compile(rf"^bc1p{_BECH32_CHARS}{{58}}$"), "P2TR", (BitcoinNetwork.MAINNET,)),
    (re.compile(rf"^tb1p{_BECH32_CHARS}{{58}}$"), "P2TR", (BitcoinNetwork.TESTNET, BitcoinNetwork.SIGNET)),
    (re.compile(rf"^bcrt1p{_BECH32_CHARS}{{58}}$"), "P2TR", (BitcoinNetwork.REGTEST,)),
    # Native SegWit v0 (Bech32, witness v0 = 'q') — P2WPKH (38 chars) or P2WSH (58 chars)
    (re.compile(rf"^bc1q{_BECH32_CHARS}{{38}}$"), "P2WPKH", (BitcoinNetwork.MAINNET,)),
    (re.compile(rf"^bc1q{_BECH32_CHARS}{{58}}$"), "P2WSH", (BitcoinNetwork.MAINNET,)),
    (re.compile(rf"^tb1q{_BECH32_CHARS}{{38}}$"), "P2WPKH", (BitcoinNetwork.TESTNET, BitcoinNetwork.SIGNET)),
    (re.compile(rf"^tb1q{_BECH32_CHARS}{{58}}$"), "P2WSH", (BitcoinNetwork.TESTNET, BitcoinNetwork.SIGNET)),
    (re.compile(rf"^bcrt1q{_BECH32_CHARS}{{38}}$"), "P2WPKH", (BitcoinNetwork.REGTEST,)),
    (re.compile(rf"^bcrt1q{_BECH32_CHARS}{{58}}$"), "P2WSH", (BitcoinNetwork.REGTEST,)),
    # Legacy P2PKH / P2SH
    (re.compile(rf"^1{_B58_CHARS}{{25,34}}$"), "P2PKH", (BitcoinNetwork.MAINNET,)),
    (re.compile(rf"^3{_B58_CHARS}{{25,34}}$"), "P2SH", (BitcoinNetwork.MAINNET,)),
    (
        re.compile(rf"^[mn]{_B58_CHARS}{{25,34}}$"),
        "P2PKH",
        (BitcoinNetwork.TESTNET, BitcoinNetwork.SIGNET, BitcoinNetwork.REGTEST),
    ),
    (
        re.compile(rf"^2{_B58_CHARS}{{25,34}}$"),
        "P2SH",
        (BitcoinNetwork.TESTNET, BitcoinNetwork.SIGNET, BitcoinNetwork.REGTEST),
    ),
)

ProofVerifierFn = Callable[[str, str, str, str], bool]


def classify_bitcoin_address(address: str) -> Tuple[str, Tuple[BitcoinNetwork, ...]]:
    """Return `(address_type, allowed_networks)` or raise ValueError if invalid."""
    clean = (address or "").strip()
    if not clean or len(clean) > 90:
        raise ValueError("Invalid Bitcoin address length.")
    # Bech32 addresses are case-insensitive only when uniform case; normalize lower for bc1/tb1/bcrt1
    probe = clean.lower() if clean.lower().startswith(("bc1", "tb1", "bcrt1")) else clean
    for pattern, addr_type, nets in _ADDR_PATTERNS:
        if pattern.match(probe):
            return addr_type, nets
    raise ValueError("Unsupported or malformed Bitcoin address.")


def validate_address_for_network(address: str, expected_network: BitcoinNetwork) -> str:
    """Validate address syntax and verify it belongs to `expected_network`. Returns `address_type`."""
    addr_type, allowed_nets = classify_bitcoin_address(address)
    if expected_network not in allowed_nets:
        raise BitcoinNetworkMismatchError(
            f"Bitcoin address type {addr_type} is not valid for network '{expected_network.value}'."
        )
    return addr_type


def supported_proof_schemes(address_type: str) -> Tuple[str, ...]:
    """Return supported message-signing schemes for a given Bitcoin address type."""
    if address_type == "P2PKH":
        return ("BITCOIN_SIGNED_MESSAGE",)
    if address_type in ("P2WPKH", "P2TR"):
        return ("BIP322",)
    # P2WSH / P2SH require full script/witness validation not yet enabled -> explicitly unsupported
    return ()


class BitcoinWalletAdapter:
    """
    Provider-agnostic Bitcoin wallet capability & proof-of-ownership adapter.

    Does NOT store private keys or sign transactions. Verifies ownership proofs
    either through an explicitly audited verifier callback (e.g., BIP-322 verifier)
    or via Bitcoin Core RPC `verifymessage` for compatible legacy P2PKH proofs.
    """

    def __init__(
        self,
        config: BitcoinConfig,
        rpc_client: Optional[BitcoinRPCClient] = None,
        proof_verifier: Optional[ProofVerifierFn] = None,
    ):
        self.config = config
        self.rpc = rpc_client
        self._proof_verifier = proof_verifier

    def status(self) -> Dict[str, Any]:
        if not self.config.enabled:
            return {
                "enabled": False,
                "wallet_enabled": False,
                "network": self.config.network.value,
                "wallet_available": False,
                "wallet_name": None,
                "supported_schemes": ["BIP322", "BITCOIN_SIGNED_MESSAGE"],
                "custody_mode": "NON_CUSTODIAL_PROOF_ONLY",
            }
        wallet_info = None
        if self.config.wallet_enabled and self.rpc is not None:
            try:
                wallet_info = self.rpc.get_wallet_info()
            except BitcoinIntegrationError:
                wallet_info = None
        return {
            "enabled": True,
            "wallet_enabled": self.config.wallet_enabled,
            "network": self.config.network.value,
            "wallet_available": isinstance(wallet_info, dict),
            "wallet_name": str(wallet_info.get("walletname")) if isinstance(wallet_info, dict) and wallet_info.get("walletname") else None,
            "supported_schemes": ["BIP322", "BITCOIN_SIGNED_MESSAGE"],
            "supported_bip322_address_types": ["P2WPKH", "P2TR"],
            "production_bip322_verifier": "pure_python_bip322_simple" if self._proof_verifier is None else "custom_injected",
            "custody_mode": "NON_CUSTODIAL_PROOF_ONLY",
        }

    def verify_ownership_proof(
        self,
        *,
        address: str,
        message: str,
        signature: str,
        proof_scheme: str = "BIP322",
    ) -> Tuple[bool, str]:
        """
        Verify a cryptographic proof of Bitcoin address ownership (fail-closed).

        Returns `(is_valid, reason)`.
        """
        if not self.config.enabled:
            raise BitcoinDisabledError("Bitcoin integration is disabled.")

        try:
            addr_type = validate_address_for_network(address, self.config.network)
        except (ValueError, BitcoinNetworkMismatchError) as exc:
            return False, str(exc)

        scheme = (proof_scheme or "BIP322").strip().upper()
        allowed = supported_proof_schemes(addr_type)
        if scheme not in allowed:
            return False, f"Proof scheme '{scheme}' is not supported for address type '{addr_type}'."

        if not signature or len(signature.strip()) < 16 or not message:
            return False, "Missing or malformed signature/message."

        # 1. Explicit custom verifier (e.g., hardware/external audited verifier or isolated unit tests)
        if self._proof_verifier is not None:
            try:
                ok = bool(self._proof_verifier(address.strip(), message, signature.strip(), scheme))
                return (True, "VERIFIED_BY_ADAPTER") if ok else (False, "INVALID_SIGNATURE")
            except Exception as exc:
                return False, f"VERIFIER_ERROR:{type(exc).__name__}"

        # 2. Production BIP-322 Simple verifier (P2WPKH SegWit v0 & P2TR Taproot v1)
        if scheme == "BIP322" and addr_type in ("P2WPKH", "P2TR"):
            return verify_bip322_simple(
                address.strip(),
                message,
                signature.strip(),
                expected_network=self.config.network,
            )

        # 3. Bitcoin Core `verifymessage` RPC fallback (legacy P2PKH / BITCOIN_SIGNED_MESSAGE only)
        if scheme == "BITCOIN_SIGNED_MESSAGE" and addr_type == "P2PKH" and self.rpc is not None:
            try:
                res = self.rpc.call("verifymessage", [address.strip(), signature.strip(), message])
                return (True, "VERIFIED_BY_BITCOIN_CORE_RPC") if res is True else (False, "INVALID_SIGNATURE")
            except BitcoinIntegrationError as exc:
                return False, f"RPC_VERIFY_FAILED:{exc}"

        return False, f"UNSUPPORTED_PROOF_SCHEME_OR_ADDRESS_TYPE:{scheme}:{addr_type}"
