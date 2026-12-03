"""Typed exception hierarchy for GajahMada Bitcoin integration."""
from __future__ import annotations

from typing import Optional


class BitcoinIntegrationError(Exception):
    """Base error for all Bitcoin integration operations."""


class BitcoinDisabledError(BitcoinIntegrationError):
    """Raised when Bitcoin integration or a specific Bitcoin feature is disabled."""


class BitcoinRPCAuthError(BitcoinIntegrationError):
    """Raised when Bitcoin Core RPC authentication fails (401/403 or unreadable cookie)."""


class BitcoinRPCConnectionError(BitcoinIntegrationError):
    """Raised when Bitcoin Core RPC endpoint is unreachable or refuses connections."""


class BitcoinRPCTimeoutError(BitcoinIntegrationError):
    """Raised when a Bitcoin Core RPC request exceeds connect or request timeout."""


class BitcoinRPCResponseError(BitcoinIntegrationError):
    """Raised when Bitcoin Core returns malformed JSON or a JSON-RPC error payload."""

    def __init__(self, message: str, code: Optional[int] = None):
        super().__init__(message)
        self.code = code


class BitcoinNetworkMismatchError(BitcoinIntegrationError):
    """Raised when the connected Bitcoin Core chain does not match the configured network."""


class BitcoinMainnetGuardError(BitcoinIntegrationError):
    """Raised when a financial operation is attempted on mainnet without explicit operator readiness."""
