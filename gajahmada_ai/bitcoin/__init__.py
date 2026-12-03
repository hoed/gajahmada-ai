"""
GajahMada AI — Hybrid Bitcoin Integration Package (`gajahmada_ai/bitcoin/`).

Independent, optional external infrastructure layer integrating Bitcoin Core
connectivity, network monitoring, and (in subsequent phases) hybrid wallet
identity, anchoring, and settlement without replacing GNNM, GIP, Ed25519 node
identity, MetaMask SIWE, IntelligenceLedger, or CreditLedger.
"""
from gajahmada_ai.bitcoin.anchoring import (
    ANCHOR_SUBJECT_CODES,
    BitcoinAnchoringService,
    build_op_return_commitment,
)
from gajahmada_ai.bitcoin.bip322 import (
    decode_segwit_address,
    encode_segwit_address,
    verify_bip322_simple,
)
from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.confirmation_tracker import ConfirmationStatus, ConfirmationTracker
from gajahmada_ai.bitcoin.exceptions import (
    BitcoinDisabledError,
    BitcoinIntegrationError,
    BitcoinMainnetGuardError,
    BitcoinNetworkMismatchError,
    BitcoinRPCAuthError,
    BitcoinRPCConnectionError,
    BitcoinRPCResponseError,
    BitcoinRPCTimeoutError,
)
from gajahmada_ai.bitcoin.gip_adapter import BitcoinGIPAdapter
from gajahmada_ai.bitcoin.identity_binding import (
    BitcoinIdentityBindingService,
    build_node_ownership_payload,
    sign_node_ownership_request,
)
from gajahmada_ai.bitcoin.models import (
    BitcoinNetwork,
    BitcoinNetworkInfo,
    BitcoinNodeHealth,
    BitcoinSubsystemStatus,
)
from gajahmada_ai.bitcoin.node_monitor import BitcoinNodeMonitor
from gajahmada_ai.bitcoin.rpc_client import BitcoinRPCClient
from gajahmada_ai.bitcoin.settlement import (
    ALLOWED_SERVICE_CATEGORIES,
    BitcoinSettlementService,
    LightningPaymentAdapter,
    SETTLEMENT_POLICY_NOTICE,
)
from gajahmada_ai.bitcoin.transaction_verifier import (
    BitcoinTransactionVerifier,
    PaymentVerificationResult,
)
from gajahmada_ai.bitcoin.wallet_adapter import (
    BitcoinWalletAdapter,
    classify_bitcoin_address,
    validate_address_for_network,
)

__all__ = [
    "ALLOWED_SERVICE_CATEGORIES",
    "ANCHOR_SUBJECT_CODES",
    "BitcoinAnchoringService",
    "BitcoinConfig",
    "BitcoinSettlementService",
    "BitcoinTransactionVerifier",
    "LightningPaymentAdapter",
    "PaymentVerificationResult",
    "SETTLEMENT_POLICY_NOTICE",
    "ConfirmationStatus",
    "ConfirmationTracker",
    "build_op_return_commitment",
    "BitcoinDisabledError",
    "BitcoinGIPAdapter",
    "BitcoinIdentityBindingService",
    "BitcoinIntegrationError",
    "BitcoinMainnetGuardError",
    "BitcoinNetwork",
    "BitcoinNetworkInfo",
    "BitcoinNetworkMismatchError",
    "BitcoinNodeHealth",
    "BitcoinNodeMonitor",
    "BitcoinRPCAuthError",
    "BitcoinRPCClient",
    "BitcoinRPCConnectionError",
    "BitcoinRPCResponseError",
    "BitcoinRPCTimeoutError",
    "BitcoinSubsystemStatus",
    "BitcoinWalletAdapter",
    "classify_bitcoin_address",
    "validate_address_for_network",
]
