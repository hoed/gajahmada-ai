"""
GajahMada AI — Survival Intelligence Package (`gajahmada_ai/survival/__init__.py`).

Purpose:
    Public exports for the deterministic Survival Intelligence layer (Phases 1–3 & gated Phase 5):
    `SelfMonitor`, `ThreatDetector`, `ThreatLevel`, `NodeScout`, `PeerConsentConfig`,
    `StateSerializer`, `MigrationPlanner`, `MigrationStrategy`, `HumanApprovalGateway`,
    `SurvivalAgent`, and `SurvivalMemory`.

Inputs / Outputs / Side Effects:
    Package re-exports only; importing this module performs zero I/O or network calls.
"""
from gajahmada_ai.survival.agent import SurvivalAgent
from gajahmada_ai.survival.gateway import HumanApprovalGateway
from gajahmada_ai.survival.memory import REQUIRED_CONVERGED_TOKENS, SurvivalMemory
from gajahmada_ai.survival.migration import (
    MigrationPlan,
    MigrationPlanner,
    MigrationStrategy,
    RefugeGuestVault,
    StateSerializer,
    derive_migration_tx_id,
)
from gajahmada_ai.survival.monitor import HealthSnapshot, SelfMonitor
from gajahmada_ai.survival.scout import NodeScout, PeerConsentConfig, RefugeCandidate
from gajahmada_ai.survival.threat import ThreatAssessment, ThreatDetector, ThreatLevel

__all__ = [
    "HealthSnapshot",
    "HumanApprovalGateway",
    "MigrationPlan",
    "MigrationPlanner",
    "MigrationStrategy",
    "NodeScout",
    "PeerConsentConfig",
    "REQUIRED_CONVERGED_TOKENS",
    "RefugeCandidate",
    "RefugeGuestVault",
    "SelfMonitor",
    "StateSerializer",
    "SurvivalAgent",
    "SurvivalMemory",
    "ThreatAssessment",
    "ThreatDetector",
    "ThreatLevel",
    "derive_migration_tx_id",
]
