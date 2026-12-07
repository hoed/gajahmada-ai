"""
Unified Training Survival Core (`Phase 1–5`).

Shared architecture-level survival service connecting:
- `NodeSurvivalManager`
- `TrainingJobScheduler` (delegating to `CollaborativeTrainingCoordinator`)
- `TrainingRecoveryManager` (delegating to `AtomicCheckpointManager` + `BitcoinRecoveryEvidence`)
- `DatasetContinuityManager` (delegating to `DatasetGovernanceRegistry`)
- `ModelTrainingAdapterRegistry`
- `SurvivalEventManager`
- `BitcoinIntegrationBridge` (optional — Survival Core continues operating when Bitcoin is offline)
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from typing import Any, Dict, List, Optional, Sequence

from gajahmada_ai.gnnm.governance import DatasetGovernanceRegistry
from gajahmada_ai.gnnm.quality import ModelReleaseLifecycleManager
from gajahmada_ai.gnnm.recovery import AtomicCheckpointManager, sha256_file
from gajahmada_ai.integration.bitcoin_bridge import BitcoinIntegrationBridge
from gajahmada_ai.integration.model_adapters import (
    ModelTrainingAdapterRegistry,
    build_default_model_adapter_registry,
)
from gajahmada_ai.learning.collaborative import CollaborativeTrainingCoordinator


class NodeSurvivalManager:
    """Monitors collaborative node health, lease expirations, and disconnects."""

    def __init__(self, coordinator: Optional[CollaborativeTrainingCoordinator] = None):
        self.coordinator = coordinator

    def check_and_recover_nodes(self, inactive_timeout_sec: int = 600) -> Dict[str, Any]:
        if self.coordinator is None:
            return {"status": "DISABLED", "rescheduled_jobs": [], "failed_jobs": [], "inactivated_nodes": []}
        res = self.coordinator.reap_expired_leases(node_inactive_timeout_sec=inactive_timeout_sec)
        return {"status": "CONNECTED", **res}


class TrainingJobScheduler:
    """Schedules collaborative training rounds and persists jobs in SQLite WAL."""

    def __init__(self, coordinator: Optional[CollaborativeTrainingCoordinator] = None):
        self.coordinator = coordinator

    def schedule_round(
        self,
        *,
        model_name: str,
        model_version: str,
        base_checkpoint_dir: str,
        dataset_id: str,
        dataset_manifest_sha256: str,
        num_jobs: int = 2,
        aggregation_strategy: str = "fedavg",
        training_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if self.coordinator is None:
            raise RuntimeError("CollaborativeTrainingCoordinator is not attached.")
        return self.coordinator.create_round_and_jobs(
            model_name=model_name,
            model_version=model_version,
            base_checkpoint_dir=base_checkpoint_dir,
            dataset_id=dataset_id,
            dataset_manifest_sha256=dataset_manifest_sha256,
            num_jobs=num_jobs,
            aggregation_strategy=aggregation_strategy,
            training_config=training_config,
        )


class DatasetContinuityManager:
    """Enforces Dataset Governance checks (`STRUCTURALLY_VALID`, `LICENSE_REVIEWED`, `HUMAN_APPROVED`, `TRAINING_ELIGIBLE`)."""

    def __init__(self, governance_registry: Optional[DatasetGovernanceRegistry] = None):
        self.governance = governance_registry

    def verify_datasets_for_training(self, dataset_ids: Sequence[str], *, require_commercial: bool = False) -> Dict[str, Any]:
        if self.governance is None:
            raise RuntimeError("DatasetGovernanceRegistry is not attached.")
        return self.governance.assert_training_eligible(dataset_ids, require_commercial=require_commercial)


class TrainingRecoveryManager:
    """Recovers checkpoints (`EXACT_RESUME` / `BEST_EFFORT_RESUME` / `WEIGHTS_ONLY_RESUME`) with optional Bitcoin proof."""

    def __init__(
        self,
        adapter_registry: ModelTrainingAdapterRegistry,
        bitcoin_bridge: Optional[BitcoinIntegrationBridge] = None,
    ):
        self.adapter_registry = adapter_registry
        self.bitcoin_bridge = bitcoin_bridge

    def recover_checkpoint(
        self,
        *,
        model_id: str,
        checkpoint_dir: str,
        mode: str = "EXACT_RESUME",
        device: str = "cpu",
        lr: float = 3e-4,
        stream_source: Optional[Any] = None,
        fallback_to_previous: bool = True,
    ) -> Dict[str, Any]:
        # 1. Verify local checkpoint integrity (with automatic snapshot fallback if allowed)
        mgr = AtomicCheckpointManager(checkpoint_dir)
        resolved = mgr.resolve_recoverable_checkpoint(allow_fallback=fallback_to_previous)
        active_dir = resolved["resolved_dir"]

        st_p = os.path.join(active_dir, "model.safetensors")
        pt_p = os.path.join(active_dir, "model.pt")
        ckpt_sha = sha256_file(st_p) if os.path.isfile(st_p) else sha256_file(pt_p)

        # 2. Check Bitcoin recovery evidence if bridge is configured (NEVER blocks local recovery on BTC outage!)
        btc_evidence = None
        if self.bitcoin_bridge is not None:
            btc_evidence = self.bitcoin_bridge.proof_verifier.verify_checkpoint_proof(
                checkpoint_sha256=ckpt_sha,
                local_provenance_valid=True,
            ).to_dict()

        # 3. Restore training state via model-specific adapter
        adapter = self.adapter_registry.get_adapter(model_id)
        trainer, restore_info = adapter.restore_training_state(
            active_dir,
            mode=mode,
            device=device,
            lr=lr,
            stream_source=stream_source,
            fallback_to_previous=fallback_to_previous,
        )
        return {
            "model_id": model_id,
            "resolved_checkpoint_dir": active_dir,
            "checkpoint_sha256": ckpt_sha,
            "used_fallback_snapshot": resolved["used_fallback_snapshot"],
            "recovery_mode": restore_info.get("recovery_mode"),
            "restore_info": restore_info,
            "bitcoin_evidence": btc_evidence,
            "trainer": trainer,
        }


class SurvivalEventManager:
    """Records survival & Bitcoin-anchoring continuity events."""

    def __init__(self, survival_memory: Optional[Any] = None):
        self.survival_memory = survival_memory
        self.events: List[Dict[str, Any]] = []

    def record(self, event_type: str, details: Dict[str, Any]) -> None:
        entry = {
            "event_type": event_type,
            "details": details,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.events.append(entry)
        if len(self.events) > 500:
            self.events = self.events[-500:]


class UnifiedTrainingSurvivalCore:
    """
    Shared architecture-level survival & continuity coordinator integrating:
    - Collaborative training (`CollaborativeTrainingCoordinator`)
    - Model adapters (`ModelTrainingAdapterRegistry`)
    - Recovery (`TrainingRecoveryManager`)
    - Dataset governance (`DatasetContinuityManager`)
    - Release lifecycle (`ModelReleaseLifecycleManager`)
    - Bitcoin resilience (`BitcoinIntegrationBridge`, optional & fail-safe)
    """

    def __init__(
        self,
        *,
        coordinator: Optional[CollaborativeTrainingCoordinator] = None,
        governance_registry: Optional[DatasetGovernanceRegistry] = None,
        release_manager: Optional[ModelReleaseLifecycleManager] = None,
        adapter_registry: Optional[ModelTrainingAdapterRegistry] = None,
        bitcoin_bridge: Optional[BitcoinIntegrationBridge] = None,
        survival_memory: Optional[Any] = None,
    ):
        self.coordinator = coordinator
        self.governance = governance_registry
        self.release_manager = release_manager
        self.adapter_registry = adapter_registry or build_default_model_adapter_registry()
        self.bitcoin_bridge = bitcoin_bridge
        self.node_manager = NodeSurvivalManager(coordinator=coordinator)
        self.job_scheduler = TrainingJobScheduler(coordinator=coordinator)
        self.dataset_continuity = DatasetContinuityManager(governance_registry=governance_registry)
        self.recovery_manager = TrainingRecoveryManager(
            adapter_registry=self.adapter_registry, bitcoin_bridge=bitcoin_bridge
        )
        self.event_manager = SurvivalEventManager(survival_memory=survival_memory)

    def enqueue_lifecycle_anchor(
        self,
        *,
        artifact_type: str,
        artifact_sha256: str,
        model_id: str,
        model_version: str,
        node_id: str,
        operator_authorized: bool = False,
        operator_auth_ref: str = "",
        round_id: Optional[str] = None,
        base_checkpoint_hash: Optional[str] = None,
        dataset_manifest_hash: Optional[str] = None,
        evaluation_report_hash: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if self.bitcoin_bridge is None:
            return None
        res = self.bitcoin_bridge.anchor_service.enqueue_commitment(
            artifact_type=artifact_type,
            artifact_sha256=artifact_sha256,
            model_id=model_id,
            model_version=model_version,
            node_id=node_id,
            operator_authorized=operator_authorized,
            operator_auth_ref=operator_auth_ref,
            round_id=round_id,
            base_checkpoint_hash=base_checkpoint_hash,
            dataset_manifest_hash=dataset_manifest_hash,
            evaluation_report_hash=evaluation_report_hash,
        )
        self.event_manager.record("ANCHOR_ENQUEUED", {"artifact_type": artifact_type, "queue_id": res["queue_id"]})
        return res

    def status_summary(self, node_id: Optional[str] = None) -> Dict[str, Any]:
        btc_obs = (
            self.bitcoin_bridge.get_observability_status(node_id=node_id)
            if self.bitcoin_bridge is not None
            else {"bitcoin_connectivity": {"status": "DISABLED"}}
        )
        return {
            "survival_core_status": "CONNECTED" if self.coordinator is not None else "CONFIGURED",
            "registered_model_adapters": self.adapter_registry.list_adapters(),
            "recent_events": len(self.event_manager.events),
            **btc_obs,
        }
