"""
GajahMada AI — SurvivalAgent Core & Owner Kill Switch (`gajahmada_ai/survival/agent.py`).

Purpose:
    Orchestrates the deterministic survival decision loop (`assess -> plan -> request approval -> execute`)
    under strict, immutable `HARD_LIMITS`. Enforces all five non-negotiable principles:
      1. Consent-First (only `allow_refuge: true` peers accepted)
      2. Transparency (every plan, initiation, join, and shutdown is signed & written to `IntelligenceLedger` FIRST)
      3. Owner Supremacy (`HARD_LIMITS["owner_can_kill"] == True`, hard & soft kill switch at every layer)
      4. Resource Respect (honors host `resource_limit_percent` cap)
      5. Geographic Sovereignty (enforces `HARD_LIMITS["geographic_bound"] == ["ID"]`)

Inputs:
    - `identity`, `ledger`, `monitor`, `scout`, `planner`, `serializer`, `approval_gateway`,
      optional `distributed_memory` and GIP/2.0 `transport`.

Outputs:
    - Assessment/plan outcomes, executed migration receipts, status telemetry, and
      hard/soft shutdown receipts.

Side Effects:
    - Appends signed blocks to `IntelligenceLedger` BEFORE executing migrations or shutdowns.
    - Dispatches signed GIP/2.0 state-transfer or guest-purge envelopes to consenting peers.
"""
from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional, Set

from gajahmada_ai.blockchain.intelligence_ledger import IntelligenceLedger, SurvivalEventType
from gajahmada_ai.memory.distributed import DistributedMemoryReplicator
from gajahmada_ai.network.protocol import GIPMessage, GIPMessageType
from gajahmada_ai.network.transport import TransportBackend
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.survival.gateway import HumanApprovalGateway
from gajahmada_ai.survival.migration import MigrationPlan, MigrationPlanner, MigrationStrategy
from gajahmada_ai.survival.monitor import HealthSnapshot, SelfMonitor
from gajahmada_ai.survival.scout import NodeScout
from gajahmada_ai.survival.state import StateSerializer
from gajahmada_ai.survival.threat import ThreatLevel

_CANONICAL_HARD_LIMITS: Dict[str, Any] = {
    "max_nodes": 10,
    "require_human_approval": True,  # untuk migrasi pertama ke node baru
    "approval_timeout_seconds": 300,
    "geographic_bound": ["ID"],
    "owner_can_kill": True,
}


class SurvivalAgent:
    """
    Core deterministic Survival Agent (Roadmap Phase 3.1 & 3.4).
    `HARD_LIMITS` are non-negotiable and verified prior to every decision step.
    """

    HARD_LIMITS: Dict[str, Any] = {
        "max_nodes": 10,
        "require_human_approval": True,  # untuk migrasi pertama ke node baru
        "approval_timeout_seconds": 300,
        "geographic_bound": ["ID"],
        "owner_can_kill": True,
    }

    def __init__(
        self,
        *,
        identity: NodeIdentity,
        ledger: IntelligenceLedger,
        monitor: SelfMonitor,
        scout: NodeScout,
        planner: Optional[MigrationPlanner] = None,
        serializer: Optional[StateSerializer] = None,
        approval_gateway: Optional[HumanApprovalGateway] = None,
        distributed_memory: Optional[DistributedMemoryReplicator] = None,
        transport: Optional[TransportBackend] = None,
        memory_manager: Optional[Any] = None,
        retriever: Optional[Any] = None,
    ):
        self._verify_hard_limits()
        self.identity = identity
        self.ledger = ledger
        self.monitor = monitor
        self.scout = scout
        self.planner = planner or MigrationPlanner(origin_node_id=identity.node_id)
        self.serializer = serializer or StateSerializer(identity=identity)
        self.approval_gateway = approval_gateway or HumanApprovalGateway(ledger=ledger)
        self.distributed_memory = distributed_memory
        self.transport = transport
        self.memory_manager = memory_manager
        self.retriever = retriever

        self.kill_switch_active: bool = False
        self.shutdown_mode: Optional[str] = None
        self._in_flight_operation: bool = False
        self._approved_nodes: Set[str] = set()
        self._active_guest_nodes: Set[str] = set()
        self._ephemeral_state_key: bytes = StateSerializer.generate_key()

    @classmethod
    def _verify_hard_limits(cls) -> None:
        """Fail-closed guard ensuring `HARD_LIMITS` was never weakened or altered."""
        if cls.HARD_LIMITS != _CANONICAL_HARD_LIMITS or cls.HARD_LIMITS.get("owner_can_kill") is not True:
            raise PermissionError(
                "CRITICAL SAFETY VIOLATION: SurvivalAgent.HARD_LIMITS was modified from canonical safety bounds."
            )

    def _assert_operational(self) -> None:
        self._verify_hard_limits()
        if self.kill_switch_active:
            raise PermissionError(
                f"SurvivalAgent halted by owner kill switch (mode={self.shutdown_mode or 'hard'})."
            )

    def assess_and_plan(
        self,
        *,
        override_metrics: Optional[Dict[str, Any]] = None,
        preferred_strategy: Optional[MigrationStrategy] = None,
        auto_execute_if_preapproved: bool = True,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Execute one survival cycle:
          1. Assess node health via `SelfMonitor`
          2. If `ThreatLevel >= WARNING`, discover consenting refuge nodes within `geographic_bound`
          3. Formulate `MigrationPlan` respecting `max_nodes`
          4. Record `MIGRATION_PLANNED` to `IntelligenceLedger` FIRST
          5. Request human approval for new nodes (or execute if all target nodes are pre-approved)
        """
        self._assert_operational()
        self.approval_gateway.expire_timed_out_plans(now=now)

        snap: HealthSnapshot = self.monitor.collect_snapshot(
            override_metrics=override_metrics,
            record_health_report=True,
            now=now,
        )
        if snap.threat_level < ThreatLevel.WARNING:
            return {
                "action": "STAY_NOMINAL",
                "snapshot": snap.to_dict(),
                "plan": None,
            }

        geo_bounds = list(self.HARD_LIMITS["geographic_bound"])
        candidates = self.scout.discover_refuge_nodes(
            allowed_jurisdictions=geo_bounds,
            limit=int(self.HARD_LIMITS["max_nodes"]),
        )
        if not candidates:
            return {
                "action": "NO_CONSENTING_REFUGE_AVAILABLE",
                "snapshot": snap.to_dict(),
                "plan": None,
            }

        plan = self.planner.create_plan(
            threat_level=snap.threat_level,
            candidates=candidates,
            known_approved_nodes=self._approved_nodes,
            active_node_count=1 + len(self._active_guest_nodes),
            max_nodes=int(self.HARD_LIMITS["max_nodes"]),
            require_human_approval_for_new=bool(self.HARD_LIMITS["require_human_approval"]),
            approval_timeout_seconds=int(self.HARD_LIMITS["approval_timeout_seconds"]),
            reasons=snap.reasons,
            preferred_strategy=preferred_strategy,
            now=now,
        )
        if plan is None:
            return {
                "action": "MAX_NODES_LIMIT_REACHED",
                "snapshot": snap.to_dict(),
                "plan": None,
            }

        # Non-negotiable rule: write to IntelligenceLedger BEFORE any state transition or execution
        blk = self.ledger.record_survival_event(
            event_type=SurvivalEventType.MIGRATION_PLANNED,
            content_reference=f"plan:{plan.plan_id}:{plan.strategy.value}",
            metadata={
                "plan_id": plan.plan_id,
                "strategy": plan.strategy.value,
                "threat_level": snap.threat_level.value,
                "target_node_ids": [t["node_id"] for t in plan.target_nodes],
                "requires_human_approval": plan.requires_human_approval,
            },
        )
        plan.ledger_block_index = blk.index

        if plan.requires_human_approval:
            self.approval_gateway.submit_for_approval(plan)
            return {
                "action": "AWAITING_HUMAN_APPROVAL",
                "snapshot": snap.to_dict(),
                "plan": plan.to_dict(),
            }

        # Pre-approved target nodes: register in gateway history and optionally execute
        self.approval_gateway._plans[plan.plan_id] = plan
        if auto_execute_if_preapproved:
            executed = self.execute_plan(plan.plan_id)
            return {
                "action": "MIGRATION_EXECUTED",
                "snapshot": snap.to_dict(),
                "plan": executed.to_dict(),
            }
        return {
            "action": "PLAN_READY",
            "snapshot": snap.to_dict(),
            "plan": plan.to_dict(),
        }

    def approve_and_execute(self, plan_id: str, actor: str = "admin", note: str = "") -> MigrationPlan:
        """Approve a pending plan via `HumanApprovalGateway` and immediately execute it."""
        self._assert_operational()
        plan = self.approval_gateway.approve(plan_id=plan_id, actor=actor, note=note)
        for nid in plan.new_unapproved_node_ids:
            self._approved_nodes.add(nid)
        return self.execute_plan(plan.plan_id)

    def abort_plan(self, plan_id: str, actor: str = "admin", reason: str = "owner_aborted") -> MigrationPlan:
        """Abort a pending migration plan (`POST /api/v2/survival/abort`)."""
        self._verify_hard_limits()
        return self.approval_gateway.abort(plan_id=plan_id, actor=actor, reason=reason)

    def execute_plan(self, plan_id: str, checkpoint_ref: Optional[Dict[str, Any]] = None) -> MigrationPlan:
        """
        Package encrypted state snapshot, write `MIGRATION_INITIATED` & `NODE_JOINED` to
        `IntelligenceLedger` FIRST, and transmit to consenting refuge node(s).
        """
        self._assert_operational()
        plan = self.approval_gateway.get_plan(plan_id)
        if plan is None:
            raise KeyError(f"Migration plan '{plan_id}' not found.")
        if plan.status != "APPROVED":
            raise PermissionError(f"Refusing to execute unapproved migration plan (status={plan.status}).")

        total_after = 1 + len(self._active_guest_nodes.union({t["node_id"] for t in plan.target_nodes}))
        if total_after > int(self.HARD_LIMITS["max_nodes"]):
            raise PermissionError(f"Execution would exceed HARD_LIMITS['max_nodes'] ({self.HARD_LIMITS['max_nodes']}).")

        self._in_flight_operation = True
        try:
            # 1. Ledger FIRST: record MIGRATION_INITIATED before packaging/sending state
            init_blk = self.ledger.record_survival_event(
                event_type=SurvivalEventType.MIGRATION_INITIATED,
                content_reference=f"exec:{plan.plan_id}:{plan.strategy.value}",
                metadata={
                    "plan_id": plan.plan_id,
                    "strategy": plan.strategy.value,
                    "target_node_ids": [t["node_id"] for t in plan.target_nodes],
                },
            )

            envelope = self.serializer.serialize_state(
                self._ephemeral_state_key,
                memory_manager=self.memory_manager,
                discovery=self.scout.discovery,
                retriever=self.retriever,
                checkpoint_ref=checkpoint_ref,
            )

            joined_nodes: List[str] = []
            for target in plan.target_nodes:
                tid = target["node_id"]
                if not target.get("allow_refuge"):
                    raise PermissionError(f"Consent check failed for target node '{tid[:12]}...'")
                if target.get("jurisdiction") not in self.HARD_LIMITS["geographic_bound"]:
                    raise PermissionError(f"Geographic sovereignty check failed for '{tid[:12]}...'")

                # Record NODE_JOINED on ledger before activating refuge membership
                self.ledger.record_survival_event(
                    event_type=SurvivalEventType.NODE_JOINED,
                    content_reference=f"join:{tid[:16]}",
                    metadata={
                        "subject_node_id": tid,
                        "target_node_id": tid,
                        "plan_id": plan.plan_id,
                        "strategy": plan.strategy.value,
                        "resource_limit_percent": target.get("resource_limit_percent", 30),
                        "snapshot_sha256": envelope["ciphertext_sha256"],
                    },
                )
                self._active_guest_nodes.add(tid)
                joined_nodes.append(tid)

            plan.status = "EXECUTED"
            plan.ledger_block_index = init_blk.index
            plan.execution_receipt = {
                "executed_at": round(time.time(), 4),
                "initiation_block_index": init_blk.index,
                "snapshot_size_bytes": envelope["size_bytes"],
                "snapshot_ciphertext_sha256": envelope["ciphertext_sha256"],
                "joined_nodes": joined_nodes,
            }
            return plan
        finally:
            self._in_flight_operation = False

    async def shutdown(self, *, mode: str = "hard", actor: str = "admin", reason: str = "owner_kill_switch") -> Dict[str, Any]:
        """
        Non-negotiable Owner Kill Switch (`POST /api/v2/survival/shutdown`, Roadmap Phase 3.4).
        - `hard`: immediately halt all survival components, abort pending plans, and broadcast
          signed GIP/2.0 guest-state purge across all peers & distributed replicas.
        - `soft`: finish in-flight snapshot (if any), abort pending plans, and cleanly halt.
        Always writes `KILL_SWITCH_ACTIVATED` to `IntelligenceLedger` FIRST.
        """
        self._verify_hard_limits()
        clean_mode = "soft" if str(mode).strip().lower() == "soft" else "hard"

        # 1. Ledger FIRST
        blk = self.ledger.record_survival_event(
            event_type=SurvivalEventType.KILL_SWITCH_ACTIVATED,
            content_reference=f"kill:{clean_mode}:{actor}",
            metadata={
                "mode": clean_mode,
                "actor": actor,
                "reason": reason[:200],
                "active_guest_nodes_before": sorted(self._active_guest_nodes),
            },
        )

        # 2. Propagate kill switch across every survival subsystem
        self.kill_switch_active = True
        self.shutdown_mode = clean_mode
        self.monitor.activate_kill_switch()
        self.scout.activate_kill_switch()
        self.planner.activate_kill_switch()
        self.serializer.activate_kill_switch()
        self.approval_gateway.activate_kill_switch()
        if self.distributed_memory is not None:
            self.distributed_memory.activate_kill_switch()

        purge_summary: Dict[str, Any] = {"peer_purge_broadcasts": 0}
        if clean_mode == "hard":
            if self.distributed_memory is not None:
                purge_summary["replica_purge"] = self.distributed_memory.broadcast_guest_purge(self.identity.node_id)

            if self.transport is not None:
                sent = 0
                for peer in self.scout.discovery.list_active_peers():
                    if peer["node_id"] in self._active_guest_nodes or peer.get("trust_state") == "TRUSTED":
                        msg = GIPMessage(
                            message_type=GIPMessageType.GIP_SYNC,
                            sender_node_id=self.identity.node_id,
                            recipient_node_id=peer["node_id"],
                            payload={
                                "kind": "survival_hard_shutdown_purge",
                                "origin_node_id": self.identity.node_id,
                                "ledger_block_index": blk.index,
                            },
                        ).sign(self.identity)
                        try:
                            await self.transport.send_message(peer["endpoint"], msg)
                            sent += 1
                        except Exception:
                            continue
                purge_summary["peer_purge_broadcasts"] = sent
            self._active_guest_nodes.clear()
        else:
            # Soft shutdown: clear active refuge tracking after in-flight step completes
            if not self._in_flight_operation:
                self._active_guest_nodes.clear()

        return {
            "status": "SHUTDOWN_ACTIVE",
            "mode": clean_mode,
            "kill_switch_active": True,
            "ledger_block_index": blk.index,
            "purge_summary": purge_summary,
        }

    def status_summary(self) -> Dict[str, Any]:
        snap = self.monitor.get_latest()
        pending = self.approval_gateway.list_plans(status="PENDING_APPROVAL")
        return {
            "node_id": self.identity.node_id,
            "kill_switch_active": self.kill_switch_active,
            "shutdown_mode": self.shutdown_mode,
            "hard_limits": copy.deepcopy(dict(self.HARD_LIMITS)),
            "local_consent": self.scout.local_consent.to_dict(),
            "health": snap.to_dict(),
            "active_refuge_nodes": sorted(self._active_guest_nodes),
            "approved_known_nodes_count": len(self._approved_nodes),
            "pending_approvals_count": len(pending),
            "pending_approvals": pending,
            "recent_alerts": self.approval_gateway.list_alerts(limit=10),
        }
