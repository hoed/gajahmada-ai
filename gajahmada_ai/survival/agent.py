"""
GajahMada AI — SurvivalAgent Core, Real GIP/2.0 Migration & Owner Kill Switch (`gajahmada_ai/survival/agent.py`).

Purpose:
    Orchestrates the deterministic survival decision loop and real two-phase authenticated
    GIP/2.0 distributed state transfer (`PREPARE -> TRANSFER -> VERIFIED ACK -> COMMIT`,
    with automatic partial-failure `ROLLBACK`) under strict, immutable `HARD_LIMITS`.

Non-Negotiable Guarantees (Release 2.7 Hardened):
    1. Zero Simulated Migrations: A transfer without a live `TransportBackend` and
       Ed25519-verified recipient `TRANSFER_ACK` + `COMMIT_ACK` NEVER marks a migration
       committed/executed and NEVER records `NODE_JOINED`.
    2. Recipient-Specific Key Wrapping: Snapshot AES-256-GCM DEKs are ephemeral per target
       and wrapped via X25519 ECDH + HKDF-SHA256 + AES-256-GCM exclusively for each recipient.
    3. Dual-Side Policy Verification: Peer consent (`allow_refuge`), guest capacity, live
       host resource headroom, peer trust/non-revocation, and geographic sovereignty (`["ID"]`)
       are enforced at the sender right before transfer AND re-verified independently at the recipient.
    4. Origin Availability Preservation: Origin node remains available throughout preparation,
       transfer, verification, and any rollback/failure; cutover readiness occurs ONLY after
       verified commit on `FAILOVER`.
    5. Owner Supremacy: Hard/soft kill switch propagates across every survival & memory
       subsystem and aborts/rolls back any in-flight migration immediately.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import copy
import time
from typing import Any, Coroutine, Dict, List, Optional, Set, TypeVar

from gajahmada_ai.blockchain.intelligence_ledger import IntelligenceLedger, SurvivalEventType
from gajahmada_ai.memory.distributed import DistributedMemoryReplicator
from gajahmada_ai.memory.models import MemoryType, VerificationStatus, VisibilityPolicy
from gajahmada_ai.network.discovery import PeerTrustState
from gajahmada_ai.network.protocol import GIPMessage, GIPMessageType
from gajahmada_ai.network.transport import TransportBackend
from gajahmada_ai.security.crypto import NodeIdentity, canonical_json_bytes
from gajahmada_ai.survival.gateway import HumanApprovalGateway
from gajahmada_ai.survival.migration import (
    MigrationPlan,
    MigrationPlanner,
    MigrationStrategy,
    derive_migration_tx_id,
)
from gajahmada_ai.survival.monitor import HealthSnapshot, SelfMonitor
from gajahmada_ai.survival.scout import NodeScout
from gajahmada_ai.survival.state import MAX_SNAPSHOT_BYTES, RefugeGuestVault, StateSerializer
from gajahmada_ai.survival.threat import ThreatLevel

_T = TypeVar("_T")

_CANONICAL_HARD_LIMITS: Dict[str, Any] = {
    "max_nodes": 10,
    "require_human_approval": True,  # untuk migrasi pertama ke node baru
    "approval_timeout_seconds": 300,
    "geographic_bound": ["ID"],
    "owner_can_kill": True,
}

SURVIVAL_RUNTIME_STATES = (
    "LOCAL_ONLY",
    "REPLICATION_PENDING",
    "QUORUM_COMMITTED",
    "MIGRATION_PREPARING",
    "MIGRATION_TRANSFERRING",
    "MIGRATION_VERIFIED",
    "MIGRATION_COMMITTED",
    "MIGRATION_FAILED",
    "KILL_SWITCH_ACTIVE",
)


def _run_coro_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run an async coroutine safely from synchronous callers even if an event loop is active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class SurvivalAgent:
    """
    Core deterministic Survival Agent with real authenticated GIP/2.0 two-phase migration.
    `HARD_LIMITS` are non-negotiable and verified prior to every decision and transfer step.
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
        survival_memory: Optional[Any] = None,
        transport: Optional[TransportBackend] = None,
        memory_manager: Optional[Any] = None,
        retriever: Optional[Any] = None,
        guest_vault: Optional[RefugeGuestVault] = None,
        vault_storage_dir: Optional[str] = None,
        transfer_timeout_sec: float = 8.0,
        max_retries: int = 2,
        retry_backoff_sec: float = 0.15,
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
        self.survival_memory = survival_memory
        self.transport = transport
        self.memory_manager = memory_manager
        self.retriever = retriever
        self.guest_vault = guest_vault or RefugeGuestVault(
            recipient_identity=identity,
            storage_dir=vault_storage_dir,
        )

        self.transfer_timeout_sec = max(0.2, float(transfer_timeout_sec))
        self.max_retries = max(0, min(5, int(max_retries)))
        self.retry_backoff_sec = max(0.0, float(retry_backoff_sec))

        self.kill_switch_active: bool = False
        self.shutdown_mode: Optional[str] = None
        self.origin_available: bool = True
        self.failover_cutover_completed: bool = False
        self._in_flight_operation: bool = False
        self._in_flight_plan_id: Optional[str] = None
        self._in_flight_staged_targets: List[Dict[str, str]] = []
        self._in_flight_kill_event: Optional[asyncio.Event] = None
        self._migration_phase: Optional[str] = None
        self._approved_nodes: Set[str] = set()
        self._active_guest_nodes: Set[str] = set()

    def __repr__(self) -> str:
        return f"<SurvivalAgent node_id={self.identity.node_id[:12]}... state={self.runtime_state}>"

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

    @property
    def runtime_state(self) -> str:
        """
        Truthful runtime state indicator (Priority 6):
          - KILL_SWITCH_ACTIVE
          - MIGRATION_PREPARING | MIGRATION_TRANSFERRING | MIGRATION_VERIFIED | MIGRATION_COMMITTED | MIGRATION_FAILED
          - QUORUM_COMMITTED | REPLICATION_PENDING | LOCAL_ONLY
        """
        if self.kill_switch_active:
            return "KILL_SWITCH_ACTIVE"
        if self._migration_phase in (
            "MIGRATION_PREPARING",
            "MIGRATION_TRANSFERRING",
            "MIGRATION_VERIFIED",
            "MIGRATION_COMMITTED",
            "MIGRATION_FAILED",
        ):
            return self._migration_phase
        if self.distributed_memory is not None and hasattr(self.distributed_memory, "runtime_state"):
            dm_state = self.distributed_memory.runtime_state
            if dm_state in ("QUORUM_COMMITTED", "REPLICATION_PENDING"):
                return dm_state
        return "LOCAL_ONLY"

    # ── Sender Orchestration ──────────────────────────────────────────────────

    async def assess_and_plan_async(
        self,
        *,
        override_metrics: Optional[Dict[str, Any]] = None,
        preferred_strategy: Optional[MigrationStrategy] = None,
        auto_execute_if_preapproved: bool = True,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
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
                "runtime_state": self.runtime_state,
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
                "runtime_state": self.runtime_state,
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
                "runtime_state": self.runtime_state,
                "snapshot": snap.to_dict(),
                "plan": None,
            }

        blk = self.ledger.record_survival_event(
            event_type=SurvivalEventType.MIGRATION_PLANNED,
            content_reference=f"plan:{plan.plan_id}:{plan.strategy.value}",
            metadata={
                "plan_id": plan.plan_id,
                "strategy": plan.strategy.value,
                "threat_level": snap.threat_level.value,
                "target_node_ids": [t["node_id"] for t in plan.target_nodes],
                "migration_tx_ids": dict(plan.migration_tx_ids),
                "requires_human_approval": plan.requires_human_approval,
            },
        )
        plan.ledger_block_index = blk.index

        if plan.requires_human_approval:
            self.approval_gateway.submit_for_approval(plan)
            return {
                "action": "AWAITING_HUMAN_APPROVAL",
                "runtime_state": self.runtime_state,
                "snapshot": snap.to_dict(),
                "plan": plan.to_dict(),
            }

        self.approval_gateway.register_preapproved_plan(plan)
        if auto_execute_if_preapproved:
            executed = await self.execute_plan_async(plan.plan_id)
            action = "MIGRATION_COMMITTED" if executed.is_committed else "MIGRATION_FAILED"
            return {
                "action": action,
                "runtime_state": self.runtime_state,
                "snapshot": snap.to_dict(),
                "plan": executed.to_dict(),
            }
        return {
            "action": "PLAN_READY",
            "runtime_state": self.runtime_state,
            "snapshot": snap.to_dict(),
            "plan": plan.to_dict(),
        }

    def assess_and_plan(
        self,
        *,
        override_metrics: Optional[Dict[str, Any]] = None,
        preferred_strategy: Optional[MigrationStrategy] = None,
        auto_execute_if_preapproved: bool = True,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        return _run_coro_sync(
            self.assess_and_plan_async(
                override_metrics=override_metrics,
                preferred_strategy=preferred_strategy,
                auto_execute_if_preapproved=auto_execute_if_preapproved,
                now=now,
            )
        )

    async def approve_and_execute_async(self, plan_id: str, actor: str = "admin", note: str = "") -> MigrationPlan:
        """
        Approve a pending plan via `HumanApprovalGateway` and execute real GIP/2.0 migration.
        Target nodes are added to `_approved_nodes` ONLY AFTER verified commit succeeds.
        """
        self._assert_operational()
        plan = self.approval_gateway.approve(plan_id=plan_id, actor=actor, note=note)
        return await self.execute_plan_async(plan.plan_id)

    def approve_and_execute(self, plan_id: str, actor: str = "admin", note: str = "") -> MigrationPlan:
        return _run_coro_sync(self.approve_and_execute_async(plan_id=plan_id, actor=actor, note=note))

    def abort_plan(self, plan_id: str, actor: str = "admin", reason: str = "owner_aborted") -> MigrationPlan:
        """Abort a pending migration plan (`POST /api/v2/survival/abort`)."""
        self._verify_hard_limits()
        return self.approval_gateway.abort(plan_id=plan_id, actor=actor, reason=reason)

    def _revalidate_sender_target_policy(self, target: Dict[str, Any]) -> tuple[bool, str, str]:
        """
        Re-verify target trust, non-revocation, explicit consent, capacity, resource limits,
        and geographic sovereignty right before outbound state transfer.
        Returns `(ok, endpoint, error_reason)`.
        """
        tid = str(target.get("node_id") or "").strip()
        if not tid:
            return False, "", "EMPTY_TARGET_NODE_ID"
        if self.identity.is_revoked(tid):
            return False, "", f"TARGET_NODE_REVOKED:{tid[:12]}"
        if self.scout.discovery.get_trust_state(tid) != PeerTrustState.TRUSTED:
            return False, "", f"TARGET_NOT_TRUSTED:{tid[:12]}"

        live_peers = {p["node_id"]: p for p in self.scout.discovery.list_active_peers()}
        peer_desc = live_peers.get(tid)
        endpoint = str((peer_desc or {}).get("endpoint") or target.get("endpoint") or "").strip()
        if not endpoint:
            return False, "", f"MISSING_PEER_ENDPOINT:{tid[:12]}"

        live_prof = self.scout._peer_profiles.get(tid) or target
        if not bool(live_prof.get("allow_refuge", False)):
            return False, endpoint, f"PEER_CONSENT_DENIED:{tid[:12]}"
        geo = str(live_prof.get("jurisdiction") or "").strip().upper()
        if geo not in self.HARD_LIMITS["geographic_bound"]:
            return False, endpoint, f"GEOGRAPHIC_POLICY_VIOLATION:{geo}"
        cur_guests = int(live_prof.get("current_guests", 0))
        max_guests = int(live_prof.get("max_guest_models", 2))
        if cur_guests >= max_guests:
            return False, endpoint, f"GUEST_CAPACITY_FULL:{cur_guests}/{max_guests}"
        ram_gb = float(live_prof.get("ram_gb", 0.0))
        cores = int(live_prof.get("cpu_cores", 0))
        if ram_gb < NodeScout.MIN_RAM_GB or cores < NodeScout.MIN_CPU_CORES:
            return False, endpoint, f"INSUFFICIENT_TARGET_RESOURCES:ram={ram_gb},cores={cores}"
        res_pct = int(live_prof.get("resource_limit_percent", 30))
        if not (5 <= res_pct <= 80):
            return False, endpoint, f"INVALID_RESOURCE_LIMIT_PERCENT:{res_pct}"

        return True, endpoint, "OK"

    async def _send_gip_with_retry(
        self,
        endpoint: str,
        recipient_node_id: str,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Send a freshly signed GIP/2.0 `GIP_SYNC` message (fresh outer `nonce` per wire attempt,
        identical inner `migration_tx_id` for recipient idempotency) with strict timeout & retries.
        """
        if self.transport is None:
            raise RuntimeError("NO_AUTHENTICATED_GIP_TRANSPORT")

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            if self.kill_switch_active:
                raise PermissionError("ABORTED_BY_KILL_SWITCH_IN_FLIGHT")
            msg = GIPMessage(
                message_type=GIPMessageType.GIP_SYNC,
                sender_node_id=self.identity.node_id,
                recipient_node_id=recipient_node_id,
                payload=payload,
            ).sign(self.identity)
            try:
                send_task = asyncio.create_task(self.transport.send_message(endpoint, msg))
                if self._in_flight_kill_event is not None:
                    kill_task = asyncio.create_task(self._in_flight_kill_event.wait())
                    done, pending = await asyncio.wait(
                        {send_task, kill_task},
                        timeout=self.transfer_timeout_sec,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for p_task in pending:
                        p_task.cancel()
                        try:
                            await p_task
                        except (asyncio.CancelledError, Exception):
                            pass
                    if self.kill_switch_active or (kill_task in done and send_task not in done):
                        raise PermissionError("ABORTED_BY_KILL_SWITCH_IN_FLIGHT")
                    if send_task not in done:
                        raise asyncio.TimeoutError(f"GIP send timed out after {self.transfer_timeout_sec}s")
                    res = send_task.result()
                else:
                    res = await asyncio.wait_for(send_task, timeout=self.transfer_timeout_sec)
                if not isinstance(res, dict):
                    raise ValueError("Invalid non-dict GIP response from peer.")
                return res
            except PermissionError:
                raise
            except Exception as exc:
                last_err = exc
                self.scout.discovery.mark_verified_contact(recipient_node_id, alive=False, error=type(exc).__name__)
                if attempt < self.max_retries and not self.kill_switch_active:
                    if self.retry_backoff_sec > 0:
                        await asyncio.sleep(self.retry_backoff_sec * (attempt + 1))
                    continue
                break
        raise TimeoutError(f"TRANSFER_RETRY_EXHAUSTED:{type(last_err).__name__}:{last_err}")

    def _verify_recipient_ack(
        self,
        raw_ack: Any,
        *,
        expected_ack_type: str,
        expected_recipient_id: str,
        expected_tx_id: str,
        expected_plan_id: str,
        expected_ciphertext_sha256: str,
        expected_plaintext_sha256: Optional[str] = None,
    ) -> tuple[bool, Dict[str, Any], str]:
        """
        Verify Ed25519 signature and exact cryptographic bindings on a recipient ACK or NACK.
        """
        if not isinstance(raw_ack, dict):
            return False, {}, "MISSING_RECIPIENT_ACK_OBJECT"
        sig = str(raw_ack.get("signature") or "").strip()
        responder = str(raw_ack.get("recipient_node_id") or "").strip()
        if not sig or responder != expected_recipient_id:
            return False, {}, "ACK_RECIPIENT_ID_OR_SIGNATURE_MISSING"
        if self.identity.is_revoked(expected_recipient_id):
            return False, {}, "RECIPIENT_NODE_REVOKED"

        signable = {k: v for k, v in raw_ack.items() if k != "signature"}
        if not self.identity.verify_dict(signable, sig, expected_recipient_id):
            return False, {}, "INVALID_RECIPIENT_ACK_SIGNATURE"

        if raw_ack.get("migration_tx_id") != expected_tx_id or raw_ack.get("plan_id") != expected_plan_id:
            return False, raw_ack, "ACK_TX_OR_PLAN_ID_MISMATCH"
        if raw_ack.get("origin_node_id") != self.identity.node_id:
            return False, raw_ack, "ACK_ORIGIN_NODE_MISMATCH"

        status = str(raw_ack.get("status") or "").upper()
        if status == "NACK":
            code = str(raw_ack.get("reason_code") or "RECIPIENT_NACK")
            detail = str(raw_ack.get("detail") or "")
            return False, raw_ack, f"RECIPIENT_NACK:{code}:{detail}"

        if status != "ACK" or raw_ack.get("ack_type") != expected_ack_type:
            return False, raw_ack, f"UNEXPECTED_ACK_STATUS:{status}:{raw_ack.get('ack_type')}"
        if raw_ack.get("ciphertext_sha256") != expected_ciphertext_sha256:
            return False, raw_ack, "ACK_CIPHERTEXT_SHA256_MISMATCH"
        if expected_plaintext_sha256 is not None and raw_ack.get("plaintext_sha256") != expected_plaintext_sha256:
            return False, raw_ack, "ACK_PLAINTEXT_SHA256_MISMATCH"
        if str(raw_ack.get("jurisdiction") or "").upper() not in self.HARD_LIMITS["geographic_bound"]:
            return False, raw_ack, f"ACK_GEOGRAPHIC_POLICY_MISMATCH:{raw_ack.get('jurisdiction')}"

        self.scout.discovery.mark_verified_contact(expected_recipient_id, alive=True)
        return True, raw_ack, "VERIFIED"

    async def _rollback_staged_targets(self, plan_id: str, staged_targets: List[Dict[str, str]], reason: str) -> int:
        """Send signed GIP/2.0 rollback notices to all staged/partially-committed targets."""
        if self.transport is None or not staged_targets:
            return 0
        rolled_back = 0
        for item in staged_targets:
            msg = GIPMessage(
                message_type=GIPMessageType.GIP_SYNC,
                sender_node_id=self.identity.node_id,
                recipient_node_id=item["node_id"],
                payload={
                    "kind": "survival_migration_rollback",
                    "plan_id": plan_id,
                    "migration_tx_id": item["migration_tx_id"],
                    "origin_node_id": self.identity.node_id,
                    "reason": reason[:160],
                },
            ).sign(self.identity)
            try:
                await asyncio.wait_for(
                    self.transport.send_message(item["endpoint"], msg),
                    timeout=min(3.0, self.transfer_timeout_sec),
                )
                rolled_back += 1
            except Exception:
                continue
        return rolled_back

    def _fail_migration(
        self,
        plan: MigrationPlan,
        reason: str,
        init_block_index: Optional[int],
        rolled_back_count: int = 0,
    ) -> MigrationPlan:
        """
        Mark migration `MIGRATION_FAILED`, preserve origin availability (`self.origin_available = True`),
        and append signed `MIGRATION_FAILED` block to `IntelligenceLedger`.
        """
        fail_blk = self.ledger.record_survival_event(
            event_type=SurvivalEventType.MIGRATION_FAILED,
            content_reference=f"fail:{plan.plan_id}",
            metadata={
                "plan_id": plan.plan_id,
                "strategy": plan.strategy.value,
                "failure_reason": reason[:240],
                "rolled_back_targets": rolled_back_count,
                "origin_available": True,
            },
        )
        self.origin_available = True
        self._migration_phase = "MIGRATION_FAILED"
        plan.status = "MIGRATION_FAILED"
        plan.failure_reason = reason
        plan.execution_receipt = {
            "committed": False,
            "failed_at": round(time.time(), 4),
            "initiation_block_index": init_block_index,
            "failure_block_index": fail_blk.index,
            "failure_reason": reason,
            "rolled_back_targets": rolled_back_count,
            "origin_available": True,
            "joined_nodes": [],
        }
        return plan

    async def execute_plan_async(
        self,
        plan_id: str,
        checkpoint_ref: Optional[Dict[str, Any]] = None,
    ) -> MigrationPlan:
        """
        Execute real two-phase authenticated GIP/2.0 distributed migration:
          Phase 0 (`MIGRATION_PREPARING`):
            - Atomically consume single-use plan approval (prevents approval reuse)
            - Check `max_nodes`, re-verify live consent/geo/resource bounds, verify `transport` exists
            - Record `MIGRATION_INITIATED` to `IntelligenceLedger` FIRST
          Phase 1 (`MIGRATION_TRANSFERRING` -> `MIGRATION_VERIFIED`):
            - Package state with per-recipient X25519-wrapped AES-256-GCM key & Ed25519 origin signature
            - Send over GIP/2.0 with timeout & bounded retries (`migration_tx_id` idempotency)
            - Verify Ed25519-signed `MIGRATION_TRANSFER_ACK` from EVERY target node
          Phase 2 (`MIGRATION_COMMITTED` or Rollback -> `MIGRATION_FAILED`):
            - Send `survival_migration_commit` and verify Ed25519-signed `MIGRATION_COMMIT_ACK`
            - Record `NODE_JOINED` and `MIGRATION_COMMITTED` ONLY AFTER verified commit ACKs
            - On any failure/NACK/timeout/kill-switch, rollback all staged targets and preserve origin availability
        """
        self._assert_operational()
        # Consume single-use approval atomically (raises PermissionError if unapproved or reused!)
        plan = self.approval_gateway.consume_approval(plan_id)

        total_after = 1 + len(self._active_guest_nodes.union({t["node_id"] for t in plan.target_nodes}))
        if total_after > int(self.HARD_LIMITS["max_nodes"]):
            self._fail_migration(plan, f"MAX_NODES_EXCEEDED:{total_after}>{self.HARD_LIMITS['max_nodes']}", None)
            raise PermissionError(f"Execution would exceed HARD_LIMITS['max_nodes'] ({self.HARD_LIMITS['max_nodes']}).")

        self._in_flight_operation = True
        self._in_flight_plan_id = plan.plan_id
        self._in_flight_staged_targets = []
        self._in_flight_kill_event = asyncio.Event()
        self._migration_phase = "MIGRATION_PREPARING"
        self.origin_available = True
        init_blk_idx: Optional[int] = None

        try:
            # 1. Ledger FIRST: record MIGRATION_INITIATED before packaging/transmitting
            init_blk = self.ledger.record_survival_event(
                event_type=SurvivalEventType.MIGRATION_INITIATED,
                content_reference=f"exec:{plan.plan_id}:{plan.strategy.value}",
                metadata={
                    "plan_id": plan.plan_id,
                    "strategy": plan.strategy.value,
                    "target_node_ids": [t["node_id"] for t in plan.target_nodes],
                    "migration_tx_ids": dict(plan.migration_tx_ids),
                },
            )
            init_blk_idx = init_blk.index

            # 2. Never allow simulated migration without real authenticated transport
            if self.transport is None:
                return self._fail_migration(plan, "NO_AUTHENTICATED_GIP_TRANSPORT", init_blk_idx)

            # 3. Phase 1: Package & transfer per recipient, verifying signed TRANSFER_ACKs
            self._migration_phase = "MIGRATION_TRANSFERRING"
            plan.status = "MIGRATION_TRANSFERRING"

            staged_targets: List[Dict[str, Any]] = []
            for target in plan.target_nodes:
                if self.kill_switch_active:
                    rb = await self._rollback_staged_targets(plan.plan_id, self._in_flight_staged_targets, "kill_switch")
                    return self._fail_migration(plan, "ABORTED_BY_KILL_SWITCH_IN_FLIGHT", init_blk_idx, rb)

                tid = str(target["node_id"])
                tx_id = plan.migration_tx_ids.get(tid) or derive_migration_tx_id(
                    self.identity.node_id, plan.plan_id, tid
                )
                plan.migration_tx_ids[tid] = tx_id

                ok_pol, endpoint, pol_err = self._revalidate_sender_target_policy(target)
                if not ok_pol:
                    rb = await self._rollback_staged_targets(plan.plan_id, self._in_flight_staged_targets, pol_err)
                    return self._fail_migration(plan, pol_err, init_blk_idx, rb)

                envelope = self.serializer.serialize_state_for_recipient(
                    recipient_node_id=tid,
                    migration_tx_id=tx_id,
                    plan_id=plan.plan_id,
                    memory_manager=self.memory_manager,
                    discovery=self.scout.discovery,
                    retriever=self.retriever,
                    checkpoint_ref=checkpoint_ref,
                )

                # Sender-side resource limit check against recipient advertised budget BEFORE transfer
                live_prof = self.scout._peer_profiles.get(tid) or target
                target_ram_bytes = float(live_prof.get("ram_gb", 2.0)) * 1024 * 1024 * 1024
                target_res_pct = max(5, min(80, int(live_prof.get("resource_limit_percent", 30))))
                max_target_budget = min(MAX_SNAPSHOT_BYTES, int(target_ram_bytes * (target_res_pct / 100.0)))
                if int(envelope["size_bytes"]) > max_target_budget:
                    rb = await self._rollback_staged_targets(
                        plan.plan_id, self._in_flight_staged_targets, "SNAPSHOT_EXCEEDS_TARGET_RESOURCE_LIMIT"
                    )
                    return self._fail_migration(
                        plan,
                        f"SNAPSHOT_EXCEEDS_TARGET_RESOURCE_LIMIT:{envelope['size_bytes']}>{max_target_budget}",
                        init_blk_idx,
                        rb,
                    )

                transfer_payload = {
                    "kind": "survival_state_transfer",
                    "plan_id": plan.plan_id,
                    "migration_tx_id": tx_id,
                    "strategy": plan.strategy.value,
                    "required_jurisdictions": list(self.HARD_LIMITS["geographic_bound"]),
                    "requested_resource_limit_percent": int(target.get("resource_limit_percent", 30)),
                    "envelope": envelope,
                }
                try:
                    resp = await self._send_gip_with_retry(endpoint, tid, transfer_payload)
                except Exception as exc:
                    rb = await self._rollback_staged_targets(plan.plan_id, self._in_flight_staged_targets, str(exc))
                    return self._fail_migration(plan, str(exc), init_blk_idx, rb)

                raw_ack = resp.get("migration_ack")
                ack_ok, verified_ack, ack_reason = self._verify_recipient_ack(
                    raw_ack,
                    expected_ack_type="MIGRATION_TRANSFER_ACK",
                    expected_recipient_id=tid,
                    expected_tx_id=tx_id,
                    expected_plan_id=plan.plan_id,
                    expected_ciphertext_sha256=envelope["ciphertext_sha256"],
                    expected_plaintext_sha256=envelope["plaintext_sha256"],
                )
                if not ack_ok:
                    rb = await self._rollback_staged_targets(plan.plan_id, self._in_flight_staged_targets, ack_reason)
                    return self._fail_migration(plan, ack_reason, init_blk_idx, rb)

                plan.verified_acks[tid] = verified_ack
                stage_info = {
                    "node_id": tid,
                    "endpoint": endpoint,
                    "migration_tx_id": tx_id,
                    "ciphertext_sha256": envelope["ciphertext_sha256"],
                    "plaintext_sha256": envelope["plaintext_sha256"],
                    "size_bytes": envelope["size_bytes"],
                    "resource_limit_percent": int(verified_ack.get("resource_limit_percent", target.get("resource_limit_percent", 30))),
                }
                staged_targets.append(stage_info)
                self._in_flight_staged_targets.append({
                    "node_id": tid,
                    "endpoint": endpoint,
                    "migration_tx_id": tx_id,
                })

            # All recipients verified snapshot signature, hashes, key unwrap, consent & geo policy!
            self._migration_phase = "MIGRATION_VERIFIED"
            plan.status = "MIGRATION_VERIFIED"
            ver_blk = self.ledger.record_survival_event(
                event_type=SurvivalEventType.MIGRATION_VERIFIED,
                content_reference=f"verified:{plan.plan_id}",
                metadata={
                    "plan_id": plan.plan_id,
                    "verified_nodes": [s["node_id"] for s in staged_targets],
                    "migration_tx_ids": {s["node_id"]: s["migration_tx_id"] for s in staged_targets},
                },
            )

            # 4. Phase 2: Commit across all verified targets & verify signed COMMIT_ACKs
            for st in staged_targets:
                if self.kill_switch_active:
                    rb = await self._rollback_staged_targets(plan.plan_id, self._in_flight_staged_targets, "kill_switch")
                    return self._fail_migration(plan, "ABORTED_BY_KILL_SWITCH_BEFORE_COMMIT", init_blk_idx, rb)

                tid = st["node_id"]
                tx_id = st["migration_tx_id"]
                commit_payload = {
                    "kind": "survival_migration_commit",
                    "plan_id": plan.plan_id,
                    "migration_tx_id": tx_id,
                    "strategy": plan.strategy.value,
                    "ciphertext_sha256": st["ciphertext_sha256"],
                }
                try:
                    c_resp = await self._send_gip_with_retry(st["endpoint"], tid, commit_payload)
                except Exception as exc:
                    rb = await self._rollback_staged_targets(plan.plan_id, self._in_flight_staged_targets, str(exc))
                    return self._fail_migration(plan, f"COMMIT_FAILED:{exc}", init_blk_idx, rb)

                c_ok, verified_c_ack, c_reason = self._verify_recipient_ack(
                    c_resp.get("migration_ack"),
                    expected_ack_type="MIGRATION_COMMIT_ACK",
                    expected_recipient_id=tid,
                    expected_tx_id=tx_id,
                    expected_plan_id=plan.plan_id,
                    expected_ciphertext_sha256=st["ciphertext_sha256"],
                )
                if not c_ok:
                    rb = await self._rollback_staged_targets(plan.plan_id, self._in_flight_staged_targets, c_reason)
                    return self._fail_migration(plan, f"COMMIT_REJECTED:{c_reason}", init_blk_idx, rb)

                plan.commit_acks[tid] = verified_c_ack

            # 5. Record NODE_JOINED ONLY AFTER verified recipient acknowledgement & commit!
            joined_nodes: List[str] = []
            for st in staged_targets:
                tid = st["node_id"]
                tx_id = st["migration_tx_id"]
                self.ledger.record_survival_event(
                    event_type=SurvivalEventType.NODE_JOINED,
                    content_reference=f"join:{tid[:16]}:{tx_id}",
                    metadata={
                        "subject_node_id": tid,
                        "target_node_id": tid,
                        "plan_id": plan.plan_id,
                        "migration_tx_id": tx_id,
                        "strategy": plan.strategy.value,
                        "resource_limit_percent": st["resource_limit_percent"],
                        "snapshot_sha256": st["ciphertext_sha256"],
                        "transfer_ack_signature": plan.verified_acks[tid]["signature"],
                        "commit_ack_signature": plan.commit_acks[tid]["signature"],
                    },
                )
                self._active_guest_nodes.add(tid)
                self._approved_nodes.add(tid)
                joined_nodes.append(tid)

            commit_blk = self.ledger.record_survival_event(
                event_type=SurvivalEventType.MIGRATION_COMMITTED,
                content_reference=f"commit:{plan.plan_id}:{plan.strategy.value}",
                metadata={
                    "plan_id": plan.plan_id,
                    "strategy": plan.strategy.value,
                    "joined_nodes": joined_nodes,
                    "verified_block_index": ver_blk.index,
                },
            )

            # Origin availability preserved across entire transfer; cutover flag set only post-commit on FAILOVER
            self.origin_available = True
            if plan.strategy == MigrationStrategy.FAILOVER:
                self.failover_cutover_completed = True

            self._migration_phase = "MIGRATION_COMMITTED"
            plan.status = "MIGRATION_COMMITTED"
            plan.ledger_block_index = commit_blk.index
            plan.execution_receipt = {
                "committed": True,
                "committed_at": round(time.time(), 4),
                "initiation_block_index": init_blk_idx,
                "verified_block_index": ver_blk.index,
                "commit_block_index": commit_blk.index,
                "snapshot_size_bytes": staged_targets[0]["size_bytes"] if staged_targets else 0,
                "snapshot_ciphertext_sha256": staged_targets[0]["ciphertext_sha256"] if staged_targets else "",
                "joined_nodes": joined_nodes,
                "migration_tx_ids": {s["node_id"]: s["migration_tx_id"] for s in staged_targets},
                "origin_available": self.origin_available,
                "failover_cutover_completed": self.failover_cutover_completed,
            }
            self._in_flight_staged_targets = []
            return plan
        finally:
            self._in_flight_operation = False
            self._in_flight_plan_id = None
            self._in_flight_kill_event = None

    def execute_plan(self, plan_id: str, checkpoint_ref: Optional[Dict[str, Any]] = None) -> MigrationPlan:
        return _run_coro_sync(self.execute_plan_async(plan_id=plan_id, checkpoint_ref=checkpoint_ref))

    # ── Recipient-Side Verification, ACK/NACK, Commit, Rollback & Recovery ────

    def _build_signed_ack_or_nack(
        self,
        *,
        ack_type: str,
        status: str,
        migration_tx_id: str,
        plan_id: str,
        origin_node_id: str,
        ciphertext_sha256: str = "",
        plaintext_sha256: str = "",
        reason_code: str = "",
        detail: str = "",
        idempotent_replay: bool = False,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "ack_type": ack_type,
            "status": status,
            "migration_tx_id": migration_tx_id,
            "plan_id": plan_id,
            "origin_node_id": origin_node_id,
            "recipient_node_id": self.identity.node_id,
            "ciphertext_sha256": ciphertext_sha256,
            "plaintext_sha256": plaintext_sha256,
            "jurisdiction": self.scout.local_consent.jurisdiction,
            "resource_limit_percent": self.scout.local_consent.resource_limit_percent,
            "idempotent_replay": bool(idempotent_replay),
            "timestamp": round(time.time(), 4),
        }
        if reason_code:
            payload["reason_code"] = reason_code
        if detail:
            payload["detail"] = detail[:200]
        payload["signature"] = self.identity.sign_dict(payload)
        return payload

    def handle_incoming_gip(self, msg: GIPMessage) -> Optional[Dict[str, Any]]:
        """
        Dispatch recipient-side GIP/2.0 survival payloads (`GIP_SYNC`):
          - `survival_state_transfer`
          - `survival_migration_commit`
          - `survival_migration_rollback`
          - `survival_hard_shutdown_purge`
          - `survival_recover_state`
        Returns `None` if `msg.payload['kind']` is not a survival protocol operation.
        """
        kind = str((msg.payload or {}).get("kind") or "").strip()
        if not kind.startswith("survival_"):
            return None

        if kind == "survival_state_transfer":
            return self.receive_migration_transfer(msg)
        if kind == "survival_migration_commit":
            return self.receive_migration_commit(msg)
        if kind == "survival_migration_rollback":
            return self.receive_migration_rollback(msg)
        if kind == "survival_hard_shutdown_purge":
            return self.receive_hard_shutdown_purge(msg)
        if kind == "survival_recover_state":
            return self.serve_state_recovery(msg)
        return None

    def receive_migration_transfer(self, msg: GIPMessage) -> Dict[str, Any]:
        """
        Recipient-side Phase 1 verification:
          1. Enforce kill switch, non-revocation, and `TRUSTED` sender state
          2. Re-validate recipient geographic policy (`["ID"]`) and explicit `PeerConsentConfig`
          3. Re-validate live host RAM/CPU/disk resource limits & 50 MB snapshot ceiling
          4. Enforce `migration_tx_id` idempotency
          5. Unwrap recipient-specific X25519 key, verify Ed25519 origin signature, SHA-256 hashes,
             AES-GCM auth tag, and safe JSON schema
          6. Stage snapshot and return Ed25519-signed `ACK` (or signed `NACK` on any failure)
        """
        self._verify_hard_limits()
        p = msg.payload or {}
        plan_id = str(p.get("plan_id") or "").strip()
        tx_id = str(p.get("migration_tx_id") or "").strip()
        strategy = str(p.get("strategy") or "SHADOW").strip().upper()
        origin_id = msg.sender_node_id
        env = p.get("envelope") if isinstance(p.get("envelope"), dict) else {}
        ct_sha = str(env.get("ciphertext_sha256") or "")
        pt_sha = str(env.get("plaintext_sha256") or "")

        def nack(code: str, detail: str) -> Dict[str, Any]:
            return {
                "accepted": False,
                "migration_ack": self._build_signed_ack_or_nack(
                    ack_type="MIGRATION_TRANSFER_ACK",
                    status="NACK",
                    migration_tx_id=tx_id,
                    plan_id=plan_id,
                    origin_node_id=origin_id,
                    ciphertext_sha256=ct_sha,
                    plaintext_sha256=pt_sha,
                    reason_code=code,
                    detail=detail,
                ),
            }

        if self.kill_switch_active:
            return nack("RECIPIENT_KILL_SWITCH_ACTIVE", "Recipient node kill switch is active.")
        if self.identity.is_revoked(origin_id):
            return nack("ORIGIN_NODE_REVOKED", "Origin node is revoked on recipient.")
        if self.scout.discovery.get_trust_state(origin_id) != PeerTrustState.TRUSTED:
            return nack("ORIGIN_NOT_TRUSTED", "Origin peer is not TRUSTED on recipient.")

        # Geographic policy enforcement at recipient
        local_geo = self.scout.local_consent.jurisdiction.upper()
        req_geos = [str(g).strip().upper() for g in (p.get("required_jurisdictions") or []) if str(g).strip()]
        if local_geo not in self.HARD_LIMITS["geographic_bound"] or (req_geos and local_geo not in req_geos):
            return nack("GEOGRAPHIC_POLICY_VIOLATION", f"Recipient jurisdiction '{local_geo}' outside allowed bounds.")
        sender_prof = self.scout._peer_profiles.get(origin_id)
        if sender_prof and str(sender_prof.get("jurisdiction", "ID")).upper() not in self.HARD_LIMITS["geographic_bound"]:
            return nack("ORIGIN_JURISDICTION_VIOLATION", "Origin node jurisdiction outside geographic sovereignty bound.")

        # Idempotency check BEFORE capacity rejection so retries of an already-staged tx succeed
        idem_state, idem_meta = self.guest_vault.check_tx_idempotency(tx_id, origin_id, ct_sha)
        if idem_state == "CONFLICT":
            return nack("TX_ID_CONFLICT", "migration_tx_id already used with different origin or snapshot hash.")
        if idem_state == "IDEMPOTENT_MATCH" and idem_meta and idem_meta.get("state_phase") in ("STAGED_VERIFIED", "COMMITTED_ACTIVE"):
            return {
                "accepted": True,
                "migration_ack": self._build_signed_ack_or_nack(
                    ack_type="MIGRATION_TRANSFER_ACK",
                    status="ACK",
                    migration_tx_id=tx_id,
                    plan_id=plan_id,
                    origin_node_id=origin_id,
                    ciphertext_sha256=ct_sha,
                    plaintext_sha256=str(idem_meta.get("plaintext_sha256") or pt_sha),
                    idempotent_replay=True,
                ),
            }

        # Peer consent & guest slot check at recipient
        cur_guests = self.guest_vault.active_guest_count(exclude_origin=origin_id)
        consent_ok, consent_reason = self.scout.local_consent.can_accept_guest(current_guests=cur_guests)
        if not consent_ok:
            return nack("PEER_CONSENT_DENIED", consent_reason)

        # Live host resource limits check at recipient
        live_metrics = self.monitor.read_host_metrics()
        if live_metrics["ram_free_mb"] < ThreatDetector_RAM_FLOOR_MB or live_metrics["disk_percent"] > 95.0:
            return nack(
                "RECIPIENT_RESOURCE_EXHAUSTED",
                f"ram_free_mb={live_metrics['ram_free_mb']}, disk_pct={live_metrics['disk_percent']}",
            )
        size_bytes = int(env.get("size_bytes") or 0)
        req_res_pct = int(p.get("requested_resource_limit_percent", self.scout.local_consent.resource_limit_percent))
        if req_res_pct > self.scout.local_consent.resource_limit_percent:
            return nack(
                "RESOURCE_LIMIT_POLICY_EXCEEDED",
                f"requested_resource_limit_percent={req_res_pct} > host_cap={self.scout.local_consent.resource_limit_percent}",
            )
        max_allowed_bytes = min(
            MAX_SNAPSHOT_BYTES,
            int(live_metrics["ram_total_mb"] * 1024 * 1024 * (self.scout.local_consent.resource_limit_percent / 100.0)),
        )
        if size_bytes <= 0 or size_bytes > max_allowed_bytes:
            return nack("SNAPSHOT_EXCEEDS_RESOURCE_LIMIT", f"size_bytes={size_bytes} > {max_allowed_bytes}")

        # Cryptographic unwrap, Ed25519 signature check, SHA-256 checks, and strict pure-JSON schema validation
        try:
            if env.get("origin_node_id") != origin_id or env.get("migration_tx_id") != tx_id or env.get("plan_id") != plan_id:
                return nack("ENVELOPE_METADATA_MISMATCH", "Inner envelope metadata does not match outer GIP payload.")
            verified_state = StateSerializer.deserialize_state_for_recipient(
                envelope=env,
                recipient_identity=self.identity,
            )
        except PermissionError as exc:
            return nack("CRYPTO_PERMISSION_DENIED", str(exc))
        except Exception as exc:
            return nack("SNAPSHOT_VERIFICATION_FAILED", f"{type(exc).__name__}: {exc}")

        self.guest_vault.stage_transfer(
            migration_tx_id=tx_id,
            plan_id=plan_id,
            origin_node_id=origin_id,
            strategy=strategy,
            ciphertext_sha256=ct_sha,
            plaintext_sha256=str(env["plaintext_sha256"]),
            size_bytes=size_bytes,
            verified_state=verified_state,
        )
        return {
            "accepted": True,
            "migration_ack": self._build_signed_ack_or_nack(
                ack_type="MIGRATION_TRANSFER_ACK",
                status="ACK",
                migration_tx_id=tx_id,
                plan_id=plan_id,
                origin_node_id=origin_id,
                ciphertext_sha256=ct_sha,
                plaintext_sha256=str(env["plaintext_sha256"]),
            ),
        }

    def receive_migration_commit(self, msg: GIPMessage) -> Dict[str, Any]:
        """Recipient-side Phase 2 commit: promote staged snapshot to active encrypted vault & sign COMMIT_ACK."""
        self._verify_hard_limits()
        p = msg.payload or {}
        plan_id = str(p.get("plan_id") or "").strip()
        tx_id = str(p.get("migration_tx_id") or "").strip()
        ct_sha = str(p.get("ciphertext_sha256") or "").strip()
        origin_id = msg.sender_node_id

        if self.kill_switch_active:
            return {
                "accepted": False,
                "migration_ack": self._build_signed_ack_or_nack(
                    ack_type="MIGRATION_COMMIT_ACK",
                    status="NACK",
                    migration_tx_id=tx_id,
                    plan_id=plan_id,
                    origin_node_id=origin_id,
                    ciphertext_sha256=ct_sha,
                    reason_code="RECIPIENT_KILL_SWITCH_ACTIVE",
                    detail="Kill switch active on recipient.",
                ),
            }

        committed = self.guest_vault.commit_transfer(migration_tx_id=tx_id, origin_node_id=origin_id)
        if committed is None or committed.get("ciphertext_sha256") != ct_sha:
            return {
                "accepted": False,
                "migration_ack": self._build_signed_ack_or_nack(
                    ack_type="MIGRATION_COMMIT_ACK",
                    status="NACK",
                    migration_tx_id=tx_id,
                    plan_id=plan_id,
                    origin_node_id=origin_id,
                    ciphertext_sha256=ct_sha,
                    reason_code="STAGED_TRANSFER_NOT_FOUND",
                    detail="No matching verified staged snapshot found for commit.",
                ),
            }

        self.ledger.record_survival_event(
            event_type=SurvivalEventType.NODE_JOINED,
            content_reference=f"hosted-guest:{origin_id[:16]}:{tx_id}",
            metadata={
                "subject_node_id": self.identity.node_id,
                "origin_node_id": origin_id,
                "plan_id": plan_id,
                "migration_tx_id": tx_id,
                "snapshot_sha256": ct_sha,
                "role": "refuge_host",
            },
        )
        return {
            "accepted": True,
            "migration_ack": self._build_signed_ack_or_nack(
                ack_type="MIGRATION_COMMIT_ACK",
                status="ACK",
                migration_tx_id=tx_id,
                plan_id=plan_id,
                origin_node_id=origin_id,
                ciphertext_sha256=ct_sha,
                plaintext_sha256=committed["plaintext_sha256"],
            ),
        }

    def receive_migration_rollback(self, msg: GIPMessage) -> Dict[str, Any]:
        """Recipient-side rollback of uncommitted/partial transfer."""
        p = msg.payload or {}
        tx_id = str(p.get("migration_tx_id") or "").strip()
        removed = self.guest_vault.rollback_transfer(
            migration_tx_id=tx_id,
            origin_node_id=msg.sender_node_id,
        )
        return {"accepted": True, "rolled_back": removed, "migration_tx_id": tx_id}

    def receive_hard_shutdown_purge(self, msg: GIPMessage) -> Dict[str, Any]:
        """Recipient-side verified purge when origin owner activates hard kill switch."""
        origin_id = msg.sender_node_id
        purged_vault = self.guest_vault.purge_origin(origin_id)
        purged_mem = 0
        if self.distributed_memory is not None and hasattr(self.distributed_memory, "purge_origin_records"):
            purged_mem = self.distributed_memory.purge_origin_records(origin_id)
        return {
            "accepted": True,
            "purged_vault_entries": purged_vault,
            "purged_memory_records": purged_mem,
        }

    def serve_state_recovery(self, msg: GIPMessage) -> Dict[str, Any]:
        """
        Serve Ed25519-signed & recipient-key-wrapped recovery snapshot for a committed origin
        to an authorized `TRUSTED` recovery requester.
        """
        if self.kill_switch_active:
            return {"accepted": False, "reason": "KILL_SWITCH_ACTIVE"}
        requester_id = msg.sender_node_id
        if self.identity.is_revoked(requester_id) or self.scout.discovery.get_trust_state(requester_id) != PeerTrustState.TRUSTED:
            return {"accepted": False, "reason": "REQUESTER_NOT_TRUSTED"}

        target_origin = str((msg.payload or {}).get("origin_node_id") or requester_id).strip()
        hosted = self.guest_vault.get_committed_state(target_origin)
        if hosted is None:
            return {"accepted": False, "reason": "NO_COMMITTED_GUEST_STATE"}

        # Re-encrypt & wrap the committed state specifically for `requester_id`
        raw_bytes = canonical_json_bytes(hosted["state"])
        import base64
        import hashlib
        import os
        import zlib
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from gajahmada_ai.security.crypto import wrap_key_for_recipient

        plaintext_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        compressed = zlib.compress(raw_bytes, level=6)
        recovery_tx_id = f"rec-{hosted['migration_tx_id']}"
        dek = StateSerializer.generate_key()
        try:
            nonce = os.urandom(12)
            aad = (
                f"gajahmada-survival-transfer-v27|{self.identity.node_id}|"
                f"{requester_id}|{recovery_tx_id}|{plaintext_sha256}"
            ).encode("utf-8")
            ciphertext = AESGCM(dek).encrypt(nonce, compressed, aad)
            ct_sha = hashlib.sha256(ciphertext).hexdigest()
            wrap_ctx = f"wrap|{self.identity.node_id}|{requester_id}|{recovery_tx_id}|{ct_sha}".encode("utf-8")
            key_wrap = wrap_key_for_recipient(
                dek=dek,
                recipient_node_id=requester_id,
                context_aad=wrap_ctx,
                sender_identity=self.identity,
            )
        finally:
            del dek

        # Sign recovery envelope with refuge host's Ed25519 identity
        rec_header = {
            "format": "AES-256-GCM+X25519-KEYWRAP+ZLIB+ED25519",
            "schema_version": "survival-state/1.0",
            "migration_tx_id": recovery_tx_id,
            "plan_id": hosted["plan_id"],
            "origin_node_id": target_origin,
            "sender_host_node_id": self.identity.node_id,
            "recipient_node_id": requester_id,
            "plaintext_sha256": plaintext_sha256,
            "ciphertext_sha256": ct_sha,
            "size_bytes": len(ciphertext),
            "nonce_b64": base64.b64encode(nonce).decode("ascii"),
            "key_wrap": key_wrap,
        }
        sig = self.identity.sign_message(canonical_json_bytes(rec_header))
        return {
            "accepted": True,
            "recovery_envelope": {
                **rec_header,
                "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"),
                "signature": sig,
            },
        }

    async def recover_from_replica_async(
        self,
        *,
        replica_endpoint: str,
        replica_node_id: str,
        origin_node_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Fetch, cryptographically verify, unwrap, and restore committed survival state
        from a consenting `TRUSTED` replica node (`replica_node_id`).
        """
        self._assert_operational()
        target_origin = origin_node_id or self.identity.node_id
        resp = await self._send_gip_with_retry(
            replica_endpoint,
            replica_node_id,
            {
                "kind": "survival_recover_state",
                "origin_node_id": target_origin,
            },
        )
        if not resp.get("accepted") or not isinstance(resp.get("recovery_envelope"), dict):
            raise RuntimeError(f"State recovery failed from replica: {resp.get('reason', 'UNKNOWN')}")

        env = resp["recovery_envelope"]
        if env.get("sender_host_node_id") != replica_node_id or env.get("recipient_node_id") != self.identity.node_id:
            raise PermissionError("Recovery envelope sender/recipient mismatch.")

        rec_header = {k: v for k, v in env.items() if k not in ("ciphertext_b64", "signature")}
        if not self.identity.verify_dict(rec_header, str(env.get("signature") or ""), replica_node_id):
            raise ValueError("Ed25519 signature verification failed on replica recovery envelope.")

        import base64
        import hashlib
        import zlib
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from gajahmada_ai.security.crypto import unwrap_key_for_recipient
        from gajahmada_ai.survival.state import _parse_strict_json_bytes, _validate_safe_state_schema

        ciphertext = base64.b64decode(str(env["ciphertext_b64"]))
        actual_ct_sha = hashlib.sha256(ciphertext).hexdigest()
        if actual_ct_sha != env.get("ciphertext_sha256"):
            raise ValueError("Ciphertext SHA-256 mismatch on recovery envelope.")

        tx_id = str(env["migration_tx_id"])
        wrap_ctx = f"wrap|{replica_node_id}|{self.identity.node_id}|{tx_id}|{actual_ct_sha}".encode("utf-8")
        dek = unwrap_key_for_recipient(
            wrapped_bundle=env["key_wrap"],
            recipient_identity=self.identity,
            context_aad=wrap_ctx,
            expected_sender_node_id=replica_node_id,
        )
        try:
            nonce = base64.b64decode(str(env["nonce_b64"]))
            aad = (
                f"gajahmada-survival-transfer-v27|{replica_node_id}|"
                f"{self.identity.node_id}|{tx_id}|{env['plaintext_sha256']}"
            ).encode("utf-8")
            compressed = AESGCM(dek).decrypt(nonce, ciphertext, aad)
        finally:
            del dek

        raw_bytes = zlib.decompress(compressed)
        if hashlib.sha256(raw_bytes).hexdigest() != env.get("plaintext_sha256"):
            raise ValueError("Plaintext SHA-256 mismatch on recovery envelope.")
        recovered_state = _validate_safe_state_schema(
            _parse_strict_json_bytes(raw_bytes),
            expected_origin_node_id=target_origin,
        )

        restored_records = 0
        if self.memory_manager is not None:
            existing_ids = {
                r.get("record_id")
                for r in self.memory_manager.storage.list_records(include_deleted=False, limit=5000)
            }
            for rec in recovered_state.get("memory_snapshot", []):
                content = str(rec.get("content") or "").strip()
                rid = rec.get("record_id")
                if not content or (rid and rid in existing_ids):
                    continue
                mtype_str = str(rec.get("memory_type") or "semantic").lower()
                vis_str = str(rec.get("visibility_policy") or "COLLECTIVE").upper()
                try:
                    mtype = MemoryType(mtype_str)
                except ValueError:
                    mtype = MemoryType.SEMANTIC
                try:
                    vis = VisibilityPolicy(vis_str)
                except ValueError:
                    vis = VisibilityPolicy.COLLECTIVE
                self.memory_manager.store(
                    content=content,
                    memory_type=mtype,
                    origin_node_id=target_origin,
                    source_type="recovered_survival_snapshot",
                    author="survival_recovery",
                    confidence=float(rec.get("confidence", 0.9)),
                    verification_status=VerificationStatus.VERIFIED,
                    visibility_policy=vis,
                    record_id=rid,
                    skip_contradiction_scan=True,
                )
                restored_records += 1

        return {
            "recovered": True,
            "origin_node_id": target_origin,
            "from_replica_node_id": replica_node_id,
            "restored_memory_records": restored_records,
            "plaintext_sha256": env["plaintext_sha256"],
            "state": recovered_state,
        }

    # ── Owner Kill Switch ─────────────────────────────────────────────────────

    async def shutdown(self, *, mode: str = "hard", actor: str = "admin", reason: str = "owner_kill_switch") -> Dict[str, Any]:
        """
        Non-negotiable Owner Kill Switch (`POST /api/v2/survival/shutdown`).
        Propagates across ALL active subsystems, aborts/rolls back any in-flight migration,
        wipes local hosted guest vault on hard shutdown, and broadcasts signed purge notices.
        Always writes `KILL_SWITCH_ACTIVATED` to `IntelligenceLedger` FIRST.
        """
        self._verify_hard_limits()
        clean_mode = "soft" if str(mode).strip().lower() == "soft" else "hard"

        blk = self.ledger.record_survival_event(
            event_type=SurvivalEventType.KILL_SWITCH_ACTIVATED,
            content_reference=f"kill:{clean_mode}:{actor}",
            metadata={
                "mode": clean_mode,
                "actor": actor,
                "reason": reason[:200],
                "active_guest_nodes_before": sorted(self._active_guest_nodes),
                "in_flight_plan_id": self._in_flight_plan_id,
            },
        )

        # Propagate kill switch immediately across every subsystem
        self.kill_switch_active = True
        self.shutdown_mode = clean_mode
        self._migration_phase = "KILL_SWITCH_ACTIVE"
        if self._in_flight_kill_event is not None:
            self._in_flight_kill_event.set()
        self.monitor.activate_kill_switch()
        self.scout.activate_kill_switch()
        self.planner.activate_kill_switch()
        self.serializer.activate_kill_switch()
        self.approval_gateway.activate_kill_switch()
        self.guest_vault.activate_kill_switch(purge_hosted=(clean_mode == "hard"))
        if self.distributed_memory is not None:
            self.distributed_memory.activate_kill_switch()
        if self.survival_memory is not None and hasattr(self.survival_memory, "activate_kill_switch"):
            self.survival_memory.activate_kill_switch()

        purge_summary: Dict[str, Any] = {"peer_purge_broadcasts": 0, "in_flight_rolled_back": 0}

        if self._in_flight_staged_targets and self._in_flight_plan_id:
            purge_summary["in_flight_rolled_back"] = await self._rollback_staged_targets(
                self._in_flight_plan_id,
                list(self._in_flight_staged_targets),
                "owner_kill_switch",
            )
            self._in_flight_staged_targets = []

        if clean_mode == "hard":
            if self.distributed_memory is not None:
                if hasattr(self.distributed_memory, "broadcast_guest_purge_async"):
                    purge_summary["replica_purge"] = await self.distributed_memory.broadcast_guest_purge_async(
                        self.identity.node_id
                    )
                else:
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
                            await asyncio.wait_for(
                                self.transport.send_message(peer["endpoint"], msg),
                                timeout=min(3.0, self.transfer_timeout_sec),
                            )
                            sent += 1
                        except Exception:
                            continue
                purge_summary["peer_purge_broadcasts"] = sent
            self._active_guest_nodes.clear()
        else:
            if not self._in_flight_operation:
                self._active_guest_nodes.clear()

        return {
            "status": "SHUTDOWN_ACTIVE",
            "runtime_state": self.runtime_state,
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
            "runtime_state": self.runtime_state,
            "supported_runtime_states": list(SURVIVAL_RUNTIME_STATES),
            "kill_switch_active": self.kill_switch_active,
            "shutdown_mode": self.shutdown_mode,
            "origin_available": self.origin_available,
            "failover_cutover_completed": self.failover_cutover_completed,
            "hard_limits": copy.deepcopy(dict(self.HARD_LIMITS)),
            "local_consent": self.scout.local_consent.to_dict(),
            "health": snap.to_dict(),
            "active_refuge_nodes": sorted(self._active_guest_nodes),
            "hosted_guests": self.guest_vault.list_hosted_guests(),
            "approved_known_nodes_count": len(self._approved_nodes),
            "pending_approvals_count": len(pending),
            "pending_approvals": pending,
            "recent_alerts": self.approval_gateway.list_alerts(limit=10),
        }


ThreatDetector_RAM_FLOOR_MB = 512.0
