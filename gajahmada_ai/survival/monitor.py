"""
GajahMada AI — SelfMonitor & Health Intelligence (`gajahmada_ai/survival/monitor.py`).

Purpose:
    Monitors host node health (CPU, free RAM, disk usage, peer count, network latency),
    integrates with existing subsystem health telemetry (`build_subsystem_health_report`),
    computes deterministic `ThreatAssessment` scores (0–100), records periodic
    `HEALTH_REPORT` ledger events, and broadcasts signed GIP/2.0 health heartbeats to
    authorized peers while respecting the non-negotiable owner kill switch.

Inputs:
    - `threat_detector`: `ThreatDetector` instance.
    - `ledger`: `IntelligenceLedger` for signed `HEALTH_REPORT` persistence.
    - `identity`: `NodeIdentity` for Ed25519 GIP/2.0 signing.
    - Optional `discovery` (`PeerDiscoveryRegistry`) and `transport` (`TransportBackend`).

Outputs:
    - `HealthSnapshot` records, bounded in-memory health history (`get_history`), and
      `/api/v2/survival/status` summaries.

Side Effects:
    - Reads OS metrics via `psutil` (with safe stdlib fallback on restricted runtimes).
    - Appends signed `HEALTH_REPORT` blocks when requested and optionally dispatches
      signed GIP/2.0 `GIP_CAPABILITY` heartbeats to trusted peers.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
import shutil
import time
from typing import Any, Deque, Dict, List, Optional

from gajahmada_ai.blockchain.intelligence_ledger import IntelligenceLedger, SurvivalEventType
from gajahmada_ai.network.discovery import PeerDiscoveryRegistry
from gajahmada_ai.network.protocol import GIPMessage, GIPMessageType
from gajahmada_ai.network.transport import TransportBackend
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.survival.threat import ThreatAssessment, ThreatDetector, ThreatLevel

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]


@dataclass
class HealthSnapshot:
    """Single point-in-time node health and threat snapshot."""

    node_id: str
    health_score: int
    threat_level: ThreatLevel
    cpu_percent: float
    ram_free_mb: float
    ram_total_mb: float
    disk_percent: float
    network_latency_ms: float
    active_peers_count: int
    triggered_rules: List[str]
    reasons: List[str]
    timestamp: float
    registered_peers_count: int = 0
    verified_remote_peers_count: int = 0
    ledger_block_index: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "health_score": self.health_score,
            "threat_level": self.threat_level.value,
            "cpu_percent": round(self.cpu_percent, 2),
            "ram_free_mb": round(self.ram_free_mb, 1),
            "ram_total_mb": round(self.ram_total_mb, 1),
            "disk_percent": round(self.disk_percent, 2),
            "network_latency_ms": round(self.network_latency_ms, 2),
            "active_peers_count": self.active_peers_count,
            "registered_peers_count": self.registered_peers_count,
            "verified_remote_peers_count": self.verified_remote_peers_count,
            "triggered_rules": list(self.triggered_rules),
            "reasons": list(self.reasons),
            "timestamp": round(self.timestamp, 4),
            "ledger_block_index": self.ledger_block_index,
        }


class SelfMonitor:
    """
    Host health monitor & GIP/2.0 health broadcaster (Roadmap Phase 1.1).
    Respects `kill_switch_active`: when killed by owner, background polling and peer
    broadcasts immediately stop.
    """

    def __init__(
        self,
        identity: Optional[NodeIdentity] = None,
        threat_detector: Optional[ThreatDetector] = None,
        ledger: Optional[IntelligenceLedger] = None,
        discovery: Optional[PeerDiscoveryRegistry] = None,
        transport: Optional[TransportBackend] = None,
        history_limit: int = 200,
        poll_interval_sec: float = 15.0,
    ):
        self.identity = identity or NodeIdentity(key_path=None)
        self.ledger = ledger
        self.threat_detector = threat_detector or ThreatDetector(ledger=ledger)
        self.discovery = discovery
        self.transport = transport
        self.poll_interval_sec = max(1.0, float(poll_interval_sec))
        self.kill_switch_active: bool = False
        self.admin_key_rotation_failed: bool = False
        self._history: Deque[HealthSnapshot] = deque(maxlen=max(10, int(history_limit)))
        self._last_snapshot: Optional[HealthSnapshot] = None

    def activate_kill_switch(self) -> None:
        """Non-negotiable owner kill switch."""
        self.kill_switch_active = True
        self.threat_detector.activate_kill_switch()

    def reset_kill_switch(self) -> None:
        self.kill_switch_active = False
        self.threat_detector.reset_kill_switch()

    @staticmethod
    def read_host_metrics() -> Dict[str, float]:
        """Read real OS CPU, RAM, and disk utilization without external network calls."""
        cpu_pct = 0.0
        ram_free_mb = 2048.0
        ram_total_mb = 4096.0
        disk_pct = 10.0

        if psutil is not None:
            try:
                cpu_pct = float(psutil.cpu_percent(interval=None))
                vm = psutil.virtual_memory()
                ram_free_mb = float(vm.available) / (1024.0 * 1024.0)
                ram_total_mb = float(vm.total) / (1024.0 * 1024.0)
            except Exception:
                pass

        try:
            target_dir = "/tmp" if os.environ.get("VERCEL") == "1" else os.getcwd()
            du = shutil.disk_usage(target_dir)
            if du.total > 0:
                disk_pct = (float(du.used) / float(du.total)) * 100.0
        except Exception:
            pass

        return {
            "cpu_percent": round(cpu_pct, 2),
            "ram_free_mb": round(ram_free_mb, 1),
            "ram_total_mb": round(ram_total_mb, 1),
            "disk_percent": round(disk_pct, 2),
        }

    def collect_snapshot(
        self,
        *,
        override_metrics: Optional[Dict[str, Any]] = None,
        record_health_report: bool = False,
        now: Optional[float] = None,
    ) -> HealthSnapshot:
        """
        Sample current node health (< 5ms latency), run deterministic `ThreatDetector`,
        and optionally record a signed `HEALTH_REPORT` block on `IntelligenceLedger`.
        """
        ts = float(now if now is not None else time.time())
        base = self.read_host_metrics()
        if override_metrics:
            base.update(override_metrics)

        registered_count = len(self.discovery.list_active_peers()) if self.discovery is not None else 0
        verified_remote_count = self.discovery.verified_live_peers_count() if self.discovery is not None else 0

        if "active_peers_count" in (override_metrics or {}):
            peers_count = int(override_metrics["active_peers_count"])  # type: ignore[index]
        elif self.discovery is not None:
            # Never infer remote availability from local registration: count only remotely verified live peers
            peers_count = verified_remote_count
        else:
            peers_count = 1  # standalone single-node mode default when discovery registry is unattached

        net_lat = float(base.get("network_latency_ms", 0.0))
        rot_failed = bool(base.get("admin_key_rotation_failed", self.admin_key_rotation_failed))

        assessment: ThreatAssessment = self.threat_detector.evaluate(
            cpu_percent=float(base["cpu_percent"]),
            ram_free_mb=float(base["ram_free_mb"]),
            disk_percent=float(base["disk_percent"]),
            active_peers_count=peers_count,
            network_latency_ms=net_lat,
            admin_key_rotation_failed=rot_failed,
            high_cpu_duration_sec=base.get("high_cpu_duration_sec"),
            zero_peers_duration_sec=base.get("zero_peers_duration_sec"),
            now=ts,
            record_to_ledger=not self.kill_switch_active,
        )

        block_idx = assessment.ledger_block_index
        if (
            record_health_report
            and not self.kill_switch_active
            and self.ledger is not None
            and block_idx is None
        ):
            blk = self.ledger.record_survival_event(
                event_type=SurvivalEventType.HEALTH_REPORT,
                content_reference=f"health:{self.identity.node_id[:12]}:{assessment.health_score}",
                metadata={
                    "threat_level": assessment.level.value,
                    "health_score": assessment.health_score,
                    "cpu_percent": base["cpu_percent"],
                    "ram_free_mb": base["ram_free_mb"],
                    "disk_percent": base["disk_percent"],
                },
            )
            block_idx = blk.index

        snap = HealthSnapshot(
            node_id=self.identity.node_id,
            health_score=assessment.health_score,
            threat_level=assessment.level,
            cpu_percent=float(base["cpu_percent"]),
            ram_free_mb=float(base["ram_free_mb"]),
            ram_total_mb=float(base.get("ram_total_mb", 4096.0)),
            disk_percent=float(base["disk_percent"]),
            network_latency_ms=net_lat,
            active_peers_count=peers_count,
            registered_peers_count=registered_count,
            verified_remote_peers_count=verified_remote_count,
            triggered_rules=assessment.triggered_rules,
            reasons=assessment.reasons,
            timestamp=ts,
            ledger_block_index=block_idx,
        )
        self._history.append(snap)
        self._last_snapshot = snap
        return snap

    async def broadcast_health_to_peers(self, snapshot: Optional[HealthSnapshot] = None) -> Dict[str, Any]:
        """Broadcast signed GIP/2.0 health score to trusted peers (halted if kill switch active)."""
        if self.kill_switch_active:
            return {"broadcast_sent": False, "reason": "KILL_SWITCH_ACTIVE", "delivered": 0}
        snap = snapshot or self.collect_snapshot(record_health_report=True)
        if self.discovery is None or self.transport is None:
            return {"broadcast_sent": False, "reason": "NO_TRANSPORT_OR_DISCOVERY", "delivered": 0}

        trusted = [p for p in self.discovery.list_active_peers() if p.get("trust_state") == "TRUSTED"]
        delivered = 0
        for peer in trusted:
            msg = GIPMessage(
                message_type=GIPMessageType.GIP_CAPABILITY,
                sender_node_id=self.identity.node_id,
                recipient_node_id=peer["node_id"],
                payload={
                    "kind": "survival_health_report",
                    "health_score": snap.health_score,
                    "threat_level": snap.threat_level.value,
                    "timestamp": snap.timestamp,
                },
            ).sign(self.identity)
            try:
                res = await self.transport.send_message(peer["endpoint"], msg)
                if res.get("delivered") or res.get("status") == "accepted" or res.get("accepted") is True:
                    self.discovery.mark_verified_contact(peer["node_id"], alive=True)
                    delivered += 1
                else:
                    self.discovery.mark_verified_contact(peer["node_id"], alive=False, error="UNVERIFIED_RESPONSE")
            except Exception as exc:
                self.discovery.mark_verified_contact(peer["node_id"], alive=False, error=type(exc).__name__)
                continue
        return {"broadcast_sent": True, "peers_targeted": len(trusted), "delivered": delivered}

    def get_latest(self) -> HealthSnapshot:
        return self._last_snapshot or self.collect_snapshot(record_health_report=False)

    def get_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        return [s.to_dict() for s in list(self._history)[-max(1, min(int(limit), 200)) :]]
