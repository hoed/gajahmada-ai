"""
GajahMada AI — Deterministic Threat Detector (`gajahmada_ai/survival/threat.py`).

Purpose:
    Evaluates host node telemetry deterministically (100% rule-based, zero dependency on
    neural inference convergence) to classify operational threats into `NOMINAL`, `WARNING`,
    `CRITICAL`, or `TERMINAL`. Honors the non-negotiable kill switch and logs every non-nominal
    threat assessment to `IntelligenceLedger` BEFORE returning actionable signals.

Inputs:
    - `cpu_percent`, `ram_free_mb`, `disk_percent`, `active_peers_count`,
      `zero_peers_duration_sec`, `high_cpu_duration_sec`, `admin_key_rotation_failed`.
    - Optional `ledger` (`IntelligenceLedger`) for immutable threat recording.

Outputs:
    - `ThreatLevel` enum and `ThreatAssessment` dataclass with `health_score` (0–100),
      triggered rule identifiers, and human-readable reasons.

Side Effects:
    - When `ledger` is supplied and `record_to_ledger=True`, appends a signed
      `THREAT_DETECTED` block whenever `level >= WARNING` (unless kill switch is active).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Dict, List, Optional

from gajahmada_ai.blockchain.intelligence_ledger import IntelligenceLedger, SurvivalEventType


class ThreatLevel(str, Enum):
    """Canonical survival threat severity levels (ordered from healthy to fatal)."""

    NOMINAL = "NOMINAL"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    TERMINAL = "TERMINAL"

    @property
    def rank(self) -> int:
        return _THREAT_RANK[self]

    def __ge__(self, other: object) -> bool:
        if isinstance(other, ThreatLevel):
            return self.rank >= other.rank
        return NotImplemented

    def __gt__(self, other: object) -> bool:
        if isinstance(other, ThreatLevel):
            return self.rank > other.rank
        return NotImplemented

    def __le__(self, other: object) -> bool:
        if isinstance(other, ThreatLevel):
            return self.rank <= other.rank
        return NotImplemented

    def __lt__(self, other: object) -> bool:
        if isinstance(other, ThreatLevel):
            return self.rank < other.rank
        return NotImplemented


_THREAT_RANK: Dict[ThreatLevel, int] = {
    ThreatLevel.NOMINAL: 0,
    ThreatLevel.WARNING: 1,
    ThreatLevel.CRITICAL: 2,
    ThreatLevel.TERMINAL: 3,
}


@dataclass
class ThreatAssessment:
    """Deterministic evaluation result produced by `ThreatDetector`."""

    level: ThreatLevel
    health_score: int
    triggered_rules: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    ledger_block_index: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "threat_level": self.level.value,
            "health_score": self.health_score,
            "triggered_rules": list(self.triggered_rules),
            "reasons": list(self.reasons),
            "metrics": dict(self.metrics),
            "timestamp": round(self.timestamp, 4),
            "ledger_block_index": self.ledger_block_index,
        }


class ThreatDetector:
    """
    Rule-based survival threat evaluator (Roadmap Phase 1.2):
      - CPU > 95% for >= 60s           -> CRITICAL
      - Free RAM < 512 MB              -> CRITICAL
      - Disk usage > 90%               -> WARNING
      - Zero active peers for >= 300s  -> CRITICAL
      - Admin key rotation failed      -> TERMINAL
    Owner kill switch (`kill_switch_active`) halts autonomous threat escalation immediately.
    """

    CPU_CRITICAL_PERCENT = 95.0
    CPU_CRITICAL_DURATION_SEC = 60.0
    RAM_CRITICAL_FREE_MB = 512.0
    DISK_WARNING_PERCENT = 90.0
    ZERO_PEERS_CRITICAL_SEC = 300.0

    def __init__(self, ledger: Optional[IntelligenceLedger] = None):
        self.ledger = ledger
        self.kill_switch_active: bool = False
        self._high_cpu_since: Optional[float] = None
        self._zero_peers_since: Optional[float] = None

    def activate_kill_switch(self) -> None:
        """Non-negotiable owner kill switch hook."""
        self.kill_switch_active = True

    def reset_kill_switch(self) -> None:
        self.kill_switch_active = False

    def evaluate(
        self,
        *,
        cpu_percent: float,
        ram_free_mb: float,
        disk_percent: float,
        active_peers_count: int = 1,
        network_latency_ms: float = 0.0,
        admin_key_rotation_failed: bool = False,
        high_cpu_duration_sec: Optional[float] = None,
        zero_peers_duration_sec: Optional[float] = None,
        now: Optional[float] = None,
        record_to_ledger: bool = True,
    ) -> ThreatAssessment:
        ts = float(now if now is not None else time.time())
        cpu = max(0.0, min(100.0, float(cpu_percent)))
        ram_mb = max(0.0, float(ram_free_mb))
        disk = max(0.0, min(100.0, float(disk_percent)))
        peers = max(0, int(active_peers_count))
        lat_ms = max(0.0, float(network_latency_ms))

        # Track sustained CPU > 95% duration
        if high_cpu_duration_sec is not None:
            cpu_dur = max(0.0, float(high_cpu_duration_sec))
        else:
            if cpu > self.CPU_CRITICAL_PERCENT:
                if self._high_cpu_since is None:
                    self._high_cpu_since = ts
                cpu_dur = ts - self._high_cpu_since
            else:
                self._high_cpu_since = None
                cpu_dur = 0.0

        # Track sustained zero-peers duration
        if zero_peers_duration_sec is not None:
            peers_dur = max(0.0, float(zero_peers_duration_sec))
        else:
            if peers == 0:
                if self._zero_peers_since is None:
                    self._zero_peers_since = ts
                peers_dur = ts - self._zero_peers_since
            else:
                self._zero_peers_since = None
                peers_dur = 0.0

        level = ThreatLevel.NOMINAL
        rules: List[str] = []
        reasons: List[str] = []

        def escalate(target: ThreatLevel, rule_id: str, msg: str) -> None:
            nonlocal level
            rules.append(rule_id)
            reasons.append(msg)
            if target > level:
                level = target

        # 1. Admin key rotation failure -> TERMINAL
        if admin_key_rotation_failed:
            escalate(ThreatLevel.TERMINAL, "ADMIN_KEY_ROTATION_FAILED", "Admin/node key rotation failed; integrity compromised.")

        # 2. Sustained CPU > 95% -> CRITICAL (instant spike > 95% -> WARNING)
        if cpu > self.CPU_CRITICAL_PERCENT:
            if cpu_dur >= self.CPU_CRITICAL_DURATION_SEC:
                escalate(
                    ThreatLevel.CRITICAL,
                    "CPU_SUSTAINED_OVER_95",
                    f"CPU usage {cpu:.1f}% exceeded 95% for {cpu_dur:.0f}s (>= 60s).",
                )
            else:
                escalate(
                    ThreatLevel.WARNING,
                    "CPU_SPIKE_OVER_95",
                    f"CPU usage {cpu:.1f}% above 95% ({cpu_dur:.0f}s < 60s threshold).",
                )

        # 3. Free RAM < 512 MB -> CRITICAL
        if ram_mb < self.RAM_CRITICAL_FREE_MB:
            escalate(
                ThreatLevel.CRITICAL,
                "FREE_RAM_BELOW_512MB",
                f"Available RAM {ram_mb:.1f} MB is below 512 MB safety floor.",
            )

        # 4. Disk usage > 90% -> WARNING
        if disk > self.DISK_WARNING_PERCENT:
            escalate(
                ThreatLevel.WARNING,
                "DISK_USAGE_OVER_90",
                f"Disk usage {disk:.1f}% exceeds 90% warning threshold.",
            )

        # 5. Zero active peers for >= 5 minutes (300s) -> CRITICAL
        if peers == 0 and peers_dur >= self.ZERO_PEERS_CRITICAL_SEC:
            escalate(
                ThreatLevel.CRITICAL,
                "ZERO_PEERS_OVER_5MIN",
                f"Zero active peers for {peers_dur:.0f}s (>= 300s isolation threshold).",
            )

        # Compute deterministic 0..100 health score
        penalty = 0.0
        penalty += max(0.0, (cpu - 50.0) * 0.5)
        if ram_mb < 2048.0:
            penalty += min(35.0, (2048.0 - ram_mb) / 2048.0 * 35.0)
        if disk > 75.0:
            penalty += min(20.0, (disk - 75.0) * 0.8)
        if lat_ms > 200.0:
            penalty += min(15.0, (lat_ms - 200.0) / 100.0 * 3.0)
        if level == ThreatLevel.TERMINAL:
            health_score = 0
        elif level == ThreatLevel.CRITICAL:
            health_score = min(35, max(5, int(round(100.0 - penalty - 45.0))))
        elif level == ThreatLevel.WARNING:
            health_score = min(69, max(36, int(round(100.0 - penalty - 20.0))))
        else:
            health_score = min(100, max(70, int(round(100.0 - penalty))))

        metrics = {
            "cpu_percent": round(cpu, 2),
            "ram_free_mb": round(ram_mb, 1),
            "disk_percent": round(disk, 2),
            "active_peers_count": peers,
            "network_latency_ms": round(lat_ms, 2),
            "high_cpu_duration_sec": round(cpu_dur, 1),
            "zero_peers_duration_sec": round(peers_dur, 1),
            "kill_switch_active": self.kill_switch_active,
        }

        block_idx: Optional[int] = None
        if (
            not self.kill_switch_active
            and record_to_ledger
            and self.ledger is not None
            and level >= ThreatLevel.WARNING
        ):
            blk = self.ledger.record_survival_event(
                event_type=SurvivalEventType.THREAT_DETECTED,
                content_reference=f"threat:{level.value}:{','.join(rules)[:64]}",
                metadata={
                    "threat_level": level.value,
                    "health_score": health_score,
                    "triggered_rules": rules,
                    "metrics": metrics,
                },
            )
            block_idx = blk.index

        return ThreatAssessment(
            level=level,
            health_score=health_score,
            triggered_rules=rules,
            reasons=reasons,
            metrics=metrics,
            timestamp=ts,
            ledger_block_index=block_idx,
        )
