"""
GajahMada AI — NodeScout & Peer Consent Protocol (`gajahmada_ai/survival/scout.py`).

Purpose:
    Implements the Consent-First & Geographic Sovereignty principles for refuge discovery.
    Queries `PeerDiscoveryRegistry` and peer refuge telemetry to identify and rank eligible
    refuge nodes that have explicitly opted in (`allow_refuge: true`), meet minimum hardware
    thresholds (RAM >= 2 GB, CPU >= 2 cores), exceed ledger-backed trust thresholds, respect
    guest capacity (`current_guests < max_guest_models`), and reside within permitted
    geographic jurisdictions (default `["ID"]`).

Inputs:
    - `discovery`: `PeerDiscoveryRegistry` (GIP/2.0 peer state).
    - `ledger`: `IntelligenceLedger` (historical trust score computation).
    - `local_consent`: `PeerConsentConfig` loaded from `config.yaml` (`survival:` block).

Outputs:
    - `PeerConsentConfig`, `RefugeCandidate`, and ranked candidate lists (`discover_refuge_nodes`).

Side Effects:
    - In-memory peer capability/consent registration; no outbound network mutation.
      Halts immediately if `kill_switch_active` is set by the owner.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from gajahmada_ai.blockchain.intelligence_ledger import IntelligenceLedger
from gajahmada_ai.network.discovery import PeerDiscoveryRegistry, PeerTrustState


@dataclass
class PeerConsentConfig:
    """
    Explicit node operator opt-in policy (`config.yaml -> survival`, Roadmap Phase 2.4).
    Default `allow_refuge=False`: without explicit opt-in, all guest migrations are rejected.
    """

    allow_refuge: bool = False
    max_guest_models: int = 2
    resource_limit_percent: int = 30
    jurisdiction: str = "ID"

    @classmethod
    def from_dict(cls, raw: Optional[Dict[str, Any]]) -> "PeerConsentConfig":
        d = raw or {}
        limit_pct = max(5, min(80, int(d.get("resource_limit_percent", 30))))
        max_guests = max(0, min(10, int(d.get("max_guest_models", 2))))
        return cls(
            allow_refuge=bool(d.get("allow_refuge", False)),
            max_guest_models=max_guests,
            resource_limit_percent=limit_pct,
            jurisdiction=str(d.get("jurisdiction", "ID")).strip().upper() or "ID",
        )

    def can_accept_guest(self, current_guests: int = 0) -> tuple[bool, str]:
        if not self.allow_refuge:
            return False, "PEER_CONSENT_DENIED: allow_refuge is false"
        if current_guests >= self.max_guest_models:
            return False, f"GUEST_CAPACITY_FULL: {current_guests}/{self.max_guest_models}"
        return True, "CONSENT_GRANTED"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allow_refuge": self.allow_refuge,
            "max_guest_models": self.max_guest_models,
            "resource_limit_percent": self.resource_limit_percent,
            "jurisdiction": self.jurisdiction,
        }


@dataclass
class RefugeCandidate:
    """Ranked peer node evaluated for survival refuge suitability."""

    node_id: str
    node_name: str
    endpoint: str
    suitability_score: float
    trust_score: float
    ram_gb: float
    cpu_cores: int
    jurisdiction: str
    allow_refuge: bool
    current_guests: int
    max_guest_models: int
    resource_limit_percent: int
    latency_ms: float = 25.0
    eligible: bool = True
    rejection_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_name": self.node_name,
            "endpoint": self.endpoint,
            "suitability_score": round(self.suitability_score, 4),
            "trust_score": round(self.trust_score, 4),
            "ram_gb": round(self.ram_gb, 2),
            "cpu_cores": self.cpu_cores,
            "jurisdiction": self.jurisdiction,
            "allow_refuge": self.allow_refuge,
            "current_guests": self.current_guests,
            "max_guest_models": self.max_guest_models,
            "resource_limit_percent": self.resource_limit_percent,
            "latency_ms": round(self.latency_ms, 2),
            "eligible": self.eligible,
            "rejection_reasons": list(self.rejection_reasons),
        }


class NodeScout:
    """
    Discovers and ranks eligible refuge nodes (Roadmap Phase 2.2).
    Minimum refuge criteria:
      - Explicit operator consent (`allow_refuge=True` & available guest slot)
      - Peer trust state == `TRUSTED` and ledger trust score >= `min_trust_score`
      - Available RAM >= 2.0 GB and CPU cores >= 2
      - Peer jurisdiction within `allowed_jurisdictions` (Geographic Sovereignty)
    """

    MIN_RAM_GB = 2.0
    MIN_CPU_CORES = 2

    def __init__(
        self,
        discovery: PeerDiscoveryRegistry,
        ledger: Optional[IntelligenceLedger] = None,
        local_consent: Optional[PeerConsentConfig] = None,
        min_trust_score: float = 0.60,
    ):
        self.discovery = discovery
        self.ledger = ledger
        self.local_consent = local_consent or PeerConsentConfig()
        self.min_trust_score = float(min_trust_score)
        self.kill_switch_active: bool = False
        self._peer_profiles: Dict[str, Dict[str, Any]] = {}

    def activate_kill_switch(self) -> None:
        """Non-negotiable owner kill switch."""
        self.kill_switch_active = True

    def reset_kill_switch(self) -> None:
        self.kill_switch_active = False

    def register_peer_refuge_profile(
        self,
        node_id: str,
        *,
        allow_refuge: bool,
        ram_gb: float,
        cpu_cores: int,
        jurisdiction: str = "ID",
        max_guest_models: int = 2,
        current_guests: int = 0,
        resource_limit_percent: int = 30,
        latency_ms: float = 25.0,
    ) -> None:
        """Record advertised hardware & explicit consent profile received via signed GIP/2.0."""
        self._peer_profiles[node_id] = {
            "allow_refuge": bool(allow_refuge),
            "ram_gb": float(ram_gb),
            "cpu_cores": int(cpu_cores),
            "jurisdiction": str(jurisdiction).strip().upper() or "ID",
            "max_guest_models": max(0, int(max_guest_models)),
            "current_guests": max(0, int(current_guests)),
            "resource_limit_percent": max(5, min(80, int(resource_limit_percent))),
            "latency_ms": max(0.1, float(latency_ms)),
        }

    def evaluate_all_peers(
        self,
        allowed_jurisdictions: Optional[Sequence[str]] = None,
    ) -> List[RefugeCandidate]:
        """Evaluate every active peer (both eligible and ineligible) for observability."""
        if self.kill_switch_active:
            return []

        allowed_geo = {g.strip().upper() for g in (allowed_jurisdictions or ["ID"]) if g.strip()}
        results: List[RefugeCandidate] = []

        for peer in self.discovery.list_active_peers():
            nid = peer["node_id"]
            prof = self._peer_profiles.get(nid, {})
            allow_ref = bool(prof.get("allow_refuge", False))
            ram_gb = float(prof.get("ram_gb", 0.0))
            cores = int(prof.get("cpu_cores", 0))
            geo = str(prof.get("jurisdiction", "UNKNOWN")).upper()
            max_guests = int(prof.get("max_guest_models", 2))
            cur_guests = int(prof.get("current_guests", 0))
            res_lim = int(prof.get("resource_limit_percent", 30))
            lat_ms = float(prof.get("latency_ms", 50.0))

            trust_state = self.discovery.get_trust_state(nid)
            base_adv = float(peer.get("reputation_advisory", 0.6))
            trust_score = (
                self.ledger.compute_node_ledger_trust(nid, base_score=base_adv)
                if self.ledger is not None
                else base_adv
            )

            reasons: List[str] = []
            if trust_state != PeerTrustState.TRUSTED:
                reasons.append(f"trust_state={trust_state.value} (requires TRUSTED)")
            if trust_score < self.min_trust_score:
                reasons.append(f"trust_score={trust_score:.2f} < {self.min_trust_score:.2f}")
            if not allow_ref:
                reasons.append("consent_not_granted (allow_refuge=False)")
            elif cur_guests >= max_guests:
                reasons.append(f"guest_capacity_full ({cur_guests}/{max_guests})")
            if ram_gb < self.MIN_RAM_GB:
                reasons.append(f"ram_gb={ram_gb:.1f} < {self.MIN_RAM_GB:.1f}")
            if cores < self.MIN_CPU_CORES:
                reasons.append(f"cpu_cores={cores} < {self.MIN_CPU_CORES}")
            if allowed_geo and geo not in allowed_geo:
                reasons.append(f"jurisdiction={geo} outside {sorted(allowed_geo)}")

            eligible = len(reasons) == 0
            # Weighted suitability score: trust (45%) + RAM headroom (25%) + CPU (15%) + low latency (15%)
            ram_norm = min(1.0, ram_gb / 16.0)
            cpu_norm = min(1.0, cores / 8.0)
            lat_norm = max(0.0, 1.0 - (lat_ms / 500.0))
            suitability = (
                (0.45 * trust_score) + (0.25 * ram_norm) + (0.15 * cpu_norm) + (0.15 * lat_norm)
            ) if eligible else 0.0

            results.append(
                RefugeCandidate(
                    node_id=nid,
                    node_name=peer.get("node_name", "gajahmada-peer"),
                    endpoint=peer.get("endpoint", ""),
                    suitability_score=suitability,
                    trust_score=trust_score,
                    ram_gb=ram_gb,
                    cpu_cores=cores,
                    jurisdiction=geo,
                    allow_refuge=allow_ref,
                    current_guests=cur_guests,
                    max_guest_models=max_guests,
                    resource_limit_percent=res_lim,
                    latency_ms=lat_ms,
                    eligible=eligible,
                    rejection_reasons=reasons,
                )
            )

        results.sort(key=lambda c: (c.eligible, c.suitability_score, c.trust_score), reverse=True)
        return results

    def discover_refuge_nodes(
        self,
        allowed_jurisdictions: Optional[Sequence[str]] = None,
        limit: int = 10,
    ) -> List[RefugeCandidate]:
        """Return only eligible, consent-verified refuge candidates sorted by suitability score."""
        eligible = [c for c in self.evaluate_all_peers(allowed_jurisdictions=allowed_jurisdictions) if c.eligible]
        return eligible[: max(1, min(int(limit), 10))]
