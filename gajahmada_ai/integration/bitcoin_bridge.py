"""
Bitcoin Resilience Layer & Integration Bridge (`Phase 1–3`).

Connects existing `gajahmada_ai.bitcoin.*` services with GajahMada's Unified Survival Core,
Collaborative Training, Recovery, Governance, and Release Lifecycle without modifying
the core Bitcoin RPC/BIP-322/OP_RETURN protocols.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
import random
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from gajahmada_ai.bitcoin.anchoring import ANCHOR_SUBJECT_CODES, BitcoinAnchoringService, build_op_return_commitment
from gajahmada_ai.bitcoin.config import BitcoinConfig
from gajahmada_ai.bitcoin.exceptions import BitcoinDisabledError, BitcoinIntegrationError
from gajahmada_ai.bitcoin.identity_binding import BitcoinIdentityBindingService
from gajahmada_ai.bitcoin.node_monitor import BitcoinNodeMonitor
from gajahmada_ai.bitcoin.settlement import BitcoinSettlementService
from gajahmada_ai.bitcoin.wallet_adapter import BitcoinWalletAdapter

BRIDGE_SCHEMA_VERSION = "2.9.1"

AnchorQueueState = (
    "CREATED",
    "PENDING_AUTHORIZATION",
    "SIGNED",
    "BROADCAST",
    "MEMPOOL",
    "CONFIRMED",
    "REORGED",
    "FAILED",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_domain_separated_commitment(
    *,
    bitcoin_network: str,
    artifact_type: str,
    artifact_sha256: str,
    model_id: str,
    model_version: str,
    node_id: str,
    operator_auth_ref: str = "",
    round_id: Optional[str] = None,
    base_checkpoint_hash: Optional[str] = None,
    dataset_manifest_hash: Optional[str] = None,
    evaluation_report_hash: Optional[str] = None,
    timestamp: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Build a deterministic domain-separated SHA-256 commitment over all required
    training/model provenance fields (compact off-chain envelope -> 32B digest for OP_RETURN).
    """
    ts = timestamp or _utc_now()
    envelope = {
        "schema_version": BRIDGE_SCHEMA_VERSION,
        "domain_tag": f"GAJAHMADA_BTC_COMMITMENT_V1::{artifact_type.lower()}",
        "bitcoin_network": bitcoin_network,
        "artifact_type": artifact_type.lower(),
        "artifact_sha256": artifact_sha256.lower(),
        "model_id": model_id,
        "model_version": model_version,
        "round_id": round_id,
        "base_checkpoint_hash": base_checkpoint_hash,
        "dataset_manifest_hash": dataset_manifest_hash,
        "evaluation_report_hash": evaluation_report_hash,
        "node_id": node_id,
        "operator_auth_ref": operator_auth_ref,
        "timestamp": ts,
    }
    canonical = json.dumps(envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest(), envelope


@dataclass
class BitcoinRecoveryEvidence:
    checkpoint_sha256: str
    local_provenance_valid: bool
    bitcoin_status: str  # DISABLED | CONFIGURED | DEGRADED | PENDING | VERIFIED | FAILED
    bitcoin_verified: bool
    network: str
    anchor_id: Optional[str] = None
    txid: Optional[str] = None
    confirmations: int = 0
    required_confirmations: int = 0
    reorg_detected: bool = False
    commitment_sha256: Optional[str] = None
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BitcoinIdentityAdapter:
    """Adapter preserving strict separation of Layer 1 (Ed25519) & Layer 2 (Bitcoin wallet)."""

    def __init__(
        self,
        identity_service: Optional[BitcoinIdentityBindingService] = None,
        wallet_adapter: Optional[BitcoinWalletAdapter] = None,
    ):
        self.identity_service = identity_service
        self.wallet_adapter = wallet_adapter

    def get_node_binding_status(self, node_id: str) -> Dict[str, Any]:
        if self.identity_service is None:
            return {"status": "DISABLED", "bound": False, "node_id": node_id}
        try:
            binding = self.identity_service.get_active_binding(node_id)
            if binding is None:
                return {"status": "CONFIGURED", "bound": False, "node_id": node_id}
            return {
                "status": "VERIFIED" if binding.get("status") == "VERIFIED" else "PENDING",
                "bound": binding.get("status") == "VERIFIED",
                "node_id": node_id,
                "bitcoin_address": binding.get("bitcoin_address"),
                "bitcoin_network": binding.get("bitcoin_network"),
                "proof_scheme": binding.get("proof_scheme"),
            }
        except Exception as exc:
            return {"status": "FAILED", "bound": False, "node_id": node_id, "error": str(exc)}


class BitcoinHealthMonitor:
    """Reports honest Bitcoin Core status distinguishing CONFIGURED/DISABLED/CONNECTED/DEGRADED/FAILED."""

    def __init__(self, config: Optional[BitcoinConfig] = None, monitor: Optional[BitcoinNodeMonitor] = None):
        self.config = config
        self.monitor = monitor

    def check_status(self) -> Dict[str, Any]:
        if self.config is None or not self.config.enabled:
            return {
                "status": "DISABLED",
                "enabled": False,
                "connected": False,
                "network": self.config.network.value if self.config else "regtest",
                "synced": False,
                "mainnet_financial_ready": False,
            }
        if self.monitor is None:
            return {
                "status": "CONFIGURED",
                "enabled": True,
                "connected": False,
                "network": self.config.network.value,
                "synced": False,
                "mainnet_financial_ready": False,
            }
        try:
            health = self.monitor.check_health(strict_network=False)
            if not health.connected:
                st = "DEGRADED"
            elif health.initial_block_download or not health.network_matches:
                st = "DEGRADED"
            else:
                st = "CONNECTED"
            return {
                "status": st,
                "enabled": True,
                "connected": bool(health.connected),
                "network": health.configured_network.value,
                "chain": health.chain,
                "blocks": health.blocks,
                "headers": health.headers,
                "synced": bool(not health.initial_block_download and health.connected),
                "network_matches": bool(health.network_matches),
                "wallet_loaded": bool(health.wallet_loaded),
                "mainnet_financial_ready": bool(health.mainnet_financial_ready),
                "error": health.error,
            }
        except Exception as exc:
            return {
                "status": "FAILED",
                "enabled": True,
                "connected": False,
                "network": self.config.network.value,
                "synced": False,
                "error": str(exc),
            }


class BitcoinAnchorService:
    """Persistent queue + retry + authorization + state-machine wrapper around `BitcoinAnchoringService`."""

    def __init__(
        self,
        *,
        db_path: str = "./data/bitcoin_bridge_queue.db",
        config: Optional[BitcoinConfig] = None,
        anchoring_service: Optional[BitcoinAnchoringService] = None,
        base_backoff_sec: float = 2.0,
        max_backoff_sec: float = 300.0,
    ):
        self.db_path = os.path.abspath(db_path)
        self.config = config or BitcoinConfig.from_env()
        self.anchoring = anchoring_service
        self.base_backoff_sec = float(base_backoff_sec)
        self.max_backoff_sec = float(max_backoff_sec)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS bridge_anchor_queue (
                    queue_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    bitcoin_network TEXT NOT NULL,
                    artifact_type TEXT NOT NULL,
                    artifact_sha256 TEXT NOT NULL,
                    commitment_sha256 TEXT NOT NULL,
                    envelope_json TEXT NOT NULL,
                    op_return_hex TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    round_id TEXT,
                    operator_authorized INTEGER NOT NULL DEFAULT 0,
                    operator_auth_ref TEXT NOT NULL DEFAULT '',
                    state TEXT NOT NULL,
                    anchor_id TEXT,
                    txid TEXT,
                    confirmations INTEGER NOT NULL DEFAULT 0,
                    required_confirmations INTEGER NOT NULL DEFAULT 1,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    next_retry_epoch REAL NOT NULL DEFAULT 0.0,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bridge_anchor_audit (
                    event_id TEXT PRIMARY KEY,
                    queue_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def _audit(self, conn: sqlite3.Connection, queue_id: str, event_type: str, details: Dict[str, Any]) -> None:
        conn.execute(
            "INSERT INTO bridge_anchor_audit (event_id, queue_id, event_type, details_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (f"bqa-{uuid.uuid4().hex[:12]}", queue_id, event_type, json.dumps(details, sort_keys=True), _utc_now()),
        )

    def enqueue_commitment(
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
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        stype = artifact_type.strip().lower()
        if stype not in ANCHOR_SUBJECT_CODES:
            raise ValueError(f"Unsupported artifact_type '{artifact_type}'.")

        net = self.config.network.value
        commit_sha, envelope = compute_domain_separated_commitment(
            bitcoin_network=net,
            artifact_type=stype,
            artifact_sha256=artifact_sha256,
            model_id=model_id,
            model_version=model_version,
            node_id=node_id,
            operator_auth_ref=operator_auth_ref,
            round_id=round_id,
            base_checkpoint_hash=base_checkpoint_hash,
            dataset_manifest_hash=dataset_manifest_hash,
            evaluation_report_hash=evaluation_report_hash,
        )
        op_ret = build_op_return_commitment(stype, commit_sha)
        idem = idempotency_key or f"{net}:{stype}:{artifact_sha256.lower()}"
        init_state = "CREATED" if operator_authorized else "PENDING_AUTHORIZATION"
        now = _utc_now()

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM bridge_anchor_queue WHERE idempotency_key = ?", (idem,)
            ).fetchone()
            if existing is not None:
                return self._row_to_dict(existing)

            qid = f"bq-{uuid.uuid4().hex[:12]}"
            conn.execute(
                """
                INSERT INTO bridge_anchor_queue (
                    queue_id, idempotency_key, bitcoin_network, artifact_type, artifact_sha256,
                    commitment_sha256, envelope_json, op_return_hex, model_id, model_version,
                    round_id, operator_authorized, operator_auth_ref, state, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    qid,
                    idem,
                    net,
                    stype,
                    artifact_sha256.lower(),
                    commit_sha,
                    json.dumps(envelope, sort_keys=True),
                    op_ret,
                    model_id,
                    model_version,
                    round_id,
                    1 if operator_authorized else 0,
                    operator_auth_ref,
                    init_state,
                    now,
                    now,
                ),
            )
            self._audit(conn, qid, "ENQUEUED", {"state": init_state, "artifact_type": stype})
            row = conn.execute("SELECT * FROM bridge_anchor_queue WHERE queue_id = ?", (qid,)).fetchone()
            conn.commit()
            return self._row_to_dict(row)

    def authorize(self, queue_id: str, operator_auth_ref: str) -> Dict[str, Any]:
        if not operator_auth_ref.strip():
            raise ValueError("operator_auth_ref is required to authorize Bitcoin anchor.")
        now = _utc_now()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM bridge_anchor_queue WHERE queue_id = ?", (queue_id,)).fetchone()
            if row is None:
                raise KeyError(f"Queue item '{queue_id}' not found.")
            new_state = "CREATED" if row["state"] == "PENDING_AUTHORIZATION" else row["state"]
            conn.execute(
                "UPDATE bridge_anchor_queue SET operator_authorized = 1, operator_auth_ref = ?, state = ?, updated_at = ? WHERE queue_id = ?",
                (operator_auth_ref, new_state, now, queue_id),
            )
            self._audit(conn, queue_id, "AUTHORIZED", {"operator_auth_ref": operator_auth_ref})
            updated = conn.execute("SELECT * FROM bridge_anchor_queue WHERE queue_id = ?", (queue_id,)).fetchone()
            conn.commit()
            return self._row_to_dict(updated)

    def process_queue_once(self, *, now_epoch: Optional[float] = None, check_confirmed: bool = False) -> Dict[str, Any]:
        """Attempt to advance authorized anchors through prepare -> sign -> broadcast -> confirm without crashing on RPC outage."""
        cur_ep = now_epoch if now_epoch is not None else time.time()
        processed = 0
        confirmed = 0
        deferred = 0
        reorged = 0

        if not self.config.enabled or not self.config.anchoring_enabled or self.anchoring is None:
            return {"status": "DISABLED", "processed": 0, "confirmed": 0, "deferred": 0, "reorged": 0}

        target_states = (
            "('CREATED', 'SIGNED', 'BROADCAST', 'MEMPOOL', 'CONFIRMED', 'REORGED', 'FAILED')"
            if check_confirmed
            else "('CREATED', 'SIGNED', 'BROADCAST', 'MEMPOOL', 'REORGED', 'FAILED')"
        )
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM bridge_anchor_queue
                WHERE operator_authorized = 1
                  AND state IN {target_states}
                  AND next_retry_epoch <= ?
                ORDER BY created_at ASC
                """,
                (cur_ep,),
            ).fetchall()

        for row in rows:
            qid = row["queue_id"]
            processed += 1
            try:
                anchor_id = row["anchor_id"]
                if not anchor_id:
                    try:
                        anc = self.anchoring.prepare_anchor(
                            subject_type=row["artifact_type"],
                            artifact_sha256=row["commitment_sha256"],
                            artifact_ref=f"{row['model_id']}:{row['model_version']}:{row['artifact_sha256'][:12]}",
                        )
                        anchor_id = anc["anchor_id"]
                    except BitcoinIntegrationError as exc:
                        if "DUPLICATE_ANCHOR" in str(exc):
                            for item in self.anchoring.list_anchors(limit=200):
                                if item["artifact_sha256"] == row["commitment_sha256"] and item["subject_type"] == row["artifact_type"]:
                                    anchor_id = item["anchor_id"]
                                    break
                        else:
                            raise

                anc_rec = self.anchoring.get_anchor(anchor_id)
                if anc_rec["status"] in ("CREATED", "REORGED", "FAILED"):
                    rpc = self.anchoring.monitor.rpc
                    raw_tx = rpc.call("createrawtransaction", [[], {"data": row["op_return_hex"]}], require_enabled=True)
                    funded = rpc.call("fundrawtransaction", [raw_tx], require_enabled=True)
                    funded_hex = funded["hex"] if isinstance(funded, dict) else str(funded)
                    signed = rpc.call("signrawtransactionwithwallet", [funded_hex], require_enabled=True)
                    signed_hex = signed["hex"] if isinstance(signed, dict) else str(signed)
                    anc_rec = self.anchoring.authorize_and_sign(
                        anchor_id,
                        operator_id=row["operator_auth_ref"] or "operator",
                        signed_tx_hex=signed_hex,
                    )
                if anc_rec["status"] == "SIGNED":
                    anc_rec = self.anchoring.broadcast_anchor(anchor_id)
                elif anc_rec["status"] in ("BROADCAST", "MEMPOOL", "CONFIRMED"):
                    anc_rec = self.anchoring.refresh_status(anchor_id)

                st = anc_rec["status"]
                if st == "CONFIRMED":
                    confirmed += 1
                elif st == "REORGED":
                    reorged += 1

                with self._lock, self._connect() as conn:
                    conn.execute(
                        """
                        UPDATE bridge_anchor_queue
                        SET state = ?, anchor_id = ?, txid = ?, confirmations = ?, required_confirmations = ?,
                            last_error = ?, updated_at = ?
                        WHERE queue_id = ?
                        """,
                        (
                            st,
                            anchor_id,
                            anc_rec.get("txid"),
                            int(anc_rec.get("confirmations") or 0),
                            int(anc_rec.get("required_confirmations") or 1),
                            anc_rec.get("last_error"),
                            _utc_now(),
                            qid,
                        ),
                    )
                    self._audit(conn, qid, f"STATE_{st}", {"anchor_id": anchor_id, "txid": anc_rec.get("txid")})
                    conn.commit()
            except Exception as exc:
                deferred += 1
                retries = int(row["retry_count"]) + 1
                jitter = random.uniform(0.0, 0.5)
                delay = min(self.max_backoff_sec, self.base_backoff_sec * (2 ** min(retries, 8))) + jitter
                with self._lock, self._connect() as conn:
                    conn.execute(
                        """
                        UPDATE bridge_anchor_queue
                        SET state = 'FAILED', retry_count = ?, next_retry_epoch = ?, last_error = ?, updated_at = ?
                        WHERE queue_id = ?
                        """,
                        (retries, cur_ep + delay, str(exc), _utc_now(), qid),
                    )
                    self._audit(conn, qid, "RETRY_SCHEDULED", {"retry_count": retries, "error": str(exc)})
                    conn.commit()

        return {
            "status": "CONNECTED" if deferred == 0 else "DEGRADED",
            "processed": processed,
            "confirmed": confirmed,
            "deferred": deferred,
            "reorged": reorged,
        }

    def get_queue_summary(self) -> Dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute("SELECT state, COUNT(*) AS cnt FROM bridge_anchor_queue GROUP BY state").fetchall()
            counts = {r["state"]: int(r["cnt"]) for r in rows}
            total = sum(counts.values())
            return {
                "total": total,
                "pending": counts.get("CREATED", 0) + counts.get("PENDING_AUTHORIZATION", 0) + counts.get("SIGNED", 0) + counts.get("BROADCAST", 0) + counts.get("MEMPOOL", 0),
                "confirmed": counts.get("CONFIRMED", 0),
                "reorged": counts.get("REORGED", 0),
                "failed": counts.get("FAILED", 0),
                "by_state": counts,
            }

    def find_by_artifact_sha256(self, artifact_sha256: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM bridge_anchor_queue WHERE artifact_sha256 = ? ORDER BY created_at DESC LIMIT 1",
                (artifact_sha256.lower(),),
            ).fetchone()
            return self._row_to_dict(row) if row else None

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["operator_authorized"] = bool(d["operator_authorized"])
        d["envelope"] = json.loads(d.pop("envelope_json") or "{}")
        return d


class BitcoinProofVerifier:
    """Verifies off-chain artifacts against Bitcoin anchor commitments & confirmation policy."""

    def __init__(self, anchor_service: BitcoinAnchorService):
        self.anchor_service = anchor_service

    def verify_checkpoint_proof(
        self,
        *,
        checkpoint_sha256: str,
        local_provenance_valid: bool,
    ) -> BitcoinRecoveryEvidence:
        net = self.anchor_service.config.network.value
        if not self.anchor_service.config.enabled or not self.anchor_service.config.anchoring_enabled:
            return BitcoinRecoveryEvidence(
                checkpoint_sha256=checkpoint_sha256,
                local_provenance_valid=local_provenance_valid,
                bitcoin_status="DISABLED",
                bitcoin_verified=False,
                network=net,
                reason="Bitcoin anchoring disabled; local provenance remains authoritative.",
            )

        qrow = self.anchor_service.find_by_artifact_sha256(checkpoint_sha256)
        if qrow is None:
            return BitcoinRecoveryEvidence(
                checkpoint_sha256=checkpoint_sha256,
                local_provenance_valid=local_provenance_valid,
                bitcoin_status="PENDING",
                bitcoin_verified=False,
                network=net,
                reason="No Bitcoin anchor queued for this checkpoint yet.",
            )

        anchor_id = qrow.get("anchor_id")
        if anchor_id and self.anchor_service.anchoring is not None:
            try:
                proof = self.anchor_service.anchoring.verify_anchor_proof(
                    anchor_id, qrow.get("commitment_sha256") or ""
                )
                confirmed = bool(proof.get("verified"))
                reorged = proof.get("status") == "REORGED"
                return BitcoinRecoveryEvidence(
                    checkpoint_sha256=checkpoint_sha256,
                    local_provenance_valid=local_provenance_valid,
                    bitcoin_status="VERIFIED" if confirmed else ("FAILED" if reorged else "PENDING"),
                    bitcoin_verified=confirmed,
                    network=net,
                    anchor_id=anchor_id,
                    txid=proof.get("txid"),
                    confirmations=int(proof.get("confirmations") or 0),
                    required_confirmations=int(proof.get("required_confirmations") or 1),
                    reorg_detected=reorged,
                    commitment_sha256=qrow.get("commitment_sha256"),
                    reason="Confirmed on Bitcoin" if confirmed else f"Anchor status={proof.get('status')}",
                )
            except Exception as exc:
                return BitcoinRecoveryEvidence(
                    checkpoint_sha256=checkpoint_sha256,
                    local_provenance_valid=local_provenance_valid,
                    bitcoin_status="DEGRADED",
                    bitcoin_verified=False,
                    network=net,
                    anchor_id=anchor_id,
                    commitment_sha256=qrow.get("commitment_sha256"),
                    reason=f"Bitcoin RPC verification unavailable: {exc}",
                )

        return BitcoinRecoveryEvidence(
            checkpoint_sha256=checkpoint_sha256,
            local_provenance_valid=local_provenance_valid,
            bitcoin_status="PENDING" if qrow["state"] != "FAILED" else "DEGRADED",
            bitcoin_verified=False,
            network=net,
            anchor_id=anchor_id,
            txid=qrow.get("txid"),
            commitment_sha256=qrow.get("commitment_sha256"),
            reason=f"Anchor queued in state={qrow['state']}",
        )


class BitcoinSettlementAdapter:
    """Thin DI wrapper around `BitcoinSettlementService`."""

    def __init__(self, settlement_service: Optional[BitcoinSettlementService] = None):
        self.settlement_service = settlement_service

    def status(self) -> Dict[str, Any]:
        if self.settlement_service is None:
            return {"status": "DISABLED"}
        try:
            self.settlement_service.monitor.config
            return {
                "status": "CONFIGURED" if self.settlement_service.config.settlement_enabled else "DISABLED",
                "network": self.settlement_service.config.network.value,
            }
        except Exception as exc:
            return {"status": "FAILED", "error": str(exc)}


class BitcoinIntegrationBridge:
    """Facade connecting Identity, Anchoring Queue, Proof Verifier, Settlement, and Health Monitor."""

    def __init__(
        self,
        *,
        config: Optional[BitcoinConfig] = None,
        monitor: Optional[BitcoinNodeMonitor] = None,
        wallet_adapter: Optional[BitcoinWalletAdapter] = None,
        identity_service: Optional[BitcoinIdentityBindingService] = None,
        anchoring_service: Optional[BitcoinAnchoringService] = None,
        settlement_service: Optional[BitcoinSettlementService] = None,
        queue_db_path: str = "./data/bitcoin_bridge_queue.db",
    ):
        self.config = config or BitcoinConfig.from_env()
        self.health_monitor = BitcoinHealthMonitor(config=self.config, monitor=monitor)
        self.identity_adapter = BitcoinIdentityAdapter(identity_service=identity_service, wallet_adapter=wallet_adapter)
        self.anchor_service = BitcoinAnchorService(
            db_path=queue_db_path, config=self.config, anchoring_service=anchoring_service
        )
        self.proof_verifier = BitcoinProofVerifier(self.anchor_service)
        self.settlement_adapter = BitcoinSettlementAdapter(settlement_service=settlement_service)

    def get_observability_status(self, node_id: Optional[str] = None) -> Dict[str, Any]:
        health = self.health_monitor.check_status()
        qsum = self.anchor_service.get_queue_summary()
        return {
            "bitcoin_connectivity": health,
            "node_identity_binding": self.identity_adapter.get_node_binding_status(node_id) if node_id else {"status": "CONFIGURED"},
            "anchor_queue": qsum,
            "settlement": self.settlement_adapter.status(),
        }
