"""
GajahMada AI — Persistent Authenticated ContributionTracker & PoI Calculator (`gajahmada_ai/blockchain/contribution.py`).

Purpose:
    Tracks verifiable, Ed25519-signed node contributions (`INFERENCE_TOKENS`,
    `KNOWLEDGE_INGESTED`, `REFUGE_PROVIDED`, `TRAINING_STEPS`) in persistent SQLite WAL
    storage with strict `contribution_id` and `(node_id, contribution_type, evidence_hash)`
    uniqueness enforcement, node signature verification, and evidence validation.

Accounting Policy (Release 2.7 Priority 3):
    PoI credits (`INTERNAL_POI_COMPUTE_CREDIT`) are strictly internal accounting units
    for federated compute/storage coordination and carry zero external monetary/token status.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import os
import re
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

from gajahmada_ai.cognition.answer_relevance import relevance_score
from gajahmada_ai.security.crypto import NodeIdentity

ACCOUNTING_UNIT = "INTERNAL_POI_COMPUTE_CREDIT"
_HEX_EVIDENCE_RE = re.compile(r"^[0-9a-fA-F]{16,128}$")


class ContributionType(str, Enum):
    """Canonical Proof-of-Intelligence contribution categories."""

    INFERENCE_TOKENS = "INFERENCE_TOKENS"
    KNOWLEDGE_INGESTED = "KNOWLEDGE_INGESTED"
    REFUGE_PROVIDED = "REFUGE_PROVIDED"
    TRAINING_STEPS = "TRAINING_STEPS"


CONTRIBUTION_TYPE_VALUES = frozenset(c.value for c in ContributionType)


@dataclass(frozen=True)
class ContributionRecord:
    contribution_id: str
    node_id: str
    contribution_type: str
    amount: float
    quality_score: float
    reward_credits: float
    evidence_hash: str
    evidence_ref: str
    signature: str
    timestamp: float
    accounting_unit: str = ACCOUNTING_UNIT

    def signable_dict(self) -> Dict[str, Any]:
        return {
            "contribution_id": self.contribution_id,
            "node_id": self.node_id,
            "contribution_type": self.contribution_type,
            "amount": round(float(self.amount), 4),
            "quality_score": round(float(self.quality_score), 6),
            "reward_credits": round(float(self.reward_credits), 6),
            "evidence_hash": self.evidence_hash,
            "evidence_ref": self.evidence_ref,
            "accounting_unit": self.accounting_unit,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            **self.signable_dict(),
            "signature": self.signature,
            "timestamp": round(self.timestamp, 4),
        }


def build_signed_contribution_claim(
    signer: NodeIdentity,
    *,
    contribution_type: ContributionType | str,
    amount: float,
    quality_score: float,
    reward_credits: float,
    evidence_hash: str,
    evidence_ref: str,
    contribution_id: Optional[str] = None,
    timestamp: Optional[float] = None,
) -> ContributionRecord:
    """Create and Ed25519-sign a canonical `ContributionRecord` using `signer`."""
    ctype = contribution_type.value if isinstance(contribution_type, ContributionType) else str(contribution_type).strip().upper()
    if ctype not in CONTRIBUTION_TYPE_VALUES:
        raise ValueError(f"Unsupported contribution_type: '{ctype}'")
    cid = (contribution_id or "").strip() or f"poi-{uuid.uuid4().hex[:16]}"
    ev_hash = (evidence_hash or "").strip().lower()
    ev_ref = (evidence_ref or "").strip()
    if not _HEX_EVIDENCE_RE.match(ev_hash):
        raise ValueError("evidence_hash must be a 16..128 character hexadecimal digest.")
    if len(ev_ref) < 4:
        raise ValueError("evidence_ref must be a non-empty verifiable work reference (>= 4 chars).")
    amt = round(float(amount), 4)
    q_score = round(max(0.0, min(1.0, float(quality_score))), 6)
    rew = round(max(0.0, float(reward_credits)), 6)
    if amt <= 0:
        raise ValueError("Contribution amount must be strictly positive.")

    unsigned = ContributionRecord(
        contribution_id=cid,
        node_id=signer.node_id,
        contribution_type=ctype,
        amount=amt,
        quality_score=q_score,
        reward_credits=rew,
        evidence_hash=ev_hash,
        evidence_ref=ev_ref[:256],
        signature="",
        timestamp=round(float(timestamp if timestamp is not None else time.time()), 4),
    )
    sig = signer.sign_dict(unsigned.signable_dict())
    return ContributionRecord(
        contribution_id=unsigned.contribution_id,
        node_id=unsigned.node_id,
        contribution_type=unsigned.contribution_type,
        amount=unsigned.amount,
        quality_score=unsigned.quality_score,
        reward_credits=unsigned.reward_credits,
        evidence_hash=unsigned.evidence_hash,
        evidence_ref=unsigned.evidence_ref,
        signature=sig,
        timestamp=unsigned.timestamp,
        accounting_unit=ACCOUNTING_UNIT,
    )


def verify_contribution_record(
    rec: ContributionRecord,
    verifier: Optional[NodeIdentity] = None,
) -> tuple[bool, str]:
    """Verify Ed25519 node signature, non-revocation, and evidence integrity on `rec`."""
    checker = verifier or NodeIdentity(key_path=None)
    if not rec.contribution_id or len(rec.contribution_id.strip()) < 4:
        return False, "INVALID_CONTRIBUTION_ID"
    if rec.contribution_type not in CONTRIBUTION_TYPE_VALUES:
        return False, "UNSUPPORTED_CONTRIBUTION_TYPE"
    if rec.accounting_unit != ACCOUNTING_UNIT:
        return False, "INVALID_ACCOUNTING_UNIT"
    if not rec.node_id or not rec.signature:
        return False, "MISSING_NODE_ID_OR_SIGNATURE"
    if checker.is_revoked(rec.node_id):
        return False, "CONTRIBUTOR_NODE_REVOKED"
    if rec.amount <= 0 or not (0.0 <= rec.quality_score <= 1.0) or rec.reward_credits < 0:
        return False, "INVALID_CONTRIBUTION_METRICS"
    if not _HEX_EVIDENCE_RE.match(rec.evidence_hash or ""):
        return False, "INVALID_EVIDENCE_HASH"
    if not rec.evidence_ref or len(rec.evidence_ref.strip()) < 4:
        return False, "MISSING_EVIDENCE_REFERENCE"
    if not checker.verify_dict(rec.signable_dict(), rec.signature, rec.node_id):
        return False, "INVALID_ED25519_NODE_SIGNATURE"
    return True, "VALID"


def compute_document_quality_score(document_text: str) -> float:
    """Derive deterministic [0.0, 1.0] quality score using the HF governance `QualityFilter`."""
    clean = (document_text or "").strip()
    if not clean:
        return 0.0
    try:
        from gajahmada_ai.gnnm.data.huggingface.quality_filter import QualityFilter

        qf = QualityFilter(min_chars=20)
        res = qf.evaluate(clean)
        if isinstance(res, dict):
            return round(max(0.0, min(1.0, float(res.get("quality_score", 0.75 if res.get("passed") else 0.0)))), 6)
        passed = bool(getattr(res, "passed", True))
        score = float(getattr(res, "quality_score", 0.8 if passed else 0.0))
        return round(max(0.0, min(1.0, score if passed else 0.0)), 6)
    except Exception:
        words = clean.split()
        if len(words) < 4:
            return 0.0
        uniq_ratio = len(set(w.lower() for w in words)) / len(words)
        return round(max(0.0, min(1.0, uniq_ratio)), 6)


def calculate_poi_reward(
    *,
    inference_tokens: int = 0,
    quality_score: float = 1.0,
    task_multiplier: float = 0.01,
    knowledge_docs: int = 0,
    quality_filter_score: float = 1.0,
    refuge_hours: float = 0.0,
    resource_percent_given: float = 0.0,
    training_steps: int = 0,
    training_step_weight: float = 0.05,
) -> float:
    """
    100% deterministic Proof-of-Intelligence internal compute credit formula:
      reward = (inference_tokens * quality_score * task_multiplier)
               + (knowledge_docs * quality_filter_score)
               + (refuge_hours * resource_percent_given)
               + (training_steps * training_step_weight)
    """
    inf_part = max(0, int(inference_tokens)) * max(0.0, min(1.0, float(quality_score))) * max(0.0, float(task_multiplier))
    know_part = max(0, int(knowledge_docs)) * max(0.0, min(1.0, float(quality_filter_score)))
    ref_part = max(0.0, float(refuge_hours)) * max(0.0, min(100.0, float(resource_percent_given)))
    trn_part = max(0, int(training_steps)) * max(0.0, float(training_step_weight))
    return round(inf_part + know_part + ref_part + trn_part, 6)


def _default_persistent_db_path() -> str:
    base = "/tmp/knowledge_store" if os.environ.get("VERCEL") == "1" else "./knowledge_store"
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, "poi_contributions.db")


class ContributionTracker:
    """
    Persistent SQLite WAL tracker for Ed25519-signed node PoI contributions.
    Enforces unique `contribution_id`s, unique `(node_id, contribution_type, evidence_hash)`,
    cryptographic signature verification, and concurrency-safe atomic writes.
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        *,
        verifier: Optional[NodeIdentity] = None,
        allow_ephemeral: bool = False,
    ):
        resolved = (db_path or "").strip() or _default_persistent_db_path()
        if resolved == ":memory:" and not allow_ephemeral:
            raise ValueError("ContributionTracker requires persistent SQLite storage (pass db_path or allow_ephemeral=True for isolated unit tests).")
        self.db_path = resolved
        self.verifier = verifier or NodeIdentity(key_path=None)
        self._lock = threading.RLock()
        self._mem_conn: Optional[sqlite3.Connection] = None
        if self.db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self.db_path == ":memory:":
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
            return self._mem_conn
        conn = sqlite3.connect(self.db_path, timeout=15.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS poi_contributions (
                        contribution_id TEXT PRIMARY KEY,
                        node_id TEXT NOT NULL,
                        contribution_type TEXT NOT NULL,
                        amount REAL NOT NULL,
                        quality_score REAL NOT NULL,
                        reward_credits REAL NOT NULL,
                        evidence_hash TEXT NOT NULL DEFAULT '',
                        evidence_ref TEXT NOT NULL DEFAULT '',
                        signature TEXT NOT NULL DEFAULT '',
                        accounting_unit TEXT NOT NULL DEFAULT 'INTERNAL_POI_COMPUTE_CREDIT',
                        timestamp REAL NOT NULL
                    )
                    """
                )
                # Forward-compatible column migration if upgrading an existing v2.6 SQLite DB
                existing_cols = {
                    r[1] for r in conn.execute("PRAGMA table_info(poi_contributions);").fetchall()
                }
                for col, ddl in (
                    ("evidence_hash", "TEXT NOT NULL DEFAULT ''"),
                    ("evidence_ref", "TEXT NOT NULL DEFAULT ''"),
                    ("signature", "TEXT NOT NULL DEFAULT ''"),
                    ("accounting_unit", "TEXT NOT NULL DEFAULT 'INTERNAL_POI_COMPUTE_CREDIT'"),
                ):
                    if col not in existing_cols:
                        conn.execute(f"ALTER TABLE poi_contributions ADD COLUMN {col} {ddl};")

                conn.execute("CREATE INDEX IF NOT EXISTS idx_poi_node ON poi_contributions(node_id);")
                conn.execute(
                    """
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_poi_unique_evidence
                    ON poi_contributions(node_id, contribution_type, evidence_hash)
                    WHERE evidence_hash != ''
                    """
                )
            finally:
                if self.db_path != ":memory:":
                    conn.close()

    def submit_authenticated(self, rec: ContributionRecord) -> ContributionRecord:
        """
        Verify Ed25519 node signature + evidence and atomically persist `rec`.
        - Idempotently returns existing record if identical `contribution_id` and parameters match.
        - Rejects conflicting `contribution_id` or duplicate `(node_id, contribution_type, evidence_hash)`!
        """
        ok, reason = verify_contribution_record(rec, verifier=self.verifier)
        if not ok:
            if "SIGNATURE" in reason or "REVOKED" in reason or "MISSING_NODE" in reason:
                raise PermissionError(f"Contribution authentication failed: {reason}")
            raise ValueError(f"Contribution validation failed: {reason}")

        with self._lock:
            conn = self._connect()
            try:
                if self.db_path != ":memory:":
                    conn.execute("BEGIN IMMEDIATE;")
                try:
                    existing = self._fetch_by_id_unlocked(conn, rec.contribution_id)
                    if existing is not None:
                        if existing.signable_dict() == rec.signable_dict():
                            if self.db_path != ":memory:":
                                conn.execute("COMMIT;")
                            return existing
                        raise ValueError(
                            f"CONTRIBUTION_ID_CONFLICT: '{rec.contribution_id}' already exists with different parameters."
                        )

                    dup_ev = conn.execute(
                        """
                        SELECT contribution_id FROM poi_contributions
                        WHERE node_id = ? AND contribution_type = ? AND evidence_hash = ?
                        """,
                        (rec.node_id, rec.contribution_type, rec.evidence_hash),
                    ).fetchone()
                    if dup_ev is not None:
                        raise ValueError(
                            f"DUPLICATE_CONTRIBUTION_EVIDENCE: evidence_hash '{rec.evidence_hash[:16]}...' already claimed in '{dup_ev[0]}'."
                        )

                    conn.execute(
                        """
                        INSERT INTO poi_contributions
                        (contribution_id, node_id, contribution_type, amount, quality_score, reward_credits,
                         evidence_hash, evidence_ref, signature, accounting_unit, timestamp)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rec.contribution_id,
                            rec.node_id,
                            rec.contribution_type,
                            rec.amount,
                            rec.quality_score,
                            rec.reward_credits,
                            rec.evidence_hash,
                            rec.evidence_ref,
                            rec.signature,
                            rec.accounting_unit,
                            rec.timestamp,
                        ),
                    )
                    if self.db_path != ":memory:":
                        conn.execute("COMMIT;")
                    else:
                        conn.commit()
                    return rec
                except Exception:
                    if self.db_path != ":memory:":
                        conn.execute("ROLLBACK;")
                    raise
            finally:
                if self.db_path != ":memory:":
                    conn.close()

    @staticmethod
    def _fetch_by_id_unlocked(conn: sqlite3.Connection, contribution_id: str) -> Optional[ContributionRecord]:
        row = conn.execute(
            """
            SELECT contribution_id, node_id, contribution_type, amount, quality_score, reward_credits,
                   evidence_hash, evidence_ref, signature, accounting_unit, timestamp
            FROM poi_contributions WHERE contribution_id = ?
            """,
            (contribution_id,),
        ).fetchone()
        if row is None:
            return None
        return ContributionRecord(
            contribution_id=row[0],
            node_id=row[1],
            contribution_type=row[2],
            amount=float(row[3]),
            quality_score=float(row[4]),
            reward_credits=float(row[5]),
            evidence_hash=str(row[6] or ""),
            evidence_ref=str(row[7] or ""),
            signature=str(row[8] or ""),
            accounting_unit=str(row[9] or ACCOUNTING_UNIT),
            timestamp=float(row[10]),
        )

    def get_contribution(self, contribution_id: str) -> Optional[ContributionRecord]:
        with self._lock:
            conn = self._connect()
            try:
                return self._fetch_by_id_unlocked(conn, contribution_id)
            finally:
                if self.db_path != ":memory:":
                    conn.close()

    @staticmethod
    def _derive_evidence_hash(seed_text: str, explicit_hash: Optional[str]) -> str:
        if explicit_hash:
            return explicit_hash.strip().lower()
        return hashlib.sha256(seed_text.encode("utf-8")).hexdigest()

    def record_inference(
        self,
        node_id: str,
        inference_tokens: int,
        *,
        signer: NodeIdentity,
        evidence_ref: str = "",
        evidence_hash: Optional[str] = None,
        contribution_id: Optional[str] = None,
        question: Optional[str] = None,
        answer: Optional[str] = None,
        quality_score: Optional[float] = None,
        task_multiplier: float = 0.01,
    ) -> ContributionRecord:
        if signer.node_id != node_id:
            raise PermissionError("Signer identity node_id does not match contribution node_id.")
        q_score = (
            float(quality_score)
            if quality_score is not None
            else (relevance_score(question, answer) if (question and answer) else 1.0)
        )
        q_score = max(0.0, min(1.0, q_score))
        if q_score <= 0.0:
            raise ValueError("Cannot record PoI inference contribution with zero quality_score.")
        reward = calculate_poi_reward(
            inference_tokens=inference_tokens,
            quality_score=q_score,
            task_multiplier=task_multiplier,
        )
        cid = (contribution_id or "").strip() or f"poi-{uuid.uuid4().hex[:16]}"
        eref = (evidence_ref or "").strip() or f"inference:{cid}"
        ehash = self._derive_evidence_hash(f"{node_id}|INFERENCE|{eref}|{inference_tokens}|{question or ''}|{answer or ''}", evidence_hash)
        rec = build_signed_contribution_claim(
            signer,
            contribution_id=cid,
            contribution_type=ContributionType.INFERENCE_TOKENS,
            amount=float(max(0, int(inference_tokens))),
            quality_score=q_score,
            reward_credits=reward,
            evidence_hash=ehash,
            evidence_ref=eref,
        )
        return self.submit_authenticated(rec)

    def record_knowledge_ingested(
        self,
        node_id: str,
        knowledge_docs: int = 1,
        *,
        signer: NodeIdentity,
        evidence_ref: str = "",
        evidence_hash: Optional[str] = None,
        contribution_id: Optional[str] = None,
        document_text: Optional[str] = None,
        quality_filter_score: Optional[float] = None,
    ) -> ContributionRecord:
        if signer.node_id != node_id:
            raise PermissionError("Signer identity node_id does not match contribution node_id.")
        qf_score = (
            float(quality_filter_score)
            if quality_filter_score is not None
            else (compute_document_quality_score(document_text) if document_text is not None else 0.85)
        )
        qf_score = max(0.0, min(1.0, qf_score))
        if qf_score <= 0.0:
            raise ValueError("Cannot record PoI knowledge contribution failing quality filter (score=0).")
        reward = calculate_poi_reward(knowledge_docs=knowledge_docs, quality_filter_score=qf_score)
        cid = (contribution_id or "").strip() or f"poi-{uuid.uuid4().hex[:16]}"
        eref = (evidence_ref or "").strip() or f"knowledge:{cid}"
        ehash = self._derive_evidence_hash(f"{node_id}|KNOWLEDGE|{eref}|{document_text or knowledge_docs}", evidence_hash)
        rec = build_signed_contribution_claim(
            signer,
            contribution_id=cid,
            contribution_type=ContributionType.KNOWLEDGE_INGESTED,
            amount=float(max(0, int(knowledge_docs))),
            quality_score=qf_score,
            reward_credits=reward,
            evidence_hash=ehash,
            evidence_ref=eref,
        )
        return self.submit_authenticated(rec)

    def record_refuge_provided(
        self,
        node_id: str,
        refuge_hours: float,
        resource_percent_given: float,
        *,
        signer: NodeIdentity,
        evidence_ref: str = "",
        evidence_hash: Optional[str] = None,
        contribution_id: Optional[str] = None,
    ) -> ContributionRecord:
        if signer.node_id != node_id:
            raise PermissionError("Signer identity node_id does not match contribution node_id.")
        pct = max(0.0, min(100.0, float(resource_percent_given)))
        hrs = max(0.0, float(refuge_hours))
        if hrs <= 0.0 or pct <= 0.0:
            raise ValueError("Refuge hours and resource_percent_given must be strictly positive.")
        reward = calculate_poi_reward(refuge_hours=hrs, resource_percent_given=pct)
        cid = (contribution_id or "").strip() or f"poi-{uuid.uuid4().hex[:16]}"
        eref = (evidence_ref or "").strip() or f"refuge:{cid}"
        ehash = self._derive_evidence_hash(f"{node_id}|REFUGE|{eref}|{hrs}|{pct}", evidence_hash)
        rec = build_signed_contribution_claim(
            signer,
            contribution_id=cid,
            contribution_type=ContributionType.REFUGE_PROVIDED,
            amount=hrs,
            quality_score=round(pct / 100.0, 6),
            reward_credits=reward,
            evidence_hash=ehash,
            evidence_ref=eref,
        )
        return self.submit_authenticated(rec)

    def record_training_steps(
        self,
        node_id: str,
        training_steps: int,
        *,
        signer: NodeIdentity,
        evidence_ref: str = "",
        evidence_hash: Optional[str] = None,
        contribution_id: Optional[str] = None,
        training_step_weight: float = 0.05,
    ) -> ContributionRecord:
        if signer.node_id != node_id:
            raise PermissionError("Signer identity node_id does not match contribution node_id.")
        steps = max(0, int(training_steps))
        if steps <= 0:
            raise ValueError("training_steps must be strictly positive.")
        reward = calculate_poi_reward(training_steps=steps, training_step_weight=training_step_weight)
        cid = (contribution_id or "").strip() or f"poi-{uuid.uuid4().hex[:16]}"
        eref = (evidence_ref or "").strip() or f"training:{cid}"
        ehash = self._derive_evidence_hash(f"{node_id}|TRAINING|{eref}|{steps}", evidence_hash)
        rec = build_signed_contribution_claim(
            signer,
            contribution_id=cid,
            contribution_type=ContributionType.TRAINING_STEPS,
            amount=float(steps),
            quality_score=1.0,
            reward_credits=reward,
            evidence_hash=ehash,
            evidence_ref=eref,
        )
        return self.submit_authenticated(rec)

    def get_node_summary(self, node_id: str) -> Dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT contribution_type, SUM(amount), SUM(reward_credits), COUNT(*)
                    FROM poi_contributions WHERE node_id = ? GROUP BY contribution_type
                    """,
                    (node_id,),
                ).fetchall()
            finally:
                if self.db_path != ":memory:":
                    conn.close()

        by_type: Dict[str, Dict[str, Any]] = {}
        total_reward = 0.0
        total_events = 0
        for ctype, sum_amt, sum_rew, cnt in rows:
            by_type[ctype] = {
                "total_amount": round(float(sum_amt or 0.0), 4),
                "reward_credits": round(float(sum_rew or 0.0), 6),
                "events": int(cnt or 0),
            }
            total_reward += float(sum_rew or 0.0)
            total_events += int(cnt or 0)
        return {
            "node_id": node_id,
            "accounting_unit": ACCOUNTING_UNIT,
            "total_earned_credits": round(total_reward, 6),
            "total_events": total_events,
            "by_type": by_type,
        }

    def list_all_summaries(self) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                node_rows = conn.execute("SELECT DISTINCT node_id FROM poi_contributions").fetchall()
            finally:
                if self.db_path != ":memory:":
                    conn.close()
        summaries = [self.get_node_summary(r[0]) for r in node_rows]
        summaries.sort(key=lambda s: s["total_earned_credits"], reverse=True)
        return summaries
