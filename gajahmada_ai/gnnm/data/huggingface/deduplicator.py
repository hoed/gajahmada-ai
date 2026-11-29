"""
GajahMada GNNM — Within/Cross-Dataset & Split-Leakage Deduplicator (`deduplicator.py`, Release 2.6).

Reuses `_simhash64`, `_hamming_distance`, and `_band_keys` directly from
`gajahmada_ai.gnnm.bumblecore.dataset_governance` (zero duplicate SimHash implementation)
and extends the on-disk SQLite WAL index to support:
1. Within-dataset exact SHA-256 & 64-bit SimHash near-duplicate removal.
2. Cross-dataset exact & near-duplicate detection across multiple Hugging Face datasets.
3. Train / Validation / Test split-leakage detection and source-document split pinning.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
from typing import Any, Dict, Optional

from gajahmada_ai.gnnm.bumblecore.dataset_governance import (
    _band_keys,
    _hamming_distance,
    _simhash64,
)


class SQLiteStreamingDeduplicator:
    """
    Bounded-RAM SQLite WAL deduplicator supporting within-dataset, cross-dataset,
    and cross-split leakage enforcement.
    """

    def __init__(
        self,
        db_path: str,
        near_dup_hamming_max: int = 3,
        train_ratio: float = 0.90,
        val_ratio: float = 0.05,
        test_ratio: float = 0.05,
    ):
        if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self.near_dup_hamming_max = int(near_dup_hamming_max)
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio

        self.stats: Dict[str, int] = {
            "checked": 0,
            "accepted": 0,
            "within_dataset_exact_dup": 0,
            "cross_dataset_exact_dup": 0,
            "within_dataset_near_dup": 0,
            "cross_dataset_near_dup": 0,
            "split_leakage_blocked": 0,
        }
        self._conn = sqlite3.connect(self.db_path)
        self._init_db()

    def _init_db(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS exact_hashes (
                doc_hash TEXT PRIMARY KEY,
                dataset_id TEXT NOT NULL,
                split TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS source_splits (
                source_key TEXT PRIMARY KEY,
                dataset_id TEXT NOT NULL,
                split TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS simhash_index (
                band_key TEXT NOT NULL,
                simhash_hex TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                split TEXT NOT NULL
            )
            """
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_simhash_band ON simhash_index(band_key)")
        self._conn.commit()

    def deterministic_split(self, key: str) -> str:
        hv = hashlib.sha256(key.encode("utf-8")).hexdigest()
        bucket = int(hv[:8], 16) / 0xFFFFFFFF
        if bucket < self.train_ratio:
            return "train"
        if bucket < self.train_ratio + self.val_ratio:
            return "validation"
        return "test"

    def check_and_register(
        self,
        text: str,
        dataset_id: str,
        source_doc_id: Optional[str] = None,
        requested_split: Optional[str] = None,
        auto_commit: bool = False,
    ) -> Dict[str, Any]:
        """
        Check `text` against exact SHA-256, 64-bit SimHash LSH bands, and source split pins.
        Registers unique records atomically and returns `{accepted, split, document_hash, reason}`.
        """
        self.stats["checked"] += 1
        doc_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

        # 1. Exact SHA-256 duplicate check (within & cross-dataset + split leakage check)
        row = self._conn.execute(
            "SELECT dataset_id, split FROM exact_hashes WHERE doc_hash = ?",
            (doc_hash,),
        ).fetchone()
        if row is not None:
            prev_ds, prev_split = row[0], row[1]
            if requested_split and requested_split != prev_split:
                self.stats["split_leakage_blocked"] += 1
                return {
                    "accepted": False,
                    "reason": "SPLIT_LEAKAGE_EXACT_DUPLICATE",
                    "existing_dataset_id": prev_ds,
                    "existing_split": prev_split,
                    "document_hash": doc_hash,
                }
            if prev_ds == dataset_id:
                self.stats["within_dataset_exact_dup"] += 1
                reason = "WITHIN_DATASET_EXACT_DUPLICATE"
            else:
                self.stats["cross_dataset_exact_dup"] += 1
                reason = "CROSS_DATASET_EXACT_DUPLICATE"
            return {
                "accepted": False,
                "reason": reason,
                "existing_dataset_id": prev_ds,
                "existing_split": prev_split,
                "document_hash": doc_hash,
            }

        # 2. Approximate 64-bit SimHash check across 4x16-bit LSH bands
        sh = _simhash64(text)
        bands = _band_keys(sh)
        for bk in bands:
            for prev_hex, prev_ds, prev_split in self._conn.execute(
                "SELECT simhash_hex, dataset_id, split FROM simhash_index WHERE band_key = ?",
                (bk,),
            ):
                if _hamming_distance(sh, int(prev_hex, 16)) <= self.near_dup_hamming_max:
                    if requested_split and requested_split != prev_split:
                        self.stats["split_leakage_blocked"] += 1
                        return {
                            "accepted": False,
                            "reason": "SPLIT_LEAKAGE_NEAR_DUPLICATE",
                            "existing_dataset_id": prev_ds,
                            "existing_split": prev_split,
                            "document_hash": doc_hash,
                        }
                    if prev_ds == dataset_id:
                        self.stats["within_dataset_near_dup"] += 1
                        reason = "WITHIN_DATASET_NEAR_DUPLICATE"
                    else:
                        self.stats["cross_dataset_near_dup"] += 1
                        reason = "CROSS_DATASET_NEAR_DUPLICATE"
                    return {
                        "accepted": False,
                        "reason": reason,
                        "existing_dataset_id": prev_ds,
                        "existing_split": prev_split,
                        "document_hash": doc_hash,
                    }

        # 3. Source-document split pinning to prevent chunk-level train/val/test leakage
        src_key = str(source_doc_id or doc_hash)
        src_row = self._conn.execute(
            "SELECT split FROM source_splits WHERE source_key = ?",
            (src_key,),
        ).fetchone()
        if src_row is not None:
            pinned_split = src_row[0]
            if requested_split and requested_split != pinned_split:
                self.stats["split_leakage_blocked"] += 1
                return {
                    "accepted": False,
                    "reason": "SPLIT_LEAKAGE_SOURCE_CONFLICT",
                    "existing_split": pinned_split,
                    "document_hash": doc_hash,
                }
            assigned_split = pinned_split
        else:
            assigned_split = requested_split or self.deterministic_split(src_key)
            self._conn.execute(
                "INSERT INTO source_splits VALUES (?, ?, ?)",
                (src_key, dataset_id, assigned_split),
            )

        self._conn.execute(
            "INSERT INTO exact_hashes VALUES (?, ?, ?)",
            (doc_hash, dataset_id, assigned_split),
        )
        sh_hex = f"{sh:016x}"
        self._conn.executemany(
            "INSERT INTO simhash_index VALUES (?, ?, ?, ?)",
            [(bk, sh_hex, dataset_id, assigned_split) for bk in bands],
        )
        if auto_commit:
            self._conn.commit()

        self.stats["accepted"] += 1
        return {
            "accepted": True,
            "reason": None,
            "split": assigned_split,
            "document_hash": doc_hash,
            "simhash": sh_hex,
        }

    def commit(self) -> None:
        self._conn.commit()

    def close(self) -> None:
        try:
            self._conn.commit()
        finally:
            self._conn.close()

    def __enter__(self) -> "SQLiteStreamingDeduplicator":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
