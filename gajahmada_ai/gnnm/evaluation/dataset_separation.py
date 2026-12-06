"""
Dataset Separation, Decontamination & Immutable Evaluation Manifest (`Phase 2`).

Ensures strict isolation between `train`, `validation`, and `test` splits using:
1. Exact normalized SHA-256 deduplication.
2. 64-bit SimHash near-duplicate clustering (Hamming distance <= 3).
3. Word 8-gram overlap decontamination across splits.
4. Immutable evaluation manifest with source, version, sample IDs, split, license,
   SHA-256, UTC timestamp, and preprocessing version.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9_]+")


def normalize_for_dedup(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip().lower())


def exact_text_sha256(text: str) -> str:
    return hashlib.sha256(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def compute_simhash64(text: str) -> int:
    tokens = _WORD_RE.findall(normalize_for_dedup(text))
    if not tokens:
        return 0
    v = [0] * 64
    for tok in tokens:
        h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "big")
        for i in range(64):
            if (h >> i) & 1:
                v[i] += 1
            else:
                v[i] -= 1
    out = 0
    for i in range(64):
        if v[i] > 0:
            out |= 1 << i
    return out


def hamming_distance64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_8gram_shingles(text: str, n: int = 8) -> Set[str]:
    words = _WORD_RE.findall(normalize_for_dedup(text))
    if len(words) < n:
        return {" ".join(words)} if len(words) >= 4 else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _record_text(rec: Dict[str, Any]) -> str:
    parts = [
        str(rec.get("text") or ""),
        str(rec.get("prompt") or ""),
        str(rec.get("question") or ""),
        str(rec.get("reference_answer") or rec.get("expected_answer") or ""),
    ]
    return " ".join(p.strip() for p in parts if p.strip())


@dataclass
class ImmutableEvaluationManifest:
    dataset_source: str
    dataset_version: str
    sample_ids: List[str]
    split_assignment: Dict[str, str]
    license: str
    sha256: str
    timestamp: str
    preprocessing_version: str
    tier: str = "holdout"
    manifest_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True, ensure_ascii=False)
        return path


def verify_split_disjointness(
    train_records: List[Dict[str, Any]],
    val_records: List[Dict[str, Any]],
    test_records: List[Dict[str, Any]],
    *,
    simhash_threshold: int = 3,
    check_8grams: bool = True,
) -> Dict[str, Any]:
    """
    Verify zero exact duplicates, near-duplicates (SimHash <= threshold), or 8-gram
    overlap between `train` and `validation`/`test`, and between `validation` and `test`.
    """
    def _index(recs: List[Dict[str, Any]]):
        hashes: Set[str] = set()
        simhashes: List[int] = []
        shingles: Set[str] = set()
        ids: Set[str] = set()
        for i, r in enumerate(recs):
            txt = _record_text(r)
            hashes.add(exact_text_sha256(txt))
            simhashes.append(compute_simhash64(txt))
            if check_8grams:
                shingles.update(compute_8gram_shingles(txt))
            sid = str(r.get("sample_id") or r.get("id") or f"idx_{i}")
            ids.add(sid)
        return hashes, simhashes, shingles, ids

    tr_h, tr_sh, tr_ng, tr_ids = _index(train_records)
    va_h, va_sh, va_ng, va_ids = _index(val_records)
    te_h, te_sh, te_ng, te_ids = _index(test_records)

    exact_tv = len(tr_h & va_h)
    exact_tt = len(tr_h & te_h)
    exact_vt = len(va_h & te_h)

    near_tv = sum(1 for s in va_sh if any(hamming_distance64(s, ts) <= simhash_threshold for ts in tr_sh))
    near_tt = sum(1 for s in te_sh if any(hamming_distance64(s, ts) <= simhash_threshold for ts in tr_sh))

    ngram_tv = len(tr_ng & va_ng) if check_8grams else 0
    ngram_tt = len(tr_ng & te_ng) if check_8grams else 0

    id_overlap = len((tr_ids & va_ids) | (tr_ids & te_ids) | (va_ids & te_ids))

    clean = (
        exact_tv == 0
        and exact_tt == 0
        and exact_vt == 0
        and near_tv == 0
        and near_tt == 0
        and ngram_tv == 0
        and ngram_tt == 0
    )
    return {
        "clean": clean,
        "exact_overlap": {"train_val": exact_tv, "train_test": exact_tt, "val_test": exact_vt},
        "near_duplicate_overlap": {"train_val": near_tv, "train_test": near_tt},
        "ngram_8_overlap": {"train_val": ngram_tv, "train_test": ngram_tt},
        "sample_id_overlap": id_overlap,
        "counts": {"train": len(train_records), "validation": len(val_records), "test": len(test_records)},
    }


def split_and_decontaminate_records(
    records: List[Dict[str, Any]],
    *,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    dataset_source: str = "gajahmada_curated",
    dataset_version: str = "1.0.0",
    license_id: str = "Apache-2.0",
    preprocessing_version: str = "2.9.0",
    simhash_threshold: int = 3,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], ImmutableEvaluationManifest]:
    """
    Deterministically cluster near-duplicates and partition records into strictly disjoint
    `train`, `validation`, and `test` splits, returning an `ImmutableEvaluationManifest`.
    """
    # 1. Exact deduplication + SimHash cluster assignment
    seen_exact: Set[str] = set()
    clusters: List[Tuple[int, List[Dict[str, Any]]]] = []
    for idx, rec in enumerate(records):
        txt = _record_text(rec)
        if not txt:
            continue
        eh = exact_text_sha256(txt)
        if eh in seen_exact:
            continue
        seen_exact.add(eh)
        r_copy = dict(rec)
        r_copy.setdefault("sample_id", f"{dataset_source}:{idx:06d}:{eh[:10]}")
        sh = compute_simhash64(txt)
        placed = False
        for rep_sh, members in clusters:
            if hamming_distance64(sh, rep_sh) <= simhash_threshold:
                members.append(r_copy)
                placed = True
                break
        if not placed:
            clusters.append((sh, [r_copy]))

    # Deterministic sort by cluster hash + seed
    clusters.sort(
        key=lambda c: hashlib.sha256(f"{seed}:{c[0]}:{c[1][0]['sample_id']}".encode("utf-8")).hexdigest()
    )

    total_clusters = len(clusters)
    n_test = max(1, int(round(total_clusters * test_ratio))) if total_clusters >= 3 else 0
    n_val = max(1, int(round(total_clusters * val_ratio))) if total_clusters >= 3 else 0
    if n_test + n_val >= total_clusters and total_clusters >= 3:
        n_test = 1
        n_val = 1

    test_recs: List[Dict[str, Any]] = []
    val_recs: List[Dict[str, Any]] = []
    train_recs: List[Dict[str, Any]] = []

    for i, (_, members) in enumerate(clusters):
        if i < n_test:
            test_recs.extend(members)
        elif i < n_test + n_val:
            val_recs.extend(members)
        else:
            train_recs.extend(members)

    # 2. Remove any residual 8-gram overlap from train against val/test
    protected_ngrams: Set[str] = set()
    for r in val_recs + test_recs:
        protected_ngrams.update(compute_8gram_shingles(_record_text(r)))
    if protected_ngrams:
        train_recs = [
            r for r in train_recs if not (compute_8gram_shingles(_record_text(r)) & protected_ngrams)
        ]

    # Build immutable manifest covering validation & test evaluation splits
    eval_records = val_recs + test_recs
    split_assignment: Dict[str, str] = {}
    for r in val_recs:
        split_assignment[str(r["sample_id"])] = "validation"
    for r in test_recs:
        split_assignment[str(r["sample_id"])] = "test"

    body = json.dumps(
        {
            "dataset_source": dataset_source,
            "dataset_version": dataset_version,
            "split_assignment": split_assignment,
            "license": license_id,
            "preprocessing_version": preprocessing_version,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    manifest_sha = hashlib.sha256(body).hexdigest()

    manifest = ImmutableEvaluationManifest(
        dataset_source=dataset_source,
        dataset_version=dataset_version,
        sample_ids=list(split_assignment.keys()),
        split_assignment=split_assignment,
        license=license_id,
        sha256=manifest_sha,
        timestamp=datetime.now(timezone.utc).isoformat(),
        preprocessing_version=preprocessing_version,
        tier="holdout",
        manifest_id=f"eval-manifest-{manifest_sha[:12]}",
    )
    return train_recs, val_recs, test_recs, manifest
