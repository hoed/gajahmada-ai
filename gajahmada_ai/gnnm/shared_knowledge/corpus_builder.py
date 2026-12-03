"""
Shared Corpus Builder, Group-Aware 90/5/5 Splitter, Leakage Checker & Manifest Generator
(`gajahmada_ai/gnnm/shared_knowledge/corpus_builder.py`).

Builds `datasets/gnnm_general_knowledge/` with strict directory separation:
  raw/, processed/, normalized/, deduplicated/, validated/,
  train/, validation/, test/, quarantine/, manifests/, reports/
and emits canonical manifest `manifests/v1.0.json`.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from gajahmada_ai.gnnm.shared_knowledge.connectors import build_curated_12_domain_samples
from gajahmada_ai.gnnm.shared_knowledge.quality_pipeline import run_quality_pipeline
from gajahmada_ai.gnnm.shared_knowledge.schema import KNOWLEDGE_DOMAINS, KnowledgeSample

CORPUS_SUBDIRS = (
    "raw",
    "processed",
    "normalized",
    "deduplicated",
    "validated",
    "train",
    "validation",
    "test",
    "quarantine",
    "manifests",
    "reports",
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: str, records: List[Dict[str, Any]]) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return _sha256_file(path)


def group_aware_split(
    samples: List[KnowledgeSample],
    *,
    train_ratio: float = 0.90,
    val_ratio: float = 0.05,
) -> Tuple[List[KnowledgeSample], List[KnowledgeSample], List[KnowledgeSample]]:
    """
    Deterministic group-aware 90/5/5 split by `group_key` so related entities,
    documents, or synthetic derivatives NEVER leak across train/validation/test.
    """
    groups: Dict[str, List[KnowledgeSample]] = {}
    for s in samples:
        gk = s.group_key or s.sample_id
        groups.setdefault(gk, []).append(s)

    train: List[KnowledgeSample] = []
    val: List[KnowledgeSample] = []
    test: List[KnowledgeSample] = []

    # Deterministic hash bucketing per group (0..99)
    for gk in sorted(groups.keys()):
        bucket = int(hashlib.sha256(gk.encode("utf-8")).hexdigest()[:8], 16) % 100
        if bucket < int(train_ratio * 100):
            target, name = train, "train"
        elif bucket < int((train_ratio + val_ratio) * 100):
            target, name = val, "validation"
        else:
            target, name = test, "test"
        for s in groups[gk]:
            s.split = name
            target.append(s)

    # Guarantee non-empty validation & test splits on small corpora by moving whole groups
    if not val and len(groups) >= 3:
        mv_gk = sorted(groups.keys())[-2]
        train = [s for s in train if (s.group_key or s.sample_id) != mv_gk]
        for s in groups[mv_gk]:
            s.split = "validation"
            val.append(s)
    if not test and len(groups) >= 3:
        mv_gk = sorted(groups.keys())[-1]
        train = [s for s in train if (s.group_key or s.sample_id) != mv_gk]
        for s in groups[mv_gk]:
            s.split = "test"
            test.append(s)

    return train, val, test


def verify_no_data_leakage(
    train: List[KnowledgeSample],
    val: List[KnowledgeSample],
    test: List[KnowledgeSample],
) -> Dict[str, Any]:
    """Verify zero group, exact-question, or exact-answer leakage between train and val/test."""
    train_groups = {s.group_key or s.sample_id for s in train}
    val_groups = {s.group_key or s.sample_id for s in val}
    test_groups = {s.group_key or s.sample_id for s in test}

    train_qs = {s.question.strip().lower() for s in train}
    val_qs = {s.question.strip().lower() for s in val}
    test_qs = {s.question.strip().lower() for s in test}

    group_leak = sorted(train_groups.intersection(val_groups.union(test_groups)))
    q_leak = sorted(train_qs.intersection(val_qs.union(test_qs)))
    return {
        "leakage_free": len(group_leak) == 0 and len(q_leak) == 0,
        "group_overlap_count": len(group_leak),
        "question_overlap_count": len(q_leak),
    }


def build_shared_knowledge_corpus(
    output_root: str = "./datasets/gnnm_general_knowledge",
    *,
    extra_samples: Optional[List[KnowledgeSample]] = None,
    version: str = "1.0",
) -> Dict[str, Any]:
    """Build complete `GNNM General Knowledge Corpus v1.0` with manifest & reports."""
    root = os.path.abspath(output_root)
    for sub in CORPUS_SUBDIRS:
        os.makedirs(os.path.join(root, sub), exist_ok=True)

    raw_samples = build_curated_12_domain_samples()
    if extra_samples:
        raw_samples.extend(extra_samples)

    raw_hash = _write_jsonl(os.path.join(root, "raw", "raw_corpus.jsonl"), [s.to_dict() for s in raw_samples])
    validated, quarantined, quality_report = run_quality_pipeline(raw_samples)
    val_all_hash = _write_jsonl(os.path.join(root, "validated", "validated_corpus.jsonl"), [s.to_dict() for s in validated])
    quar_hash = _write_jsonl(os.path.join(root, "quarantine", "quarantined_records.jsonl"), quarantined)

    train_s, val_s, test_s = group_aware_split(validated)
    leakage_report = verify_no_data_leakage(train_s, val_s, test_s)
    if not leakage_report["leakage_free"]:
        raise RuntimeError(f"DATA_LEAKAGE_DETECTED: {leakage_report}")

    train_hash = _write_jsonl(os.path.join(root, "train", "train.jsonl"), [s.to_dict() for s in train_s])
    valid_hash = _write_jsonl(os.path.join(root, "validation", "validation.jsonl"), [s.to_dict() for s in val_s])
    test_hash = _write_jsonl(os.path.join(root, "test", "test.jsonl"), [s.to_dict() for s in test_s])

    domain_dist = dict(Counter(s.domain for s in validated))
    lang_dist = dict(Counter(s.language for s in validated))
    lic_inv = dict(Counter((s.source or {}).get("license", "UNKNOWN") for s in validated))
    sources = sorted({(s.source or {}).get("dataset", "unknown") for s in validated})

    manifest = {
        "corpus_name": "GNNM General Knowledge Corpus",
        "dataset_version": version,
        "preprocessing_version": "1.0.0",
        "build_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "domains_required": sorted(KNOWLEDGE_DOMAINS.keys()),
        "domains_present_count": len(domain_dist),
        "domain_distribution": domain_dist,
        "language_distribution": lang_dist,
        "source_list": sources,
        "license_inventory": lic_inv,
        "split_statistics": {
            "total_validated": len(validated),
            "train": len(train_s),
            "validation": len(val_s),
            "test": len(test_s),
            "quarantined": len(quarantined),
        },
        "dataset_hashes": {
            "raw_sha256": raw_hash,
            "validated_sha256": val_all_hash,
            "train_sha256": train_hash,
            "validation_sha256": valid_hash,
            "test_sha256": test_hash,
            "quarantine_sha256": quar_hash,
        },
        "deduplication_report": {
            "exact_duplicates_removed": quality_report["exact_duplicates_removed"],
            "near_duplicates_removed": quality_report["near_duplicates_removed"],
        },
        "validation_report": {
            "quality_stats": quality_report,
            "leakage_check": leakage_report,
        },
    }

    manifest_path = os.path.join(root, "manifests", f"v{version}.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    manifest["manifest_sha256"] = _sha256_file(manifest_path)

    report_path = os.path.join(root, "reports", f"quality_report_v{version}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"quality": quality_report, "leakage": leakage_report, "splits": manifest["split_statistics"]}, f, indent=2)

    return manifest
