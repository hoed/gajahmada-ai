#!/usr/bin/env python3
"""Register pinned curated dataset slices as unapproved BumbleCore candidates."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import sys
from typing import Any, Dict, Tuple

import httpx

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from gajahmada_ai.gnnm.curated_sources import CURATED_TOPIC_SOURCES, license_slug
from gajahmada_ai.gnnm.governance import DatasetGovernanceRegistry, DatasetSourceRecord

DATA_FILE = "data/chunks_train.jsonl"
LICENSE_URLS = {
    "BSD-2-Clause": "https://opensource.org/license/bsd-2-clause/",
    "BSD-3-Clause": "https://opensource.org/license/bsd-3-clause/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-SA-4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "MIT": "https://opensource.org/license/mit/",
}


def _row_fingerprints(source: Dict[str, object]) -> Dict[str, Tuple[str, int, int]]:
    repo_id = str(source["repo_id"])
    revision = str(source["revision"])
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{DATA_FILE}"
    fingerprints: Dict[str, Tuple[Any, int, int]] = {}

    def consume(raw_line: bytes) -> None:
        if not raw_line.strip():
            return
        row = json.loads(raw_line)
        license_value = str(row.get("license") or "").strip()
        if not license_value:
            raise ValueError(f"{repo_id}@{revision} has a row without a license label.")
        if license_value not in fingerprints:
            fingerprints[license_value] = (hashlib.sha256(), 0, 0)
        digest, count, size = fingerprints[license_value]
        digest.update(raw_line)
        fingerprints[license_value] = (digest, count + 1, size + len(raw_line))

    pending = bytearray()
    with httpx.stream(
        "GET",
        url,
        timeout=httpx.Timeout(30.0, read=120.0),
        follow_redirects=True,
    ) as response:
        response.raise_for_status()
        for chunk in response.iter_bytes(chunk_size=65536):
            pending.extend(chunk)
            while True:
                newline_index = pending.find(b"\n")
                if newline_index < 0:
                    break
                consume(bytes(pending[: newline_index + 1]))
                del pending[: newline_index + 1]
    if pending:
        consume(bytes(pending))

    return {
        license_value: (digest.hexdigest(), count, size)
        for license_value, (digest, count, size) in fingerprints.items()
    }


def _candidate_records():
    for source in CURATED_TOPIC_SOURCES:
        repo_id = str(source["repo_id"])
        revision = str(source["revision"])
        fingerprints = _row_fingerprints(source)
        for license_value, expected_count, expected_license in source["license_groups"]:
            stats = fingerprints.get(license_value)
            if stats is None or stats[1] != expected_count:
                actual_count = stats[1] if stats else 0
                raise ValueError(
                    f"Pinned data mismatch for {repo_id} license slice {license_value!r}: "
                    f"expected {expected_count} rows, found {actual_count}."
                )
            dataset_id = f"{repo_id}#license={license_slug(license_value)}"
            source_url = (
                f"https://huggingface.co/datasets/{repo_id}/blob/{revision}/{DATA_FILE}"
            )
            license_identifier = expected_license or license_value
            yield DatasetSourceRecord(
                dataset_id=dataset_id,
                dataset_name=f"{repo_id} ({license_value})",
                source_url=source_url,
                publisher_owner=f"Hoedhud; upstream contributors for {repo_id}",
                version=revision,
                download_timestamp=datetime.now(timezone.utc).isoformat(),
                license_identifier=license_identifier,
                license_url=LICENSE_URLS.get(
                    license_identifier,
                    f"https://huggingface.co/datasets/{repo_id}",
                ),
                copyright_info="Per-source attribution; upstream copyright verification pending.",
                terms_of_use=f"Pending source-level review of row label: {license_value}.",
                attribution_requirements=f"Review attribution terms for row label: {license_value}.",
                commercial_use_permission="UNKNOWN",
                redistribution_permission="UNKNOWN",
                derivative_work_permission="UNKNOWN",
                data_processing_method=(
                    f"Exact license-field filter {license_value!r}; raw JSONL row fingerprint; "
                    "training applies the BumbleCore text normalizer."
                ),
                language=str(source["language"]),
                domain_category=str(source["category"]),
                dataset_hash=stats[0],
                dataset_size_bytes=stats[2],
                record_count=stats[1],
                approval_status="UNKNOWN",
                technical_status="TECHNICAL_UNVERIFIED",
            )


def _same_candidate_metadata(existing: Dict[str, object], candidate: DatasetSourceRecord) -> bool:
    return all(
        existing.get(field) == getattr(candidate, field)
        for field in (
            "source_url",
            "version",
            "license_identifier",
            "dataset_hash",
            "dataset_size_bytes",
            "record_count",
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fingerprint the pinned sources and print candidate metadata without writing to the registry.",
    )
    args = parser.parse_args()

    candidates = list(_candidate_records())
    if args.dry_run:
        for record in candidates:
            print(
                f"{record.dataset_id}: revision={record.version} rows={record.record_count} "
                f"bytes={record.dataset_size_bytes} sha256={record.dataset_hash} "
                "approval=UNKNOWN technical=TECHNICAL_UNVERIFIED"
            )
        return 0

    registry = DatasetGovernanceRegistry(require_postgres=True)
    for record in candidates:
        existing = registry.get_source(record.dataset_id)
        if existing is not None:
            if not _same_candidate_metadata(existing, record):
                raise ValueError(
                    f"Registry source {record.dataset_id!r} differs from its pinned candidate. "
                    "Resolve this as a new reviewed dataset version; this command will not overwrite it."
                )
            print(f"Already registered: {record.dataset_id}")
            continue
        registry.register_source(record, actor="curated_candidate_import")
        print(f"Registered unapproved candidate: {record.dataset_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
