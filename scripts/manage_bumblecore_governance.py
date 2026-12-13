#!/usr/bin/env python3
"""
GajahMada BumbleCore 300M — Dataset Governance Registry CLI.

Manages the canonical Supabase PostgreSQL governance registry for BumbleCore
training streams without fabricating licenses, fingerprints, or approvals:
  1. `status`            Show per-stream registry and training-eligibility status.
  2. `register-baseline` Inspect upstream HF/HTTP metadata for baseline streams and
                         register them as UNKNOWN / TECHNICAL_UNVERIFIED.
  3. `set-license`       Update verified license metadata for a registered source
                         (resets approval/technical status so validation must re-run).
  4. `validate`          Run automated Steps 1-9 (`run_approval_pipeline`).
  5. `approve`           Record explicit Step 10 human approval/rejection and Step 11
                         dataset manifest generation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import httpx

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from gajahmada_ai.gnnm.curated_sources import CURATED_TOPIC_SOURCES
from gajahmada_ai.gnnm.data.huggingface.hub_client import HuggingFaceHubClient
from gajahmada_ai.gnnm.data.huggingface.license_validator import DatasetLicenseValidator
from gajahmada_ai.gnnm.governance import (
    ATTRIBUTION_OR_SHAREALIKE_TRAINING,
    DatasetGovernanceError,
    DatasetGovernanceRegistry,
    DatasetSourceRecord,
    PERMISSIVE_COMMERCIAL_LICENSES,
    filter_approved_stream_keys,
)
from scripts.train_bumblecore_300m_local import DATASET_STREAMS, summarize_training_mix

CURATED_REPO_IDS = {str(src["repo_id"]) for src in CURATED_TOPIC_SOURCES}

LICENSE_URLS: Dict[str, str] = {
    "MIT": "https://opensource.org/license/mit/",
    "Apache-2.0": "https://www.apache.org/licenses/LICENSE-2.0",
    "BSD-2-Clause": "https://opensource.org/license/bsd-2-clause/",
    "BSD-3-Clause": "https://opensource.org/license/bsd-3-clause/",
    "ISC": "https://opensource.org/license/isc-license-txt/",
    "0BSD": "https://opensource.org/license/0bsd/",
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "Unlicense": "https://unlicense.org/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-3.0": "https://creativecommons.org/licenses/by/3.0/",
    "CC-BY-SA-4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
    "CC-BY-SA-3.0": "https://creativecommons.org/licenses/by-sa/3.0/",
    "ODbL-1.0": "https://opendatacommons.org/licenses/odbl/1-0/",
    "ODC-By-1.0": "https://opendatacommons.org/licenses/by/1-0/",
}


def _open_registry(db_path: Optional[str]) -> DatasetGovernanceRegistry:
    if db_path:
        return DatasetGovernanceRegistry(db_path=db_path, require_postgres=False)
    return DatasetGovernanceRegistry(require_postgres=True)


def _resolve_target_dataset_ids(
    streams: Sequence[str],
    dataset_ids: Sequence[str],
) -> List[str]:
    resolved: List[str] = []
    for key in streams:
        if key not in DATASET_STREAMS:
            raise SystemExit(f"Unknown stream key: {key!r}")
        resolved.append(str(DATASET_STREAMS[key]["dataset_id"]))
    for ds_id in dataset_ids:
        clean = ds_id.strip()
        if clean:
            resolved.append(clean)
    return list(dict.fromkeys(resolved))


def _baseline_groups(selected_streams: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    wanted = set(selected_streams) if selected_streams else None
    if wanted:
        unknown = sorted(wanted - set(DATASET_STREAMS))
        if unknown:
            raise SystemExit(f"Unknown stream key(s): {', '.join(unknown)}")

    grouped: Dict[str, Dict[str, Any]] = {}
    for key, meta in DATASET_STREAMS.items():
        if meta.get("hf_repo_id") in CURATED_REPO_IDS:
            continue
        if wanted is not None and key not in wanted:
            continue
        dataset_id = str(meta["dataset_id"])
        entry = grouped.setdefault(
            dataset_id,
            {
                "dataset_id": dataset_id,
                "streams": [],
                "categories": [],
                "configs": [],
            },
        )
        entry["streams"].append(key)
        entry["categories"].append(str(meta["category"]))
        if meta.get("config"):
            entry["configs"].append(str(meta["config"]))
    return list(grouped.values())


def _extract_raw_hf_licenses(info: Dict[str, Any]) -> List[str]:
    raw: List[str] = []
    card_data = info.get("cardData") or {}
    if isinstance(card_data, dict):
        lic = card_data.get("license")
        if isinstance(lic, str) and lic.strip():
            raw.append(lic.strip())
        elif isinstance(lic, list):
            raw.extend(str(item).strip() for item in lic if str(item).strip())
    if not raw:
        for tag in info.get("tags") or []:
            tag_str = str(tag).strip()
            if tag_str.startswith("license:"):
                val = tag_str.split(":", 1)[1].strip()
                if val:
                    raw.append(val)
    return list(dict.fromkeys(raw))


def _normalize_license_for_governance(raw_licenses: Sequence[str]) -> Tuple[str, str]:
    if not raw_licenses:
        return "UNKNOWN", "No license tag declared in upstream repository metadata."
    classification = DatasetLicenseValidator.classify_license(list(raw_licenses))
    norm = str(classification.get("normalized_license") or "UNSPECIFIED")
    if norm == "UNSPECIFIED":
        return "UNKNOWN", f"Upstream license tags require manual verification: {', '.join(raw_licenses)}"
    return norm, f"Declared upstream license metadata: {', '.join(raw_licenses)}"


def _fetch_hf_datasets_server_sample_and_size(dataset_id: str, config: Optional[str] = None) -> Tuple[int, List[str]]:
    """Fallback via Hugging Face datasets-server over httpx when `datasets` pip package is absent in operator shell."""
    num_rows = 0
    sample_hashes: List[str] = []
    headers: Dict[str, str] = {}
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    with httpx.Client(timeout=20.0, follow_redirects=True, headers=headers) as client:
        try:
            r_sz = client.get("https://datasets-server.huggingface.co/size", params={"dataset": dataset_id})
            if r_sz.status_code == 200:
                sz_obj = (r_sz.json().get("size") or {}).get("dataset") or {}
                num_rows = int(sz_obj.get("num_rows") or 0)
        except Exception:
            pass
        params: Dict[str, str] = {"dataset": dataset_id}
        if config:
            params["config"] = config
        try:
            r_rows = client.get("https://datasets-server.huggingface.co/first-rows", params=params)
            if r_rows.status_code != 200 and config:
                r_rows = client.get("https://datasets-server.huggingface.co/first-rows", params={"dataset": dataset_id})
            if r_rows.status_code == 200:
                rows = r_rows.json().get("rows") or []
                for item in rows[:1]:
                    row_obj = item.get("row") if isinstance(item, dict) else item
                    if row_obj:
                        raw = json.dumps(row_obj, sort_keys=True, ensure_ascii=False)
                        sample_hashes.append(hashlib.sha256(raw.encode("utf-8")).hexdigest())
        except Exception:
            pass
    return num_rows, sample_hashes


def _probe_stream_sample(stream_keys: Sequence[str], probe_docs: int) -> Tuple[int, List[str]]:
    if probe_docs <= 0:
        return 0, []
    sample_hashes: List[str] = []
    for key in stream_keys:
        meta = DATASET_STREAMS[key]
        factory = meta["factory"]
        try:
            iterator = iter(factory())
            for _ in range(probe_docs):
                try:
                    doc = next(iterator)
                except StopIteration:
                    break
                if doc:
                    sample_hashes.append(hashlib.sha256(str(doc).encode("utf-8")).hexdigest())
        except ImportError:
            ds_id = str(meta.get("dataset_id") or "")
            if ds_id and not ds_id.startswith(("http://", "https://")):
                _, fallback_hashes = _fetch_hf_datasets_server_sample_and_size(ds_id, meta.get("config"))
                sample_hashes.extend(fallback_hashes[:probe_docs])
            else:
                raise
    return len(sample_hashes), sample_hashes


def _fetch_http_metadata(url: str) -> Tuple[str, int, str]:
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.head(url)
        resp.raise_for_status()
        etag = (resp.headers.get("etag") or "").strip('"')
        last_mod = (resp.headers.get("last-modified") or "").strip()
        content_len = int(resp.headers.get("content-length") or 0)
    version = etag or last_mod or "http-unversioned"
    fingerprint = hashlib.sha256(
        json.dumps({"url": url, "etag": etag, "last_modified": last_mod, "size": content_len}, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return version, content_len, fingerprint


def _build_baseline_record(
    group: Dict[str, Any],
    *,
    hub_client: HuggingFaceHubClient,
    probe_docs: int,
) -> DatasetSourceRecord:
    dataset_id = str(group["dataset_id"])
    stream_keys = list(group["streams"])
    categories = sorted(set(group["categories"]))
    configs = list(dict.fromkeys(group["configs"]))
    now = datetime.now(timezone.utc).isoformat()

    probed_count = 0
    sample_hashes: List[str] = []
    if probe_docs > 0:
        probed_count, sample_hashes = _probe_stream_sample(stream_keys, probe_docs)

    if dataset_id.startswith(("http://", "https://")):
        version, total_bytes, meta_hash = _fetch_http_metadata(dataset_id)
        source_url = dataset_id
        publisher = "statmt.org" if "statmt.org" in dataset_id else "external-http"
        license_id = "UNKNOWN"
        license_note = "External HTTP archive requires manual license verification."
        dataset_hash = hashlib.sha256(
            json.dumps({"meta_hash": meta_hash, "sample_hashes": sample_hashes}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        record_count = probed_count
    else:
        info = hub_client.get_dataset_info(dataset_id)
        version = str(info.get("sha") or "main")
        source_url = f"https://huggingface.co/datasets/{dataset_id}"
        publisher = str(info.get("author") or (dataset_id.split("/", 1)[0] if "/" in dataset_id else "huggingface"))
        raw_licenses = _extract_raw_hf_licenses(info)
        license_id, license_note = _normalize_license_for_governance(raw_licenses)

        siblings = [
            {"rfilename": s.get("rfilename"), "size": int(s.get("size") or 0)}
            for s in (info.get("siblings") or [])
            if isinstance(s, dict)
        ]
        total_bytes = sum(item["size"] for item in siblings)

        card_data = info.get("cardData") or {}
        ds_info_rows = 0
        if isinstance(card_data, dict):
            ds_info = card_data.get("dataset_info")
            entries = ds_info if isinstance(ds_info, list) else ([ds_info] if isinstance(ds_info, dict) else [])
            for entry in entries:
                if isinstance(entry, dict):
                    for split in entry.get("splits") or []:
                        if isinstance(split, dict):
                            ds_info_rows += int(split.get("num_examples") or 0)
        record_count = ds_info_rows if ds_info_rows > 0 else probed_count
        if record_count <= 0 and probe_docs > 0:
            srv_rows, srv_hashes = _fetch_hf_datasets_server_sample_and_size(
                dataset_id,
                configs[0] if configs else None,
            )
            if srv_rows > 0:
                record_count = srv_rows
            elif srv_hashes:
                record_count = len(srv_hashes)
            if not sample_hashes and srv_hashes:
                sample_hashes = srv_hashes
        dataset_hash = hashlib.sha256(
            json.dumps(
                {
                    "dataset_id": dataset_id,
                    "revision": version,
                    "configs": configs,
                    "siblings": siblings,
                    "sample_hashes": sample_hashes,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

    if license_id in PERMISSIVE_COMMERCIAL_LICENSES:
        license_url = LICENSE_URLS.get(license_id, source_url)
        attribution = f"Upstream {license_id} notice; source: {source_url}"
    elif license_id in ATTRIBUTION_OR_SHAREALIKE_TRAINING:
        license_url = LICENSE_URLS.get(license_id, source_url)
        attribution = f"Attribution/share-alike per {license_id}; source: {source_url}"
    else:
        license_url = source_url
        attribution = license_note

    languages = []
    for k in stream_keys:
        if k.endswith("_id") or k in ("id_newspapers", "tourism_id"):
            languages.append("id")
        elif k.endswith("_jv"):
            languages.append("jv")
        elif k.endswith("_su"):
            languages.append("su")
        else:
            languages.append("en")
    lang_str = ",".join(sorted(set(languages)))

    return DatasetSourceRecord(
        dataset_id=dataset_id,
        dataset_name=f"{', '.join(stream_keys)} ({dataset_id})",
        source_url=source_url,
        publisher_owner=publisher,
        version=version,
        download_timestamp=now,
        license_identifier=license_id,
        license_url=license_url,
        copyright_info=f"Upstream contributors for {dataset_id}; verify specific terms prior to approval.",
        terms_of_use=license_note,
        attribution_requirements=attribution,
        commercial_use_permission="UNKNOWN",
        redistribution_permission="UNKNOWN",
        derivative_work_permission="UNKNOWN",
        data_processing_method=(
            f"Streaming text extraction + BumbleCore normalization for streams [{', '.join(stream_keys)}]; "
            f"probed_docs={probed_count}."
        ),
        language=lang_str,
        domain_category=",".join(categories),
        dataset_hash=dataset_hash,
        dataset_size_bytes=total_bytes,
        record_count=record_count,
        approval_status="UNKNOWN",
        technical_status="TECHNICAL_UNVERIFIED",
    )


def cmd_status(args: argparse.Namespace) -> int:
    registry = _open_registry(args.db_path)
    sources = {src["dataset_id"]: src for src in registry.list_sources()}
    stream_dataset_ids = {
        key: str(meta["dataset_id"])
        for key, meta in DATASET_STREAMS.items()
    }

    blocked_reasons: Dict[str, str] = {}
    unique_ids = list(dict.fromkeys(stream_dataset_ids.values()))
    try:
        eligible_res = registry.assert_training_eligible(unique_ids, actor="governance_cli_status")
        eligible_ids = set(eligible_res["dataset_ids"])
    except DatasetGovernanceError as exc:
        if exc.code != "TRAINING_ELIGIBILITY_FAILED":
            raise
        blocked_reasons = dict(exc.details.get("blocked") or {})
        eligible_ids = set(exc.details.get("eligible_dataset_ids") or [])

    eligible_streams = [
        key for key in DATASET_STREAMS if stream_dataset_ids[key] in eligible_ids
    ]

    print(f"{'STREAM':<44} {'TECH':<20} {'APPROVAL':<24} {'LICENSE':<16} {'REASON'}")
    print("-" * 130)
    for key, meta in DATASET_STREAMS.items():
        ds_id = str(meta["dataset_id"])
        src = sources.get(ds_id)
        if src is None:
            print(f"{key:<44} {'-':<20} {'UNREGISTERED':<24} {'-':<16} UNREGISTERED_DATASET")
            continue
        reason = "ELIGIBLE" if ds_id in eligible_ids else blocked_reasons.get(ds_id, "BLOCKED")
        print(
            f"{key:<44} {src['technical_status']:<20} {src['approval_status']:<24} "
            f"{str(src['license_identifier'])[:15]:<16} {reason}"
        )

    print("-" * 130)
    print(f"Eligible streams: {len(eligible_streams)}/{len(DATASET_STREAMS)}")
    if eligible_streams:
        mix = summarize_training_mix(eligible_streams)
        shares = {k: round(v, 4) for k, v in mix["category_shares"].items()}
        print(f"Effective category shares: {shares}")
    else:
        print("Training ready: NO (register sources, validate technically, and record human approval).")
    return 0


def cmd_register_baseline(args: argparse.Namespace) -> int:
    groups = _baseline_groups(args.stream)
    hub_client = HuggingFaceHubClient()
    probe_docs = 0 if args.skip_stream_probe else int(args.probe_docs)

    registry = None if args.dry_run else _open_registry(args.db_path)
    failures: List[str] = []

    for group in groups:
        ds_id = str(group["dataset_id"])
        try:
            record = _build_baseline_record(group, hub_client=hub_client, probe_docs=probe_docs)
        except Exception as exc:
            failures.append(f"{ds_id}: {type(exc).__name__}: {exc}")
            print(f"[ERROR] {ds_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue

        if args.dry_run:
            print(
                f"[DRY-RUN] {record.dataset_id} streams={group['streams']} version={record.version[:12]} "
                f"license={record.license_identifier} bytes={record.dataset_size_bytes} "
                f"records={record.record_count} approval=UNKNOWN technical=TECHNICAL_UNVERIFIED"
            )
            continue

        assert registry is not None
        existing = registry.get_source(record.dataset_id)
        if existing is not None and not args.update_existing:
            print(f"[SKIP] Already registered: {record.dataset_id} (use --update-existing to refresh metadata)")
            continue
        registry.register_source(record, actor=args.actor)
        print(
            f"[REGISTERED] {record.dataset_id} (license={record.license_identifier}, "
            f"records={record.record_count}, approval=UNKNOWN, technical=TECHNICAL_UNVERIFIED)"
        )

    if failures:
        print(f"Completed with {len(failures)} inspection error(s).", file=sys.stderr)
        return 1
    return 0


def cmd_set_license(args: argparse.Namespace) -> int:
    if not args.actor.strip():
        raise SystemExit("--actor must not be empty.")
    target_ids = _resolve_target_dataset_ids(args.stream or [], args.dataset_id or [])
    if len(target_ids) != 1:
        raise SystemExit("set-license requires exactly one --stream or --dataset-id target.")
    ds_id = target_ids[0]

    registry = _open_registry(args.db_path)
    src = registry.get_source(ds_id)
    if src is None:
        raise SystemExit(f"Dataset '{ds_id}' is not registered yet.")

    license_id = args.license.strip()
    license_url = (args.license_url or LICENSE_URLS.get(license_id) or src["license_url"]).strip()
    updated = DatasetSourceRecord(
        dataset_id=src["dataset_id"],
        dataset_name=src["dataset_name"],
        source_url=src["source_url"],
        publisher_owner=src["publisher_owner"],
        version=src["version"],
        download_timestamp=src["download_timestamp"],
        license_identifier=license_id,
        license_url=license_url,
        copyright_info=src["copyright_info"],
        terms_of_use=args.notes or src["terms_of_use"],
        attribution_requirements=src["attribution_requirements"],
        commercial_use_permission=args.commercial_permission or src["commercial_use_permission"],
        redistribution_permission=args.redistribution_permission or src["redistribution_permission"],
        derivative_work_permission=args.derivative_permission or src["derivative_work_permission"],
        data_processing_method=src["data_processing_method"],
        language=src["language"],
        domain_category=src["domain_category"],
        dataset_hash=src["dataset_hash"],
        dataset_size_bytes=int(src["dataset_size_bytes"]),
        record_count=int(src["record_count"]),
        approval_status="UNKNOWN",
        technical_status="TECHNICAL_UNVERIFIED",
        reviewer="",
        review_timestamp="",
        manifest_version=int(src["manifest_version"]),
    )
    registry.register_source(updated, actor=args.actor.strip())
    print(
        f"[UPDATED_LICENSE] {ds_id}: license={license_id} license_url={license_url} "
        "(status reset to UNKNOWN / TECHNICAL_UNVERIFIED; run `validate` and `approve` next)."
    )
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    registry = _open_registry(args.db_path)
    if args.all_registered:
        target_ids = [src["dataset_id"] for src in registry.list_sources()]
    else:
        target_ids = _resolve_target_dataset_ids(args.stream or [], args.dataset_id or [])
    if not target_ids:
        raise SystemExit("Provide --stream, --dataset-id, or --all-registered.")

    for ds_id in target_ids:
        res = registry.run_approval_pipeline(
            ds_id,
            privacy_reviewed=not args.privacy_failed,
            quality_passed=not args.quality_failed,
            duplicates_checked=not args.duplicates_failed,
            actor=args.actor,
        )
        print(
            f"[VALIDATED] {ds_id}: technical={res['technical_status']} "
            f"approval={res['approval_status']} human_approval_required={res['human_approval_required']}"
        )
    return 0


def cmd_approve(args: argparse.Namespace) -> int:
    if not args.reviewer.strip():
        raise SystemExit("--reviewer must not be empty.")
    target_ids = _resolve_target_dataset_ids(args.stream or [], args.dataset_id or [])
    if not target_ids:
        raise SystemExit("Provide at least one --stream or --dataset-id to review.")

    registry = _open_registry(args.db_path)
    for ds_id in target_ids:
        decision = registry.human_approve(
            ds_id,
            reviewer=args.reviewer.strip(),
            target_status=args.status,
            notes=args.notes.strip(),
        )
        if args.status in ("APPROVED_FOR_TRAINING", "APPROVED_FOR_COMMERCIAL_USE"):
            manifest = registry.generate_dataset_manifest(ds_id, actor=args.reviewer.strip())
            print(
                f"[APPROVED] {ds_id}: status={decision['approval_status']} "
                f"reviewer={decision['reviewer']} manifest_v{manifest['manifest_version']}="
                f"{manifest['integrity']['manifest_sha256'][:12]}"
            )
        else:
            print(
                f"[DECISION] {ds_id}: status={decision['approval_status']} reviewer={decision['reviewer']}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db-path",
        default=None,
        help="Optional local SQLite path for isolated testing. Defaults to PostgreSQL via GAJAHMADA_REGISTRY_DATABASE_URL.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show registry and eligibility status for all BumbleCore streams.")
    p_status.set_defaults(func=cmd_status)

    p_reg = sub.add_parser(
        "register-baseline",
        help="Fetch upstream metadata and register baseline streams as UNKNOWN / TECHNICAL_UNVERIFIED.",
    )
    p_reg.add_argument("--stream", action="append", help="Specific stream key to register (repeatable).")
    p_reg.add_argument("--probe-docs", type=int, default=1, help="Number of documents to sample-probe per stream (default: 1).")
    p_reg.add_argument("--skip-stream-probe", action="store_true", help="Skip live stream sampling; inspect repository metadata only.")
    p_reg.add_argument("--update-existing", action="store_true", help="Refresh metadata for already-registered baseline sources.")
    p_reg.add_argument("--actor", default="baseline_metadata_import", help="Audit log actor name.")
    p_reg.add_argument("--dry-run", action="store_true", help="Inspect upstream metadata without writing to the registry.")
    p_reg.set_defaults(func=cmd_register_baseline)

    p_lic = sub.add_parser("set-license", help="Update verified license metadata for one registered source.")
    p_lic.add_argument("--stream", action="append", help="Stream key resolving to dataset_id.")
    p_lic.add_argument("--dataset-id", action="append", help="Canonical dataset_id.")
    p_lic.add_argument("--license", required=True, help="Verified SPDX or canonical license identifier.")
    p_lic.add_argument("--license-url", default=None, help="Canonical license URL.")
    p_lic.add_argument("--commercial-permission", choices=("ALLOWED", "PROHIBITED", "REQUIRES_REVIEW", "UNKNOWN"), default=None)
    p_lic.add_argument("--redistribution-permission", choices=("ALLOWED", "PROHIBITED", "REQUIRES_REVIEW", "UNKNOWN"), default=None)
    p_lic.add_argument("--derivative-permission", choices=("ALLOWED", "PROHIBITED", "REQUIRES_REVIEW", "UNKNOWN"), default=None)
    p_lic.add_argument("--notes", default="", help="Verification notes.")
    p_lic.add_argument("--actor", required=True, help="Operator identity recorded in audit log.")
    p_lic.set_defaults(func=cmd_set_license)

    p_val = sub.add_parser("validate", help="Run automated Steps 1-9 of the approval pipeline.")
    p_val.add_argument("--stream", action="append", help="Stream key to validate (repeatable).")
    p_val.add_argument("--dataset-id", action="append", help="Dataset ID to validate (repeatable).")
    p_val.add_argument("--all-registered", action="store_true", help="Validate all currently registered sources.")
    p_val.add_argument("--privacy-failed", action="store_true")
    p_val.add_argument("--quality-failed", action="store_true")
    p_val.add_argument("--duplicates-failed", action="store_true")
    p_val.add_argument("--actor", default="governance_pipeline")
    p_val.set_defaults(func=cmd_validate)

    p_app = sub.add_parser("approve", help="Record explicit Step 10 human approval/rejection and Step 11 manifest.")
    p_app.add_argument("--stream", action="append", help="Stream key to approve/reject (repeatable).")
    p_app.add_argument("--dataset-id", action="append", help="Dataset ID to approve/reject (repeatable).")
    p_app.add_argument("--reviewer", required=True, help="Human reviewer identity.")
    p_app.add_argument(
        "--status",
        required=True,
        choices=("APPROVED_FOR_TRAINING", "APPROVED_FOR_COMMERCIAL_USE", "LICENSE_REJECTED"),
    )
    p_app.add_argument("--notes", required=True, help="Human review rationale.")
    p_app.set_defaults(func=cmd_approve)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
