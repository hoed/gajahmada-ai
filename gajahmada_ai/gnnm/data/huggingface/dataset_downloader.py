"""
GajahMada GNNM — Selective & Resumable Streaming Dataset Downloader (`dataset_downloader.py`, Release 2.6).

Guarantees:
- True O(1) bounded-memory streaming (NEVER materializes full datasets into Python lists).
- Supports selective file download with HTTP `Range` byte-offset resume & SHA-256 verification.
- Supports record-level streaming via optional `datasets.load_dataset(..., streaming=True)`
  OR pure-Python `HuggingFaceHubClient` JSONL / `/rows` streaming fallback.
- Persists atomic `DownloadCursor` (`cursor.json`) so interrupted downloads/streams recover
  without duplicating already-written records.
- Respects Vercel Free deployment constraints (`VERCEL=1` blocks bulk dataset downloads).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from typing import Any, Callable, Dict, Iterator, List, Optional

from gajahmada_ai.gnnm.bumblecore.dataset_governance import sha256_file
from gajahmada_ai.gnnm.data.huggingface.hub_client import (
    HuggingFaceHubClient,
    validate_hf_repo_id,
    validate_hf_revision,
)


def _is_vercel_runtime() -> bool:
    return os.environ.get("VERCEL", "").strip() == "1"


def _has_hf_datasets_lib() -> bool:
    try:
        return importlib.util.find_spec("datasets") is not None
    except Exception:
        return False


@dataclass
class DownloadCursor:
    """Atomic disk-persisted cursor for interrupted download & streaming recovery."""

    repo_id: str
    revision: str
    config: str
    split: str
    records_emitted: int = 0
    byte_offset: int = 0
    status: str = "DOWNLOADING"
    output_path: Optional[str] = None
    output_sha256: Optional[str] = None
    updated_at: str = ""

    def save(self, path: str) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "DownloadCursor":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)


class SelectiveDatasetDownloader:
    """
    Selective file downloader and bounded-memory streaming record fetcher for Hugging Face datasets.
    """

    def __init__(
        self,
        hub_client: Optional[HuggingFaceHubClient] = None,
        prefer_hf_datasets_lib: bool = True,
        allow_on_vercel: bool = False,
    ):
        self.client = hub_client or HuggingFaceHubClient()
        self.prefer_hf_datasets_lib = bool(prefer_hf_datasets_lib)
        self.allow_on_vercel = bool(allow_on_vercel)

    def _check_runtime_allowed(self) -> None:
        if _is_vercel_runtime() and not self.allow_on_vercel:
            raise RuntimeError(
                "VERCEL_LARGE_DOWNLOAD_FORBIDDEN: Bulk dataset downloading and streaming processing "
                "must run on local or external worker nodes, never inside Vercel Free serverless."
            )

    def download_file_resumable(
        self,
        repo_id: str,
        filename: str,
        dest_path: str,
        revision: str = "main",
        expected_sha256: Optional[str] = None,
        chunk_size: int = 65_536,
    ) -> Dict[str, Any]:
        """
        Selectively download a single file from a Hugging Face dataset repo with
        byte-offset resume (`.part` + `.cursor.json`) and optional SHA-256 verification.
        """
        self._check_runtime_allowed()
        clean_id = validate_hf_repo_id(repo_id)
        clean_rev = validate_hf_revision(revision)

        os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
        part_path = f"{dest_path}.part"
        cursor_path = f"{dest_path}.cursor.json"

        existing_bytes = os.path.getsize(part_path) if os.path.isfile(part_path) else 0
        cursor = DownloadCursor(
            repo_id=clean_id,
            revision=clean_rev,
            config="file",
            split=filename,
            byte_offset=existing_bytes,
            status="DOWNLOADING",
            output_path=dest_path,
        )
        cursor.save(cursor_path)

        mode = "ab" if existing_bytes > 0 else "wb"
        bytes_written = existing_bytes
        try:
            with open(part_path, mode) as out:
                for chunk in self.client.stream_repo_file(
                    repo_id=clean_id,
                    filename=filename,
                    revision=clean_rev,
                    byte_offset=existing_bytes,
                    chunk_size=chunk_size,
                ):
                    out.write(chunk)
                    bytes_written += len(chunk)
                    cursor.byte_offset = bytes_written
        except Exception:
            cursor.status = "INTERRUPTED"
            cursor.save(cursor_path)
            raise

        os.replace(part_path, dest_path)
        digest = sha256_file(dest_path)
        if expected_sha256 and digest != expected_sha256:
            raise ValueError(
                f"DOWNLOAD_FILE_HASH_MISMATCH: expected {expected_sha256}, got {digest} for {filename}"
            )

        cursor.status = "COMPLETED"
        cursor.output_sha256 = digest
        cursor.save(cursor_path)

        return {
            "status": "COMPLETED",
            "repository": clean_id,
            "revision": clean_rev,
            "filename": filename,
            "dest_path": dest_path,
            "resumed_from_byte": existing_bytes,
            "total_bytes": bytes_written,
            "sha256": digest,
        }

    def stream_records(
        self,
        repo_id: str,
        config: str = "default",
        split: str = "train",
        revision: str = "main",
        columns: Optional[List[str]] = None,
        skip_records: int = 0,
        max_records: Optional[int] = None,
        jsonl_filename: Optional[str] = None,
        page_size: int = 100,
    ) -> Iterator[Dict[str, Any]]:
        """
        True bounded-memory generator yielding dataset rows one-by-one.
        Supports selective column projection (`columns`), `skip_records` recovery, and `max_records`.
        """
        self._check_runtime_allowed()
        clean_id = validate_hf_repo_id(repo_id)
        clean_rev = validate_hf_revision(revision)
        emitted = 0

        def _project(row: Dict[str, Any]) -> Dict[str, Any]:
            if not columns:
                return row
            return {k: row.get(k) for k in columns if k in row}

        # Path 1: Direct JSONL file stream inside repo when `jsonl_filename` is specified
        if jsonl_filename:
            skipped = 0
            buf = b""
            for chunk in self.client.stream_repo_file(clean_id, jsonl_filename, revision=clean_rev):
                buf += chunk
                while b"\n" in buf:
                    line_b, buf = buf.split(b"\n", 1)
                    raw = line_b.decode("utf-8", errors="replace").strip()
                    if not raw:
                        continue
                    obj = json.loads(raw)
                    if not isinstance(obj, dict):
                        continue
                    if skipped < skip_records:
                        skipped += 1
                        continue
                    yield _project(obj)
                    emitted += 1
                    if max_records is not None and emitted >= max_records:
                        return
            if buf.strip():
                obj = json.loads(buf.decode("utf-8", errors="replace").strip())
                if isinstance(obj, dict) and skipped >= skip_records:
                    if max_records is None or emitted < max_records:
                        yield _project(obj)
            return

        # Path 2: Official `datasets` library in streaming mode when installed & preferred
        if self.prefer_hf_datasets_lib and _has_hf_datasets_lib():
            ds_mod = importlib.import_module("datasets")
            ds_iter = ds_mod.load_dataset(
                clean_id,
                name=None if config in ("", "default") else config,
                split=split,
                revision=clean_rev,
                streaming=True,
                token=self.client._token,
            )
            skipped = 0
            for row in ds_iter:
                if not isinstance(row, dict):
                    continue
                if skipped < skip_records:
                    skipped += 1
                    continue
                yield _project(dict(row))
                emitted += 1
                if max_records is not None and emitted >= max_records:
                    return
            return

        # Path 3: Pure-Python paginated streaming via HF Datasets Server `/rows`
        offset = max(0, int(skip_records))
        step = max(1, min(int(page_size), 100))
        while True:
            need = step if max_records is None else min(step, max_records - emitted)
            if need <= 0:
                break
            payload = self.client.fetch_rows_page(
                repo_id=clean_id,
                config=config,
                split=split,
                offset=offset,
                length=need,
            )
            rows = payload.get("rows") if isinstance(payload, dict) else []
            if not rows:
                break
            for item in rows:
                row_obj = item.get("row") if isinstance(item, dict) and isinstance(item.get("row"), dict) else item
                if not isinstance(row_obj, dict):
                    continue
                yield _project(row_obj)
                emitted += 1
                offset += 1
                if max_records is not None and emitted >= max_records:
                    return
            if len(rows) < need:
                break

    def stream_to_jsonl_resumable(
        self,
        repo_id: str,
        output_jsonl_path: str,
        config: str = "default",
        split: str = "train",
        revision: Optional[str] = None,
        columns: Optional[List[str]] = None,
        max_records: Optional[int] = None,
        jsonl_filename: Optional[str] = None,
        checkpoint_interval: int = 100,
        resume: bool = True,
        row_hook: Optional[Callable[[int, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """
        Stream records incrementally to disk (`output_jsonl_path`) with bounded RAM and a
        persistent `DownloadCursor` (`<output_jsonl_path>.cursor.json`).
        If interrupted, re-running with `resume=True` continues from exact `records_emitted`.
        """
        self._check_runtime_allowed()
        clean_id = validate_hf_repo_id(repo_id)
        if not revision:
            info = self.client.get_dataset_info(clean_id)
            resolved_rev = str(info.get("sha") or "main")
        else:
            resolved_rev = validate_hf_revision(revision)

        os.makedirs(os.path.dirname(os.path.abspath(output_jsonl_path)), exist_ok=True)
        cursor_path = f"{output_jsonl_path}.cursor.json"

        start_records = 0
        if resume and os.path.isfile(cursor_path) and os.path.isfile(output_jsonl_path):
            prev = DownloadCursor.load(cursor_path)
            if prev.repo_id != clean_id or prev.revision != resolved_rev or prev.split != split:
                raise ValueError(
                    f"CURSOR_PROVENANCE_MISMATCH: existing cursor ({prev.repo_id}@{prev.revision}:{prev.split}) "
                    f"!= requested ({clean_id}@{resolved_rev}:{split})"
                )
            if prev.status == "COMPLETED" and (max_records is None or prev.records_emitted >= max_records):
                return {
                    "status": "COMPLETED",
                    "resumed_from_records": prev.records_emitted,
                    "records_emitted": prev.records_emitted,
                    "revision": resolved_rev,
                    "output_path": output_jsonl_path,
                    "output_sha256": prev.output_sha256 or sha256_file(output_jsonl_path),
                }
            # Count actual flushed lines on disk so truncated crash lines cannot cause drift
            actual_lines = 0
            with open(output_jsonl_path, "r", encoding="utf-8") as existing_f:
                for ln in existing_f:
                    if ln.strip():
                        actual_lines += 1
            start_records = actual_lines

        remaining = None if max_records is None else max(0, max_records - start_records)
        cursor = DownloadCursor(
            repo_id=clean_id,
            revision=resolved_rev,
            config=config,
            split=split,
            records_emitted=start_records,
            status="DOWNLOADING",
            output_path=output_jsonl_path,
        )
        cursor.save(cursor_path)

        mode = "a" if start_records > 0 else "w"
        emitted_total = start_records
        ckpt_every = max(1, int(checkpoint_interval))

        try:
            if remaining is None or remaining > 0:
                with open(output_jsonl_path, mode, encoding="utf-8") as out:
                    for row in self.stream_records(
                        repo_id=clean_id,
                        config=config,
                        split=split,
                        revision=resolved_rev,
                        columns=columns,
                        skip_records=start_records,
                        max_records=remaining,
                        jsonl_filename=jsonl_filename,
                    ):
                        if row_hook is not None:
                            row_hook(emitted_total, row)
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        emitted_total += 1
                        if emitted_total % ckpt_every == 0:
                            out.flush()
                            cursor.records_emitted = emitted_total
                            cursor.byte_offset = out.tell()
                            cursor.save(cursor_path)
                    out.flush()
        except Exception:
            cursor.records_emitted = emitted_total
            cursor.status = "INTERRUPTED"
            cursor.save(cursor_path)
            raise

        digest = sha256_file(output_jsonl_path) if os.path.isfile(output_jsonl_path) else None
        cursor.records_emitted = emitted_total
        cursor.status = "COMPLETED"
        cursor.output_sha256 = digest
        cursor.save(cursor_path)

        return {
            "status": "COMPLETED",
            "repository": clean_id,
            "revision": resolved_rev,
            "config": config,
            "split": split,
            "resumed_from_records": start_records,
            "records_emitted": emitted_total,
            "output_path": output_jsonl_path,
            "output_sha256": digest,
        }
