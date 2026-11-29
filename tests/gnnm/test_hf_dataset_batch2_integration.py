"""
Batch 2 Acceptance Tests — GNNM Hugging Face Hub Client, Discovery & Resumable Streaming Downloader.

Covers:
1. Repo ID / revision traversal guards & strict server-side `HF_TOKEN` non-exposure.
2. Dataset discovery across keyword, language, and all 5 GNNM categories (`DISCOVERED` status).
3. Deep dataset inspection: Dataset Card, raw license extraction (no guessing), configs, splits,
   columns, row counts, byte sizes, and immutable revision / version-change detection.
4. Selective file download with interrupted HTTP Range byte-offset recovery & SHA-256 verification.
5. True generator streaming (column projection, non-list iterator) & interrupted row-cursor recovery
   without duplicate records.
6. Vercel Free guard (`VERCEL=1` blocks bulk download/streaming).
"""
from __future__ import annotations

import hashlib
import json
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from gajahmada_ai.gnnm.data.huggingface import (
    DatasetCategory,
    HuggingFaceDatasetDiscovery,
    HuggingFaceHubClient,
    SelectiveDatasetDownloader,
)
from gajahmada_ai.gnnm.data.huggingface.hub_client import (
    validate_hf_repo_id,
    validate_hf_revision,
)


def _build_mock_hf_transport() -> tuple[httpx.MockTransport, dict]:
    """Deterministic in-memory mock of Hugging Face Hub & Datasets Server APIs."""
    state = {"last_auth": None, "range_headers": []}
    sample_rows = [
        {"id": f"doc-{i}", "text": f"Artikel pengetahuan Nusantara nomor {i}.", "extra": i}
        for i in range(12)
    ]
    raw_file_bytes = ("\n".join(json.dumps(r) for r in sample_rows) + "\n").encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        state["last_auth"] = request.headers.get("Authorization")
        parsed = urlparse(str(request.url))
        qs = parse_qs(parsed.query)
        path = parsed.path

        # 1. Search API
        if path == "/api/datasets":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "wikimedia/wikipedia",
                        "sha": "rev_abc123",
                        "tags": ["language:id", "language:en", "license:cc-by-sa-4.0"],
                        "cardData": {"license": "cc-by-sa-4.0"},
                        "downloads": 50000,
                        "likes": 420,
                        "gated": False,
                        "private": False,
                        "lastModified": "2026-11-01T00:00:00.000Z",
                    },
                    {
                        "id": "unlicensed/mystery-corpus",
                        "sha": "rev_999999",
                        "tags": ["language:id"],
                        "cardData": {},
                        "downloads": 10,
                        "likes": 0,
                    },
                ],
            )

        # 2. Dataset repo info
        if path.startswith("/api/datasets/wikimedia/wikipedia"):
            return httpx.Response(
                200,
                json={
                    "id": "wikimedia/wikipedia",
                    "sha": "commit_sha_20261129",
                    "tags": ["language:id", "language:en"],
                    "cardData": {},
                    "siblings": [
                        {"rfilename": "README.md", "size": 512},
                        {"rfilename": "data/train-00000.parquet", "size": 1048576},
                        {"rfilename": "data/sample.jsonl", "size": len(raw_file_bytes)},
                    ],
                    "gated": False,
                    "private": False,
                },
            )

        if path.startswith("/api/datasets/unlicensed/mystery-corpus"):
            return httpx.Response(
                200,
                json={
                    "id": "unlicensed/mystery-corpus",
                    "sha": "commit_unlic_01",
                    "tags": ["language:id"],
                    "cardData": {},
                    "siblings": [{"rfilename": "train.jsonl", "size": 128}],
                },
            )

        # 3. Raw Dataset Card README.md
        if path.startswith("/datasets/wikimedia/wikipedia/raw/"):
            card = "---\nlicense: cc-by-sa-4.0\nlanguage:\n  - id\n---\n# Wikipedia ID/EN\n Encyclopedic corpus."
            return httpx.Response(200, content=card.encode("utf-8"))

        if path.startswith("/datasets/unlicensed/mystery-corpus/raw/"):
            return httpx.Response(404, text="Not Found")

        # 4. Datasets Server /splits and /info
        if path == "/splits":
            ds_name = (qs.get("dataset") or [""])[0]
            if ds_name == "wikimedia/wikipedia":
                return httpx.Response(
                    200,
                    json={
                        "splits": [
                            {"dataset": ds_name, "config": "20231101.id", "split": "train"},
                            {"dataset": ds_name, "config": "20231101.id", "split": "validation"},
                        ]
                    },
                )
            return httpx.Response(200, json={"splits": []})

        if path == "/info":
            ds_name = (qs.get("dataset") or [""])[0]
            if ds_name == "wikimedia/wikipedia":
                return httpx.Response(
                    200,
                    json={
                        "dataset_info": {
                            "20231101.id": {
                                "features": {
                                    "id": {"dtype": "string"},
                                    "url": {"dtype": "string"},
                                    "title": {"dtype": "string"},
                                    "text": {"dtype": "string"},
                                },
                                "splits": {
                                    "train": {"num_examples": 650000, "num_bytes": 950000000},
                                    "validation": {"num_examples": 5000, "num_bytes": 7000000},
                                },
                            }
                        }
                    },
                )
            return httpx.Response(200, json={"dataset_info": {}})

        # 5. Paginated /rows endpoint
        if path == "/rows":
            offset = int((qs.get("offset") or ["0"])[0])
            length = int((qs.get("length") or ["100"])[0])
            sliced = sample_rows[offset : offset + length]
            return httpx.Response(
                200,
                json={"rows": [{"row_idx": offset + i, "row": r} for i, r in enumerate(sliced)]},
            )

        # 6. File download with HTTP Range support
        if path.endswith("/data/sample.jsonl"):
            rng = request.headers.get("Range")
            state["range_headers"].append(rng)
            if rng and rng.startswith("bytes="):
                start = int(rng.split("=", 1)[1].split("-", 1)[0])
                return httpx.Response(206, content=raw_file_bytes[start:])
            return httpx.Response(200, content=raw_file_bytes)

        return httpx.Response(404, text="Unhandled mock route")

    return httpx.MockTransport(handler), state


def test_hub_client_repo_validation_and_token_secrecy():
    for bad_repo in ("", "../secret", "org//repo", "org/repo/../x", "/leading"):
        with pytest.raises(ValueError, match="INVALID_HF_REPO_ID"):
            validate_hf_repo_id(bad_repo)
    with pytest.raises(ValueError, match="INVALID_HF_REVISION"):
        validate_hf_revision("../badrev")

    transport, state = _build_mock_hf_transport()
    secret = "hf_SUPER_SECRET_DO_NOT_LEAK_123456"
    client = HuggingFaceHubClient(token=secret, transport=transport)

    assert secret not in repr(client)
    assert secret not in json.dumps(client.public_status())
    assert client.has_auth_token is True

    client.search_datasets(search="wikipedia", limit=5)
    assert state["last_auth"] == f"Bearer {secret}"


def test_dataset_discovery_categories_and_deep_inspection_without_assuming_license():
    transport, _ = _build_mock_hf_transport()
    client = HuggingFaceHubClient(transport=transport)
    disc = HuggingFaceDatasetDiscovery(client)

    # All 5 required categories resolve cleanly
    for cat in (
        DatasetCategory.INDONESIAN_LANGUAGE,
        DatasetCategory.MULTILINGUAL,
        DatasetCategory.REASONING,
        DatasetCategory.PROGRAMMING,
        DatasetCategory.KNOWLEDGE,
    ):
        res = disc.search(category=cat, limit=5)
        assert res["count"] == 2
        assert all(d["status"] == "DISCOVERED" and d["requires_license_review"] is True for d in res["datasets"])

    # Deep inspection extracts card frontmatter license, splits, columns, row counts & version change
    rep = disc.inspect_dataset("wikimedia/wikipedia", previous_revision="old_commit_sha")
    assert rep["status"] == "DISCOVERED"
    assert rep["revision"] == "commit_sha_20261129"
    assert rep["version_changed"] is True
    assert rep["license_declared"] is True
    assert "cc-by-sa-4.0" in rep["raw_licenses"]
    assert rep["dataset_card"]["present"] is True
    assert "20231101.id" in rep["configurations"]
    assert set(rep["splits_available"]) == {"train", "validation"}
    assert rep["columns_by_config"]["20231101.id"]["text"] == "string"
    assert rep["total_rows_known"] == 655000
    assert "parquet" in rep["formats"] and "jsonl" in rep["formats"]

    # Same revision -> version_changed is False
    rep_same = disc.inspect_dataset("wikimedia/wikipedia", previous_revision="commit_sha_20261129")
    assert rep_same["version_changed"] is False

    # Dataset without license in tags/card MUST report license_declared=False (never assumed!)
    rep_unlic = disc.inspect_dataset("unlicensed/mystery-corpus")
    assert rep_unlic["license_declared"] is False
    assert rep_unlic["raw_licenses"] == []
    assert rep_unlic["dataset_card"]["present"] is False


def test_selective_file_download_range_resume_and_hash_check(tmp_path):
    transport, state = _build_mock_hf_transport()
    client = HuggingFaceHubClient(transport=transport)
    dl = SelectiveDatasetDownloader(client, prefer_hf_datasets_lib=False)

    dest = tmp_path / "sample.jsonl"
    part = tmp_path / "sample.jsonl.part"

    # Simulate partial interrupted download on disk (first 40 bytes already written)
    full_expected = b"".join(client.stream_repo_file("wikimedia/wikipedia", "data/sample.jsonl"))
    expected_sha = hashlib.sha256(full_expected).hexdigest()
    part.write_bytes(full_expected[:40])

    res = dl.download_file_resumable(
        repo_id="wikimedia/wikipedia",
        filename="data/sample.jsonl",
        dest_path=str(dest),
        revision="commit_sha_20261129",
        expected_sha256=expected_sha,
    )
    assert res["status"] == "COMPLETED"
    assert res["resumed_from_byte"] == 40
    assert res["sha256"] == expected_sha
    assert dest.read_bytes() == full_expected
    assert "bytes=40-" in state["range_headers"]

    # Wrong expected_sha256 MUST fail closed
    with pytest.raises(ValueError, match="DOWNLOAD_FILE_HASH_MISMATCH"):
        dl.download_file_resumable(
            repo_id="wikimedia/wikipedia",
            filename="data/sample.jsonl",
            dest_path=str(tmp_path / "bad.jsonl"),
            expected_sha256="deadbeef",
        )


def test_true_streaming_and_interrupted_cursor_recovery_without_duplicates(tmp_path):
    transport, _ = _build_mock_hf_transport()
    client = HuggingFaceHubClient(transport=transport)
    dl = SelectiveDatasetDownloader(client, prefer_hf_datasets_lib=False)

    # 1. Verify stream_records returns a true lazy iterator with column projection
    gen = dl.stream_records("wikimedia/wikipedia", config="20231101.id", split="train", columns=["id", "text"], page_size=4)
    assert not isinstance(gen, list)
    first = next(gen)
    assert set(first.keys()) == {"id", "text"}

    # 2. Simulate crash at row index 5 during stream_to_jsonl_resumable
    out_jsonl = tmp_path / "streamed.jsonl"

    def crash_at_five(idx: int, _row: dict) -> None:
        if idx == 5:
            raise ConnectionError("Simulated network drop at record 5")

    with pytest.raises(ConnectionError, match="Simulated network drop"):
        dl.stream_to_jsonl_resumable(
            repo_id="wikimedia/wikipedia",
            output_jsonl_path=str(out_jsonl),
            config="20231101.id",
            split="train",
            checkpoint_interval=2,
            row_hook=crash_at_five,
        )

    cursor_data = json.loads((tmp_path / "streamed.jsonl.cursor.json").read_text(encoding="utf-8"))
    assert cursor_data["status"] == "INTERRUPTED"
    assert cursor_data["records_emitted"] == 5

    # 3. Resume from cursor -> must emit remaining 7 rows cleanly (total 12 unique rows, zero duplicates)
    recovered = dl.stream_to_jsonl_resumable(
        repo_id="wikimedia/wikipedia",
        output_jsonl_path=str(out_jsonl),
        config="20231101.id",
        split="train",
        checkpoint_interval=2,
        resume=True,
    )
    assert recovered["status"] == "COMPLETED"
    assert recovered["resumed_from_records"] == 5
    assert recovered["records_emitted"] == 12

    lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["id"] for r in lines] == [f"doc-{i}" for i in range(12)]


def test_vercel_runtime_blocks_bulk_dataset_download(monkeypatch, tmp_path):
    monkeypatch.setenv("VERCEL", "1")
    transport, _ = _build_mock_hf_transport()
    dl = SelectiveDatasetDownloader(HuggingFaceHubClient(transport=transport), prefer_hf_datasets_lib=False)

    with pytest.raises(RuntimeError, match="VERCEL_LARGE_DOWNLOAD_FORBIDDEN"):
        dl.stream_to_jsonl_resumable("wikimedia/wikipedia", str(tmp_path / "x.jsonl"))
