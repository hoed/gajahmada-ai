"""
GajahMada GNNM — Hugging Face Hub Client (`hub_client.py`, Release 2.6).

Lightweight, Vercel-compatible client over `httpx` (with optional local `huggingface_hub`
interop) for querying public Hugging Face dataset metadata, cards, revisions, splits,
column schemas, and chunked byte-range file streams.

Security guarantees:
- Reads `HF_TOKEN` strictly from server environment (`os.environ`) or explicit server arg.
- NEVER exposes raw `HF_TOKEN` in `repr()`, `to_dict()`, exceptions, or frontend payloads.
- Validates `repo_id` format against path traversal and pins requests to official HF endpoints.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Iterator, List, Optional
from urllib.parse import quote

import httpx

HF_HUB_BASE_URL = "https://huggingface.co"
HF_DATASETS_SERVER_URL = "https://datasets-server.huggingface.co"

# Valid Hugging Face dataset repo_id: either `owner/name` or top-level canonical `name`
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$")
_REVISION_RE = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")


def validate_hf_repo_id(repo_id: str) -> str:
    """Validate Hugging Face dataset repository identifier and reject traversal/injection."""
    clean = (repo_id or "").strip()
    if not clean or ".." in clean or "\\" in clean or "\x00" in clean or not _REPO_ID_RE.match(clean):
        raise ValueError(f"INVALID_HF_REPO_ID: '{repo_id}'")
    return clean


def validate_hf_revision(revision: str) -> str:
    clean = (revision or "main").strip()
    if not clean or ".." in clean or "\x00" in clean or clean.startswith("/") or not _REVISION_RE.match(clean):
        raise ValueError(f"INVALID_HF_REVISION: '{revision}'")
    return clean


class HuggingFaceHubClient:
    """
    Safe, pure-Python `httpx` client for Hugging Face Hub & Datasets Viewer APIs.
    Accepts an optional custom `httpx.BaseTransport` for deterministic offline unit tests.
    """

    def __init__(
        self,
        token: Optional[str] = None,
        hub_base_url: str = HF_HUB_BASE_URL,
        datasets_server_url: str = HF_DATASETS_SERVER_URL,
        timeout_sec: float = 30.0,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        env_tok = os.environ.get("HF_TOKEN", "").strip()
        self._token: Optional[str] = (token.strip() if token else env_tok) or None
        self.hub_base_url = hub_base_url.rstrip("/")
        self.datasets_server_url = datasets_server_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self._transport = transport

    def __repr__(self) -> str:
        return f"HuggingFaceHubClient(hub='{self.hub_base_url}', authenticated={self.has_auth_token})"

    @property
    def has_auth_token(self) -> bool:
        return bool(self._token)

    def public_status(self) -> Dict[str, Any]:
        """Safe status dictionary (NEVER includes secret token string)."""
        return {
            "hub_base_url": self.hub_base_url,
            "datasets_server_url": self.datasets_server_url,
            "authenticated": self.has_auth_token,
        }

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        hdrs: Dict[str, str] = {"User-Agent": "GajahMada-GNNM-Release-2.6"}
        if self._token:
            hdrs["Authorization"] = f"Bearer {self._token}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def _client(self) -> httpx.Client:
        return httpx.Client(
            headers=self._headers(),
            timeout=self.timeout_sec,
            follow_redirects=True,
            transport=self._transport,
        )

    def search_datasets(
        self,
        search: Optional[str] = None,
        language: Optional[str] = None,
        tags: Optional[List[str]] = None,
        limit: int = 20,
        sort: str = "downloads",
    ) -> List[Dict[str, Any]]:
        """Query public datasets on Hugging Face Hub (`/api/datasets`)."""
        capped_limit = max(1, min(int(limit), 100))
        filter_tags: List[str] = []
        if language:
            lang_clean = language.strip().lower()
            filter_tags.append(lang_clean if lang_clean.startswith("language:") else f"language:{lang_clean}")
        for tg in tags or []:
            if tg and tg.strip():
                filter_tags.append(tg.strip())

        params: List[tuple[str, Any]] = [
            ("limit", capped_limit),
            ("sort", sort),
            ("direction", -1),
            ("full", "true"),
        ]
        if search and search.strip():
            params.append(("search", search.strip()))
        for ft in filter_tags:
            params.append(("filter", ft))

        url = f"{self.hub_base_url}/api/datasets"
        with self._client() as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
        return data if isinstance(data, list) else []

    def get_dataset_info(self, repo_id: str, revision: Optional[str] = None) -> Dict[str, Any]:
        """Fetch repository metadata, immutable commit `sha`, tags, cardData, and file siblings."""
        clean_id = validate_hf_repo_id(repo_id)
        encoded_id = "/".join(quote(part, safe="") for part in clean_id.split("/"))
        if revision:
            clean_rev = validate_hf_revision(revision)
            url = f"{self.hub_base_url}/api/datasets/{encoded_id}/revision/{quote(clean_rev, safe='')}"
        else:
            url = f"{self.hub_base_url}/api/datasets/{encoded_id}"

        with self._client() as client:
            resp = client.get(url)
            resp.raise_for_status()
            data = resp.json()
        if not isinstance(data, dict):
            raise ValueError(f"Unexpected dataset info payload for '{clean_id}'.")
        return data

    def get_dataset_card(self, repo_id: str, revision: str = "main", max_bytes: int = 262_144) -> Optional[str]:
        """Fetch raw `README.md` Dataset Card text (returns None if 404/absent)."""
        clean_id = validate_hf_repo_id(repo_id)
        clean_rev = validate_hf_revision(revision)
        encoded_id = "/".join(quote(part, safe="") for part in clean_id.split("/"))
        url = f"{self.hub_base_url}/datasets/{encoded_id}/raw/{quote(clean_rev, safe='')}/README.md"
        with self._client() as client:
            resp = client.get(url)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            raw = resp.content[:max_bytes]
            return raw.decode("utf-8", errors="replace")

    def get_dataset_splits_and_info(self, repo_id: str) -> Dict[str, Any]:
        """
        Inspect configurations, splits, column features, row counts, and dataset sizes
        via Hugging Face Datasets Server (`/info` and `/splits`) without downloading data.
        """
        clean_id = validate_hf_repo_id(repo_id)
        splits_data: Dict[str, Any] = {}
        info_data: Dict[str, Any] = {}
        with self._client() as client:
            r_splits = client.get(f"{self.datasets_server_url}/splits", params={"dataset": clean_id})
            if r_splits.status_code == 200:
                splits_data = r_splits.json()
            r_info = client.get(f"{self.datasets_server_url}/info", params={"dataset": clean_id})
            if r_info.status_code == 200:
                info_data = r_info.json()
        return {"splits": splits_data, "info": info_data}

    def fetch_rows_page(
        self,
        repo_id: str,
        config: str = "default",
        split: str = "train",
        offset: int = 0,
        length: int = 100,
    ) -> Dict[str, Any]:
        """Fetch a bounded page of rows from HF Datasets Server (`/rows`) for streaming fallback."""
        clean_id = validate_hf_repo_id(repo_id)
        capped_len = max(1, min(int(length), 100))
        with self._client() as client:
            resp = client.get(
                f"{self.datasets_server_url}/rows",
                params={
                    "dataset": clean_id,
                    "config": config,
                    "split": split,
                    "offset": max(0, int(offset)),
                    "length": capped_len,
                },
            )
            resp.raise_for_status()
            return resp.json()

    def stream_repo_file(
        self,
        repo_id: str,
        filename: str,
        revision: str = "main",
        byte_offset: int = 0,
        chunk_size: int = 65_536,
    ) -> Iterator[bytes]:
        """
        Stream a specific file from a dataset repo using HTTP Range support (`bytes=<offset>-`)
        so interrupted downloads resume cleanly without holding the file in memory.
        """
        clean_id = validate_hf_repo_id(repo_id)
        clean_rev = validate_hf_revision(revision)
        rel = (filename or "").strip().lstrip("/")
        if not rel or ".." in rel or "\\" in rel or "\x00" in rel:
            raise ValueError(f"INVALID_REPO_FILENAME: '{filename}'")

        encoded_id = "/".join(quote(part, safe="") for part in clean_id.split("/"))
        encoded_path = "/".join(quote(part, safe="") for part in rel.split("/"))
        url = f"{self.hub_base_url}/datasets/{encoded_id}/resolve/{quote(clean_rev, safe='')}/{encoded_path}"

        extra_hdrs = {"Range": f"bytes={int(byte_offset)}-"} if byte_offset > 0 else None
        with httpx.Client(
            headers=self._headers(extra_hdrs),
            timeout=self.timeout_sec,
            follow_redirects=True,
            transport=self._transport,
        ) as client:
            with client.stream("GET", url) as resp:
                if byte_offset > 0 and resp.status_code == 200:
                    # Server ignored Range header; skip already-downloaded prefix safely in chunks
                    to_skip = int(byte_offset)
                    for chunk in resp.iter_bytes(chunk_size=chunk_size):
                        if to_skip >= len(chunk):
                            to_skip -= len(chunk)
                            continue
                        if to_skip > 0:
                            yield chunk[to_skip:]
                            to_skip = 0
                        else:
                            yield chunk
                else:
                    resp.raise_for_status()
                    for chunk in resp.iter_bytes(chunk_size=chunk_size):
                        if chunk:
                            yield chunk
