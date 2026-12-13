from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from scripts.hf_training_lease import HuggingFaceTrainingLease, TrainingLeaseError


class _Add:
    def __init__(self, path_in_repo, path_or_fileobj):
        self.path_in_repo = path_in_repo
        self.path_or_fileobj = path_or_fileobj


class _Delete:
    def __init__(self, path_in_repo):
        self.path_in_repo = path_in_repo


class _FakeHub:
    def __init__(self):
        self.repos = {}

    def create_repo(self, *, repo_id, private, **_kwargs):
        self.repos.setdefault(repo_id, {"sha": "0", "private": private, "files": {}})

    def repo_info(self, *, repo_id, **_kwargs):
        repo = self.repos[repo_id]
        return SimpleNamespace(sha=repo["sha"], private=repo["private"])

    def list_repo_files(self, *, repo_id, **_kwargs):
        return list(self.repos[repo_id]["files"])

    def create_commit(self, *, repo_id, operations, parent_commit, **_kwargs):
        repo = self.repos[repo_id]
        if parent_commit != repo["sha"]:
            raise RuntimeError("concurrent update")
        for operation in operations:
            if isinstance(operation, _Add):
                repo["files"][operation.path_in_repo] = operation.path_or_fileobj
            else:
                repo["files"].pop(operation.path_in_repo, None)
        repo["sha"] = str(int(repo["sha"]) + 1)

    def download(self, *, repo_id, filename, **_kwargs):
        return self.repos[repo_id]["files"][filename]


@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    hub = _FakeHub()
    module = ModuleType("huggingface_hub")
    module.HfApi = lambda token=None: hub
    module.CommitOperationAdd = _Add
    module.CommitOperationDelete = _Delete

    def download(**kwargs):
        path = tmp_path / "training_lease.json"
        path.write_bytes(hub.download(**kwargs))
        return str(path)

    module.hf_hub_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return hub


def test_training_lease_blocks_second_writer_and_releases_for_next_run(fake_hub):
    first = HuggingFaceTrainingLease.acquire(
        "owner/model", "test-token", renew_interval=3600, lease_seconds=10800
    )
    with pytest.raises(TrainingLeaseError, match="already leased"):
        HuggingFaceTrainingLease.acquire(
            "owner/model", "test-token", renew_interval=3600, lease_seconds=10800
        )

    first.release()
    second = HuggingFaceTrainingLease.acquire(
        "owner/model", "test-token", renew_interval=3600, lease_seconds=10800
    )
    second.assert_owned()
    second.release()
    assert "owner/model-training-lock" in fake_hub.repos
    assert "training_lease.json" not in fake_hub.repos["owner/model-training-lock"]["files"]


def test_expired_training_lease_can_be_reclaimed(fake_hub):
    first = HuggingFaceTrainingLease.acquire(
        "owner/model", "test-token", renew_interval=3600, lease_seconds=10800
    )
    repo = fake_hub.repos["owner/model-training-lock"]
    lease = json.loads(repo["files"]["training_lease.json"])
    lease["expires_at"] = 0
    repo["files"]["training_lease.json"] = json.dumps(lease).encode()
    repo["sha"] = str(int(repo["sha"]) + 1)

    second = HuggingFaceTrainingLease.acquire(
        "owner/model", "test-token", renew_interval=3600, lease_seconds=10800
    )
    second.assert_owned()
    second.release()
    first.release()
