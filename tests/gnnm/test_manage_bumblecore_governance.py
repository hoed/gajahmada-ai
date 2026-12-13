"""Tests for scripts/manage_bumblecore_governance.py."""
from __future__ import annotations

import pytest

from gajahmada_ai.gnnm.governance import DatasetGovernanceRegistry
import scripts.manage_bumblecore_governance as cli


def test_governance_cli_lifecycle_register_validate_set_license_and_approve(tmp_path, monkeypatch, capsys):
    db_path = str(tmp_path / "gov-cli.db")

    def fake_get_dataset_info(self, repo_id, revision=None):
        if repo_id == "openai/gsm8k":
            return {
                "sha": "1111111111111111111111111111111111111111",
                "author": "openai",
                "cardData": {
                    "license": "mit",
                    "dataset_info": {"splits": [{"name": "train", "num_examples": 7473}]},
                },
                "siblings": [{"rfilename": "main/train-00000.parquet", "size": 2310000}],
            }
        if repo_id == "allenai/c4":
            return {
                "sha": "2222222222222222222222222222222222222222",
                "author": "allenai",
                "cardData": {"license": "other"},
                "siblings": [{"rfilename": "id/c4-train.json.gz", "size": 5000000}],
            }
        raise AssertionError(f"Unexpected repo_id: {repo_id}")

    monkeypatch.setattr(cli.HuggingFaceHubClient, "get_dataset_info", fake_get_dataset_info)
    monkeypatch.setattr(
        cli,
        "_probe_stream_sample",
        lambda stream_keys, probe_docs: (1, ["a" * 64]) if "allenai/c4" in str(stream_keys) or "mc4_id" in stream_keys else (1, ["b" * 64]),
    )

    # 1. Register baseline streams -> always UNKNOWN / TECHNICAL_UNVERIFIED
    assert cli.main(["--db-path", db_path, "register-baseline", "--stream", "gsm8k", "--stream", "mc4_id"]) == 0
    reg = DatasetGovernanceRegistry(db_path=db_path)
    gsm = reg.get_source("openai/gsm8k")
    c4 = reg.get_source("allenai/c4")
    assert gsm is not None and gsm["license_identifier"] == "MIT"
    assert gsm["approval_status"] == "UNKNOWN"
    assert gsm["technical_status"] == "TECHNICAL_UNVERIFIED"
    assert gsm["record_count"] == 7473
    assert c4 is not None and c4["license_identifier"] == "UNKNOWN"
    assert c4["record_count"] == 1

    # 2. Validate -> gsm8k reaches LICENSE_REVIEWED (still NOT eligible without human approval); c4 stays UNKNOWN
    assert cli.main(["--db-path", db_path, "validate", "--all-registered"]) == 0
    gsm = reg.get_source("openai/gsm8k")
    c4 = reg.get_source("allenai/c4")
    assert gsm["technical_status"] == "TECHNICAL_VALIDATED"
    assert gsm["approval_status"] == "LICENSE_REVIEWED"
    assert c4["technical_status"] == "TECHNICAL_VALIDATED"
    assert c4["approval_status"] == "UNKNOWN"

    capsys.readouterr()
    assert cli.main(["--db-path", db_path, "status"]) == 0
    status_out = capsys.readouterr().out
    assert "Eligible streams: 0/" in status_out

    # 3. Human approval on gsm8k -> eligible; c4 still blocked because license is UNKNOWN
    assert cli.main([
        "--db-path", db_path,
        "approve",
        "--stream", "gsm8k",
        "--reviewer", "hoed",
        "--status", "APPROVED_FOR_TRAINING",
        "--notes", "Verified MIT license on openai/gsm8k.",
    ]) == 0

    capsys.readouterr()
    assert cli.main(["--db-path", db_path, "status"]) == 0
    status_out = capsys.readouterr().out
    assert "Eligible streams: 1/" in status_out
    assert "gsm8k" in status_out

    # 4. Clarifying license on c4 resets status until re-validated and approved
    assert cli.main([
        "--db-path", db_path,
        "set-license",
        "--stream", "mc4_id",
        "--license", "ODC-By-1.0",
        "--actor", "hoed",
        "--notes", "Verified ODC-By-1.0 upstream terms for allenai/c4.",
    ]) == 0
    c4 = reg.get_source("allenai/c4")
    assert c4["license_identifier"] == "ODC-By-1.0"
    assert c4["approval_status"] == "UNKNOWN"
    assert c4["technical_status"] == "TECHNICAL_UNVERIFIED"

    assert cli.main(["--db-path", db_path, "validate", "--stream", "mc4_id"]) == 0
    assert cli.main([
        "--db-path", db_path,
        "approve",
        "--stream", "mc4_id",
        "--reviewer", "hoed",
        "--status", "APPROVED_FOR_TRAINING",
        "--notes", "Approved allenai/c4 under ODC-By-1.0 after verification.",
    ]) == 0

    capsys.readouterr()
    assert cli.main(["--db-path", db_path, "status"]) == 0
    status_out = capsys.readouterr().out
    assert "Eligible streams: 2/" in status_out


def test_register_baseline_without_probe_or_counts_fails_technical_validation(tmp_path, monkeypatch):
    db_path = str(tmp_path / "gov-noprobe.db")
    monkeypatch.setattr(
        cli.HuggingFaceHubClient,
        "get_dataset_info",
        lambda self, repo_id, revision=None: {
            "sha": "3333333333333333333333333333333333333333",
            "author": "example",
            "cardData": {"license": "mit"},
            "siblings": [],
        },
    )

    assert cli.main(["--db-path", db_path, "register-baseline", "--stream", "gsm8k", "--skip-stream-probe"]) == 0
    assert cli.main(["--db-path", db_path, "validate", "--stream", "gsm8k"]) == 0

    reg = DatasetGovernanceRegistry(db_path=db_path)
    gsm = reg.get_source("openai/gsm8k")
    assert gsm["record_count"] == 0
    assert gsm["technical_status"] == "TECHNICAL_FAILED"

    with pytest.raises(cli.DatasetGovernanceError) as exc:
        reg.human_approve("openai/gsm8k", reviewer="hoed", target_status="APPROVED_FOR_TRAINING")
    assert exc.value.code == "TECHNICAL_VALIDATION_REQUIRED"
