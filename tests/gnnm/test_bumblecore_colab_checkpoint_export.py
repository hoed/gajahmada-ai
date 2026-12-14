from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from gajahmada_ai.gnnm.bumblecore.architecture import build_bumblecore_smoke_config
from gajahmada_ai.gnnm.governance import DatasetGovernanceRegistry, DatasetSourceRecord
from gajahmada_ai.gnnm.model import HAS_TORCH, GNNMTransformer, torch
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from scripts.colab_train_bumblecore_300m import _pull_checkpoint_from_hf
from scripts.train_bumblecore_300m_local import DATASET_STREAMS, _checkpoint_progress, export_checkpoint


def _approved_training_registry(tmp_path):
    stream = DATASET_STREAMS["fineweb2_id"]
    dataset_id = stream["dataset_id"]
    registry = DatasetGovernanceRegistry(db_path=str(tmp_path / "training-gov.db"))
    registry.register_source(
        DatasetSourceRecord(
            dataset_id=dataset_id,
            dataset_name="FineWeb test source",
            source_url=f"https://huggingface.co/datasets/{dataset_id}",
            publisher_owner="example-org",
            version="1",
            download_timestamp="2026-12-06T00:00:00Z",
            license_identifier="MIT",
            license_url="https://opensource.org/licenses/MIT",
            copyright_info="Example",
            terms_of_use="Open",
            attribution_requirements="Attribution",
            commercial_use_permission="ALLOWED",
            redistribution_permission="ALLOWED",
            derivative_work_permission="ALLOWED",
            data_processing_method="normalized",
            language="id",
            domain_category="indonesian_language",
            dataset_hash="a" * 64,
            dataset_size_bytes=1000,
            record_count=100,
        )
    )
    registry.run_approval_pipeline(dataset_id)
    registry.human_approve(
        dataset_id,
        reviewer="test-reviewer",
        target_status="APPROVED_FOR_TRAINING",
    )
    return registry


def test_missing_recovery_repo_is_created_private_for_fresh_colab_run(monkeypatch, tmp_path):
    class _RepositoryNotFoundError(Exception):
        pass

    class _FakeApi:
        def __init__(self, token=None):
            self.created = None

        def list_repo_files(self, **_kwargs):
            raise _RepositoryNotFoundError()

        def create_repo(self, **kwargs):
            self.created = kwargs

        def repo_info(self, **_kwargs):
            return SimpleNamespace(private=True)

    fake_api = _FakeApi()
    hub = ModuleType("huggingface_hub")
    hub.HfApi = lambda token=None: fake_api
    hub.snapshot_download = lambda **_kwargs: None
    errors = ModuleType("huggingface_hub.errors")
    errors.RepositoryNotFoundError = _RepositoryNotFoundError
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)

    assert _pull_checkpoint_from_hf("owner/model-recovery", tmp_path / "checkpoint") is False
    assert fake_api.created == {
        "repo_id": "owner/model-recovery",
        "repo_type": "dataset",
        "private": True,
        "exist_ok": True,
    }


def test_recovery_snapshot_progress_is_read_before_training_plan(tmp_path):
    (tmp_path / "checkpoint_manifest.json").write_text(
        '{"global_step": 7730}', encoding="utf-8"
    )
    (tmp_path / "metrics.json").write_text(
        '{"actual_tokens_processed": 254607360}', encoding="utf-8"
    )

    assert _checkpoint_progress(str(tmp_path)) == (7730, 254607360)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for checkpoint export")
@pytest.mark.parametrize("export_inference", [False, True])
def test_colab_snapshot_only_checkpoint_export(tmp_path, monkeypatch, export_inference):
    assert torch is not None
    work_dir = tmp_path / "work"
    monkeypatch.setenv("BUMBLECORE_SYNC_ROOT", "0")
    monkeypatch.setenv("BUMBLECORE_EXPORT_DIR", str(tmp_path / "inference"))

    tokenizer = GNNMBPETokenizer()
    tokenizer.train(
        ["GajahMada BumbleCore adalah model bahasa Indonesia."] * 4,
        target_vocab_size=320,
    )
    cfg = build_bumblecore_smoke_config(vocab_size=tokenizer.vocab_size)
    model = GNNMTransformer(cfg)
    registry = _approved_training_registry(tmp_path)

    result = export_checkpoint(
        model=model,
        cfg=cfg,
        tokenizer=tokenizer,
        repo_id="test/bumblecore",
        work_dir=str(work_dir),
        global_step=1,
        session_steps=1,
        total_tokens_processed=2048,
        val_loss=1.0,
        source_tokens={},
        category_tokens={},
        doc_counts={},
        selected_stream_keys=["fineweb2_id"],
        dataset_registry=registry,
        export_inference=export_inference,
    )

    checkpoint_dir = work_dir / "checkpoint_latest"
    assert (checkpoint_dir / "latest_checkpoint.json").is_file()
    assert not (checkpoint_dir / "model.pt").exists()
    assert result
    if export_inference:
        assert (tmp_path / "inference" / "model.pt").is_file()
    else:
        assert result["global_step"] == 1


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for checkpoint export")
def test_full_recovery_checkpoint_upload_precedes_inference_export(tmp_path, monkeypatch):
    assert torch is not None
    events = []

    class _FakeApi:
        def __init__(self, token=None):
            pass

        def create_repo(self, **_kwargs):
            events.append("create_recovery_repo")

        def upload_folder(self, *, repo_type, **_kwargs):
            events.append("recovery_upload" if repo_type == "dataset" else "inference_upload")

    hub = ModuleType("huggingface_hub")
    hub.HfApi = _FakeApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setenv("BUMBLECORE_USE_HF_RECOVERY_REPO", "1")
    monkeypatch.setenv("BUMBLECORE_SYNC_ROOT", "0")
    monkeypatch.setenv("BUMBLECORE_EXPORT_DIR", str(tmp_path / "inference"))

    from gajahmada_ai.gnnm.bumblecore import export as export_module

    def fake_export(*_args, **_kwargs):
        events.append("inference_export")
        return {"training_status": "TRAINED_WITH_PROVENANCE"}

    def fake_parity(*_args, **_kwargs):
        events.append("inference_parity")
        return {"parity_verified": True}

    monkeypatch.setattr(export_module, "export_inference_artifact", fake_export)
    monkeypatch.setattr(export_module, "verify_export_tensor_parity_lowmem", fake_parity)

    tokenizer = GNNMBPETokenizer()
    tokenizer.train(
        ["GajahMada BumbleCore adalah model bahasa Indonesia."] * 4,
        target_vocab_size=320,
    )
    cfg = build_bumblecore_smoke_config(vocab_size=tokenizer.vocab_size)
    model = GNNMTransformer(cfg)
    registry = _approved_training_registry(tmp_path)

    export_checkpoint(
        model=model,
        cfg=cfg,
        tokenizer=tokenizer,
        repo_id="test/bumblecore",
        work_dir=str(tmp_path / "work"),
        global_step=1,
        session_steps=1,
        total_tokens_processed=2048,
        val_loss=1.0,
        source_tokens={},
        category_tokens={},
        doc_counts={},
        selected_stream_keys=["fineweb2_id"],
        dataset_registry=registry,
        push=True,
    )

    assert events.index("recovery_upload") < events.index("inference_export")
    assert events.index("inference_export") < events.index("inference_upload")


def test_resolve_checkpoint_source_prefers_newer_hf_recovery_over_stale_local(tmp_path, monkeypatch):
    from pathlib import Path
    from scripts.train_bumblecore_300m_local import resolve_checkpoint_source

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("BUMBLECORE_USE_HF_RECOVERY_REPO", "1")
    local_ckpt = tmp_path / "work" / "checkpoint_latest"
    local_ckpt.mkdir(parents=True)
    for fn, body in (
        ("config.json", "{}"),
        ("model.pt", "w"),
        ("trainer_state.pt", "t"),
        ("stream_state.json", "{}"),
        ("run_metadata.json", '{"global_step": 7750, "actual_tokens_processed": 1000}'),
    ):
        (local_ckpt / fn).write_text(body, encoding="utf-8")

    downloaded_calls = []

    class _FakeApi:
        def __init__(self, token=None):
            assert token == "hf_cached_win_token"

        def list_repo_files(self, **_kwargs):
            return ["latest_checkpoint.json", "_snapshots/step_00008100/model.pt"]

        def repo_info(self, **_kwargs):
            return SimpleNamespace(private=True)

    def fake_hf_hub_download(*, local_dir, filename, **_kwargs):
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{"global_step": 8100, "snapshot_relpath": "_snapshots/step_00008100"}', encoding="utf-8")
        return str(p)

    def fake_snapshot_download(**kwargs):
        downloaded_calls.append(kwargs)
        snap = Path(kwargs["local_dir"]) / "_snapshots" / "step_00008100"
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "model.pt").write_text("new", encoding="utf-8")

    hub = ModuleType("huggingface_hub")
    hub.HfApi = _FakeApi
    hub.get_token = lambda: "hf_cached_win_token"
    hub.hf_hub_download = fake_hf_hub_download
    hub.snapshot_download = fake_snapshot_download
    errors = ModuleType("huggingface_hub.errors")
    errors.RepositoryNotFoundError = Exception
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)

    import gajahmada_ai.gnnm.recovery as rec_mod

    monkeypatch.setattr(
        rec_mod.AtomicCheckpointManager,
        "resolve_recoverable_checkpoint",
        lambda self, allow_fallback=True: {
            "resolved_dir": str(Path(self.root_dir) / "_snapshots" / "step_00008100"),
            "manifest": {"global_step": 8100, "exact_resumable": True},
        },
    )

    args = SimpleNamespace(
        resume_dir=None,
        resume_local=True,
        work_dir=str(tmp_path / "work"),
        repo_id="Hoedhud/GNNM_bumblecore_300m",
        push=True,
    )
    resolved = resolve_checkpoint_source(args)
    assert resolved.endswith("step_00008100")
    assert len(downloaded_calls) == 1
    assert "_snapshots/step_00008100/*" in downloaded_calls[0]["allow_patterns"]


def test_resolve_checkpoint_source_keeps_local_when_up_to_date_vs_hf_recovery(tmp_path, monkeypatch):
    from pathlib import Path
    from scripts.train_bumblecore_300m_local import resolve_checkpoint_source

    monkeypatch.setenv("HF_TOKEN", "hf_test_tok")
    monkeypatch.setenv("BUMBLECORE_USE_HF_RECOVERY_REPO", "1")
    local_ckpt = tmp_path / "work" / "checkpoint_latest"
    local_ckpt.mkdir(parents=True)
    for fn, body in (
        ("config.json", "{}"),
        ("model.pt", "w"),
        ("trainer_state.pt", "t"),
        ("stream_state.json", "{}"),
        ("run_metadata.json", '{"global_step": 8125, "actual_tokens_processed": 2000}'),
    ):
        (local_ckpt / fn).write_text(body, encoding="utf-8")

    class _FakeApi:
        def __init__(self, token=None):
            pass

        def list_repo_files(self, **_kwargs):
            return ["latest_checkpoint.json", "_snapshots/step_00008100/model.pt"]

        def repo_info(self, **_kwargs):
            return SimpleNamespace(private=True)

    def fake_hf_hub_download(*, local_dir, filename, **_kwargs):
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{"global_step": 8100, "snapshot_relpath": "_snapshots/step_00008100"}', encoding="utf-8")
        return str(p)

    def fail_if_downloaded(**_kwargs):
        raise AssertionError("Should not download full snapshot when local exact checkpoint is >= HF recovery")

    hub = ModuleType("huggingface_hub")
    hub.HfApi = _FakeApi
    hub.get_token = lambda: "hf_test_tok"
    hub.hf_hub_download = fake_hf_hub_download
    hub.snapshot_download = fail_if_downloaded
    errors = ModuleType("huggingface_hub.errors")
    errors.RepositoryNotFoundError = Exception
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)

    args = SimpleNamespace(
        resume_dir=None,
        resume_local=True,
        work_dir=str(tmp_path / "work"),
        repo_id="Hoedhud/GNNM_bumblecore_300m",
        push=True,
    )
    resolved = resolve_checkpoint_source(args)
    assert resolved == str(local_ckpt)


def test_default_resume_syncs_newer_public_model_without_creating_recovery_dataset_repo(tmp_path, monkeypatch):
    from pathlib import Path
    from scripts.train_bumblecore_300m_local import _use_hf_recovery_repo, resolve_checkpoint_source

    monkeypatch.setenv("HF_TOKEN", "hf_test_tok")
    monkeypatch.delenv("BUMBLECORE_USE_HF_RECOVERY_REPO", raising=False)
    monkeypatch.delenv("BUMBLECORE_RECOVERY_REPO_ID", raising=False)
    assert _use_hf_recovery_repo() is False

    local_ckpt = tmp_path / "work" / "checkpoint_latest"
    local_ckpt.mkdir(parents=True)
    (local_ckpt / "config.json").write_text("{}", encoding="utf-8")
    (local_ckpt / "model.pt").write_text("old", encoding="utf-8")
    (local_ckpt / "run_metadata.json").write_text('{"global_step": 8000}', encoding="utf-8")

    class _FakeApi:
        def __init__(self, token=None):
            raise AssertionError("Default mode must not instantiate HfApi for private dataset recovery repo")

    def fake_hf_hub_download(*, repo_id, filename, repo_type, local_dir, **_kwargs):
        assert repo_type == "model"
        assert repo_id == "Hoedhud/GNNM_bumblecore_300m"
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{"training_provenance": {"global_step": 8250}}', encoding="utf-8")
        return str(p)

    def fake_snapshot_download(*, repo_id, local_dir, **_kwargs):
        assert repo_id == "Hoedhud/GNNM_bumblecore_300m"
        p = Path(local_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "model.safetensors").write_text("new", encoding="utf-8")

    hub = ModuleType("huggingface_hub")
    hub.HfApi = _FakeApi
    hub.hf_hub_download = fake_hf_hub_download
    hub.snapshot_download = fake_snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    args = SimpleNamespace(
        resume_dir=None,
        resume_local=True,
        work_dir=str(tmp_path / "work"),
        repo_id="Hoedhud/GNNM_bumblecore_300m",
        push=True,
    )
    resolved = resolve_checkpoint_source(args)
    assert resolved == str(tmp_path / "work" / "hf_source")
