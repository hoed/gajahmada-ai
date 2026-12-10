"""Tests for the fail-closed readiness gates (CPU-only, no torch required)."""

import pytest

from gajahmada_ai.gnnm.readiness import (
    ReadinessError,
    assert_publication_ready,
    assert_tie_embeddings_consistency,
    assert_worker_isolation,
    evaluate_readiness,
    resolve_training_streams,
)


CONFIG = {
    "vocab_size": 32000,
    "d_model": 1024,
    "n_layers": 24,
    "n_heads": 16,
    "tie_embeddings": True,
    "torch_dtype": "bfloat16",
}

MANIFEST = {
    "release": "bumblecore-2.9.1",
    "vocab_size": 32000,
    "d_model": 1024,
    "n_layers": 24,
    "n_heads": 16,
    "exact_parameters": 8,
}


def header_with(*tensor_names, dtype="BF16", shape=(1, 2)):
    return {
        "tensors": {
            name: {"dtype": dtype, "shape": list(shape), "data_offsets": [0, 8]}
            for name in tensor_names
        }
    }


# --- governance: fail-closed stream resolution -------------------------------

def test_unknown_stream_is_rejected_not_approved():
    result = resolve_training_streams(["code_instruct", "totally_unknown_stream"])
    assert result["approved"] == ["code_instruct"]
    rejected_keys = {r["key"] for r in result["rejected"]}
    assert "totally_unknown_stream" in rejected_keys


def test_no_approved_streams_raises():
    with pytest.raises(ReadinessError) as exc:
        resolve_training_streams(["offsec_cve"])
    assert exc.value.code == "NO_APPROVED_STREAMS"


def test_license_rejected_stream_is_excluded():
    result = resolve_training_streams(["codeparrot", "offsec_cve"])
    assert result["approved"] == ["codeparrot"]


# --- worker isolation ---------------------------------------------------------

def test_worker_isolation_passes_with_pinned_env():
    report = assert_worker_isolation({"CUDA_VISIBLE_DEVICES": "0", "GNNM_WORKER_ID": "w1"})
    assert report["worker_id"] == "w1"


def test_worker_isolation_requires_worker_id():
    with pytest.raises(ReadinessError) as exc:
        assert_worker_isolation({"CUDA_VISIBLE_DEVICES": "0"})
    assert exc.value.code == "WORKER_NOT_ISOLATED"


def test_worker_isolation_requires_nonempty_device_list():
    with pytest.raises(ReadinessError):
        assert_worker_isolation({"CUDA_VISIBLE_DEVICES": "  ", "GNNM_WORKER_ID": "w1"})


# --- tie embeddings / dtype consistency ---------------------------------------

def test_tied_model_with_separate_lm_head_is_allowed_by_convention():
    # Codebase convention: tied models export lm_head.weight as a value clone.
    # Only the dtype must match the declared precision.
    header = header_with("token_emb.weight", "lm_head.weight")
    report = assert_tie_embeddings_consistency(CONFIG, header)
    assert report["tied"] is True and report["has_lm_head"] is True


def test_dtype_mismatch_rejected():
    # The defect found in the 2026-12-11 audit: config says bf16, file is F32.
    header = header_with("token_emb.weight", "lm_head.weight", dtype="F32")
    with pytest.raises(ReadinessError) as exc:
        assert_tie_embeddings_consistency(CONFIG, header)
    assert exc.value.code == "CHECKPOINT_CONFIG_MISMATCH"
    assert any("dtype" in p for p in exc.value.details["problems"])


def test_consistent_header_passes():
    header = header_with("model.embed_tokens.weight", "model.layers.0.weight")
    report = assert_tie_embeddings_consistency(CONFIG, header)
    assert report["tied"] is True and report["has_lm_head"] is False


# --- publication gate ----------------------------------------------------------

def test_publication_gate_rejects_release_mismatch():
    header = header_with("a", "b", shape=(2, 2))  # 8 params total
    with pytest.raises(ReadinessError) as exc:
        assert_publication_ready(
            release="bumblecore-2.9.1",
            config=CONFIG,
            manifest={**MANIFEST, "release": "bumblecore-2.8.3"},
            header=header,
        )
    assert exc.value.code == "PUBLICATION_NOT_READY"


def test_publication_gate_counts_tied_lm_head_once():
    # token_emb 4 params + tied lm_head duplicate 4 -> manifest counts 4 unique.
    header = header_with("token_emb.weight", "lm_head.weight", shape=(2, 2))
    manifest = {**MANIFEST, "exact_parameters": 4}
    report = assert_publication_ready(release="bumblecore-2.9.1", config=CONFIG, manifest=manifest, header=header)
    assert report["param_count"] == 4


def test_publication_gate_rejects_param_count_mismatch():
    header = header_with("a", "b", "c", shape=(2, 2))  # 12 params, manifest says 8
    with pytest.raises(ReadinessError):
        assert_publication_ready(release="bumblecore-2.9.1", config=CONFIG, manifest=MANIFEST, header=header)


def test_publication_gate_rejects_wrong_dtype():
    header = header_with("token_emb.weight", "lm_head.weight", shape=(2, 2), dtype="F32")
    with pytest.raises(ReadinessError) as exc:
        assert_publication_ready(release="bumblecore-2.9.1", config=CONFIG, manifest=MANIFEST, header=header)
    assert any("dtype" in p for p in exc.value.details["problems"])


def test_publication_gate_passes_on_consistent_artifact():
    header = header_with("a", "b", shape=(2, 2))
    report = assert_publication_ready(release="bumblecore-2.9.1", config=CONFIG, manifest=MANIFEST, header=header)
    assert report["param_count"] == 8


# --- aggregate report ------------------------------------------------------------

def test_evaluate_readiness_aggregates_without_raising():
    header = header_with("token_emb.weight", "lm_head.weight", shape=(2, 2))
    report = evaluate_readiness(
        ["code_instruct"],
        env={"CUDA_VISIBLE_DEVICES": "0", "GNNM_WORKER_ID": "w1"},
        release="bumblecore-2.9.1",
        config=CONFIG,
        manifest={**MANIFEST, "exact_parameters": 4},
        header=header,
    )
    assert report["ready"] is True
    assert set(report["checks"]) == {"governance", "worker_isolation", "publication"}


def test_evaluate_readiness_reports_failures_not_exceptions():
    report = evaluate_readiness(["offsec_cve"], env={})
    assert report["ready"] is False
    assert report["checks"]["governance"]["failed"] == "NO_APPROVED_STREAMS"
    assert report["checks"]["worker_isolation"]["failed"] == "WORKER_NOT_ISOLATED"
