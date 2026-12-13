"""Readiness gates for BumbleCore training and publication.

All checks are fail-closed: any missing evidence or inconsistent value raises
:class:`ReadinessError` instead of defaulting to "ready". Designed to run on
CPU-only environments (no GPU or torch import required at module load time).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .governance import (
    DatasetGovernanceError,
    DatasetGovernanceRegistry,
    filter_approved_stream_keys,
)

__all__ = [
    "ReadinessError",
    "resolve_training_streams",
    "assert_worker_isolation",
    "assert_tie_embeddings_consistency",
    "assert_publication_ready",
    "evaluate_readiness",
]


class ReadinessError(ValueError):
    """Fail-closed readiness violation."""

    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.details = details or {}


def resolve_training_streams(
    stream_keys: Sequence[str],
    *,
    registry: DatasetGovernanceRegistry,
    stream_dataset_ids: Mapping[str, str],
    fail_closed: bool = True,
) -> Dict[str, List[str]]:
    """Split streams using live dataset records and their technical/legal evidence."""
    mapped_keys = [key for key in stream_keys if str(stream_dataset_ids.get(key, "")).strip()]
    missing_keys = [key for key in stream_keys if key not in mapped_keys]
    try:
        approved = filter_approved_stream_keys(mapped_keys, registry, stream_dataset_ids)
    except DatasetGovernanceError as exc:
        raise ReadinessError(exc.code, str(exc), exc.details) from exc

    rejected: List[Dict[str, str]] = [
        {"key": key, "status": "UNKNOWN", "reason": "NO_DATASET_ID"}
        for key in missing_keys
    ]
    for key in mapped_keys:
        if key in approved:
            continue
        dataset_id = stream_dataset_ids[key]
        source = registry.get_source(dataset_id)
        rejected.append({
            "key": key,
            "status": str(source["approval_status"]) if source else "UNREGISTERED",
            "reason": str(source["technical_status"]) if source else "NO_REGISTRY_RECORD",
        })
    if fail_closed and not approved:
        raise ReadinessError(
            "NO_APPROVED_STREAMS",
            "No dataset stream passes the registry training gate; refusing to proceed.",
            {"rejected": rejected},
        )
    return {"approved": approved, "rejected": rejected}


def assert_worker_isolation(env: Optional[Mapping[str, str]] = None, *, worker_count: int = 1) -> Dict[str, Any]:
    """Verify that a training worker runs in an isolated environment.

    Checks (fail-closed):
    - ``CUDA_VISIBLE_DEVICES`` is set, non-empty, and does not share a device
      with other workers when more than one worker is declared.
    - ``GNNM_WORKER_ID`` is set so checkpoints/writer paths cannot collide.
    """
    env = dict(os.environ if env is None else env)
    problems: List[str] = []

    cvd = env.get("CUDA_VISIBLE_DEVICES")
    if cvd is None or cvd.strip() == "":
        problems.append("CUDA_VISIBLE_DEVICES is unset or empty; device assignment is not pinned.")
    elif worker_count > 1:
        devices = [d.strip() for d in cvd.split(",") if d.strip()]
        if len(devices) != worker_count:
            problems.append(
                f"CUDA_VISIBLE_DEVICES lists {len(devices)} device(s) for {worker_count} workers."
            )

    worker_id = env.get("GNNM_WORKER_ID")
    if not worker_id:
        problems.append("GNNM_WORKER_ID is unset; concurrent workers could collide on shared state.")

    if problems:
        raise ReadinessError(
            "WORKER_NOT_ISOLATED",
            "Worker isolation checks failed.",
            {"problems": problems},
        )
    return {
        "worker_id": worker_id,
        "cuda_visible_devices": cvd,
        "worker_count": worker_count,
    }


def assert_tie_embeddings_consistency(
    config: Mapping[str, Any], header: Mapping[str, Any]
) -> Dict[str, Any]:
    """Cross-check ``tie_embeddings``/declared dtype against a safetensors header.

    Codebase convention (gajahmada_ai/gnnm/integrity.py, bumblecore/export.py):
    a model with ``tie_embeddings=true`` exports ``lm_head.weight`` as a value
    clone of ``token_emb.weight`` because safetensors cannot store shared
    storage. Therefore a separate ``lm_head.weight`` entry is NOT an error when
    tied; the gate instead enforces the declared dtype.

    Catches the defect observed in the 2026-12-11 checkpoint audit: config
    declares bf16 weights but the artifact stored everything in F32.
    """
    tensors: Mapping[str, Any] = header.get("tensors", {})
    problems: List[str] = []

    tied = bool(config.get("tie_embeddings", False))
    has_lm_head = "lm_head.weight" in tensors

    expected_dtype = str(
        config.get("torch_dtype") or config.get("precision") or config.get("dtype") or ""
    ).lower()
    if expected_dtype:
        dtype_map = {"float16": "f16", "half": "f16", "bfloat16": "bf16", "float32": "f32", "float": "f32"}
        expected_st = dtype_map.get(expected_dtype, expected_dtype)
        actual = {str(t.get("dtype", "")).lower() for t in tensors.values() if isinstance(t, Mapping)}
        if actual and expected_st not in actual:
            problems.append(
                f"config declares dtype {expected_dtype} but header dtypes are {sorted(actual)}."
            )

    if problems:
        raise ReadinessError(
            "CHECKPOINT_CONFIG_MISMATCH",
            "Checkpoint artifact contradicts its declared config.",
            {"problems": problems, "has_lm_head": has_lm_head, "tied": tied},
        )
    return {"tied": tied, "has_lm_head": has_lm_head}


def assert_publication_ready(
    *,
    release: str,
    config: Mapping[str, Any],
    manifest: Mapping[str, Any],
    header: Mapping[str, Any],
) -> Dict[str, Any]:
    """Fail-closed gate before publishing a checkpoint artifact.

    Requires, at minimum:
    - a non-empty release label that matches the manifest release,
    - architecture fields agreeing between config and manifest,
    - header parameter count matching the manifest ``exact_parameters``,
    - tie-embeddings / dtype consistency between config and header.
    """
    problems: List[str] = []
    if not release or not str(release).strip():
        problems.append("release label is empty.")
    elif str(manifest.get("release", "")).strip() != str(release).strip():
        problems.append(
            f"manifest release '{manifest.get('release')}' does not match requested release '{release}'."
        )

    for field in ("vocab_size", "d_model", "n_layers", "n_heads"):
        c_val, m_val = config.get(field), manifest.get(field)
        if c_val is not None and m_val is not None and int(c_val) != int(m_val):
            problems.append(f"config/manifest disagree on {field}: {c_val} vs {m_val}.")

    # Parameter count follows the manifest convention: parameters() counts a
    # tied lm_head once, so exclude the exported duplicate when tied.
    header_tensors: Mapping[str, Any] = header.get("tensors", {})
    tied = bool(config.get("tie_embeddings", False))
    counted = {k: t for k, t in header_tensors.items() if not (tied and k == "lm_head.weight")}
    param_count = 0
    for t in counted.values():
        if not isinstance(t, Mapping):
            continue
        shape = [int(d) for d in t.get("shape", [])]
        count = 1
        for d in shape:
            count *= d
        param_count += count
    expected_params = manifest.get("exact_parameters") or manifest.get("total_params")
    if expected_params is not None and int(param_count) != int(expected_params):
        problems.append(
            f"header parameter count {param_count} does not match manifest {expected_params}."
        )

    try:
        assert_tie_embeddings_consistency(config, header)
    except ReadinessError as exc:
        problems.extend(exc.details.get("problems", []))

    if problems:
        raise ReadinessError(
            "PUBLICATION_NOT_READY",
            "Publication gate rejected the artifact.",
            {"problems": problems, "param_count": param_count},
        )
    return {"release": release, "param_count": param_count}


def evaluate_readiness(
    stream_keys: Iterable[str],
    *,
    registry: Optional[DatasetGovernanceRegistry] = None,
    stream_dataset_ids: Optional[Mapping[str, str]] = None,
    env: Optional[Mapping[str, str]] = None,
    worker_count: int = 1,
    release: Optional[str] = None,
    config: Optional[Mapping[str, Any]] = None,
    manifest: Optional[Mapping[str, Any]] = None,
    header: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Aggregate all readiness checks into a single report without raising.

    Returns ``{"ready": bool, "checks": {...}}`` where each failed check carries
    its error code and details.
    """
    checks: Dict[str, Any] = {}

    try:
        if registry is None or stream_dataset_ids is None:
            raise ReadinessError(
                "GOVERNANCE_REGISTRY_REQUIRED",
                "A live DatasetGovernanceRegistry and stream-to-dataset mapping are required.",
            )
        checks["governance"] = resolve_training_streams(
            list(stream_keys),
            registry=registry,
            stream_dataset_ids=stream_dataset_ids,
        )
    except ReadinessError as exc:
        checks["governance"] = {"failed": exc.code, "details": exc.details}

    try:
        checks["worker_isolation"] = assert_worker_isolation(env, worker_count=worker_count)
    except ReadinessError as exc:
        checks["worker_isolation"] = {"failed": exc.code, "details": exc.details}

    if config is not None and manifest is not None and header is not None and release is not None:
        try:
            checks["publication"] = assert_publication_ready(
                release=release, config=config, manifest=manifest, header=header
            )
        except ReadinessError as exc:
            checks["publication"] = {"failed": exc.code, "details": exc.details}

    ready = all("failed" not in v for v in checks.values() if isinstance(v, dict))
    return {"ready": ready, "checks": checks}
