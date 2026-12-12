"""
GajahMada GNNM / BumbleCore — Exact Training-State Recovery & Atomic Checkpointing (`Release 2.9`).

Implements:
1. Complete 20-item training checkpoint serialization (`CHECKPOINT_SCHEMA_VERSION = "2.0.0"`),
   100% compatible with `torch.load(..., weights_only=True)` (zero unsafe pickle tuples).
2. Crash-safe `AtomicCheckpointManager`:
   - Writes all artifacts into an isolated `.staging_step_<N>_<nonce>.tmp/` directory.
   - Flushes and `os.fsync()`s every file + directory descriptor.
   - Generates `checkpoint_manifest.json` with per-file SHA-256 checksums and 20-item audit flags.
   - Atomically promotes staging directory into `_snapshots/step_<08d>/` via `os.replace()`.
   - Atomically syncs root checkpoint files + `latest_checkpoint.json` pointer.
   - Retains `keep_last_n` previous valid checkpoints and automatically falls back to the
     latest verified snapshot if the most recent write was interrupted or corrupted.
3. Explicit, strictly verified resume modes:
   - `exact_resume`
   - `best_effort_resume`
   - `weights_only_resume`
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
import random
import shutil
import struct
import uuid
from typing import Any, Dict, List, Optional, Tuple

from gajahmada_ai.gnnm.config import GNNMConfig
from gajahmada_ai.gnnm.model import HAS_TORCH, torch
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer

CHECKPOINT_SCHEMA_VERSION = "2.0.0"

CANONICAL_RESUME_MODES = ("exact_resume", "best_effort_resume", "weights_only_resume")

REQUIRED_20_CHECKPOINT_ITEMS: Tuple[str, ...] = (
    "model_state_dict",
    "model_config",
    "tokenizer_files_and_config",
    "vocabulary_metadata",
    "optimizer_state",
    "scheduler_state",
    "grad_scaler_state",
    "global_step",
    "epoch_or_stream_position",
    "tokens_processed",
    "gradient_accumulation_state",
    "rng_states",
    "dataset_stream_offsets",
    "sampler_state",
    "dataloader_state",
    "training_config",
    "dataset_manifest_hash",
    "base_checkpoint_hash",
    "architecture_fingerprint",
    "checkpoint_version_and_timestamp",
)


class CheckpointRecoveryError(ValueError):
    """Raised when checkpoint integrity or strict resume verification fails."""

    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.details = details or {}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir(dir_path: str) -> None:
    if os.name == "nt":
        return
    try:
        fd = os.open(dir_path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def atomic_write_bytes(path: str, payload: bytes) -> str:
    """Write `payload` to `path` via temp file + flush + fsync + atomic `os.replace`."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    with open(tmp_path, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)
    _fsync_dir(parent)
    return sha256_bytes(payload)


def atomic_write_json(path: str, obj: Any) -> str:
    raw = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return atomic_write_bytes(path, raw)


def atomic_torch_save(obj: Any, path: str) -> str:
    if not HAS_TORCH:
        raise ImportError("PyTorch (`torch`) is required for atomic_torch_save.")
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    with open(tmp_path, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)
    _fsync_dir(parent)
    return sha256_file(path)


def _try_numpy():
    try:
        return importlib.import_module("numpy")
    except Exception:
        return None


def _try_safetensors_torch():
    try:
        return importlib.import_module("safetensors.torch")
    except Exception:
        return None


# ── Pure-Python + Safetensors Binary Helpers ───────────────────────────

_TORCH_TO_SAFETENSORS_DTYPE = {
    "torch.float32": ("F32", 4),
    "torch.float16": ("F16", 2),
    "torch.bfloat16": ("BF16", 2),
    "torch.float64": ("F64", 8),
    "torch.int64": ("I64", 8),
    "torch.int32": ("I32", 4),
    "torch.int16": ("I16", 2),
    "torch.int8": ("I8", 1),
    "torch.uint8": ("U8", 1),
    "torch.bool": ("BOOL", 1),
}


def inspect_safetensors_header(path: str) -> Dict[str, Any]:
    """Read and validate a `.safetensors` binary header without loading all weights into RAM."""
    file_size = os.path.getsize(path)
    if file_size < 8:
        raise CheckpointRecoveryError("CORRUPT_SAFETENSORS", f"File too small (<8 bytes): {path}")
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if header_len <= 0 or header_len > min(100 * 1024 * 1024, file_size - 8):
            raise CheckpointRecoveryError(
                "CORRUPT_SAFETENSORS", f"Invalid safetensors header length {header_len} in {path}"
            )
        header_raw = f.read(header_len)
    try:
        header = json.loads(header_raw.decode("utf-8"))
    except Exception as exc:
        raise CheckpointRecoveryError("CORRUPT_SAFETENSORS", f"Malformed JSON header in {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise CheckpointRecoveryError("CORRUPT_SAFETENSORS", f"Safetensors header must be a JSON object: {path}")

    tensors: Dict[str, Dict[str, Any]] = {}
    data_section_bytes = file_size - 8 - header_len
    max_end = 0
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        if not isinstance(meta, dict) or "shape" not in meta or "dtype" not in meta or "data_offsets" not in meta:
            raise CheckpointRecoveryError("CORRUPT_SAFETENSORS", f"Invalid tensor entry '{k}' in {path}")
        offs = meta["data_offsets"]
        if not isinstance(offs, list) or len(offs) != 2 or offs[0] < 0 or offs[1] < offs[0]:
            raise CheckpointRecoveryError("CORRUPT_SAFETENSORS", f"Invalid data_offsets for '{k}' in {path}")
        max_end = max(max_end, int(offs[1]))
        tensors[k] = {
            "dtype": str(meta["dtype"]),
            "shape": [int(d) for d in meta["shape"]],
            "data_offsets": [int(offs[0]), int(offs[1])],
        }
    if max_end > data_section_bytes:
        raise CheckpointRecoveryError(
            "CORRUPT_SAFETENSORS",
            f"Truncated safetensors payload in {path}: need {max_end} data bytes, found {data_section_bytes}",
        )
    return {
        "metadata": header.get("__metadata__", {}),
        "tensors": tensors,
        "header_len": header_len,
        "file_size": file_size,
    }


def save_safetensors_state_dict(
    state_dict: Dict[str, Any],
    path: str,
    metadata: Optional[Dict[str, str]] = None,
) -> str:
    """Atomically save a PyTorch `state_dict` (handling tied tensors safely) in `.safetensors` format."""
    if not HAS_TORCH:
        raise ImportError("PyTorch (`torch`) is required to serialize state_dict to safetensors.")
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"

    # Clone shared/tied tensors cleanly so safetensors.torch never errors on shared storage
    clean_sd: Dict[str, Any] = {}
    seen_ptrs: set[int] = set()
    for k, v in state_dict.items():
        t = v.detach().contiguous().cpu()
        ptr = int(t.data_ptr())
        if ptr in seen_ptrs:
            t = t.clone()
        seen_ptrs.add(int(t.data_ptr()))
        clean_sd[k] = t

    st_mod = _try_safetensors_torch()
    meta_str = {str(mk): str(mv) for mk, mv in (metadata or {}).items()}
    if st_mod is not None:
        st_mod.save_file(clean_sd, tmp_path, metadata=meta_str or None)
        with open(tmp_path, "rb+") as f:
            f.flush()
            os.fsync(f.fileno())
    else:
        # Pure-Python + PyTorch binary safetensors writer fallback
        header: Dict[str, Any] = {}
        if meta_str:
            header["__metadata__"] = meta_str
        blobs: List[bytes] = []
        offset = 0
        for name in sorted(clean_sd.keys()):
            tensor = clean_sd[name]
            dt_key = str(tensor.dtype)
            if dt_key not in _TORCH_TO_SAFETENSORS_DTYPE:
                tensor = tensor.to(torch.float32)
                dt_key = "torch.float32"
            st_dtype, _ = _TORCH_TO_SAFETENSORS_DTYPE[dt_key]
            raw = bytes(tensor.view(torch.uint8).reshape(-1).tolist()) if tensor.dtype == torch.bfloat16 else tensor.numpy().tobytes()
            end = offset + len(raw)
            header[name] = {
                "dtype": st_dtype,
                "shape": list(tensor.shape),
                "data_offsets": [offset, end],
            }
            blobs.append(raw)
            offset = end
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        # Pad header to 8-byte alignment per safetensors convention
        pad_len = (8 - (len(header_bytes) % 8)) % 8
        if pad_len:
            header_bytes += b" " * pad_len
        with open(tmp_path, "wb") as f:
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            for b in blobs:
                f.write(b)
            f.flush()
            os.fsync(f.fileno())

    os.replace(tmp_path, path)
    _fsync_dir(parent)
    return sha256_file(path)


def load_safetensors_state_dict(path: str, device: str = "cpu") -> Dict[str, Any]:
    if not HAS_TORCH:
        raise ImportError("PyTorch (`torch`) is required to load safetensors into tensors.")
    inspect_safetensors_header(path)
    st_mod = _try_safetensors_torch()
    if st_mod is not None:
        return st_mod.load_file(path, device=device)
    np_mod = _try_numpy()
    if np_mod is None:
        raise ImportError("Either `safetensors` or `numpy` is required to load safetensors.")
    dtype_map = {
        "F32": (np_mod.float32, torch.float32),
        "F16": (np_mod.float16, torch.float16),
        "F64": (np_mod.float64, torch.float64),
        "I64": (np_mod.int64, torch.int64),
        "I32": (np_mod.int32, torch.int32),
        "I16": (np_mod.int16, torch.int16),
        "I8": (np_mod.int8, torch.int8),
        "U8": (np_mod.uint8, torch.uint8),
        "BOOL": (np_mod.bool_, torch.bool),
    }
    info = inspect_safetensors_header(path)
    base = 8 + int(info["header_len"])
    out: Dict[str, Any] = {}
    with open(path, "rb") as f:
        for name, meta in info["tensors"].items():
            s, e = meta["data_offsets"]
            f.seek(base + s)
            raw = f.read(e - s)
            dt = meta["dtype"]
            if dt == "BF16":
                arr = np_mod.frombuffer(raw, dtype=np_mod.uint16).copy()
                t = torch.from_numpy(arr).view(torch.bfloat16).reshape(meta["shape"]).to(device)
            else:
                np_dt, th_dt = dtype_map[dt]
                arr = np_mod.frombuffer(raw, dtype=np_dt).copy()
                t = torch.from_numpy(arr).to(dtype=th_dt).reshape(meta["shape"]).to(device)
            out[name] = t
    return out


# ── `weights_only=True`-Safe RNG State Serialization ───────────────────


def serialize_python_rng(rng_state: Tuple[Any, ...]) -> Dict[str, Any]:
    """Convert `random.getstate()` tuple into pure JSON/weights_only-safe primitives."""
    version, internal, gauss_next = rng_state
    return {
        "format": "python_mt19937_v1",
        "version": int(version),
        "internal": [int(x) for x in internal],
        "gauss_next": float(gauss_next) if gauss_next is not None else None,
    }


def deserialize_python_rng(data: Any) -> Tuple[Any, ...]:
    if isinstance(data, tuple):
        return data
    if isinstance(data, dict) and data.get("format") == "python_mt19937_v1":
        return (
            int(data["version"]),
            tuple(int(x) for x in data["internal"]),
            float(data["gauss_next"]) if data.get("gauss_next") is not None else None,
        )
    raise CheckpointRecoveryError("INVALID_RNG_STATE", "Malformed Python RNG state in checkpoint.")


def serialize_numpy_rng(np_state: Any) -> Optional[Dict[str, Any]]:
    if np_state is None:
        return None
    if isinstance(np_state, tuple) and len(np_state) == 5:
        alg, keys, pos, has_gauss, cached = np_state
        keys_list = keys.tolist() if hasattr(keys, "tolist") else [int(x) for x in keys]
        return {
            "format": "numpy_mt19937_v1",
            "alg": str(alg),
            "keys": [int(x) for x in keys_list],
            "pos": int(pos),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached),
        }
    return None


def deserialize_numpy_rng(data: Any) -> Any:
    if data is None:
        return None
    if isinstance(data, tuple):
        return data
    np_mod = _try_numpy()
    if np_mod is None:
        return None
    if isinstance(data, dict) and data.get("format") == "numpy_mt19937_v1":
        arr = np_mod.array(data["keys"], dtype=np_mod.uint32)
        return (
            str(data["alg"]),
            arr,
            int(data["pos"]),
            int(data["has_gauss"]),
            float(data["cached_gaussian"]),
        )
    raise CheckpointRecoveryError("INVALID_RNG_STATE", "Malformed NumPy RNG state in checkpoint.")


def capture_all_rng_states() -> Dict[str, Any]:
    np_mod = _try_numpy()
    cuda_avail = bool(HAS_TORCH and torch.cuda.is_available())
    return {
        "python": serialize_python_rng(random.getstate()),
        "numpy": serialize_numpy_rng(np_mod.random.get_state()) if np_mod is not None else None,
        "torch_cpu": torch.get_rng_state().cpu() if HAS_TORCH else None,
        "torch_cuda_all": [t.cpu() for t in torch.cuda.get_rng_state_all()] if cuda_avail else [],
        "cuda_device_count": int(torch.cuda.device_count()) if cuda_avail else 0,
    }


def restore_all_rng_states(rng_bundle: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Restore Python, NumPy, PyTorch CPU, and CUDA RNG states. Returns `(restored, warnings)`."""
    restored: List[str] = []
    warnings: List[str] = []
    if not isinstance(rng_bundle, dict):
        return restored, ["RNG_BUNDLE_MISSING"]

    if rng_bundle.get("python") is not None:
        random.setstate(deserialize_python_rng(rng_bundle["python"]))
        restored.append("python")
    else:
        warnings.append("PYTHON_RNG_MISSING")

    np_mod = _try_numpy()
    if rng_bundle.get("numpy") is not None:
        if np_mod is not None:
            np_mod.random.set_state(deserialize_numpy_rng(rng_bundle["numpy"]))
            restored.append("numpy")
        else:
            warnings.append("NUMPY_UNAVAILABLE_ON_RESTORE")

    if HAS_TORCH and rng_bundle.get("torch_cpu") is not None:
        torch.set_rng_state(rng_bundle["torch_cpu"].cpu())
        restored.append("torch_cpu")
    elif HAS_TORCH:
        warnings.append("TORCH_CPU_RNG_MISSING")

    saved_cuda = rng_bundle.get("torch_cuda_all")
    saved_cuda_cnt = int(rng_bundle.get("cuda_device_count") or (len(saved_cuda) if isinstance(saved_cuda, list) else 0))
    now_cuda_cnt = int(torch.cuda.device_count()) if (HAS_TORCH and torch.cuda.is_available()) else 0
    if saved_cuda_cnt > 0:
        if now_cuda_cnt == saved_cuda_cnt and isinstance(saved_cuda, list) and len(saved_cuda) == now_cuda_cnt:
            torch.cuda.set_rng_state_all([t.cpu() for t in saved_cuda])
            restored.append("torch_cuda")
        else:
            warnings.append(f"CUDA_RNG_TOPOLOGY_CHANGED(saved_gpus={saved_cuda_cnt},current_gpus={now_cuda_cnt})")
    elif now_cuda_cnt > 0:
        warnings.append(f"CUDA_RNG_NOT_IN_CPU_CHECKPOINT(current_gpus={now_cuda_cnt})")

    return restored, warnings


# ── Architecture, Tokenizer & Vocab Metadata Fingerprinting ────────────


def compute_architecture_fingerprint(cfg: GNNMConfig, state_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Deterministic structural fingerprint over model config + exact tensor names/shapes/dtypes."""
    spec: Dict[str, Any] = {
        "family": getattr(cfg, "family", "GNNM"),
        "architecture_type": getattr(cfg, "architecture_type", "dense"),
        "vocab_size": int(cfg.vocab_size),
        "d_model": int(cfg.d_model),
        "n_layers": int(cfg.n_layers),
        "n_heads": int(cfg.n_heads),
        "n_kv_heads": int(cfg.n_kv_heads),
        "d_ff": int(cfg.d_ff),
        "max_seq_len": int(cfg.max_seq_len),
        "rope_theta": float(cfg.rope_theta),
        "norm_eps": float(cfg.norm_eps),
        "tie_embeddings": bool(cfg.tie_embeddings),
        "estimated_parameters": int(cfg.estimate_parameters()),
    }
    tensor_layout: Dict[str, List[int]] = {}
    if state_dict is not None:
        for k in sorted(state_dict.keys()):
            v = state_dict[k]
            if hasattr(v, "shape"):
                tensor_layout[k] = [int(d) for d in v.shape]
    payload = json.dumps({"spec": spec, "tensors": tensor_layout}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    spec_only = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "spec_sha256": sha256_bytes(spec_only),
        "full_sha256": sha256_bytes(payload),
        "tensor_count": len(tensor_layout),
        "spec": spec,
    }


def extract_tokenizer_config(tokenizer: GNNMBPETokenizer, tokenizer_sha256: str) -> Dict[str, Any]:
    return {
        "tokenizer_class": tokenizer.__class__.__name__,
        "vocab_size": int(tokenizer.vocab_size),
        "bos_id": int(tokenizer.bos_id),
        "eos_id": int(tokenizer.eos_id),
        "pad_id": int(tokenizer.pad_id),
        "unk_id": int(getattr(tokenizer, "unk_id", 1)),
        "merges_count": len(getattr(tokenizer, "merges", [])),
        "tokenizer_sha256": tokenizer_sha256,
    }


def extract_vocab_metadata(tokenizer: GNNMBPETokenizer) -> Dict[str, Any]:
    merges = getattr(tokenizer, "merges", []) or []
    special_tokens = {
        "pad_id": int(tokenizer.pad_id),
        "unk_id": int(getattr(tokenizer, "unk_id", 1)),
        "bos_id": int(tokenizer.bos_id),
        "eos_id": int(tokenizer.eos_id),
    }
    canonical = json.dumps(
        {
            "vocab_size": int(tokenizer.vocab_size),
            "special_tokens": special_tokens,
            "merges": [[int(a), int(b)] for a, b in merges],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "vocab_size": int(tokenizer.vocab_size),
        "merges_count": len(merges),
        "special_tokens": special_tokens,
        "byte_level_fallback": True,
        "vocab_sha256": sha256_bytes(canonical),
    }


def validate_20_item_completeness(manifest_items: Dict[str, bool]) -> Tuple[bool, List[str]]:
    missing = [item for item in REQUIRED_20_CHECKPOINT_ITEMS if not bool(manifest_items.get(item))]
    return len(missing) == 0, missing


# ── Atomic Checkpoint Directory Manager ────────────────────────────────


class AtomicCheckpointManager:
    """
    Crash-safe checkpoint persistence with temporary staging directories, `fsync`,
    SHA-256 `checkpoint_manifest.json`, rolling snapshot retention, and automatic
    fallback to the last valid snapshot when the latest write is corrupt/interrupted.
    """

    def __init__(self, root_dir: str, keep_last_n: int = 3):
        self.root_dir = os.path.abspath(root_dir)
        self.snapshots_dir = os.path.join(self.root_dir, "_snapshots")
        self.keep_last_n = max(1, int(keep_last_n))

    def clean_interrupted_staging_dirs(self) -> List[str]:
        """Remove any leftover `.staging_*.tmp` directories from killed processes."""
        cleaned: List[str] = []
        for parent in (self.root_dir, self.snapshots_dir):
            if not os.path.isdir(parent):
                continue
            for entry in os.listdir(parent):
                if entry.startswith(".staging_") and entry.endswith(".tmp"):
                    full = os.path.join(parent, entry)
                    if os.path.isdir(full) and not os.path.islink(full):
                        shutil.rmtree(full, ignore_errors=True)
                        cleaned.append(full)
        return cleaned

    def save_atomic_checkpoint(
        self,
        *,
        global_step: int,
        model_state_dict: Dict[str, Any],
        cfg: GNNMConfig,
        tokenizer: GNNMBPETokenizer,
        trainer_state: Optional[Dict[str, Any]],
        stream_state: Optional[Dict[str, Any]],
        metrics: Optional[Dict[str, Any]],
        item_completeness: Dict[str, bool],
        provenance: Dict[str, str],
        architecture_fingerprint: Dict[str, Any],
        export_safetensors: bool = False,
        sync_root: bool = True,
    ) -> Dict[str, Any]:
        os.makedirs(self.root_dir, exist_ok=True)
        os.makedirs(self.snapshots_dir, exist_ok=True)
        self.clean_interrupted_staging_dirs()

        step_name = f"step_{int(global_step):08d}"
        staging_dir = os.path.join(
            self.snapshots_dir, f".staging_{step_name}_{os.getpid()}_{uuid.uuid4().hex[:8]}.tmp"
        )
        final_snap_dir = os.path.join(self.snapshots_dir, step_name)
        os.makedirs(staging_dir, exist_ok=True)

        created_at = datetime.now(timezone.utc).isoformat()
        files_manifest: Dict[str, Dict[str, Any]] = {}

        try:
            # 1. Model config
            cfg_path = os.path.join(staging_dir, "config.json")
            cfg.save(cfg_path)
            with open(cfg_path, "rb+") as f:
                f.flush()
                os.fsync(f.fileno())
            files_manifest["config.json"] = {"sha256": sha256_file(cfg_path), "size_bytes": os.path.getsize(cfg_path)}

            # 2. Tokenizer + tokenizer_config + vocab_metadata
            tok_path = os.path.join(staging_dir, "tokenizer.json")
            tokenizer.save(tok_path)
            with open(tok_path, "rb+") as f:
                f.flush()
                os.fsync(f.fileno())
            tok_sha = sha256_file(tok_path)
            files_manifest["tokenizer.json"] = {"sha256": tok_sha, "size_bytes": os.path.getsize(tok_path)}

            tok_cfg = extract_tokenizer_config(tokenizer, tok_sha)
            tok_cfg_path = os.path.join(staging_dir, "tokenizer_config.json")
            tok_cfg_sha = atomic_write_json(tok_cfg_path, tok_cfg)
            files_manifest["tokenizer_config.json"] = {
                "sha256": tok_cfg_sha,
                "size_bytes": os.path.getsize(tok_cfg_path),
            }

            vocab_meta = extract_vocab_metadata(tokenizer)
            vocab_meta_path = os.path.join(staging_dir, "vocab_metadata.json")
            vocab_meta_sha = atomic_write_json(vocab_meta_path, vocab_meta)
            files_manifest["vocab_metadata.json"] = {
                "sha256": vocab_meta_sha,
                "size_bytes": os.path.getsize(vocab_meta_path),
            }

            # 3. Model weights (`model.pt` + optional `model.safetensors`)
            weights_path = os.path.join(staging_dir, "model.pt")
            model_sha = atomic_torch_save(model_state_dict, weights_path)
            files_manifest["model.pt"] = {"sha256": model_sha, "size_bytes": os.path.getsize(weights_path)}

            safetensors_sha: Optional[str] = None
            if export_safetensors:
                st_path = os.path.join(staging_dir, "model.safetensors")
                safetensors_sha = save_safetensors_state_dict(
                    model_state_dict,
                    st_path,
                    metadata={
                        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
                        "global_step": str(global_step),
                        "architecture_spec_sha256": str(architecture_fingerprint.get("spec_sha256", "")),
                    },
                )
                files_manifest["model.safetensors"] = {"sha256": safetensors_sha, "size_bytes": os.path.getsize(st_path)}

            # 4. Stream / Sampler / DataLoader state
            if stream_state is not None:
                stream_path = os.path.join(staging_dir, "stream_state.json")
                stream_sha = atomic_write_json(stream_path, stream_state)
                files_manifest["stream_state.json"] = {
                    "sha256": stream_sha,
                    "size_bytes": os.path.getsize(stream_path),
                }

            # 5. Metrics JSON
            metrics_obj = dict(metrics or {})
            metrics_obj["model_sha256"] = model_sha
            if safetensors_sha:
                metrics_obj["safetensors_sha256"] = safetensors_sha
            metrics_path = os.path.join(staging_dir, "metrics.json")
            metrics_sha = atomic_write_json(metrics_path, metrics_obj)
            files_manifest["metrics.json"] = {"sha256": metrics_sha, "size_bytes": os.path.getsize(metrics_path)}

            # 6. Full Trainer State (`trainer_state.pt` — 100% weights_only=True safe)
            if trainer_state is not None:
                ts_path = os.path.join(staging_dir, "trainer_state.pt")
                ts_sha = atomic_torch_save(trainer_state, ts_path)
                files_manifest["trainer_state.pt"] = {"sha256": ts_sha, "size_bytes": os.path.getsize(ts_path)}

            # 7. Checkpoint Manifest (`checkpoint_manifest.json`)
            all_present, missing_items = validate_20_item_completeness(item_completeness)
            dataloader_restorable = True
            if isinstance(stream_state, dict):
                dataloader_restorable = bool(stream_state.get("dataloader_state", {}).get("restorable", True))
            exact_resumable = bool(trainer_state is not None and all_present and dataloader_restorable)

            ckpt_manifest = {
                "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
                "created_at": created_at,
                "global_step": int(global_step),
                "snapshot_id": step_name,
                "exact_resumable": exact_resumable,
                "missing_exact_items": missing_items,
                "item_completeness": {k: bool(item_completeness.get(k, False)) for k in REQUIRED_20_CHECKPOINT_ITEMS},
                "architecture_fingerprint": architecture_fingerprint,
                "provenance": dict(provenance),
                "files": files_manifest,
            }
            manifest_bytes = json.dumps(ckpt_manifest, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ckpt_manifest["manifest_body_sha256"] = sha256_bytes(manifest_bytes)
            atomic_write_json(os.path.join(staging_dir, "checkpoint_manifest.json"), ckpt_manifest)
            _fsync_dir(staging_dir)

            # 8. Atomic directory promotion into `_snapshots/step_XXXXXXXX`
            backup_snap: Optional[str] = None
            if os.path.exists(final_snap_dir):
                backup_snap = f"{final_snap_dir}.prev.{uuid.uuid4().hex[:6]}"
                os.replace(final_snap_dir, backup_snap)
            try:
                os.replace(staging_dir, final_snap_dir)
                _fsync_dir(self.snapshots_dir)
            except Exception:
                if backup_snap and os.path.exists(backup_snap) and not os.path.exists(final_snap_dir):
                    os.replace(backup_snap, final_snap_dir)
                raise
            finally:
                if backup_snap and os.path.exists(backup_snap):
                    shutil.rmtree(backup_snap, ignore_errors=True)
        except Exception:
            if os.path.exists(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        # 9. Optionally sync verified files to root_dir for backward-compatible flat callers.
        # Colab keeps this disabled: the snapshot plus latest_checkpoint.json is enough for
        # recovery, and skipping the flat copy avoids writing every multi-GB shard twice to Drive.
        if sync_root:
            for fname in list(files_manifest.keys()) + ["checkpoint_manifest.json"]:
                src = os.path.join(final_snap_dir, fname)
                dst = os.path.join(self.root_dir, fname)
                tmp_dst = f"{dst}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
                shutil.copyfile(src, tmp_dst)
                with open(tmp_dst, "rb+") as f:
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_dst, dst)
            # If this is a weights-only save, ensure stale trainer_state.pt at root is not left mismatched
            if trainer_state is None:
                stale_ts = os.path.join(self.root_dir, "trainer_state.pt")
                if os.path.isfile(stale_ts):
                    os.remove(stale_ts)
        else:
            # Remove stale flat files from older runs so recovery resolves the new snapshot,
            # not a previous checkpoint that happens to still sit at the root.
            for fname in list(files_manifest.keys()) + ["checkpoint_manifest.json"]:
                stale = os.path.join(self.root_dir, fname)
                if os.path.isfile(stale):
                    os.remove(stale)

        latest_ptr = {
            "latest_snapshot": step_name,
            "snapshot_relpath": os.path.join("_snapshots", step_name),
            "global_step": int(global_step),
            "created_at": created_at,
            "manifest_body_sha256": ckpt_manifest["manifest_body_sha256"],
            "exact_resumable": exact_resumable,
        }
        atomic_write_json(os.path.join(self.root_dir, "latest_checkpoint.json"), latest_ptr)
        _fsync_dir(self.root_dir)

        # 10. Prune older snapshots beyond `keep_last_n` (only after new snapshot is verified)
        self._prune_old_snapshots(protected_step_name=step_name)
        return ckpt_manifest

    def _prune_old_snapshots(self, protected_step_name: str) -> None:
        if not os.path.isdir(self.snapshots_dir):
            return
        snaps: List[Tuple[int, str]] = []
        for entry in os.listdir(self.snapshots_dir):
            full = os.path.join(self.snapshots_dir, entry)
            if not entry.startswith("step_") or not os.path.isdir(full) or os.path.islink(full):
                continue
            try:
                step_num = int(entry.split("_", 1)[1])
            except ValueError:
                continue
            ok, _, _ = self.verify_directory_integrity(full)
            if ok:
                snaps.append((step_num, entry))
        snaps.sort(key=lambda item: item[0], reverse=True)
        keep_names = {name for _, name in snaps[: self.keep_last_n]}
        keep_names.add(protected_step_name)
        for _, name in snaps:
            if name not in keep_names:
                shutil.rmtree(os.path.join(self.snapshots_dir, name), ignore_errors=True)

    @staticmethod
    def verify_directory_integrity(dir_path: str) -> Tuple[bool, List[str], Optional[Dict[str, Any]]]:
        """
        Verify a checkpoint directory against its `checkpoint_manifest.json` (or legacy layout).
        Blocks symlink traversal and detects truncated, missing, or corrupted files via SHA-256.
        """
        issues: List[str] = []
        if not os.path.isdir(dir_path) or os.path.islink(dir_path):
            return False, ["CHECKPOINT_DIR_MISSING_OR_SYMLINK"], None
        real_root = os.path.realpath(dir_path)
        manifest_path = os.path.join(dir_path, "checkpoint_manifest.json")

        if os.path.isfile(manifest_path):
            if not os.path.realpath(manifest_path).startswith(real_root + os.sep):
                return False, ["MANIFEST_SYMLINK_ESCAPE"], None
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
            except Exception as exc:
                return False, [f"CORRUPT_MANIFEST_JSON:{exc}"], None
            if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
                return False, ["INVALID_MANIFEST_SCHEMA"], None

            # Verify manifest body tamper hash if present
            recorded_body_sha = manifest.get("manifest_body_sha256")
            if recorded_body_sha:
                check_copy = dict(manifest)
                check_copy.pop("manifest_body_sha256", None)
                expected_bytes = json.dumps(check_copy, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
                if sha256_bytes(expected_bytes) != recorded_body_sha:
                    issues.append("MANIFEST_BODY_CHECKSUM_MISMATCH")

            files = manifest["files"]
            if "model.pt" not in files and "model.safetensors" not in files:
                issues.append("MISSING_MODEL_WEIGHTS_ENTRY")

            for rel_name, meta in files.items():
                fpath = os.path.join(dir_path, rel_name)
                if os.path.islink(fpath) or not os.path.realpath(fpath).startswith(real_root + os.sep):
                    issues.append(f"SYMLINK_ESCAPE:{rel_name}")
                    continue
                if not os.path.isfile(fpath):
                    issues.append(f"MISSING_FILE:{rel_name}")
                    continue
                expected_size = meta.get("size_bytes")
                actual_size = os.path.getsize(fpath)
                if expected_size is not None and int(expected_size) != actual_size:
                    issues.append(f"SIZE_MISMATCH:{rel_name}(expected={expected_size},actual={actual_size})")
                    continue
                expected_sha = meta.get("sha256")
                if expected_sha:
                    actual_sha = sha256_file(fpath)
                    if actual_sha != expected_sha:
                        issues.append(f"SHA256_MISMATCH:{rel_name}")
            return len(issues) == 0, issues, manifest

        # Legacy pre-v2 checkpoint fallback (no `checkpoint_manifest.json`): verify weights + metrics sha256
        pt_path = os.path.join(dir_path, "model.pt")
        st_path = os.path.join(dir_path, "model.safetensors")
        has_pt = os.path.isfile(pt_path) and os.path.realpath(pt_path).startswith(real_root + os.sep)
        has_st = os.path.isfile(st_path) and os.path.realpath(st_path).startswith(real_root + os.sep)
        if not has_pt and not has_st:
            return False, ["CHECKPOINT_WEIGHTS_NOT_FOUND"], None
        metrics_path = os.path.join(dir_path, "metrics.json")
        if has_pt and os.path.isfile(metrics_path):
            try:
                with open(metrics_path, "r", encoding="utf-8") as mf:
                    m_obj = json.load(mf)
                if m_obj.get("model_sha256") and sha256_file(pt_path) != m_obj["model_sha256"]:
                    issues.append("LEGACY_MODEL_SHA256_MISMATCH")
            except Exception as exc:
                issues.append(f"LEGACY_METRICS_CORRUPT:{exc}")
        if has_st:
            try:
                inspect_safetensors_header(st_path)
            except CheckpointRecoveryError as exc:
                issues.append(exc.code)
        return len(issues) == 0, issues, None

    def resolve_recoverable_checkpoint(self, allow_fallback: bool = True) -> Dict[str, Any]:
        """
        Verify root/latest checkpoint; if corrupt or incomplete and `allow_fallback=True`,
        automatically walk `_snapshots/step_*` newest-first to recover the last valid checkpoint.
        """
        cleaned_staging = self.clean_interrupted_staging_dirs()
        ok_root, root_issues, root_manifest = self.verify_directory_integrity(self.root_dir)
        if ok_root:
            return {
                "resolved_dir": self.root_dir,
                "used_fallback_snapshot": False,
                "fallback_reason": None,
                "root_issues": [],
                "cleaned_staging_dirs": cleaned_staging,
                "manifest": root_manifest,
            }

        if not allow_fallback or not os.path.isdir(self.snapshots_dir):
            raise CheckpointRecoveryError(
                "CORRUPT_CHECKPOINT",
                f"Checkpoint at {self.root_dir} failed integrity verification: {root_issues}",
                details={"issues": root_issues, "cleaned_staging_dirs": cleaned_staging},
            )

        candidates: List[Tuple[int, str]] = []
        for entry in os.listdir(self.snapshots_dir):
            full = os.path.join(self.snapshots_dir, entry)
            if not entry.startswith("step_") or not os.path.isdir(full) or os.path.islink(full):
                continue
            try:
                step_num = int(entry.split("_", 1)[1])
            except ValueError:
                continue
            candidates.append((step_num, full))
        candidates.sort(key=lambda item: item[0], reverse=True)

        snapshot_errors: Dict[str, List[str]] = {}
        for _, snap_dir in candidates:
            ok_snap, snap_issues, snap_manifest = self.verify_directory_integrity(snap_dir)
            if ok_snap:
                return {
                    "resolved_dir": snap_dir,
                    "used_fallback_snapshot": True,
                    "fallback_reason": root_issues,
                    "root_issues": root_issues,
                    "cleaned_staging_dirs": cleaned_staging,
                    "manifest": snap_manifest,
                }
            snapshot_errors[os.path.basename(snap_dir)] = snap_issues

        raise CheckpointRecoveryError(
            "NO_VALID_CHECKPOINT_AVAILABLE",
            f"Root checkpoint and all retained snapshots in {self.root_dir} are corrupt or incomplete.",
            details={
                "root_issues": root_issues,
                "snapshot_errors": snapshot_errors,
                "cleaned_staging_dirs": cleaned_staging,
            },
        )
