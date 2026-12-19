"""
GajahMada Native Neural Model (GNNM) — BumbleCore Native Inference Runtime (`inference.py`, Release 2.6).

Loads and verifies native GNNM / BumbleCore checkpoints (`model.safetensors` or `model.pt` +
`config.json` + `tokenizer.json` + optional `generation_config.json` / `artifact_manifest.json` /
`run_metadata.json`), validates SHA-256 provenance, finite weights, and vocabulary/embedding
compatibility, and executes CPU/CUDA forward passes, autoregressive decoding (`temperature`,
`top_k`, `top_p`, `repetition_penalty`, greedy, EOS & stop sequences), native chat templating,
and UTF-8 safe token streaming with zero external LLM dependencies.

NOTE: Native GNNM checkpoints use custom `GNNMTransformer` tensor naming (`RMSNorm + RoPE +
GQA + SwiGLU`) and are intentionally loaded via this runtime rather than assuming `vLLM` or
Hugging Face `AutoModelForCausalLM` compatibility.
"""
from __future__ import annotations

import codecs
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import gc
import hashlib
import importlib
import json
import os
import re
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Union

from gajahmada_ai.gnnm.bumblecore.export import classify_training_status
from gajahmada_ai.gnnm.config import GNNMConfig
from gajahmada_ai.gnnm.model import GNNMTransformer, HAS_TORCH, torch
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer


class BumbleCoreInferenceError(RuntimeError):
    """Base exception for native BumbleCore inference runtime errors."""


class CheckpointMissingError(BumbleCoreInferenceError):
    """Raised when the checkpoint directory or weight/config files are missing."""


class CheckpointTokenizerMissingError(BumbleCoreInferenceError):
    """Raised when `tokenizer.json` is missing or unreadable in the checkpoint directory."""


class CheckpointIntegrityError(BumbleCoreInferenceError):
    """Raised when SHA-256 hashes, tensor shapes, or finite-value checks fail."""


class VocabularyMismatchError(BumbleCoreInferenceError):
    """Raised when `config.vocab_size`, `tokenizer.vocab_size`, and embedding matrices diverge."""


class InferenceTimeoutError(BumbleCoreInferenceError):
    """Raised when autoregressive generation exceeds the configured per-request timeout."""


class ModelNotLoadedError(BumbleCoreInferenceError):
    """Raised when generation is attempted after `unload()` or before weights are loaded."""


@dataclass
class InferenceOutput:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    finish_reason: str  # "eos" | "stop_sequence" | "length"
    latency_ms: float
    tokens_per_sec: float
    model_id: str
    checkpoint_sha256: str
    tokenizer_sha256: str
    training_status: str
    device: str
    precision: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_safetensors() -> bool:
    try:
        importlib.import_module("safetensors.torch")
        return True
    except Exception:
        return False


def discover_bumblecore_checkpoint(preferred_path: Optional[str] = None) -> Optional[str]:
    """
    Locate a valid native BumbleCore / GNNM checkpoint directory in priority order:
    1. Explicit `preferred_path` (if valid directory containing weights).
    2. `GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR` environment variable.
    3. Standard BumbleCore export/SFT/pretraining directories under `./models/`.
    4. Any `./models/bumblecore-*` or `./models/gnnm-*` directory containing `model.safetensors` or `model.pt`.
    """
    candidates: List[str] = []
    if preferred_path:
        candidates.append(preferred_path)
    env_dir = os.environ.get("GAJAHMADA_BUMBLECORE_CHECKPOINT_DIR", "").strip()
    if env_dir:
        candidates.append(env_dir)

    candidates.extend([
        "./models/bumblecore-300m-export",
        "./models/bumblecore-300m/sft",
        "./models/bumblecore-300m/pretraining",
    ])
    if os.path.isdir("./models"):
        entries = sorted(os.listdir("./models"))
        for prefix in ("bumblecore-", "gnnm-"):
            for entry in entries:
                if entry.startswith(prefix):
                    candidates.append(os.path.join("./models", entry))

    for cand in candidates:
        if cand and os.path.isdir(cand):
            has_weights = os.path.isfile(os.path.join(cand, "model.safetensors")) or os.path.isfile(
                os.path.join(cand, "model.pt")
            )
            has_cfg = os.path.isfile(os.path.join(cand, "config.json"))
            if has_weights and has_cfg:
                return cand
    return None


_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
_HF_REVISION_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def download_hf_checkpoint(
    repo_id: str,
    cache_dir: str = "/tmp/gajahmada_hf_model",
    *,
    revision: str = "main",
    token: Optional[str] = None,
    timeout_sec: float = 120.0,
) -> str:
    """
    Download a native GNNM / BumbleCore checkpoint from Hugging Face Hub into `cache_dir`
    using `httpx` (no extra `huggingface_hub` dependency required on inference nodes).

    Reuses already-cached weights if `config.json`, `tokenizer.json`, and
    (`model.safetensors` or `model.pt`) already exist in the repo-scoped cache directory.
    """
    clean_repo = (repo_id or "").strip()
    clean_rev = (revision or "main").strip() or "main"
    if not _HF_REPO_ID_RE.match(clean_repo):
        raise CheckpointMissingError(f"Invalid Hugging Face repo_id: '{clean_repo}'")
    if not _HF_REVISION_RE.match(clean_rev):
        raise CheckpointMissingError(f"Invalid Hugging Face revision: '{clean_rev}'")

    safe_sub = clean_repo.replace("/", "__") + f"__{clean_rev}"
    target_dir = os.path.join(os.path.abspath(cache_dir), safe_sub)
    os.makedirs(target_dir, exist_ok=True)

    has_cfg = os.path.isfile(os.path.join(target_dir, "config.json"))
    has_tok = os.path.isfile(os.path.join(target_dir, "tokenizer.json"))
    has_weights = os.path.isfile(os.path.join(target_dir, "model.safetensors")) or os.path.isfile(
        os.path.join(target_dir, "model.pt")
    )
    if has_cfg and has_tok and has_weights:
        return target_dir

    httpx = importlib.import_module("httpx")
    headers: Dict[str, str] = {"User-Agent": "GajahMada-BumbleCore-Inference/1.1"}
    if token and token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"

    base_url = f"https://huggingface.co/{clean_repo}/resolve/{clean_rev}"

    def _fetch(filename: str, required: bool) -> bool:
        dest = os.path.join(target_dir, filename)
        if os.path.isfile(dest) and os.path.getsize(dest) > 0:
            return True
        tmp_path = dest + ".tmp"
        url = f"{base_url}/{filename}"
        with httpx.Client(follow_redirects=True, timeout=timeout_sec) as client:
            with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code == 404 and not required:
                    return False
                if resp.status_code != 200:
                    raise CheckpointMissingError(
                        f"Failed to download '{filename}' from Hugging Face '{clean_repo}' (HTTP {resp.status_code})."
                    )
                with open(tmp_path, "wb") as out_f:
                    for chunk in resp.iter_bytes(chunk_size=131072):
                        if chunk:
                            out_f.write(chunk)
        os.replace(tmp_path, dest)
        return True

    _fetch("config.json", required=True)
    _fetch("tokenizer.json", required=True)
    got_st = _fetch("model.safetensors", required=False)
    if not got_st:
        _fetch("model.pt", required=True)
    for opt_file in (
        "release_metadata.json",
        "artifact_manifest.json",
        "run_metadata.json",
        "generation_config.json",
    ):
        _fetch(opt_file, required=False)
    return target_dir


class BumbleCoreInferenceRuntime:
    """
    Production-grade native inference runtime for GajahMada GNNM / BumbleCore checkpoints.
    Supports `model.safetensors` & `model.pt`, strict SHA-256 & finite-tensor verification,
    vocab/embedding alignment checks, CPU & CUDA `autocast`, chat formatting, and UTF-8 safe streaming.
    """

    DEFAULT_SYSTEM_PROMPT = (
        "Kamu adalah GajahMada BumbleCore, model bahasa neural native GajahMada AI. "
        "Jawab secara jelas, ringkas, dan jujur sesuai bahasa pengguna."
    )

    def __init__(
        self,
        checkpoint_dir: str,
        device: Optional[str] = None,
        precision: str = "auto",
        strict_integrity: bool = True,
        max_concurrent_requests: int = 4,
        adapter_dir: Optional[str] = None,
    ):
        if os.environ.get("VERCEL", "").strip() == "1":
            raise BumbleCoreInferenceError(
                "Native PyTorch model weights cannot be loaded inside Vercel Serverless runtime; "
                "connect via GAJAHMADA_INFERENCE_URL gateway instead."
            )
        if not HAS_TORCH or torch is None:
            raise ImportError("PyTorch (`torch`) is required to run BumbleCoreInferenceRuntime.")

        if not checkpoint_dir or not os.path.isdir(checkpoint_dir):
            raise CheckpointMissingError(f"Checkpoint directory not found: '{checkpoint_dir}'")

        self.checkpoint_dir = os.path.abspath(checkpoint_dir)
        env_adapter_dir = os.environ.get("GAJAHMADA_BUMBLECORE_ADAPTER_DIR", "").strip()
        resolved_adapter = adapter_dir if adapter_dir is not None else (env_adapter_dir or None)
        self.adapter_dir = os.path.abspath(resolved_adapter) if resolved_adapter else None
        self.adapter_info: Optional[Dict[str, Any]] = None
        self.strict_integrity = bool(strict_integrity)
        self.device = self._resolve_device(device)
        self.precision = self._resolve_precision(precision, self.device)
        self._semaphore = threading.BoundedSemaphore(max(1, int(max_concurrent_requests)))
        self._stats_lock = threading.Lock()
        self._requests_served = 0
        self._tokens_generated_total = 0
        self._total_latency_ms = 0.0
        self._is_loaded = False

        self.cfg: GNNMConfig
        self.tokenizer: GNNMBPETokenizer
        self.model: Optional[GNNMTransformer] = None
        self.weights_path: str = ""
        self.weights_format: str = "none"
        self.checkpoint_sha256: str = ""
        self.config_sha256: str = ""
        self.tokenizer_sha256: str = ""
        self.training_status: str = "UNTRAINED_OR_RANDOM_INIT"
        self.provenance: Dict[str, Any] = {}
        self.generation_defaults: Dict[str, Any] = {
            "max_new_tokens": 128,
            "temperature": 0.7,
            "top_k": 40,
            "top_p": 0.92,
            "repetition_penalty": 1.15,
        }

        self._load_and_verify()

    @staticmethod
    def _resolve_device(requested: Optional[str]) -> str:
        if requested and requested != "auto":
            if requested.startswith("cuda") and not torch.cuda.is_available():
                raise BumbleCoreInferenceError(f"Requested CUDA device '{requested}', but CUDA is unavailable.")
            return requested
        return "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _resolve_precision(requested: str, device: str) -> str:
        req = (requested or "auto").lower().strip()
        if req in ("fp32", "float32"):
            return "fp32"
        if req in ("bf16", "bfloat16"):
            return "bf16"
        if req in ("fp16", "float16"):
            return "fp16"
        if device.startswith("cuda"):
            if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                return "bf16"
            return "fp16"
        return "fp32"

    def _autocast_ctx(self):
        if self.device.startswith("cuda") and self.precision in ("bf16", "fp16"):
            dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
            return torch.amp.autocast(device_type="cuda", dtype=dtype)
        return nullcontext()

    def _load_and_verify(self) -> None:
        cfg_path = os.path.join(self.checkpoint_dir, "config.json")
        tok_path = os.path.join(self.checkpoint_dir, "tokenizer.json")
        st_path = os.path.join(self.checkpoint_dir, "model.safetensors")
        pt_path = os.path.join(self.checkpoint_dir, "model.pt")
        gen_cfg_path = os.path.join(self.checkpoint_dir, "generation_config.json")
        art_man_path = os.path.join(self.checkpoint_dir, "artifact_manifest.json")
        run_meta_path = os.path.join(self.checkpoint_dir, "run_metadata.json")

        if not os.path.isfile(cfg_path):
            raise CheckpointMissingError(f"Missing config.json in '{self.checkpoint_dir}'")
        if not os.path.isfile(tok_path):
            raise CheckpointTokenizerMissingError(f"Missing tokenizer.json in '{self.checkpoint_dir}'")

        has_st = os.path.isfile(st_path)
        has_pt = os.path.isfile(pt_path)
        if not has_st and not has_pt:
            raise CheckpointMissingError(
                f"Neither model.safetensors nor model.pt found in '{self.checkpoint_dir}'"
            )

        try:
            self.cfg = GNNMConfig.load(cfg_path)
        except Exception as exc:
            raise CheckpointIntegrityError(f"Invalid config.json: {exc}") from exc

        try:
            self.tokenizer = GNNMBPETokenizer.load(tok_path)
        except Exception as exc:
            raise CheckpointTokenizerMissingError(f"Invalid tokenizer.json: {exc}") from exc

        if int(self.cfg.vocab_size) != int(self.tokenizer.vocab_size):
            raise VocabularyMismatchError(
                f"Config vocab_size ({self.cfg.vocab_size}) != tokenizer vocab_size ({self.tokenizer.vocab_size})"
            )

        self.config_sha256 = _sha256_file(cfg_path)
        self.tokenizer_sha256 = _sha256_file(tok_path)

        if os.path.isfile(gen_cfg_path):
            try:
                with open(gen_cfg_path, "r", encoding="utf-8") as f:
                    gcfg = json.load(f)
                for key in ("max_new_tokens", "temperature", "top_k", "top_p", "repetition_penalty"):
                    if key in gcfg and gcfg[key] is not None:
                        self.generation_defaults[key] = gcfg[key]
                if "bos_token_id" in gcfg and int(gcfg["bos_token_id"]) != self.tokenizer.bos_id:
                    raise VocabularyMismatchError("generation_config.json bos_token_id mismatch with tokenizer")
                if "eos_token_id" in gcfg and int(gcfg["eos_token_id"]) != self.tokenizer.eos_id:
                    raise VocabularyMismatchError("generation_config.json eos_token_id mismatch with tokenizer")
                if "pad_token_id" in gcfg and int(gcfg["pad_token_id"]) != self.tokenizer.pad_id:
                    raise VocabularyMismatchError("generation_config.json pad_token_id mismatch with tokenizer")
            except VocabularyMismatchError:
                raise
            except Exception as exc:
                raise CheckpointIntegrityError(f"Invalid generation_config.json: {exc}") from exc

        if os.path.isfile(art_man_path):
            try:
                with open(art_man_path, "r", encoding="utf-8") as f:
                    art_man = json.load(f)
            except Exception as exc:
                raise CheckpointIntegrityError(f"Unreadable artifact_manifest.json: {exc}") from exc

            if self.strict_integrity:
                files_sha = art_man.get("files_sha256") or {}
                for rel_fn, expected_sha in files_sha.items():
                    fp = os.path.join(self.checkpoint_dir, rel_fn)
                    if not os.path.isfile(fp):
                        if rel_fn in ("config.json", "tokenizer.json"):
                            raise CheckpointIntegrityError(f"Manifest file missing: {rel_fn}")
                        continue
                    actual_sha = _sha256_file(fp)
                    if actual_sha != expected_sha:
                        raise CheckpointIntegrityError(
                            f"SHA-256 mismatch for '{rel_fn}': expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
                        )
            self.training_status = str(art_man.get("training_status") or "UNTRAINED_OR_RANDOM_INIT")
            self.provenance = dict(art_man.get("training_provenance") or {})

        if os.path.isfile(run_meta_path):
            try:
                with open(run_meta_path, "r", encoding="utf-8") as f:
                    run_meta = json.load(f)
            except Exception as exc:
                raise CheckpointIntegrityError(f"Unreadable run_metadata.json: {exc}") from exc

            if self.strict_integrity and has_pt and run_meta.get("checkpoint_sha256"):
                live_pt_sha = _sha256_file(pt_path)
                if live_pt_sha != run_meta["checkpoint_sha256"]:
                    raise CheckpointIntegrityError(
                        f"model.pt SHA-256 mismatch against run_metadata.json "
                        f"(expected {run_meta['checkpoint_sha256'][:12]}..., got {live_pt_sha[:12]}...)"
                    )
            self.training_status = classify_training_status(run_meta)
            self.provenance = {
                "stage": run_meta.get("stage"),
                "global_step": run_meta.get("global_step", run_meta.get("actual_steps")),
                "actual_steps": run_meta.get("actual_steps"),
                "actual_tokens_processed": run_meta.get("actual_tokens_processed"),
                "val_loss": (run_meta.get("validation_metrics") or {}).get("val_loss"),
                "dataset_manifest_sha256": run_meta.get("dataset_manifest_sha256"),
            }

        if has_st and _has_safetensors():
            st_mod = importlib.import_module("safetensors.torch")
            try:
                state_dict = st_mod.load_file(st_path, device="cpu")
            except Exception as exc:
                raise CheckpointIntegrityError(f"Failed to load model.safetensors: {exc}") from exc
            self.weights_path = st_path
            self.weights_format = "safetensors"
        elif has_pt:
            try:
                state_dict = torch.load(pt_path, map_location="cpu", weights_only=True)
            except Exception as exc:
                raise CheckpointIntegrityError(f"Failed to load model.pt: {exc}") from exc
            self.weights_path = pt_path
            self.weights_format = "pytorch_pt"
        else:
            raise CheckpointIntegrityError(
                "Checkpoint contains only model.safetensors, which requires `pip install safetensors`."
            )

        if not isinstance(state_dict, dict) or not state_dict:
            raise CheckpointIntegrityError("Loaded state_dict is empty or not a tensor mapping.")

        self.checkpoint_sha256 = _sha256_file(self.weights_path)

        emb_w = state_dict.get("token_emb.weight")
        head_w = state_dict.get("lm_head.weight")
        if emb_w is None or not torch.is_tensor(emb_w):
            raise CheckpointIntegrityError("Missing 'token_emb.weight' tensor in checkpoint.")
        if tuple(emb_w.shape) != (int(self.cfg.vocab_size), int(self.cfg.d_model)):
            raise VocabularyMismatchError(
                f"token_emb.weight shape {tuple(emb_w.shape)} != expected ({self.cfg.vocab_size}, {self.cfg.d_model})"
            )
        if head_w is not None and torch.is_tensor(head_w):
            if tuple(head_w.shape) != (int(self.cfg.vocab_size), int(self.cfg.d_model)):
                raise VocabularyMismatchError(
                    f"lm_head.weight shape {tuple(head_w.shape)} != expected ({self.cfg.vocab_size}, {self.cfg.d_model})"
                )

        for name, tensor in state_dict.items():
            if not torch.is_tensor(tensor):
                raise CheckpointIntegrityError(f"Non-tensor entry '{name}' in checkpoint state_dict.")
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
                raise CheckpointIntegrityError(f"NaN or Inf detected in checkpoint tensor '{name}'.")

        model = GNNMTransformer(self.cfg)
        expected_keys = set(model.state_dict().keys())
        loaded_keys = set(state_dict.keys())
        if self.cfg.tie_embeddings and "lm_head.weight" not in loaded_keys and "token_emb.weight" in loaded_keys:
            state_dict = dict(state_dict)
            state_dict["lm_head.weight"] = state_dict["token_emb.weight"]
            loaded_keys = set(state_dict.keys())

        if loaded_keys != expected_keys:
            missing = sorted(expected_keys - loaded_keys)[:5]
            extra = sorted(loaded_keys - expected_keys)[:5]
            raise CheckpointIntegrityError(
                f"Checkpoint state_dict keys mismatch (missing={missing}, unexpected={extra})"
            )

        for k in expected_keys:
            exp_shape = tuple(model.state_dict()[k].shape)
            got_shape = tuple(state_dict[k].shape)
            if exp_shape != got_shape:
                raise CheckpointIntegrityError(
                    f"Tensor '{k}' shape mismatch: expected {exp_shape}, got {got_shape}"
                )

        model.load_state_dict(state_dict, strict=True)
        if self.cfg.tie_embeddings:
            model.lm_head.weight = model.token_emb.weight

        if self.device.startswith("cuda") and self.precision in ("bf16", "fp16"):
            target_dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
            model = model.to(device=self.device, dtype=target_dtype)
        else:
            model = model.to(device=self.device)
        if self.adapter_dir:
            from gajahmada_ai.gnnm.lora import load_lora_adapter

            self.adapter_info = load_lora_adapter(
                model,
                self.adapter_dir,
                strict_base_sha256=self.checkpoint_sha256 if self.strict_integrity else None,
            )
        model.eval()
        self.model = model
        self._is_loaded = True

    @property
    def is_loaded(self) -> bool:
        return bool(self._is_loaded and self.model is not None)

    def _ensure_loaded(self) -> GNNMTransformer:
        if not self._is_loaded or self.model is None:
            raise ModelNotLoadedError("BumbleCore model weights are not loaded in memory.")
        return self.model

    def encode_chat_messages(
        self,
        messages: Sequence[Dict[str, str]],
        add_generation_prompt: bool = True,
    ) -> List[int]:
        s_sys = self.tokenizer.special_to_id["<|sys|>"]
        s_usr = self.tokenizer.special_to_id["<|user|>"]
        s_ast = self.tokenizer.special_to_id["<|assistant|>"]
        eos_id = self.tokenizer.eos_id

        ids: List[int] = [self.tokenizer.bos_id]
        has_system = any((m.get("role") or "").lower() == "system" for m in messages)
        if not has_system:
            ids.append(s_sys)
            ids.extend(self.tokenizer.encode(self.DEFAULT_SYSTEM_PROMPT, add_bos=False, add_eos=False))

        for msg in messages:
            role = (msg.get("role") or "user").lower().strip()
            content = (msg.get("content") or "").strip()
            if role == "system":
                ids.append(s_sys)
                ids.extend(self.tokenizer.encode(content, add_bos=False, add_eos=False))
            elif role == "user":
                ids.append(s_usr)
                ids.extend(self.tokenizer.encode(content, add_bos=False, add_eos=False))
            elif role == "assistant":
                ids.append(s_ast)
                ids.extend(self.tokenizer.encode(content, add_bos=False, add_eos=False))
                ids.append(eos_id)

        if add_generation_prompt:
            ids.append(s_ast)
        return ids

    def forward_pass(
        self,
        prompt_or_ids: Union[str, List[int]],
        top_k_predictions: int = 5,
        return_logits: bool = False,
    ) -> Dict[str, Any]:
        model = self._ensure_loaded()
        t0 = time.perf_counter()
        if isinstance(prompt_or_ids, str):
            ids = self.tokenizer.encode(prompt_or_ids, add_bos=True, add_eos=False)
        else:
            ids = list(prompt_or_ids)
        if not ids:
            ids = [self.tokenizer.bos_id]
        ids = ids[-self.cfg.max_seq_len :]

        with self._semaphore, torch.no_grad(), self._autocast_ctx():
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            logits, _ = model.forward(x)
            logits_f32 = logits.float()
            is_finite = bool(torch.isfinite(logits_f32).all())
            last_probs = torch.softmax(logits_f32[0, -1], dim=-1)
            k = min(max(1, int(top_k_predictions)), last_probs.size(-1))
            vals, idxs = torch.topk(last_probs, k)
            top_preds = [
                {
                    "token_id": int(tid),
                    "token_text": self.tokenizer.decode([int(tid)], skip_special_tokens=False),
                    "probability": round(float(prob), 6),
                }
                for prob, tid in zip(vals.tolist(), idxs.tolist())
            ]

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
        out: Dict[str, Any] = {
            "model_id": self.cfg.name,
            "prompt_tokens": len(ids),
            "logits_shape": list(logits.shape),
            "vocab_size": int(logits.shape[-1]),
            "is_finite": is_finite,
            "device": self.device,
            "precision": self.precision,
            "top_next_tokens": top_preds,
            "latency_ms": elapsed_ms,
        }
        if return_logits:
            out["logits"] = logits_f32.cpu()
        return out

    def _prepare_prompt_ids(self, prompt_or_ids: Union[str, List[int]], max_new_tokens: int) -> List[int]:
        if isinstance(prompt_or_ids, str):
            ids = self.tokenizer.encode(prompt_or_ids, add_bos=True, add_eos=False)
        else:
            ids = list(prompt_or_ids)
        if not ids:
            ids = [self.tokenizer.bos_id]
        max_prompt = max(1, int(self.cfg.max_seq_len) - min(int(max_new_tokens), int(self.cfg.max_seq_len) // 2))
        if len(ids) > max_prompt:
            ids = [ids[0]] + ids[-(max_prompt - 1) :] if max_prompt > 1 else ids[-1:]
        return ids

    def generate_stream(
        self,
        prompt_or_ids: Union[str, List[int]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        stop_sequences: Optional[Sequence[str]] = None,
        stop_token_ids: Optional[Set[int]] = None,
        seed: Optional[int] = None,
        timeout_sec: Optional[float] = None,
    ) -> Iterator[Dict[str, Any]]:
        model = self._ensure_loaded()
        eff_max_new = int(max_new_tokens if max_new_tokens is not None else self.generation_defaults["max_new_tokens"])
        eff_max_new = max(1, min(eff_max_new, int(self.cfg.max_seq_len)))
        eff_temp = float(temperature if temperature is not None else self.generation_defaults["temperature"])
        eff_top_k = int(top_k if top_k is not None else self.generation_defaults["top_k"])
        eff_top_p = float(top_p if top_p is not None else self.generation_defaults.get("top_p", 1.0))
        eff_rep = float(
            repetition_penalty if repetition_penalty is not None else self.generation_defaults["repetition_penalty"]
        )

        stops_str = [s for s in (stop_sequences or ()) if s]
        max_stop_len = max((len(s) for s in stops_str), default=0)
        prompt_ids = self._prepare_prompt_ids(prompt_or_ids, eff_max_new)

        gen: Optional["torch.Generator"] = None
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))

        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending_text = ""
        comp_tokens = 0
        finish_reason = "length"
        t0 = time.perf_counter()

        extra_stops = set(stop_token_ids or ())
        for special_stop in ("<|user|>", "<|sys|>"):
            if special_stop in self.tokenizer.special_to_id:
                extra_stops.add(self.tokenizer.special_to_id[special_stop])

        with self._semaphore, torch.no_grad(), self._autocast_ctx():
            x = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            for idx, (tok_id, hit_stop_token) in enumerate(
                model.generate_stream_ids(
                    x,
                    max_new_tokens=eff_max_new,
                    temperature=eff_temp,
                    top_k=eff_top_k,
                    top_p=eff_top_p,
                    repetition_penalty=eff_rep,
                    eos_id=self.tokenizer.eos_id,
                    stop_token_ids=extra_stops,
                    generator=gen,
                )
            ):
                if timeout_sec is not None and (time.perf_counter() - t0) > float(timeout_sec):
                    raise InferenceTimeoutError(
                        f"Generation exceeded timeout of {timeout_sec}s after {comp_tokens} tokens."
                    )

                if hit_stop_token:
                    finish_reason = "eos"
                    break

                comp_tokens += 1
                if tok_id in self.tokenizer.id_to_special:
                    continue
                raw_bytes = self.tokenizer.vocab_bytes.get(tok_id, b"")
                piece = decoder.decode(raw_bytes, final=False)
                if not piece:
                    continue
                pending_text += piece

                matched_stop_pos: Optional[int] = None
                for seq in stops_str:
                    pos = pending_text.find(seq)
                    if pos != -1 and (matched_stop_pos is None or pos < matched_stop_pos):
                        matched_stop_pos = pos

                if matched_stop_pos is not None:
                    safe_emit = pending_text[:matched_stop_pos]
                    pending_text = ""
                    finish_reason = "stop_sequence"
                    if safe_emit:
                        yield {
                            "index": idx,
                            "token_id": tok_id,
                            "delta": safe_emit,
                            "done": False,
                            "finish_reason": None,
                        }
                    break

                holdback = max(0, max_stop_len - 1)
                if len(pending_text) > holdback:
                    emit_upto = len(pending_text) - holdback
                    chunk_txt = pending_text[:emit_upto]
                    pending_text = pending_text[emit_upto:]
                    yield {
                        "index": idx,
                        "token_id": tok_id,
                        "delta": chunk_txt,
                        "done": False,
                        "finish_reason": None,
                    }

        tail = decoder.decode(b"", final=True)
        pending_text += tail
        if stops_str:
            for seq in stops_str:
                pos = pending_text.find(seq)
                if pos != -1:
                    pending_text = pending_text[:pos]
                    finish_reason = "stop_sequence"
        if pending_text:
            yield {
                "index": comp_tokens,
                "token_id": None,
                "delta": pending_text,
                "done": False,
                "finish_reason": None,
            }

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
        tps = round(comp_tokens / max(elapsed_ms / 1000.0, 1e-6), 2)
        with self._stats_lock:
            self._requests_served += 1
            self._tokens_generated_total += comp_tokens
            self._total_latency_ms += elapsed_ms

        yield {
            "index": comp_tokens,
            "token_id": None,
            "delta": "",
            "done": True,
            "finish_reason": finish_reason,
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": comp_tokens,
                "total_tokens": len(prompt_ids) + comp_tokens,
            },
            "latency_ms": elapsed_ms,
            "tokens_per_sec": tps,
            "model_id": self.cfg.name,
            "checkpoint_sha256": self.checkpoint_sha256,
            "training_status": self.training_status,
        }

    def generate_detailed(
        self,
        prompt_or_ids: Union[str, List[int]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        stop_sequences: Optional[Sequence[str]] = None,
        stop_token_ids: Optional[Set[int]] = None,
        seed: Optional[int] = None,
        timeout_sec: Optional[float] = None,
    ) -> InferenceOutput:
        chunks: List[str] = []
        final_meta: Dict[str, Any] = {}
        for item in self.generate_stream(
            prompt_or_ids=prompt_or_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_sequences=stop_sequences,
            stop_token_ids=stop_token_ids,
            seed=seed,
            timeout_sec=timeout_sec,
        ):
            if item.get("delta"):
                chunks.append(item["delta"])
            if item.get("done"):
                final_meta = item

        usage = final_meta.get("usage") or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        return InferenceOutput(
            text="".join(chunks).strip(),
            prompt_tokens=int(usage["prompt_tokens"]),
            completion_tokens=int(usage["completion_tokens"]),
            total_tokens=int(usage["total_tokens"]),
            finish_reason=str(final_meta.get("finish_reason") or "length"),
            latency_ms=float(final_meta.get("latency_ms") or 0.0),
            tokens_per_sec=float(final_meta.get("tokens_per_sec") or 0.0),
            model_id=self.cfg.name,
            checkpoint_sha256=self.checkpoint_sha256,
            tokenizer_sha256=self.tokenizer_sha256,
            training_status=self.training_status,
            device=self.device,
            precision=self.precision,
            metadata={
                "weights_format": self.weights_format,
                "provenance": self.provenance,
            },
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.65,
        top_k: int = 30,
        repetition_penalty: float = 1.15,
        top_p: float = 1.0,
        stop_sequences: Optional[Sequence[str]] = None,
        seed: Optional[int] = None,
        timeout_sec: Optional[float] = None,
    ) -> str:
        return self.generate_detailed(
            prompt_or_ids=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_sequences=stop_sequences,
            seed=seed,
            timeout_sec=timeout_sec,
        ).text

    def chat(
        self,
        messages: Sequence[Dict[str, str]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        stop_sequences: Optional[Sequence[str]] = None,
        seed: Optional[int] = None,
        timeout_sec: Optional[float] = None,
    ) -> InferenceOutput:
        prompt_ids = self.encode_chat_messages(messages, add_generation_prompt=True)
        return self.generate_detailed(
            prompt_or_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_sequences=stop_sequences,
            seed=seed,
            timeout_sec=timeout_sec,
        )

    def chat_stream(
        self,
        messages: Sequence[Dict[str, str]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        stop_sequences: Optional[Sequence[str]] = None,
        seed: Optional[int] = None,
        timeout_sec: Optional[float] = None,
    ) -> Iterator[Dict[str, Any]]:
        prompt_ids = self.encode_chat_messages(messages, add_generation_prompt=True)
        return self.generate_stream(
            prompt_or_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_sequences=stop_sequences,
            seed=seed,
            timeout_sec=timeout_sec,
        )

    def resource_metrics(self) -> Dict[str, Any]:
        cpu_pct = 0.0
        ram_total_mb = 0.0
        ram_avail_mb = 0.0
        try:
            import psutil

            cpu_pct = float(psutil.cpu_percent(interval=None))
            vm = psutil.virtual_memory()
            ram_total_mb = round(vm.total / (1024 * 1024), 1)
            ram_avail_mb = round(vm.available / (1024 * 1024), 1)
        except Exception:
            pass

        gpu_info: Dict[str, Any] = {"cuda_available": bool(HAS_TORCH and torch.cuda.is_available())}
        if gpu_info["cuda_available"]:
            try:
                dev_idx = torch.cuda.current_device()
                props = torch.cuda.get_device_properties(dev_idx)
                gpu_info.update({
                    "gpu_name": props.name,
                    "vram_total_mb": round(props.total_memory / (1024 * 1024), 1),
                    "vram_allocated_mb": round(torch.cuda.memory_allocated(dev_idx) / (1024 * 1024), 1),
                    "vram_reserved_mb": round(torch.cuda.memory_reserved(dev_idx) / (1024 * 1024), 1),
                })
            except Exception:
                pass

        with self._stats_lock:
            reqs = self._requests_served
            toks = self._tokens_generated_total
            avg_lat = round(self._total_latency_ms / reqs, 2) if reqs > 0 else 0.0

        return {
            "is_loaded": self.is_loaded,
            "model_id": self.cfg.name if hasattr(self, "cfg") else None,
            "exact_parameters": self.cfg.estimate_parameters() if hasattr(self, "cfg") else 0,
            "vocab_size": self.tokenizer.vocab_size if hasattr(self, "tokenizer") else 0,
            "context_length": self.cfg.max_seq_len if hasattr(self, "cfg") else 0,
            "device": self.device,
            "precision": self.precision,
            "weights_format": self.weights_format,
            "checkpoint_dir": self.checkpoint_dir,
            "checkpoint_sha256": self.checkpoint_sha256,
            "config_sha256": self.config_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "training_status": self.training_status,
            "provenance": self.provenance,
            "transformers_auto_compatible": False,
            "vllm_compatible": False,
            "cpu_percent": cpu_pct,
            "system_ram_total_mb": ram_total_mb,
            "system_ram_available_mb": ram_avail_mb,
            "gpu": gpu_info,
            "requests_served": reqs,
            "tokens_generated_total": toks,
            "avg_latency_ms": avg_lat,
        }

    def unload(self) -> bool:
        with self._semaphore:
            self._is_loaded = False
            self.model = None
        gc.collect()
        if HAS_TORCH and torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True


class GNNMInferenceEngine(BumbleCoreInferenceRuntime):
    """Backward-compatible public alias for `BumbleCoreInferenceRuntime`."""

    pass
