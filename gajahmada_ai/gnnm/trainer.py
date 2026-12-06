"""
GajahMada Native Neural Model (GNNM) — Hardened Pretraining & SFT Engine (`GNNMTrainer`, Release 2.9).

Preserves 100% backward compatibility with existing callers while enforcing Release 2.6 + 2.9 integrity:
- True Token Accounting:
  Tracks `raw_input_tokens`, `valid_training_tokens` (non-padding), `loss_bearing_target_tokens`
  (`y != -100`), `tokens_consumed` (primary metric: non-padding tokens consumed by optimizer),
  `validation_tokens` (strictly excluded from training counters), `target_tokens`,
  `token_budget_remaining`, and `token_budget_reached`. Stops cleanly at `target_tokens`.
- SFT Learning Rate Correctness:
  Respects configured `sft_lr` / `self.lr` directly with ZERO hidden `max(..., 1e-4)` override.
- Atomic 20-Item Training-State Recovery (`gajahmada_ai.gnnm.recovery`):
  Saves & restores all 20 required checkpoint components atomically via staged temp directories +
  `fsync` + `checkpoint_manifest.json` SHA-256 verification + N-snapshot retention + mid-accumulation
  gradient recovery + O(1) stream/sampler byte-offset recovery, supporting explicit modes:
  `exact_resume`, `best_effort_resume`, and `weights_only_resume`.
"""

from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import importlib
import math
import os
import platform
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from gajahmada_ai.gnnm.config import GNNMConfig
from gajahmada_ai.gnnm.model import GNNMTransformer, HAS_TORCH, torch
from gajahmada_ai.gnnm.recovery import (
    CANONICAL_RESUME_MODES,
    CHECKPOINT_SCHEMA_VERSION,
    AtomicCheckpointManager,
    CheckpointRecoveryError,
    capture_all_rng_states,
    compute_architecture_fingerprint,
    extract_vocab_metadata,
    load_safetensors_state_dict,
    restore_all_rng_states,
    sha256_file,
)
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer


def _sha256_file(path: str) -> str:
    return sha256_file(path)


def _try_numpy():
    try:
        return importlib.import_module("numpy")
    except Exception:
        return None


class GNNMTrainer:
    """From-scratch causal language model & SFT trainer for GNNM / BumbleCore 300M."""

    def __init__(
        self,
        cfg: GNNMConfig,
        tokenizer: GNNMBPETokenizer,
        lr: float = 3e-4,
        weight_decay: float = 0.01,
        grad_clip: float = 1.0,
        device: Optional[str] = None,
        seed: Optional[int] = 42,
        precision: Optional[str] = None,
        min_lr_ratio: float = 0.1,
        provenance_hashes: Optional[Dict[str, str]] = None,
        keep_last_n_checkpoints: int = 3,
        stage: str = "pretraining",
        smoke_mode: bool = False,
    ):
        if not HAS_TORCH:
            raise ImportError("PyTorch (`torch`) is required to run GNNMTrainer. Install with: pip install torch")
        if cfg.vocab_size != tokenizer.vocab_size:
            if tokenizer.vocab_size > cfg.vocab_size:
                raise ValueError(
                    f"Tokenizer vocab_size ({tokenizer.vocab_size}) exceeds model cfg.vocab_size ({cfg.vocab_size})."
                )
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
            np_mod = _try_numpy()
            if np_mod is not None:
                np_mod.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        self.model = GNNMTransformer(cfg).to(self.device)
        self.lr = float(lr)
        self.min_lr_ratio = float(min_lr_ratio)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.precision = (precision or cfg.precision or "fp32").lower()
        if (
            self.device.startswith("cuda")
            and self.precision == "bf16"
            and hasattr(torch.cuda, "is_bf16_supported")
            and not torch.cuda.is_bf16_supported()
        ):
            self.precision = "fp16"
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, betas=(0.9, 0.95), weight_decay=self.weight_decay
        )
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=(self.device.startswith("cuda") and self.precision == "fp16"))
            if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
            else None
        )

        # Authoritative training, recovery & token accounting state
        self.global_step: int = 0
        self.epoch: int = 0
        self.dataset_cursor: int = 0
        self.scheduler_total_steps: int = 0
        self.scheduler_warmup_steps: int = 0
        self.last_lr: float = self.lr
        self.last_batch_size: int = 1
        self.last_grad_accum_steps: int = 1
        self.raw_input_tokens: int = 0
        self.valid_training_tokens: int = 0
        self.loss_bearing_target_tokens: int = 0
        self.tokens_consumed: int = 0  # Primary metric: non-padding tokens consumed by optimizer
        self.validation_tokens: int = 0  # Strictly separate from training counters
        self.target_tokens: Optional[int] = None
        self.token_budget_reached: bool = False
        self.provenance_hashes: Dict[str, str] = dict(provenance_hashes or {})
        self.base_checkpoint_sha256: str = str(self.provenance_hashes.get("base_checkpoint_sha256") or "FROM_SCRATCH")
        self.stage: str = str(stage)
        self.smoke_mode: bool = bool(smoke_mode)
        self.keep_last_n_checkpoints: int = max(1, int(keep_last_n_checkpoints))
        self.best_val_loss: Optional[float] = None
        self.loss_history: List[float] = []
        self.step_logs: List[Dict[str, Any]] = []

        # Mid-accumulation & stream recovery state
        self._active_stream_source: Optional[Any] = None
        self._restored_stream_state: Optional[Dict[str, Any]] = None
        self._grad_accum_state: Dict[str, Any] = {
            "in_progress": False,
            "micro_steps_completed": 0,
            "grad_accum_target": 1,
            "accum_loss": 0.0,
            "step_raw": 0,
            "step_valid": 0,
            "step_loss_bearing": 0,
        }
        self._pending_accumulated_grads: Optional[Dict[str, Any]] = None

    @property
    def tokens_processed(self) -> int:
        """Backward-compatible alias for primary consumed non-padding training tokens."""
        return self.tokens_consumed

    def token_accounting_snapshot(self) -> Dict[str, Any]:
        remaining = (
            max(0, self.target_tokens - self.tokens_consumed)
            if self.target_tokens is not None
            else None
        )
        return {
            "primary_metric": "tokens_consumed (non-padding training tokens consumed by optimizer)",
            "raw_input_tokens": self.raw_input_tokens,
            "valid_training_tokens": self.valid_training_tokens,
            "loss_bearing_target_tokens": self.loss_bearing_target_tokens,
            "tokens_consumed": self.tokens_consumed,
            "validation_tokens": self.validation_tokens,
            "target_tokens": self.target_tokens,
            "token_budget_remaining": remaining,
            "token_budget_reached": self.token_budget_reached,
        }

    def _compute_lr(self, step: int, total_steps: int, warmup_steps: int = 0) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return self.lr * float(step + 1) / float(warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
        return self.lr * (self.min_lr_ratio + (1.0 - self.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))

    def _amp_context(self):
        if self.device.startswith("cuda") and self.precision in ("bf16", "fp16"):
            dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
            return torch.amp.autocast(device_type="cuda", dtype=dtype)
        return nullcontext()

    def _build_stream_recovery_payload(self, stream_source: Optional[Any] = None) -> Dict[str, Any]:
        src = stream_source if stream_source is not None else self._active_stream_source
        if src is not None and hasattr(src, "get_recovery_state") and callable(src.get_recovery_state):
            st = dict(src.get_recovery_state())
            off = st.get("dataset_stream_offsets") or {}
            if "epoch" in off:
                self.epoch = int(off["epoch"])
            return st
        if isinstance(src, (list, tuple)):
            n_items = max(1, len(src))
            self.epoch = self.dataset_cursor // n_items
            return {
                "loader_type": "SequencePairs",
                "dataset_stream_offsets": {
                    "sequence_count": len(src),
                    "dataset_cursor": int(self.dataset_cursor),
                    "epoch": int(self.epoch),
                },
                "sampler_state": {
                    "mode": "deterministic_modulo",
                    "next_index": int(self.dataset_cursor % n_items),
                    "seed": self.seed,
                },
                "dataloader_state": {
                    "restorable": True,
                    "mode": "in_memory_sequence_pairs",
                    "batch_size": int(self.last_batch_size),
                },
            }
        if src is None:
            return {
                "loader_type": "CursorOnly",
                "dataset_stream_offsets": {
                    "dataset_cursor": int(self.dataset_cursor),
                    "epoch": int(self.epoch),
                },
                "sampler_state": {
                    "mode": "cursor_index",
                    "dataset_cursor": int(self.dataset_cursor),
                    "seed": self.seed,
                },
                "dataloader_state": {
                    "restorable": True,
                    "mode": "caller_managed_sequence_cursor",
                    "batch_size": int(self.last_batch_size),
                },
            }
        return {
            "loader_type": type(src).__name__,
            "dataset_stream_offsets": {
                "dataset_cursor": int(self.dataset_cursor),
                "epoch": int(self.epoch),
            },
            "sampler_state": {"seed": self.seed},
            "dataloader_state": {
                "restorable": False,
                "mode": "opaque_iterator",
                "reason": f"Iterator '{type(src).__name__}' does not implement get_recovery_state().",
            },
        }

    def train_steps(
        self,
        token_pairs: Any,
        steps: int = 100,
        batch_size: int = 8,
        grad_accum_steps: int = 1,
        warmup_steps: int = 0,
        target_tokens: Optional[int] = None,
        total_schedule_steps: Optional[int] = None,
        val_pairs: Optional[Any] = None,
        eval_interval: int = 0,
        checkpoint_dir: Optional[str] = None,
        checkpoint_interval: int = 0,
        on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_micro_step: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        is_sequence = isinstance(token_pairs, (list, tuple))
        if is_sequence and not token_pairs:
            raise ValueError("token_pairs is empty; build corpus and pack sequences first.")
        self._active_stream_source = token_pairs
        if not is_sequence and self._restored_stream_state is not None and hasattr(token_pairs, "load_recovery_state"):
            token_pairs.load_recovery_state(self._restored_stream_state)
            self._restored_stream_state = None
        stream_iter = None if is_sequence else iter(token_pairs)
        n_pairs = len(token_pairs) if is_sequence else 0
        self.model.train()
        t0 = time.perf_counter()
        grad_accum = max(1, int(grad_accum_steps))
        pad_id = self.tokenizer.pad_id

        if target_tokens is not None:
            self.target_tokens = int(target_tokens)
        if total_schedule_steps is not None:
            self.scheduler_total_steps = int(total_schedule_steps)
        elif self.scheduler_total_steps < self.global_step + steps:
            self.scheduler_total_steps = self.global_step + steps
        self.scheduler_warmup_steps = int(warmup_steps)
        self.last_batch_size = int(batch_size)
        self.last_grad_accum_steps = grad_accum

        step_losses: List[float] = []
        steps_executed = 0
        last_val: Optional[Dict[str, Any]] = None
        last_ckpt_path: Optional[str] = None
        last_lr_used = self.lr

        try:
            for _ in range(steps):
                if self.target_tokens is not None and self.tokens_consumed >= self.target_tokens:
                    self.token_budget_reached = True
                    break

                step_t0 = time.perf_counter()
                cur_step = self.global_step
                lr_now = self._compute_lr(cur_step, self.scheduler_total_steps, warmup_steps=self.scheduler_warmup_steps)
                last_lr_used = lr_now
                self.last_lr = lr_now
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr_now

                # Restore mid-accumulation state if resuming an interrupted accumulation cycle
                if self._grad_accum_state.get("in_progress") and self._pending_accumulated_grads is not None:
                    start_micro = int(self._grad_accum_state.get("micro_steps_completed", 0))
                    accum_loss = float(self._grad_accum_state.get("accum_loss", 0.0))
                    step_raw = int(self._grad_accum_state.get("step_raw", 0))
                    step_valid = int(self._grad_accum_state.get("step_valid", 0))
                    step_loss_bearing = int(self._grad_accum_state.get("step_loss_bearing", 0))
                    micro_executed = start_micro
                    self.optimizer.zero_grad(set_to_none=True)
                    for p_name, p in self.model.named_parameters():
                        if p_name in self._pending_accumulated_grads:
                            p.grad = self._pending_accumulated_grads[p_name].to(device=self.device, dtype=p.dtype).clone()
                    self._pending_accumulated_grads = None
                else:
                    start_micro = 0
                    self.optimizer.zero_grad(set_to_none=True)
                    accum_loss = 0.0
                    step_raw = 0
                    step_valid = 0
                    step_loss_bearing = 0
                    micro_executed = 0

                for _micro in range(start_micro, grad_accum):
                    if self.target_tokens is not None and (self.tokens_consumed + step_valid) >= self.target_tokens:
                        self.token_budget_reached = True
                        break

                    batch_x, batch_y = [], []
                    for _b in range(batch_size):
                        remaining = (
                            self.target_tokens - (self.tokens_consumed + step_valid)
                            if self.target_tokens is not None
                            else None
                        )
                        if remaining is not None and remaining <= 0:
                            self.token_budget_reached = True
                            break

                        if is_sequence:
                            x, y = token_pairs[self.dataset_cursor % n_pairs]
                            self.epoch = (self.dataset_cursor + 1) // n_pairs
                        else:
                            try:
                                x, y = next(stream_iter)
                            except StopIteration:
                                break
                            if hasattr(token_pairs, "_epoch"):
                                self.epoch = int(token_pairs._epoch)
                        self.dataset_cursor += 1
                        sample_non_pad = sum(1 for tok in x if tok != pad_id)

                        # Zero-overshoot exact trimming when remaining budget < sample_non_pad
                        if remaining is not None and sample_non_pad > remaining:
                            x_trim: List[int] = []
                            y_trim: List[int] = []
                            kept = 0
                            for tx, ty in zip(x, y):
                                if tx != pad_id and kept < remaining:
                                    x_trim.append(tx)
                                    y_trim.append(ty)
                                    kept += 1
                                else:
                                    x_trim.append(pad_id)
                                    y_trim.append(-100)
                            x, y = x_trim, y_trim
                            sample_non_pad = kept

                        sample_loss_bearing = sum(1 for tok in y if tok != -100)
                        if sample_non_pad == 0 or sample_loss_bearing == 0:
                            continue

                        batch_x.append(x)
                        batch_y.append(y)
                        step_raw += len(x)
                        step_valid += sample_non_pad
                        step_loss_bearing += sample_loss_bearing

                    if not batch_x:
                        break

                    x_t = torch.tensor(batch_x, dtype=torch.long, device=self.device)
                    y_t = torch.tensor(batch_y, dtype=torch.long, device=self.device)

                    with self._amp_context():
                        _, loss = self.model(x_t, targets=y_t)
                        scaled_loss = loss / grad_accum
                    if self.scaler is not None and self.scaler.is_enabled():
                        self.scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    accum_loss += float(loss.item())
                    micro_executed += 1

                    self._grad_accum_state = {
                        "in_progress": micro_executed < grad_accum,
                        "micro_steps_completed": micro_executed,
                        "grad_accum_target": grad_accum,
                        "accum_loss": accum_loss,
                        "step_raw": step_raw,
                        "step_valid": step_valid,
                        "step_loss_bearing": step_loss_bearing,
                    }
                    if on_micro_step is not None:
                        on_micro_step(dict(self._grad_accum_state))

                if micro_executed == 0:
                    break

                # Normalize loss by actual micro-batches executed (handles partial final batch)
                if micro_executed != grad_accum:
                    scale_fix = float(grad_accum) / float(micro_executed)
                    for p in self.model.parameters():
                        if p.grad is not None:
                            p.grad.mul_(scale_fix)
                avg_step_loss = accum_loss / micro_executed

                if self.scaler is not None and self.scaler.is_enabled():
                    self.scaler.unscale_(self.optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip))
                if not math.isfinite(avg_step_loss) or not math.isfinite(grad_norm):
                    raise FloatingPointError(f"Non-finite training state at step {cur_step}: loss={avg_step_loss}, grad_norm={grad_norm}")

                if self.scaler is not None and self.scaler.is_enabled():
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                # Clear mid-accumulation state upon completing optimizer step
                self._grad_accum_state = {
                    "in_progress": False,
                    "micro_steps_completed": 0,
                    "grad_accum_target": grad_accum,
                    "accum_loss": 0.0,
                    "step_raw": 0,
                    "step_valid": 0,
                    "step_loss_bearing": 0,
                }

                self.global_step += 1
                steps_executed += 1
                self.raw_input_tokens += step_raw
                self.valid_training_tokens += step_valid
                self.loss_bearing_target_tokens += step_loss_bearing
                self.tokens_consumed += step_valid
                if self.target_tokens is not None and self.tokens_consumed >= self.target_tokens:
                    self.token_budget_reached = True

                step_dur = max(1e-6, time.perf_counter() - step_t0)
                loss_val = round(avg_step_loss, 5)
                self.loss_history.append(loss_val)
                if (self.device.startswith("cuda") or steps >= 20) and (
                    steps_executed == 1 or steps_executed % 10 == 0 or steps_executed == steps
                ):
                    print(
                        f"[step {self.global_step} | {steps_executed}/{steps}] "
                        f"loss={loss_val:.4f} lr={self.optimizer.param_groups[0]['lr']:.2e} "
                        f"tokens={self.tokens_consumed:,} ({step_dur:.1f}s/step)",
                        flush=True,
                    )
                step_losses.append(loss_val)

                gpu_mem_mb = 0.0
                peak_mem_mb = 0.0
                if self.device.startswith("cuda") and torch.cuda.is_available():
                    gpu_mem_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
                    peak_mem_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

                if val_pairs is not None and eval_interval > 0 and (self.global_step % eval_interval == 0):
                    last_val = self.evaluate_loss(val_pairs)
                    if last_val.get("val_loss") is not None:
                        v_l = float(last_val["val_loss"])
                        if self.best_val_loss is None or v_l < self.best_val_loss:
                            self.best_val_loss = v_l
                    self.model.train()

                if checkpoint_dir and checkpoint_interval > 0 and (self.global_step % checkpoint_interval == 0):
                    last_ckpt_path = self.save_resumable_checkpoint(
                        checkpoint_dir,
                        metrics={"step": self.global_step, "loss": loss_val},
                        stream_source=token_pairs,
                    )

                log_entry = {
                    "global_step": self.global_step,
                    "train_loss": loss_val,
                    "val_loss": last_val.get("val_loss") if last_val else None,
                    "lr": round(lr_now, 10),
                    "grad_norm": round(grad_norm, 5),
                    "tokens_consumed": self.tokens_consumed,
                    "tokens_per_sec": round(step_valid / step_dur, 1),
                    "samples_per_sec": round((batch_size * micro_executed) / step_dur, 2),
                    "gpu_memory_mb": gpu_mem_mb,
                    "peak_memory_mb": peak_mem_mb,
                    "checkpoint_id": last_ckpt_path,
                }
                self.step_logs.append(log_entry)
                if on_step is not None:
                    on_step(log_entry)
        except KeyboardInterrupt:
            if checkpoint_dir:
                self.save_resumable_checkpoint(
                    os.path.join(checkpoint_dir, "emergency_interrupt"),
                    metrics={"interrupted_at_step": self.global_step},
                    stream_source=token_pairs,
                )
            raise

        elapsed = round(time.perf_counter() - t0, 3)
        data_tel = token_pairs.telemetry() if hasattr(token_pairs, "telemetry") else None
        return {
            "model_name": self.cfg.name,
            "device": self.device,
            "precision": self.precision,
            "steps": steps_executed,
            "global_step": self.global_step,
            "epoch": self.epoch,
            "grad_accum_steps": grad_accum,
            "configured_lr": self.lr,
            "last_optimizer_lr": round(last_lr_used, 10),
            "tokens_processed": self.tokens_consumed,
            "token_accounting": self.token_accounting_snapshot(),
            "data_telemetry": data_tel,
            "tokens_per_sec": round(self.tokens_consumed / max(1e-6, elapsed), 1),
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "initial_loss": step_losses[0] if step_losses else None,
            "final_loss": step_losses[-1] if step_losses else None,
            "best_val_loss": self.best_val_loss,
            "last_validation": last_val,
            "elapsed_sec": elapsed,
        }

    def evaluate_loss(
        self,
        val_pairs: Any,
        max_batches: int = 16,
    ) -> Dict[str, Any]:
        """
        Compute validation cross-entropy loss and perplexity without updating weights
        or mutating PyTorch RNG state. Validation tokens are tracked separately and
        NEVER added to training token counters.
        """
        if not val_pairs:
            return {
                "status": "UNAVAILABLE",
                "val_loss": None,
                "perplexity": None,
                "samples_evaluated": 0,
                "validation_tokens": 0,
                "error": "Validation dataset is empty; cannot compute authentic validation metrics.",
            }
        # Preserve CPU/CUDA RNG around validation so eval_interval never perturbs training determinism
        cpu_rng_before = torch.get_rng_state()
        cuda_rng_before = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        self.model.eval()
        total_loss = 0.0
        count = 0
        val_toks = 0
        pad_id = self.tokenizer.pad_id
        try:
            with torch.no_grad():
                for idx_v, (x, y) in enumerate(val_pairs):
                    if idx_v >= max_batches:
                        break
                    if all(t == -100 for t in y):
                        continue
                    x_t = torch.tensor([x], dtype=torch.long, device=self.device)
                    y_t = torch.tensor([y], dtype=torch.long, device=self.device)
                    _, loss = self.model(x_t, targets=y_t)
                    if loss is not None and math.isfinite(float(loss.item())):
                        total_loss += float(loss.item())
                        count += 1
                        val_toks += sum(1 for tok in x if tok != pad_id)
        finally:
            torch.set_rng_state(cpu_rng_before)
            if cuda_rng_before is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(cuda_rng_before)

        if count == 0:
            return {
                "status": "INVALID_VALIDATION_DATA",
                "val_loss": None,
                "perplexity": None,
                "samples_evaluated": 0,
                "validation_tokens": 0,
                "error": "No finite non-masked validation samples available.",
            }
        self.validation_tokens += val_toks
        avg_loss = total_loss / count
        ppl = math.exp(min(avg_loss, 20.0))
        return {
            "status": "COMPUTED",
            "val_loss": round(avg_loss, 5),
            "perplexity": round(ppl, 3),
            "samples_evaluated": count,
            "validation_tokens": val_toks,
        }

    def train_sft(
        self,
        sft_pairs: Any,
        steps: int = 40,
        batch_size: int = 4,
        sft_lr: Optional[float] = None,
        grad_accum_steps: int = 1,
        warmup_steps: int = 0,
        target_tokens: Optional[int] = None,
        total_schedule_steps: Optional[int] = None,
        val_pairs: Optional[Any] = None,
        eval_interval: int = 0,
        checkpoint_dir: Optional[str] = None,
        checkpoint_interval: int = 0,
        on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """
        Supervised Fine-Tuning (SFT) stage with prompt-masked CE loss (`ignore_index=-100`).
        Respects `sft_lr` if explicitly provided, otherwise uses `self.lr` directly —
        NEVER silently clamps `5e-5` upward to `1e-4`.
        """
        orig_lr = self.lr
        orig_stage = self.stage
        effective_lr = float(sft_lr) if sft_lr is not None else float(self.lr)
        self.lr = effective_lr
        self.stage = "sft"
        for pg in self.optimizer.param_groups:
            pg["lr"] = effective_lr
        try:
            res = self.train_steps(
                sft_pairs,
                steps=steps,
                batch_size=batch_size,
                grad_accum_steps=grad_accum_steps,
                warmup_steps=warmup_steps,
                target_tokens=target_tokens,
                total_schedule_steps=total_schedule_steps,
                val_pairs=val_pairs,
                eval_interval=eval_interval,
                checkpoint_dir=checkpoint_dir,
                checkpoint_interval=checkpoint_interval,
                on_step=on_step,
            )
            res["stage"] = "sft_instruction_tuning"
            res["configured_sft_lr"] = effective_lr
            return res
        finally:
            self.lr = orig_lr
            self.stage = orig_stage

    def initialize_weights_from_checkpoint(self, checkpoint_dir: str) -> Dict[str, Any]:
        """
        Initialize model weights from a pretrained checkpoint WITHOUT restoring the
        pretraining optimizer, scheduler horizon, dataset cursor, or token counters.
        Used for clean `pretraining -> sft` stage transition (`weights_only_resume` semantics).
        """
        pt_path = os.path.join(checkpoint_dir, "model.pt")
        st_path = os.path.join(checkpoint_dir, "model.safetensors")
        if os.path.isfile(pt_path):
            state_dict = torch.load(pt_path, map_location=self.device, weights_only=True)
            base_sha = _sha256_file(pt_path)
        elif os.path.isfile(st_path):
            state_dict = load_safetensors_state_dict(st_path, device=self.device)
            base_sha = _sha256_file(st_path)
        else:
            raise FileNotFoundError(f"Pretrained base weights not found in: {checkpoint_dir}")
        self.model.load_state_dict(state_dict, strict=True)
        # Ensure fresh SFT optimizer & counters
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, betas=(0.9, 0.95), weight_decay=self.weight_decay
        )
        self.global_step = 0
        self.epoch = 0
        self.dataset_cursor = 0
        self.raw_input_tokens = 0
        self.valid_training_tokens = 0
        self.loss_bearing_target_tokens = 0
        self.tokens_consumed = 0
        self.validation_tokens = 0
        self.token_budget_reached = False
        self.loss_history = []
        self.base_checkpoint_sha256 = base_sha
        self.provenance_hashes["base_checkpoint_sha256"] = base_sha
        return {
            "initialized_from": checkpoint_dir,
            "base_checkpoint_sha256": base_sha,
            "initialization_mode": "PRETRAINED_WEIGHTS_ONLY_FRESH_SFT_OPTIMIZER",
            "recovery_mode": "weights_only_resume",
        }

    def save_checkpoint(
        self,
        output_dir: str,
        metrics: Optional[Dict[str, Any]] = None,
        export_safetensors: bool = False,
    ) -> str:
        """Atomic weight-only inference checkpoint save (`exact_resumable=False`)."""
        mgr = AtomicCheckpointManager(output_dir, keep_last_n=self.keep_last_n_checkpoints)
        sd = self.model.state_dict()
        arch_fp = compute_architecture_fingerprint(self.cfg, sd)
        meta = dict(metrics or {})
        meta["global_step"] = self.global_step
        meta["tokens_processed"] = self.tokens_consumed
        meta["token_accounting"] = self.token_accounting_snapshot()
        meta["provenance_hashes"] = dict(self.provenance_hashes)

        item_flags = {
            "model_state_dict": True,
            "model_config": True,
            "tokenizer_files_and_config": True,
            "vocabulary_metadata": True,
            "optimizer_state": False,
            "scheduler_state": False,
            "grad_scaler_state": False,
            "global_step": True,
            "epoch_or_stream_position": False,
            "tokens_processed": True,
            "gradient_accumulation_state": False,
            "rng_states": False,
            "dataset_stream_offsets": False,
            "sampler_state": False,
            "dataloader_state": False,
            "training_config": False,
            "dataset_manifest_hash": bool(self.provenance_hashes.get("dataset_manifest_sha256")),
            "base_checkpoint_hash": True,
            "architecture_fingerprint": True,
            "checkpoint_version_and_timestamp": True,
        }
        mgr.save_atomic_checkpoint(
            global_step=self.global_step,
            model_state_dict=sd,
            cfg=self.cfg,
            tokenizer=self.tokenizer,
            trainer_state=None,
            stream_state=None,
            metrics=meta,
            item_completeness=item_flags,
            provenance={
                **self.provenance_hashes,
                "base_checkpoint_sha256": self.base_checkpoint_sha256,
            },
            architecture_fingerprint=arch_fp,
            export_safetensors=export_safetensors,
        )
        return output_dir

    def save_resumable_checkpoint(
        self,
        output_dir: str,
        metrics: Optional[Dict[str, Any]] = None,
        stream_source: Optional[Any] = None,
        export_safetensors: bool = False,
    ) -> str:
        """
        Save a complete 20-item resumable training checkpoint atomically via staging directory +
        `fsync` + `checkpoint_manifest.json` SHA-256 verification + N-snapshot retention.
        """
        mgr = AtomicCheckpointManager(output_dir, keep_last_n=self.keep_last_n_checkpoints)
        sd = self.model.state_dict()
        arch_fp = compute_architecture_fingerprint(self.cfg, sd)
        rng_bundle = capture_all_rng_states()
        stream_payload = self._build_stream_recovery_payload(stream_source=stream_source)

        grad_accum_payload = dict(self._grad_accum_state)
        accum_grads_tensors: Optional[Dict[str, Any]] = None
        if grad_accum_payload.get("in_progress"):
            accum_grads_tensors = {
                name: p.grad.detach().cpu().clone()
                for name, p in self.model.named_parameters()
                if p.grad is not None
            }

        training_cfg_snapshot = {
            "lr": self.lr,
            "min_lr_ratio": self.min_lr_ratio,
            "weight_decay": self.weight_decay,
            "grad_clip": self.grad_clip,
            "batch_size": self.last_batch_size,
            "grad_accum_steps": self.last_grad_accum_steps,
            "warmup_steps": self.scheduler_warmup_steps,
            "total_schedule_steps": self.scheduler_total_steps,
            "target_tokens": self.target_tokens,
            "precision": self.precision,
            "stage": self.stage,
            "smoke_mode": self.smoke_mode,
            "seed": self.seed,
        }
        scaler_enabled = bool(self.scaler is not None and self.scaler.is_enabled())
        scaler_payload = {
            "enabled": scaler_enabled,
            "state_dict": self.scaler.state_dict() if scaler_enabled else {},
        }
        provenance_full = {
            "config_sha256": str(self.provenance_hashes.get("config_sha256") or arch_fp["spec_sha256"]),
            "dataset_manifest_sha256": str(self.provenance_hashes.get("dataset_manifest_sha256") or "UNSPECIFIED"),
            "tokenizer_sha256": str(self.provenance_hashes.get("tokenizer_sha256") or extract_vocab_metadata(self.tokenizer)["vocab_sha256"]),
            "base_checkpoint_sha256": str(self.base_checkpoint_sha256 or "FROM_SCRATCH"),
        }
        created_at = datetime.now(timezone.utc).isoformat()

        state: Dict[str, Any] = {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "created_at": created_at,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state": {
                "base_lr": self.lr,
                "min_lr_ratio": self.min_lr_ratio,
                "warmup_steps": self.scheduler_warmup_steps,
                "total_steps": self.scheduler_total_steps,
                "last_lr": self.last_lr,
                "step_index": self.global_step,
            },
            "grad_scaler": scaler_payload,
            "scaler_state_dict": scaler_payload["state_dict"] if scaler_enabled else None,
            "hardware_topology": {
                "device": self.device,
                "precision": self.precision,
                "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                "grad_accum_steps": self.last_grad_accum_steps,
            },
            "training_config": training_cfg_snapshot,
            "global_step": self.global_step,
            "epoch": self.epoch,
            "dataset_cursor": self.dataset_cursor,
            "scheduler_total_steps": self.scheduler_total_steps,
            "raw_input_tokens": self.raw_input_tokens,
            "valid_training_tokens": self.valid_training_tokens,
            "loss_bearing_target_tokens": self.loss_bearing_target_tokens,
            "tokens_consumed": self.tokens_consumed,
            "validation_tokens": self.validation_tokens,
            "target_tokens": self.target_tokens,
            "token_budget_reached": self.token_budget_reached,
            "best_val_loss": self.best_val_loss,
            "gradient_accumulation_state": grad_accum_payload,
            "accumulated_grads": accum_grads_tensors,
            "rng_states": rng_bundle,
            "provenance_hashes": dict(self.provenance_hashes),
            "resolved_provenance": provenance_full,
            "architecture_fingerprint": arch_fp,
            "loss_history": list(self.loss_history),
            "seed": self.seed,
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
        }

        meta = dict(metrics or {})
        meta["global_step"] = self.global_step
        meta["epoch"] = self.epoch
        meta["tokens_processed"] = self.tokens_consumed
        meta["token_accounting"] = self.token_accounting_snapshot()
        meta["provenance_hashes"] = dict(self.provenance_hashes)

        dataloader_restorable = bool(stream_payload.get("dataloader_state", {}).get("restorable", True))
        item_flags = {
            "model_state_dict": True,
            "model_config": True,
            "tokenizer_files_and_config": True,
            "vocabulary_metadata": True,
            "optimizer_state": True,
            "scheduler_state": True,
            "grad_scaler_state": True,
            "global_step": True,
            "epoch_or_stream_position": True,
            "tokens_processed": True,
            "gradient_accumulation_state": True,
            "rng_states": True,
            "dataset_stream_offsets": True,
            "sampler_state": True,
            "dataloader_state": dataloader_restorable,
            "training_config": True,
            "dataset_manifest_hash": True,
            "base_checkpoint_hash": True,
            "architecture_fingerprint": True,
            "checkpoint_version_and_timestamp": True,
        }

        mgr.save_atomic_checkpoint(
            global_step=self.global_step,
            model_state_dict=sd,
            cfg=self.cfg,
            tokenizer=self.tokenizer,
            trainer_state=state,
            stream_state=stream_payload,
            metrics=meta,
            item_completeness=item_flags,
            provenance=provenance_full,
            architecture_fingerprint=arch_fp,
            export_safetensors=export_safetensors,
        )
        return output_dir

    def exact_resume(
        self,
        checkpoint_dir: str,
        *,
        expected_dataset_hash: Optional[str] = None,
        expected_tokenizer_hash: Optional[str] = None,
        expected_config_hash: Optional[str] = None,
        expected_target_tokens: Optional[int] = None,
        stream_source: Optional[Any] = None,
        fallback_to_previous: bool = False,
    ) -> Dict[str, Any]:
        """Strictly verify and restore all 20 training-state items; fail closed on any drift."""
        return self.resume_from_checkpoint(
            checkpoint_dir,
            expected_dataset_hash=expected_dataset_hash,
            expected_tokenizer_hash=expected_tokenizer_hash,
            expected_config_hash=expected_config_hash,
            expected_target_tokens=expected_target_tokens,
            allow_resume_mismatch=False,
            mode="exact_resume",
            stream_source=stream_source,
            fallback_to_previous=fallback_to_previous,
        )

    def best_effort_resume(
        self,
        checkpoint_dir: str,
        *,
        expected_dataset_hash: Optional[str] = None,
        expected_tokenizer_hash: Optional[str] = None,
        expected_config_hash: Optional[str] = None,
        expected_target_tokens: Optional[int] = None,
        allow_resume_mismatch: bool = True,
        stream_source: Optional[Any] = None,
        fallback_to_previous: bool = True,
    ) -> Dict[str, Any]:
        """Restore maximum available state across environment/optimizer/stream drift and document limitations."""
        return self.resume_from_checkpoint(
            checkpoint_dir,
            expected_dataset_hash=expected_dataset_hash,
            expected_tokenizer_hash=expected_tokenizer_hash,
            expected_config_hash=expected_config_hash,
            expected_target_tokens=expected_target_tokens,
            allow_resume_mismatch=allow_resume_mismatch,
            mode="best_effort_resume",
            stream_source=stream_source,
            fallback_to_previous=fallback_to_previous,
        )

    def weights_only_resume(
        self,
        checkpoint_dir: str,
        *,
        expected_tokenizer_hash: Optional[str] = None,
        fallback_to_previous: bool = True,
    ) -> Dict[str, Any]:
        """Load verified model weights only with fresh optimizer, scheduler, RNG, and step=0."""
        return self.resume_from_checkpoint(
            checkpoint_dir,
            expected_tokenizer_hash=expected_tokenizer_hash,
            allow_resume_mismatch=True,
            mode="weights_only_resume",
            fallback_to_previous=fallback_to_previous,
        )

    def resume_from_checkpoint(
        self,
        checkpoint_dir: str,
        expected_dataset_hash: Optional[str] = None,
        expected_tokenizer_hash: Optional[str] = None,
        expected_config_hash: Optional[str] = None,
        expected_target_tokens: Optional[int] = None,
        allow_resume_mismatch: bool = False,
        *,
        mode: Optional[str] = None,
        stream_source: Optional[Any] = None,
        fallback_to_previous: bool = True,
    ) -> Dict[str, Any]:
        """
        Restore model, optimizer, scheduler, GradScaler, dataset stream/sampler, token counters,
        mid-accumulation gradients, and RNG states with SHA-256 integrity verification.

        Explicit `mode` values: `exact_resume`, `best_effort_resume`, `weights_only_resume`.
        When `mode=None` (legacy callers), preserves backward-compatible `resume_mode` labels
        (`EXACT_STATE_RESTORED` / `APPROXIMATE_ENVIRONMENT_CHANGED` / `OVERRIDE_OR_WEIGHTS_ONLY`)
        while always populating canonical `recovery_mode`.
        """
        if mode is not None and mode not in CANONICAL_RESUME_MODES:
            raise ValueError(f"Invalid resume mode '{mode}'; expected one of {CANONICAL_RESUME_MODES}.")

        if not os.path.isdir(checkpoint_dir):
            raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

        mgr = AtomicCheckpointManager(checkpoint_dir, keep_last_n=self.keep_last_n_checkpoints)
        resolved = mgr.resolve_recoverable_checkpoint(allow_fallback=fallback_to_previous)
        active_dir = resolved["resolved_dir"]
        ckpt_manifest = resolved["manifest"]
        ckpt_real = os.path.realpath(active_dir)

        pt_path = os.path.join(active_dir, "model.pt")
        st_path = os.path.join(active_dir, "model.safetensors")
        has_pt = os.path.isfile(pt_path) and os.path.realpath(pt_path).startswith(ckpt_real + os.sep)
        has_st = os.path.isfile(st_path) and os.path.realpath(st_path).startswith(ckpt_real + os.sep)
        if not has_pt and not has_st:
            raise FileNotFoundError(f"Checkpoint weights not found in {active_dir}")

        # 1. Verify Model Architecture Compatibility BEFORE loading weights
        cfg_file = os.path.join(active_dir, "config.json")
        if os.path.isfile(cfg_file):
            saved_cfg = GNNMConfig.load(cfg_file)
            cur_arch = compute_architecture_fingerprint(self.cfg)
            saved_arch = compute_architecture_fingerprint(saved_cfg)
            if cur_arch["spec_sha256"] != saved_arch["spec_sha256"]:
                raise CheckpointRecoveryError(
                    "INCOMPATIBLE_ARCHITECTURE",
                    f"Checkpoint architecture spec ({saved_arch['spec']}) != trainer architecture ({cur_arch['spec']}).",
                    details={"saved": saved_arch["spec"], "current": cur_arch["spec"]},
                )

        # 2. Verify Tokenizer & Vocabulary Compatibility
        tok_file = os.path.join(active_dir, "tokenizer.json")
        mismatches: List[str] = []
        limitations: List[str] = []
        if os.path.isfile(tok_file):
            saved_tok = GNNMBPETokenizer.load(tok_file)
            if saved_tok.vocab_size != self.tokenizer.vocab_size or saved_tok.pad_id != self.tokenizer.pad_id:
                raise CheckpointRecoveryError(
                    "INCOMPATIBLE_TOKENIZER",
                    f"Checkpoint tokenizer (vocab={saved_tok.vocab_size}, pad={saved_tok.pad_id}) != "
                    f"current tokenizer (vocab={self.tokenizer.vocab_size}, pad={self.tokenizer.pad_id}).",
                )
            cur_vocab_sha = extract_vocab_metadata(self.tokenizer)["vocab_sha256"]
            saved_vocab_sha = extract_vocab_metadata(saved_tok)["vocab_sha256"]
            if cur_vocab_sha != saved_vocab_sha:
                if mode == "exact_resume" or not allow_resume_mismatch:
                    raise CheckpointRecoveryError(
                        "INCOMPATIBLE_TOKENIZER",
                        "Tokenizer vocabulary mapping SHA-256 differs from checkpoint tokenizer.",
                    )
                mismatches.append("TOKENIZER_VOCAB_MISMATCH")

        # 3. Load Model Weights (strict shape & finite check)
        if has_pt:
            try:
                state_dict = torch.load(pt_path, map_location=self.device, weights_only=True)
            except Exception as exc:
                raise CheckpointRecoveryError("CORRUPT_WEIGHTS", f"Failed loading model.pt: {exc}") from exc
            weights_sha = _sha256_file(pt_path)
        else:
            state_dict = load_safetensors_state_dict(st_path, device=self.device)
            weights_sha = _sha256_file(st_path)

        for t_name, tensor in state_dict.items():
            if hasattr(tensor, "is_floating_point") and tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
                raise CheckpointRecoveryError("NON_FINITE_WEIGHTS", f"Checkpoint tensor '{t_name}' contains NaN or Inf.")
        try:
            self.model.load_state_dict(state_dict, strict=True)
        except Exception as exc:
            raise CheckpointRecoveryError("INCOMPATIBLE_ARCHITECTURE", f"State dict shape mismatch: {exc}") from exc

        # 4. Handle explicit `weights_only_resume` cleanly (never claim exact resume!)
        if mode == "weights_only_resume":
            if expected_tokenizer_hash and os.path.isfile(tok_file):
                actual_tok_sha = _sha256_file(tok_file)
                if expected_tokenizer_hash != actual_tok_sha and not allow_resume_mismatch:
                    raise CheckpointRecoveryError("TOKENIZER_HASH_MISMATCH", "Tokenizer SHA-256 mismatch.")
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=self.lr, betas=(0.9, 0.95), weight_decay=self.weight_decay
            )
            self.global_step = 0
            self.epoch = 0
            self.dataset_cursor = 0
            self.raw_input_tokens = 0
            self.valid_training_tokens = 0
            self.loss_bearing_target_tokens = 0
            self.tokens_consumed = 0
            self.validation_tokens = 0
            self.token_budget_reached = False
            self.loss_history = []
            self.base_checkpoint_sha256 = weights_sha
            self.provenance_hashes["base_checkpoint_sha256"] = weights_sha
            return {
                "resumed_from": active_dir,
                "used_fallback_snapshot": resolved["used_fallback_snapshot"],
                "fallback_reason": resolved["fallback_reason"],
                "resume_mode": "weights_only_resume",
                "recovery_mode": "weights_only_resume",
                "legacy_resume_mode": "OVERRIDE_OR_WEIGHTS_ONLY",
                "exact_resumable": False,
                "checkpoint_sha256": weights_sha,
                "global_step": 0,
                "dataset_cursor": 0,
                "tokens_consumed": 0,
                "scheduler_state": {
                    "total_steps": self.scheduler_total_steps,
                    "warmup_steps": self.scheduler_warmup_steps,
                    "last_lr": self.lr,
                },
                "optimizer_restored": False,
                "stream_restored": False,
                "rng_restored": [],
                "mismatches": mismatches,
                "limitations": ["WEIGHTS_ONLY_FRESH_OPTIMIZER_AND_COUNTERS"],
                "environment_warnings": [],
            }

        # 5. Load Trainer State (`trainer_state.pt`)
        trainer_state_path = os.path.join(active_dir, "trainer_state.pt")
        t_state: Dict[str, Any] = {}
        if os.path.isfile(trainer_state_path):
            if not os.path.realpath(trainer_state_path).startswith(ckpt_real + os.sep):
                raise CheckpointRecoveryError(
                    "SYMLINK_ESCAPE", "Refusing to load trainer_state.pt outside checkpoint directory."
                )
            try:
                t_state = torch.load(trainer_state_path, map_location=self.device, weights_only=True)
            except Exception as exc:
                if os.environ.get("GAJAHMADA_STRICT_SAFE_TORCH_LOAD", "0").strip() == "1" or (
                    ckpt_manifest and ckpt_manifest.get("checkpoint_schema_version") == CHECKPOINT_SCHEMA_VERSION
                ):
                    raise CheckpointRecoveryError(
                        "CORRUPT_TRAINER_STATE",
                        f"trainer_state.pt failed safe deserialization: {exc}",
                    ) from exc
                t_state = torch.load(trainer_state_path, map_location=self.device, weights_only=False)
        elif mode == "exact_resume":
            raise CheckpointRecoveryError(
                "MISSING_TRAINER_STATE",
                f"exact_resume requires trainer_state.pt, which is missing in {active_dir}.",
            )

        # 6. Verify Provenance & Budget Hashes
        saved_hashes = t_state.get("provenance_hashes") or {}
        if expected_dataset_hash and saved_hashes.get("dataset_manifest_sha256") and expected_dataset_hash != saved_hashes["dataset_manifest_sha256"]:
            mismatches.append("DATASET_MANIFEST_HASH_MISMATCH")
        if expected_tokenizer_hash and saved_hashes.get("tokenizer_sha256") and expected_tokenizer_hash != saved_hashes["tokenizer_sha256"]:
            mismatches.append("TOKENIZER_HASH_MISMATCH")
        if expected_config_hash and saved_hashes.get("config_sha256") and expected_config_hash != saved_hashes["config_sha256"]:
            mismatches.append("CONFIG_HASH_MISMATCH")
        saved_target = t_state.get("target_tokens")
        if expected_target_tokens is not None and saved_target is not None and int(expected_target_tokens) != int(saved_target):
            mismatches.append(f"TARGET_TOKENS_MISMATCH(saved={saved_target},requested={expected_target_tokens})")
        if mismatches and (mode == "exact_resume" or not allow_resume_mismatch):
            raise CheckpointRecoveryError(
                "PROVENANCE_MISMATCH",
                f"Refusing silent resume due to provenance/budget mismatch: {mismatches}. "
                "Pass allow_resume_mismatch=True (or best_effort_resume) explicitly to override.",
                details={"mismatches": mismatches},
            )

        # 7. Check Hardware / Software Environment Drift
        env_warnings: List[str] = []
        saved_topo = t_state.get("hardware_topology") or {}
        if saved_topo:
            if saved_topo.get("device") and saved_topo["device"] != self.device:
                env_warnings.append(f"DEVICE_CHANGED({saved_topo['device']}->{self.device})")
            if saved_topo.get("precision") and saved_topo["precision"] != self.precision:
                env_warnings.append(f"PRECISION_CHANGED({saved_topo['precision']}->{self.precision})")
        if t_state.get("torch_version") and t_state["torch_version"] != torch.__version__:
            env_warnings.append(f"TORCH_VERSION_CHANGED({t_state['torch_version']}->{torch.__version__})")

        # 8. Restore Optimizer, Scheduler, Counters, GradScaler, Mid-Accumulation, and RNG
        restored_optimizer = False
        restored_rng: List[str] = []
        if t_state:
            opt_sd = t_state.get("optimizer_state_dict")
            if opt_sd is not None:
                try:
                    self.optimizer.load_state_dict(opt_sd)
                    restored_optimizer = True
                except Exception as exc:
                    if mode == "exact_resume" or not allow_resume_mismatch:
                        raise CheckpointRecoveryError(
                            "OPTIMIZER_INCOMPATIBLE", f"Optimizer state incompatible: {exc}"
                        ) from exc
                    limitations.append(f"OPTIMIZER_LOAD_SKIPPED:{exc}")
            elif mode == "exact_resume":
                raise CheckpointRecoveryError(
                    "MISSING_OPTIMIZER_STATE", "exact_resume requires optimizer_state_dict in trainer_state.pt."
                )
            else:
                limitations.append("MISSING_OPTIMIZER_STATE")

            self.global_step = int(t_state.get("global_step", 0))
            self.epoch = int(t_state.get("epoch", 0))
            self.dataset_cursor = int(t_state.get("dataset_cursor", 0))
            sched_st = t_state.get("scheduler_state") or {}
            if sched_st.get("base_lr") is not None:
                self.lr = float(sched_st["base_lr"])
            if sched_st.get("min_lr_ratio") is not None:
                self.min_lr_ratio = float(sched_st["min_lr_ratio"])
            self.scheduler_total_steps = int(sched_st.get("total_steps", t_state.get("scheduler_total_steps", 0)))
            self.scheduler_warmup_steps = int(sched_st.get("warmup_steps", 0))
            self.last_lr = float(sched_st.get("last_lr", self.lr))
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.last_lr

            self.raw_input_tokens = int(t_state.get("raw_input_tokens", 0))
            self.valid_training_tokens = int(t_state.get("valid_training_tokens", 0))
            self.loss_bearing_target_tokens = int(t_state.get("loss_bearing_target_tokens", 0))
            self.tokens_consumed = int(t_state.get("tokens_consumed", t_state.get("tokens_processed", 0)))
            self.validation_tokens = int(t_state.get("validation_tokens", 0))
            if t_state.get("target_tokens") is not None:
                self.target_tokens = int(t_state["target_tokens"])
            self.token_budget_reached = bool(t_state.get("token_budget_reached", False))
            self.best_val_loss = t_state.get("best_val_loss")
            self.loss_history = list(t_state.get("loss_history", []))
            resolved_prov = t_state.get("resolved_provenance") or {}
            if resolved_prov.get("base_checkpoint_sha256"):
                self.base_checkpoint_sha256 = str(resolved_prov["base_checkpoint_sha256"])

            # Mid-accumulation gradient state
            ga_st = t_state.get("gradient_accumulation_state")
            if isinstance(ga_st, dict) and ga_st.get("in_progress"):
                self._grad_accum_state = dict(ga_st)
                self._pending_accumulated_grads = t_state.get("accumulated_grads")

            # RNG states (v2 weights_only-safe bundle + v1 legacy fallback)
            if isinstance(t_state.get("rng_states"), dict):
                restored_rng, rng_warns = restore_all_rng_states(t_state["rng_states"])
                env_warnings.extend(rng_warns)
            else:
                if t_state.get("python_rng_state") is not None:
                    random.setstate(t_state["python_rng_state"])
                    restored_rng.append("python")
                if t_state.get("torch_rng_state") is not None:
                    torch.set_rng_state(t_state["torch_rng_state"].cpu())
                    restored_rng.append("torch_cpu")
                if t_state.get("cuda_rng_state_all") is not None and torch.cuda.is_available():
                    try:
                        torch.cuda.set_rng_state_all(t_state["cuda_rng_state_all"])
                        restored_rng.append("torch_cuda")
                    except Exception:
                        env_warnings.append("CUDA_RNG_RESTORE_FAILED")
                np_mod = _try_numpy()
                if t_state.get("numpy_rng_state") is not None and np_mod is not None:
                    np_mod.random.set_state(t_state["numpy_rng_state"])
                    restored_rng.append("numpy")

            scaler_dict = None
            if isinstance(t_state.get("grad_scaler"), dict) and t_state["grad_scaler"].get("enabled"):
                scaler_dict = t_state["grad_scaler"].get("state_dict")
            elif t_state.get("scaler_state_dict") is not None:
                scaler_dict = t_state["scaler_state_dict"]
            if scaler_dict and self.scaler is not None and self.scaler.is_enabled():
                self.scaler.load_state_dict(scaler_dict)
        else:
            limitations.append("TRAINER_STATE_MISSING_WEIGHTS_ONLY_FALLBACK")

        # 9. Restore Dataset Stream / Sampler / DataLoader State
        stream_restored = False
        stream_path = os.path.join(active_dir, "stream_state.json")
        if os.path.isfile(stream_path):
            with open(stream_path, "r", encoding="utf-8") as sf:
                import json

                stream_obj = json.load(sf)
            dl_restorable = bool(stream_obj.get("dataloader_state", {}).get("restorable", True))
            if not dl_restorable:
                limitations.append(
                    str(stream_obj.get("dataloader_state", {}).get("reason") or "DATALOADER_NOT_EXACT_RESTORABLE")
                )
            target_stream = stream_source if stream_source is not None else self._active_stream_source
            if target_stream is not None and hasattr(target_stream, "load_recovery_state"):
                try:
                    target_stream.load_recovery_state(stream_obj)
                    stream_restored = True
                except CheckpointRecoveryError:
                    if mode == "exact_resume" or not allow_resume_mismatch:
                        raise
                    limitations.append("STREAM_STATE_MISMATCH_CURSOR_FALLBACK")
            else:
                self._restored_stream_state = stream_obj
                stream_restored = dl_restorable

        # 10. Enforce strict `exact_resume` vs `best_effort_resume` classification
        if mode == "exact_resume":
            if ckpt_manifest and not bool(ckpt_manifest.get("exact_resumable", False)):
                raise CheckpointRecoveryError(
                    "NOT_EXACT_RESUMABLE",
                    f"Checkpoint manifest marks exact_resumable=False (missing={ckpt_manifest.get('missing_exact_items')}, limitations={limitations}).",
                )
            if env_warnings or limitations or not restored_optimizer:
                raise CheckpointRecoveryError(
                    "ENVIRONMENT_OR_STATE_DRIFT",
                    f"exact_resume requires identical environment and complete state; found env_warnings={env_warnings}, limitations={limitations}.",
                )

        if not restored_optimizer:
            legacy_mode = "OVERRIDE_OR_WEIGHTS_ONLY"
            canonical_mode = "weights_only_resume" if not t_state else "best_effort_resume"
        elif mismatches:
            legacy_mode = "OVERRIDE_OR_WEIGHTS_ONLY"
            canonical_mode = "best_effort_resume"
        elif env_warnings or limitations or resolved["used_fallback_snapshot"]:
            legacy_mode = "APPROXIMATE_ENVIRONMENT_CHANGED"
            canonical_mode = "best_effort_resume"
        else:
            legacy_mode = "EXACT_STATE_RESTORED"
            canonical_mode = "exact_resume"

        effective_resume_mode = canonical_mode if mode is not None else legacy_mode
        return {
            "resumed_from": active_dir,
            "used_fallback_snapshot": resolved["used_fallback_snapshot"],
            "fallback_reason": resolved["fallback_reason"],
            "resume_mode": effective_resume_mode,
            "recovery_mode": canonical_mode,
            "legacy_resume_mode": legacy_mode,
            "exact_resumable": canonical_mode == "exact_resume",
            "checkpoint_sha256": weights_sha,
            "global_step": self.global_step,
            "epoch": self.epoch,
            "dataset_cursor": self.dataset_cursor,
            "tokens_consumed": self.tokens_consumed,
            "scheduler_state": {
                "total_steps": self.scheduler_total_steps,
                "warmup_steps": self.scheduler_warmup_steps,
                "last_lr": self.last_lr,
            },
            "optimizer_restored": restored_optimizer,
            "stream_restored": stream_restored,
            "rng_restored": restored_rng,
            "mismatches": mismatches,
            "limitations": limitations,
            "environment_warnings": env_warnings,
        }
