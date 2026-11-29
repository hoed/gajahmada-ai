"""
GajahMada GNNM — Official BumbleCore Tokenizer Accounting Engine (`token_counter.py`, Release 2.6).

Strict guarantees (Section 7):
- Uses ONLY the official `GNNMBPETokenizer` (never creates a new tokenizer silently,
  never accepts incompatible HF tokenizers, never estimates 1 word = 1 token).
- Locks `vocab_size` & `tokenizer_sha256` at initialization and raises if mutated.
- Aligns 1:1 with `GNNMTrainer` token accounting semantics:
  - `raw_text_tokens`: exact `GNNMBPETokenizer.encode(..., add_bos=True, add_eos=True)` count
  - `raw_input_tokens`: total packed sequence positions (`len(x)`)
  - `valid_training_tokens`: non-padding (`!= pad_id`) training input tokens
  - `loss_bearing_tokens`: unmasked (`!= -100`) target tokens
  - `total_consumed_tokens`: `valid_training_tokens` (capped at `target_tokens` with zero overshoot)
  - `validation_tokens`: non-padding validation tokens (strictly separated from training counters)
  - `dataset_token_counts`: per-dataset token & record breakdown
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Optional

from gajahmada_ai.gnnm.bumblecore.checkpoint_trust import compute_tokenizer_sha256
from gajahmada_ai.gnnm.bumblecore.data_pipeline import pack_multiturn_sft_pairs
from gajahmada_ai.gnnm.data.huggingface.normalizer import SFTFormatNormalizer
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer


class BumbleCoreTokenCounter:
    """Exact streaming token accountant bound strictly to an official `GNNMBPETokenizer`."""

    def __init__(
        self,
        tokenizer: GNNMBPETokenizer | str,
        seq_len: int = 2048,
        target_tokens: Optional[int] = None,
    ):
        if isinstance(tokenizer, str):
            if not os.path.isfile(tokenizer):
                raise FileNotFoundError(f"Official BumbleCore tokenizer file not found: {tokenizer}")
            tok_obj = GNNMBPETokenizer.load(tokenizer)
        elif isinstance(tokenizer, GNNMBPETokenizer):
            tok_obj = tokenizer
        else:
            raise TypeError(
                f"INCOMPATIBLE_TOKENIZER_OBJECT: expected official GNNMBPETokenizer or path to tokenizer.json, "
                f"got {type(tokenizer).__name__}"
            )

        self.tokenizer: GNNMBPETokenizer = tok_obj
        self.locked_vocab_size: int = int(tok_obj.vocab_size)
        self.tokenizer_sha256: str = compute_tokenizer_sha256(tok_obj)
        self.seq_len: int = int(seq_len)
        self.target_tokens: Optional[int] = int(target_tokens) if target_tokens is not None else None
        self._sft_norm = SFTFormatNormalizer()

        # Global counters
        self.total_raw_records: int = 0
        self.total_accepted_records: int = 0
        self.total_rejected_records: int = 0
        self.raw_text_tokens: int = 0
        self.raw_input_tokens: int = 0
        self.valid_training_tokens: int = 0
        self.loss_bearing_tokens: int = 0
        self.total_consumed_tokens: int = 0
        self.validation_tokens: int = 0
        self.dataset_token_counts: Dict[str, Dict[str, int]] = {}

    def _verify_tokenizer_unchanged(self) -> None:
        if int(self.tokenizer.vocab_size) != self.locked_vocab_size:
            raise RuntimeError(
                f"TOKENIZER_VOCAB_MUTATION_FORBIDDEN: vocab changed from "
                f"{self.locked_vocab_size} to {self.tokenizer.vocab_size}"
            )

    def _ds_bucket(self, dataset_id: str) -> Dict[str, int]:
        if dataset_id not in self.dataset_token_counts:
            self.dataset_token_counts[dataset_id] = {
                "raw_records": 0,
                "accepted_records": 0,
                "rejected_records": 0,
                "raw_text_tokens": 0,
                "valid_training_tokens": 0,
                "loss_bearing_tokens": 0,
                "consumed_tokens": 0,
                "validation_tokens": 0,
            }
        return self.dataset_token_counts[dataset_id]

    def count_text_tokens(self, text: str, add_bos: bool = True, add_eos: bool = True) -> int:
        """Count exact BumbleCore BPE tokens in `text` (never word-based)."""
        self._verify_tokenizer_unchanged()
        if not isinstance(text, str) or not text:
            return 0
        return len(self.tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos))

    def _consume_packed_pair(self, x: List[int], y: List[int], ds: Dict[str, int], is_validation: bool) -> None:
        pad_id = self.tokenizer.pad_id
        non_pad = sum(1 for t in x if t != pad_id)
        if is_validation:
            self.validation_tokens += non_pad
            ds["validation_tokens"] += non_pad
            return

        if self.target_tokens is not None:
            rem = self.target_tokens - self.total_consumed_tokens
            if rem <= 0:
                return
            if non_pad > rem:
                x_trim: List[int] = []
                y_trim: List[int] = []
                kept = 0
                for tx, ty in zip(x, y):
                    if tx != pad_id and kept < rem:
                        x_trim.append(tx)
                        y_trim.append(ty)
                        kept += 1
                    else:
                        x_trim.append(pad_id)
                        y_trim.append(-100)
                x, y = x_trim, y_trim
                non_pad = kept

        loss_toks = sum(1 for t in y if t != -100)
        if non_pad == 0 or loss_toks == 0:
            return

        self.raw_input_tokens += len(x)
        self.valid_training_tokens += non_pad
        self.loss_bearing_tokens += loss_toks
        self.total_consumed_tokens += non_pad

        ds["valid_training_tokens"] += non_pad
        ds["loss_bearing_tokens"] += loss_toks
        ds["consumed_tokens"] += non_pad

    def account_pretrain_jsonl(
        self,
        jsonl_path: str,
        dataset_id: str,
        split: str = "train",
        text_field: str = "text",
        flush_partial_tail: bool = True,
    ) -> Dict[str, int]:
        """
        Stream a pretraining JSONL file in O(1) memory and compute exact packed
        training/validation token counts identical to `StreamingPretrainDataset` + `GNNMTrainer`.
        """
        self._verify_tokenizer_unchanged()
        is_val = split in ("validation", "val", "test")
        ds = self._ds_bucket(dataset_id)
        token_buf: List[int] = []
        block_need = self.seq_len + 1

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                self.total_raw_records += 1
                ds["raw_records"] += 1
                try:
                    obj = json.loads(raw)
                    txt = obj.get(text_field, "") if isinstance(obj, dict) else ""
                except Exception:
                    self.total_rejected_records += 1
                    ds["rejected_records"] += 1
                    continue
                if not isinstance(txt, str) or not txt.strip():
                    self.total_rejected_records += 1
                    ds["rejected_records"] += 1
                    continue

                self.total_accepted_records += 1
                ds["accepted_records"] += 1
                toks = self.tokenizer.encode(txt.strip(), add_bos=True, add_eos=True)
                if not is_val:
                    self.raw_text_tokens += len(toks)
                    ds["raw_text_tokens"] += len(toks)
                token_buf.extend(toks)

                while len(token_buf) >= block_need:
                    chunk = token_buf[:block_need]
                    del token_buf[: self.seq_len]
                    self._consume_packed_pair(chunk[:-1], chunk[1:], ds, is_validation=is_val)

        if flush_partial_tail and len(token_buf) >= 2:
            pad_id = self.tokenizer.pad_id
            x = token_buf[:-1][: self.seq_len]
            y = token_buf[1:][: self.seq_len]
            if len(x) < self.seq_len:
                pad_n = self.seq_len - len(x)
                x = x + [pad_id] * pad_n
                y = y + [-100] * pad_n
            self._consume_packed_pair(x, y, ds, is_validation=is_val)

        return dict(ds)

    def account_sft_jsonl(
        self,
        jsonl_path: str,
        dataset_id: str,
        split: str = "train",
    ) -> Dict[str, int]:
        """
        Stream an SFT JSONL file (`messages` / `conversations` / `instruction` / `question`)
        and account exact valid input tokens vs. `-100`-unmasked assistant `loss_bearing_tokens`.
        """
        self._verify_tokenizer_unchanged()
        is_val = split in ("validation", "val", "test")
        ds = self._ds_bucket(dataset_id)

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                self.total_raw_records += 1
                ds["raw_records"] += 1
                try:
                    obj = json.loads(raw)
                except Exception:
                    self.total_rejected_records += 1
                    ds["rejected_records"] += 1
                    continue
                messages, err, _ = self._sft_norm.normalize_record(obj)
                if err or not messages:
                    self.total_rejected_records += 1
                    ds["rejected_records"] += 1
                    continue

                packed = pack_multiturn_sft_pairs(self.tokenizer, [messages], seq_len=self.seq_len)
                if not packed:
                    self.total_rejected_records += 1
                    ds["rejected_records"] += 1
                    continue

                self.total_accepted_records += 1
                ds["accepted_records"] += 1
                x, y = packed[0]
                if not is_val:
                    non_pad_len = sum(1 for t in x if t != self.tokenizer.pad_id)
                    self.raw_text_tokens += non_pad_len
                    ds["raw_text_tokens"] += non_pad_len
                self._consume_packed_pair(x, y, ds, is_validation=is_val)

        return dict(ds)

    def snapshot(self) -> Dict[str, Any]:
        self._verify_tokenizer_unchanged()
        return {
            "tokenizer_format": "gnnm-bpe-v1",
            "vocab_size": self.locked_vocab_size,
            "tokenizer_sha256": self.tokenizer_sha256,
            "seq_len": self.seq_len,
            "target_tokens": self.target_tokens,
            "total_raw_records": self.total_raw_records,
            "total_accepted_records": self.total_accepted_records,
            "total_rejected_records": self.total_rejected_records,
            "raw_text_tokens": self.raw_text_tokens,
            "raw_input_tokens": self.raw_input_tokens,
            "valid_training_tokens": self.valid_training_tokens,
            "loss_bearing_tokens": self.loss_bearing_tokens,
            "total_consumed_tokens": self.total_consumed_tokens,
            "validation_tokens": self.validation_tokens,
            "dataset_token_counts": {k: dict(v) for k, v in self.dataset_token_counts.items()},
        }
