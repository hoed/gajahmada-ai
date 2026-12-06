"""
GajahMada GNNM BumbleCore 300M — True Streaming Training Engine (Release 2.9, Exact Stream Recovery).

Provides bounded-memory, lazy-tokenizing, deterministic streaming loaders for large
pretraining and multi-turn SFT JSONL datasets with O(1) byte-offset & shuffle-buffer
recovery (`get_recovery_state()` / `load_recovery_state()`):
- `StreamingPretrainDataset`: binary-offset JSONL reader -> lazy tokenization with BOS/EOS ->
  streaming fixed-length sequence packing -> bounded deterministic shuffle buffer ->
  O(1) byte-offset + residual-token-buffer + shuffle-buffer RNG state recovery.
- `StreamingSFTDataset`: binary-offset JSONL conversation reader -> role/format validation ->
  assistant-only `-100` loss masking -> bounded shuffle buffer -> O(1) exact recovery.

NEVER loads the full corpus into RAM.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import psutil

from gajahmada_ai.gnnm.bumblecore.data_pipeline import pack_multiturn_sft_pairs
from gajahmada_ai.gnnm.recovery import (
    CheckpointRecoveryError,
    deserialize_python_rng,
    serialize_python_rng,
)
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer

_VALID_SFT_ROLES = {"system", "user", "assistant"}


def _current_rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


def _file_head_tail_fingerprint(path: str) -> Dict[str, Any]:
    size = os.path.getsize(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(min(65536, size)))
        if size > 65536:
            f.seek(max(0, size - 65536))
            h.update(f.read(65536))
    return {"size_bytes": size, "head_tail_sha256": h.hexdigest()}


class StreamingPretrainDataset:
    """
    Bounded-memory streaming pretraining sequence generator with O(1) exact state recovery.
    Yields `(input_ids, target_ids)` causal LM blocks of exact length `seq_len`.
    """

    def __init__(
        self,
        jsonl_path: str,
        tokenizer: GNNMBPETokenizer,
        seq_len: int = 2048,
        text_field: str = "text",
        shuffle_buffer_size: int = 64,
        seed: int = 42,
        skip_sequences: int = 0,
        cycle: bool = True,
    ):
        if not os.path.isfile(jsonl_path):
            raise FileNotFoundError(f"Streaming pretrain dataset not found: {jsonl_path}")
        self.jsonl_path = jsonl_path
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.text_field = text_field
        self.shuffle_buffer_size = max(1, int(shuffle_buffer_size))
        self.seed = int(seed)
        self.skip_sequences = max(0, int(skip_sequences))
        self.cycle = bool(cycle)

        self.initial_ram_mb: float = _current_rss_mb()
        self.peak_ram_mb: float = self.initial_ram_mb
        self.records_read: int = 0
        self.records_accepted: int = 0
        self.sequences_yielded: int = 0
        self.tokens_yielded: int = 0
        self.data_loading_sec: float = 0.0

        # Live pull-based stream & sampler state (capturable at any step/micro-step boundary)
        self._epoch: int = 0
        self._byte_offset: int = 0
        self._line_index: int = 0
        self._yielded_in_epoch: bool = False
        self._raw_exhausted: bool = False
        self._token_buf: List[int] = []
        self._shuffle_buf: List[Tuple[List[int], List[int]]] = []
        self._rng: random.Random = random.Random(self.seed)
        self._pending_restored_state: Optional[Dict[str, Any]] = None

    def get_recovery_state(self) -> Dict[str, Any]:
        fp = _file_head_tail_fingerprint(self.jsonl_path)
        return {
            "loader_type": "StreamingPretrainDataset",
            "dataset_stream_offsets": {
                "jsonl_basename": os.path.basename(self.jsonl_path),
                "file_size_bytes": fp["size_bytes"],
                "file_head_tail_sha256": fp["head_tail_sha256"],
                "epoch": int(self._epoch),
                "byte_offset": int(self._byte_offset),
                "line_index": int(self._line_index),
                "yielded_in_epoch": bool(self._yielded_in_epoch),
                "raw_exhausted": bool(self._raw_exhausted),
                "residual_token_buffer": [int(t) for t in self._token_buf],
                "records_read": int(self.records_read),
                "records_accepted": int(self.records_accepted),
                "sequences_yielded": int(self.sequences_yielded),
                "tokens_yielded": int(self.tokens_yielded),
            },
            "sampler_state": {
                "seed": int(self.seed),
                "shuffle_buffer_size": int(self.shuffle_buffer_size),
                "cycle": bool(self.cycle),
                "seq_len": int(self.seq_len),
                "shuffle_rng_state": serialize_python_rng(self._rng.getstate()),
                "buffered_pairs": [
                    [[int(a) for a in x], [int(b) for b in y]] for (x, y) in self._shuffle_buf
                ],
            },
            "dataloader_state": {
                "restorable": True,
                "mode": "stateful_byte_offset_streaming",
                "num_workers": 0,
            },
        }

    def load_recovery_state(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("loader_type") != "StreamingPretrainDataset":
            raise CheckpointRecoveryError(
                "INCOMPATIBLE_STREAM_STATE",
                f"Expected StreamingPretrainDataset state, got {state.get('loader_type') if isinstance(state, dict) else type(state)}",
            )
        offsets = state.get("dataset_stream_offsets") or {}
        sampler = state.get("sampler_state") or {}
        fp = _file_head_tail_fingerprint(self.jsonl_path)
        if int(offsets.get("file_size_bytes", -1)) != fp["size_bytes"] or offsets.get("file_head_tail_sha256") != fp["head_tail_sha256"]:
            raise CheckpointRecoveryError(
                "DATASET_STREAM_CHANGED",
                f"Underlying pretrain JSONL {self.jsonl_path} changed since checkpoint was saved.",
            )
        if int(sampler.get("seq_len", self.seq_len)) != self.seq_len:
            raise CheckpointRecoveryError(
                "STREAM_SEQ_LEN_MISMATCH",
                f"Saved stream seq_len={sampler.get('seq_len')} != current seq_len={self.seq_len}.",
            )
        self._pending_restored_state = state

    def __iter__(self) -> Iterator[Tuple[List[int], List[int]]]:
        block_need = self.seq_len + 1
        fh: Optional[Any] = None

        if self._pending_restored_state is not None:
            st = self._pending_restored_state
            self._pending_restored_state = None
            off = st["dataset_stream_offsets"]
            smp = st["sampler_state"]
            self._epoch = int(off["epoch"])
            self._byte_offset = int(off["byte_offset"])
            self._line_index = int(off.get("line_index", 0))
            self._yielded_in_epoch = bool(off["yielded_in_epoch"])
            self._raw_exhausted = bool(off["raw_exhausted"])
            self._token_buf = [int(t) for t in off["residual_token_buffer"]]
            self.records_read = int(off.get("records_read", 0))
            self.records_accepted = int(off.get("records_accepted", 0))
            self.sequences_yielded = int(off.get("sequences_yielded", 0))
            self.tokens_yielded = int(off.get("tokens_yielded", 0))
            self._rng = random.Random(self.seed)
            self._rng.setstate(deserialize_python_rng(smp["shuffle_rng_state"]))
            self._shuffle_buf = [
                ([int(a) for a in pair[0]], [int(b) for b in pair[1]])
                for pair in smp.get("buffered_pairs", [])
            ]
            skipped = self.skip_sequences  # Already positioned at exact byte/buffer offset
        else:
            self._epoch = 0
            self._byte_offset = 0
            self._line_index = 0
            self._yielded_in_epoch = False
            self._raw_exhausted = False
            self._token_buf = []
            self._shuffle_buf = []
            self._rng = random.Random(self.seed)
            skipped = 0

        def _next_raw_pair() -> Optional[Tuple[List[int], List[int]]]:
            nonlocal fh
            while len(self._token_buf) < block_need:
                if self._raw_exhausted:
                    return None
                if fh is None:
                    fh = open(self.jsonl_path, "rb")
                    if self._byte_offset > 0:
                        fh.seek(self._byte_offset)
                raw_bytes = fh.readline()
                if not raw_bytes:
                    fh.close()
                    fh = None
                    if self.cycle and self._yielded_in_epoch:
                        self._epoch += 1
                        self._byte_offset = 0
                        self._line_index = 0
                        self._yielded_in_epoch = False
                        continue
                    self._raw_exhausted = True
                    if not self.cycle and len(self._token_buf) >= 2:
                        pad_id = self.tokenizer.pad_id
                        x = self._token_buf[:-1][: self.seq_len]
                        y = self._token_buf[1:][: self.seq_len]
                        self._token_buf = []
                        if len(x) < self.seq_len:
                            pad_n = self.seq_len - len(x)
                            x = x + [pad_id] * pad_n
                            y = y + [-100] * pad_n
                        return (x, y)
                    self._token_buf = []
                    return None

                self._byte_offset = fh.tell()
                self._line_index += 1
                t0 = time.perf_counter()
                raw = raw_bytes.decode("utf-8", errors="replace").strip()
                if not raw:
                    continue
                self.records_read += 1
                try:
                    obj = json.loads(raw)
                    txt = obj.get(self.text_field, "") if isinstance(obj, dict) else ""
                except Exception:
                    continue
                if not isinstance(txt, str) or not txt.strip():
                    continue
                self.records_accepted += 1
                toks = self.tokenizer.encode(txt.strip(), add_bos=True, add_eos=True)
                self._token_buf.extend(toks)
                self.data_loading_sec += time.perf_counter() - t0

            chunk = self._token_buf[:block_need]
            del self._token_buf[: self.seq_len]
            self._yielded_in_epoch = True
            return (chunk[:-1], chunk[1:])

        try:
            while True:
                if self.shuffle_buffer_size <= 1:
                    out = _next_raw_pair()
                    if out is None:
                        break
                else:
                    while not self._raw_exhausted and len(self._shuffle_buf) < self.shuffle_buffer_size:
                        pair = _next_raw_pair()
                        if pair is None:
                            break
                        self._shuffle_buf.append(pair)
                    if not self._shuffle_buf:
                        break
                    idx = self._rng.randrange(len(self._shuffle_buf))
                    out = self._shuffle_buf.pop(idx)

                if skipped < self.skip_sequences:
                    skipped += 1
                    continue
                self.sequences_yielded += 1
                self.tokens_yielded += sum(1 for t in out[0] if t != self.tokenizer.pad_id)
                if self.sequences_yielded % 32 == 0:
                    self.peak_ram_mb = max(self.peak_ram_mb, _current_rss_mb())
                yield out
            self.peak_ram_mb = max(self.peak_ram_mb, _current_rss_mb())
        finally:
            if fh is not None:
                fh.close()

    def telemetry(self) -> Dict[str, Any]:
        return {
            "loader": "StreamingPretrainDataset",
            "initial_ram_mb": self.initial_ram_mb,
            "peak_ram_mb": self.peak_ram_mb,
            "ram_delta_mb": round(max(0.0, self.peak_ram_mb - self.initial_ram_mb), 2),
            "records_read": self.records_read,
            "records_accepted": self.records_accepted,
            "sequences_yielded": self.sequences_yielded,
            "tokens_yielded": self.tokens_yielded,
            "epoch": self._epoch,
            "byte_offset": self._byte_offset,
            "data_loading_sec": round(self.data_loading_sec, 4),
            "tokens_per_sec": round(self.tokens_yielded / max(1e-6, self.data_loading_sec), 1),
        }


class StreamingSFTDataset:
    """
    Bounded-memory streaming multi-turn SFT JSONL dataset with O(1) exact state recovery.
    Validates message roles and applies strict assistant-only `-100` loss masking.
    """

    def __init__(
        self,
        jsonl_path: str,
        tokenizer: GNNMBPETokenizer,
        seq_len: int = 2048,
        shuffle_buffer_size: int = 32,
        seed: int = 42,
        skip_sequences: int = 0,
        cycle: bool = True,
    ):
        if not os.path.isfile(jsonl_path):
            raise FileNotFoundError(f"Streaming SFT dataset not found: {jsonl_path}")
        self.jsonl_path = jsonl_path
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.shuffle_buffer_size = max(1, int(shuffle_buffer_size))
        self.seed = int(seed)
        self.skip_sequences = max(0, int(skip_sequences))
        self.cycle = bool(cycle)

        self.initial_ram_mb: float = _current_rss_mb()
        self.peak_ram_mb: float = self.initial_ram_mb
        self.records_read: int = 0
        self.records_accepted: int = 0
        self.sequences_yielded: int = 0
        self.tokens_yielded: int = 0
        self.data_loading_sec: float = 0.0

        self._epoch: int = 0
        self._byte_offset: int = 0
        self._line_index: int = 0
        self._yielded_in_epoch: bool = False
        self._raw_exhausted: bool = False
        self._shuffle_buf: List[Tuple[List[int], List[int]]] = []
        self._rng: random.Random = random.Random(self.seed)
        self._pending_restored_state: Optional[Dict[str, Any]] = None

    def get_recovery_state(self) -> Dict[str, Any]:
        fp = _file_head_tail_fingerprint(self.jsonl_path)
        return {
            "loader_type": "StreamingSFTDataset",
            "dataset_stream_offsets": {
                "jsonl_basename": os.path.basename(self.jsonl_path),
                "file_size_bytes": fp["size_bytes"],
                "file_head_tail_sha256": fp["head_tail_sha256"],
                "epoch": int(self._epoch),
                "byte_offset": int(self._byte_offset),
                "line_index": int(self._line_index),
                "yielded_in_epoch": bool(self._yielded_in_epoch),
                "raw_exhausted": bool(self._raw_exhausted),
                "residual_token_buffer": [],
                "records_read": int(self.records_read),
                "records_accepted": int(self.records_accepted),
                "sequences_yielded": int(self.sequences_yielded),
                "tokens_yielded": int(self.tokens_yielded),
            },
            "sampler_state": {
                "seed": int(self.seed),
                "shuffle_buffer_size": int(self.shuffle_buffer_size),
                "cycle": bool(self.cycle),
                "seq_len": int(self.seq_len),
                "shuffle_rng_state": serialize_python_rng(self._rng.getstate()),
                "buffered_pairs": [
                    [[int(a) for a in x], [int(b) for b in y]] for (x, y) in self._shuffle_buf
                ],
            },
            "dataloader_state": {
                "restorable": True,
                "mode": "stateful_byte_offset_sft_streaming",
                "num_workers": 0,
            },
        }

    def load_recovery_state(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("loader_type") != "StreamingSFTDataset":
            raise CheckpointRecoveryError(
                "INCOMPATIBLE_STREAM_STATE",
                f"Expected StreamingSFTDataset state, got {state.get('loader_type') if isinstance(state, dict) else type(state)}",
            )
        offsets = state.get("dataset_stream_offsets") or {}
        sampler = state.get("sampler_state") or {}
        fp = _file_head_tail_fingerprint(self.jsonl_path)
        if int(offsets.get("file_size_bytes", -1)) != fp["size_bytes"] or offsets.get("file_head_tail_sha256") != fp["head_tail_sha256"]:
            raise CheckpointRecoveryError(
                "DATASET_STREAM_CHANGED",
                f"Underlying SFT JSONL {self.jsonl_path} changed since checkpoint was saved.",
            )
        if int(sampler.get("seq_len", self.seq_len)) != self.seq_len:
            raise CheckpointRecoveryError(
                "STREAM_SEQ_LEN_MISMATCH",
                f"Saved SFT stream seq_len={sampler.get('seq_len')} != current seq_len={self.seq_len}.",
            )
        self._pending_restored_state = state

    def __iter__(self) -> Iterator[Tuple[List[int], List[int]]]:
        from gajahmada_ai.gnnm.data.huggingface.normalizer import SFTFormatNormalizer

        sft_norm = SFTFormatNormalizer()
        fh: Optional[Any] = None

        if self._pending_restored_state is not None:
            st = self._pending_restored_state
            self._pending_restored_state = None
            off = st["dataset_stream_offsets"]
            smp = st["sampler_state"]
            self._epoch = int(off["epoch"])
            self._byte_offset = int(off["byte_offset"])
            self._line_index = int(off.get("line_index", 0))
            self._yielded_in_epoch = bool(off["yielded_in_epoch"])
            self._raw_exhausted = bool(off["raw_exhausted"])
            self.records_read = int(off.get("records_read", 0))
            self.records_accepted = int(off.get("records_accepted", 0))
            self.sequences_yielded = int(off.get("sequences_yielded", 0))
            self.tokens_yielded = int(off.get("tokens_yielded", 0))
            self._rng = random.Random(self.seed)
            self._rng.setstate(deserialize_python_rng(smp["shuffle_rng_state"]))
            self._shuffle_buf = [
                ([int(a) for a in pair[0]], [int(b) for b in pair[1]])
                for pair in smp.get("buffered_pairs", [])
            ]
            skipped = self.skip_sequences
        else:
            self._epoch = 0
            self._byte_offset = 0
            self._line_index = 0
            self._yielded_in_epoch = False
            self._raw_exhausted = False
            self._shuffle_buf = []
            self._rng = random.Random(self.seed)
            skipped = 0

        def _next_raw_sft_pair() -> Optional[Tuple[List[int], List[int]]]:
            nonlocal fh
            while True:
                if self._raw_exhausted:
                    return None
                if fh is None:
                    fh = open(self.jsonl_path, "rb")
                    if self._byte_offset > 0:
                        fh.seek(self._byte_offset)
                raw_bytes = fh.readline()
                if not raw_bytes:
                    fh.close()
                    fh = None
                    if self.cycle and self._yielded_in_epoch:
                        self._epoch += 1
                        self._byte_offset = 0
                        self._line_index = 0
                        self._yielded_in_epoch = False
                        continue
                    self._raw_exhausted = True
                    return None

                self._byte_offset = fh.tell()
                self._line_index += 1
                t0 = time.perf_counter()
                raw = raw_bytes.decode("utf-8", errors="replace").strip()
                if not raw:
                    continue
                self.records_read += 1
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                msgs, err, _ = sft_norm.normalize_record(obj)
                if err or not msgs:
                    continue
                packed = pack_multiturn_sft_pairs(self.tokenizer, [msgs], seq_len=self.seq_len)
                self.data_loading_sec += time.perf_counter() - t0
                if packed:
                    self.records_accepted += 1
                    self._yielded_in_epoch = True
                    return packed[0]

        try:
            while True:
                if self.shuffle_buffer_size <= 1:
                    out = _next_raw_sft_pair()
                    if out is None:
                        break
                else:
                    while not self._raw_exhausted and len(self._shuffle_buf) < self.shuffle_buffer_size:
                        pair = _next_raw_sft_pair()
                        if pair is None:
                            break
                        self._shuffle_buf.append(pair)
                    if not self._shuffle_buf:
                        break
                    idx = self._rng.randrange(len(self._shuffle_buf))
                    out = self._shuffle_buf.pop(idx)

                if skipped < self.skip_sequences:
                    skipped += 1
                    continue
                self.sequences_yielded += 1
                self.tokens_yielded += sum(1 for t in out[0] if t != self.tokenizer.pad_id)
                if self.sequences_yielded % 32 == 0:
                    self.peak_ram_mb = max(self.peak_ram_mb, _current_rss_mb())
                yield out
            self.peak_ram_mb = max(self.peak_ram_mb, _current_rss_mb())
        finally:
            if fh is not None:
                fh.close()

    def telemetry(self) -> Dict[str, Any]:
        return {
            "loader": "StreamingSFTDataset",
            "initial_ram_mb": self.initial_ram_mb,
            "peak_ram_mb": self.peak_ram_mb,
            "ram_delta_mb": round(max(0.0, self.peak_ram_mb - self.initial_ram_mb), 2),
            "records_read": self.records_read,
            "records_accepted": self.records_accepted,
            "sequences_yielded": self.sequences_yielded,
            "tokens_yielded": self.tokens_yielded,
            "epoch": self._epoch,
            "byte_offset": self._byte_offset,
            "data_loading_sec": round(self.data_loading_sec, 4),
            "tokens_per_sec": round(self.tokens_yielded / max(1e-6, self.data_loading_sec), 1),
        }
