"""Tests for OptiCore-1B Resilience Dataset (v0.1.0 & v0.2.0) integration & governance."""
from __future__ import annotations

import hashlib
import itertools
import json

from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from scripts.train_bumblecore_300m_local import CategoryTokenPacker, DATASET_STREAMS
from scripts.train_opticore_1b_local import (
    OPTICORE_RESILIENCE_DATASET_ID,
    OPTICORE_RESILIENCE_DIR,
    OPTICORE_RESILIENCE_STREAM_KEY,
    OPTICORE_RESILIENCE_STREAM_WEIGHT,
    OPTICORE_RESILIENCE_V020_DATASET_ID,
    OPTICORE_RESILIENCE_V020_DIR,
    OPTICORE_RESILIENCE_V020_STREAM_KEY,
    OPTICORE_RESILIENCE_V020_STREAM_WEIGHT,
    _iter_opticore_resilience_train,
    _iter_opticore_resilience_v020_train,
    build_opticore_dataset_streams,
    build_opticore_mixer,
    load_opticore_resilience_eval,
    load_opticore_resilience_v020_eval,
)


def test_opticore_resilience_dataset_manifest_and_isolation():
    manifest = json.loads((OPTICORE_RESILIENCE_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    train_bytes = (OPTICORE_RESILIENCE_DIR / "opticore1b_resilience_train.jsonl").read_bytes()
    eval_bytes = (OPTICORE_RESILIENCE_DIR / "opticore1b_resilience_eval.jsonl").read_bytes()

    assert hashlib.sha256(train_bytes).hexdigest() == manifest["train_sha256"]
    assert hashlib.sha256(eval_bytes).hexdigest() == manifest["eval_sha256"]

    train_rows = [json.loads(ln) for ln in train_bytes.decode("utf-8").splitlines() if ln.strip()]
    eval_rows = load_opticore_resilience_eval()
    assert len(train_rows) == 46
    assert len(eval_rows) == 12

    # Ensure zero train/eval overlap
    train_ids = {r["record_id"] for r in train_rows}
    eval_ids = {r["record_id"] for r in eval_rows}
    assert train_ids.isdisjoint(eval_ids)
    train_texts = {r["text"] for r in train_rows}
    eval_texts = {r["text"] for r in eval_rows}
    assert train_texts.isdisjoint(eval_texts)


def test_opticore_stream_integration_does_not_mutate_bumblecore_streams():
    assert OPTICORE_RESILIENCE_STREAM_KEY not in DATASET_STREAMS

    streams = build_opticore_dataset_streams()
    assert OPTICORE_RESILIENCE_STREAM_KEY in streams
    entry = streams[OPTICORE_RESILIENCE_STREAM_KEY]
    assert entry["category"] == "knowledge"
    assert entry["dataset_id"] == OPTICORE_RESILIENCE_DATASET_ID
    assert entry["weight"] == OPTICORE_RESILIENCE_STREAM_WEIGHT

    sample = list(itertools.islice(_iter_opticore_resilience_train(), 46))
    assert len(sample) == 46
    assert all(isinstance(t, str) and len(t) > 20 for t in sample)


def test_opticore_resilience_v020_manifest_and_isolation():
    manifest = json.loads((OPTICORE_RESILIENCE_V020_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    train_bytes = (OPTICORE_RESILIENCE_V020_DIR / "opticore1b_resilience_train.jsonl").read_bytes()
    eval_bytes = (OPTICORE_RESILIENCE_V020_DIR / "opticore1b_resilience_eval.jsonl").read_bytes()

    assert hashlib.sha256(train_bytes).hexdigest() == manifest["train_sha256"]
    assert hashlib.sha256(eval_bytes).hexdigest() == manifest["eval_sha256"]

    train_rows = [json.loads(ln) for ln in train_bytes.decode("utf-8").splitlines() if ln.strip()]
    eval_rows = load_opticore_resilience_v020_eval()
    assert len(train_rows) == 68000
    assert len(eval_rows) == 20

    # Ensure zero train/eval overlap
    train_ids = {r["record_id"] for r in train_rows}
    eval_ids = {r["record_id"] for r in eval_rows}
    assert train_ids.isdisjoint(eval_ids)
    train_texts = {r["text"] for r in train_rows}
    eval_texts = {r["text"] for r in eval_rows}
    assert train_texts.isdisjoint(eval_texts)


def test_opticore_v020_stream_mixer_and_packer_integration():
    assert OPTICORE_RESILIENCE_V020_STREAM_KEY not in DATASET_STREAMS

    streams = build_opticore_dataset_streams()
    assert OPTICORE_RESILIENCE_V020_STREAM_KEY in streams
    entry = streams[OPTICORE_RESILIENCE_V020_STREAM_KEY]
    assert entry["category"] == "knowledge"
    assert entry["dataset_id"] == OPTICORE_RESILIENCE_V020_DATASET_ID
    assert entry["weight"] == OPTICORE_RESILIENCE_V020_STREAM_WEIGHT
    assert 0.02 <= entry["weight"] <= 0.05

    sample = list(itertools.islice(_iter_opticore_resilience_v020_train(), 16))
    assert len(sample) == 16
    assert all(isinstance(t, str) and len(t) > 20 for t in sample)

    mixer = build_opticore_mixer(approved_streams=[OPTICORE_RESILIENCE_V020_STREAM_KEY], seed=42)
    assert list(mixer.streams.keys()) == [OPTICORE_RESILIENCE_V020_STREAM_KEY]
    assert mixer.error_counts[OPTICORE_RESILIENCE_V020_STREAM_KEY] == 0

    eval_rows = load_opticore_resilience_v020_eval()
    first_eval_sha = hashlib.sha256(eval_rows[0]["text"].strip().encode("utf-8")).hexdigest()
    assert first_eval_sha in mixer.forbidden_doc_hashes

    src, doc = mixer.next_document()
    assert src == OPTICORE_RESILIENCE_V020_STREAM_KEY
    assert isinstance(doc, str) and len(doc) > 20

    tok = GNNMBPETokenizer()
    packer = CategoryTokenPacker(mixer, tok, seq_len=128)
    seq = packer.next_sequence()
    assert len(seq) == 129
    assert packer.source_tokens[OPTICORE_RESILIENCE_V020_STREAM_KEY] > 0
    assert packer.category_tokens["knowledge"] > 0


def test_opticore_bounded_mixer_evicts_lru_streams():
    mixer = build_opticore_mixer(
        approved_streams=[OPTICORE_RESILIENCE_STREAM_KEY, OPTICORE_RESILIENCE_V020_STREAM_KEY],
        seed=42,
        max_open_streams=1,
    )
    seen_sources = set()
    for _ in range(12):
        src, doc = mixer.next_document()
        seen_sources.add(src)
        assert isinstance(doc, str) and len(doc) > 20
        open_count = sum(1 for it in mixer.iters.values() if it is not None)
        assert open_count <= 1
    assert len(seen_sources) >= 1
