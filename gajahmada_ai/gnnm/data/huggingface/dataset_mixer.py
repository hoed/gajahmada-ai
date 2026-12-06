"""
GajahMada GNNM — Weighted Multi-Dataset Mixer (`dataset_mixer.py`, Release 2.6).

Combines multiple `READY_FOR_TRAINING` datasets toward the 3,276,800,000-token BumbleCore 300M
target budget while enforcing:
1. Configurable category weights (YAML/JSON or dataclass; default 40/20/15/15/10).
2. Per-dataset dominance cap (`max_single_dataset_share`) so one large source cannot monopolize.
3. Heterogeneous dataset size handling with bounded `max_epochs_per_dataset`.
4. Deterministic, reproducible weighted sampling controlled by `seed`.
5. Strict `train` / `validation` / `test` split isolation + shared SQLite cross-split leakage guard.
6. Exact BumbleCore BPE token accounting & honest reporting of `actual_category_shares` vs.
   `configured_category_weights` (NEVER claims actual == configured when supply diverges!).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
import random
from typing import Any, Dict, Iterator, List, Optional, TextIO

import yaml

from gajahmada_ai.gnnm.bumblecore.checkpoint_trust import compute_tokenizer_sha256
from gajahmada_ai.gnnm.bumblecore.dataset_governance import sha256_file
from gajahmada_ai.gnnm.data.huggingface.dataset_discovery import DatasetCategory
from gajahmada_ai.gnnm.data.huggingface.dataset_registry import HuggingFaceDatasetRegistry
from gajahmada_ai.gnnm.data.huggingface.deduplicator import SQLiteStreamingDeduplicator
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer

DEFAULT_CATEGORY_WEIGHTS: Dict[str, float] = {
    DatasetCategory.INDONESIAN_LANGUAGE.value: 0.40,
    DatasetCategory.MULTILINGUAL.value: 0.20,
    DatasetCategory.REASONING.value: 0.15,
    DatasetCategory.KNOWLEDGE.value: 0.15,
    DatasetCategory.PROGRAMMING.value: 0.10,
}


@dataclass
class MixDatasetSource:
    """Descriptor for a validated dataset entering the weighted mixer."""

    dataset_id: str
    category: str
    dataset_dir: str
    license: str = "MIT"
    repository: str = "local/curated"
    revision: str = "main"
    weight_within_category: float = 1.0
    max_epochs: int = 1


@dataclass
class DatasetMixConfig:
    """Configuration for reproducible multi-category GNNM corpus mixing."""

    mix_id: str = "bumblecore-300m-pretrain-mix-v2.6"
    target_training_tokens: int = 3_276_800_000
    target_validation_tokens: int = 16_384_000
    target_test_tokens: int = 16_384_000
    category_weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CATEGORY_WEIGHTS))
    max_single_dataset_share: float = 0.55
    distribution_tolerance: float = 0.05
    seed: int = 42

    def normalized_weights(self) -> Dict[str, float]:
        pos = {k: float(v) for k, v in self.category_weights.items() if float(v) > 0.0}
        total = sum(pos.values())
        if total <= 0.0:
            raise ValueError("DatasetMixConfig.category_weights must have positive total weight.")
        return {k: round(v / total, 6) for k, v in pos.items()}

    @classmethod
    def from_yaml(cls, path: str) -> "DatasetMixConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        mix = raw.get("dataset_mix", raw)
        return cls(
            mix_id=str(mix.get("mix_id", "bumblecore-300m-pretrain-mix-v2.6")),
            target_training_tokens=int(mix.get("target_training_tokens", 3_276_800_000)),
            target_validation_tokens=int(mix.get("target_validation_tokens", 16_384_000)),
            target_test_tokens=int(mix.get("target_test_tokens", 16_384_000)),
            category_weights=dict(mix.get("category_weights") or DEFAULT_CATEGORY_WEIGHTS),
            max_single_dataset_share=float(mix.get("max_single_dataset_share", 0.55)),
            distribution_tolerance=float(mix.get("distribution_tolerance", 0.05)),
            seed=int(mix.get("seed", 42)),
        )


class _BoundedFileCycler:
    """Line-by-line streaming JSONL reader bounded by `max_epochs` (never loads file into RAM)."""

    def __init__(self, path: str, max_epochs: int = 1):
        self.path = path
        self.max_epochs = max(1, int(max_epochs))
        self.epoch = 0
        self._fh: Optional[TextIO] = None
        self.exhausted = not os.path.isfile(path) or os.path.getsize(path) == 0

    def next_record(self) -> Optional[Dict[str, Any]]:
        while not self.exhausted:
            if self._fh is None:
                if self.epoch >= self.max_epochs:
                    self.exhausted = True
                    return None
                self._fh = open(self.path, "r", encoding="utf-8")
                self.epoch += 1

            line = self._fh.readline()
            if not line:
                self._fh.close()
                self._fh = None
                continue
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
        return None

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


class WeightedDatasetMixer:
    """
    Streams, deduplicates, and mixes multiple `READY_FOR_TRAINING` datasets into a
    reproducible, leakage-free BumbleCore training corpus (`train.jsonl`, `validation.jsonl`,
    `test.jsonl`, `dataset_manifest.json`, and `mix_report.json`).
    """

    def __init__(
        self,
        config: DatasetMixConfig,
        tokenizer: GNNMBPETokenizer,
        registry: Optional[HuggingFaceDatasetRegistry] = None,
    ):
        if not isinstance(tokenizer, GNNMBPETokenizer):
            raise TypeError("WeightedDatasetMixer requires official GNNMBPETokenizer.")
        self.cfg = config
        self.tokenizer = tokenizer
        self.tokenizer_sha256 = compute_tokenizer_sha256(tokenizer)
        self.registry = registry

    def build_mixed_corpus(
        self,
        sources: List[MixDatasetSource],
        output_dir: str,
        text_field: str = "text",
    ) -> Dict[str, Any]:
        if not sources:
            raise ValueError("WeightedDatasetMixer requires at least one MixDatasetSource.")

        # Enforce READY_FOR_TRAINING gate when registry is attached
        if self.registry is not None:
            for src in sources:
                self.registry.assert_ready_for_training(src.dataset_id)

        os.makedirs(output_dir, exist_ok=True)
        norm_weights = self.cfg.normalized_weights()
        rng = random.Random(self.cfg.seed)

        dedup_db = os.path.join(output_dir, "fingerprints.db")
        if os.path.exists(dedup_db):
            os.remove(dedup_db)

        split_targets = {
            "train": self.cfg.target_training_tokens,
            "validation": self.cfg.target_validation_tokens,
            "test": self.cfg.target_test_tokens,
        }
        split_filenames = {
            "train": "train.jsonl",
            "validation": "validation.jsonl",
            "test": "test.jsonl",
        }

        category_tokens_train: Dict[str, int] = {k: 0 for k in norm_weights}
        dataset_tokens_train: Dict[str, int] = {s.dataset_id: 0 for s in sources}
        split_doc_counts: Dict[str, int] = {"train": 0, "validation": 0, "test": 0}
        split_token_counts: Dict[str, int] = {"train": 0, "validation": 0, "test": 0}
        lang_dist: Dict[str, int] = {}
        leakage_blocked = 0
        duplicates_skipped = 0

        # Dominance cap in tokens per dataset for train split (at least 1 doc allowed when target is tiny)
        per_ds_token_cap = max(1, int(self.cfg.target_training_tokens * self.cfg.max_single_dataset_share))

        with SQLiteStreamingDeduplicator(dedup_db) as dedup:
            # Process splits in strict order: train -> validation -> test so train hashes block val/test leakage
            for split_name in ("train", "validation", "test"):
                target_tok = split_targets[split_name]
                out_path = os.path.join(output_dir, split_filenames[split_name])

                cyclers: Dict[str, _BoundedFileCycler] = {}
                by_cat: Dict[str, List[MixDatasetSource]] = {}
                for src in sources:
                    sp_file = os.path.join(src.dataset_dir, split_filenames[split_name])
                    epochs = src.max_epochs if split_name == "train" else 1
                    cyc = _BoundedFileCycler(sp_file, max_epochs=epochs)
                    cyclers[src.dataset_id] = cyc
                    if not cyc.exhausted:
                        by_cat.setdefault(src.category, []).append(src)

                try:
                    with open(out_path, "w", encoding="utf-8") as out_f:
                        while split_token_counts[split_name] < target_tok:
                            # Determine active categories that still have non-exhausted, un-capped datasets
                            active_cats: List[str] = []
                            active_cat_weights: List[float] = []
                            for cat_name, cw in norm_weights.items():
                                avail = [
                                    s for s in by_cat.get(cat_name, [])
                                    if not cyclers[s.dataset_id].exhausted
                                    and (split_name != "train" or dataset_tokens_train[s.dataset_id] < per_ds_token_cap)
                                ]
                                if avail:
                                    active_cats.append(cat_name)
                                    active_cat_weights.append(cw)

                            if not active_cats:
                                break

                            chosen_cat = rng.choices(active_cats, weights=active_cat_weights, k=1)[0]
                            cat_candidates = [
                                s for s in by_cat[chosen_cat]
                                if not cyclers[s.dataset_id].exhausted
                                and (split_name != "train" or dataset_tokens_train[s.dataset_id] < per_ds_token_cap)
                            ]
                            ds_weights = [max(1e-6, float(s.weight_within_category)) for s in cat_candidates]
                            chosen_src = rng.choices(cat_candidates, weights=ds_weights, k=1)[0]

                            rec = cyclers[chosen_src.dataset_id].next_record()
                            if rec is None:
                                continue

                            txt = str(rec.get(text_field) or "").strip()
                            if not txt:
                                continue

                            src_doc_id = str(rec.get("source_doc_id") or rec.get("id") or "")
                            d_res = dedup.check_and_register(
                                text=txt,
                                dataset_id=chosen_src.dataset_id,
                                source_doc_id=src_doc_id or None,
                                requested_split=split_name,
                            )
                            if not d_res["accepted"]:
                                if "LEAKAGE" in str(d_res.get("reason", "")):
                                    leakage_blocked += 1
                                else:
                                    duplicates_skipped += 1
                                continue

                            tok_count = len(self.tokenizer.encode(txt, add_bos=True, add_eos=True))
                            lang = str(rec.get("language") or "unknown")
                            lang_dist[lang] = lang_dist.get(lang, 0) + 1

                            out_row = {
                                "document_hash": d_res["document_hash"],
                                "source_doc_id": src_doc_id or d_res["document_hash"],
                                "dataset_id": chosen_src.dataset_id,
                                "repository": chosen_src.repository,
                                "revision": chosen_src.revision,
                                "license": chosen_src.license,
                                "category": chosen_src.category,
                                "language": lang,
                                "token_count": tok_count,
                                "split": split_name,
                                "text": txt,
                            }
                            out_f.write(json.dumps(out_row, ensure_ascii=False) + "\n")

                            split_doc_counts[split_name] += 1
                            split_token_counts[split_name] += tok_count
                            if split_name == "train":
                                category_tokens_train[chosen_cat] = category_tokens_train.get(chosen_cat, 0) + tok_count
                                dataset_tokens_train[chosen_src.dataset_id] += tok_count
                finally:
                    for cyc in cyclers.values():
                        cyc.close()
            dedup.commit()

        # Compute honest actual vs. configured category token shares
        total_train_tok = max(1, split_token_counts["train"])
        actual_cat_shares = {
            cat: (round(category_tokens_train.get(cat, 0) / total_train_tok, 6) if split_token_counts["train"] > 0 else 0.0)
            for cat in norm_weights
        }
        actual_ds_shares = {
            ds_id: (round(toks / total_train_tok, 6) if split_token_counts["train"] > 0 else 0.0)
            for ds_id, toks in dataset_tokens_train.items()
        }
        max_drift = max(abs(actual_cat_shares[c] - norm_weights[c]) for c in norm_weights)
        matches_configured = (split_token_counts["train"] > 0) and (max_drift <= self.cfg.distribution_tolerance)

        split_hashes = {
            sp: sha256_file(os.path.join(output_dir, fn))
            for sp, fn in split_filenames.items()
        }

        # Emit Release 2.6 compatible `dataset_manifest.json` so `train.py` can consume `output_dir` directly
        all_licenses = sorted({s.license for s in sources})
        primary_license = all_licenses[0] if len(all_licenses) == 1 else "COMPOSITE_MULTI_LICENSE"
        created_at = datetime.now(timezone.utc).isoformat()
        manifest: Dict[str, Any] = {
            "dataset_id": self.cfg.mix_id,
            "dataset_version": "2.6.0",
            "dataset_description": f"Weighted reproducible mix across {len(sources)} validated datasets",
            "source_name": ",".join(sorted({s.repository for s in sources})),
            "source_url": None,
            "license": primary_license,
            "source_licenses": {s.dataset_id: s.license for s in sources},
            "language": sorted(lang_dist.keys()) or ["id", "en"],
            "language_distribution": lang_dist,
            "collection_date": created_at[:10],
            "created_at": created_at,
            "preprocessing_version": "gnnm-hf-mixer-v2.6",
            "approval_status": "approved",
            "approval_evidence": {
                "mixed_from_validated_datasets": [s.dataset_id for s in sources],
                "seed": self.cfg.seed,
            },
            "document_count": sum(split_doc_counts.values()),
            "token_count": sum(split_token_counts.values()),
            "train_split": "train.jsonl",
            "validation_split": "validation.jsonl",
            "test_split": "test.jsonl",
            "split_counts": split_doc_counts,
            "split_token_counts": split_token_counts,
            "split_hashes": split_hashes,
            "tokenizer_sha256": self.tokenizer_sha256,
            "tokenizer_hash": self.tokenizer_sha256,
        }
        manifest["manifest_checksum"] = sha256_bytes_canonical(manifest)

        manifest_path = os.path.join(output_dir, "dataset_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)

        mix_report = {
            "mix_id": self.cfg.mix_id,
            "seed": self.cfg.seed,
            "target_training_tokens": self.cfg.target_training_tokens,
            "actual_training_tokens": split_token_counts["train"],
            "actual_validation_tokens": split_token_counts["validation"],
            "actual_test_tokens": split_token_counts["test"],
            "configured_category_weights": norm_weights,
            "actual_category_token_counts": category_tokens_train,
            "actual_category_shares": actual_cat_shares,
            "actual_dataset_token_counts": dataset_tokens_train,
            "actual_dataset_shares": actual_ds_shares,
            "max_single_dataset_share_cap": self.cfg.max_single_dataset_share,
            "max_distribution_drift": round(max_drift, 6),
            "distribution_matches_configured": matches_configured,
            "distribution_status": (
                "MATCHES_CONFIGURED_WEIGHTS"
                if matches_configured
                else "ACTUAL_DIVERGES_FROM_CONFIGURED_DUE_TO_SUPPLY_OR_CAP"
            ),
            "duplicates_skipped": duplicates_skipped,
            "cross_split_leakage_blocked": leakage_blocked,
            "split_hashes": split_hashes,
            "manifest_path": manifest_path,
        }
        with open(os.path.join(output_dir, "mix_report.json"), "w", encoding="utf-8") as rf:
            json.dump(mix_report, rf, indent=2)

        return mix_report


def sha256_bytes_canonical(payload: Dict[str, Any]) -> str:
    import hashlib
    clean = {k: v for k, v in payload.items() if k != "manifest_checksum"}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, default=str).encode("utf-8")).hexdigest()
