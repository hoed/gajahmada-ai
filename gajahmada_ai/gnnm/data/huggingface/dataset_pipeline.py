"""
GajahMada GNNM — Resumable Dataset Orchestrator & Distributed Shard Pipeline (`dataset_pipeline.py`, Release 2.6).

Provides:
1. `HuggingFaceDatasetPipeline`: End-to-end streaming curation orchestrator with persistent
   `ProcessingCursor` (`processing_cursor.json`) so interrupted filtering/dedup/tokenization
   recovers from exact line offset without duplicating records or loading datasets into RAM.
2. `DistributedDatasetShardWorker` & `DistributedDatasetCoordinator` (Section 13):
   -Deterministic shard planning `[start_offset, end_offset)`.
   - Worker-side resumable shard processing + Ed25519-signed `ShardManifest` with
     order-invariant `shard_content_hash` (consistent across independent nodes).
   - Coordinator-side signature verification, duplicate-shard & hash-conflict detection,
     tokenizer hash enforcement, cross-shard deduplication, and final `READY_FOR_TRAINING` assembly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from typing import Any, Callable, Dict, List, Optional

from gajahmada_ai.gnnm.bumblecore.checkpoint_trust import compute_tokenizer_sha256
from gajahmada_ai.gnnm.bumblecore.dataset_governance import sha256_file
from gajahmada_ai.gnnm.data.huggingface.dataset_manifest import (
    HFDatasetManifestBuilder,
    verify_hf_dataset_manifest,
)
from gajahmada_ai.gnnm.data.huggingface.dataset_registry import (
    DatasetStatus,
    HuggingFaceDatasetRegistry,
)
from gajahmada_ai.gnnm.data.huggingface.deduplicator import SQLiteStreamingDeduplicator
from gajahmada_ai.gnnm.data.huggingface.license_validator import ReviewerApprovalEvidence
from gajahmada_ai.gnnm.data.huggingface.quality_filter import (
    DataQualityEngine,
    QualityFilterConfig,
)
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.security.crypto import NodeIdentity


@dataclass
class ProcessingCursor:
    """Persistent checkpoint cursor for interrupted dataset filtering & tokenization recovery."""

    dataset_id: str
    input_path: str
    mode: str
    raw_lines_processed: int = 0
    raw_records: int = 0
    accepted_records: int = 0
    rejected_records: int = 0
    training_tokens: int = 0
    validation_tokens: int = 0
    test_tokens: int = 0
    split_counts: Dict[str, int] = field(default_factory=lambda: {"train": 0, "validation": 0, "test": 0})
    language_distribution: Dict[str, int] = field(default_factory=dict)
    status: str = "PROCESSING"
    updated_at: str = ""

    def save(self, path: str) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "ProcessingCursor":
        with open(path, "r", encoding="utf-8") as f:
            return cls(**json.load(f))


class HuggingFaceDatasetPipeline:
    """
    Resumable bounded-memory orchestrator turning raw streamed JSONL into a verified
    `READY_FOR_TRAINING` BumbleCore dataset directory (`train.jsonl`, `validation.jsonl`,
    `test.jsonl`, `dataset_manifest.json`, `fingerprints.db`).
    """

    def __init__(
        self,
        tokenizer: GNNMBPETokenizer,
        registry: Optional[HuggingFaceDatasetRegistry] = None,
        quality_config: Optional[QualityFilterConfig] = None,
        train_ratio: float = 0.90,
        val_ratio: float = 0.05,
        test_ratio: float = 0.05,
    ):
        if not isinstance(tokenizer, GNNMBPETokenizer):
            raise TypeError("HuggingFaceDatasetPipeline requires official GNNMBPETokenizer.")
        self.tokenizer = tokenizer
        self.registry = registry
        self.quality_config = quality_config or QualityFilterConfig()
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio

    def process_jsonl_resumable(
        self,
        input_jsonl_path: str,
        output_dir: str,
        dataset_id: str,
        repository: str,
        revision: str,
        category: str,
        approval_evidence: ReviewerApprovalEvidence | Dict[str, Any],
        mode: str = "pretraining",
        text_field: str = "text",
        checkpoint_interval: int = 50,
        resume: bool = True,
        commercial_production: bool = True,
        signer_identity: Optional[NodeIdentity] = None,
        line_hook: Optional[Callable[[int], None]] = None,
    ) -> Dict[str, Any]:
        """
        Stream-process `input_jsonl_path` with quality filtering, PII redaction, SQLite WAL
        deduplication, BumbleCore BPE token counting, resumable cursor checkpointing, and
        cryptographic manifest generation.
        """
        if not os.path.isfile(input_jsonl_path):
            raise FileNotFoundError(f"Input JSONL not found: {input_jsonl_path}")

        os.makedirs(output_dir, exist_ok=True)
        cursor_path = os.path.join(output_dir, "processing_cursor.json")
        dedup_db = os.path.join(output_dir, "fingerprints.db")
        split_paths = {
            "train": os.path.join(output_dir, "train.jsonl"),
            "validation": os.path.join(output_dir, "validation.jsonl"),
            "test": os.path.join(output_dir, "test.jsonl"),
        }

        if resume and os.path.isfile(cursor_path):
            cursor = ProcessingCursor.load(cursor_path)
            if cursor.dataset_id != dataset_id or cursor.mode != mode:
                raise ValueError("PROCESSING_CURSOR_MISMATCH")
            if cursor.status == "COMPLETED" and os.path.isfile(os.path.join(output_dir, "dataset_manifest.json")):
                ver = verify_hf_dataset_manifest(output_dir, expected_tokenizer=self.tokenizer)
                return {"status": "COMPLETED", "resumed": True, "manifest": ver["manifest"], "verification": ver}
            file_mode = "a"
        else:
            if os.path.exists(dedup_db):
                os.remove(dedup_db)
            cursor = ProcessingCursor(dataset_id=dataset_id, input_path=input_jsonl_path, mode=mode)
            file_mode = "w"

        if self.registry is not None and self.registry.get(dataset_id) is not None:
            cur_st = self.registry.get(dataset_id)["status"]  # type: ignore[index]
            if cur_st in (DatasetStatus.APPROVED.value, DatasetStatus.DOWNLOADING.value, DatasetStatus.PROCESSING.value):
                self.registry.update_processing_progress(dataset_id, DatasetStatus.PROCESSING, note="Streaming curation active")

        q_engine = DataQualityEngine(self.quality_config)
        ckpt_every = max(1, int(checkpoint_interval))
        cursor.status = "PROCESSING"
        cursor.save(cursor_path)

        files = {sp: open(p, file_mode, encoding="utf-8") for sp, p in split_paths.items()}
        try:
            with SQLiteStreamingDeduplicator(
                dedup_db,
                train_ratio=self.train_ratio,
                val_ratio=self.val_ratio,
                test_ratio=self.test_ratio,
            ) as dedup:
                with open(input_jsonl_path, "r", encoding="utf-8") as fin:
                    for line_idx, raw_line in enumerate(fin):
                        if line_idx < cursor.raw_lines_processed:
                            continue
                        if line_hook is not None:
                            line_hook(line_idx)

                        stripped = raw_line.strip()
                        if not stripped:
                            cursor.raw_lines_processed = line_idx + 1
                            continue

                        cursor.raw_records += 1
                        try:
                            obj = json.loads(stripped)
                            if not isinstance(obj, dict):
                                raise ValueError("not dict")
                        except Exception:
                            cursor.rejected_records += 1
                            cursor.raw_lines_processed = line_idx + 1
                            continue

                        req_split = obj.get("split") if obj.get("split") in ("train", "validation", "test") else None
                        src_doc_id = str(obj.get("source_doc_id") or obj.get("id") or "") or None

                        if mode == "sft":
                            q_res = q_engine.evaluate_sft_record(obj)
                            if not q_res["accepted"] or not q_res.get("messages"):
                                cursor.rejected_records += 1
                                cursor.raw_lines_processed = line_idx + 1
                                continue
                            msgs = q_res["messages"]
                            canon_txt = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
                            d_res = dedup.check_and_register(
                                text=canon_txt,
                                dataset_id=dataset_id,
                                source_doc_id=src_doc_id,
                                requested_split=req_split,
                            )
                            if not d_res["accepted"]:
                                cursor.rejected_records += 1
                                cursor.raw_lines_processed = line_idx + 1
                                continue
                            sp = d_res["split"]
                            tok_cnt = sum(len(self.tokenizer.encode(m["content"])) + 1 for m in msgs) + 1
                            lang = str(q_res.get("language") or "id")
                            out_rec = {
                                "document_hash": d_res["document_hash"],
                                "source_doc_id": src_doc_id or d_res["document_hash"],
                                "language": lang,
                                "quality_score": q_res["quality_score"],
                                "token_count": tok_cnt,
                                "split": sp,
                                "messages": msgs,
                            }
                        else:
                            q_res = q_engine.evaluate_text(obj.get(text_field, ""), declared_language=obj.get("language"))
                            if not q_res["accepted"]:
                                cursor.rejected_records += 1
                                cursor.raw_lines_processed = line_idx + 1
                                continue
                            clean_txt = q_res["text"]
                            d_res = dedup.check_and_register(
                                text=clean_txt,
                                dataset_id=dataset_id,
                                source_doc_id=src_doc_id,
                                requested_split=req_split,
                            )
                            if not d_res["accepted"]:
                                cursor.rejected_records += 1
                                cursor.raw_lines_processed = line_idx + 1
                                continue
                            sp = d_res["split"]
                            tok_cnt = len(self.tokenizer.encode(clean_txt, add_bos=True, add_eos=True))
                            lang = str(q_res.get("language") or "id")
                            out_rec = {
                                "document_hash": d_res["document_hash"],
                                "source_doc_id": src_doc_id or d_res["document_hash"],
                                "language": lang,
                                "quality_score": q_res["quality_score"],
                                "token_count": tok_cnt,
                                "split": sp,
                                "text": clean_txt,
                            }

                        files[sp].write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                        cursor.accepted_records += 1
                        cursor.split_counts[sp] = cursor.split_counts.get(sp, 0) + 1
                        cursor.language_distribution[lang] = cursor.language_distribution.get(lang, 0) + 1
                        if sp == "train":
                            cursor.training_tokens += tok_cnt
                        elif sp == "validation":
                            cursor.validation_tokens += tok_cnt
                        else:
                            cursor.test_tokens += tok_cnt

                        cursor.raw_lines_processed = line_idx + 1
                        if cursor.raw_lines_processed % ckpt_every == 0:
                            for fh in files.values():
                                fh.flush()
                            dedup.commit()
                            cursor.save(cursor_path)

                for fh in files.values():
                    fh.flush()
                dedup.commit()
        except Exception:
            for fh in files.values():
                try:
                    fh.flush()
                except Exception:
                    pass
            cursor.status = "INTERRUPTED"
            cursor.save(cursor_path)
            raise
        finally:
            for fh in files.values():
                fh.close()

        manifest = HFDatasetManifestBuilder.build_and_save(
            dataset_dir=output_dir,
            dataset_id=dataset_id,
            repository=repository,
            revision=revision,
            category=category,
            languages=sorted(cursor.language_distribution.keys()),
            language_distribution=cursor.language_distribution,
            raw_records=cursor.raw_records,
            accepted_records=cursor.accepted_records,
            rejected_records=cursor.rejected_records,
            training_tokens=cursor.training_tokens,
            validation_tokens=cursor.validation_tokens,
            test_tokens=cursor.test_tokens,
            split_counts=cursor.split_counts,
            tokenizer=self.tokenizer,
            approval_evidence=approval_evidence,
            mode=mode,
            quality_stats=q_engine.stats.snapshot(),
            commercial_production=commercial_production,
            signer_identity=signer_identity,
        )

        verification = verify_hf_dataset_manifest(output_dir, expected_tokenizer=self.tokenizer)
        if not verification["valid"]:
            raise RuntimeError(f"POST_BUILD_MANIFEST_VERIFICATION_FAILED: {verification['errors']}")

        cursor.status = "COMPLETED"
        cursor.save(cursor_path)

        if self.registry is not None and self.registry.get(dataset_id) is not None:
            q_avg = q_engine.stats.snapshot().get("avg_quality_score_after", 0.8)
            self.registry.update_processing_progress(
                dataset_id=dataset_id,
                status=DatasetStatus.VALIDATED,
                download_progress=1.0,
                filtering_progress=1.0,
                raw_records=cursor.raw_records,
                accepted_records=cursor.accepted_records,
                rejected_records=cursor.rejected_records,
                training_tokens=cursor.training_tokens,
                validation_tokens=cursor.validation_tokens,
                quality_score=q_avg,
                manifest_path=os.path.join(output_dir, "dataset_manifest.json"),
                content_hash=manifest["content_hash"],
                tokenizer_hash=manifest["tokenizer_hash"],
            )
            if cursor.accepted_records > 0:
                self.registry.mark_ready_for_training(dataset_id)

        return {
            "status": "READY_FOR_TRAINING" if cursor.accepted_records > 0 else "EMPTY_ACCEPTED",
            "manifest": manifest,
            "verification": verification,
        }


# ─── Section 13: Distributed GajahMada Node Shard Worker & Coordinator ───────


@dataclass
class ShardAssignment:
    shard_id: str
    dataset_id: str
    repository: str
    revision: str
    category: str
    start_offset: int
    end_offset: int


@dataclass
class ShardManifest:
    """Ed25519-signed worker shard output manifest with node-independent `shard_content_hash`."""

    shard_id: str
    dataset_id: str
    repository: str
    revision: str
    category: str
    start_offset: int
    end_offset: int
    worker_node_id: str
    raw_records: int
    accepted_records: int
    rejected_records: int
    training_tokens: int
    validation_tokens: int
    test_tokens: int
    split_hashes: Dict[str, str]
    shard_content_hash: str
    tokenizer_hash: str
    shard_dir: str
    completed_at: str = ""
    signature: str = ""

    def canonical_signing_bytes(self) -> bytes:
        payload = {
            "shard_id": self.shard_id,
            "dataset_id": self.dataset_id,
            "repository": self.repository,
            "revision": self.revision,
            "category": self.category,
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
            "worker_node_id": self.worker_node_id,
            "raw_records": self.raw_records,
            "accepted_records": self.accepted_records,
            "rejected_records": self.rejected_records,
            "training_tokens": self.training_tokens,
            "validation_tokens": self.validation_tokens,
            "test_tokens": self.test_tokens,
            "split_hashes": self.split_hashes,
            "shard_content_hash": self.shard_content_hash,
            "tokenizer_hash": self.tokenizer_hash,
            "completed_at": self.completed_at,
        }
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def sign(self, identity: NodeIdentity) -> "ShardManifest":
        if not self.completed_at:
            self.completed_at = datetime.now(timezone.utc).isoformat()
        self.worker_node_id = identity.node_id
        self.signature = identity.sign_message(self.canonical_signing_bytes())
        return self

    def verify_signature(self) -> bool:
        if not self.signature or not self.worker_node_id:
            return False
        return NodeIdentity(key_path=None).verify_message(
            self.canonical_signing_bytes(),
            self.signature,
            self.worker_node_id,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ShardManifest":
        return cls(**data)


def _compute_deterministic_shard_hash(shard_dir: str) -> str:
    """Order-invariant canonical hash over accepted `(document_hash, split, token_count)` entries."""
    entries: List[str] = []
    for sp in ("train", "validation", "test"):
        p = os.path.join(shard_dir, f"{sp}.jsonl")
        if not os.path.isfile(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                entries.append(f"{sp}:{obj['document_hash']}:{obj['token_count']}")
    entries.sort()
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()


class DistributedDatasetShardWorker:
    """
    GajahMada worker node processor for a bounded dataset shard `[start_offset, end_offset)`.
    Supports restart/interruption recovery via `shard_slice.jsonl` + `processing_cursor.json`
    and produces an Ed25519-signed `ShardManifest`.
    """

    def __init__(
        self,
        identity: NodeIdentity,
        tokenizer: GNNMBPETokenizer,
        quality_config: Optional[QualityFilterConfig] = None,
    ):
        self.identity = identity
        self.tokenizer = tokenizer
        self.pipeline = HuggingFaceDatasetPipeline(tokenizer=tokenizer, quality_config=quality_config)

    def process_shard(
        self,
        assignment: ShardAssignment,
        source_jsonl_path: str,
        shard_work_dir: str,
        approval_evidence: ReviewerApprovalEvidence | Dict[str, Any],
        mode: str = "pretraining",
        checkpoint_interval: int = 25,
        resume: bool = True,
        line_hook: Optional[Callable[[int], None]] = None,
    ) -> ShardManifest:
        os.makedirs(shard_work_dir, exist_ok=True)
        slice_path = os.path.join(shard_work_dir, "shard_input.jsonl")

        # Materialize only this shard's raw slice on disk (streamed line-by-line, O(1) RAM)
        if not (resume and os.path.isfile(slice_path)):
            tmp_slice = f"{slice_path}.tmp.{os.getpid()}"
            with open(source_jsonl_path, "r", encoding="utf-8") as src_f, open(tmp_slice, "w", encoding="utf-8") as dst_f:
                for idx, line in enumerate(src_f):
                    if idx < assignment.start_offset:
                        continue
                    if idx >= assignment.end_offset:
                        break
                    dst_f.write(line)
            os.replace(tmp_slice, slice_path)

        res = self.pipeline.process_jsonl_resumable(
            input_jsonl_path=slice_path,
            output_dir=shard_work_dir,
            dataset_id=assignment.dataset_id,
            repository=assignment.repository,
            revision=assignment.revision,
            category=assignment.category,
            approval_evidence=approval_evidence,
            mode=mode,
            checkpoint_interval=checkpoint_interval,
            resume=resume,
            signer_identity=self.identity,
            line_hook=line_hook,
        )
        m = res["manifest"]
        shard_hash = _compute_deterministic_shard_hash(shard_work_dir)
        sm = ShardManifest(
            shard_id=assignment.shard_id,
            dataset_id=assignment.dataset_id,
            repository=assignment.repository,
            revision=assignment.revision,
            category=assignment.category,
            start_offset=assignment.start_offset,
            end_offset=assignment.end_offset,
            worker_node_id=self.identity.node_id,
            raw_records=int(m["raw_records"]),
            accepted_records=int(m["accepted_records"]),
            rejected_records=int(m["rejected_records"]),
            training_tokens=int(m["training_tokens"]),
            validation_tokens=int(m["validation_tokens"]),
            test_tokens=int(m["test_tokens"]),
            split_hashes=dict(m["split_hashes"]),
            shard_content_hash=shard_hash,
            tokenizer_hash=str(m["tokenizer_hash"]),
            shard_dir=shard_work_dir,
        ).sign(self.identity)

        with open(os.path.join(shard_work_dir, "shard_manifest.json"), "w", encoding="utf-8") as sf:
            json.dump(sm.to_dict(), sf, indent=2)
        return sm


class DistributedDatasetCoordinator:
    """
    GajahMada coordinator that plans shards, verifies Ed25519 worker `ShardManifest`s,
    blocks duplicate or conflicting shards, enforces cross-node hash & tokenizer consistency,
    and assembles verified shards into a unified `READY_FOR_TRAINING` dataset.
    """

    def __init__(
        self,
        coordinator_identity: NodeIdentity,
        tokenizer: GNNMBPETokenizer,
        registry: Optional[HuggingFaceDatasetRegistry] = None,
    ):
        self.identity = coordinator_identity
        self.tokenizer = tokenizer
        self.expected_tokenizer_hash = compute_tokenizer_sha256(tokenizer)
        self.registry = registry
        self.accepted_shards: Dict[str, ShardManifest] = {}

    @staticmethod
    def plan_shards(
        dataset_id: str,
        repository: str,
        revision: str,
        category: str,
        total_records: int,
        shard_size: int,
    ) -> List[ShardAssignment]:
        step = max(1, int(shard_size))
        shards: List[ShardAssignment] = []
        idx = 0
        for start in range(0, max(0, int(total_records)), step):
            end = min(int(total_records), start + step)
            shards.append(
                ShardAssignment(
                    shard_id=f"{dataset_id}-shard-{idx:04d}",
                    dataset_id=dataset_id,
                    repository=repository,
                    revision=revision,
                    category=category,
                    start_offset=start,
                    end_offset=end,
                )
            )
            idx += 1
        return shards

    def submit_shard(self, shard: ShardManifest | Dict[str, Any]) -> Dict[str, Any]:
        sm = shard if isinstance(shard, ShardManifest) else ShardManifest.from_dict(shard)

        # 1. Verify worker Ed25519 signature & revoked list
        if self.identity.is_revoked(sm.worker_node_id):
            return {"accepted": False, "reason": "REVOKED_WORKER_NODE"}
        if not sm.verify_signature():
            return {"accepted": False, "reason": "INVALID_SHARD_SIGNATURE"}

        # 2. Verify tokenizer consistency across nodes
        if sm.tokenizer_hash != self.expected_tokenizer_hash:
            return {"accepted": False, "reason": "SHARD_TOKENIZER_HASH_MISMATCH"}

        # 3. Verify live shard split files & deterministic shard_content_hash
        for sp in ("train", "validation", "test"):
            sp_path = os.path.join(sm.shard_dir, f"{sp}.jsonl")
            if not os.path.isfile(sp_path):
                return {"accepted": False, "reason": f"SHARD_SPLIT_MISSING:{sp}"}
            if sha256_file(sp_path) != sm.split_hashes.get(sp):
                return {"accepted": False, "reason": f"SHARD_SPLIT_HASH_MISMATCH:{sp}"}

        live_shard_hash = _compute_deterministic_shard_hash(sm.shard_dir)
        if live_shard_hash != sm.shard_content_hash:
            return {"accepted": False, "reason": "SHARD_CONTENT_HASH_TAMPERED"}

        # 4. Duplicate shard & range overlap detection
        if sm.shard_id in self.accepted_shards:
            existing = self.accepted_shards[sm.shard_id]
            if existing.shard_content_hash != sm.shard_content_hash:
                return {"accepted": False, "reason": "DUPLICATE_SHARD_HASH_CONFLICT"}
            return {"accepted": False, "reason": "DUPLICATE_SHARD_ALREADY_ACCEPTED"}

        for prev in self.accepted_shards.values():
            if prev.dataset_id == sm.dataset_id:
                overlaps = not (sm.end_offset <= prev.start_offset or sm.start_offset >= prev.end_offset)
                if overlaps:
                    return {"accepted": False, "reason": f"OVERLAPPING_SHARD_RANGE_WITH:{prev.shard_id}"}

        self.accepted_shards[sm.shard_id] = sm
        return {
            "accepted": True,
            "shard_id": sm.shard_id,
            "worker_node_id": sm.worker_node_id,
            "shard_content_hash": sm.shard_content_hash,
        }

    def assemble_dataset(
        self,
        dataset_id: str,
        output_dir: str,
        approval_evidence: ReviewerApprovalEvidence | Dict[str, Any],
        mode: str = "pretraining",
    ) -> Dict[str, Any]:
        """Merge accepted non-overlapping shards in deterministic order with cross-shard dedup."""
        shards = sorted(
            [s for s in self.accepted_shards.values() if s.dataset_id == dataset_id],
            key=lambda s: s.start_offset,
        )
        if not shards:
            raise ValueError(f"No accepted shards available for dataset '{dataset_id}'.")

        os.makedirs(output_dir, exist_ok=True)
        dedup_db = os.path.join(output_dir, "fingerprints.db")
        if os.path.exists(dedup_db):
            os.remove(dedup_db)

        split_counts = {"train": 0, "validation": 0, "test": 0}
        split_tokens = {"train": 0, "validation": 0, "test": 0}
        lang_dist: Dict[str, int] = {}
        cross_shard_dups = 0
        raw_total = sum(s.raw_records for s in shards)
        rejected_total = sum(s.rejected_records for s in shards)

        with SQLiteStreamingDeduplicator(dedup_db) as dedup:
            for sp in ("train", "validation", "test"):
                out_p = os.path.join(output_dir, f"{sp}.jsonl")
                with open(out_p, "w", encoding="utf-8") as out_f:
                    for sh in shards:
                        in_p = os.path.join(sh.shard_dir, f"{sp}.jsonl")
                        with open(in_p, "r", encoding="utf-8") as in_f:
                            for ln in in_f:
                                if not ln.strip():
                                    continue
                                obj = json.loads(ln)
                                key_txt = (
                                    json.dumps(obj["messages"], ensure_ascii=False, sort_keys=True)
                                    if "messages" in obj
                                    else str(obj.get("text", ""))
                                )
                                d_res = dedup.check_and_register(
                                    text=key_txt,
                                    dataset_id=dataset_id,
                                    source_doc_id=obj.get("source_doc_id"),
                                    requested_split=sp,
                                )
                                if not d_res["accepted"]:
                                    cross_shard_dups += 1
                                    rejected_total += 1
                                    continue
                                out_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                                split_counts[sp] += 1
                                split_tokens[sp] += int(obj.get("token_count") or 0)
                                lg = str(obj.get("language") or "id")
                                lang_dist[lg] = lang_dist.get(lg, 0) + 1
            dedup.commit()

        accepted_total = sum(split_counts.values())
        first = shards[0]
        manifest = HFDatasetManifestBuilder.build_and_save(
            dataset_dir=output_dir,
            dataset_id=dataset_id,
            repository=first.repository,
            revision=first.revision,
            category=first.category,
            languages=sorted(lang_dist.keys()),
            language_distribution=lang_dist,
            raw_records=raw_total,
            accepted_records=accepted_total,
            rejected_records=rejected_total,
            training_tokens=split_tokens["train"],
            validation_tokens=split_tokens["validation"],
            test_tokens=split_tokens["test"],
            split_counts=split_counts,
            tokenizer=self.tokenizer,
            approval_evidence=approval_evidence,
            mode=mode,
            quality_stats={
                "assembled_from_shards": [s.shard_id for s in shards],
                "worker_nodes": sorted({s.worker_node_id for s in shards}),
                "cross_shard_duplicates_removed": cross_shard_dups,
            },
            signer_identity=self.identity,
        )

        if self.registry is not None and self.registry.get(dataset_id) is not None:
            cur_st = self.registry.get(dataset_id)["status"]  # type: ignore[index]
            if cur_st in (DatasetStatus.APPROVED.value, DatasetStatus.DOWNLOADING.value):
                self.registry.update_processing_progress(
                    dataset_id=dataset_id,
                    status=DatasetStatus.PROCESSING,
                    note=f"Assembling {len(shards)} verified worker shards",
                )
            self.registry.update_processing_progress(
                dataset_id=dataset_id,
                status=DatasetStatus.VALIDATED,
                download_progress=1.0,
                filtering_progress=1.0,
                raw_records=raw_total,
                accepted_records=accepted_total,
                rejected_records=rejected_total,
                training_tokens=split_tokens["train"],
                validation_tokens=split_tokens["validation"],
                quality_score=0.85,
                manifest_path=os.path.join(output_dir, "dataset_manifest.json"),
                content_hash=manifest["content_hash"],
                tokenizer_hash=manifest["tokenizer_hash"],
            )
            if accepted_total > 0:
                self.registry.mark_ready_for_training(dataset_id)

        return {
            "status": "READY_FOR_TRAINING" if accepted_total > 0 else "EMPTY",
            "shards_assembled": len(shards),
            "cross_shard_duplicates_removed": cross_shard_dups,
            "manifest": manifest,
        }
