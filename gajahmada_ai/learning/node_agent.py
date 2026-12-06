"""
GajahMada AI — Autonomous Collaborative Node Training Agent (`Phase 4`).

Capabilities:
- Ed25519 `NodeIdentity` registration & request signing
- Hardware capability probing (CPU, GPU, RAM, VRAM, free disk; CPU-only nodes eligible)
- Coordinator job signature & expiration verification
- Authorized base checkpoint loading + local `GNNMTrainer` execution with atomic recovery
- Binary `.safetensors` delta computation, gzip compression, and chunked upload
- Heartbeat, progress, and error reporting
"""
from __future__ import annotations

import os
import platform
import shutil
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import psutil

from gajahmada_ai.gnnm.config import GNNMConfig
from gajahmada_ai.gnnm.model import HAS_TORCH, torch
from gajahmada_ai.gnnm.recovery import sha256_file
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.gnnm.trainer import GNNMTrainer
from gajahmada_ai.learning.collaborative import CollaborativeTrainingCoordinator
from gajahmada_ai.learning.safetensors_aggregation import (
    compute_safetensors_delta,
    load_checkpoint_weights_any,
)
from gajahmada_ai.security.crypto import NodeIdentity, canonical_json_bytes


def detect_hardware_capabilities(work_dir: str = ".") -> Dict[str, Any]:
    """Detect CPU, RAM, disk, and GPU/VRAM capabilities for coordinator scheduling."""
    os.makedirs(work_dir, exist_ok=True)
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(work_dir)
    has_gpu = False
    gpu_name: Optional[str] = None
    vram_mb = 0
    if HAS_TORCH and torch.cuda.is_available():
        has_gpu = True
        gpu_name = torch.cuda.get_device_name(0)
        vram_mb = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))

    return {
        "cpu_cores": int(os.cpu_count() or 1),
        "ram_mb": int(vm.total // (1024 * 1024)),
        "ram_available_mb": int(vm.available // (1024 * 1024)),
        "disk_free_mb": int(disk.free // (1024 * 1024)),
        "has_gpu": has_gpu,
        "gpu_name": gpu_name,
        "vram_mb": vram_mb,
        "compute_tier": "gpu" if has_gpu else "cpu",
        "platform": platform.platform(),
    }


class NodeTrainingAgent:
    """Autonomous collaborative training worker bound to an Ed25519 `NodeIdentity`."""

    def __init__(
        self,
        *,
        identity: NodeIdentity,
        work_dir: str,
        coordinator: Optional[CollaborativeTrainingCoordinator] = None,
        chunk_size_bytes: int = 262_144,
    ):
        self.identity = identity
        self.work_dir = os.path.abspath(work_dir)
        self.coordinator = coordinator
        self.chunk_size_bytes = max(1024, int(chunk_size_bytes))
        os.makedirs(self.work_dir, exist_ok=True)

    def _sign_payload(self, payload: Dict[str, Any]) -> Tuple[str, str, float]:
        nonce = uuid.uuid4().hex
        ts = time.time()
        body = canonical_json_bytes(
            {**payload, "node_id": self.identity.node_id, "nonce": nonce, "timestamp_epoch": ts}
        )
        return self.identity.sign_message(body), nonce, ts

    def register(self) -> Dict[str, Any]:
        if self.coordinator is None:
            raise RuntimeError("Coordinator adapter is required.")
        caps = detect_hardware_capabilities(self.work_dir)
        payload = {"action": "register_node", "capabilities": caps}
        sig, nonce, ts = self._sign_payload(payload)
        return self.coordinator.register_node(
            node_id=self.identity.node_id,
            ed25519_pubkey=self.identity.node_id,
            capabilities=caps,
            signature=sig,
            nonce=nonce,
            timestamp_epoch=ts,
        )

    @staticmethod
    def verify_signed_job(job: Dict[str, Any]) -> None:
        if float(job["expires_at_epoch"]) < time.time():
            raise ValueError(f"Job '{job['job_id']}' expired before execution.")
        signed_job_payload = canonical_json_bytes(
            {
                "job_id": job["job_id"],
                "round_id": job["round_id"],
                "shard_index": job["shard_index"],
                "base_checkpoint_sha256": job["base_checkpoint_sha256"],
                "dataset_id": job["dataset_id"],
                "dataset_manifest_sha256": job["dataset_manifest_sha256"],
                "training_config": job["training_config"],
                "job_nonce": job["job_nonce"],
                "expires_at_epoch": job["expires_at_epoch"],
            }
        )
        if not NodeIdentity(key_path=None).verify_message(signed_job_payload, job["coordinator_signature"], job["coordinator_pubkey"]):
            raise ValueError(f"Invalid coordinator signature on job '{job['job_id']}'.")

    def execute_one_job(
        self,
        *,
        local_token_pairs: List[Tuple[List[int], List[int]]],
        val_sequences: Optional[List[Tuple[List[int], List[int]]]] = None,
        compress_delta: bool = True,
    ) -> Optional[Dict[str, Any]]:
        if self.coordinator is None:
            raise RuntimeError("Coordinator adapter is required.")
        if not HAS_TORCH:
            raise ImportError("PyTorch (`torch`) is required to run local training.")

        sig_c, nonce_c, ts_c = self._sign_payload({"action": "claim_job"})
        job = self.coordinator.claim_job(
            node_id=self.identity.node_id,
            signature=sig_c,
            nonce=nonce_c,
            timestamp_epoch=ts_c,
        )
        if job is None:
            return None

        self.verify_signed_job(job)
        job_id = job["job_id"]
        round_id = job["round_id"]
        base_dir = job["base_checkpoint_dir"]

        # Verify base checkpoint hash before training
        st_p = os.path.join(base_dir, "model.safetensors")
        pt_p = os.path.join(base_dir, "model.pt")
        actual_base_sha = sha256_file(st_p) if os.path.isfile(st_p) else sha256_file(pt_p)
        if actual_base_sha != job["base_checkpoint_sha256"]:
            raise ValueError(f"Base checkpoint SHA-256 mismatch: {actual_base_sha} != {job['base_checkpoint_sha256']}")

        hb_payload = {"action": "heartbeat", "job_id": job_id, "status": "RUNNING", "progress": {"step": 0}, "error": None}
        hb_sig, hb_nonce, hb_ts = self._sign_payload(hb_payload)
        self.coordinator.report_heartbeat(
            node_id=self.identity.node_id,
            job_id=job_id,
            status="RUNNING",
            progress={"step": 0},
            error=None,
            signature=hb_sig,
            nonce=hb_nonce,
            timestamp_epoch=hb_ts,
        )

        # Load authorized checkpoint + run local training
        cfg = GNNMConfig.load(os.path.join(base_dir, "config.json"))
        tok = GNNMBPETokenizer.load(os.path.join(base_dir, "tokenizer.json"))
        tr_cfg = job["training_config"]
        trainer = GNNMTrainer(
            cfg=cfg,
            tokenizer=tok,
            lr=float(tr_cfg.get("lr", 3e-4)),
            seed=int(tr_cfg.get("seed", 42)) + int(job["shard_index"]),
            precision="fp32",
        )
        base_sd = load_checkpoint_weights_any(base_dir, device=trainer.device)
        trainer.model.load_state_dict(base_sd, strict=True)

        train_res = trainer.train_steps(
            local_token_pairs,
            steps=int(tr_cfg.get("steps", 2)),
            batch_size=min(int(tr_cfg.get("batch_size", 2)), len(local_token_pairs)),
            warmup_steps=int(tr_cfg.get("warmup_steps", 0)),
        )
        local_ckpt_dir = os.path.join(self.work_dir, job_id, "checkpoint")
        trainer.save_resumable_checkpoint(local_ckpt_dir, metrics=train_res, stream_source=local_token_pairs)

        # Compute binary Safetensors delta + optional gzip compression
        delta_path = os.path.join(self.work_dir, job_id, "update_delta.safetensors")
        delta_meta = compute_safetensors_delta(
            base_dir,
            trainer.model.state_dict(),
            delta_path,
            compress_gzip=compress_delta,
            metadata={"node_id": self.identity.node_id, "job_id": job_id, "round_id": round_id},
        )

        # Chunked binary upload
        beg_payload = {
            "action": "begin_upload",
            "job_id": job_id,
            "expected_sha256": delta_meta["transport_sha256"],
            "compressed": bool(delta_meta["compressed"]),
        }
        beg_sig, beg_nonce, beg_ts = self._sign_payload(beg_payload)
        upload_id = self.coordinator.begin_chunked_upload(
            node_id=self.identity.node_id,
            job_id=job_id,
            expected_sha256=delta_meta["transport_sha256"],
            compressed=bool(delta_meta["compressed"]),
            signature=beg_sig,
            nonce=beg_nonce,
            timestamp_epoch=beg_ts,
        )
        with open(delta_meta["transport_path"], "rb") as uf:
            while True:
                chunk = uf.read(self.chunk_size_bytes)
                if not chunk:
                    break
                self.coordinator.append_upload_chunk(upload_id, chunk)

        sub_payload = {
            "action": "submit_update",
            "upload_id": upload_id,
            "job_id": job_id,
            "round_id": round_id,
            "base_checkpoint_sha256": job["base_checkpoint_sha256"],
            "sample_count": int(len(local_token_pairs)),
            "tokens_processed": int(train_res.get("tokens_processed") or 0),
        }
        sub_sig, sub_nonce, sub_ts = self._sign_payload(sub_payload)
        submit_res = self.coordinator.submit_chunked_update(
            upload_id=upload_id,
            node_id=self.identity.node_id,
            job_id=job_id,
            round_id=round_id,
            base_checkpoint_sha256=job["base_checkpoint_sha256"],
            sample_count=int(len(local_token_pairs)),
            tokens_processed=int(train_res.get("tokens_processed") or 0),
            reported_loss=train_res.get("final_loss"),
            signature=sub_sig,
            nonce=sub_nonce,
            timestamp_epoch=sub_ts,
            val_sequences=val_sequences,
        )
        if (
            submit_res.get("status") == "ACCEPTED"
            and self.coordinator.contribution_tracker is not None
        ):
            self.coordinator.contribution_tracker.record_training_steps(
                self.identity.node_id,
                max(1, int(train_res.get("steps") or len(local_token_pairs))),
                signer=self.identity,
                evidence_ref=f"collab:{round_id}:{job_id}",
                evidence_hash=delta_meta["safetensors_sha256"],
            )
        return {
            "job_id": job_id,
            "round_id": round_id,
            "node_id": self.identity.node_id,
            "train_result": train_res,
            "delta_meta": delta_meta,
            "submission": submit_res,
        }
