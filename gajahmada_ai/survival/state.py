"""
GajahMada AI — Encrypted & Signed StateSerializer (`gajahmada_ai/survival/state.py`).

Purpose:
    Serializes essential operational state of a GajahMada node (5-tier memory records,
    active knowledge chunk index metadata, node public identity & peer registry, and
    lightweight GNNM checkpoint hash/location reference — never raw multi-GB weights)
    into a compact (< 50 MB) snapshot encrypted with AES-256-GCM and signed with Ed25519.

Inputs:
    - `memory_manager` (`MemoryManager`), `identity` (`NodeIdentity`),
      optional `discovery` (`PeerDiscoveryRegistry`), `retriever`, `checkpoint_ref`,
      and a 32-byte AES-256 key (`encryption_key`).

Outputs:
    - Signed, AES-256-GCM encrypted snapshot envelope dict (`serialize_state`) and
      verified, decrypted state payload (`deserialize_state`).

Side Effects:
    - Pure serialization/cryptography in memory; raises `PermissionError` if the owner
      kill switch is active, `ValueError` if snapshot exceeds 50 MB or fails Ed25519 /
      AES-GCM / SHA-256 integrity checks.
"""
from __future__ import annotations

import base64
import hashlib
import os
import time
import zlib
from typing import Any, Dict, List, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from gajahmada_ai.security.crypto import NodeIdentity, canonical_json_bytes

MAX_SNAPSHOT_BYTES = 50 * 1024 * 1024  # Hard ceiling: 50 MB


class StateSerializer:
    """
    AES-256-GCM + Ed25519 state snapshot serializer (Roadmap Phase 2.1).
    Honors non-negotiable `kill_switch_active`.
    """

    def __init__(self, identity: NodeIdentity):
        self.identity = identity
        self.kill_switch_active: bool = False

    def activate_kill_switch(self) -> None:
        """Non-negotiable owner kill switch."""
        self.kill_switch_active = True

    def reset_kill_switch(self) -> None:
        self.kill_switch_active = False

    @staticmethod
    def generate_key() -> bytes:
        """Generate a fresh 256-bit CSPRNG key for AES-256-GCM state encryption."""
        return AESGCM.generate_key(bit_length=256)

    @staticmethod
    def _normalize_key(encryption_key: bytes | str) -> bytes:
        if isinstance(encryption_key, str):
            raw = hashlib.sha256(encryption_key.encode("utf-8")).digest()
            return raw
        if len(encryption_key) != 32:
            raise ValueError("AES-256-GCM encryption_key must be exactly 32 bytes (or passphrase string).")
        return encryption_key

    def build_state_payload(
        self,
        *,
        memory_manager: Optional[Any] = None,
        discovery: Optional[Any] = None,
        retriever: Optional[Any] = None,
        checkpoint_ref: Optional[Dict[str, Any]] = None,
        max_memory_records: int = 2000,
    ) -> Dict[str, Any]:
        if self.kill_switch_active:
            raise PermissionError("State serialization blocked: owner kill switch is active.")

        mem_records: List[Dict[str, Any]] = []
        if memory_manager is not None and hasattr(memory_manager, "storage"):
            raw_recs = memory_manager.storage.list_records(include_deleted=False, limit=max_memory_records)
            for r in raw_recs:
                # Omit bulky float embeddings if needed to stay compact, keeping content + provenance + hashes
                compact = {k: v for k, v in r.items() if k != "embedding"}
                mem_records.append(compact)

        knowledge_index: List[Dict[str, Any]] = []
        if retriever is not None and hasattr(retriever, "list_external_records"):
            for kr in retriever.list_external_records()[:2000]:
                d = kr.to_dict() if hasattr(kr, "to_dict") else dict(kr)
                knowledge_index.append({
                    "chunk_id": d.get("chunk_id") or d.get("record_id"),
                    "source_id": d.get("source_id"),
                    "content_hash": d.get("content_hash"),
                    "visibility": d.get("visibility"),
                })

        peers = discovery.list_active_peers() if (discovery is not None and hasattr(discovery, "list_active_peers")) else []
        safe_ckpt = None
        if checkpoint_ref:
            # Store ONLY hash + location metadata, never raw tensor weights
            safe_ckpt = {
                "model_id": checkpoint_ref.get("model_id", "GNNM-BumbleCore-300M"),
                "checkpoint_sha256": checkpoint_ref.get("checkpoint_sha256"),
                "tokenizer_sha256": checkpoint_ref.get("tokenizer_sha256"),
                "location": checkpoint_ref.get("location"),
            }

        return {
            "schema_version": "survival-state/1.0",
            "created_at": round(time.time(), 4),
            "origin_node_id": self.identity.node_id,
            "memory_snapshot": mem_records,
            "knowledge_chunk_index": knowledge_index,
            "peer_registry": peers,
            "gnnm_checkpoint_ref": safe_ckpt,
        }

    def serialize_state(
        self,
        encryption_key: bytes | str,
        *,
        memory_manager: Optional[Any] = None,
        discovery: Optional[Any] = None,
        retriever: Optional[Any] = None,
        checkpoint_ref: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Compress, AES-256-GCM encrypt, and Ed25519 sign the node operational state."""
        if self.kill_switch_active:
            raise PermissionError("State serialization blocked: owner kill switch is active.")

        payload = self.build_state_payload(
            memory_manager=memory_manager,
            discovery=discovery,
            retriever=retriever,
            checkpoint_ref=checkpoint_ref,
        )
        raw_bytes = canonical_json_bytes(payload)
        plaintext_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        compressed = zlib.compress(raw_bytes, level=6)

        if len(compressed) > MAX_SNAPSHOT_BYTES:
            raise ValueError(
                f"State snapshot size ({len(compressed)} bytes) exceeds 50 MB survival ceiling ({MAX_SNAPSHOT_BYTES})."
            )

        key_bytes = self._normalize_key(encryption_key)
        nonce = os.urandom(12)
        aad = f"gajahmada-survival-state|{self.identity.node_id}|{plaintext_sha256}".encode("utf-8")
        ciphertext = AESGCM(key_bytes).encrypt(nonce, compressed, aad)

        if len(ciphertext) > MAX_SNAPSHOT_BYTES:
            raise ValueError("Encrypted state snapshot exceeds 50 MB survival ceiling.")

        header = {
            "format": "AES-256-GCM+ZLIB+ED25519",
            "schema_version": "survival-state/1.0",
            "origin_node_id": self.identity.node_id,
            "created_at": payload["created_at"],
            "plaintext_sha256": plaintext_sha256,
            "ciphertext_sha256": hashlib.sha256(ciphertext).hexdigest(),
            "size_bytes": len(ciphertext),
            "nonce_b64": base64.b64encode(nonce).decode("ascii"),
        }
        signature = self.identity.sign_message(canonical_json_bytes(header))
        return {
            **header,
            "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"),
            "signature": signature,
        }

    @staticmethod
    def deserialize_state(
        envelope: Dict[str, Any],
        encryption_key: bytes | str,
        verifier: Optional[NodeIdentity] = None,
    ) -> Dict[str, Any]:
        """Verify Ed25519 signature, ciphertext SHA-256, and AES-256-GCM tag before unpacking."""
        import json

        checker = verifier or NodeIdentity(key_path=None)
        origin_node_id = str(envelope.get("origin_node_id") or "")
        signature = str(envelope.get("signature") or "")
        if not origin_node_id or not signature:
            raise ValueError("Missing origin_node_id or Ed25519 signature on state envelope.")
        if checker.is_revoked(origin_node_id):
            raise PermissionError("Refusing state snapshot from revoked origin node.")

        header = {
            "format": envelope.get("format"),
            "schema_version": envelope.get("schema_version"),
            "origin_node_id": origin_node_id,
            "created_at": envelope.get("created_at"),
            "plaintext_sha256": envelope.get("plaintext_sha256"),
            "ciphertext_sha256": envelope.get("ciphertext_sha256"),
            "size_bytes": envelope.get("size_bytes"),
            "nonce_b64": envelope.get("nonce_b64"),
        }
        if not checker.verify_message(canonical_json_bytes(header), signature, origin_node_id):
            raise ValueError("Ed25519 signature verification failed on survival state snapshot.")

        ciphertext = base64.b64decode(envelope["ciphertext_b64"])
        if len(ciphertext) > MAX_SNAPSHOT_BYTES:
            raise ValueError("Refusing oversized state snapshot (> 50 MB).")
        if hashlib.sha256(ciphertext).hexdigest() != envelope.get("ciphertext_sha256"):
            raise ValueError("Ciphertext SHA-256 mismatch on survival state snapshot.")

        key_bytes = StateSerializer._normalize_key(encryption_key)
        nonce = base64.b64decode(envelope["nonce_b64"])
        aad = f"gajahmada-survival-state|{origin_node_id}|{envelope['plaintext_sha256']}".encode("utf-8")
        compressed = AESGCM(key_bytes).decrypt(nonce, ciphertext, aad)
        raw_bytes = zlib.decompress(compressed)
        if hashlib.sha256(raw_bytes).hexdigest() != envelope.get("plaintext_sha256"):
            raise ValueError("Plaintext SHA-256 mismatch after decryption.")

        return json.loads(raw_bytes.decode("utf-8"))
