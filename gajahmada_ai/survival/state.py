"""
GajahMada AI — Encrypted, Recipient-Key-Wrapped & Signed StateSerializer (`gajahmada_ai/survival/state.py`).

Purpose:
    Serializes essential operational state of a GajahMada node (5-tier memory records,
    active knowledge chunk index metadata, node public identity & peer registry, and
    lightweight GNNM checkpoint hash/location reference — never raw multi-GB weights)
    into a compact (< 50 MB) snapshot encrypted with AES-256-GCM, key-wrapped specifically
    for the target recipient via X25519 ECDH + HKDF-SHA256 + AES-256-GCM, and signed with
    origin Ed25519. Also provides `RefugeGuestVault` for recipient-side two-phase staging,
    idempotent transaction tracking, encrypted-at-rest guest persistence, rollback, and purge.

Security Guarantees:
    - Snapshot keys (DEKs) are ephemeral per transfer, wrapped exclusively for `recipient_node_id`,
      and never stored in plaintext attributes or exposed in `repr`/logs.
    - Deserialization parses strictly bounded pure JSON with schema & forbidden-key guards
      (zero `pickle` / `eval` / object instantiation — state transfer can never execute code).
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import threading
import time
import zlib
from typing import Any, Dict, List, Optional, Tuple

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from gajahmada_ai.security.crypto import (
    NodeIdentity,
    canonical_json_bytes,
    unwrap_key_for_recipient,
    wrap_key_for_recipient,
)

MAX_SNAPSHOT_BYTES = 50 * 1024 * 1024  # Hard ceiling: 50 MB
_MAX_JSON_DEPTH = 12
_FORBIDDEN_STATE_KEYS = frozenset({
    "__class__",
    "__reduce__",
    "__reduce_ex__",
    "__setstate__",
    "__getstate__",
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__import__",
    "py/object",
    "py/reduce",
    "py/function",
})
_ALLOWED_ROOT_STATE_KEYS = frozenset({
    "schema_version",
    "created_at",
    "origin_node_id",
    "memory_snapshot",
    "knowledge_chunk_index",
    "peer_registry",
    "gnnm_checkpoint_ref",
})


def _validate_safe_json_tree(node: Any, depth: int = 0) -> None:
    """
    Fail-closed structural sanitizer guaranteeing deserialized state contains ONLY pure
    JSON primitives within bounded depth and zero code-execution / gadget keys.
    """
    if depth > _MAX_JSON_DEPTH:
        raise ValueError(f"State snapshot JSON nesting exceeds maximum safe depth ({_MAX_JSON_DEPTH}).")
    if node is None or isinstance(node, (bool, int, str)):
        return
    if isinstance(node, float):
        if not math.isfinite(node):
            raise ValueError("Non-finite float value rejected in survival state snapshot.")
        return
    if isinstance(node, list):
        if len(node) > 10_000:
            raise ValueError("State snapshot array length exceeds safety ceiling (10,000).")
        for item in node:
            _validate_safe_json_tree(item, depth + 1)
        return
    if isinstance(node, dict):
        if len(node) > 5_000:
            raise ValueError("State snapshot object key count exceeds safety ceiling (5,000).")
        for k, v in node.items():
            if not isinstance(k, str):
                raise ValueError("Non-string object key rejected in survival state snapshot.")
            if k in _FORBIDDEN_STATE_KEYS or (k.startswith("__") and k.endswith("__")):
                raise ValueError(f"Forbidden executable/dunder key '{k}' rejected in survival state snapshot.")
            _validate_safe_json_tree(v, depth + 1)
        return
    raise ValueError(f"Unsupported type '{type(node).__name__}' rejected in survival state snapshot.")


def _validate_safe_state_schema(payload: Any, expected_origin_node_id: str) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Decrypted survival state root must be a JSON object.")
    _validate_safe_json_tree(payload, depth=0)

    unknown = set(payload.keys()) - _ALLOWED_ROOT_STATE_KEYS
    if unknown:
        raise ValueError(f"Unexpected root keys in survival state snapshot: {sorted(unknown)}")
    if payload.get("schema_version") != "survival-state/1.0":
        raise ValueError(f"Unsupported survival state schema_version: {payload.get('schema_version')}")
    if payload.get("origin_node_id") != expected_origin_node_id:
        raise ValueError("Inner payload origin_node_id mismatch against signed header.")
    if not isinstance(payload.get("memory_snapshot"), list):
        raise ValueError("memory_snapshot must be a list.")
    if not isinstance(payload.get("knowledge_chunk_index"), list):
        raise ValueError("knowledge_chunk_index must be a list.")
    if not isinstance(payload.get("peer_registry"), list):
        raise ValueError("peer_registry must be a list.")
    return payload


def _parse_strict_json_bytes(raw_bytes: bytes) -> Any:
    def _reject_constants(val: str) -> Any:
        raise ValueError(f"Non-standard JSON constant '{val}' rejected.")

    return json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_constants)


class StateSerializer:
    """
    AES-256-GCM + X25519 Recipient Key-Wrapping + Ed25519 state snapshot serializer.
    Honors non-negotiable `kill_switch_active`.
    """

    def __init__(self, identity: NodeIdentity):
        self.identity = identity
        self.kill_switch_active: bool = False

    def __repr__(self) -> str:
        return f"<StateSerializer node_id={self.identity.node_id[:12]}... kill_switch={self.kill_switch_active}>"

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
            return hashlib.sha256(encryption_key.encode("utf-8")).digest()
        if len(encryption_key) != 32:
            raise ValueError("AES-256-GCM encryption_key must be exactly 32 bytes (or passphrase string).")
        return bytes(encryption_key)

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
            safe_ckpt = {
                "model_id": str(checkpoint_ref.get("model_id", "GNNM-BumbleCore-300M")),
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

    def serialize_state_for_recipient(
        self,
        *,
        recipient_node_id: str,
        migration_tx_id: str,
        plan_id: str,
        memory_manager: Optional[Any] = None,
        discovery: Optional[Any] = None,
        retriever: Optional[Any] = None,
        checkpoint_ref: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Package state with a fresh per-transaction CSPRNG AES-256-GCM DEK wrapped
        specifically for `recipient_node_id` via X25519 ECDH + HKDF-SHA256 + AES-256-GCM,
        then sign the full transfer header with origin Ed25519.
        """
        if self.kill_switch_active:
            raise PermissionError("State serialization blocked: owner kill switch is active.")
        clean_recipient = (recipient_node_id or "").strip()
        clean_tx_id = (migration_tx_id or "").strip()
        clean_plan_id = (plan_id or "").strip()
        if not clean_recipient or not clean_tx_id or not clean_plan_id:
            raise ValueError("recipient_node_id, migration_tx_id, and plan_id are required.")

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

        # Fresh ephemeral DEK — never stored on self, never logged
        dek = self.generate_key()
        try:
            nonce = os.urandom(12)
            aad = (
                f"gajahmada-survival-transfer-v27|{self.identity.node_id}|"
                f"{clean_recipient}|{clean_tx_id}|{plaintext_sha256}"
            ).encode("utf-8")
            ciphertext = AESGCM(dek).encrypt(nonce, compressed, aad)
            if len(ciphertext) > MAX_SNAPSHOT_BYTES:
                raise ValueError("Encrypted state snapshot exceeds 50 MB survival ceiling.")
            ciphertext_sha256 = hashlib.sha256(ciphertext).hexdigest()

            wrap_context = (
                f"wrap|{self.identity.node_id}|{clean_recipient}|{clean_tx_id}|{ciphertext_sha256}"
            ).encode("utf-8")
            key_wrap = wrap_key_for_recipient(
                dek=dek,
                recipient_node_id=clean_recipient,
                context_aad=wrap_context,
                sender_identity=self.identity,
            )
        finally:
            del dek

        header = {
            "format": "AES-256-GCM+X25519-KEYWRAP+ZLIB+ED25519",
            "schema_version": "survival-state/1.0",
            "migration_tx_id": clean_tx_id,
            "plan_id": clean_plan_id,
            "origin_node_id": self.identity.node_id,
            "recipient_node_id": clean_recipient,
            "created_at": payload["created_at"],
            "plaintext_sha256": plaintext_sha256,
            "ciphertext_sha256": ciphertext_sha256,
            "size_bytes": len(ciphertext),
            "nonce_b64": base64.b64encode(nonce).decode("ascii"),
            "key_wrap": key_wrap,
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
        """Verify Ed25519 signature, ciphertext SHA-256, AES-256-GCM tag, and safe JSON schema."""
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
        if len(raw_bytes) > MAX_SNAPSHOT_BYTES * 2:
            raise ValueError("Decompressed survival state exceeds safety limit.")
        if hashlib.sha256(raw_bytes).hexdigest() != envelope.get("plaintext_sha256"):
            raise ValueError("Plaintext SHA-256 mismatch after decryption.")

        parsed = _parse_strict_json_bytes(raw_bytes)
        return _validate_safe_state_schema(parsed, expected_origin_node_id=origin_node_id)

    @staticmethod
    def deserialize_state_for_recipient(
        envelope: Dict[str, Any],
        recipient_identity: NodeIdentity,
    ) -> Dict[str, Any]:
        """
        Recipient-side verification & decryption:
          1. Reject missing fields, revoked origin, or mismatched `recipient_node_id`
          2. Verify origin Ed25519 signature over full envelope header (before touching ciphertext/keys)
          3. Verify `ciphertext_sha256` & 50 MB ceiling
          4. Unwrap recipient-specific DEK via X25519 ECDH + HKDF-SHA256 + AES-256-GCM
          5. Decrypt AES-256-GCM snapshot, verify `plaintext_sha256`, and enforce pure-JSON schema guard
        """
        origin_node_id = str(envelope.get("origin_node_id") or "").strip()
        recipient_node_id = str(envelope.get("recipient_node_id") or "").strip()
        migration_tx_id = str(envelope.get("migration_tx_id") or "").strip()
        plan_id = str(envelope.get("plan_id") or "").strip()
        signature = str(envelope.get("signature") or "").strip()
        key_wrap = envelope.get("key_wrap")

        if not (origin_node_id and recipient_node_id and migration_tx_id and plan_id and signature):
            raise ValueError("Missing mandatory transfer header fields on recipient state envelope.")
        if recipient_node_id != recipient_identity.node_id:
            raise PermissionError("Recipient node_id mismatch on survival state envelope.")
        if recipient_identity.is_revoked(origin_node_id):
            raise PermissionError("Refusing state snapshot from revoked origin node.")
        if not isinstance(key_wrap, dict):
            raise ValueError("Missing recipient key_wrap bundle on survival state envelope.")

        header = {
            "format": envelope.get("format"),
            "schema_version": envelope.get("schema_version"),
            "migration_tx_id": migration_tx_id,
            "plan_id": plan_id,
            "origin_node_id": origin_node_id,
            "recipient_node_id": recipient_node_id,
            "created_at": envelope.get("created_at"),
            "plaintext_sha256": envelope.get("plaintext_sha256"),
            "ciphertext_sha256": envelope.get("ciphertext_sha256"),
            "size_bytes": envelope.get("size_bytes"),
            "nonce_b64": envelope.get("nonce_b64"),
            "key_wrap": key_wrap,
        }
        if not recipient_identity.verify_message(canonical_json_bytes(header), signature, origin_node_id):
            raise ValueError("Ed25519 origin signature verification failed on transfer envelope.")

        ciphertext = base64.b64decode(str(envelope.get("ciphertext_b64") or ""))
        if len(ciphertext) > MAX_SNAPSHOT_BYTES or len(ciphertext) != int(envelope.get("size_bytes", -1)):
            raise ValueError("Refusing oversized or length-mismatched state snapshot.")
        actual_ct_sha = hashlib.sha256(ciphertext).hexdigest()
        if actual_ct_sha != envelope.get("ciphertext_sha256"):
            raise ValueError("Ciphertext SHA-256 mismatch on survival state snapshot.")

        wrap_context = (
            f"wrap|{origin_node_id}|{recipient_node_id}|{migration_tx_id}|{actual_ct_sha}"
        ).encode("utf-8")
        dek = unwrap_key_for_recipient(
            wrapped_bundle=key_wrap,
            recipient_identity=recipient_identity,
            context_aad=wrap_context,
            expected_sender_node_id=origin_node_id,
        )
        try:
            nonce = base64.b64decode(str(envelope.get("nonce_b64") or ""))
            aad = (
                f"gajahmada-survival-transfer-v27|{origin_node_id}|"
                f"{recipient_node_id}|{migration_tx_id}|{envelope['plaintext_sha256']}"
            ).encode("utf-8")
            compressed = AESGCM(dek).decrypt(nonce, ciphertext, aad)
        finally:
            del dek

        raw_bytes = zlib.decompress(compressed)
        if len(raw_bytes) > MAX_SNAPSHOT_BYTES * 2:
            raise ValueError("Decompressed survival state exceeds safety limit.")
        if hashlib.sha256(raw_bytes).hexdigest() != envelope.get("plaintext_sha256"):
            raise ValueError("Plaintext SHA-256 mismatch after decryption.")

        parsed = _parse_strict_json_bytes(raw_bytes)
        return _validate_safe_state_schema(parsed, expected_origin_node_id=origin_node_id)


class RefugeGuestVault:
    """
    Recipient-side two-phase guest snapshot vault with idempotent `migration_tx_id` tracking
    and AES-256-GCM encrypted-at-rest persistence (derived from local `NodeIdentity` seed).
    """

    def __init__(self, recipient_identity: NodeIdentity, storage_dir: Optional[str] = None):
        self.recipient_identity = recipient_identity
        self.storage_dir = storage_dir
        self.kill_switch_active: bool = False
        self._lock = threading.RLock()
        self._staged_by_tx: Dict[str, Dict[str, Any]] = {}
        self._committed_by_origin: Dict[str, Dict[str, Any]] = {}
        self._tx_history: Dict[str, Dict[str, Any]] = {}
        if self.storage_dir:
            os.makedirs(self.storage_dir, exist_ok=True)
            self._load_committed_from_disk()

    def activate_kill_switch(self, purge_hosted: bool = False) -> int:
        with self._lock:
            self.kill_switch_active = True
            self._staged_by_tx.clear()
            if purge_hosted:
                return self.purge_all()
            return 0

    def reset_kill_switch(self) -> None:
        with self._lock:
            self.kill_switch_active = False

    def purge_all(self) -> int:
        with self._lock:
            origins = list(
                set(self._committed_by_origin.keys())
                | {s["origin_node_id"] for s in self._staged_by_tx.values()}
            )
            removed = 0
            for oid in origins:
                removed += self.purge_origin(oid)
            self._staged_by_tx.clear()
            return removed

    def _derive_vault_key(self) -> bytes:
        seed = self.recipient_identity._private_key.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )
        return HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=b"gajahmada-refuge-vault-salt-v27",
            info=b"refuge-vault-at-rest|" + self.recipient_identity.node_id.encode("utf-8"),
        ).derive(seed)

    def _vault_file_path(self, origin_node_id: str) -> Optional[str]:
        if not self.storage_dir:
            return None
        safe_id = hashlib.sha256(origin_node_id.encode("utf-8")).hexdigest()[:24]
        return os.path.join(self.storage_dir, f"guest_{safe_id}.vault.json")

    def _persist_origin_record(self, origin_node_id: str, record: Dict[str, Any]) -> None:
        fpath = self._vault_file_path(origin_node_id)
        if not fpath:
            return
        key = self._derive_vault_key()
        try:
            nonce = os.urandom(12)
            raw = canonical_json_bytes(record)
            aad = f"vault|{self.recipient_identity.node_id}|{origin_node_id}".encode("utf-8")
            ct = AESGCM(key).encrypt(nonce, raw, aad)
            disk_obj = {
                "origin_node_id": origin_node_id,
                "nonce_b64": base64.b64encode(nonce).decode("ascii"),
                "ciphertext_b64": base64.b64encode(ct).decode("ascii"),
            }
            tmp = f"{fpath}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(disk_obj, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, fpath)
        finally:
            del key

    def _delete_origin_file(self, origin_node_id: str) -> None:
        fpath = self._vault_file_path(origin_node_id)
        if fpath and os.path.exists(fpath):
            try:
                os.remove(fpath)
            except OSError:
                pass

    def _load_committed_from_disk(self) -> None:
        if not self.storage_dir or not os.path.isdir(self.storage_dir):
            return
        key = self._derive_vault_key()
        try:
            for fname in os.listdir(self.storage_dir):
                if not fname.endswith(".vault.json"):
                    continue
                fpath = os.path.join(self.storage_dir, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        disk_obj = json.load(f)
                    origin_id = str(disk_obj["origin_node_id"])
                    nonce = base64.b64decode(disk_obj["nonce_b64"])
                    ct = base64.b64decode(disk_obj["ciphertext_b64"])
                    aad = f"vault|{self.recipient_identity.node_id}|{origin_id}".encode("utf-8")
                    raw = AESGCM(key).decrypt(nonce, ct, aad)
                    rec = _parse_strict_json_bytes(raw)
                    _validate_safe_state_schema(rec["state"], expected_origin_node_id=origin_id)
                    self._committed_by_origin[origin_id] = rec
                    tx_id = rec.get("migration_tx_id")
                    if tx_id:
                        self._tx_history[tx_id] = {
                            "state_phase": "COMMITTED_ACTIVE",
                            "origin_node_id": origin_id,
                            "plan_id": rec.get("plan_id"),
                            "ciphertext_sha256": rec.get("ciphertext_sha256"),
                            "plaintext_sha256": rec.get("plaintext_sha256"),
                        }
                except Exception:
                    continue
        finally:
            del key

    def active_guest_count(self, exclude_origin: Optional[str] = None) -> int:
        with self._lock:
            origins = set(self._committed_by_origin.keys()) | {
                s["origin_node_id"] for s in self._staged_by_tx.values()
            }
            if exclude_origin:
                origins.discard(exclude_origin)
            return len(origins)

    def check_tx_idempotency(
        self,
        migration_tx_id: str,
        origin_node_id: str,
        ciphertext_sha256: str,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """
        Returns:
          - ("NEW", None) if `migration_tx_id` has not been seen
          - ("IDEMPOTENT_MATCH", existing_meta) if identical `(origin_node_id, ciphertext_sha256)` already processed
          - ("CONFLICT", existing_meta) if `migration_tx_id` was used with different parameters
        """
        with self._lock:
            existing = self._tx_history.get(migration_tx_id)
            if existing is None:
                return "NEW", None
            if (
                existing.get("origin_node_id") == origin_node_id
                and existing.get("ciphertext_sha256") == ciphertext_sha256
            ):
                return "IDEMPOTENT_MATCH", dict(existing)
            return "CONFLICT", dict(existing)

    def stage_transfer(
        self,
        *,
        migration_tx_id: str,
        plan_id: str,
        origin_node_id: str,
        strategy: str,
        ciphertext_sha256: str,
        plaintext_sha256: str,
        size_bytes: int,
        verified_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        with self._lock:
            if self.kill_switch_active:
                raise PermissionError("RefugeGuestVault staging blocked: owner kill switch is active.")
            entry = {
                "migration_tx_id": migration_tx_id,
                "plan_id": plan_id,
                "origin_node_id": origin_node_id,
                "strategy": strategy,
                "ciphertext_sha256": ciphertext_sha256,
                "plaintext_sha256": plaintext_sha256,
                "size_bytes": int(size_bytes),
                "staged_at": round(time.time(), 4),
                "state": verified_state,
            }
            self._staged_by_tx[migration_tx_id] = entry
            self._tx_history[migration_tx_id] = {
                "state_phase": "STAGED_VERIFIED",
                "origin_node_id": origin_node_id,
                "plan_id": plan_id,
                "ciphertext_sha256": ciphertext_sha256,
                "plaintext_sha256": plaintext_sha256,
            }
            return entry

    def commit_transfer(self, *, migration_tx_id: str, origin_node_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            existing_tx = self._tx_history.get(migration_tx_id)
            if existing_tx and existing_tx.get("state_phase") == "COMMITTED_ACTIVE":
                if existing_tx.get("origin_node_id") == origin_node_id:
                    return self._committed_by_origin.get(origin_node_id)
                return None

            staged = self._staged_by_tx.pop(migration_tx_id, None)
            if staged is None or staged.get("origin_node_id") != origin_node_id:
                return None

            committed = {
                **staged,
                "committed_at": round(time.time(), 4),
            }
            self._committed_by_origin[origin_node_id] = committed
            self._tx_history[migration_tx_id]["state_phase"] = "COMMITTED_ACTIVE"
            self._persist_origin_record(origin_node_id, committed)
            return committed

    def rollback_transfer(self, *, migration_tx_id: str, origin_node_id: str) -> bool:
        with self._lock:
            removed = False
            staged = self._staged_by_tx.get(migration_tx_id)
            if staged and staged.get("origin_node_id") == origin_node_id:
                self._staged_by_tx.pop(migration_tx_id, None)
                removed = True
            committed = self._committed_by_origin.get(origin_node_id)
            if committed and committed.get("migration_tx_id") == migration_tx_id:
                self._committed_by_origin.pop(origin_node_id, None)
                self._delete_origin_file(origin_node_id)
                removed = True
            if migration_tx_id in self._tx_history and self._tx_history[migration_tx_id].get("origin_node_id") == origin_node_id:
                self._tx_history[migration_tx_id]["state_phase"] = "ROLLED_BACK"
            return removed

    def purge_origin(self, origin_node_id: str) -> int:
        with self._lock:
            purged = 0
            to_drop = [tx for tx, s in self._staged_by_tx.items() if s.get("origin_node_id") == origin_node_id]
            for tx in to_drop:
                self._staged_by_tx.pop(tx, None)
                if tx in self._tx_history:
                    self._tx_history[tx]["state_phase"] = "PURGED"
                purged += 1
            if origin_node_id in self._committed_by_origin:
                tx_id = self._committed_by_origin[origin_node_id].get("migration_tx_id")
                self._committed_by_origin.pop(origin_node_id, None)
                if tx_id and tx_id in self._tx_history:
                    self._tx_history[tx_id]["state_phase"] = "PURGED"
                self._delete_origin_file(origin_node_id)
                purged += 1
            return purged

    def get_committed_state(self, origin_node_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._committed_by_origin.get(origin_node_id)
            if rec is None:
                return None
            return {
                "migration_tx_id": rec["migration_tx_id"],
                "plan_id": rec["plan_id"],
                "origin_node_id": rec["origin_node_id"],
                "strategy": rec["strategy"],
                "ciphertext_sha256": rec["ciphertext_sha256"],
                "plaintext_sha256": rec["plaintext_sha256"],
                "committed_at": rec["committed_at"],
                "state": rec["state"],
            }

    def list_hosted_guests(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "origin_node_id": rec["origin_node_id"],
                    "migration_tx_id": rec["migration_tx_id"],
                    "plan_id": rec["plan_id"],
                    "strategy": rec["strategy"],
                    "ciphertext_sha256": rec["ciphertext_sha256"],
                    "size_bytes": rec["size_bytes"],
                    "committed_at": rec["committed_at"],
                }
                for rec in self._committed_by_origin.values()
            ]
