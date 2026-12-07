"""
GDPACS Core — Dynamic API Credential Generator, Hashing & Lifecycle Store (`Phase 1`).

Security invariants:
- Cryptographically secure 256-bit random tokens (`secrets.token_urlsafe(32)`).
- Prefix (`gm_node_`, `gm_model_`, `gm_service_`, `gm_admin_`, `gm_deploy_`) is for
  identification/redaction only — never a security mechanism.
- Raw secret is returned ONCE on creation or rotation and NEVER stored in SQLite,
  logs, error messages, or status endpoints.
- Only domain-separated SHA-256 hash (`token_hash`) is persisted; verified in constant time.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple


class CredentialType(str, Enum):
    NODE_API_KEY = "NODE_API_KEY"
    MODEL_API_KEY = "MODEL_API_KEY"
    SERVICE_API_KEY = "SERVICE_API_KEY"
    ADMIN_API_KEY = "ADMIN_API_KEY"
    DEPLOYMENT_API_KEY = "DEPLOYMENT_API_KEY"


class IdentityType(str, Enum):
    NODE = "NODE"
    MODEL = "MODEL"
    SERVICE = "SERVICE"
    OPERATOR = "OPERATOR"
    DEPLOYMENT = "DEPLOYMENT"
    WALLET = "WALLET"


CREDENTIAL_TYPE_SCOPE_PREFIXES: Dict[CredentialType, str] = {
    CredentialType.NODE_API_KEY: "node:",
    CredentialType.MODEL_API_KEY: "model:",
    CredentialType.SERVICE_API_KEY: "service:",
    CredentialType.ADMIN_API_KEY: "admin:",
    CredentialType.DEPLOYMENT_API_KEY: "deployment:",
}

CANONICAL_SCOPES_BY_CREDENTIAL_TYPE: Dict[CredentialType, Tuple[str, ...]] = {
    CredentialType.NODE_API_KEY: (
        "node:heartbeat",
        "node:discover",
        "node:communicate",
        "node:communication",
        "node:inference",
        "node:knowledge:read",
        "node:knowledge:write",
        "node:training:participate",
        "node:checkpoint:submit",
        "node:sync",
    ),
    CredentialType.MODEL_API_KEY: (
        "model:metadata:read",
        "model:inference",
        "model:stream",
        "model:health",
        "model:evaluate",
        "model:checkpoint:read",
        "model:checkpoint:export",
    ),
    CredentialType.SERVICE_API_KEY: (
        "service:communicate",
        "service:orchestrate",
        "service:knowledge",
        "service:inference",
    ),
    CredentialType.DEPLOYMENT_API_KEY: (
        "deployment:register",
        "deployment:health",
        "deployment:update",
        "deployment:activate",
        "deployment:revoke",
    ),
    CredentialType.ADMIN_API_KEY: (
        "admin:pairing",
        "admin:bitcoin",
        "admin:nodes",
        "admin:credentials",
        "admin:system",
    ),
}


CREDENTIAL_PREFIXES: Dict[CredentialType, str] = {
    CredentialType.NODE_API_KEY: "gm_node_",
    CredentialType.MODEL_API_KEY: "gm_model_",
    CredentialType.SERVICE_API_KEY: "gm_service_",
    CredentialType.ADMIN_API_KEY: "gm_admin_",
    CredentialType.DEPLOYMENT_API_KEY: "gm_deploy_",
}

ALL_CREDENTIAL_PREFIXES: Tuple[str, ...] = tuple(CREDENTIAL_PREFIXES.values())


class GDPACSCredentialError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_credential_token(raw_token: str, pepper: str = "") -> str:
    """Domain-separated SHA-256 / HMAC-SHA256 digest for high-entropy bearer tokens."""
    domain = b"GAJAHMADA_GDPACS_CREDENTIAL_V1|"
    if pepper:
        return hmac.new(pepper.encode("utf-8"), domain + raw_token.encode("utf-8"), hashlib.sha256).hexdigest()
    return hashlib.sha256(domain + raw_token.encode("utf-8")).hexdigest()


def generate_api_token(cred_type: CredentialType) -> Tuple[str, str, str]:
    """Generate `(credential_id, prefix, raw_token)` with 256-bit CSPRNG secret entropy."""
    prefix = CREDENTIAL_PREFIXES[cred_type]
    cred_id = f"cred_{secrets.token_hex(8)}"
    secret_part = secrets.token_urlsafe(32)
    raw_token = f"{prefix}{cred_id}.{secret_part}"
    return cred_id, prefix, raw_token


class GDPACSCredentialStore:
    """SQLite WAL credential registry & lifecycle engine implementing migration `004`."""

    def __init__(
        self,
        db_path: str = "./knowledge_store/gdpacs.db",
        hash_pepper: str = "",
        shared_store: Optional[Any] = None,
    ):
        self.db_path = os.path.abspath(db_path)
        self._pepper = hash_pepper or os.environ.get("GAJAHMADA_GDPACS_HASH_PEPPER", "")
        self._lock = threading.Lock()
        self._shared_store = shared_store
        if self._shared_store is None:
            self._init_db()

    def _connect(self) -> Any:
        if self._shared_store is not None:
            return self._shared_store.transaction()
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        mig_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "storage",
            "migrations",
        )
        with self._lock, self._connect() as conn:
            for fname in (
                "004_gdpacs_pairing_and_credentials.sql",
                "005_gune_universal_node_enrollment.sql",
            ):
                fpath = os.path.join(mig_dir, fname)
                if os.path.isfile(fpath):
                    with open(fpath, "r", encoding="utf-8") as f:
                        conn.executescript(f.read())
            conn.commit()

    def append_audit(
        self,
        conn: sqlite3.Connection,
        *,
        event_type: str,
        actor_id: str,
        target_id: str,
        details: Dict[str, Any],
    ) -> str:
        prev = conn.execute("SELECT event_hash FROM gdpacs_pairing_audit_logs ORDER BY created_at DESC LIMIT 1").fetchone()
        prev_hash = prev["event_hash"] if prev else ("0" * 64)
        ev_id = f"gaud-{uuid.uuid4().hex[:12]}"
        created_at = _utc_now()
        payload = json.dumps(
            {
                "event_id": ev_id,
                "event_type": event_type,
                "actor_id": actor_id,
                "target_id": target_id,
                "details": details,
                "prev_hash": prev_hash,
                "created_at": created_at,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        ev_hash = hashlib.sha256(payload).hexdigest()
        conn.execute(
            """
            INSERT INTO gdpacs_pairing_audit_logs
                (event_id, event_type, actor_id, target_id, details_json, prev_hash, event_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ev_id, event_type, actor_id, target_id, json.dumps(details, sort_keys=True), prev_hash, ev_hash, created_at),
        )
        return ev_id

    def create_credential(
        self,
        *,
        credential_type: CredentialType,
        owner_identity_type: IdentityType,
        owner_identity_id: str,
        bound_resource_id: str,
        scopes: Sequence[str],
        issuer_identity: str,
        ttl_seconds: int = 86400 * 30,
        environment: str = "production",
        activate_immediately: bool = True,
        enforce_scope_namespace: bool = True,
    ) -> Dict[str, Any]:
        clean_scopes = sorted({s.strip() for s in scopes if s and s.strip()})
        if not clean_scopes:
            raise GDPACSCredentialError("EMPTY_SCOPES", "At least one explicit scope is required.")
        if not owner_identity_id.strip() or not bound_resource_id.strip():
            raise GDPACSCredentialError("MISSING_BINDING", "owner_identity_id and bound_resource_id are required.")
        if enforce_scope_namespace:
            expected_pfx = CREDENTIAL_TYPE_SCOPE_PREFIXES[credential_type]
            mismatched = [s for s in clean_scopes if not s.startswith(expected_pfx)]
            if mismatched:
                raise GDPACSCredentialError(
                    "SCOPE_NAMESPACE_MISMATCH",
                    f"{credential_type.value} may only hold '{expected_pfx}*' scopes; rejected {mismatched}.",
                )

        cred_id, prefix, raw_token = generate_api_token(credential_type)
        tok_hash = hash_credential_token(raw_token, self._pepper)
        now_iso = _utc_now()
        exp_ep = time.time() + max(60, int(ttl_seconds))
        status = "ACTIVE" if activate_immediately else "CREATED"

        with self._lock, self._connect() as conn:
            audit_ref = self.append_audit(
                conn,
                event_type="CREDENTIAL_CREATED",
                actor_id=issuer_identity,
                target_id=cred_id,
                details={
                    "credential_type": credential_type.value,
                    "owner_identity_type": owner_identity_type.value,
                    "owner_identity_id": owner_identity_id,
                    "bound_resource_id": bound_resource_id,
                    "scopes": clean_scopes,
                    "status": status,
                },
            )
            conn.execute(
                """
                INSERT INTO gdpacs_api_credentials (
                    credential_id, credential_type, prefix, token_hash, owner_identity_type,
                    owner_identity_id, bound_resource_id, issuer_identity, environment,
                    status, created_at, expires_at_epoch, audit_ref, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cred_id,
                    credential_type.value,
                    prefix,
                    tok_hash,
                    owner_identity_type.value,
                    owner_identity_id,
                    bound_resource_id,
                    issuer_identity,
                    environment,
                    status,
                    now_iso,
                    exp_ep,
                    audit_ref,
                    now_iso,
                ),
            )
            for sc in clean_scopes:
                conn.execute(
                    "INSERT INTO gdpacs_credential_scopes (credential_id, scope) VALUES (?, ?)",
                    (cred_id, sc),
                )
            conn.commit()

        return {
            "credential_id": cred_id,
            "credential_type": credential_type.value,
            "prefix": prefix,
            "api_key": raw_token,  # Shown ONCE only
            "owner_identity_type": owner_identity_type.value,
            "owner_identity_id": owner_identity_id,
            "bound_resource_id": bound_resource_id,
            "scopes": clean_scopes,
            "status": status,
            "created_at": now_iso,
            "expires_at_epoch": exp_ep,
            "environment": environment,
            "audit_ref": audit_ref,
        }

    def activate_credential(self, credential_id: str, actor_id: str) -> Dict[str, Any]:
        now_iso = _utc_now()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM gdpacs_api_credentials WHERE credential_id = ?", (credential_id,)).fetchone()
            if row is None:
                raise GDPACSCredentialError("CREDENTIAL_NOT_FOUND", f"Credential '{credential_id}' not found.")
            if row["status"] in ("REVOKED", "EXPIRED"):
                raise GDPACSCredentialError("INVALID_STATE", f"Cannot activate credential in state {row['status']}.")
            conn.execute(
                "UPDATE gdpacs_api_credentials SET status = 'ACTIVE', updated_at = ? WHERE credential_id = ?",
                (now_iso, credential_id),
            )
            self.append_audit(conn, event_type="CREDENTIAL_ACTIVATED", actor_id=actor_id, target_id=credential_id, details={})
            conn.commit()
        return self.get_credential_metadata(credential_id)  # type: ignore[return-value]

    def validate_token(
        self,
        raw_token: str,
        *,
        required_scope: Optional[str] = None,
        expected_resource_id: Optional[str] = None,
        expected_owner_id: Optional[str] = None,
        now_epoch: Optional[float] = None,
    ) -> Dict[str, Any]:
        if not raw_token or not any(raw_token.startswith(p) for p in ALL_CREDENTIAL_PREFIXES):
            return {"valid": False, "code": "INVALID_TOKEN_FORMAT"}
        tok_hash = hash_credential_token(raw_token, self._pepper)
        cur_ep = now_epoch if now_epoch is not None else time.time()

        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM gdpacs_api_credentials WHERE token_hash = ?", (tok_hash,)).fetchone()
            if row is None or not hmac.compare_digest(row["token_hash"], tok_hash):
                return {"valid": False, "code": "INVALID_CREDENTIAL"}

            status = row["status"]
            if status == "REVOKED":
                return {"valid": False, "code": "CREDENTIAL_REVOKED", "credential_id": row["credential_id"]}
            if status == "SUSPENDED":
                return {"valid": False, "code": "CREDENTIAL_SUSPENDED", "credential_id": row["credential_id"]}
            if status == "CREATED":
                return {"valid": False, "code": "CREDENTIAL_NOT_ACTIVE", "credential_id": row["credential_id"]}

            if cur_ep > float(row["expires_at_epoch"]):
                conn.execute("UPDATE gdpacs_api_credentials SET status = 'EXPIRED', updated_at = ? WHERE credential_id = ?", (_utc_now(), row["credential_id"]))
                conn.commit()
                return {"valid": False, "code": "CREDENTIAL_EXPIRED", "credential_id": row["credential_id"]}

            if status == "ROTATING" and row["grace_expires_at_epoch"] is not None and cur_ep > float(row["grace_expires_at_epoch"]):
                conn.execute("UPDATE gdpacs_api_credentials SET status = 'EXPIRED', updated_at = ? WHERE credential_id = ?", (_utc_now(), row["credential_id"]))
                conn.commit()
                return {"valid": False, "code": "ROTATION_GRACE_EXPIRED", "credential_id": row["credential_id"]}

            if expected_owner_id and row["owner_identity_id"] != expected_owner_id:
                return {"valid": False, "code": "CROSS_OWNER_CREDENTIAL_REUSE", "credential_id": row["credential_id"]}
            if expected_resource_id and row["bound_resource_id"] != expected_resource_id:
                return {"valid": False, "code": "RESOURCE_BINDING_MISMATCH", "credential_id": row["credential_id"]}

            scope_rows = conn.execute(
                "SELECT scope FROM gdpacs_credential_scopes WHERE credential_id = ?", (row["credential_id"],)
            ).fetchall()
            scopes = sorted(r["scope"] for r in scope_rows)
            scope_set = set(scopes)
            if "node:communicate" in scope_set or "node:communication" in scope_set:
                scope_set.update(("node:communicate", "node:communication"))
            if required_scope and required_scope not in scope_set:
                return {
                    "valid": False,
                    "code": "INSUFFICIENT_SCOPE",
                    "credential_id": row["credential_id"],
                    "required_scope": required_scope,
                }

            now_iso = _utc_now()
            conn.execute(
                "UPDATE gdpacs_api_credentials SET last_used_at = ?, usage_count = usage_count + 1, updated_at = ? WHERE credential_id = ?",
                (now_iso, now_iso, row["credential_id"]),
            )
            conn.commit()
            return {
                "valid": True,
                "code": "OK",
                "credential_id": row["credential_id"],
                "credential_type": row["credential_type"],
                "owner_identity_type": row["owner_identity_type"],
                "owner_identity_id": row["owner_identity_id"],
                "bound_resource_id": row["bound_resource_id"],
                "scopes": scopes,
                "status": status,
                "environment": row["environment"],
                "expires_at_epoch": row["expires_at_epoch"],
            }

    def rotate_credential(
        self,
        credential_id: str,
        *,
        rotated_by: str,
        grace_period_sec: int = 300,
        ttl_seconds: int = 86400 * 30,
    ) -> Dict[str, Any]:
        old = self.get_credential_metadata(credential_id)
        if old is None:
            raise GDPACSCredentialError("CREDENTIAL_NOT_FOUND", f"Credential '{credential_id}' not found.")
        if old["status"] in ("REVOKED", "EXPIRED"):
            raise GDPACSCredentialError("CANNOT_ROTATE_TERMINAL", f"Credential '{credential_id}' is {old['status']}.")

        new_cred = self.create_credential(
            credential_type=CredentialType(old["credential_type"]),
            owner_identity_type=IdentityType(old["owner_identity_type"]),
            owner_identity_id=old["owner_identity_id"],
            bound_resource_id=old["bound_resource_id"],
            scopes=old["scopes"],
            issuer_identity=rotated_by,
            ttl_seconds=ttl_seconds,
            environment=old["environment"],
            activate_immediately=True,
        )
        now_iso = _utc_now()
        grace_exp = time.time() + max(0, int(grace_period_sec))
        old_next_state = "ROTATING" if grace_period_sec > 0 else "REVOKED"
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE gdpacs_api_credentials SET status = ?, grace_expires_at_epoch = ?, updated_at = ? WHERE credential_id = ?",
                (old_next_state, grace_exp, now_iso, credential_id),
            )
            conn.execute(
                """
                INSERT INTO gdpacs_credential_rotation_history (
                    rotation_id, old_credential_id, new_credential_id, owner_identity_id,
                    bound_resource_id, grace_period_sec, rotated_by, rotated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"rot-{uuid.uuid4().hex[:10]}",
                    credential_id,
                    new_cred["credential_id"],
                    old["owner_identity_id"],
                    old["bound_resource_id"],
                    int(grace_period_sec),
                    rotated_by,
                    now_iso,
                ),
            )
            self.append_audit(
                conn,
                event_type="CREDENTIAL_ROTATED",
                actor_id=rotated_by,
                target_id=credential_id,
                details={"new_credential_id": new_cred["credential_id"], "grace_period_sec": grace_period_sec},
            )
            conn.commit()
        return {**new_cred, "rotated_from": credential_id, "grace_expires_at_epoch": grace_exp}

    def suspend_credential(self, credential_id: str, *, actor_id: str, reason: str) -> Dict[str, Any]:
        now_iso = _utc_now()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM gdpacs_api_credentials WHERE credential_id = ?", (credential_id,)).fetchone()
            if row is None:
                raise GDPACSCredentialError("CREDENTIAL_NOT_FOUND", f"Credential '{credential_id}' not found.")
            conn.execute(
                "UPDATE gdpacs_api_credentials SET status = 'SUSPENDED', updated_at = ? WHERE credential_id = ?",
                (now_iso, credential_id),
            )
            self.append_audit(conn, event_type="CREDENTIAL_SUSPENDED", actor_id=actor_id, target_id=credential_id, details={"reason": reason})
            conn.commit()
        return self.get_credential_metadata(credential_id)  # type: ignore[return-value]

    def revoke_credential(self, credential_id: str, *, revoked_by: str, reason: str) -> Dict[str, Any]:
        now_iso = _utc_now()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM gdpacs_api_credentials WHERE credential_id = ?", (credential_id,)).fetchone()
            if row is None:
                raise GDPACSCredentialError("CREDENTIAL_NOT_FOUND", f"Credential '{credential_id}' not found.")
            conn.execute(
                "UPDATE gdpacs_api_credentials SET status = 'REVOKED', updated_at = ? WHERE credential_id = ?",
                (now_iso, credential_id),
            )
            conn.execute(
                """
                INSERT INTO gdpacs_credential_revocations
                    (revocation_id, credential_id, owner_identity_id, revoked_by, reason, revoked_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (f"rev-{uuid.uuid4().hex[:10]}", credential_id, row["owner_identity_id"], revoked_by, reason, now_iso),
            )
            self.append_audit(
                conn,
                event_type="CREDENTIAL_REVOKED",
                actor_id=revoked_by,
                target_id=credential_id,
                details={"reason": reason, "owner_identity_id": row["owner_identity_id"]},
            )
            conn.commit()
        return self.get_credential_metadata(credential_id)  # type: ignore[return-value]

    def get_credential_metadata(self, credential_id: str) -> Optional[Dict[str, Any]]:
        """Never exposes `token_hash` or raw secret."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM gdpacs_api_credentials WHERE credential_id = ?", (credential_id,)).fetchone()
            if row is None:
                return None
            scopes = [r["scope"] for r in conn.execute("SELECT scope FROM gdpacs_credential_scopes WHERE credential_id = ? ORDER BY scope", (credential_id,)).fetchall()]
            d = dict(row)
            d.pop("token_hash", None)
            d["scopes"] = scopes
            return d

    def list_credentials(self, *, owner_identity_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if owner_identity_id:
                rows = conn.execute(
                    "SELECT credential_id FROM gdpacs_api_credentials WHERE owner_identity_id = ? ORDER BY created_at DESC LIMIT ?",
                    (owner_identity_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT credential_id FROM gdpacs_api_credentials ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [m for r in rows if (m := self.get_credential_metadata(r["credential_id"])) is not None]

    def list_revoked_ids(self) -> List[str]:
        with self._connect() as conn:
            return [r["credential_id"] for r in conn.execute("SELECT credential_id FROM gdpacs_api_credentials WHERE status = 'REVOKED'").fetchall()]

    def list_audit_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM gdpacs_pairing_audit_logs ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    def register_service_record(
        self,
        *,
        service_id: str,
        service_name: str,
        owner_identity_id: str,
        status: str = "ACTIVE",
        environment: str = "production",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now_iso = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO gdpacs_service_registry
                    (service_id, service_name, owner_identity_id, environment, status, metadata_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(service_id) DO UPDATE SET
                    service_name=excluded.service_name,
                    owner_identity_id=excluded.owner_identity_id,
                    environment=excluded.environment,
                    status=excluded.status,
                    metadata_json=excluded.metadata_json,
                    updated_at=excluded.updated_at
                """,
                (
                    service_id,
                    service_name,
                    owner_identity_id,
                    environment,
                    status,
                    json.dumps(metadata or {}, sort_keys=True),
                    now_iso,
                    now_iso,
                ),
            )
            conn.commit()
        return {"service_id": service_id, "status": status}

    def register_deployment_record(
        self,
        *,
        deployment_id: str,
        owner_identity_id: str,
        environment: str = "production",
        status: str = "ACTIVE",
        allowed_models: Optional[Sequence[str]] = None,
        allowed_nodes: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        now_iso = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO gdpacs_deployment_authorizations
                    (deployment_id, environment, owner_identity_id, allowed_models_json, allowed_nodes_json, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(deployment_id) DO UPDATE SET
                    environment=excluded.environment,
                    owner_identity_id=excluded.owner_identity_id,
                    allowed_models_json=excluded.allowed_models_json,
                    allowed_nodes_json=excluded.allowed_nodes_json,
                    status=excluded.status,
                    updated_at=excluded.updated_at
                """,
                (
                    deployment_id,
                    environment,
                    owner_identity_id,
                    json.dumps(list(allowed_models or [])),
                    json.dumps(list(allowed_nodes or [])),
                    status,
                    now_iso,
                    now_iso,
                ),
            )
            conn.commit()
        return {"deployment_id": deployment_id, "status": status}
