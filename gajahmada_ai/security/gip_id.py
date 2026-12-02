"""
GajahMada AI — GIP-ID 1.0 Decentralized Wallet & Node Identity Registry (`gip_id.py`).

Establishes MetaMask / EVM wallet-based node ownership & operator authorization
(SIWE EIP-4361, personal_sign, EIP-712, ERC-1271) while keeping independent
Ed25519 node-level cryptographic identities and off-chain operation without gas fees.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Set

from gajahmada_ai.security.eip_crypto import (
    ecrecover_eip712,
    is_valid_eth_address,
    to_checksum_address,
    verify_siwe_message,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class GIPIDRole(str, Enum):
    NETWORK_ADMIN = "NETWORK_ADMIN"
    NODE_OWNER = "NODE_OWNER"
    NODE_OPERATOR = "NODE_OPERATOR"
    VALIDATOR = "VALIDATOR"
    CONTRIBUTOR = "CONTRIBUTOR"
    OBSERVER = "OBSERVER"


class ProvisioningPolicy(str, Enum):
    MANUAL = "MANUAL"
    AUTOMATIC = "AUTOMATIC"
    HYBRID = "HYBRID"


GIPID_ROLE_CAPABILITIES: Dict[GIPIDRole, Set[str]] = {
    GIPIDRole.NETWORK_ADMIN: {
        "network:admin",
        "node:register",
        "node:rotate",
        "node:revoke",
        "node:transfer",
        "model:provision_plan",
        "model:approve_provision",
        "model:load",
        "validate:consensus",
        "knowledge:contribute",
        "node:read",
    },
    GIPIDRole.NODE_OWNER: {
        "node:register",
        "node:rotate",
        "node:revoke",
        "node:transfer",
        "model:provision_plan",
        "model:approve_provision",
        "model:load",
        "node:read",
    },
    GIPIDRole.NODE_OPERATOR: {
        "node:rotate",
        "model:provision_plan",
        "model:load",
        "node:read",
    },
    GIPIDRole.VALIDATOR: {
        "validate:consensus",
        "node:read",
    },
    GIPIDRole.CONTRIBUTOR: {
        "knowledge:contribute",
        "node:read",
    },
    GIPIDRole.OBSERVER: {
        "node:read",
    },
}


class PolygonIdentityAnchor:
    """
    Optional EVM / Polygon checkpoint anchor for node registration, key updates,
    ownership transfer, revocation, and registry checkpoints.
    Ordinary authentication & node-to-node communication operate 100% off-chain.
    """

    def __init__(self, chain_id: int = 137, contract_address: Optional[str] = None):
        self.chain_id = int(chain_id)  # 137 = Polygon PoS Mainnet, 80002 = Amoy
        self.contract_address = contract_address or "0x0000000000000000000000000000000000000000"
        self.anchors: List[Dict[str, Any]] = []

    def anchor_event(self, event_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        commitment = hashlib.sha256(
            json.dumps({"event": event_type, "payload": payload}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        rec = {
            "chain": "polygon-evm",
            "chain_id": self.chain_id,
            "contract_address": self.contract_address,
            "event_type": event_type,
            "commitment_sha256": commitment,
            "anchored_offchain_at": _now_iso(),
            "tx_hash": None,  # Populated only when an operator broadcasts on-chain
        }
        self.anchors.append(rec)
        return rec


class GajahMadaIdentityRegistry:
    """SQLite WAL-backed GIP-ID 1.0 Identity Registry."""

    def __init__(self, db_path: Optional[str] = None, default_network_id: str = "gajahmada-mainnet-1"):
        is_vercel = os.environ.get("VERCEL", "").strip() == "1"
        if db_path:
            self.db_path = db_path
        elif is_vercel:
            self.db_path = "/tmp/gip_id_registry.db"
        else:
            self.db_path = "knowledge_store/gip_id_registry.db"
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self.default_network_id = default_network_id
        self._lock = threading.RLock()
        self.polygon_anchor = PolygonIdentityAnchor()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    def _init_db(self) -> None:
        with self._tx() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gip_nonces (
                    nonce TEXT PRIMARY KEY,
                    issued_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    used INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gip_sessions (
                    token TEXT PRIMARY KEY,
                    wallet_address TEXT NOT NULL,
                    chain_id INTEGER NOT NULL,
                    auth_scheme TEXT NOT NULL,
                    issued_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    revoked INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gip_nodes (
                    node_id TEXT PRIMARY KEY,
                    owner_wallet_address TEXT NOT NULL,
                    node_public_key TEXT NOT NULL,
                    network_id TEXT NOT NULL,
                    node_role TEXT NOT NULL,
                    authorization_status TEXT NOT NULL,
                    require_owner_approval INTEGER NOT NULL DEFAULT 1,
                    multisig_signers_json TEXT NOT NULL DEFAULT '[]',
                    multisig_threshold INTEGER NOT NULL DEFAULT 1,
                    registered_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gip_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    node_id TEXT,
                    wallet_address TEXT,
                    action TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def _audit(self, conn: sqlite3.Connection, *, node_id: Optional[str], wallet_address: Optional[str], action: str, detail: Dict[str, Any]) -> None:
        prev = conn.execute("SELECT entry_hash FROM gip_audit_log ORDER BY id DESC LIMIT 1").fetchone()
        prev_hash = prev["entry_hash"] if prev is not None else "GENESIS"
        now = _now_iso()
        d_json = json.dumps(detail, sort_keys=True)
        entry_hash = hashlib.sha256(
            f"{prev_hash}|{node_id or ''}|{wallet_address or ''}|{action}|{d_json}|{now}".encode("utf-8")
        ).hexdigest()
        conn.execute(
            """
            INSERT INTO gip_audit_log (node_id, wallet_address, action, detail_json, prev_hash, entry_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (node_id, wallet_address, action, d_json, prev_hash, entry_hash, now),
        )

    # ─── 1. Nonce & Wallet Authentication (SIWE / EIP-712 / ERC-1271) ────────
    def generate_nonce(self, ttl_seconds: int = 300) -> Dict[str, Any]:
        nonce = secrets.token_hex(16)
        now = time.time()
        exp = now + max(30, int(ttl_seconds))
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO gip_nonces (nonce, issued_at, expires_at, used) VALUES (?, ?, ?, 0)",
                (nonce, now, exp),
            )
        return {"nonce": nonce, "issued_at": now, "expires_at": exp, "ttl_seconds": int(ttl_seconds)}

    def _consume_nonce_unlocked(self, conn: sqlite3.Connection, nonce: str, now_ts: Optional[float] = None) -> None:
        row = conn.execute("SELECT * FROM gip_nonces WHERE nonce = ?", (nonce,)).fetchone()
        if row is None:
            raise PermissionError("INVALID_OR_UNKNOWN_NONCE")
        if int(row["used"]) != 0:
            raise PermissionError("NONCE_ALREADY_USED_REPLAY_BLOCKED")
        cur = now_ts if now_ts is not None else time.time()
        if cur > float(row["expires_at"]):
            raise PermissionError("NONCE_EXPIRED")
        conn.execute("UPDATE gip_nonces SET used = 1 WHERE nonce = ?", (nonce,))

    def authenticate_siwe(
        self,
        message: str,
        signature_hex: str,
        *,
        expected_domain: Optional[str] = None,
        expected_uri: Optional[str] = None,
        expected_chain_id: Optional[int] = None,
        session_ttl_seconds: int = 3600,
        erc1271_verifier: Optional[Callable[[str, bytes, str], bool]] = None,
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc) if now_ts is not None else None
        verified = verify_siwe_message(
            message,
            signature_hex,
            expected_domain=expected_domain,
            expected_uri=expected_uri,
            expected_chain_id=expected_chain_id,
            erc1271_verifier=erc1271_verifier,
            now=now_dt,
        )
        with self._tx() as conn:
            self._consume_nonce_unlocked(conn, verified["nonce"], now_ts=now_ts)
            token = f"gip1-{secrets.token_urlsafe(32)}"
            cur_ts = now_ts if now_ts is not None else time.time()
            exp_ts = cur_ts + max(60, int(session_ttl_seconds))
            conn.execute(
                """
                INSERT INTO gip_sessions (token, wallet_address, chain_id, auth_scheme, issued_at, expires_at, revoked)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                (token, verified["address"], int(verified["chain_id"]), verified["auth_scheme"], cur_ts, exp_ts),
            )
            self._audit(
                conn,
                node_id=None,
                wallet_address=verified["address"],
                action="WALLET_SIWE_AUTH",
                detail={"chain_id": verified["chain_id"], "auth_scheme": verified["auth_scheme"], "domain": verified["domain"]},
            )
        return {
            "authenticated": True,
            "wallet_address": verified["address"],
            "chain_id": verified["chain_id"],
            "auth_scheme": verified["auth_scheme"],
            "session_token": token,
            "expires_at": exp_ts,
        }

    def authenticate_typed_data(
        self,
        typed_data: Dict[str, Any],
        signature_hex: str,
        *,
        expected_chain_id: Optional[int] = None,
        session_ttl_seconds: int = 3600,
    ) -> Dict[str, Any]:
        msg = typed_data.get("message") or {}
        dom = typed_data.get("domain") or {}
        nonce = str(msg.get("nonce", "")).strip()
        claimed_wallet = to_checksum_address(str(msg.get("wallet", "")))
        if expected_chain_id is not None and int(dom.get("chainId", -1)) != int(expected_chain_id):
            raise PermissionError("EIP712_CHAIN_ID_MISMATCH")
        recovered = ecrecover_eip712(typed_data, signature_hex)
        if recovered != claimed_wallet:
            raise PermissionError("INVALID_EIP712_SIGNATURE")

        with self._tx() as conn:
            self._consume_nonce_unlocked(conn, nonce)
            token = f"gip1-{secrets.token_urlsafe(32)}"
            cur_ts = time.time()
            exp_ts = cur_ts + max(60, int(session_ttl_seconds))
            chain_id = int(dom.get("chainId", 1))
            conn.execute(
                "INSERT INTO gip_sessions (token, wallet_address, chain_id, auth_scheme, issued_at, expires_at, revoked) VALUES (?, ?, ?, 'EIP-712', ?, ?, 0)",
                (token, recovered, chain_id, cur_ts, exp_ts),
            )
            self._audit(
                conn,
                node_id=None,
                wallet_address=recovered,
                action="WALLET_EIP712_AUTH",
                detail={"chain_id": chain_id},
            )
        return {
            "authenticated": True,
            "wallet_address": recovered,
            "chain_id": chain_id,
            "auth_scheme": "EIP-712",
            "session_token": token,
            "expires_at": exp_ts,
        }

    def validate_session(self, session_token: str, *, now_ts: Optional[float] = None) -> Optional[Dict[str, Any]]:
        if not session_token:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM gip_sessions WHERE token = ?", (session_token,)).fetchone()
        if row is None or int(row["revoked"]) != 0:
            return None
        cur = now_ts if now_ts is not None else time.time()
        if cur > float(row["expires_at"]):
            return None
        return {
            "wallet_address": row["wallet_address"],
            "chain_id": row["chain_id"],
            "auth_scheme": row["auth_scheme"],
            "expires_at": row["expires_at"],
        }

    def logout_session(self, session_token: str) -> bool:
        if not session_token:
            return False
        with self._tx() as conn:
            cur = conn.execute("UPDATE gip_sessions SET revoked = 1 WHERE token = ?", (session_token,))
            if cur.rowcount and cur.rowcount > 0:
                self._audit(conn, node_id=None, wallet_address=None, action="SESSION_LOGOUT", detail={"revoked": True})
                return True
        return False

    @staticmethod
    def list_supported_wallets() -> List[Dict[str, Any]]:
        return [
            {"id": "metamask", "name": "MetaMask", "protocols": ["EIP-6963", "EIP-1193", "WalletConnect"], "platforms": ["desktop", "android", "ios"]},
            {"id": "walletconnect", "name": "WalletConnect (Reown)", "protocols": ["WalletConnect-v2"], "platforms": ["desktop", "android", "ios"]},
            {"id": "trust", "name": "Trust Wallet", "protocols": ["EIP-6963", "WalletConnect"], "platforms": ["desktop", "android", "ios"]},
            {"id": "coinbase", "name": "Coinbase Wallet", "protocols": ["EIP-6963", "WalletConnect"], "platforms": ["desktop", "android", "ios"]},
            {"id": "okx", "name": "OKX Wallet", "protocols": ["EIP-6963", "WalletConnect"], "platforms": ["desktop", "android", "ios"]},
            {"id": "rabby", "name": "Rabby Wallet", "protocols": ["EIP-6963", "EIP-1193"], "platforms": ["desktop"]},
        ]

    # ─── 2 & 3 & 4. Wallet-to-Node Binding, Multi-Node & Least-Privilege RBAC ──
    def register_node(
        self,
        *,
        owner_wallet_address: str,
        node_id: str,
        node_public_key: str,
        authenticated_wallet: str,
        network_id: Optional[str] = None,
        node_role: GIPIDRole = GIPIDRole.NODE_OWNER,
        require_owner_approval: bool = True,
        multisig_signers: Optional[List[str]] = None,
        multisig_threshold: int = 1,
    ) -> Dict[str, Any]:
        owner_cs = to_checksum_address(owner_wallet_address)
        auth_cs = to_checksum_address(authenticated_wallet)
        if owner_cs != auth_cs:
            raise PermissionError("UNAUTHORIZED_NODE_REGISTRATION: authenticated wallet must match owner_wallet_address.")
        if not node_id or not node_public_key:
            raise ValueError("node_id and node_public_key are required.")
        # Ensure node Ed25519 key is independent from Ethereum wallet address/key
        if node_public_key.strip().lower() == owner_cs.lower():
            raise ValueError("SECURITY_VIOLATION: wallet key/address must never become the node cryptographic key.")
        if node_role == GIPIDRole.NETWORK_ADMIN:
            raise PermissionError("LEAST_PRIVILEGE_VIOLATION: wallet registration cannot self-assign NETWORK_ADMIN.")

        now = _now_iso()
        net_id = network_id or self.default_network_id
        signers = [to_checksum_address(s) for s in (multisig_signers or [owner_cs])]
        with self._tx() as conn:
            existing = conn.execute("SELECT * FROM gip_nodes WHERE node_id = ?", (node_id,)).fetchone()
            if existing is not None:
                if existing["owner_wallet_address"] == owner_cs and existing["node_public_key"] == node_public_key:
                    # Idempotent registration for the same owner and Ed25519 public key
                    return self.get_node(node_id) or {}
                raise PermissionError(f"Node '{node_id}' is already registered to another identity or key.")
            conn.execute(
                """
                INSERT INTO gip_nodes (
                    node_id, owner_wallet_address, node_public_key, network_id, node_role,
                    authorization_status, require_owner_approval, multisig_signers_json,
                    multisig_threshold, registered_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?, ?, ?)
                """,
                (
                    node_id,
                    owner_cs,
                    node_public_key,
                    net_id,
                    node_role.value,
                    1 if require_owner_approval else 0,
                    json.dumps(signers),
                    max(1, int(multisig_threshold)),
                    now,
                    now,
                ),
            )
            self._audit(
                conn,
                node_id=node_id,
                wallet_address=owner_cs,
                action="NODE_REGISTERED",
                detail={"node_role": node_role.value, "network_id": net_id},
            )
        self.polygon_anchor.anchor_event("NODE_REGISTERED", {"node_id": node_id, "owner": owner_cs, "pub": node_public_key})
        return self.get_node(node_id) or {}

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM gip_nodes WHERE node_id = ?", (node_id,)).fetchone()
        if row is None:
            return None
        return {
            "node_id": row["node_id"],
            "owner_wallet_address": row["owner_wallet_address"],
            "node_public_key": row["node_public_key"],
            "network_id": row["network_id"],
            "node_role": row["node_role"],
            "authorization_status": row["authorization_status"],
            "require_owner_approval": bool(row["require_owner_approval"]),
            "multisig_signers": json.loads(row["multisig_signers_json"] or "[]"),
            "multisig_threshold": int(row["multisig_threshold"]),
            "registered_at": row["registered_at"],
            "updated_at": row["updated_at"],
        }

    def list_nodes_by_wallet(self, wallet_address: str) -> List[Dict[str, Any]]:
        cs = to_checksum_address(wallet_address)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT node_id FROM gip_nodes WHERE owner_wallet_address = ? ORDER BY registered_at ASC",
                (cs,),
            ).fetchall()
        return [n for r in rows if (n := self.get_node(r["node_id"])) is not None]

    def authorize_action(self, node_id: str, actor_wallet: str, required_capability: str) -> Dict[str, Any]:
        node = self.get_node(node_id)
        if not node:
            raise KeyError(f"Node '{node_id}' not found.")
        if node["authorization_status"] != "ACTIVE":
            raise PermissionError(f"NODE_NOT_ACTIVE: status={node['authorization_status']}")
        actor_cs = to_checksum_address(actor_wallet)
        if actor_cs != node["owner_wallet_address"]:
            raise PermissionError("WALLET_NOT_NODE_OWNER")
        role = GIPIDRole(node["node_role"])
        caps = GIPID_ROLE_CAPABILITIES.get(role, set())
        if required_capability not in caps:
            raise PermissionError(f"LEAST_PRIVILEGE_DENIED: role={role.value} lacks '{required_capability}'")
        return node

    # ─── 7. Key Rotation, Revocation, Ownership Transfer, Compromise Recovery ─
    def rotate_node_key(self, node_id: str, new_node_public_key: str, actor_wallet: str) -> Dict[str, Any]:
        node = self.authorize_action(node_id, actor_wallet, "node:rotate")
        if new_node_public_key.strip().lower() == node["owner_wallet_address"].lower():
            raise ValueError("SECURITY_VIOLATION: wallet key/address must never become the node cryptographic key.")
        with self._tx() as conn:
            conn.execute(
                "UPDATE gip_nodes SET node_public_key = ?, updated_at = ? WHERE node_id = ?",
                (new_node_public_key, _now_iso(), node_id),
            )
            self._audit(
                conn,
                node_id=node_id,
                wallet_address=node["owner_wallet_address"],
                action="NODE_KEY_ROTATED",
                detail={"old_pub": node["node_public_key"], "new_pub": new_node_public_key},
            )
        self.polygon_anchor.anchor_event("NODE_KEY_ROTATED", {"node_id": node_id, "new_pub": new_node_public_key})
        return self.get_node(node_id) or {}

    def revoke_node(self, node_id: str, reason: str, actor_wallet: str) -> Dict[str, Any]:
        if not reason.strip():
            raise ValueError("Revocation requires a reason.")
        node = self.authorize_action(node_id, actor_wallet, "node:revoke")
        with self._tx() as conn:
            conn.execute(
                "UPDATE gip_nodes SET authorization_status = 'REVOKED', updated_at = ? WHERE node_id = ?",
                (_now_iso(), node_id),
            )
            self._audit(
                conn,
                node_id=node_id,
                wallet_address=node["owner_wallet_address"],
                action="NODE_REVOKED",
                detail={"reason": reason},
            )
        self.polygon_anchor.anchor_event("NODE_REVOKED", {"node_id": node_id, "reason": reason})
        return self.get_node(node_id) or {}

    def _check_multisig(self, node: Dict[str, Any], approver_wallets: Optional[List[str]]) -> None:
        req_thresh = int(node.get("multisig_threshold", 1))
        if req_thresh <= 1:
            return
        allowed = set(node.get("multisig_signers") or [node["owner_wallet_address"]])
        approved = {to_checksum_address(w) for w in (approver_wallets or []) if is_valid_eth_address(w)}
        valid_sigs = allowed & approved
        if len(valid_sigs) < req_thresh:
            raise PermissionError(f"MULTISIG_REQUIRED: need {req_thresh} approvals, got {len(valid_sigs)}")

    def transfer_node_ownership(
        self,
        node_id: str,
        new_owner_wallet: str,
        actor_wallet: str,
        *,
        approver_wallets: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        node = self.authorize_action(node_id, actor_wallet, "node:transfer")
        self._check_multisig(node, approver_wallets or [actor_wallet])
        new_cs = to_checksum_address(new_owner_wallet)
        with self._tx() as conn:
            conn.execute(
                "UPDATE gip_nodes SET owner_wallet_address = ?, updated_at = ? WHERE node_id = ?",
                (new_cs, _now_iso(), node_id),
            )
            self._audit(
                conn,
                node_id=node_id,
                wallet_address=actor_wallet,
                action="NODE_OWNERSHIP_TRANSFERRED",
                detail={"from": node["owner_wallet_address"], "to": new_cs},
            )
        self.polygon_anchor.anchor_event("NODE_OWNERSHIP_TRANSFERRED", {"node_id": node_id, "to": new_cs})
        return self.get_node(node_id) or {}

    def handle_wallet_compromise(
        self,
        compromised_wallet: str,
        *,
        recovery_wallet: Optional[str] = None,
        approver_wallets: Optional[List[str]] = None,
        reason: str = "Wallet compromise reported",
    ) -> Dict[str, Any]:
        comp_cs = to_checksum_address(compromised_wallet)
        nodes = self.list_nodes_by_wallet(comp_cs)
        affected: List[str] = []
        with self._tx() as conn:
            conn.execute(
                "UPDATE gip_sessions SET revoked = 1 WHERE wallet_address = ?",
                (comp_cs,),
            )
            for n in nodes:
                if recovery_wallet:
                    self._check_multisig(n, approver_wallets)
                    rec_cs = to_checksum_address(recovery_wallet)
                    conn.execute(
                        "UPDATE gip_nodes SET owner_wallet_address = ?, authorization_status = 'ACTIVE', updated_at = ? WHERE node_id = ?",
                        (rec_cs, _now_iso(), n["node_id"]),
                    )
                else:
                    conn.execute(
                        "UPDATE gip_nodes SET authorization_status = 'COMPROMISED', updated_at = ? WHERE node_id = ?",
                        (_now_iso(), n["node_id"]),
                    )
                affected.append(n["node_id"])
            self._audit(
                conn,
                node_id=None,
                wallet_address=comp_cs,
                action="WALLET_COMPROMISE_HANDLED",
                detail={"affected_nodes": affected, "recovery_wallet": recovery_wallet, "reason": reason},
            )
        return {"compromised_wallet": comp_cs, "affected_nodes": affected, "recovery_wallet": recovery_wallet}

    # ─── 5. Model & Agent Provisioning Integration (11-Step Flow) ───────────
    def provision_model_for_node(
        self,
        *,
        node_id: str,
        actor_wallet: str,
        distributed_registry: Any,
        descriptor: Any,
        checkpoint_dir: str,
        owner_approved: bool = False,
        provisioning_policy: ProvisioningPolicy = ProvisioningPolicy.HYBRID,
    ) -> Dict[str, Any]:
        """
        Execute the 11-step GIP-ID -> DistributedModelRegistry provisioning workflow.
        Supports MANUAL, AUTOMATIC, and HYBRID (default) policies.
        Authentication alone never triggers model download or execution without policy authorization.
        """
        # 1 & 2 & 3. Verify node identity, wallet ownership & authorization policy
        node = self.authorize_action(node_id, actor_wallet, "model:provision_plan")
        distributed_registry.bind_node_ownership(
            descriptor.node_identity,
            owner_id=node["owner_wallet_address"],
            wallet_address=node["owner_wallet_address"],
            gip_id=node_id,
        )
        # 4, 5, 6. Discover hardware, inspect manifest/readiness & generate plan
        is_approved_release = getattr(descriptor, "readiness_status", "") in ("APPROVED", "PRODUCTION_READY")
        effective_approved = bool(owner_approved)
        if not effective_approved and not node["require_owner_approval"]:
            if provisioning_policy == ProvisioningPolicy.AUTOMATIC:
                effective_approved = True
            elif provisioning_policy == ProvisioningPolicy.HYBRID and is_approved_release:
                effective_approved = True

        plan = distributed_registry.create_installation_plan(
            descriptor,
            target_dir=checkpoint_dir,
            owner_approved=effective_approved,
        )
        plan["provisioning_policy"] = provisioning_policy.value
        # 7. Require explicit owner approval before download/install/load
        if not effective_approved:
            raise PermissionError(
                "OWNER_APPROVAL_REQUIRED: Wallet authentication alone cannot trigger model download or execution."
            )
        self.authorize_action(node_id, actor_wallet, "model:approve_provision")
        # 8, 9, 10, 11. Verify artifacts, load model, run health check & register capabilities
        res = distributed_registry.orchestrate_load_and_health_check(
            checkpoint_dir,
            descriptor,
            owner_approved=True,
        )
        with self._tx() as conn:
            self._audit(
                conn,
                node_id=node_id,
                wallet_address=actor_wallet,
                action="MODEL_PROVISIONED" if res.get("loaded") else "MODEL_PROVISION_BLOCKED",
                detail={"model_id": descriptor.model_id, "policy": provisioning_policy.value, "result": res},
            )
        return {"node": node, "plan": plan, "provisioning_result": res}

    def get_audit_log(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM gip_audit_log ORDER BY id ASC LIMIT ?", (int(limit),)).fetchall()
        return [
            {
                "id": r["id"],
                "node_id": r["node_id"],
                "wallet_address": r["wallet_address"],
                "action": r["action"],
                "detail": json.loads(r["detail_json"] or "{}"),
                "prev_hash": r["prev_hash"],
                "entry_hash": r["entry_hash"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
