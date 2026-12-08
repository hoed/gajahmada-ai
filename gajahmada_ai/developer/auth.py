"""
Unified Account Authentication, Session Management & RBAC for GajahMada AI Platform.

- Uses stdlib `hashlib.pbkdf2_hmac("sha256", ...)` (zero extra dependencies, Vercel <50MB safe).
- Brute-force protection (per-account lockout after consecutive failed login attempts).
- Session tokens (`gm_sess_*`) stored ONLY as SHA-256/HMAC-SHA256 hashes.
- Strict separation: API keys (`gm_live_*`, `gm_test_*`) are NEVER accepted as dashboard login sessions.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
import re
import secrets
import time
import uuid
from typing import Any, Dict, Optional

from gajahmada_ai.developer.storage import DeveloperStorage
from gajahmada_ai.enrollment.storage import utc_now_iso

_EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")
_PBKDF2_ITERS = 150_000
_MAX_FAILED_LOGINS = 5
_LOCKOUT_SECONDS = 300
_DEFAULT_SESSION_TTL_SEC = 7 * 24 * 3600
VALID_ROLES = ("user", "developer", "admin")
VALID_ACCOUNT_STATUSES = ("ACTIVE", "SUSPENDED", "DISABLED")


class DeveloperAuthError(RuntimeError):
    def __init__(self, message: str, *, code: str = "AUTH_ERROR", status_code: int = 401):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def _hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), _PBKDF2_ITERS)
    return f"pbkdf2_sha256${_PBKDF2_ITERS}${salt}${dk.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        alg, iters_s, salt, digest_hex = stored_hash.split("$", 3)
        if alg != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), int(iters_s))
        return hmac.compare_digest(dk.hex(), digest_hex)
    except Exception:
        return False


def _session_pepper() -> bytes:
    return (
        os.environ.get("GAJAHMADA_SESSION_PEPPER")
        or os.environ.get("GAJAHMADA_GDPACS_HASH_PEPPER")
        or "gajahmada-session-domain-v1"
    ).encode("utf-8")


def hash_session_token(raw_token: str) -> str:
    return hmac.new(_session_pepper(), f"gm-session:{raw_token}".encode("utf-8"), hashlib.sha256).hexdigest()


def _hash_ip(ip_addr: Optional[str]) -> Optional[str]:
    if not ip_addr:
        return None
    return hashlib.sha256(f"gm-ip:{ip_addr}".encode("utf-8")).hexdigest()[:24]


class DeveloperAuthService:
    """Unified user/developer/admin account and session service."""

    def __init__(self, storage: DeveloperStorage, *, session_ttl_seconds: int = _DEFAULT_SESSION_TTL_SEC):
        self.storage = storage
        self.session_ttl_seconds = max(300, int(session_ttl_seconds))

    @staticmethod
    def _public_account(row: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "user_id": row["user_id"],
            "email": row["email"],
            "display_name": row["display_name"],
            "role": row["role"],
            "status": row["status"],
            "wallet_address": row.get("wallet_address"),
            "balance_minor": int(row.get("balance_minor") or 0),
            "currency": row.get("currency") or "IDR",
            "last_login_at": row.get("last_login_at"),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def register(
        self,
        *,
        email: str,
        password: str,
        display_name: str,
        role: str = "developer",
        allow_admin_role: bool = False,
        wallet_address: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_email = (email or "").strip().lower()
        if not _EMAIL_RE.match(clean_email):
            raise DeveloperAuthError("Format email tidak valid.", code="INVALID_EMAIL", status_code=400)
        if not password or len(password) < 8 or len(password) > 128:
            raise DeveloperAuthError(
                "Password harus terdiri dari 8 hingga 128 karakter.",
                code="WEAK_PASSWORD",
                status_code=400,
            )
        clean_name = (display_name or clean_email.split("@")[0]).strip()[:80]
        if not clean_name:
            raise DeveloperAuthError("Nama tampilan wajib diisi.", code="INVALID_DISPLAY_NAME", status_code=400)

        target_role = (role or "developer").strip().lower()
        if target_role not in ("user", "developer", "admin"):
            target_role = "developer"
        if target_role == "admin" and not allow_admin_role:
            # Never allow self-registration as admin via public signup
            target_role = "developer"

        now = utc_now_iso()
        now_dt = datetime.now(timezone.utc)
        period_end = (now_dt + timedelta(days=30)).isoformat()
        user_id = f"usr_{uuid.uuid4().hex[:16]}"
        sub_id = f"sub_{uuid.uuid4().hex[:16]}"
        pw_hash = _hash_password(password)
        currency = os.environ.get("GAJAHMADA_BILLING_CURRENCY", "IDR").strip().upper() or "IDR"

        with self.storage.transaction() as conn:
            exists = conn.execute(
                "SELECT user_id FROM developer_accounts WHERE email = ?",
                (clean_email,),
            ).fetchone()
            if exists:
                raise DeveloperAuthError("Email sudah terdaftar.", code="EMAIL_ALREADY_REGISTERED", status_code=409)

            conn.execute(
                """
                INSERT INTO developer_accounts (
                    user_id, email, display_name, password_hash, role, status,
                    wallet_address, balance_minor, currency, failed_login_attempts,
                    locked_until_epoch, last_login_at, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    clean_email,
                    clean_name,
                    pw_hash,
                    target_role,
                    "ACTIVE",
                    (wallet_address or "").strip() or None,
                    0,
                    currency,
                    0,
                    None,
                    now,
                    "{}",
                    now,
                    now,
                ),
            )
            # Assign FREE starter subscription automatically
            conn.execute(
                """
                INSERT INTO developer_subscriptions (
                    subscription_id, user_id, plan_code, status,
                    current_period_start, current_period_end,
                    period_tokens_used, period_requests_used,
                    auto_renew, activated_by, payment_provider,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sub_id,
                    user_id,
                    "FREE",
                    "ACTIVE",
                    now,
                    period_end,
                    0,
                    0,
                    1,
                    "system:registration",
                    "free_tier",
                    now,
                    now,
                ),
            )
            row = dict(conn.execute("SELECT * FROM developer_accounts WHERE user_id = ?", (user_id,)).fetchone())

        session = self._create_session(user_id=user_id, ip_address=None, user_agent=None)
        return {
            "account": self._public_account(row),
            "session_token": session["session_token"],
            "session_id": session["session_id"],
            "expires_at": session["expires_at"],
            "subscription_id": sub_id,
            "plan_code": "FREE",
        }

    def _create_session(
        self,
        *,
        user_id: str,
        ip_address: Optional[str],
        user_agent: Optional[str],
    ) -> Dict[str, Any]:
        raw_token = f"gm_sess_{secrets.token_urlsafe(32)}"
        tok_hash = hash_session_token(raw_token)
        session_id = f"sess_{uuid.uuid4().hex[:16]}"
        now_epoch = time.time()
        exp_epoch = now_epoch + self.session_ttl_seconds
        now = utc_now_iso()
        with self.storage.transaction() as conn:
            conn.execute(
                """
                INSERT INTO developer_sessions (
                    session_id, user_id, token_hash, ip_hash, user_agent,
                    expires_at_epoch, revoked_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    user_id,
                    tok_hash,
                    _hash_ip(ip_address),
                    (user_agent or "")[:200] or None,
                    exp_epoch,
                    None,
                    now,
                ),
            )
        return {
            "session_id": session_id,
            "session_token": raw_token,
            "expires_at": datetime.fromtimestamp(exp_epoch, tz=timezone.utc).isoformat(),
        }

    def login(
        self,
        *,
        email: str,
        password: str,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_email = (email or "").strip().lower()
        now_epoch = time.time()
        now = utc_now_iso()
        auth_error: Optional[DeveloperAuthError] = None
        acc: Optional[Dict[str, Any]] = None

        with self.storage.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM developer_accounts WHERE email = ?",
                (clean_email,),
            ).fetchone()
            if not row:
                auth_error = DeveloperAuthError("Email atau password salah.", code="INVALID_CREDENTIALS", status_code=401)
            else:
                acc = dict(row)
                if acc["status"] != "ACTIVE":
                    auth_error = DeveloperAuthError(
                        f"Akun berstatus {acc['status']}. Hubungi administrator.",
                        code="ACCOUNT_NOT_ACTIVE",
                        status_code=403,
                    )
                else:
                    locked_until = acc.get("locked_until_epoch")
                    if locked_until and float(locked_until) > now_epoch:
                        wait_sec = int(float(locked_until) - now_epoch) + 1
                        auth_error = DeveloperAuthError(
                            f"Terlalu banyak percobaan login gagal. Coba lagi dalam {wait_sec} detik.",
                            code="ACCOUNT_LOCKED",
                            status_code=429,
                        )
                    elif not _verify_password(password or "", acc["password_hash"]):
                        fails = int(acc.get("failed_login_attempts") or 0) + 1
                        lock_ts = (now_epoch + _LOCKOUT_SECONDS) if fails >= _MAX_FAILED_LOGINS else None
                        conn.execute(
                            """
                            UPDATE developer_accounts
                            SET failed_login_attempts = ?, locked_until_epoch = ?, updated_at = ?
                            WHERE user_id = ?
                            """,
                            (fails, lock_ts, now, acc["user_id"]),
                        )
                        auth_error = DeveloperAuthError("Email atau password salah.", code="INVALID_CREDENTIALS", status_code=401)
                    else:
                        conn.execute(
                            """
                            UPDATE developer_accounts
                            SET failed_login_attempts = 0, locked_until_epoch = NULL, last_login_at = ?, updated_at = ?
                            WHERE user_id = ?
                            """,
                            (now, now, acc["user_id"]),
                        )
                        acc["last_login_at"] = now
                        acc["updated_at"] = now

        if auth_error is not None or acc is None:
            raise auth_error or DeveloperAuthError("Email atau password salah.", code="INVALID_CREDENTIALS", status_code=401)

        session = self._create_session(user_id=acc["user_id"], ip_address=ip_address, user_agent=user_agent)
        return {
            "account": self._public_account(acc),
            "session_token": session["session_token"],
            "session_id": session["session_id"],
            "expires_at": session["expires_at"],
        }

    def authenticate_session(self, raw_token: Optional[str]) -> Dict[str, Any]:
        token = (raw_token or "").strip()
        if not token:
            raise DeveloperAuthError("Sesi login diperlukan.", code="SESSION_REQUIRED", status_code=401)
        # Never allow Developer API Keys or GDPACS keys to be used as dashboard login sessions
        if token.startswith(("gm_live_", "gm_test_", "gm_node_", "gm_model_", "gm_service_", "gm_deploy_")):
            raise DeveloperAuthError(
                "API Key tidak dapat digunakan sebagai sesi login dashboard. Silakan login dengan akun Anda.",
                code="API_KEY_NOT_ALLOWED_FOR_DASHBOARD",
                status_code=403,
            )
        if not token.startswith("gm_sess_"):
            raise DeveloperAuthError("Format token sesi tidak valid.", code="INVALID_SESSION_TOKEN", status_code=401)

        tok_hash = hash_session_token(token)
        now_epoch = time.time()
        with self.storage.read_conn() as conn:
            row = conn.execute(
                """
                SELECT s.session_id, s.expires_at_epoch, s.revoked_at, a.*
                FROM developer_sessions s
                JOIN developer_accounts a ON a.user_id = s.user_id
                WHERE s.token_hash = ?
                """,
                (tok_hash,),
            ).fetchone()
            if not row:
                raise DeveloperAuthError("Sesi tidak valid atau sudah berakhir.", code="INVALID_SESSION", status_code=401)
            rec = dict(row)
            if rec.get("revoked_at"):
                raise DeveloperAuthError("Sesi telah dicabut (logout).", code="SESSION_REVOKED", status_code=401)
            if float(rec["expires_at_epoch"]) < now_epoch:
                raise DeveloperAuthError("Sesi telah kedaluwarsa. Silakan login kembali.", code="SESSION_EXPIRED", status_code=401)
            if rec["status"] != "ACTIVE":
                raise DeveloperAuthError(
                    f"Akun berstatus {rec['status']}.",
                    code="ACCOUNT_NOT_ACTIVE",
                    status_code=403,
                )
            pub = self._public_account(rec)
            pub["session_id"] = rec["session_id"]
            return pub

    def logout(self, raw_token: str) -> bool:
        token = (raw_token or "").strip()
        if not token.startswith("gm_sess_"):
            return False
        tok_hash = hash_session_token(token)
        now = utc_now_iso()
        with self.storage.transaction() as conn:
            cur = conn.execute(
                "UPDATE developer_sessions SET revoked_at = ? WHERE token_hash = ? AND revoked_at IS NULL",
                (now, tok_hash),
            )
            return cur.rowcount > 0

    def get_account(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self.storage.read_conn() as conn:
            row = conn.execute("SELECT * FROM developer_accounts WHERE user_id = ?", (user_id,)).fetchone()
            return self._public_account(dict(row)) if row else None

    def list_accounts(self, *, limit: int = 100, offset: int = 0) -> list[Dict[str, Any]]:
        with self.storage.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM developer_accounts ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (max(1, min(500, int(limit))), max(0, int(offset))),
            ).fetchall()
            return [self._public_account(dict(r)) for r in rows]

    def update_account_status_or_role(
        self,
        *,
        user_id: str,
        actor_id: str,
        actor_role: str,
        status: Optional[str] = None,
        role: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self.storage.transaction() as conn:
            row = conn.execute("SELECT * FROM developer_accounts WHERE user_id = ?", (user_id,)).fetchone()
            if not row:
                raise DeveloperAuthError("Akun tidak ditemukan.", code="ACCOUNT_NOT_FOUND", status_code=404)
            acc = dict(row)
            new_status = acc["status"]
            new_role = acc["role"]
            if status is not None:
                st = status.strip().upper()
                if st not in VALID_ACCOUNT_STATUSES:
                    raise DeveloperAuthError(f"Status tidak valid: {st}", code="INVALID_STATUS", status_code=400)
                new_status = st
            if role is not None:
                rl = role.strip().lower()
                if rl not in VALID_ROLES:
                    raise DeveloperAuthError(f"Role tidak valid: {rl}", code="INVALID_ROLE", status_code=400)
                new_role = rl

            conn.execute(
                "UPDATE developer_accounts SET status = ?, role = ?, updated_at = ? WHERE user_id = ?",
                (new_status, new_role, now, user_id),
            )
            if new_status != "ACTIVE":
                conn.execute(
                    "UPDATE developer_sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                    (now, user_id),
                )
            conn.execute(
                """
                INSERT INTO developer_admin_audit_logs (
                    audit_id, actor_id, actor_role, action, target_type, target_id, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"aud_{uuid.uuid4().hex[:16]}",
                    actor_id,
                    actor_role,
                    "account.update",
                    "developer_account",
                    user_id,
                    json.dumps({"old_status": acc["status"], "new_status": new_status, "old_role": acc["role"], "new_role": new_role}),
                    now,
                ),
            )
            updated = dict(conn.execute("SELECT * FROM developer_accounts WHERE user_id = ?", (user_id,)).fetchone())
            return self._public_account(updated)

    def upsert_admin_account(
        self,
        *,
        email: str,
        password: str,
        display_name: str = "GajahMada Administrator",
        actor_id: str = "system:bootstrap",
    ) -> Dict[str, Any]:
        """Create or promote an administrator account idempotently (never logs or stores plaintext password)."""
        clean_email = (email or "").strip().lower()
        if not _EMAIL_RE.match(clean_email):
            raise DeveloperAuthError("Format email tidak valid.", code="INVALID_EMAIL", status_code=400)
        if not password or len(password) < 8 or len(password) > 128:
            raise DeveloperAuthError("Password harus 8-128 karakter.", code="WEAK_PASSWORD", status_code=400)

        now = utc_now_iso()
        now_dt = datetime.now(timezone.utc)
        period_end = (now_dt + timedelta(days=365)).isoformat()
        pw_hash = _hash_password(password)
        currency = os.environ.get("GAJAHMADA_BILLING_CURRENCY", "IDR").strip().upper() or "IDR"

        with self.storage.transaction() as conn:
            row = conn.execute("SELECT * FROM developer_accounts WHERE email = ?", (clean_email,)).fetchone()
            if row:
                acc = dict(row)
                user_id = acc["user_id"]
                conn.execute(
                    """
                    UPDATE developer_accounts
                    SET password_hash = ?, display_name = ?, role = 'admin', status = 'ACTIVE',
                        failed_login_attempts = 0, locked_until_epoch = NULL, updated_at = ?
                    WHERE user_id = ?
                    """,
                    (pw_hash, display_name.strip()[:80] or acc["display_name"], now, user_id),
                )
                action = "admin.updated"
            else:
                user_id = f"usr_{uuid.uuid4().hex[:16]}"
                sub_id = f"sub_{uuid.uuid4().hex[:16]}"
                conn.execute(
                    """
                    INSERT INTO developer_accounts (
                        user_id, email, display_name, password_hash, role, status,
                        wallet_address, balance_minor, currency, failed_login_attempts,
                        locked_until_epoch, last_login_at, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        clean_email,
                        display_name.strip()[:80] or "GajahMada Administrator",
                        pw_hash,
                        "admin",
                        "ACTIVE",
                        None,
                        0,
                        currency,
                        0,
                        None,
                        None,
                        json.dumps({"bootstrapped_admin": True}),
                        now,
                        now,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO developer_subscriptions (
                        subscription_id, user_id, plan_code, status,
                        current_period_start, current_period_end,
                        period_tokens_used, period_requests_used,
                        auto_renew, activated_by, payment_provider,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sub_id,
                        user_id,
                        "ENTERPRISE",
                        "ACTIVE",
                        now,
                        period_end,
                        0,
                        0,
                        1,
                        actor_id,
                        "system_admin",
                        now,
                        now,
                    ),
                )
                action = "admin.created"

            conn.execute(
                """
                INSERT INTO developer_admin_audit_logs (
                    audit_id, actor_id, actor_role, action, target_type, target_id, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"aud_{uuid.uuid4().hex[:16]}",
                    actor_id,
                    "admin",
                    action,
                    "developer_account",
                    user_id,
                    json.dumps({"email": clean_email, "role": "admin"}),
                    now,
                ),
            )
            final_row = dict(conn.execute("SELECT * FROM developer_accounts WHERE user_id = ?", (user_id,)).fetchone())
            return {"action": action, "account": self._public_account(final_row)}
