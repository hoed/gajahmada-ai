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

import httpx

from gajahmada_ai.developer.storage import DeveloperStorage
from gajahmada_ai.enrollment.storage import utc_now_iso

_EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")
_PBKDF2_ITERS = 150_000
_MAX_FAILED_LOGINS = 5
_LOCKOUT_SECONDS = 300
_DEFAULT_SESSION_TTL_SEC = 7 * 24 * 3600
_DEV_EPHEMERAL_PEPPER = secrets.token_hex(32)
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


def _is_production_runtime() -> bool:
    return (
        os.environ.get("VERCEL") == "1"
        or os.environ.get("GAJAHMADA_REQUIRE_DURABLE_STORAGE") == "1"
        or os.environ.get("GAJAHMADA_ENV", "").strip().lower() in ("production", "prod")
    )


def _session_pepper() -> bytes:
    configured = (
        os.environ.get("GAJAHMADA_SESSION_PEPPER")
        or os.environ.get("GAJAHMADA_GDPACS_HASH_PEPPER")
        or os.environ.get("GAJAHMADA_ADMIN_API_KEY")
        or ""
    ).strip()
    if configured:
        return configured.encode("utf-8")
    if _is_production_runtime():
        raise DeveloperAuthError(
            "GAJAHMADA_SESSION_PEPPER (or GAJAHMADA_GDPACS_HASH_PEPPER) must be configured in production.",
            code="SESSION_PEPPER_MISSING",
            status_code=503,
        )
    return _DEV_EPHEMERAL_PEPPER.encode("utf-8")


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

    @staticmethod
    def _is_configured_admin_email(email: str, app_metadata: Optional[Dict[str, Any]] = None) -> bool:
        clean = (email or "").strip().lower()
        if isinstance(app_metadata, dict) and str(app_metadata.get("role") or "").lower() == "admin":
            return True
        env_admins = os.environ.get("GAJAHMADA_ADMIN_EMAILS", "hoedhud@gmail.com")
        allowed = {e.strip().lower() for e in env_admins.split(",") if e.strip()}
        return clean in allowed

    def sync_supabase_user(
        self,
        *,
        email: str,
        display_name: Optional[str] = None,
        supabase_user_id: Optional[str] = None,
        password_for_local_sync: Optional[str] = None,
        app_metadata: Optional[Dict[str, Any]] = None,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Upsert a verified Supabase Auth user into `developer_accounts` and issue a GajahMada session."""
        clean_email = (email or "").strip().lower()
        if not _EMAIL_RE.match(clean_email):
            raise DeveloperAuthError("Email Supabase tidak valid.", code="INVALID_EMAIL", status_code=400)

        now = utc_now_iso()
        now_dt = datetime.now(timezone.utc)
        is_admin = self._is_configured_admin_email(clean_email, app_metadata)
        clean_name = (display_name or clean_email.split("@")[0]).strip()[:80]
        currency = os.environ.get("GAJAHMADA_BILLING_CURRENCY", "IDR").strip().upper() or "IDR"

        with self.storage.transaction() as conn:
            row = conn.execute("SELECT * FROM developer_accounts WHERE email = ?", (clean_email,)).fetchone()
            if row:
                acc = dict(row)
                if acc["status"] != "ACTIVE":
                    raise DeveloperAuthError(
                        f"Akun berstatus {acc['status']}. Hubungi administrator.",
                        code="ACCOUNT_NOT_ACTIVE",
                        status_code=403,
                    )
                user_id = acc["user_id"]
                new_role = "admin" if is_admin else acc["role"]
                new_pw_hash = _hash_password(password_for_local_sync) if password_for_local_sync else acc["password_hash"]
                meta = json.loads(acc.get("metadata_json") or "{}")
                if supabase_user_id:
                    meta["supabase_user_id"] = supabase_user_id
                conn.execute(
                    """
                    UPDATE developer_accounts
                    SET role = ?, password_hash = ?, failed_login_attempts = 0, locked_until_epoch = NULL,
                        last_login_at = ?, metadata_json = ?, updated_at = ?
                    WHERE user_id = ?
                    """,
                    (new_role, new_pw_hash, now, json.dumps(meta), now, user_id),
                )
            else:
                user_id = f"usr_{uuid.uuid4().hex[:16]}"
                sub_id = f"sub_{uuid.uuid4().hex[:16]}"
                pw_hash = _hash_password(password_for_local_sync or secrets.token_urlsafe(32))
                role = "admin" if is_admin else "developer"
                plan_code = "ENTERPRISE" if is_admin else "FREE"
                period_end = (now_dt + timedelta(days=365 if is_admin else 30)).isoformat()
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
                        role,
                        "ACTIVE",
                        None,
                        0,
                        currency,
                        0,
                        None,
                        now,
                        json.dumps({"supabase_user_id": supabase_user_id, "auth_provider": "supabase"}),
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
                        plan_code,
                        "ACTIVE",
                        now,
                        period_end,
                        0,
                        0,
                        1,
                        "system:supabase_sync",
                        "supabase_auth",
                        now,
                        now,
                    ),
                )
            final_row = dict(conn.execute("SELECT * FROM developer_accounts WHERE user_id = ?", (user_id,)).fetchone())

        session = self._create_session(user_id=user_id, ip_address=ip_address, user_agent=user_agent)
        return {
            "account": self._public_account(final_row),
            "session_token": session["session_token"],
            "session_id": session["session_id"],
            "expires_at": session["expires_at"],
            "synced_from": "supabase_auth",
        }

    def login_with_supabase_sync(
        self,
        *,
        email: str,
        password: str,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Authenticate against local DB first; if not found or password changed in Supabase Auth, verify via Supabase Auth API and sync."""
        try:
            return self.login(email=email, password=password, ip_address=ip_address, user_agent=user_agent)
        except DeveloperAuthError as local_exc:
            if local_exc.code in ("ACCOUNT_LOCKED", "ACCOUNT_NOT_ACTIVE"):
                raise
            supa_url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
            supa_key = (
                os.environ.get("SUPABASE_PUBLISHABLE_KEY", "").strip()
                or os.environ.get("SUPABASE_ANON_KEY", "").strip()
                or os.environ.get("SUPABASE_SECRET_KEY", "").strip()
            )
            if not supa_url or not supa_key or os.environ.get("PYTEST_CURRENT_TEST"):
                raise
            try:
                with httpx.Client(timeout=8.0) as client:
                    r = client.post(
                        f"{supa_url}/auth/v1/token?grant_type=password",
                        headers={"apikey": supa_key, "Content-Type": "application/json"},
                        json={"email": (email or "").strip().lower(), "password": password},
                    )
                if r.status_code != 200:
                    raise local_exc
                payload = r.json()
                s_user = payload.get("user") or {}
                s_email = str(s_user.get("email") or email).strip().lower()
                u_meta = s_user.get("user_metadata") or {}
                d_name = u_meta.get("full_name") or u_meta.get("name") or s_email.split("@")[0]
                return self.sync_supabase_user(
                    email=s_email,
                    display_name=str(d_name),
                    supabase_user_id=str(s_user.get("id") or "") or None,
                    password_for_local_sync=password,
                    app_metadata=s_user.get("app_metadata") or {},
                    ip_address=ip_address,
                    user_agent=user_agent,
                )
            except DeveloperAuthError:
                raise
            except Exception:
                raise local_exc

    def exchange_supabase_access_token(
        self,
        *,
        access_token: str,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Verify a Supabase Auth OAuth access_token (e.g. Google Login) server-side and issue a GajahMada session."""
        tok = (access_token or "").strip()
        if not tok:
            raise DeveloperAuthError("Token Supabase tidak ditemukan.", code="MISSING_SUPABASE_TOKEN", status_code=400)
        supa_url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
        supa_key = (
            os.environ.get("SUPABASE_PUBLISHABLE_KEY", "").strip()
            or os.environ.get("SUPABASE_ANON_KEY", "").strip()
            or os.environ.get("SUPABASE_SECRET_KEY", "").strip()
        )
        if not supa_url or not supa_key:
            raise DeveloperAuthError(
                "Supabase Auth belum dikonfigurasi pada server.",
                code="SUPABASE_AUTH_NOT_CONFIGURED",
                status_code=503,
            )
        try:
            with httpx.Client(timeout=8.0) as client:
                r = client.get(
                    f"{supa_url}/auth/v1/user",
                    headers={"apikey": supa_key, "Authorization": f"Bearer {tok}"},
                )
        except Exception as exc:
            raise DeveloperAuthError("Gagal menghubungi server Supabase Auth.", code="SUPABASE_AUTH_UNREACHABLE", status_code=503) from exc

        if r.status_code != 200:
            raise DeveloperAuthError("Token login Google/Supabase tidak valid atau kedaluwarsa.", code="INVALID_SUPABASE_TOKEN", status_code=401)

        s_user = r.json()
        s_email = str(s_user.get("email") or "").strip().lower()
        if not s_email:
            raise DeveloperAuthError("Akun Google/Supabase tidak menyertakan alamat email.", code="EMAIL_REQUIRED", status_code=400)
        u_meta = s_user.get("user_metadata") or {}
        d_name = u_meta.get("full_name") or u_meta.get("name") or s_email.split("@")[0]
        return self.sync_supabase_user(
            email=s_email,
            display_name=str(d_name),
            supabase_user_id=str(s_user.get("id") or "") or None,
            app_metadata=s_user.get("app_metadata") or {},
            ip_address=ip_address,
            user_agent=user_agent,
        )


def verify_google_recaptcha(token: Optional[str], *, remote_ip: Optional[str] = None) -> None:
    """Server-side Google reCAPTCHA verification using `RECAPTCHA_SECRET_KEY` (never exposed to clients)."""
    secret = os.environ.get("RECAPTCHA_SECRET_KEY", "").strip()
    if not secret:
        return  # reCAPTCHA not configured in this environment
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("GAJAHMADA_ENFORCE_RECAPTCHA_IN_TEST", "0") != "1":
        return

    resp_tok = (token or "").strip()
    if not resp_tok:
        raise DeveloperAuthError(
            "Verifikasi Google reCAPTCHA wajib diselesaikan terlebih dahulu.",
            code="RECAPTCHA_REQUIRED",
            status_code=400,
        )
    form_data: Dict[str, str] = {"secret": secret, "response": resp_tok}
    if remote_ip:
        form_data["remoteip"] = remote_ip
    try:
        with httpx.Client(timeout=6.0) as client:
            r = client.post("https://www.google.com/recaptcha/api/siteverify", data=form_data)
        data = r.json() if r.status_code == 200 else {}
    except Exception as exc:
        raise DeveloperAuthError(
            "Gagal memverifikasi Google reCAPTCHA. Silakan coba lagi.",
            code="RECAPTCHA_VERIFY_ERROR",
            status_code=503,
        ) from exc

    if not data.get("success"):
        raise DeveloperAuthError(
            "Verifikasi Google reCAPTCHA tidak valid atau kedaluwarsa. Silakan centang ulang.",
            code="RECAPTCHA_FAILED",
            status_code=400,
        )
