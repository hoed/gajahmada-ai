"""
Developer API Key Management (`gm_live_*` & `gm_test_*`) — Isolated from GDPACS Node Credentials.

Security guarantees:
- CSPRNG secret generation (`secrets.token_urlsafe(32)`).
- Never stores plaintext API keys in DB, logs, analytics, or error messages.
- Stores domain-separated HMAC-SHA256 hash (`GAJAHMADA_DEV_KEY_PEPPER`).
- Returns full secret ONCE at creation/rotation only.
- Constant-time verification (`hmac.compare_digest`).
- Distinct live (`gm_live_`) vs test (`gm_test_`) environments.
- Rate-limited key creation.
- Scopes: `model:inference`, `model:read`, `usage:read`, `billing:read`, `billing:manage`, `key:manage`.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
import uuid
from typing import Any, Deque, Dict, Iterable, List, Optional

from gajahmada_ai.developer.storage import DeveloperStorage
from gajahmada_ai.enrollment.storage import utc_now_iso

ALLOWED_DEVELOPER_SCOPES = (
    "model:inference",
    "model:read",
    "usage:read",
    "billing:read",
    "billing:manage",
    "key:manage",
)
DEFAULT_DEVELOPER_SCOPES = ("model:inference", "model:read", "usage:read")
KEY_PREFIX_BY_ENV = {"live": "gm_live_", "test": "gm_test_"}
_DEV_EPHEMERAL_KEY_PEPPER = secrets.token_hex(32)


class DeveloperKeyError(RuntimeError):
    def __init__(self, message: str, *, code: str = "API_KEY_ERROR", status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def _is_production_runtime() -> bool:
    return (
        os.environ.get("VERCEL") == "1"
        or os.environ.get("GAJAHMADA_REQUIRE_DURABLE_STORAGE") == "1"
        or os.environ.get("GAJAHMADA_ENV", "").strip().lower() in ("production", "prod")
    )


def _key_pepper() -> bytes:
    configured = (
        os.environ.get("GAJAHMADA_DEV_KEY_PEPPER")
        or os.environ.get("GAJAHMADA_GDPACS_HASH_PEPPER")
        or os.environ.get("GAJAHMADA_ADMIN_API_KEY")
        or ""
    ).strip()
    if configured:
        return configured.encode("utf-8")
    if _is_production_runtime():
        raise DeveloperKeyError(
            "GAJAHMADA_DEV_KEY_PEPPER (or GAJAHMADA_GDPACS_HASH_PEPPER) must be configured in production.",
            code="DEV_KEY_PEPPER_MISSING",
            status_code=503,
        )
    return _DEV_EPHEMERAL_KEY_PEPPER.encode("utf-8")


def hash_developer_api_key(raw_key: str) -> str:
    return hmac.new(_key_pepper(), f"gm-dev-key:{raw_key}".encode("utf-8"), hashlib.sha256).hexdigest()


class DeveloperAPIKeyService:
    """Lifecycle and verification service for Developer API Keys."""

    def __init__(self, storage: DeveloperStorage, *, create_rate_limit_per_min: int = 10):
        self.storage = storage
        self.create_rate_limit_per_min = max(1, int(create_rate_limit_per_min))
        self._rl_lock = threading.Lock()
        self._create_buckets: Dict[str, Deque[float]] = {}

    def _enforce_create_rate_limit(self, user_id: str) -> None:
        now = time.time()
        cutoff = now - 60.0
        with self._rl_lock:
            q = self._create_buckets.setdefault(user_id, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.create_rate_limit_per_min:
                raise DeveloperKeyError(
                    "Batas pembuatan API Key per menit tercapai. Silakan tunggu sebentar.",
                    code="KEY_CREATE_RATE_LIMITED",
                    status_code=429,
                )
            q.append(now)

    @staticmethod
    def _validate_scopes(scopes: Optional[Iterable[str]]) -> List[str]:
        if scopes is None:
            return list(DEFAULT_DEVELOPER_SCOPES)
        cleaned: List[str] = []
        for s in scopes:
            st = str(s or "").strip().lower()
            if not st:
                continue
            if st not in ALLOWED_DEVELOPER_SCOPES:
                raise DeveloperKeyError(
                    f"Scope tidak valid atau tidak diizinkan untuk Developer API Key: '{st}'.",
                    code="INVALID_SCOPE",
                    status_code=400,
                )
            if st not in cleaned:
                cleaned.append(st)
        if not cleaned:
            raise DeveloperKeyError("Minimal satu scope wajib dipilih.", code="EMPTY_SCOPES", status_code=400)
        return cleaned

    @staticmethod
    def _parse_allowed_models(raw: Any) -> Optional[List[str]]:
        if not raw:
            return None
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(parsed, list):
                cleaned = [str(m).strip().lower() for m in parsed if str(m).strip()]
                return cleaned or None
        except Exception:
            pass
        return None

    @staticmethod
    def _public_key(row: Dict[str, Any], scopes: List[str]) -> Dict[str, Any]:
        return {
            "key_id": row["key_id"],
            "user_id": row["user_id"],
            "name": row["name"],
            "environment": row["environment"],
            "key_prefix": row["key_prefix"],
            "masked_key": f"{row['key_prefix']}••••••{row['key_hint']}",
            "status": row["status"],
            "scopes": list(scopes),
            "allowed_models": DeveloperAPIKeyService._parse_allowed_models(row.get("allowed_models_json")),
            "monthly_token_limit": row.get("monthly_token_limit"),
            "monthly_request_limit": row.get("monthly_request_limit"),
            "rpm_limit": row.get("rpm_limit"),
            "last_used_at": row.get("last_used_at"),
            "expires_at": row.get("expires_at"),
            "rotated_from_key_id": row.get("rotated_from_key_id"),
            "revoked_at": row.get("revoked_at"),
            "revoke_reason": row.get("revoke_reason"),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def _get_scopes(self, conn: Any, key_id: str) -> List[str]:
        rows = conn.execute(
            "SELECT scope FROM developer_api_key_scopes WHERE key_id = ? ORDER BY scope ASC",
            (key_id,),
        ).fetchall()
        return [r["scope"] for r in rows]

    def create_key(
        self,
        *,
        user_id: str,
        name: str,
        environment: str = "live",
        scopes: Optional[Iterable[str]] = None,
        allowed_models: Optional[Iterable[str]] = None,
        monthly_token_limit: Optional[int] = None,
        monthly_request_limit: Optional[int] = None,
        rpm_limit: Optional[int] = None,
        expires_at: Optional[str] = None,
        rotated_from_key_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._enforce_create_rate_limit(user_id)
        env = (environment or "live").strip().lower()
        if env not in KEY_PREFIX_BY_ENV:
            raise DeveloperKeyError("Environment API key harus 'live' atau 'test'.", code="INVALID_ENVIRONMENT", status_code=400)
        clean_name = (name or "").strip()[:80]
        if not clean_name:
            raise DeveloperKeyError("Nama API Key wajib diisi.", code="INVALID_KEY_NAME", status_code=400)
        valid_scopes = self._validate_scopes(scopes)
        clean_models: Optional[List[str]] = None
        if allowed_models is not None:
            cm = [str(m).strip().lower() for m in allowed_models if str(m).strip()]
            clean_models = list(dict.fromkeys(cm)) or None
        allowed_models_json = json.dumps(clean_models) if clean_models is not None else None

        prefix = KEY_PREFIX_BY_ENV[env]
        raw_secret = f"{prefix}{secrets.token_urlsafe(32)}"
        key_hint = raw_secret[-4:]
        tok_hash = hash_developer_api_key(raw_secret)
        key_id = f"key_{uuid.uuid4().hex[:16]}"
        now = utc_now_iso()

        with self.storage.transaction() as conn:
            # Enforce plan max_api_keys limit
            active_cnt_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM developer_api_keys WHERE user_id = ? AND status = 'ACTIVE'",
                (user_id,),
            ).fetchone()
            active_cnt = int(active_cnt_row["cnt"] if active_cnt_row else 0)
            plan_row = conn.execute(
                """
                SELECT p.max_api_keys
                FROM developer_subscriptions s
                JOIN developer_pricing_plans p ON p.plan_code = s.plan_code
                WHERE s.user_id = ? AND s.status IN ('ACTIVE', 'TRIAL')
                ORDER BY s.created_at DESC LIMIT 1
                """,
                (user_id,),
            ).fetchone()
            max_keys = int(plan_row["max_api_keys"]) if plan_row else 2
            if rotated_from_key_id is None and active_cnt >= max_keys:
                raise DeveloperKeyError(
                    f"Batas maksimal API Key aktif untuk paket Anda ({max_keys}) telah tercapai.",
                    code="MAX_API_KEYS_REACHED",
                    status_code=403,
                )

            conn.execute(
                """
                INSERT INTO developer_api_keys (
                    key_id, user_id, name, environment, key_prefix, key_hint, token_hash,
                    status, monthly_token_limit, monthly_request_limit, rpm_limit,
                    allowed_models_json, last_used_at, expires_at, rotated_from_key_id,
                    revoked_at, revoked_by, revoke_reason, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key_id,
                    user_id,
                    clean_name,
                    env,
                    prefix,
                    key_hint,
                    tok_hash,
                    "ACTIVE",
                    int(monthly_token_limit) if monthly_token_limit is not None else None,
                    int(monthly_request_limit) if monthly_request_limit is not None else None,
                    int(rpm_limit) if rpm_limit is not None else None,
                    allowed_models_json,
                    None,
                    expires_at,
                    rotated_from_key_id,
                    None,
                    None,
                    None,
                    now,
                    now,
                ),
            )
            for sc in valid_scopes:
                conn.execute(
                    "INSERT INTO developer_api_key_scopes (key_id, scope, granted_at) VALUES (?, ?, ?)",
                    (key_id, sc, now),
                )
            row = dict(conn.execute("SELECT * FROM developer_api_keys WHERE key_id = ?", (key_id,)).fetchone())

        meta = self._public_key(row, valid_scopes)
        return {
            "api_key": raw_secret,  # One-time reveal ONLY!
            "one_time_warning": "Simpan API Key ini sekarang. Secret lengkap tidak akan ditampilkan lagi.",
            "key": meta,
        }

    def list_keys(self, *, user_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self.storage.read_conn() as conn:
            if user_id is not None:
                rows = conn.execute(
                    "SELECT * FROM developer_api_keys WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                    (user_id, max(1, min(500, int(limit)))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM developer_api_keys ORDER BY created_at DESC LIMIT ?",
                    (max(1, min(500, int(limit))),),
                ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                rd = dict(r)
                out.append(self._public_key(rd, self._get_scopes(conn, rd["key_id"])))
            return out

    def revoke_key(
        self,
        *,
        key_id: str,
        actor_user_id: str,
        actor_role: str = "developer",
        reason: str = "revoked_by_owner",
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self.storage.transaction() as conn:
            row = conn.execute("SELECT * FROM developer_api_keys WHERE key_id = ?", (key_id,)).fetchone()
            if not row:
                raise DeveloperKeyError("API Key tidak ditemukan.", code="KEY_NOT_FOUND", status_code=404)
            kd = dict(row)
            if actor_role != "admin" and kd["user_id"] != actor_user_id:
                raise DeveloperKeyError("Anda tidak memiliki izin mencabut API Key ini.", code="FORBIDDEN_KEY_ACCESS", status_code=403)
            conn.execute(
                """
                UPDATE developer_api_keys
                SET status = 'REVOKED', revoked_at = ?, revoked_by = ?, revoke_reason = ?, updated_at = ?
                WHERE key_id = ?
                """,
                (now, actor_user_id, (reason or "revoked")[:160], now, key_id),
            )
            if actor_role == "admin":
                conn.execute(
                    """
                    INSERT INTO developer_admin_audit_logs (
                        audit_id, actor_id, actor_role, action, target_type, target_id, details_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"aud_{uuid.uuid4().hex[:16]}",
                        actor_user_id,
                        actor_role,
                        "api_key.revoke",
                        "developer_api_key",
                        key_id,
                        json.dumps({"owner_user_id": kd["user_id"], "reason": reason}),
                        now,
                    ),
                )
            updated = dict(conn.execute("SELECT * FROM developer_api_keys WHERE key_id = ?", (key_id,)).fetchone())
            scopes = self._get_scopes(conn, key_id)
            return self._public_key(updated, scopes)

    def rotate_key(self, *, key_id: str, user_id: str) -> Dict[str, Any]:
        now = utc_now_iso()
        with self.storage.transaction() as conn:
            row = conn.execute("SELECT * FROM developer_api_keys WHERE key_id = ?", (key_id,)).fetchone()
            if not row:
                raise DeveloperKeyError("API Key tidak ditemukan.", code="KEY_NOT_FOUND", status_code=404)
            old = dict(row)
            if old["user_id"] != user_id:
                raise DeveloperKeyError("Anda tidak memiliki izin merotasi API Key ini.", code="FORBIDDEN_KEY_ACCESS", status_code=403)
            if old["status"] != "ACTIVE":
                raise DeveloperKeyError("Hanya API Key berstatus ACTIVE yang dapat dirotasi.", code="KEY_NOT_ACTIVE", status_code=400)
            old_scopes = self._get_scopes(conn, key_id)
            conn.execute(
                """
                UPDATE developer_api_keys
                SET status = 'ROTATED', revoked_at = ?, revoked_by = ?, revoke_reason = 'rotated', updated_at = ?
                WHERE key_id = ?
                """,
                (now, user_id, now, key_id),
            )

        created = self.create_key(
            user_id=user_id,
            name=old["name"],
            environment=old["environment"],
            scopes=old_scopes,
            allowed_models=self._parse_allowed_models(old.get("allowed_models_json")),
            monthly_token_limit=old.get("monthly_token_limit"),
            monthly_request_limit=old.get("monthly_request_limit"),
            rpm_limit=old.get("rpm_limit"),
            expires_at=old.get("expires_at"),
            rotated_from_key_id=key_id,
        )
        created["rotated_from_key_id"] = key_id
        return created

    def authenticate_api_key(
        self,
        raw_key: Optional[str],
        *,
        required_scope: Optional[str] = None,
        touch_last_used: bool = True,
    ) -> Dict[str, Any]:
        token = (raw_key or "").strip()
        if not token:
            raise DeveloperKeyError("Authorization Bearer API Key diperlukan.", code="MISSING_API_KEY", status_code=401)
        # Strict boundary: reject GDPACS node/model/service/admin/deploy credentials on Developer API Gateway
        if token.startswith(("gm_node_", "gm_model_", "gm_service_", "gm_deploy_", "gm_admin_", "gm-admin-", "gm_sess_")):
            raise DeveloperKeyError(
                "Kredensial internal node/operator/sesi tidak dapat digunakan pada Developer API Gateway. Gunakan Developer API Key (gm_live_* atau gm_test_*).",
                code="INVALID_CREDENTIAL_NAMESPACE",
                status_code=403,
            )
        if not token.startswith(("gm_live_", "gm_test_")):
            raise DeveloperKeyError("Format Developer API Key tidak valid.", code="INVALID_API_KEY_FORMAT", status_code=401)

        tok_hash = hash_developer_api_key(token)
        with self.storage.read_conn() as conn:
            row = conn.execute(
                """
                SELECT k.*, a.email, a.display_name, a.role AS account_role, a.status AS account_status,
                       a.balance_minor, a.currency
                FROM developer_api_keys k
                JOIN developer_accounts a ON a.user_id = k.user_id
                WHERE k.token_hash = ?
                """,
                (tok_hash,),
            ).fetchone()
            if not row:
                raise DeveloperKeyError("API Key tidak valid.", code="INVALID_API_KEY", status_code=401)
            rec = dict(row)
            if not hmac.compare_digest(rec["token_hash"], tok_hash):
                raise DeveloperKeyError("API Key tidak valid.", code="INVALID_API_KEY", status_code=401)
            if rec["status"] != "ACTIVE":
                raise DeveloperKeyError(
                    f"API Key tidak aktif (status: {rec['status']}).",
                    code="API_KEY_INACTIVE",
                    status_code=401,
                )
            if rec["account_status"] != "ACTIVE":
                raise DeveloperKeyError(
                    f"Akun pemilik API Key berstatus {rec['account_status']}.",
                    code="ACCOUNT_NOT_ACTIVE",
                    status_code=403,
                )
            if rec.get("expires_at"):
                try:
                    exp_dt = datetime.fromisoformat(str(rec["expires_at"]).replace("Z", "+00:00"))
                    if exp_dt < datetime.now(timezone.utc):
                        raise DeveloperKeyError("API Key telah kedaluwarsa.", code="API_KEY_EXPIRED", status_code=401)
                except ValueError:
                    pass
            scopes = self._get_scopes(conn, rec["key_id"])

        if required_scope and required_scope not in scopes:
            raise DeveloperKeyError(
                f"API Key tidak memiliki scope yang diperlukan: '{required_scope}'.",
                code="INSUFFICIENT_SCOPE",
                status_code=403,
            )

        if touch_last_used:
            now = utc_now_iso()
            with self.storage.transaction() as conn:
                conn.execute(
                    "UPDATE developer_api_keys SET last_used_at = ?, updated_at = ? WHERE key_id = ?",
                    (now, now, rec["key_id"]),
                )

        return {
            "key_id": rec["key_id"],
            "user_id": rec["user_id"],
            "email": rec["email"],
            "display_name": rec["display_name"],
            "account_role": rec["account_role"],
            "balance_minor": int(rec["balance_minor"] or 0),
            "currency": rec["currency"] or "IDR",
            "name": rec["name"],
            "environment": rec["environment"],
            "key_prefix": rec["key_prefix"],
            "masked_key": f"{rec['key_prefix']}••••••{rec['key_hint']}",
            "scopes": scopes,
            "allowed_models": self._parse_allowed_models(rec.get("allowed_models_json")),
            "monthly_token_limit": rec.get("monthly_token_limit"),
            "monthly_request_limit": rec.get("monthly_request_limit"),
            "rpm_limit": rec.get("rpm_limit"),
        }
