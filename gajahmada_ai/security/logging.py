"""
GajahMada AI — Centralized Secure Logging & Information-Redaction Layer (Release 2.6).

Provides:
- Structured JSON logging with normalized UTC/ISO-8601 + WIB timestamps and correlation IDs
- Environment-aware severity filtering (`GAJAHMADA_LOG_LEVEL`, `GAJAHMADA_ENV`)
- Structured (URL/header/mapping/env-aware) + pattern-based sensitive data redaction
- Centralized allowlist for safe Operator View and Secure Debug View log fields
- Safe exception and traceback sanitization (never leaks credentials, tokens, or raw secrets)
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import re
import traceback
import uuid
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

WIB_TZ = timezone(timedelta(hours=7), name="WIB")

# ── Severity Normalization ────────────────────────────────────────────────────

LEVEL_ORDER: Dict[str, int] = {
    "DEBUG": 10,
    "INFO": 20,
    "OK": 20,
    "WARN": 30,
    "WARNING": 30,
    "ERROR": 40,
    "ERR": 40,
    "CRITICAL": 50,
}

# ── Centralized Allowlists ────────────────────────────────────────────────────

OPERATOR_SAFE_FIELDS = frozenset({
    "id",
    "timestamp",
    "iso_timestamp",
    "time_str",
    "level",
    "service",
    "module",
    "node_id",
    "event",
    "message",
    "correlation_id",
    "credentials_exposed",
    "metadata",
})

SAFE_METADATA_KEYS = frozenset({
    "status",
    "status_code",
    "latency_ms",
    "elapsed_s",
    "rag_matches",
    "block_index",
    "verification_status",
    "docs_count",
    "peers_count",
    "mode",
    "configured",
    "connected",
    "key_mode",
    "error_type",
    "endpoint",
    "method",
    "intent",
    "answer_origin",
})

# ── Sensitive Keys, Env Vars, Query Params, and Patterns ──────────────────────

SENSITIVE_ENV_VARS = frozenset({
    "SUPABASE_SERVICE_ROLE_KEY",
    "SUPABASE_SECRET_KEY",
    "SUPABASE_JWT_SECRET",
    "SUPABASE_ANON_KEY",
    "SUPABASE_PUBLISHABLE_KEY",
    "VITE_SUPABASE_PUBLISHABLE_KEY",
    "DATABASE_URL",
    "POSTGRES_URL",
    "PGPASSWORD",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "GAJAHMADA_INFERENCE_KEY",
    "GAJAHMADA_INFERENCE_KEY_300M",
    "GAJAHMADA_ADMIN_KEY",
    "GAJAHMADA_OPERATOR_KEY",
    "GAJAHMADA_ADMIN_API_KEY",
    "GAJAHMADA_OPERATOR_API_KEY",
    "GAJAHMADA_GDPACS_HASH_PEPPER",
    "GAJAHMADA_JWT_SECRET",
    "GAJAHMADA_NODE_PRIVATE_KEY",
    "GAJAHMADA_NODE_PRIVATE_KEY_B64",
    "GAJAHMADA_NODE_PRIVATE_KEY_PEM",
    "GAJAHMADA_GUNE_NODE_API_KEY",
    "GAJAHMADA_REGISTRY_DATABASE_URL",
    "GAJAHMADA_NODE_SEED",
    "GAJAHMADA_SURVIVAL_WEBHOOK_URL",
    "CLOUDFLARE_TUNNEL_TOKEN",
    "CF_TUNNEL_TOKEN",
    "TUNNEL_TOKEN",
    "GAJAHMADA_BITCOIN_RPC_PASSWORD",
    "GAJAHMADA_BITCOIN_RPC_USER",
    "GAJAHMADA_BITCOIN_RPC_COOKIE_FILE",
    "BITCOIN_RPC_PASSWORD",
    "BITCOIN_RPC_USER",
})

SENSITIVE_KEY_TOKENS = (
    "secret",
    "password",
    "passwd",
    "pwd",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "private_key",
    "encryption_key",
    "snapshot_key",
    "state_key",
    "wrapped_dek",
    "ephemeral_pub",
    "wrap_nonce",
    "vault_key",
    "node_seed",
    "service_role",
    "jwt",
    "bearer",
    "x-inference-key",
    "x-api-key",
    "dsn",
    "connection_string",
    "rpc_password",
    "rpc_cookie",
    "seed_phrase",
    "mnemonic",
    "wif",
    "xprv",
    "tprv",
)

SENSITIVE_QUERY_PARAMS = frozenset({
    "token",
    "access_token",
    "refresh_token",
    "id_token",
    "key",
    "apikey",
    "api_key",
    "secret",
    "password",
    "pwd",
    "auth",
    "jwt",
    "sig",
    "signature",
    "session",
    "cookie",
})

_URL_RE = re.compile(r"\b(?:https?|postgres(?:ql)?|mysql|redis|mongodb(?:\+srv)?|amqp)://[^\s'\"<>)\]]+", re.IGNORECASE)
_SUPABASE_HOST_RE = re.compile(r"(?:^|\.)supabase\.(?:co|in|net)$", re.IGNORECASE)

_ENV_ASSIGN_RE = re.compile(
    r"\b("
    + "|".join(
        sorted(
            set(SENSITIVE_ENV_VARS)
            | {
                "SUPABASE_URL",
                "VITE_SUPABASE_URL",
                "GAJAHMADA_INFERENCE_URL",
                "API_KEY",
                "SECRET_KEY",
                "ACCESS_TOKEN",
                "REFRESH_TOKEN",
                "PASSWORD",
            }
        )
    )
    + r")\s*[:=]\s*(['\"]?)[^\s,'\";\r\n]+(\2)",
    re.IGNORECASE,
)

_HEADER_SECRET_RE = re.compile(
    r"(?i)\b(authorization|x-api-key|x-inference-key|x-gip-id-session|apikey|cookie|set-cookie)\s*:\s*(?:(?:Bearer|Basic|Token)\s+)?[^\s,;'\r\n\"]+"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_KNOWN_TOKEN_RE = re.compile(
    r"\b(?:hf_[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{16,}|gho_[A-Za-z0-9]{16,}|"
    r"sk-[A-Za-z0-9_\-]{12,}|sb_secret_[A-Za-z0-9_\-]{8,}|sb_publishable_[A-Za-z0-9_\-]{8,}|"
    r"sbp_[A-Za-z0-9]{16,}|gm-admin-[A-Za-z0-9_\-]{8,}|gm-op-[A-Za-z0-9_\-]{8,}|"
    r"gm_(?:node|model|service|admin|deploy)_[A-Za-z0-9_\-.]{12,}|gip1-[A-Za-z0-9_\-]{12,}|"
    r"gm-gajahmada-inference-secret-2024|"
    r"__cookie__:[0-9a-fA-F]{16,}|(?:xprv|tprv|yprv|zprv)[1-9A-HJ-NP-Za-km-z]{20,})\b"
)
_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.IGNORECASE,
)
_SNAPSHOT_KEY_INLINE_RE = re.compile(
    r"(?i)(['\"]?)\b(encryption_key|snapshot_key|state_key|wrapped_dek(?:_b64)?|ephemeral_pub(?:_b64)?|wrap_nonce(?:_b64)?|dek|kek|vault_key|node_seed)\b\1\s*[:=]\s*(['\"]?)[^\s,'\";\r\n}\]]+(\3)"
)
_ABS_PATH_RE = re.compile(r"(?:/(?:home|Users|root|var|etc|tmp|app|opt)/[^\s:'\",)\]]+)")


def normalize_level(level: str) -> str:
    lvl = (level or "INFO").strip().upper()
    if lvl == "ERR":
        return "ERROR"
    if lvl == "WARNING":
        return "WARN"
    return lvl if lvl in LEVEL_ORDER else "INFO"


def _is_sensitive_key(key: str) -> bool:
    kl = (key or "").strip().lower()
    if kl.upper() in SENSITIVE_ENV_VARS:
        return True
    return any(tok in kl for tok in SENSITIVE_KEY_TOKENS)


def sanitize_url(raw_url: str, *, redact_supabase_host: bool = True) -> str:
    """Structurally parse a URL and redact credentials, sensitive query params, and Supabase project hosts."""
    text = (raw_url or "").strip()
    if not text:
        return ""
    try:
        parsed = urlsplit(text)
    except Exception:
        return "[REDACTED_URL]"

    scheme = (parsed.scheme or "").lower()
    if scheme in ("postgres", "postgresql", "mysql", "redis", "mongodb", "mongodb+srv", "amqp"):
        return f"[REDACTED_{scheme.upper().replace('+', '_')}_URL]"

    host = parsed.hostname or ""
    if redact_supabase_host and _SUPABASE_HOST_RE.search(host):
        return "[REDACTED_SUPABASE_URL]"

    # Strip embedded userinfo (user:pass@host)
    if parsed.username or parsed.password:
        netloc = f"[REDACTED_CREDS]@{host}" + (f":{parsed.port}" if parsed.port else "")
    else:
        netloc = parsed.netloc

    # Redact sensitive query parameters structurally
    clean_query = ""
    if parsed.query:
        pairs = parse_qsl(parsed.query, keep_blank_values=True)
        redacted_pairs = [
            (k, "[REDACTED]" if (k.lower() in SENSITIVE_QUERY_PARAMS or _is_sensitive_key(k)) else v)
            for k, v in pairs
        ]
        clean_query = urlencode(redacted_pairs, safe="[]")

    return urlunsplit((parsed.scheme, netloc, parsed.path, clean_query, ""))


def _active_env_secrets() -> List[str]:
    """Return runtime values of known sensitive env vars (len >= 8) for literal scrubbing."""
    vals: List[str] = []
    for name in SENSITIVE_ENV_VARS:
        v = (os.environ.get(name) or "").strip()
        if len(v) >= 8:
            vals.append(v)
    return sorted(set(vals), key=len, reverse=True)


def sanitize_text(
    text: Any,
    *,
    redact_paths: bool = False,
    redact_quoted_fragments: bool = False,
    extra_secrets: Optional[Sequence[str]] = None,
) -> str:
    """Sanitize arbitrary text using structured URL parsing + env value scrubbing + secret patterns."""
    s = "" if text is None else str(text)
    if not s:
        return ""

    # 1. Scrub PEM blocks first (multiline)
    s = _PEM_RE.sub("[REDACTED_PRIVATE_KEY]", s)

    # 2. Scrub literal values of configured sensitive environment variables + caller-supplied secrets
    for secret_val in _active_env_secrets():
        if secret_val in s:
            s = s.replace(secret_val, "[REDACTED_SECRET]")
    if extra_secrets:
        for secret_val in extra_secrets:
            sv = (secret_val or "").strip()
            if len(sv) >= 6 and sv in s:
                s = s.replace(sv, "[REDACTED_SECRET]")

    # 3. Structurally sanitize URLs (DB strings, embedded creds, query params, Supabase hosts)
    s = _URL_RE.sub(lambda m: sanitize_url(m.group(0)), s)

    # 4. Redact explicit env assignments and inline survival snapshot key material
    s = _ENV_ASSIGN_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", s)
    s = _SNAPSHOT_KEY_INLINE_RE.sub(lambda m: f"{m.group(2)}=[REDACTED_KEY]", s)

    # 5. Redact sensitive HTTP header lines
    s = _HEADER_SECRET_RE.sub(lambda m: f"{m.group(1)}: [REDACTED]", s)

    # 6. Redact Bearer tokens, JWTs, and known token prefixes
    s = _BEARER_RE.sub("Bearer [REDACTED]", s)
    s = _JWT_RE.sub("[REDACTED_JWT]", s)
    s = _KNOWN_TOKEN_RE.sub("[REDACTED_SECRET]", s)

    # 7. Optionally redact filesystem paths (useful for public error/health strings)
    if redact_paths:
        s = _ABS_PATH_RE.sub("[REDACTED_PATH]", s)

    # 8. Optionally redact single-quoted user fragments for anonymous log readers
    if redact_quoted_fragments:
        s = re.sub(r"'[^']*'", "'[redacted]'", s)

    return s


def sanitize_headers(headers: Mapping[str, Any]) -> Dict[str, str]:
    """Structurally sanitize an HTTP header mapping."""
    out: Dict[str, str] = {}
    for k, v in (headers or {}).items():
        ks = str(k)
        if _is_sensitive_key(ks):
            out[ks] = "[REDACTED]"
        else:
            out[ks] = sanitize_text(v)
    return out


def sanitize_mapping(
    data: Any,
    *,
    allowlist: Optional[Iterable[str]] = None,
    max_depth: int = 4,
    redact_paths: bool = False,
) -> Any:
    """Recursively sanitize dicts/lists; enforces sensitive-key redaction and optional key allowlist."""
    if max_depth <= 0:
        return "[TRUNCATED]"
    if isinstance(data, Mapping):
        allowed_set = set(allowlist) if allowlist is not None else None
        out: Dict[str, Any] = {}
        for k, v in data.items():
            ks = str(k)
            if allowed_set is not None and ks not in allowed_set:
                continue
            if _is_sensitive_key(ks):
                out[ks] = "[REDACTED]"
            else:
                out[ks] = sanitize_mapping(v, allowlist=None, max_depth=max_depth - 1, redact_paths=redact_paths)
        return out
    if isinstance(data, (list, tuple)):
        return [sanitize_mapping(item, allowlist=None, max_depth=max_depth - 1, redact_paths=redact_paths) for item in data[:50]]
    if isinstance(data, (int, float, bool)) or data is None:
        return data
    return sanitize_text(data, redact_paths=redact_paths)


def sanitize_exception(exc: BaseException, *, include_type: bool = True, max_len: int = 220) -> str:
    """Return a sanitized single-line error description with paths and secrets scrubbed."""
    msg = sanitize_text(str(exc), redact_paths=True).replace("\r", " ").replace("\n", " ").strip()
    if len(msg) > max_len:
        msg = msg[:max_len].rstrip() + "..."
    if include_type:
        return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
    return msg


def sanitize_traceback(exc: Optional[BaseException] = None, *, raw_tb: Optional[str] = None, max_lines: int = 20) -> List[str]:
    """Return sanitized traceback lines safe for admin-only debug diagnostics."""
    tb_text = raw_tb if raw_tb is not None else (
        "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)) if exc is not None else ""
    )
    if not tb_text:
        return []
    lines = [sanitize_text(ln, redact_paths=True) for ln in tb_text.splitlines() if ln.strip()]
    return lines[-max_lines:]


class CentralizedSecurityLogger:
    """
    Reusable structured logger with centralized redaction, correlation IDs,
    environment-aware severity filtering, and Operator vs Secure Debug views.
    """

    def __init__(
        self,
        service_name: str = "gajahmada-api",
        max_entries: int = 200,
    ):
        self.service_name = service_name
        self.max_entries = max(20, int(max_entries))
        self._entries: List[Dict[str, Any]] = []
        self._seq: int = 0

    @property
    def min_level(self) -> int:
        env_lvl = os.environ.get("GAJAHMADA_LOG_LEVEL", "").strip().upper()
        if env_lvl in LEVEL_ORDER:
            return LEVEL_ORDER[env_lvl]
        env_name = os.environ.get("GAJAHMADA_ENV", "production").strip().lower()
        return LEVEL_ORDER["DEBUG"] if env_name in ("dev", "development", "debug") else LEVEL_ORDER["INFO"]

    def record(
        self,
        module: str,
        level: str,
        message: str,
        *,
        event: Optional[str] = None,
        node_id: Optional[str] = None,
        correlation_id: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        exc: Optional[BaseException] = None,
        debug_context: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        norm_level = normalize_level(level)
        now_utc = datetime.now(timezone.utc)
        now_wib = now_utc.astimezone(WIB_TZ)
        self._seq += 1

        clean_message = sanitize_text(message, redact_paths=True)
        safe_meta = sanitize_mapping(metadata or {}, allowlist=SAFE_METADATA_KEYS, redact_paths=True)
        if exc is not None:
            safe_meta["error_type"] = type(exc).__name__

        sanitized_debug = sanitize_mapping(debug_context or {}, redact_paths=True)
        if exc is not None:
            sanitized_debug["exception"] = sanitize_exception(exc)
            tb_lines = sanitize_traceback(exc)
            if tb_lines:
                sanitized_debug["traceback"] = tb_lines

        entry: Dict[str, Any] = {
            "id": self._seq,
            "timestamp": round(now_utc.timestamp(), 3),
            "iso_timestamp": now_utc.isoformat(),
            "time_str": now_wib.strftime("%H:%M:%S"),
            "level": norm_level,
            "service": self.service_name,
            "module": sanitize_text(module or "system")[:64],
            "node_id": sanitize_text(node_id or "local")[:32],
            "event": sanitize_text(event or f"{module}.{norm_level.lower()}")[:80],
            "message": clean_message,
            "correlation_id": sanitize_text(correlation_id or f"cor-{uuid.uuid4().hex[:10]}")[:40],
            "credentials_exposed": False,
            "metadata": safe_meta,
            "_debug": sanitized_debug,
        }

        if LEVEL_ORDER.get(norm_level, 20) >= self.min_level or norm_level in ("WARN", "ERROR", "CRITICAL"):
            self._entries.append(entry)
            if len(self._entries) > self.max_entries:
                del self._entries[: len(self._entries) - self.max_entries]
        return self.to_operator_entry(entry, redact_quoted=False)

    def to_operator_entry(self, entry: Mapping[str, Any], *, redact_quoted: bool = True) -> Dict[str, Any]:
        """Project a log entry through the centralized OPERATOR_SAFE_FIELDS allowlist."""
        out = {k: entry.get(k) for k in OPERATOR_SAFE_FIELDS if k in entry}
        out["message"] = sanitize_text(
            out.get("message", ""),
            redact_paths=True,
            redact_quoted_fragments=redact_quoted,
        )
        out["credentials_exposed"] = False
        return out

    def to_debug_entry(self, entry: Mapping[str, Any]) -> Dict[str, Any]:
        """Project a log entry for admin-only Secure Debug View (still fully secret-redacted)."""
        out = self.to_operator_entry(entry, redact_quoted=False)
        out["debug_context"] = sanitize_mapping(entry.get("_debug") or {}, redact_paths=True)
        return out

    def query(
        self,
        *,
        limit: int = 50,
        level: Optional[str] = None,
        service: Optional[str] = None,
        module: Optional[str] = None,
        node_id: Optional[str] = None,
        include_debug: bool = False,
        redact_quoted: bool = True,
    ) -> List[Dict[str, Any]]:
        lvl_filter = normalize_level(level) if level else None
        svc_filter = (service or "").strip().lower()
        mod_filter = (module or "").strip().lower()
        node_filter = (node_id or "").strip().lower()

        matched = []
        for entry in self._entries:
            if lvl_filter and entry.get("level") != lvl_filter:
                continue
            if svc_filter and svc_filter not in str(entry.get("service", "")).lower() and svc_filter not in str(entry.get("module", "")).lower():
                continue
            if mod_filter and mod_filter not in str(entry.get("module", "")).lower():
                continue
            if node_filter and node_filter not in str(entry.get("node_id", "")).lower():
                continue
            matched.append(
                self.to_debug_entry(entry)
                if include_debug
                else self.to_operator_entry(entry, redact_quoted=redact_quoted)
            )
        return matched[-max(1, min(int(limit), 200)) :]

    def clear(self) -> None:
        self._entries.clear()

    def to_json_line(self, entry: Mapping[str, Any]) -> str:
        return json.dumps(self.to_operator_entry(entry, redact_quoted=False), ensure_ascii=False)
