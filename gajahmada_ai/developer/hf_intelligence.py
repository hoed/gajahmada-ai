"""
Hugging Face Global Model Intelligence & Independent Model Execution Registry
for GajahMada AI Hosted API Developer Platform.

Provides:
- Automatic Hugging Face Hub discovery (pagination, retry/backoff, public+private via server-side HF_TOKEN).
- Persistent registry, historical download/like snapshots, adoption analytics, and sync audit history.
- Independent per-model deployment records, health probing, and isolated runtime adapters
  so 12M, 20M/Tiny-01, 300M, and newly discovered models operate with zero cross-model coupling.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

import httpx

from gajahmada_ai.developer.bumblecore_adapter import BumbleCoreInferenceAdapter
from gajahmada_ai.developer.storage import DeveloperStorage
from gajahmada_ai.enrollment.storage import utc_now_iso

DEPLOYMENT_PROVIDERS = (
    "hf_published",
    "hf_inference_provider",
    "hf_inference_endpoint",
    "gajahmada_hosted_api",
    "external_node",
)

_NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"')
_ENV_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")


def _extract_license(tags: List[str], card_data: Dict[str, Any]) -> Optional[str]:
    if isinstance(card_data.get("license"), str) and card_data["license"].strip():
        return card_data["license"].strip()
    for t in tags:
        if isinstance(t, str) and t.startswith("license:"):
            return t.split(":", 1)[1].strip()
    return None


def _safe_endpoint_url(url: Optional[str]) -> Optional[str]:
    clean = (url or "").strip().rstrip("/")
    if not clean:
        return None
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("endpoint_url harus berupa URL http/https yang valid.")
    return clean


class HuggingFaceGlobalIntelligenceService:
    """Manages HF Hub synchronization, adoption snapshots, and independent per-model deployments."""

    def __init__(
        self,
        storage: DeveloperStorage,
        *,
        default_namespace: str = "Hoedhud",
        runtime_ctx_getter: Optional[Callable[[], Dict[str, Any]]] = None,
    ):
        self.storage = storage
        self.default_namespace = (os.environ.get("GAJAHMADA_HF_NAMESPACE", default_namespace) or "Hoedhud").strip()
        self._runtime_ctx_getter = runtime_ctx_getter
        self._adapter_lock = threading.RLock()
        self._dynamic_adapters: Dict[str, BumbleCoreInferenceAdapter] = {}

    # ── Secret-safe credential resolution ─────────────────────────────────────
    @staticmethod
    def _resolve_credential_value(env_key: Optional[str], model_id: str) -> Optional[str]:
        if env_key and _ENV_KEY_RE.match(env_key.strip()):
            val = os.environ.get(env_key.strip(), "").strip()
            if val:
                return val
        mid_low = (model_id or "").lower()
        if "300m" in mid_low:
            return (
                os.environ.get("GAJAHMADA_INFERENCE_KEY_300M", "").strip()
                or os.environ.get("GAJAHMADA_INFERENCE_KEY", "").strip()
                or None
            )
        if "12m" in mid_low:
            return (
                os.environ.get("GAJAHMADA_INFERENCE_KEY_12M", "").strip()
                or os.environ.get("GAJAHMADA_INFERENCE_KEY", "").strip()
                or None
            )
        if "20m" in mid_low or "tiny" in mid_low:
            return (
                os.environ.get("GAJAHMADA_INFERENCE_KEY_20M", "").strip()
                or os.environ.get("GAJAHMADA_INFERENCE_KEY", "").strip()
                or None
            )
        return os.environ.get("GAJAHMADA_INFERENCE_KEY", "").strip() or None

    # ── Hugging Face Hub Discovery & Sync ─────────────────────────────────────
    def _hf_headers(self) -> Dict[str, str]:
        headers = {"User-Agent": "GajahMada-Global-Model-Intelligence/1.0"}
        token = os.environ.get("HF_TOKEN", "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _fetch_hf_models_paginated(self, namespace: str, *, timeout_sec: float = 12.0) -> List[Dict[str, Any]]:
        url: Optional[str] = f"https://huggingface.co/api/models?author={namespace}&full=True&limit=100"
        headers = self._hf_headers()
        collected: List[Dict[str, Any]] = []
        pages = 0
        with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
            while url and pages < 20:
                pages += 1
                resp = None
                last_exc: Optional[Exception] = None
                for attempt in range(3):
                    try:
                        resp = client.get(url, headers=headers)
                        if resp.status_code == 429 or resp.status_code >= 500:
                            time.sleep(0.4 * (attempt + 1))
                            continue
                        break
                    except Exception as exc:
                        last_exc = exc
                        time.sleep(0.3 * (attempt + 1))
                if resp is None:
                    raise RuntimeError(f"HF_HUB_UNREACHABLE: {last_exc}")
                if resp.status_code != 200:
                    raise RuntimeError(f"HF_HUB_HTTP_{resp.status_code}")
                batch = resp.json()
                if not isinstance(batch, list):
                    break
                collected.extend(batch)
                link_hdr = resp.headers.get("Link", "")
                m = _NEXT_LINK_RE.search(link_hdr)
                url = m.group(1) if m else None
        return collected

    def sync_namespace(
        self,
        *,
        namespace: Optional[str] = None,
        trigger_type: str = "manual",
        actor_id: str = "system",
    ) -> Dict[str, Any]:
        ns = (namespace or self.default_namespace).strip() or "Hoedhud"
        sync_id = f"hfsync_{uuid.uuid4().hex[:16]}"
        started_at = utc_now_iso()
        t0 = time.perf_counter()
        discovered = 0
        updated = 0
        status = "OK"
        err_msg: Optional[str] = None

        try:
            items = self._fetch_hf_models_paginated(ns)
            discovered = len(items)
            now = utc_now_iso()
            with self.storage.transaction() as conn:
                cat_rows = conn.execute("SELECT model_id, hf_repo FROM developer_catalog_models").fetchall()
                repo_to_cat = {
                    str(dict(r).get("hf_repo") or "").strip().lower(): str(dict(r)["model_id"])
                    for r in cat_rows
                    if dict(r).get("hf_repo")
                }

                for item in items:
                    repo_id = str(item.get("id") or "").strip()
                    if not repo_id:
                        continue
                    author = str(item.get("author") or (repo_id.split("/")[0] if "/" in repo_id else ns))
                    model_name = repo_id.split("/", 1)[1] if "/" in repo_id else repo_id
                    tags = [str(t) for t in (item.get("tags") or [])]
                    card_data = item.get("cardData") if isinstance(item.get("cardData"), dict) else {}
                    lic = _extract_license(tags, card_data)
                    visibility = "private" if bool(item.get("private")) else "public"
                    downloads = int(item.get("downloads") or 0)
                    downloads_all = item.get("downloadsAllTime")
                    downloads_week = item.get("downloadsLastWeek")
                    likes = int(item.get("likes") or 0)
                    last_mod = str(item.get("lastModified") or "") or None
                    files = [
                        str(s.get("rfilename"))
                        for s in (item.get("siblings") or [])
                        if isinstance(s, dict) and s.get("rfilename")
                    ]
                    existing = conn.execute(
                        "SELECT repo_id, linked_catalog_model_id FROM hf_model_registry WHERE repo_id = ?",
                        (repo_id,),
                    ).fetchone()
                    linked_cat = (
                        dict(existing).get("linked_catalog_model_id")
                        if existing and dict(existing).get("linked_catalog_model_id")
                        else repo_to_cat.get(repo_id.lower())
                    )
                    if existing:
                        conn.execute(
                            """
                            UPDATE hf_model_registry
                            SET model_name = ?, author = ?, pipeline_tag = ?, library_name = ?,
                                tags_json = ?, license = ?, visibility = ?, downloads = ?,
                                downloads_all_time = ?, downloads_last_week = ?, likes = ?,
                                last_modified = ?, files_json = ?, card_metadata_json = ?,
                                linked_catalog_model_id = ?, is_stale = 0, last_synced_at = ?, updated_at = ?
                            WHERE repo_id = ?
                            """,
                            (
                                model_name,
                                author,
                                item.get("pipeline_tag"),
                                item.get("library_name"),
                                json.dumps(tags),
                                lic,
                                visibility,
                                downloads,
                                int(downloads_all) if downloads_all is not None else None,
                                int(downloads_week) if downloads_week is not None else None,
                                likes,
                                last_mod,
                                json.dumps(files),
                                json.dumps(card_data),
                                linked_cat,
                                now,
                                now,
                                repo_id,
                            ),
                        )
                    else:
                        conn.execute(
                            """
                            INSERT INTO hf_model_registry (
                                repo_id, model_name, author, pipeline_tag, library_name,
                                tags_json, license, visibility, downloads, downloads_all_time,
                                downloads_last_week, likes, last_modified, files_json,
                                card_metadata_json, linked_catalog_model_id, is_stale,
                                last_synced_at, created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                            """,
                            (
                                repo_id,
                                model_name,
                                author,
                                item.get("pipeline_tag"),
                                item.get("library_name"),
                                json.dumps(tags),
                                lic,
                                visibility,
                                downloads,
                                int(downloads_all) if downloads_all is not None else None,
                                int(downloads_week) if downloads_week is not None else None,
                                likes,
                                last_mod,
                                json.dumps(files),
                                json.dumps(card_data),
                                linked_cat,
                                now,
                                now,
                                now,
                            ),
                        )
                    conn.execute(
                        """
                        INSERT INTO hf_model_snapshots (
                            snapshot_id, repo_id, downloads, downloads_last_week, likes, captured_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"hfsnap_{uuid.uuid4().hex[:16]}",
                            repo_id,
                            downloads,
                            int(downloads_week) if downloads_week is not None else None,
                            likes,
                            now,
                        ),
                    )
                    updated += 1
        except Exception as exc:
            status = "ERROR"
            err_msg = str(exc)[:300]
            try:
                with self.storage.transaction() as conn:
                    conn.execute("UPDATE hf_model_registry SET is_stale = 1")
            except Exception:
                pass

        finished_at = utc_now_iso()
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        with self.storage.transaction() as conn:
            conn.execute(
                """
                INSERT INTO hf_sync_history (
                    sync_id, namespace, trigger_type, actor_id, models_discovered,
                    models_updated, status, error_message, duration_ms, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sync_id,
                    ns,
                    trigger_type,
                    actor_id,
                    discovered,
                    updated,
                    status,
                    err_msg,
                    duration_ms,
                    started_at,
                    finished_at,
                ),
            )
        return {
            "sync_id": sync_id,
            "namespace": ns,
            "trigger_type": trigger_type,
            "status": status,
            "models_discovered": discovered,
            "models_updated": updated,
            "error_message": err_msg,
            "duration_ms": duration_ms,
            "started_at": started_at,
            "finished_at": finished_at,
        }

    # ── Registry & Adoption Queries ───────────────────────────────────────────
    def list_registry_models(self, *, search: str = "", visibility: str = "", task: str = "") -> List[Dict[str, Any]]:
        with self.storage.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM hf_model_registry ORDER BY downloads DESC, likes DESC, repo_id ASC"
            ).fetchall()
            snaps = conn.execute(
                "SELECT repo_id, downloads, likes, captured_at FROM hf_model_snapshots ORDER BY captured_at DESC"
            ).fetchall()
            deps = conn.execute("SELECT * FROM hf_deployment_registry").fetchall()

        snaps_by_repo: Dict[str, List[Dict[str, Any]]] = {}
        for s in snaps:
            sd = dict(s)
            snaps_by_repo.setdefault(sd["repo_id"], []).append(sd)

        dep_by_repo = {
            str(dict(d).get("repo_id") or "").lower(): dict(d)
            for d in deps
            if dict(d).get("repo_id")
        }
        dep_by_mid = {str(dict(d)["model_id"]).lower(): dict(d) for d in deps}

        q = (search or "").strip().lower()
        vis_f = (visibility or "").strip().lower()
        task_f = (task or "").strip().lower()

        out: List[Dict[str, Any]] = []
        for idx, r in enumerate(rows, start=1):
            rd = dict(r)
            repo_id = rd["repo_id"]
            if q and q not in repo_id.lower() and q not in str(rd.get("tags_json") or "").lower():
                continue
            if vis_f and str(rd.get("visibility") or "").lower() != vis_f:
                continue
            if task_f and str(rd.get("pipeline_tag") or "").lower() != task_f:
                continue

            hist = snaps_by_repo.get(repo_id, [])
            growth_pct: Optional[float] = None
            if len(hist) >= 2:
                latest_d = int(hist[0]["downloads"] or 0)
                prev_d = int(hist[1]["downloads"] or 0)
                if prev_d > 0:
                    growth_pct = round(((latest_d - prev_d) / prev_d) * 100.0, 2)

            linked_mid = rd.get("linked_catalog_model_id")
            dep = dep_by_repo.get(repo_id.lower()) or (dep_by_mid.get(str(linked_mid).lower()) if linked_mid else None)
            out.append({
                "repo_id": repo_id,
                "repository_url": f"https://huggingface.co/{repo_id}",
                "model_name": rd["model_name"],
                "author": rd["author"],
                "pipeline_tag": rd.get("pipeline_tag"),
                "library_name": rd.get("library_name"),
                "tags": json.loads(rd.get("tags_json") or "[]"),
                "license": rd.get("license"),
                "visibility": rd.get("visibility") or "public",
                "downloads": int(rd.get("downloads") or 0),
                "downloads_all_time": rd.get("downloads_all_time"),
                "downloads_last_week": rd.get("downloads_last_week"),
                "likes": int(rd.get("likes") or 0),
                "growth_pct": growth_pct,
                "popularity_rank": idx,
                "last_modified": rd.get("last_modified"),
                "files": json.loads(rd.get("files_json") or "[]"),
                "card_metadata": json.loads(rd.get("card_metadata_json") or "{}"),
                "linked_catalog_model_id": linked_mid,
                "deployment": (
                    {
                        "deployment_id": dep["deployment_id"],
                        "model_id": dep["model_id"],
                        "provider": dep["provider"],
                        "status": dep["status"],
                        "is_enabled": bool(dep["is_enabled"]),
                    }
                    if dep
                    else None
                ),
                "is_stale": bool(rd.get("is_stale")),
                "last_synced_at": rd.get("last_synced_at"),
                "snapshots_count": len(hist),
            })
        return out

    def get_model_detail(self, repo_id: str) -> Optional[Dict[str, Any]]:
        clean = (repo_id or "").strip()
        models = self.list_registry_models()
        match = next((m for m in models if m["repo_id"].lower() == clean.lower()), None)
        if not match:
            return None
        with self.storage.read_conn() as conn:
            snaps = conn.execute(
                "SELECT snapshot_id, downloads, downloads_last_week, likes, captured_at "
                "FROM hf_model_snapshots WHERE repo_id = ? ORDER BY captured_at ASC LIMIT 90",
                (match["repo_id"],),
            ).fetchall()
        match["snapshots"] = [dict(s) for s in snaps]
        return match

    def get_adoption_analytics(self) -> Dict[str, Any]:
        models = self.list_registry_models()
        total_downloads = sum(m["downloads"] for m in models)
        total_likes = sum(m["likes"] for m in models)
        public_cnt = sum(1 for m in models if m["visibility"] == "public")
        private_cnt = sum(1 for m in models if m["visibility"] == "private")
        linked_cnt = sum(1 for m in models if m["linked_catalog_model_id"])
        with self.storage.read_conn() as conn:
            latest_sync = conn.execute(
                "SELECT * FROM hf_sync_history ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
            snaps = conn.execute(
                "SELECT repo_id, downloads, likes, captured_at FROM hf_model_snapshots ORDER BY captured_at ASC LIMIT 300"
            ).fetchall()

        growing = sorted(
            [m for m in models if m["growth_pct"] is not None],
            key=lambda x: (x["growth_pct"] or 0.0, x["downloads"]),
            reverse=True,
        )
        top_growing = growing[0] if growing else (models[0] if models else None)
        return {
            "total_models": len(models),
            "total_downloads": total_downloads,
            "total_likes": total_likes,
            "public_models": public_cnt,
            "private_models": private_cnt,
            "linked_hosted_models": linked_cnt,
            "top_growing_model": top_growing,
            "models_comparison": [
                {
                    "repo_id": m["repo_id"],
                    "model_name": m["model_name"],
                    "downloads": m["downloads"],
                    "downloads_last_week": m["downloads_last_week"],
                    "likes": m["likes"],
                    "growth_pct": m["growth_pct"],
                    "popularity_rank": m["popularity_rank"],
                }
                for m in models
            ],
            "snapshots": [dict(s) for s in snaps],
            "last_sync": dict(latest_sync) if latest_sync else None,
            "is_stale": any(m["is_stale"] for m in models),
            "note": "Statistik download Hugging Face dihitung terpisah dari penggunaan Hosted API.",
        }

    # ── Independent Deployments & Health Monitoring ───────────────────────────
    def list_deployments(self) -> List[Dict[str, Any]]:
        with self.storage.read_conn() as conn:
            deps = conn.execute("SELECT * FROM hf_deployment_registry ORDER BY model_id ASC").fetchall()
            health_rows = conn.execute(
                "SELECT * FROM hf_endpoint_health ORDER BY last_checked_at DESC"
            ).fetchall()
            usage_rows = conn.execute(
                """
                SELECT model_id,
                       COUNT(*) AS total_requests,
                       COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN 1 ELSE 0 END), 0) AS succeeded_requests,
                       COALESCE(SUM(CASE WHEN status != 'SUCCEEDED' THEN 1 ELSE 0 END), 0) AS failed_requests,
                       COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN total_tokens ELSE 0 END), 0) AS total_tokens,
                       COALESCE(SUM(CASE WHEN status = 'SUCCEEDED' THEN cost_minor ELSE 0 END), 0) AS revenue_minor,
                       COALESCE(AVG(CASE WHEN status = 'SUCCEEDED' THEN latency_ms END), 0.0) AS avg_latency_ms
                FROM developer_usage_records
                GROUP BY model_id
                """
            ).fetchall()

        latest_health: Dict[str, Dict[str, Any]] = {}
        for h in health_rows:
            hd = dict(h)
            if hd["model_id"] not in latest_health:
                latest_health[hd["model_id"]] = hd
        usage_by_mid = {str(dict(u)["model_id"]): dict(u) for u in usage_rows}

        out: List[Dict[str, Any]] = []
        for d in deps:
            dd = dict(d)
            mid = dd["model_id"]
            lh = latest_health.get(mid)
            u = usage_by_mid.get(mid, {})
            tot_req = int(u.get("total_requests") or 0)
            fail_req = int(u.get("failed_requests") or 0)
            err_rate = round((fail_req / tot_req) * 100.0, 2) if tot_req > 0 else 0.0
            cred_key = dd.get("credential_env_key")
            cred_configured = bool(self._resolve_credential_value(cred_key, mid))
            out.append({
                "deployment_id": dd["deployment_id"],
                "model_id": mid,
                "repo_id": dd.get("repo_id"),
                "provider": dd["provider"],
                "endpoint_url": dd.get("endpoint_url"),
                "endpoint_configured": bool(dd.get("endpoint_url")),
                "credential_env_key": cred_key,
                "credential_configured": cred_configured,
                "remote_model_id": dd.get("remote_model_id"),
                "is_enabled": bool(dd["is_enabled"]),
                "status": dd["status"],
                "timeout_sec": float(dd.get("timeout_sec") or 60.0),
                "latest_health": lh,
                "metrics": {
                    "total_requests": tot_req,
                    "succeeded_requests": int(u.get("succeeded_requests") or 0),
                    "failed_requests": fail_req,
                    "error_rate_pct": err_rate,
                    "total_tokens": int(u.get("total_tokens") or 0),
                    "revenue_minor": int(u.get("revenue_minor") or 0),
                    "avg_latency_ms": round(float(u.get("avg_latency_ms") or 0.0), 2),
                },
                "updated_at": dd["updated_at"],
            })
        return out

    def upsert_deployment(self, payload: Dict[str, Any], *, actor_id: str) -> Dict[str, Any]:
        model_id = str(payload.get("model_id") or "").strip().lower()
        if not model_id:
            raise ValueError("model_id wajib diisi.")
        provider = str(payload.get("provider") or "gajahmada_hosted_api").strip().lower()
        if provider not in DEPLOYMENT_PROVIDERS:
            raise ValueError(f"provider harus salah satu dari: {', '.join(DEPLOYMENT_PROVIDERS)}")
        ep_url = _safe_endpoint_url(payload.get("endpoint_url"))
        cred_key = (str(payload.get("credential_env_key") or "").strip() or None)
        if cred_key and not _ENV_KEY_RE.match(cred_key):
            raise ValueError("credential_env_key harus nama environment variable HURUF_BESAR (mis. GAJAHMADA_INFERENCE_KEY_20M).")
        is_enabled = bool(payload.get("is_enabled", True))
        remote_model_id = str(payload.get("remote_model_id") or "").strip() or None
        repo_id = str(payload.get("repo_id") or "").strip() or None
        timeout_sec = max(5.0, min(300.0, float(payload.get("timeout_sec") or 60.0)))
        now = utc_now_iso()

        with self.storage.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM hf_deployment_registry WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            status = "DISABLED" if not is_enabled else ("CONFIGURED" if ep_url else "UNCONFIGURED")
            if existing:
                conn.execute(
                    """
                    UPDATE hf_deployment_registry
                    SET repo_id = COALESCE(?, repo_id),
                        provider = ?,
                        endpoint_url = ?,
                        credential_env_key = ?,
                        remote_model_id = ?,
                        is_enabled = ?,
                        status = ?,
                        timeout_sec = ?,
                        updated_at = ?
                    WHERE model_id = ?
                    """,
                    (
                        repo_id,
                        provider,
                        ep_url,
                        cred_key,
                        remote_model_id,
                        1 if is_enabled else 0,
                        status,
                        timeout_sec,
                        now,
                        model_id,
                    ),
                )
                dep_id = dict(existing)["deployment_id"]
            else:
                dep_id = f"dep_{uuid.uuid4().hex[:12]}"
                conn.execute(
                    """
                    INSERT INTO hf_deployment_registry (
                        deployment_id, model_id, repo_id, provider, endpoint_url,
                        credential_env_key, remote_model_id, is_enabled, status,
                        timeout_sec, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        dep_id,
                        model_id,
                        repo_id,
                        provider,
                        ep_url,
                        cred_key,
                        remote_model_id,
                        1 if is_enabled else 0,
                        status,
                        timeout_sec,
                        json.dumps({"created_by": actor_id}),
                        now,
                        now,
                    ),
                )

            # Sync catalog link & model ACTIVE/DISABLED status cleanly if requested
            if repo_id:
                conn.execute(
                    "UPDATE hf_model_registry SET linked_catalog_model_id = ?, updated_at = ? WHERE repo_id = ?",
                    (model_id, now, repo_id),
                )
            cat_exists = conn.execute(
                "SELECT model_id FROM developer_catalog_models WHERE model_id = ?",
                (model_id,),
            ).fetchone()
            if cat_exists and "is_enabled" in payload:
                conn.execute(
                    "UPDATE developer_catalog_models SET status = ?, updated_at = ? WHERE model_id = ?",
                    ("ACTIVE" if is_enabled else "DISABLED", now, model_id),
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
                    "admin",
                    "deployment.upsert",
                    "hf_deployment_registry",
                    model_id,
                    json.dumps({
                        "deployment_id": dep_id,
                        "provider": provider,
                        "endpoint_configured": bool(ep_url),
                        "is_enabled": is_enabled,
                        "status": status,
                    }),
                    now,
                ),
            )

        with self._adapter_lock:
            self._dynamic_adapters.pop(model_id, None)

        return next((d for d in self.list_deployments() if d["model_id"] == model_id), {})

    def check_deployment_health(self, model_id: str) -> Dict[str, Any]:
        mid = (model_id or "").strip().lower()
        deps = self.list_deployments()
        dep = next((d for d in deps if d["model_id"].lower() == mid), None)
        if not dep:
            raise ValueError(f"Deployment untuk model '{model_id}' tidak ditemukan.")

        now = utc_now_iso()
        ep_url = dep.get("endpoint_url")
        health_status = "UNKNOWN"
        latency_ms: Optional[float] = None
        model_loaded = 0
        active_model_name: Optional[str] = None
        last_err_code: Optional[str] = None
        last_err_msg: Optional[str] = None
        last_success_at = (dep.get("latest_health") or {}).get("last_success_at")

        if not dep["is_enabled"]:
            health_status = "DISABLED"
        elif not ep_url:
            health_status = "UNCONFIGURED"
            last_err_code = "ENDPOINT_NOT_CONFIGURED"
        else:
            headers: Dict[str, str] = {}
            secret = self._resolve_credential_value(dep.get("credential_env_key"), mid)
            if secret:
                headers["Authorization"] = f"Bearer {secret}"
            probe_url = ep_url if ep_url.endswith("/health") else f"{ep_url}/health"
            t0 = time.perf_counter()
            try:
                with httpx.Client(timeout=4.5, follow_redirects=True) as client:
                    r = client.get(probe_url, headers=headers)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if r.status_code == 200:
                    data = r.json() if "json" in (r.headers.get("content-type") or "").lower() else {}
                    loaded = bool(data.get("model_loaded") or data.get("status") in ("ok", "ready", "healthy"))
                    model_loaded = 1 if loaded else 0
                    m_obj = data.get("model") if isinstance(data.get("model"), dict) else {}
                    active_model_name = m_obj.get("id") or data.get("model_id")
                    health_status = "HEALTHY" if loaded else "DEGRADED"
                    if loaded:
                        last_success_at = now
                else:
                    health_status = "UNHEALTHY"
                    last_err_code = f"HTTP_{r.status_code}"
                    last_err_msg = f"Health endpoint returned HTTP {r.status_code}"
            except Exception as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                health_status = "OFFLINE"
                last_err_code = "CONNECTION_FAILED"
                last_err_msg = type(exc).__name__

        err_rate = float((dep.get("metrics") or {}).get("error_rate_pct") or 0.0)
        health_id = f"hfhlth_{uuid.uuid4().hex[:16]}"
        with self.storage.transaction() as conn:
            conn.execute(
                """
                INSERT INTO hf_endpoint_health (
                    health_id, deployment_id, model_id, status, latency_ms, error_rate,
                    model_loaded, active_model_name, last_error_code, last_error_message,
                    last_checked_at, last_success_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    health_id,
                    dep["deployment_id"],
                    mid,
                    health_status,
                    latency_ms,
                    err_rate,
                    model_loaded,
                    active_model_name,
                    last_err_code,
                    last_err_msg,
                    now,
                    last_success_at,
                ),
            )
            conn.execute(
                "UPDATE hf_deployment_registry SET status = ?, updated_at = ? WHERE model_id = ?",
                (health_status, now, mid),
            )

        return {
            "health_id": health_id,
            "deployment_id": dep["deployment_id"],
            "model_id": mid,
            "provider": dep["provider"],
            "status": health_status,
            "latency_ms": latency_ms,
            "error_rate_pct": err_rate,
            "model_loaded": bool(model_loaded),
            "active_model_name": active_model_name,
            "last_error_code": last_err_code,
            "last_checked_at": now,
            "last_success_at": last_success_at,
        }

    # ── Independent Execution Adapter Resolver ────────────────────────────────
    def get_deployment_record(self, model_id: str) -> Optional[Dict[str, Any]]:
        mid = (model_id or "").strip().lower()
        with self.storage.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM hf_deployment_registry WHERE model_id = ?",
                (mid,),
            ).fetchone()
        return dict(row) if row else None

    def get_adapter_for_model(self, model_id: str) -> Optional[BumbleCoreInferenceAdapter]:
        """Return an isolated BumbleCoreInferenceAdapter built strictly from the model's own deployment record."""
        mid = (model_id or "").strip().lower()
        dep = self.get_deployment_record(mid)
        if not dep or not dep.get("is_enabled"):
            return None
        ep_url = (dep.get("endpoint_url") or "").strip().rstrip("/")
        if not ep_url:
            return None
        secret = self._resolve_credential_value(dep.get("credential_env_key"), mid)
        remote_mid = dep.get("remote_model_id")
        timeout_sec = float(dep.get("timeout_sec") or 60.0)
        with self._adapter_lock:
            cached = self._dynamic_adapters.get(mid)
            if (
                cached is not None
                and cached._remote_url == ep_url
                and cached._remote_api_key == (secret or "")
                and cached._remote_model_id == remote_mid
            ):
                return cached
            adapter = BumbleCoreInferenceAdapter(
                model_id=mid,
                canonical_name=remote_mid or mid,
                remote_url=ep_url,
                remote_api_key=secret,
                remote_model_id=remote_mid,
                generation_timeout_sec=timeout_sec,
                auto_load_local=False,
                allow_default_env_remote=False,
                allow_shared_native_runtime=False,
                runtime_ctx_getter=self._runtime_ctx_getter,
            )
            self._dynamic_adapters[mid] = adapter
            return adapter

    def list_sync_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.storage.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM hf_sync_history ORDER BY started_at DESC LIMIT ?",
                (max(1, min(200, int(limit))),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_global_overview(self, metering_analytics: Dict[str, Any]) -> Dict[str, Any]:
        adoption = self.get_adoption_analytics()
        deployments = self.list_deployments()
        verified_deps = sum(
            1 for d in deployments
            if d["is_enabled"] and (d.get("latest_health") or {}).get("status") == "HEALTHY"
        )
        return {
            "huggingface": {
                "namespace": self.default_namespace,
                "total_models": adoption["total_models"],
                "total_downloads": adoption["total_downloads"],
                "total_likes": adoption["total_likes"],
                "public_models": adoption["public_models"],
                "private_models": adoption["private_models"],
                "verified_deployments": verified_deps,
                "linked_hosted_models": adoption["linked_hosted_models"],
                "top_growing_model": adoption["top_growing_model"],
                "last_sync": adoption["last_sync"],
                "is_stale": adoption["is_stale"],
            },
            "hosted_api": {
                "total_users": metering_analytics.get("total_users", 0),
                "active_users": metering_analytics.get("active_users", 0),
                "active_api_keys": metering_analytics.get("active_api_keys", 0),
                "total_requests": metering_analytics.get("total_requests", 0),
                "succeeded_requests": metering_analytics.get("succeeded_requests", 0),
                "error_requests": metering_analytics.get("error_requests", 0),
                "total_tokens": metering_analytics.get("total_tokens", 0),
                "avg_latency_ms": metering_analytics.get("avg_latency_ms", 0.0),
                "total_revenue_minor": metering_analytics.get("actual_net_revenue_minor", 0),
                "gross_revenue_minor": metering_analytics.get("actual_gross_revenue_minor", 0),
            },
            "deployments": deployments,
        }
