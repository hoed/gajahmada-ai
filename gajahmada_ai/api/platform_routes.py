"""
GajahMada Platform Control Plane API Routes (`/api/v2/platform/*`).

Vercel-Free compatible, request-response only (zero background workers, zero fake data):
- GET  /api/v2/platform/status
- GET  /api/v2/platform/models
- GET  /api/v2/platform/models/{family}
- POST /api/v2/platform/factory/validate
- GET  /api/v2/platform/factory/estimator
- GET  /api/v2/platform/factory/distributed-plan
- GET  /api/v2/platform/providers
- GET  /api/v2/platform/nexus
- GET  /api/v2/platform/benchmarks
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, HTTPException, Query, Request

from gajahmada_ai.gnnm.bumblecore.architecture import build_bumblecore_300m_config
from gajahmada_ai.gnnm.bumblecore.data_pipeline import validate_gnnm_tokenizer
from gajahmada_ai.gnnm.bumblecore.evaluation import RELEASE_GATES
from gajahmada_ai.gnnm.bumblecore.gate_evidence import evaluate_evidence_based_gates
from gajahmada_ai.gnnm.bumblecore.preflight import run_bumblecore_preflight
from gajahmada_ai.gnnm.config import GNNM_PRESETS
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.gnnm.distributed_prep import (
    DistributedTrainingConfig,
    inspect_distributed_runtime_readiness,
)
from gajahmada_ai.gnnm.resource_estimator import REFERENCE_GPUS, estimate_model_resources
from gajahmada_ai.knowledge.providers import RetrievalProviderRegistry
from gajahmada_ai.platform.model_factory import (
    FAMILY_METADATA,
    build_unified_model_registry,
    validate_custom_architecture,
)
from gajahmada_ai.platform.nexus import NexusPrimeOrchestrator


def create_platform_router(get_runtime: Callable[[], Dict[str, Any]], repo_root: str) -> APIRouter:
    router = APIRouter(prefix="/api/v2/platform", tags=["GajahMada Platform Control Plane"])
    models_dir = os.path.join(repo_root, "models")

    def _build_providers(rt: Dict[str, Any]) -> RetrievalProviderRegistry:
        return RetrievalProviderRegistry(
            rag_store=rt.get("rag"),
            hybrid_retriever=rt.get("hybrid_retriever"),
        )

    def _build_nexus(rt: Dict[str, Any]) -> NexusPrimeOrchestrator:
        engine = rt.get("engine")
        return NexusPrimeOrchestrator(
            model_router=getattr(engine, "router", None) if engine else None,
            provider_registry=_build_providers(rt),
            scheduler=rt.get("scheduler"),
            gdpacs_service=rt.get("gdpacs_service"),
        )

    @router.get("/status")
    def platform_status():
        rt = get_runtime()
        is_vercel = os.environ.get("VERCEL") == "1"
        engine = rt.get("engine")
        cap = engine.capability_status() if engine else {}
        is_gateway = cap.get("active_neural_backend") == "bumblecore-gateway"
        neural_active = bool(cap.get("neural_inference_active", False)) and ((not is_vercel) or is_gateway)
        supabase_ok = bool(rt.get("supabase") and rt["supabase"].configured)
        providers = _build_providers(rt).report()

        return {
            "platform": "GajahMada AI — Sovereign Independent Intelligence",
            "runtime_environment": "VERCEL_FREE_SERVERLESS" if is_vercel else "LOCAL_OR_SERVER",
            "is_vercel": is_vercel,
            "native_model_inference": {
                "active": neural_active,
                "gateway_connected": bool(neural_active and is_gateway),
                "status_banner": (
                    f"ACTIVE ({cap.get('active_model_id')} via Remote BumbleCore Gateway)"
                    if (neural_active and is_gateway)
                    else (
                        f"ACTIVE ({cap.get('active_model_id')})"
                        if neural_active
                        else "NATIVE MODEL INFERENCE: UNAVAILABLE IN CURRENT RUNTIME"
                    )
                ),
                "active_backend": cap.get("active_neural_backend") if neural_active else None,
                "active_model_id": cap.get("active_model_id") if neural_active else None,
                "checkpoint_sha256": cap.get("checkpoint_sha256") if neural_active else None,
            },
            "storage": {
                "persistent_database_configured": supabase_ok or (not is_vercel),
                "mode": (
                    "SUPABASE_PGVECTOR_CONFIGURED"
                    if supabase_ok
                    else ("EPHEMERAL_VERCEL_TMP_ONLY" if is_vercel else "LOCAL_SQLITE_WAL")
                ),
                "browser_storage_supported": ["localStorage", "IndexedDB"],
                "warning": (
                    "Persistent server storage is not configured on Vercel Free; filesystem writes in /tmp do not persist across serverless cold starts. Configure optional Supabase or use browser IndexedDB/localStorage."
                    if (is_vercel and not supabase_ok)
                    else None
                ),
            },
            "retrieval_providers": providers,
            "training_execution": {
                "enabled_in_runtime": False if is_vercel else True,
                "status": "UNAVAILABLE ON VERCEL FREE" if is_vercel else "LOCAL ONLY",
            },
        }

    @router.get("/models")
    def list_unified_models():
        rt = get_runtime()
        engine = rt.get("engine")
        cap = engine.capability_status() if engine else {}
        return build_unified_model_registry(
            models_dir=models_dir,
            gnnm_registry=rt.get("gnnm_registry"),
            neural_inference_active=bool(cap.get("neural_inference_active", False)),
        )

    @router.get("/models/distributed")
    def list_distributed_models(
        language: Optional[str] = Query(default=None),
        capability: Optional[str] = Query(default=None),
        readiness_status: Optional[str] = Query(default=None),
        min_context_length: Optional[int] = Query(default=None, ge=16),
    ):
        rt = get_runtime()
        dreg = rt.get("distributed_models")
        if dreg is None:
            return {"count": 0, "models": [], "sovereign_policy": "NO_CENTRALIZED_PROVIDERS"}
        items = dreg.discover_models(
            language=language,
            capability=capability,
            readiness_status=readiness_status,
            min_context_length=min_context_length,
        )
        return {
            "count": len(items),
            "sovereign_policy": "NO_CENTRALIZED_PROVIDERS",
            "models": items,
        }

    @router.post("/models/distributed/advertise")
    def advertise_distributed_model(payload: Dict[str, Any], request: Request):
        rt = get_runtime()
        rt["auth"].authenticate_request(request, required_capability="learning:approve")
        dreg = rt.get("distributed_models")
        if dreg is None:
            raise HTTPException(status_code=503, detail="DistributedModelRegistry unavailable.")
        from gajahmada_ai.neural.distributed_registry import DistributedModelDescriptor

        try:
            fields = {k: v for k, v in payload.items() if k in DistributedModelDescriptor.__dataclass_fields__}
            if "node_identity" not in fields and rt.get("identity") is not None:
                fields["node_identity"] = rt["identity"].node_id
            desc = DistributedModelDescriptor(**fields)
            sign_locally = bool(payload.get("sign_with_local_node", True))
            return dreg.advertise_model(
                desc,
                signer_identity=rt.get("identity") if sign_locally else None,
                verifier_identity=rt.get("identity"),
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @router.post("/models/distributed/discover")
    def ingest_discovered_models(payload: Dict[str, Any], request: Request):
        rt = get_runtime()
        rt["auth"].authenticate_request(request, required_capability="learning:approve")
        dreg = rt.get("distributed_models")
        if dreg is None:
            raise HTTPException(status_code=503, detail="DistributedModelRegistry unavailable.")
        ads = payload.get("advertisements") or []
        req_sig = bool(payload.get("require_signature", True))
        return dreg.ingest_peer_advertisements(
            ads,
            verifier_identity=rt["identity"],
            require_signature=req_sig,
        )

    @router.get("/gkds")
    def platform_gkds_status():
        from gajahmada_ai.gnnm.gkds.registry import GKDSRegistry
        from gajahmada_ai.gnnm.gkds.standard import DEFAULT_GKDS_MIXTURE_WEIGHTS

        gkds_reg = GKDSRegistry()
        gkds_reg.seed_evaluated_catalog()
        docs_dir = os.path.join(repo_root, "docs")
        reports: Dict[str, Any] = {}
        for key, fn in (
            ("coverage", "dataset_coverage.json"),
            ("quality", "dataset_quality_report.json"),
            ("benchmark", "benchmark.json"),
        ):
            fp = os.path.join(docs_dir, fn)
            if os.path.isfile(fp):
                try:
                    with open(fp, "r", encoding="utf-8") as f:
                        reports[key] = json.load(f)
                except Exception:
                    reports[key] = None
            else:
                reports[key] = None
        return {
            "standard": "GKDS v2.8",
            "experimental_mixture_weights": DEFAULT_GKDS_MIXTURE_WEIGHTS,
            "registry_summary": gkds_reg.summary_report(),
            "datasets": gkds_reg.list_datasets(),
            "reports": reports,
        }

    @router.get("/models/{family}")
    def get_model_family(family: str):
        key = family.strip().lower()
        if key not in FAMILY_METADATA:
            raise HTTPException(status_code=404, detail=f"Unknown model family '{family}'.")
        rt = get_runtime()
        engine = rt.get("engine")
        cap = engine.capability_status() if engine else {}
        reg = build_unified_model_registry(
            models_dir=models_dir,
            gnnm_registry=rt.get("gnnm_registry"),
            neural_inference_active=bool(cap.get("neural_inference_active", False)),
        )
        fam = FAMILY_METADATA[key]
        fam_models = [m for m in reg["models"] if m["model_family"].lower() == key]
        return {
            "family_info": fam,
            "models": fam_models,
            "training_execution_policy": reg["training_execution_policy"],
        }

    @router.post("/factory/validate")
    def factory_validate_architecture(payload: Dict[str, Any]):
        try:
            return validate_custom_architecture(payload)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @router.get("/factory/estimator")
    def factory_estimator(
        preset: str = Query(default="TITANFORGE-70B"),
        target_gpu: str = Query(default="H100-80GB-SXM"),
        training_tokens: Optional[int] = Query(default=None, ge=1),
        mfu: float = Query(default=0.40, ge=0.05, le=0.85),
    ):
        if preset not in GNNM_PRESETS:
            raise HTTPException(status_code=404, detail=f"Unknown preset '{preset}'. Available: {list(GNNM_PRESETS.keys())}")
        cfg = GNNM_PRESETS[preset]
        return {
            "available_presets": list(GNNM_PRESETS.keys()),
            "available_gpus": list(REFERENCE_GPUS.keys()),
            "estimate": estimate_model_resources(cfg, training_tokens=training_tokens, mfu=mfu, target_gpu=target_gpu),
        }

    @router.get("/factory/distributed-plan")
    def factory_distributed_plan(
        preset: str = Query(default="TITANFORGE-70B"),
        target_gpu: str = Query(default="H100-80GB-SXM"),
    ):
        if preset not in GNNM_PRESETS:
            raise HTTPException(status_code=404, detail=f"Unknown preset '{preset}'.")
        cfg = GNNM_PRESETS[preset]
        tp = min(8, cfg.n_kv_heads) if cfg.n_kv_heads >= 1 else 1
        dist_cfg = DistributedTrainingConfig(model_name=cfg.name, target_gpu=target_gpu, tensor_parallel_size=tp)
        return inspect_distributed_runtime_readiness(cfg, dist_cfg)

    @router.get("/providers")
    def platform_providers():
        rt = get_runtime()
        return _build_providers(rt).report()

    @router.get("/nexus")
    def platform_nexus():
        rt = get_runtime()
        return _build_nexus(rt).status_report()

    @router.get("/bumblecore")
    def platform_bumblecore():
        cfg = build_bumblecore_300m_config()
        preflight = run_bumblecore_preflight(cfg=cfg, target_tokens=3_276_800_000)
        tok_audit = validate_gnnm_tokenizer(GNNMBPETokenizer())
        gate_report = evaluate_evidence_based_gates(models_dir)
        from gajahmada_ai.gnnm.data.huggingface.dataset_registry import HuggingFaceDatasetRegistry

        hf_ds_telemetry = HuggingFaceDatasetRegistry().summary_telemetry()
        pre_ev = gate_report["evidence"]["pretraining"]
        sft_ev = gate_report["evidence"]["sft"]
        eval_ev = gate_report["evidence"]["evaluation"]
        return {
            "release": "2.6",
            "lifecycle_stage": gate_report["lifecycle_stage"],
            "pretraining_status": gate_report["pretraining_status"],
            "status_taxonomy": [
                "CONFIGURED",
                "READY",
                "RUNNING",
                "SMOKE_TESTED",
                "TRAINED",
                "EVALUATED",
                "RELEASE_CANDIDATE",
                "PUBLISHED",
            ],
            "actual_telemetry": {
                "actual_pretraining_tokens": int(pre_ev.get("actual_tokens") or 0),
                "actual_pretraining_steps": int(pre_ev.get("actual_steps") or 0),
                "actual_sft_steps": int(sft_ev.get("actual_steps") or 0),
                "checkpoint_trust_verified": bool(pre_ev.get("passed", False)),
                "checkpoint_sha256": sft_ev.get("checkpoint_sha256") or pre_ev.get("checkpoint_sha256"),
                "evaluation_passed": bool(eval_ev.get("passed", False)),
                "evaluation_score": eval_ev.get("overall_score"),
                "evaluation_dataset_sha256": eval_ev.get("benchmark_dataset_sha256"),
                "blocked_at_gate": gate_report["release_gates"].get("blocked_at_gate"),
            },
            "theoretical_token_budget": {
                "micro_batch_size": 2,
                "gradient_accumulation_steps": 16,
                "sequence_length": 2048,
                "tokens_per_optimizer_step": 65_536,
                "max_steps": 50_000,
                "total_tokens": 3_276_800_000,
            },
            "model_metadata": cfg.metadata(),
            "tokenizer_audit": tok_audit,
            "preflight": preflight,
            "release_gates": gate_report["release_gates"],
            "gate_evidence": gate_report["evidence"],
            "hf_dataset_telemetry": hf_ds_telemetry,
            "release_gate_names": RELEASE_GATES,
            "epistemic_separation": {
                "document_retrieval_is_training": False,
                "memory_storage_is_weight_modification": False,
                "neural_learning_requires_verified_checkpoint_delta": True,
            },
        }

    @router.get("/benchmarks")
    def platform_benchmarks():
        report_path = os.path.join(repo_root, "docs", "BENCHMARK_REPORT.json")
        if not os.path.isfile(report_path):
            return {
                "status": "NO DATA AVAILABLE",
                "report": None,
                "note": "No verified benchmark report file found at docs/BENCHMARK_REPORT.json.",
            }
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {
                "status": "AVAILABLE",
                "source": "docs/BENCHMARK_REPORT.json",
                "report": data,
            }
        except Exception as exc:
            return {"status": "ERROR", "report": None, "note": str(exc)}

    _hf_status_cache: Dict[str, Any] = {"ts": 0.0, "data": None}
    _HF_REPOS = (
        ("GNNM-Tiny-01-GK-v1.0-20M", "Hoedhud/GNNM_tiny_01", "984K"),
        ("BumbleCore-12M-GK-v1.1", "Hoedhud/GNNM_bumblecore_12m", "11.24M"),
        ("GNNM-BumbleCore-300M", "Hoedhud/GNNM_bumblecore_300m", "303.35M"),
    )
    _DEFAULT_HF_SPACE_URL = "https://hoedhud-gajahmada-bumblecore-12m-gateway.hf.space"

    @router.get("/bumblecore/hf-status")
    def platform_bumblecore_hf_status(refresh: bool = Query(default=False)):
        """Live Hugging Face Hub & Remote BumbleCore Gateway monitoring telemetry (30s TTL cache)."""
        now = time.time()
        if (not refresh) and _hf_status_cache["data"] is not None and (now - _hf_status_cache["ts"]) < 30.0:
            cached = dict(_hf_status_cache["data"])
            cached["cached"] = True
            return cached

        raw_gw_url = os.environ.get("GAJAHMADA_INFERENCE_URL", "").strip() or _DEFAULT_HF_SPACE_URL
        parsed_gw = urlparse(raw_gw_url)
        safe_gw_origin = f"{parsed_gw.scheme}://{parsed_gw.netloc}" if parsed_gw.scheme in ("http", "https") and parsed_gw.netloc else _DEFAULT_HF_SPACE_URL
        gw_health_url = safe_gw_origin.rstrip("/") + "/health"

        gateway_status: Dict[str, Any] = {
            "connected": False,
            "load_status": "OFFLINE",
            "gateway_origin": safe_gw_origin,
            "space_url": "https://huggingface.co/spaces/Hoedhud/gajahmada-bumblecore-12m-gateway",
            "ping_ms": None,
            "model_id": None,
            "exact_parameters": None,
            "vocab_size": None,
            "context_length": None,
            "device": None,
            "checkpoint_sha256": None,
            "uptime_sec": None,
            "requests_served": 0,
            "tokens_generated_total": 0,
            "avg_latency_ms": 0.0,
            "error": None,
        }

        hf_models: List[Dict[str, Any]] = []
        headers = {"User-Agent": "GajahMada-Dashboard-Monitor/1.1"}
        hf_token = os.environ.get("HF_TOKEN", "").strip()
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"

        with httpx.Client(timeout=4.5, follow_redirects=True) as client:
            t0 = time.perf_counter()
            try:
                resp = client.get(gw_health_url, headers={"User-Agent": headers["User-Agent"]})
                ping_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                gateway_status["ping_ms"] = ping_ms
                if resp.status_code == 200:
                    payload = resp.json()
                    m_info = payload.get("model") or {}
                    gateway_status.update({
                        "connected": bool(payload.get("model_loaded") and payload.get("load_status") == "LOADED"),
                        "load_status": str(payload.get("load_status") or "UNKNOWN"),
                        "model_id": m_info.get("id"),
                        "exact_parameters": m_info.get("exact_parameters"),
                        "vocab_size": m_info.get("vocab_size"),
                        "context_length": m_info.get("context_length"),
                        "device": m_info.get("device"),
                        "checkpoint_sha256": m_info.get("checkpoint_sha256"),
                        "uptime_sec": payload.get("uptime_sec"),
                        "requests_served": int(m_info.get("requests_served") or 0),
                        "tokens_generated_total": int(m_info.get("tokens_generated_total") or 0),
                        "avg_latency_ms": float(m_info.get("avg_latency_ms") or 0.0),
                    })
                else:
                    gateway_status["load_status"] = f"HTTP_{resp.status_code}"
                    gateway_status["error"] = f"Gateway returned HTTP {resp.status_code}"
            except Exception as exc:
                gateway_status["error"] = f"{type(exc).__name__}"

            for display_name, repo_id, param_label in _HF_REPOS:
                entry: Dict[str, Any] = {
                    "display_name": display_name,
                    "repo_id": repo_id,
                    "params": param_label,
                    "url": f"https://huggingface.co/{repo_id}",
                    "online": False,
                    "downloads": 0,
                    "likes": 0,
                    "last_modified": None,
                    "license": None,
                    "sha": None,
                    "library_name": None,
                }
                try:
                    r_hf = client.get(f"https://huggingface.co/api/models/{repo_id}", headers=headers)
                    if r_hf.status_code == 200:
                        j = r_hf.json()
                        card = j.get("cardData") or {}
                        entry.update({
                            "online": True,
                            "downloads": int(j.get("downloads") or 0),
                            "likes": int(j.get("likes") or 0),
                            "last_modified": j.get("lastModified"),
                            "license": card.get("license") or next((t.split(":", 1)[1] for t in (j.get("tags") or []) if isinstance(t, str) and t.startswith("license:")), "apache-2.0"),
                            "sha": str(j.get("sha") or "")[:12] or None,
                            "library_name": j.get("library_name") or card.get("library_name"),
                        })
                except Exception:
                    pass
                hf_models.append(entry)

        result = {
            "status": "ok",
            "checked_at_unix": round(now, 1),
            "cached": False,
            "gateway": gateway_status,
            "huggingface_models": hf_models,
        }
        _hf_status_cache["ts"] = now
        _hf_status_cache["data"] = result
        return result

    return router
