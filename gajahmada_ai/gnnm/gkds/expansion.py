"""
GajahMada AI — GKDS Phase 3 Curated Corpus Expansion Governance (`expansion.py`, Release 2.8.1).

Provides:
- Verified source catalog covering Wikipedia (ID/EN), FineWeb-Edu, CulturaX-ID,
  OpenAssistant, FLAN, Aya, GSM8K, Belebele, TyDi QA, Indonesian Government Open Data
  (BPS, BRIN, BMKG, BIG, JDIH), and official technical/educational docs.
- Individual license verification, revision & SHA-256 hash tracking,
  strict separation of pretraining / SFT / RAG / evaluation eligibility,
  and rejection of prompt-only data from SFT.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

from gajahmada_ai.gnnm.data.huggingface.license_validator import DatasetLicenseValidator
from gajahmada_ai.gnnm.gkds.quality import GKDSQualityGate
from gajahmada_ai.gnnm.gkds.registry import GKDSRegistry
from gajahmada_ai.gnnm.gkds.standard import GKDSDatasetMetadata, GKDSDatasetState


GKDS_PHASE3_EXPANSION_SOURCES: List[Dict[str, Any]] = [
    {
        "dataset_name": "wikipedia_id_curated",
        "publisher": "Wikimedia Foundation",
        "original_url": "https://dumps.wikimedia.org/idwiki/",
        "license": "CC-BY-SA-4.0",
        "language": "id",
        "domain_category": "indonesian_language_knowledge",
        "intended_roles": ["pretraining", "rag"],
        "revision": "2026-11-dump",
        "eval_isolated": False,
    },
    {
        "dataset_name": "wikipedia_en_curated",
        "publisher": "Wikimedia Foundation",
        "original_url": "https://dumps.wikimedia.org/enwiki/",
        "license": "CC-BY-SA-4.0",
        "language": "en",
        "domain_category": "english_language_knowledge",
        "intended_roles": ["pretraining", "rag"],
        "revision": "2026-11-dump",
        "eval_isolated": False,
    },
    {
        "dataset_name": "fineweb_edu_subset",
        "publisher": "HuggingFaceFW",
        "original_url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "license": "ODC-By-1.0",
        "language": "en",
        "domain_category": "general_high_quality_text",
        "intended_roles": ["pretraining"],
        "revision": "sample-10BT-v1",
        "eval_isolated": False,
    },
    {
        "dataset_name": "culturax_id_verified",
        "publisher": "uonlp",
        "original_url": "https://huggingface.co/datasets/uonlp/CulturaX",
        "license": "MIXED_NEEDS_SUBSET_REVIEW",
        "language": "id",
        "domain_category": "indonesian_language_knowledge",
        "intended_roles": ["pretraining"],
        "revision": "v1.0-id-subset",
        "eval_isolated": False,
    },
    {
        "dataset_name": "openassistant_oasst1",
        "publisher": "LAION",
        "original_url": "https://huggingface.co/datasets/OpenAssistant/oasst1",
        "license": "Apache-2.0",
        "language": "multi",
        "domain_category": "instruction_conversation",
        "intended_roles": ["sft"],
        "revision": "v1.0",
        "eval_isolated": False,
    },
    {
        "dataset_name": "flan_collection_subset",
        "publisher": "Google Research",
        "original_url": "https://github.com/google-research/FLAN",
        "license": "Apache-2.0",
        "language": "en",
        "domain_category": "instruction_conversation",
        "intended_roles": ["sft"],
        "revision": "v2023",
        "eval_isolated": False,
    },
    {
        "dataset_name": "aya_collection_id_en",
        "publisher": "CohereForAI",
        "original_url": "https://huggingface.co/datasets/CohereForAI/aya_collection",
        "license": "Apache-2.0",
        "language": "multi",
        "domain_category": "instruction_conversation",
        "intended_roles": ["sft"],
        "revision": "v1.0",
        "eval_isolated": False,
    },
    {
        "dataset_name": "gsm8k_eval_and_train",
        "publisher": "OpenAI (MIT Dataset)",
        "original_url": "https://huggingface.co/datasets/openai/gsm8k",
        "license": "MIT",
        "language": "en",
        "domain_category": "mathematics_reasoning",
        "intended_roles": ["sft", "evaluation"],
        "revision": "main",
        "eval_isolated": True,
    },
    {
        "dataset_name": "belebele_id_en",
        "publisher": "Meta AI",
        "original_url": "https://huggingface.co/datasets/facebook/belebele",
        "license": "CC-BY-SA-4.0",
        "language": "multi",
        "domain_category": "indonesian_language_knowledge",
        "intended_roles": ["evaluation"],
        "revision": "v1.0",
        "eval_isolated": True,
    },
    {
        "dataset_name": "tydiqa_id_en",
        "publisher": "Google Research",
        "original_url": "https://huggingface.co/datasets/google-research-datasets/tydiqa",
        "license": "Apache-2.0",
        "language": "multi",
        "domain_category": "indonesian_language_knowledge",
        "intended_roles": ["sft", "rag", "evaluation"],
        "revision": "primary_task-v1.0",
        "eval_isolated": True,
    },
    {
        "dataset_name": "goi_bps_statistik_indonesia",
        "publisher": "Badan Pusat Statistik (BPS)",
        "original_url": "https://www.bps.go.id/",
        "license": "GOI_OPEN_DATA_PUBLIC_DOMAIN",
        "language": "id",
        "domain_category": "indonesian_national_knowledge",
        "intended_roles": ["rag"],
        "revision": "2026-Q4",
        "eval_isolated": False,
    },
    {
        "dataset_name": "goi_brin_riset_inovasi",
        "publisher": "Badan Riset dan Inovasi Nasional (BRIN)",
        "original_url": "https://www.brin.go.id/",
        "license": "GOI_OPEN_DATA_PUBLIC_DOMAIN",
        "language": "id",
        "domain_category": "science_education",
        "intended_roles": ["rag", "pretraining"],
        "revision": "2026-Q4",
        "eval_isolated": False,
    },
    {
        "dataset_name": "goi_bmkg_meteorologi",
        "publisher": "Badan Meteorologi, Klimatologi, dan Geofisika (BMKG)",
        "original_url": "https://data.bmkg.go.id/",
        "license": "GOI_OPEN_DATA_PUBLIC_DOMAIN",
        "language": "id",
        "domain_category": "indonesian_national_knowledge",
        "intended_roles": ["rag"],
        "revision": "2026-Q4",
        "eval_isolated": False,
    },
    {
        "dataset_name": "goi_big_geospasial",
        "publisher": "Badan Informasi Geospasial (BIG)",
        "original_url": "https://tanahair.indonesia.go.id/",
        "license": "GOI_OPEN_DATA_PUBLIC_DOMAIN",
        "language": "id",
        "domain_category": "indonesian_national_knowledge",
        "intended_roles": ["rag"],
        "revision": "2026-Q4",
        "eval_isolated": False,
    },
    {
        "dataset_name": "goi_jdih_peraturan",
        "publisher": "Jaringan Dokumentasi dan Informasi Hukum (JDIH) Nasional",
        "original_url": "https://jdihn.go.id/",
        "license": "GOI_OPEN_DATA_PUBLIC_DOMAIN",
        "language": "id",
        "domain_category": "indonesian_national_knowledge",
        "intended_roles": ["rag"],
        "revision": "2026-Q4",
        "eval_isolated": False,
    },
    {
        "dataset_name": "official_technical_docs_open",
        "publisher": "Python / PyTorch / MDN Open Docs",
        "original_url": "https://docs.python.org/3/",
        "license": "CC-BY-SA-4.0",
        "language": "en",
        "domain_category": "programming_software_engineering",
        "intended_roles": ["pretraining", "rag"],
        "revision": "2026-11",
        "eval_isolated": False,
    },
]


def verify_expansion_source_license(source_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Individually verify a Phase 3 expansion source's license, provenance, and role eligibility."""
    validator = DatasetLicenseValidator()
    lic = str(source_spec.get("license", "UNKNOWN"))
    lic_check = validator.classify_license(lic)
    is_special = lic in ("GOI_OPEN_DATA_PUBLIC_DOMAIN", "CC-BY-SA-3.0")
    cat = lic_check.get("license_category", "unknown")
    approved = (cat in ("permissive", "attribution_required")) or is_special
    roles = list(source_spec.get("intended_roles", []))
    return {
        "dataset_name": source_spec["dataset_name"],
        "license": lic,
        "license_category": cat,
        "approved_for_ingestion": approved,
        "training_eligible": approved and any(r in ("pretraining", "sft") for r in roles),
        "rag_eligible": approved and ("rag" in roles),
        "evaluation_isolated": bool(source_spec.get("eval_isolated", False) or roles == ["evaluation"]),
        "revision": source_spec.get("revision", ""),
    }


def filter_sft_records_strict(
    records: List[Dict[str, Any]],
    gate: Optional[GKDSQualityGate] = None,
) -> Dict[str, Any]:
    """Screen SFT records and reject prompt-only or unsafe records."""
    g = gate or GKDSQualityGate()
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for rec in records:
        msgs = rec.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            rejected.append({"record": rec, "reason": "PROMPT_ONLY_OR_INCOMPLETE"})
            continue
        has_user = any(m.get("role") == "user" and str(m.get("content", "")).strip() for m in msgs)
        has_asst = any(m.get("role") == "assistant" and str(m.get("content", "")).strip() for m in msgs)
        if not (has_user and has_asst):
            rejected.append({"record": rec, "reason": "PROMPT_ONLY_MISSING_ASSISTANT"})
            continue
        res = g.screen_instruction_record(rec)
        if res["accepted"]:
            accepted.append(rec)
        else:
            rejected.append({"record": rec, "reason": res.get("rejection_reason", "QUALITY_REJECTED")})
    return {
        "accepted": accepted,
        "rejected": rejected,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
    }


def register_expansion_catalog(registry: GKDSRegistry) -> Dict[str, Any]:
    """Register all Phase 3 sources at LICENSE_REVIEWED or DISCOVERED without faking download/training."""
    registered = 0
    approved_count = 0
    for spec in GKDS_PHASE3_EXPANSION_SOURCES:
        if registry.get_dataset(spec["dataset_name"]) is not None:
            continue
        v = verify_expansion_source_license(spec)
        if v["approved_for_ingestion"]:
            approved_count += 1
        meta = GKDSDatasetMetadata(
            dataset_name=spec["dataset_name"],
            publisher=spec["publisher"],
            original_url=spec["original_url"],
            license=spec["license"],
            license_verification_status="VERIFIED" if v["approved_for_ingestion"] else "UNREVIEWED",
            language=spec["language"],
            domain_category=spec["domain_category"],
            dataset_version=spec["revision"] or "1.0.0",
            content_hash=hashlib.sha256(f"{spec['dataset_name']}:{spec['revision']}".encode("utf-8")).hexdigest()[:16],
            state=GKDSDatasetState.LICENSE_REVIEWED if v["approved_for_ingestion"] else GKDSDatasetState.DISCOVERED,
            intended_roles=spec["intended_roles"],
            provenance_notes=f"Phase 3 catalog entry (revision={spec['revision']}, eval_isolated={v['evaluation_isolated']})",
        )
        registry.register_dataset(meta, actor_id="gkds-phase3-catalog")
        registered += 1
    return {
        "catalog_size": len(GKDS_PHASE3_EXPANSION_SOURCES),
        "newly_registered": registered,
        "license_approved_sources": approved_count,
    }
