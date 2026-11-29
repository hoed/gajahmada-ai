"""
GajahMada GNNM — Hugging Face Dataset Discovery & Inspection (`dataset_discovery.py`, Release 2.6).

Supports:
- Keyword, language, and 5-category discovery (`INDONESIAN_LANGUAGE`, `MULTILINGUAL`,
  `REASONING`, `PROGRAMMING`, `KNOWLEDGE`).
- Full Dataset Card, raw license, split availability, column/feature schema, row-count,
  byte-size, and immutable revision/version-change inspection.
- Epistemic honesty: discovered datasets ALWAYS start at `status="DISCOVERED"` and are
  NEVER assumed licensed, clean, or approved until validated in governance stages.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import re
from typing import Any, Dict, List, Optional

from gajahmada_ai.gnnm.data.huggingface.hub_client import HuggingFaceHubClient


class DatasetCategory(str, Enum):
    INDONESIAN_LANGUAGE = "indonesian_language"
    MULTILINGUAL = "multilingual"
    REASONING = "reasoning"
    PROGRAMMING = "programming"
    KNOWLEDGE = "knowledge"


CATEGORY_PROFILES: Dict[DatasetCategory, Dict[str, Any]] = {
    DatasetCategory.INDONESIAN_LANGUAGE: {
        "label": "Indonesian Language",
        "default_languages": ["id"],
        "keywords": ["indonesian", "bahasa indonesia", "nusantara", "indo"],
        "hf_tags": ["language:id"],
        "subdomains": ["prose", "conversation", "articles", "general_knowledge", "formal_informal"],
    },
    DatasetCategory.MULTILINGUAL: {
        "label": "Multilingual & Nusantara Regional",
        "default_languages": ["en", "ms", "jv", "su"],
        "keywords": ["multilingual", "english", "malay", "javanese", "sundanese"],
        "hf_tags": ["multilinguality:multilingual"],
        "subdomains": ["en", "ms", "jv", "su", "regional"],
    },
    DatasetCategory.REASONING: {
        "label": "Reasoning & Mathematics",
        "default_languages": ["id", "en"],
        "keywords": ["reasoning", "math", "logic", "problem solving", "instruction"],
        "hf_tags": ["task_categories:question-answering"],
        "subdomains": ["logical_reasoning", "mathematics", "problem_solving", "instruction_following"],
    },
    DatasetCategory.PROGRAMMING: {
        "label": "Programming & Code",
        "default_languages": ["en", "id"],
        "keywords": ["code", "python", "javascript", "typescript", "cpp", "sql"],
        "hf_tags": ["task_categories:text-generation"],
        "subdomains": ["python", "javascript", "typescript", "c_cpp", "sql", "general_programming"],
    },
    DatasetCategory.KNOWLEDGE: {
        "label": "Knowledge & Science",
        "default_languages": ["id", "en"],
        "keywords": ["wikipedia", "encyclopedia", "science", "history", "geography", "education"],
        "hf_tags": [],
        "subdomains": ["science", "history", "geography", "education", "technology", "factual_knowledge"],
    },
}


def _extract_tags_prefix(tags: List[str], prefix: str) -> List[str]:
    out: List[str] = []
    plen = len(prefix)
    for t in tags or []:
        if isinstance(t, str) and t.lower().startswith(prefix.lower()):
            val = t[plen:].strip()
            if val and val not in out:
                out.append(val)
    return out


def _parse_card_frontmatter_license(card_text: Optional[str]) -> Optional[str]:
    if not card_text:
        return None
    m = re.match(r"^---\s*\n(.*?)\n---", card_text, flags=re.DOTALL)
    if not m:
        return None
    lic = re.search(r"^\s*license\s*:\s*([^\n#]+)", m.group(1), flags=re.MULTILINE)
    if not lic:
        return None
    val = lic.group(1).strip().strip("'\"")
    return val if val and val.lower() not in ("[]", "none", "null") else None


class HuggingFaceDatasetDiscovery:
    """Search and inspect public Hugging Face datasets without assuming quality or license permission."""

    def __init__(self, hub_client: Optional[HuggingFaceHubClient] = None):
        self.client = hub_client or HuggingFaceHubClient()

    @staticmethod
    def resolve_category(category: Optional[str | DatasetCategory]) -> Optional[DatasetCategory]:
        if category is None:
            return None
        if isinstance(category, DatasetCategory):
            return category
        norm = str(category).strip().lower()
        for member in DatasetCategory:
            if norm in (member.value, member.name.lower()):
                return member
        raise ValueError(
            f"Unsupported dataset category '{category}'. Supported: {[c.value for c in DatasetCategory]}"
        )

    def search(
        self,
        keyword: Optional[str] = None,
        language: Optional[str] = None,
        category: Optional[str | DatasetCategory] = None,
        limit: int = 20,
    ) -> Dict[str, Any]:
        """Search HF Hub datasets by keyword, language, and/or GNNM training category."""
        cat = self.resolve_category(category)
        tags: List[str] = []
        effective_query = (keyword or "").strip()

        if cat is not None:
            prof = CATEGORY_PROFILES[cat]
            tags.extend(prof.get("hf_tags", []))
            if not effective_query and not language:
                effective_query = prof["keywords"][0]

        raw_items = self.client.search_datasets(
            search=effective_query or None,
            language=language,
            tags=tags or None,
            limit=limit,
        )

        results: List[Dict[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            item_tags = item.get("tags") if isinstance(item.get("tags"), list) else []
            card_data = item.get("cardData") if isinstance(item.get("cardData"), dict) else {}
            licenses = _extract_tags_prefix(item_tags, "license:")
            card_lic = card_data.get("license")
            if isinstance(card_lic, str) and card_lic not in licenses:
                licenses.append(card_lic)
            elif isinstance(card_lic, list):
                for cl in card_lic:
                    if isinstance(cl, str) and cl not in licenses:
                        licenses.append(cl)
            languages = _extract_tags_prefix(item_tags, "language:")

            results.append({
                "repository": item["id"],
                "revision": item.get("sha"),
                "category": cat.value if cat else self.infer_category(item["id"], item_tags, item.get("description", "")).value,
                "status": "DISCOVERED",
                "languages": languages,
                "raw_licenses": licenses,
                "license_declared": len(licenses) > 0,
                "requires_license_review": True,
                "gated": bool(item.get("gated", False)),
                "private": bool(item.get("private", False)),
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
                "last_modified": item.get("lastModified"),
            })

        return {
            "query": {
                "keyword": keyword,
                "language": language,
                "category": cat.value if cat else None,
                "limit": limit,
            },
            "count": len(results),
            "datasets": results,
            "inspected_at": datetime.now(timezone.utc).isoformat(),
        }

    @staticmethod
    def infer_category(repo_id: str, tags: List[str], description: str = "") -> DatasetCategory:
        blob = f"{repo_id} {' '.join(tags or [])} {description or ''}".lower()
        langs = set(_extract_tags_prefix(tags or [], "language:"))
        if "id" in langs and len(langs) == 1:
            return DatasetCategory.INDONESIAN_LANGUAGE
        if any(k in blob for k in ("code", "python", "javascript", "typescript", "sql", "cpp")):
            return DatasetCategory.PROGRAMMING
        if any(k in blob for k in ("math", "gsm8k", "reasoning", "logic", "arc", "mmlu")):
            return DatasetCategory.REASONING
        if langs & {"ms", "jv", "su"} or len(langs) > 1 or "multilingual" in blob:
            return DatasetCategory.MULTILINGUAL
        if "id" in langs or "indo" in blob or "nusantara" in blob:
            return DatasetCategory.INDONESIAN_LANGUAGE
        return DatasetCategory.KNOWLEDGE

    def inspect_dataset(
        self,
        repo_id: str,
        revision: Optional[str] = None,
        previous_revision: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Perform deep non-destructive inspection of a Hugging Face dataset:
        - Immutable commit SHA & version-change detection (`previous_revision`)
        - Dataset Card presence & frontmatter license extraction
        - File inventory (`siblings`), formats, and total byte size
        - Configurations, available splits, column names/types, and row counts
        """
        info = self.client.get_dataset_info(repo_id, revision=revision)
        rev_sha = info.get("sha") or revision or "main"
        card_text = self.client.get_dataset_card(repo_id, revision=rev_sha)
        viewer = self.client.get_dataset_splits_and_info(repo_id)

        tags = info.get("tags") if isinstance(info.get("tags"), list) else []
        card_data = info.get("cardData") if isinstance(info.get("cardData"), dict) else {}

        # Gather all declared licenses without guessing
        licenses: List[str] = _extract_tags_prefix(tags, "license:")
        card_lic = card_data.get("license")
        if isinstance(card_lic, str) and card_lic.strip() and card_lic.strip() not in licenses:
            licenses.append(card_lic.strip())
        elif isinstance(card_lic, list):
            for cl in card_lic:
                if isinstance(cl, str) and cl.strip() and cl.strip() not in licenses:
                    licenses.append(cl.strip())
        fm_lic = _parse_card_frontmatter_license(card_text)
        if fm_lic and fm_lic not in licenses:
            licenses.append(fm_lic)

        languages = _extract_tags_prefix(tags, "language:")

        # File inventory & formats
        siblings = info.get("siblings") if isinstance(info.get("siblings"), list) else []
        files: List[Dict[str, Any]] = []
        formats_seen: set[str] = set()
        total_file_bytes = 0
        has_known_sizes = False
        for sb in siblings:
            if not isinstance(sb, dict) or not sb.get("rfilename"):
                continue
            rfn = str(sb["rfilename"])
            sz = sb.get("size")
            if isinstance(sz, int) and sz >= 0:
                total_file_bytes += sz
                has_known_sizes = True
            ext = rfn.rsplit(".", 1)[-1].lower() if "." in rfn else ""
            if ext in ("parquet", "jsonl", "json", "csv", "txt", "arrow", "gz", "zst"):
                formats_seen.add(ext)
            files.append({"filename": rfn, "size_bytes": sz})

        # Splits, configurations, columns & row counts from viewer metadata
        raw_splits = (viewer.get("splits") or {}).get("splits") or []
        configs: List[str] = sorted({str(s.get("config")) for s in raw_splits if isinstance(s, dict) and s.get("config")})
        splits_available: List[str] = sorted({str(s.get("split")) for s in raw_splits if isinstance(s, dict) and s.get("split")})

        ds_info_root = (viewer.get("info") or {}).get("dataset_info") or {}
        if isinstance(ds_info_root, dict) and "features" in ds_info_root:
            config_infos = {"default": ds_info_root}
        elif isinstance(ds_info_root, dict):
            config_infos = ds_info_root
        else:
            config_infos = {}

        columns_by_config: Dict[str, Dict[str, str]] = {}
        split_row_counts: Dict[str, int] = {}
        estimated_bytes_viewer = 0

        for cfg_name, cinfo in config_infos.items():
            if not isinstance(cinfo, dict):
                continue
            if cfg_name not in configs:
                configs.append(cfg_name)
            feats = cinfo.get("features") if isinstance(cinfo.get("features"), dict) else {}
            columns_by_config[cfg_name] = {
                col: str(spec.get("dtype", spec.get("_type", "complex"))) if isinstance(spec, dict) else str(spec)
                for col, spec in feats.items()
            }
            sp_dict = cinfo.get("splits") if isinstance(cinfo.get("splits"), dict) else {}
            for sp_name, sp_meta in sp_dict.items():
                if sp_name not in splits_available:
                    splits_available.append(sp_name)
                if isinstance(sp_meta, dict):
                    if isinstance(sp_meta.get("num_examples"), int):
                        split_row_counts[f"{cfg_name}:{sp_name}"] = int(sp_meta["num_examples"])
                    if isinstance(sp_meta.get("num_bytes"), int):
                        estimated_bytes_viewer += int(sp_meta["num_bytes"])

        version_changed: Optional[bool] = None
        if previous_revision is not None:
            version_changed = bool(rev_sha != previous_revision)

        cat = self.infer_category(repo_id, tags, str(info.get("description") or ""))

        return {
            "repository": info.get("id") or repo_id,
            "source_url": f"https://huggingface.co/datasets/{info.get('id') or repo_id}",
            "revision": rev_sha,
            "previous_revision": previous_revision,
            "version_changed": version_changed,
            "status": "DISCOVERED",
            "category": cat.value,
            "languages": languages,
            "raw_licenses": licenses,
            "license_declared": len(licenses) > 0,
            "dataset_card": {
                "present": card_text is not None and len(card_text.strip()) > 0,
                "length_chars": len(card_text) if card_text else 0,
                "excerpt": (card_text[:500] if card_text else None),
            },
            "configurations": configs,
            "splits_available": sorted(splits_available),
            "columns_by_config": columns_by_config,
            "split_row_counts": split_row_counts,
            "total_rows_known": sum(split_row_counts.values()) if split_row_counts else None,
            "size_bytes": total_file_bytes if has_known_sizes else (estimated_bytes_viewer or None),
            "formats": sorted(formats_seen),
            "file_count": len(files),
            "files": files[:100],
            "gated": bool(info.get("gated", False)),
            "private": bool(info.get("private", False)),
            "inspected_at": datetime.now(timezone.utc).isoformat(),
        }
