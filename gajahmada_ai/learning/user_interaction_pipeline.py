"""
User-Interaction Learning Pipeline (`gajahmada_ai/learning/user_interaction_pipeline.py`).

Bridges U-UAAE's quarantine-gated `ArbitrationFeedbackStore` to clean, PII-scrubbed,
versioned SFT & DPO JSONL datasets for offline BumbleCore fine-tuning, plus
knowledge-gap discovery from `ABSTAIN` queries.

SECURITY & GOVERNANCE GUARANTEES:
- NEVER auto-trains on raw user input.
- NEVER promotes unverified or unapproved interactions into training datasets.
- Scrubs PII (emails, phone numbers, Indonesian NIK, API keys, Bearer tokens) prior to export.
- Produces SHA-256 dataset checksums and full provenance manifests.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional

from gajahmada_ai.arbitration.feedback import ArbitrationFeedbackStore


_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+62|62|08)\d{8,13}(?!\d)")
_NIK_RE = re.compile(r"(?<!\d)\d{16}(?!\d)")
_SECRET_RE = re.compile(
    r"\b(?:gm_(?:live|test)_[A-Za-z0-9_\-]{12,}|sk-[A-Za-z0-9_\-]{16,}|Bearer\s+[A-Za-z0-9._\-]{16,})\b"
)


def scrub_pii(text: str) -> str:
    """Redact common PII and credential patterns before exporting training datasets."""
    out = str(text or "")
    out = _SECRET_RE.sub("[REDACTED_SECRET]", out)
    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    out = _PHONE_RE.sub("[REDACTED_PHONE]", out)
    out = _NIK_RE.sub("[REDACTED_ID]", out)
    return out.strip()


class UserInteractionLearningPipeline:
    """Quarantine-gated learning pipeline turning approved interactions into BumbleCore SFT/DPO datasets."""

    def __init__(self, feedback_store: ArbitrationFeedbackStore):
        self.feedback_store = feedback_store

    def list_interactions(
        self,
        *,
        review_status: Optional[str] = None,
        limit: int = 100,
    ) -> Dict[str, Any]:
        return {
            "summary": self.feedback_store.summary(),
            "items": self.feedback_store.list_feedback(review_status=review_status, limit=limit),
        }

    def submit_user_statement(
        self,
        statement: str,
        *,
        topic: str = "",
        expected_answer: str = "",
        source_ref: str = "",
        verification_status: str = "UNVERIFIED",
    ) -> Dict[str, Any]:
        fid = self.feedback_store.record_user_statement(
            scrub_pii(statement),
            topic=scrub_pii(topic) if topic else "",
            expected_answer=scrub_pii(expected_answer) if expected_answer else "",
            source_ref=source_ref,
            verification_status=verification_status,
        )
        return {
            "feedback_id": fid,
            "review_status": "QUARANTINED",
            "training_eligible": False,
            "note": "Statement disimpan di karantina. Perlu verifikasi & persetujuan admin sebelum masuk dataset training.",
        }

    def approve_interaction(
        self,
        feedback_id: str,
        *,
        reviewer_id: str,
        dataset_version: str = "bumblecore-sft-v1",
    ) -> Dict[str, Any]:
        ok = self.feedback_store.approve_for_training(
            feedback_id,
            reviewer_id=reviewer_id,
            dataset_version=dataset_version,
        )
        return {
            "feedback_id": feedback_id,
            "approved": ok,
            "reviewer_id": reviewer_id,
            "dataset_version": dataset_version,
            "reason": None if ok else "not_found_or_unverified",
        }

    def reject_interaction(
        self,
        feedback_id: str,
        *,
        reviewer_id: str,
        reason: str = "",
    ) -> Dict[str, Any]:
        ok = self.feedback_store.reject_for_training(
            feedback_id,
            reviewer_id=reviewer_id,
            reason=reason,
        )
        return {
            "feedback_id": feedback_id,
            "rejected": ok,
            "reviewer_id": reviewer_id,
            "reason": reason,
        }

    def knowledge_gap_report(self, *, limit: int = 100) -> Dict[str, Any]:
        gaps = self.feedback_store.list_knowledge_gaps(limit=limit)
        return {
            "generated_at": round(time.time(), 3),
            "summary": self.feedback_store.summary(),
            "knowledge_gaps": gaps,
        }

    def export_sft_dataset(
        self,
        *,
        output_dir: Optional[str] = None,
        limit: int = 500,
        include_polite_format: bool = False,
    ) -> Dict[str, Any]:
        """Export ONLY operator-approved, verified interactions into BumbleCore SFT JSONL format."""
        raw_items = self.feedback_store.export_approved_training_examples(limit=limit)
        seen = set()
        items: List[Dict[str, Any]] = []
        skipped: List[Dict[str, str]] = []

        for row in raw_items:
            prompt = scrub_pii(row.get("prompt", ""))
            completion = scrub_pii(row.get("completion", ""))
            fid = str(row.get("feedback_id", ""))
            if not prompt or not completion:
                skipped.append({"feedback_id": fid, "reason": "empty_prompt_or_completion"})
                continue
            if include_polite_format:
                from gajahmada_ai.conversation.composer import format_polite_response

                completion = format_polite_response(prompt, completion, language="id")
            dedup = hashlib.sha256(f"{prompt.lower()}|{completion.lower()}".encode("utf-8")).hexdigest()
            if dedup in seen:
                skipped.append({"feedback_id": fid, "reason": "duplicate"})
                continue
            seen.add(dedup)
            items.append(
                {
                    "instruction": prompt,
                    "response": completion,
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": completion},
                    ],
                    "feedback_id": fid,
                    "request_id": row.get("request_id"),
                    "verification_status": row.get("verification_status"),
                    "evidence_hashes": row.get("evidence_hashes", []),
                    "reviewed_by": row.get("reviewed_by"),
                    "dataset_version": row.get("dataset_version"),
                }
            )

        manifest = self._write_manifest(
            dataset_id=f"bumblecore-sft-{uuid.uuid4().hex[:10]}",
            mode="sft",
            items=items,
            skipped_count=len(skipped),
            output_dir=output_dir,
        )
        return {"manifest": manifest, "items": items, "skipped": skipped}

    def export_dpo_dataset(
        self,
        *,
        output_dir: Optional[str] = None,
        limit: int = 500,
    ) -> Dict[str, Any]:
        """Export operator-approved (prompt, chosen, rejected) DPO preference pairs."""
        raw_pairs = self.feedback_store.export_approved_dpo_pairs(limit=limit)
        seen = set()
        items: List[Dict[str, Any]] = []
        skipped: List[Dict[str, str]] = []

        for row in raw_pairs:
            prompt = scrub_pii(row.get("prompt", ""))
            chosen = scrub_pii(row.get("chosen", ""))
            rejected = scrub_pii(row.get("rejected", ""))
            fid = str(row.get("feedback_id", ""))
            if not prompt or not chosen or not rejected or chosen == rejected:
                skipped.append({"feedback_id": fid, "reason": "invalid_dpo_pair"})
                continue
            dedup = hashlib.sha256(f"{prompt.lower()}|{chosen.lower()}|{rejected.lower()}".encode("utf-8")).hexdigest()
            if dedup in seen:
                skipped.append({"feedback_id": fid, "reason": "duplicate"})
                continue
            seen.add(dedup)
            items.append(
                {
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "feedback_id": fid,
                    "request_id": row.get("request_id"),
                    "verification_status": row.get("verification_status"),
                    "evidence_hashes": row.get("evidence_hashes", []),
                    "reviewed_by": row.get("reviewed_by"),
                    "dataset_version": row.get("dataset_version"),
                }
            )

        manifest = self._write_manifest(
            dataset_id=f"bumblecore-dpo-{uuid.uuid4().hex[:10]}",
            mode="dpo",
            items=items,
            skipped_count=len(skipped),
            output_dir=output_dir,
        )
        return {"manifest": manifest, "items": items, "skipped": skipped}

    @staticmethod
    def _write_manifest(
        *,
        dataset_id: str,
        mode: str,
        items: List[Dict[str, Any]],
        skipped_count: int,
        output_dir: Optional[str],
    ) -> Dict[str, Any]:
        serialized = "\n".join(json.dumps(it, sort_keys=True, ensure_ascii=False) for it in items)
        checksum = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        manifest: Dict[str, Any] = {
            "dataset_id": dataset_id,
            "mode": mode,
            "created_at": round(time.time(), 3),
            "item_count": len(items),
            "skipped_count": skipped_count,
            "sha256": checksum,
            "jsonl_path": None,
            "manifest_path": None,
        }
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            jsonl_path = os.path.join(output_dir, f"{dataset_id}.jsonl")
            manifest_path = os.path.join(output_dir, f"{dataset_id}.manifest.json")
            with open(jsonl_path, "w", encoding="utf-8") as f:
                f.write(serialized + ("\n" if serialized else ""))
            manifest["jsonl_path"] = jsonl_path
            manifest["manifest_path"] = manifest_path
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2, ensure_ascii=False)
        return manifest
