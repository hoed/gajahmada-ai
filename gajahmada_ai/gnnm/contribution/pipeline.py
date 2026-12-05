"""
Federated Contribution Protocol — Verification & HF Push Pipeline (`gajahmada_ai/gnnm/contribution/pipeline.py`).

Executes asynchronously after a contributor uploads their checkpoint:
  1. Transition queue record PENDING -> VALIDATING
  2. Run all 6 gates in `ContributionVerifier.verify_all()`
  3. On failure -> REJECTED with detailed `rejection_reason`
  4. On success -> ACCEPTED -> append Training Provenance to README.md -> push to HF via
     programmatic export helpers (same core used by `scripts/release_bumblecore_300m_hf.py`)
  5. Record tamper-evident Ed25519-signed event in `AIBlockchain` ledger
  6. Update status -> PUSHED_TO_HF with commit SHA
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import importlib
import json
import logging
import os
import re
import shutil
from typing import Any, Callable, Dict, Optional

from gajahmada_ai.blockchain.chain import AIBlockchain, LedgerEventType
from gajahmada_ai.gnnm.bumblecore.export import prepare_hf_upload
from gajahmada_ai.gnnm.config import GNNMConfig
from gajahmada_ai.gnnm.contribution.config import ContributionConfig, DEFAULT_REPO_ID
from gajahmada_ai.gnnm.contribution.storage import ContributionStatus, ContributionStorage
from gajahmada_ai.gnnm.contribution.verifier import ContributionVerifier
from gajahmada_ai.security.crypto import NodeIdentity

logger = logging.getLogger(__name__)


def _append_provenance_to_readme(
    readme_text: str,
    *,
    global_step: int,
    val_loss: float,
    tokens_processed: int,
    contributor_username: str,
    sha256: str,
    timestamp_utc: str,
) -> str:
    entry = (
        f"- `{timestamp_utc}` | Contributor: `@{contributor_username}` | "
        f"Global step: `{global_step:,}` | Validation loss: `{val_loss:.5f}` | "
        f"Tokens processed: `{tokens_processed:,}` | SHA-256: `{sha256[:16]}...`"
    )
    if "## Training Provenance" in readme_text:
        return readme_text.rstrip() + "\n" + entry + "\n"
    if "- **Training Provenance:**" in readme_text:
        return re.sub(
            r"(- \*\*Training Provenance:\*\*[^\n]*)",
            r"\1\n\n## Training Provenance\n" + entry,
            readme_text,
            count=1,
        )
    return readme_text.rstrip() + "\n\n## Training Provenance\n" + entry + "\n"


def _default_hf_push(
    *,
    checkpoint_dir: str,
    repo_id: str,
    record: Dict[str, Any],
    hf_token: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Push verified `model.safetensors` and updated `README.md` to Hugging Face Hub
    programmatically using the same export/upload contract as `scripts/release_bumblecore_300m_hf.py`.
    """
    token = (hf_token or os.environ.get("HF_TOKEN", "")).strip()
    if not token:
        raise RuntimeError("HF_TOKEN is required to push accepted contribution to Hugging Face.")

    hf_hub = importlib.import_module("huggingface_hub")
    api = hf_hub.HfApi(token=token)

    export_dir = os.path.join(checkpoint_dir, "_hf_bundle")
    os.makedirs(export_dir, exist_ok=True)
    shutil.copy2(os.path.join(checkpoint_dir, "model.safetensors"), os.path.join(export_dir, "model.safetensors"))

    for aux in ("config.json", "tokenizer.json", "generation_config.json", "LICENSE"):
        src_aux = os.path.join(checkpoint_dir, aux)
        if os.path.isfile(src_aux):
            shutil.copy2(src_aux, os.path.join(export_dir, aux))

    readme_text = ""
    try:
        existing_readme = hf_hub.hf_hub_download(repo_id=repo_id, filename="README.md", token=token)
        with open(existing_readme, "r", encoding="utf-8") as f:
            readme_text = f.read()
    except Exception:
        cfg_path = os.path.join(export_dir, "config.json")
        if os.path.isfile(cfg_path):
            from gajahmada_ai.gnnm.bumblecore.export import generate_hf_model_card

            cfg = GNNMConfig.load(cfg_path)
            readme_text = generate_hf_model_card(cfg, repo_id=repo_id)

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    updated_readme = _append_provenance_to_readme(
        readme_text,
        global_step=int(record["global_step"]),
        val_loss=float(record["val_loss"]),
        tokens_processed=int(record["tokens_processed"]),
        contributor_username=str(record["hf_username"]),
        sha256=str(record["sha256"]),
        timestamp_utc=ts_utc,
    )
    with open(os.path.join(export_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(updated_readme)

    # Validate via prepare_hf_upload safety scan when bundle metadata is present
    if os.path.isfile(os.path.join(export_dir, "config.json")) and os.path.isfile(os.path.join(export_dir, "tokenizer.json")):
        prepare_hf_upload(
            export_dir=export_dir,
            repo_id=repo_id,
            private=False,
            dry_run=True,
            confirm_upload=False,
            allow_untrained=True,
        )

    commit_info = api.upload_folder(
        folder_path=export_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message=(
            f"Federated contribution by @{record['hf_username']} "
            f"(step={record['global_step']}, val_loss={record['val_loss']:.5f})"
        ),
    )
    commit_sha = str(getattr(commit_info, "oid", "") or getattr(commit_info, "commit_url", "") or "pushed")
    if "/" in commit_sha:
        commit_sha = commit_sha.rstrip("/").split("/")[-1]
    return {"status": "PUSHED", "commit_sha": commit_sha, "repo_id": repo_id}


def _record_blockchain_event(
    record: Dict[str, Any],
    commit_sha: str,
    ledger: Optional[AIBlockchain] = None,
    identity: Optional[NodeIdentity] = None,
) -> Optional[str]:
    try:
        chain = ledger or AIBlockchain(storage_path="./data/ai_blockchain.json")
        ident = identity or NodeIdentity(key_path=None)
        blk = chain.record_event(
            LedgerEventType.MODEL_VERSION_CHANGED,
            content_reference=f"contrib:{record['contribution_id']}",
            identity=ident,
            metadata={
                "contribution_id": record["contribution_id"],
                "hf_username": record["hf_username"],
                "global_step": record["global_step"],
                "val_loss": record["val_loss"],
                "tokens_processed": record["tokens_processed"],
                "sha256": record["sha256"],
                "hf_commit_sha": commit_sha,
            },
        )
        return blk.hash
    except Exception as exc:
        logger.warning("contribution.pipeline blockchain ledger warning: %s", exc)
        return None


async def run_contribution_pipeline(
    contribution_id: str,
    *,
    storage: Optional[ContributionStorage] = None,
    verifier: Optional[ContributionVerifier] = None,
    config: Optional[ContributionConfig] = None,
    hf_uploader: Optional[Callable[..., Dict[str, Any]]] = None,
    hf_token: Optional[str] = None,
    ledger: Optional[AIBlockchain] = None,
    identity: Optional[NodeIdentity] = None,
) -> Dict[str, Any]:
    """
    Validate a staged contributor checkpoint and push it to Hugging Face if all 6 gates pass.
    """
    cfg = config or ContributionConfig.from_env()
    st = storage or ContributionStorage(cfg.db_path)
    vf = verifier or ContributionVerifier(storage=st, config=cfg)

    rec = st.get(contribution_id)
    if rec is None:
        return {"contribution_id": contribution_id, "status": "NOT_FOUND"}

    if not st.update_status(contribution_id, ContributionStatus.VALIDATING):
        return {"contribution_id": contribution_id, "status": rec.get("status")}

    dup = st.find_duplicate_sha(rec["sha256"], exclude_id=contribution_id)
    if dup is not None:
        reason = f"Duplicate checkpoint SHA-256 already submitted by '{dup['contribution_id']}'."
        st.update_status(contribution_id, ContributionStatus.REJECTED, rejection_reason=reason)
        return {"contribution_id": contribution_id, "status": ContributionStatus.REJECTED.value, "rejection_reason": reason}

    checkpoint_dir = rec.get("upload_path")
    v_res = await asyncio.to_thread(vf.verify_all, contribution_id, checkpoint_dir=checkpoint_dir)
    if not v_res.passed:
        st.update_status(
            contribution_id,
            ContributionStatus.REJECTED,
            rejection_reason=v_res.rejection_reason or "Verification gates failed.",
            gate_report=v_res.to_dict(),
        )
        logger.info("contribution.rejected id=%s reason=%s", contribution_id, v_res.rejection_reason)
        return {
            "contribution_id": contribution_id,
            "status": ContributionStatus.REJECTED.value,
            "rejection_reason": v_res.rejection_reason,
            "gates": v_res.gates,
        }

    st.update_status(contribution_id, ContributionStatus.ACCEPTED, gate_report=v_res.to_dict())

    try:
        uploader = hf_uploader or _default_hf_push
        push_res = await asyncio.to_thread(
            uploader,
            checkpoint_dir=checkpoint_dir,
            repo_id=cfg.repo_id or DEFAULT_REPO_ID,
            record=rec,
            hf_token=hf_token,
        )
        commit_sha = str(push_res.get("commit_sha") or "pushed")
    except Exception as exc:
        reason = f"Hugging Face push failed: {exc}"
        st.update_status(contribution_id, ContributionStatus.REJECTED, rejection_reason=reason)
        logger.error("contribution.push_failed id=%s err=%s", contribution_id, exc)
        return {"contribution_id": contribution_id, "status": ContributionStatus.REJECTED.value, "rejection_reason": reason}

    block_hash = _record_blockchain_event(rec, commit_sha, ledger=ledger, identity=identity)
    st.update_status(
        contribution_id,
        ContributionStatus.PUSHED_TO_HF,
        hf_push_commit_sha=commit_sha,
        notes=f"ledger_block={block_hash}" if block_hash else None,
    )
    return {
        "contribution_id": contribution_id,
        "status": ContributionStatus.PUSHED_TO_HF.value,
        "hf_push_commit_sha": commit_sha,
        "ledger_block_hash": block_hash,
    }
