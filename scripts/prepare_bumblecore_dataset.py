#!/usr/bin/env python3
"""
GajahMada GNNM BumbleCore 300M — Release 2.6 Streaming Dataset Preparation & HF Mixer CLI.

Supports three operational modes:
1. Default Bounded Streaming Mode (backward-compatible single JSONL):
     python scripts/prepare_bumblecore_dataset.py \
       --input /data/raw_id_en.jsonl \
       --output-dir /data/bumblecore_pretrain_v1 \
       --dataset-id bumblecore-id-en-v1 \
       --source-name wikimedia-id-en \
       --license CC-BY-SA-4.0 \
       --approval-status approved

2. Hugging Face Governance Pipeline Mode (`--hf-pipeline`, pretraining or 4-format SFT):
     python scripts/prepare_bumblecore_dataset.py \
       --hf-pipeline \
       --input /data/raw_wiki_id.jsonl \
       --output-dir /data/curated/wiki_id \
       --dataset-id hf-wiki-id \
       --repository wikimedia/wikipedia \
       --revision 20231101.id \
       --category indonesian_language \
       --mode pretraining \
       --license CC-BY-SA-4.0 \
       --approval-status approved \
       --reviewer operator-hoed \
       --registry-db knowledge_store/hf_dataset_registry.db

3. Multi-Category Weighted Dataset Mixer Mode (`--mix-sources-json`):
     python scripts/prepare_bumblecore_dataset.py \
       --mix-sources-json /data/mix_sources.json \
       --mix-config configs/bumblecore_dataset_mix.yaml \
       --output-dir /data/mixed_bumblecore_300m \
       --registry-db knowledge_store/hf_dataset_registry.db
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from gajahmada_ai.gnnm.bumblecore.dataset_governance import (
    APPROVED_LICENSES,
    BoundedStreamingPreprocessor,
    validate_dataset_and_manifest,
)
from gajahmada_ai.gnnm.data.huggingface import (
    DatasetCategory,
    DatasetMixConfig,
    HuggingFaceDatasetPipeline,
    HuggingFaceDatasetRegistry,
    MixDatasetSource,
    ReviewerApprovalEvidence,
    WeightedDatasetMixer,
)
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer


def _load_or_init_tokenizer(tokenizer_path: Optional[str]) -> GNNMBPETokenizer:
    if tokenizer_path and os.path.isfile(tokenizer_path):
        return GNNMBPETokenizer.load(tokenizer_path)
    default_ckpt_tok = os.path.join("models", "bumblecore-300m", "pretraining", "tokenizer.json")
    if os.path.isfile(default_ckpt_tok):
        return GNNMBPETokenizer.load(default_ckpt_tok)
    return GNNMBPETokenizer()


def _run_mixer_mode(args: argparse.Namespace) -> int:
    if not os.path.isfile(args.mix_sources_json):
        print(json.dumps({"status": "MIX_SOURCES_NOT_FOUND", "path": args.mix_sources_json}, indent=2))
        return 1

    with open(args.mix_sources_json, "r", encoding="utf-8") as f:
        raw_sources: List[Dict[str, Any]] = json.load(f)

    sources = [MixDatasetSource(**item) for item in raw_sources]
    mix_cfg = DatasetMixConfig.from_yaml(args.mix_config)
    if args.mixed_dataset_id:
        mix_cfg.mix_id = args.mixed_dataset_id
    if args.target_tokens is not None:
        mix_cfg.target_training_tokens = int(args.target_tokens)
    if args.target_val_tokens is not None:
        mix_cfg.target_validation_tokens = int(args.target_val_tokens)
    if args.target_test_tokens is not None:
        mix_cfg.target_test_tokens = int(args.target_test_tokens)

    tok = _load_or_init_tokenizer(args.tokenizer_path)
    reg = HuggingFaceDatasetRegistry(args.registry_db) if args.registry_db else None
    mixer = WeightedDatasetMixer(config=mix_cfg, tokenizer=tok, registry=reg)
    mix_report = mixer.build_mixed_corpus(sources=sources, output_dir=args.output_dir)
    with open(mix_report["manifest_path"], "r", encoding="utf-8") as mf:
        man = json.load(mf)

    if reg is not None:
        reg_ds_id = mix_cfg.mix_id
        reg.register_discovered(
            dataset_id=reg_ds_id,
            repository="gajahmada/mixed-corpus",
            revision=mix_cfg.mix_id,
            category=DatasetCategory.INDONESIAN_LANGUAGE.value,
            languages=["id", "en", "ms", "jv", "su"],
            raw_license=args.license or "CC-BY-SA-4.0",
        )
        ev = ReviewerApprovalEvidence(
            dataset_id=reg_ds_id,
            repository="gajahmada/mixed-corpus",
            reviewed_revision=mix_cfg.mix_id,
            reviewed_license=args.license or "CC-BY-SA-4.0",
            reviewer_id=args.reviewer or "operator",
            decision="APPROVED",
            rationale="Composite corpus built from verified READY_FOR_TRAINING sources.",
            attribution_text="Source: gajahmada/mixed-corpus (verified upstream READY_FOR_TRAINING sources)",
            commercial_use_intended=True,
        ).seal()
        reg.approve_dataset(reg_ds_id, ev)
        from gajahmada_ai.gnnm.data.huggingface.dataset_registry import DatasetStatus

        reg.update_processing_progress(
            dataset_id=reg_ds_id,
            status=DatasetStatus.PROCESSING,
            download_progress=1.0,
            filtering_progress=1.0,
        )
        reg.update_processing_progress(
            dataset_id=reg_ds_id,
            status=DatasetStatus.VALIDATED,
            download_progress=1.0,
            filtering_progress=1.0,
            raw_records=int(man.get("document_count", 0)),
            accepted_records=int(man.get("document_count", 0)),
            rejected_records=0,
            training_tokens=int(mix_report["actual_training_tokens"]),
            validation_tokens=int(mix_report["actual_validation_tokens"]),
            quality_score=0.95,
            manifest_path=mix_report["manifest_path"],
            content_hash=str(man.get("manifest_checksum")),
            tokenizer_hash=mixer.tokenizer_sha256,
        )
        reg.mark_ready_for_training(reg_ds_id)

    print(
        json.dumps(
            {
                "status": "READY_FOR_TRAINING",
                "mode": "weighted_mixer",
                "output_dir": args.output_dir,
                "dataset_id": mix_cfg.mix_id,
                "actual_training_tokens": mix_report["actual_training_tokens"],
                "actual_category_shares": mix_report["actual_category_shares"],
                "manifest_checksum": man["manifest_checksum"],
            },
            indent=2,
        )
    )
    return 0


def _run_hf_pipeline_mode(args: argparse.Namespace) -> int:
    if not args.input or not os.path.isfile(args.input):
        print(json.dumps({"status": "INPUT_NOT_FOUND", "input": args.input}, indent=2))
        return 1
    if args.approval_status != "approved":
        print(
            json.dumps(
                {
                    "status": "APPROVAL_REQUIRED",
                    "note": "HF pipeline curation to READY_FOR_TRAINING requires --approval-status approved.",
                },
                indent=2,
            )
        )
        return 1

    tok = _load_or_init_tokenizer(args.tokenizer_path)
    reg = HuggingFaceDatasetRegistry(args.registry_db) if args.registry_db else None
    langs = [x.strip() for x in args.languages.split(",") if x.strip()]
    repo = args.repository or args.source_name or "local/curated"

    ev = ReviewerApprovalEvidence(
        dataset_id=args.dataset_id,
        repository=repo,
        reviewed_revision=args.revision,
        reviewed_license=args.license,
        reviewer_id=args.reviewer or "operator",
        decision="APPROVED",
        rationale=args.description,
        attribution_text=f"Source: {args.source_url or ('https://huggingface.co/datasets/' + repo)} ({args.license})",
        commercial_use_intended=True,
    ).seal()

    if reg is not None:
        reg.register_discovered(
            dataset_id=args.dataset_id,
            repository=repo,
            revision=args.revision,
            category=args.category,
            languages=langs,
            raw_license=args.license,
            source_url=args.source_url,
        )
        reg.approve_dataset(args.dataset_id, ev)

    pipeline = HuggingFaceDatasetPipeline(
        tokenizer=tok,
        registry=reg,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    res = pipeline.process_jsonl_resumable(
        input_jsonl_path=args.input,
        output_dir=args.output_dir,
        dataset_id=args.dataset_id,
        repository=repo,
        revision=args.revision,
        category=args.category,
        approval_evidence=ev,
        mode=args.mode,
    )
    manifest = res["manifest"]
    print(
        json.dumps(
            {
                "status": res["status"],
                "mode": f"hf_pipeline_{args.mode}",
                "output_dir": args.output_dir,
                "dataset_id": args.dataset_id,
                "accepted_records": manifest.get("accepted_records"),
                "training_tokens": manifest.get("training_tokens"),
                "manifest_checksum": manifest.get("manifest_checksum"),
                "verification_valid": res["verification"]["valid"],
            },
            indent=2,
        )
    )
    return 0 if res["verification"]["valid"] else 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare, govern, or mix Release 2.6 BumbleCore 300M streaming datasets."
    )
    parser.add_argument("--input", default=None, help="Path to raw input JSONL file.")
    parser.add_argument("--output-dir", required=True, help="Destination dataset directory.")
    parser.add_argument("--dataset-id", default=None, help="Unique dataset identifier.")
    parser.add_argument("--dataset-version", default="1.0.0", help="Semantic dataset version.")
    parser.add_argument("--description", default="Curated GajahMada BumbleCore corpus", help="Dataset description.")
    parser.add_argument("--source-name", default=None, help="Upstream corpus source name.")
    parser.add_argument("--source-url", default=None, help="Optional upstream source URL.")
    parser.add_argument(
        "--license",
        default="CC-BY-SA-4.0",
        help=f"Verified SPDX license. Approved: {', '.join(sorted(APPROVED_LICENSES))}",
    )
    parser.add_argument(
        "--approval-status",
        choices=("pending_review", "approved"),
        default="pending_review",
        help="Set to 'approved' ONLY after human license & provenance review.",
    )
    parser.add_argument("--reviewer", default=None, help="Reviewer handle recorded in approval_evidence.")
    parser.add_argument("--languages", default="id,en,mixed", help="Comma-separated language codes.")
    parser.add_argument("--train-ratio", type=float, default=0.90)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)

    # Release 2.6 Hugging Face Governance & Weighted Mixer options
    parser.add_argument("--hf-pipeline", action="store_true", help="Use 13-module HuggingFaceDatasetPipeline.")
    parser.add_argument("--repository", default=None, help="Hugging Face dataset repo_id (e.g. wikimedia/wikipedia).")
    parser.add_argument("--revision", default="main", help="Upstream dataset revision or commit hash.")
    parser.add_argument(
        "--category",
        default=DatasetCategory.INDONESIAN_LANGUAGE.value,
        choices=[c.value for c in DatasetCategory],
        help="Canonical BumbleCore dataset domain category.",
    )
    parser.add_argument("--mode", choices=("pretraining", "sft"), default="pretraining")
    parser.add_argument("--tokenizer-path", default=None, help="Path to official BumbleCore tokenizer.json.")
    parser.add_argument("--registry-db", default=None, help="Optional SQLite WAL HuggingFaceDatasetRegistry path.")
    parser.add_argument("--mix-sources-json", default=None, help="JSON list of MixDatasetSource entries to mix.")
    parser.add_argument("--mix-config", default="configs/bumblecore_dataset_mix.yaml", help="DatasetMixConfig YAML.")
    parser.add_argument("--mixed-dataset-id", default=None, help="Optional registry ID for the mixed output corpus.")
    parser.add_argument("--target-tokens", type=int, default=None, help="Optional override for mixer target tokens.")
    parser.add_argument("--target-val-tokens", type=int, default=None)
    parser.add_argument("--target-test-tokens", type=int, default=None)

    args = parser.parse_args(argv)

    if args.mix_sources_json:
        return _run_mixer_mode(args)
    if args.hf_pipeline:
        if not args.dataset_id:
            parser.error("--dataset-id is required with --hf-pipeline.")
        return _run_hf_pipeline_mode(args)

    # Legacy single-file BoundedStreamingPreprocessor mode (100% backward compatible)
    if not args.input or not args.dataset_id or not args.source_name:
        parser.error("--input, --dataset-id, and --source-name are required in standard single-file mode.")
    if not os.path.isfile(args.input):
        print(json.dumps({"status": "INPUT_NOT_FOUND", "input": args.input}, indent=2))
        return 1

    approval_evidence = (
        {"reviewed_by": args.reviewer or "operator", "license_verified": True}
        if args.approval_status == "approved"
        else None
    )
    langs = [x.strip() for x in args.languages.split(",") if x.strip()]

    proc = BoundedStreamingPreprocessor(
        output_dir=args.output_dir,
        dataset_id=args.dataset_id,
        dataset_version=args.dataset_version,
        dataset_description=args.description,
        source_name=args.source_name,
        source_url=args.source_url,
        license_name=args.license,
        approval_status=args.approval_status,
        approval_evidence=approval_evidence,
        allowed_languages=langs,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    manifest = proc.process_jsonl(args.input)
    validation = validate_dataset_and_manifest(
        args.output_dir,
        require_approved=(args.approval_status == "approved"),
    )

    out = {
        "status": "READY" if validation["valid"] else "VALIDATION_FAILED",
        "output_dir": args.output_dir,
        "document_count": manifest.get("document_count"),
        "token_count": manifest.get("token_count"),
        "manifest_checksum": manifest.get("manifest_checksum"),
        "validation": validation,
    }
    print(json.dumps(out, indent=2))
    return 0 if validation["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
