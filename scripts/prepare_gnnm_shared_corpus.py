#!/usr/bin/env python3
"""Build & validate `GNNM General Knowledge Corpus v1.0` and `manifests/v1.0.json`."""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gajahmada_ai.gnnm.shared_knowledge.corpus_builder import build_shared_knowledge_corpus


def main() -> int:
    parser = argparse.ArgumentParser(description="Build GNNM General Knowledge Corpus v1.0")
    parser.add_argument("--output-root", default="./datasets/gnnm_general_knowledge")
    parser.add_argument("--version", default="1.0")
    args = parser.parse_args()

    manifest = build_shared_knowledge_corpus(output_root=args.output_root, version=args.version)
    print(json.dumps({
        "dataset_version": manifest["dataset_version"],
        "domains_present": manifest["domains_present_count"],
        "splits": manifest["split_statistics"],
        "leakage_free": manifest["validation_report"]["leakage_check"]["leakage_free"],
        "manifest_sha256": manifest["manifest_sha256"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
