"""
GajahMada AI — Independent Model Evaluation Package (`Release 2.9`).
"""

from gajahmada_ai.gnnm.evaluation.dataset_separation import (
    ImmutableEvaluationManifest,
    compute_8gram_shingles,
    compute_simhash64,
    split_and_decontaminate_records,
    verify_split_disjointness,
)
from gajahmada_ai.gnnm.evaluation.engine import (
    EVALUATOR_VERSION,
    METRIC_DEFINITIONS,
    IndependentModelEvaluator,
)
from gajahmada_ai.gnnm.evaluation.suites import (
    BENCHMARK_SUITES,
    build_balanced_benchmark_items,
    build_immutable_eval_manifest,
)

__all__ = [
    "BENCHMARK_SUITES",
    "EVALUATOR_VERSION",
    "ImmutableEvaluationManifest",
    "IndependentModelEvaluator",
    "METRIC_DEFINITIONS",
    "build_balanced_benchmark_items",
    "build_immutable_eval_manifest",
    "compute_8gram_shingles",
    "compute_simhash64",
    "split_and_decontaminate_records",
    "verify_split_disjointness",
]

