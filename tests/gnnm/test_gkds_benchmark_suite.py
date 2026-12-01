import os
import tempfile
import unittest

from gajahmada_ai.gnnm.bumblecore.evaluation import check_benchmark_training_leakage
from gajahmada_ai.gnnm.gkds.benchmark import (
    BENCHMARK_CATEGORIES,
    generate_gkds_heldout_benchmark,
    run_gkds_comprehensive_benchmark,
)


class TestGKDSBenchmarkSuite(unittest.TestCase):
    def test_560_deterministic_questions_cover_all_14_categories(self) -> None:
        cases = generate_gkds_heldout_benchmark()
        self.assertEqual(len(cases), 560)
        self.assertEqual(len(BENCHMARK_CATEGORIES), 14)

        counts = {}
        ids = set()
        for c in cases:
            ids.add(c["id"])
            counts[c["category"]] = counts.get(c["category"], 0) + 1
        self.assertEqual(len(ids), 560)
        for cat in BENCHMARK_CATEGORIES:
            self.assertEqual(counts.get(cat), 40, f"Expected 40 questions in {cat}")

    def test_heldout_benchmark_zero_leakage_against_gkds_training_files(self) -> None:
        cases = generate_gkds_heldout_benchmark()
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        gkds_dir = os.path.join(repo_root, "datasets", "gkds")
        train_files = [
            os.path.join(gkds_dir, fn)
            for fn in ("gkds_curated_corpus.jsonl", "indonesian_instructions.jsonl", "factual_qa.jsonl")
            if os.path.isfile(os.path.join(gkds_dir, fn))
        ]
        rep = check_benchmark_training_leakage(cases, train_files)
        self.assertTrue(rep["clean"], f"Found benchmark leakage: {rep}")

        # Negative test: leaking a benchmark prompt into a temp training file is detected
        with tempfile.TemporaryDirectory() as tmp:
            bad_file = os.path.join(tmp, "leaked.jsonl")
            with open(bad_file, "w", encoding="utf-8") as f:
                f.write(cases[0]["prompt"] + "\n")
            bad_rep = check_benchmark_training_leakage(cases, [bad_file])
            self.assertFalse(bad_rep["clean"])

    def test_comprehensive_benchmark_separates_all_14_categories_even_without_torch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bench_jsonl = os.path.join(tmp, "bench.jsonl")
            res = run_gkds_comprehensive_benchmark(
                checkpoint_dir=tmp,
                benchmark_jsonl_path=bench_jsonl,
                sample_native_limit_per_cat=0,
            )
            self.assertEqual(res["total_questions"], 560)
            self.assertEqual(len(res["per_category_breakdown"]), 14)
            self.assertGreaterEqual(res["hybrid_rag_metrics"]["citation_correctness"], 0.99)
            self.assertGreaterEqual(res["hybrid_rag_metrics"]["retrieval_recall_at_5"], 0.85)
            self.assertEqual(res["hybrid_rag_metrics"]["hallucination_rate"], 0.0)
            self.assertEqual(res["per_category_breakdown"]["unknown_answer_handling"]["hybrid_accuracy"], 1.0)
