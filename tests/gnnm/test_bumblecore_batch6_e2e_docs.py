"""
Batch 6 Tests: Native-Only End-to-End Chat, CUDA-if-Available, Docker & Documentation Hygiene.

Dual-runner compatible:
  - pytest (`python3 -m pytest tests/gnnm/test_bumblecore_batch6_e2e_docs.py -q`)
  - PyTorch environment (`PYTHONPATH=. .venv312/bin/python tests/gnnm/test_bumblecore_batch6_e2e_docs.py`)
"""
from __future__ import annotations

import importlib
import os
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _has_torch() -> bool:
    try:
        importlib.import_module("torch")
        return True
    except Exception:
        return False


class TestBatch6DockerDocsAndBundleHygiene(unittest.TestCase):
    """Runs in both system Python (Vercel-like) and PyTorch venv."""

    def test_vercel_requirements_free_of_heavy_ml_libs(self) -> None:
        req_path = os.path.join(REPO_ROOT, "requirements.txt")
        with open(req_path, "r", encoding="utf-8") as f:
            content = f.read().lower()

        for forbidden in ("torch", "cuda", "faiss", "llama-cpp-python", "sentence-transformers"):
            self.assertNotIn(
                forbidden,
                content,
                f"Vercel requirements.txt must not include {forbidden}",
            )

    def test_docker_inference_files_present_and_valid(self) -> None:
        dockerfile = os.path.join(REPO_ROOT, "Dockerfile.inference")
        compose = os.path.join(REPO_ROOT, "docker-compose.inference.yml")
        self.assertTrue(os.path.isfile(dockerfile))
        self.assertTrue(os.path.isfile(compose))

        with open(dockerfile, "r", encoding="utf-8") as f:
            df_text = f.read()
        self.assertIn("scripts/run_bumblecore_inference_server.py", df_text)
        self.assertIn("EXPOSE 8090", df_text)

        with open(compose, "r", encoding="utf-8") as f:
            dc_text = f.read()
        self.assertIn("GAJAHMADA_INFERENCE_KEY", dc_text)
        self.assertIn("bumblecore-inference", dc_text)
        self.assertIn("bumblecore-inference-gpu", dc_text)

    def test_native_inference_documentation_complete(self) -> None:
        doc_path = os.path.join(REPO_ROOT, "docs", "GNNM_BUMBLECORE_NATIVE_INFERENCE.md")
        self.assertTrue(os.path.isfile(doc_path))
        with open(doc_path, "r", encoding="utf-8") as f:
            doc = f.read()

        for required in (
            "/health",
            "/v1/models",
            "/v1/generate",
            "/v1/chat/completions",
            "GAJAHMADA_INFERENCE_URL",
            "GAJAHMADA_INFERENCE_KEY",
            "NATIVE_ONLY",
            "NATIVE_WITH_KNOWLEDGE",
            "EXTERNAL_PROVIDER_DISABLED",
            "Dockerfile.inference",
            "Release 2.6",
        ):
            self.assertIn(required, doc, f"Missing '{required}' in native inference docs")


@unittest.skipUnless(_has_torch(), "PyTorch is required for Batch 6 native E2E tests")
class TestBatch6NativeE2EAndCuda(unittest.TestCase):
    """End-to-end native BumbleCore tests executed under .venv312."""

    def test_e2e_inference_api_with_live_checkpoint(self) -> None:
        from fastapi.testclient import TestClient
        from gajahmada_ai.inference_server.app import InferenceServiceConfig, create_inference_app

        tiny_dir = os.path.join(REPO_ROOT, "models", "gnnm-01-tiny")
        if not os.path.isdir(tiny_dir):
            self.skipTest("models/gnnm-01-tiny not present")

        cfg = InferenceServiceConfig(
            checkpoint_dir=tiny_dir,
            api_key="batch6-e2e-secret-key",
            device="cpu",
            precision="fp32",
            rate_limit_per_minute=100,
        )
        app = create_inference_app(config=cfg)
        client = TestClient(app)

        headers = {"X-API-Key": "batch6-e2e-secret-key"}
        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["model_loaded"])

        chat_resp = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "Halo GajahMada"}],
                "max_new_tokens": 8,
                "temperature": 0.0,
                "seed": 42,
            },
        )
        self.assertEqual(chat_resp.status_code, 200)
        body = chat_resp.json()
        self.assertEqual(body["model"], "GNNM-01-Tiny")
        self.assertGreater(body["usage"]["completion_tokens"], 0)

    def test_e2e_native_only_cognitive_pipeline_no_hidden_fallback(self) -> None:
        from gajahmada_ai.cognition.reasoning import CognitiveReasoningPipeline
        from gajahmada_ai.neural.router import ModelRouter
        from gajahmada_ai.security.audit import SecurityAuditLogger

        tiny_dir = os.path.join(REPO_ROOT, "models", "gnnm-01-tiny")
        if not os.path.isdir(tiny_dir):
            self.skipTest("models/gnnm-01-tiny not present")

        with tempfile.TemporaryDirectory() as tmpdir:
            audit_logger = SecurityAuditLogger(os.path.join(tmpdir, "audit.db"))
            router = ModelRouter(native_model_path=tiny_dir)
            self.assertTrue(router.native_backend.load_model())

            def _forbidden_fallback(*args, **kwargs):
                raise AssertionError("External or heuristic fallback must never run in NATIVE_ONLY")

            pipeline = CognitiveReasoningPipeline(
                model_router=router,
                fallback_synthesizer=_forbidden_fallback,
                audit_logger=audit_logger,
                node_id="batch6-node",
            )
            result = pipeline.execute(
                "Tes E2E native",
                inference_mode="NATIVE_ONLY",
                max_tokens=6,
                temperature=0.0,
            )
            self.assertEqual(result.capabilities_used["native_status"], "EXECUTED")
            self.assertEqual(result.capabilities_used["inference_mode"], "NATIVE_ONLY")
            self.assertTrue(result.capabilities_used["neural_used_in_this_call"])

    def test_cuda_inference_if_available(self) -> None:
        torch = importlib.import_module("torch")

        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available on this host")

        from gajahmada_ai.gnnm.inference import BumbleCoreInferenceRuntime

        tiny_dir = os.path.join(REPO_ROOT, "models", "gnnm-01-tiny")
        if not os.path.isdir(tiny_dir):
            self.skipTest("models/gnnm-01-tiny not present")

        rt = BumbleCoreInferenceRuntime(tiny_dir, device="cuda", precision="fp16")
        out = rt.generate_detailed("Halo CUDA", max_new_tokens=6, temperature=0.0, seed=42)
        self.assertEqual(out.device, "cuda")
        self.assertGreater(out.completion_tokens, 0)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(
        __import__(__name__)
    )
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    if not res.wasSuccessful():
        raise SystemExit(1)
    print("ALL_PYTORCH_BATCH6_E2E_AND_DOCS_TESTS_PASSED")
