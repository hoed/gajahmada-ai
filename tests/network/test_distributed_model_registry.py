import json
import os
import tempfile
import unittest

from fastapi.testclient import TestClient

from gajahmada_ai.gnnm.bumblecore.checkpoint_trust import compute_tokenizer_sha256
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.neural.distributed_registry import (
    DistributedModelDescriptor,
    DistributedModelRegistry,
)
from gajahmada_ai.security.crypto import NodeIdentity


class TestDistributedModelRegistry(unittest.TestCase):
    def test_14_field_advertisement_discovery_signing_and_preload_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            node_a = NodeIdentity(key_path=os.path.join(tmp, "node_a.pem"))
            node_b = NodeIdentity(key_path=os.path.join(tmp, "node_b.pem"))
            reg = DistributedModelRegistry(storage_path=os.path.join(tmp, "dist_models.json"))

            # Build fake local checkpoint files to test artifact validation before loading
            ckpt_dir = os.path.join(tmp, "ckpt")
            os.makedirs(ckpt_dir, exist_ok=True)
            tok = GNNMBPETokenizer()
            tok.save(os.path.join(ckpt_dir, "tokenizer.json"))
            pt_path = os.path.join(ckpt_dir, "model.pt")
            with open(pt_path, "wb") as f:
                f.write(b"valid-test-weights-payload")

            import hashlib
            tok_hash = compute_tokenizer_sha256(tok)
            w_hash = hashlib.sha256(b"valid-test-weights-payload").hexdigest()

            desc = DistributedModelDescriptor(
                model_id="gnnm-01-tiny",
                model_name="GNNM-01-Tiny",
                version="2.8.0-experimental",
                architecture="GNNMTransformer (rmsnorm+rope+swiglu)",
                parameter_count=984192,
                tokenizer_hash=tok_hash,
                model_weight_hash=w_hash,
                supported_languages=["id", "en"],
                supported_capabilities=["text_generation", "rag_grounded_generation"],
                context_length=256,
                inference_endpoint="http://127.0.0.1:8090",
                hardware_requirements={"min_ram_gb": 1.0, "device": "cpu"},
                node_identity=node_a.node_id,
                readiness_status="TRAINED_WITH_PROVENANCE",
            )
            reg.advertise_model(desc, signer_identity=node_a)

            found = reg.discover_models(language="id", capability="rag_grounded_generation")
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["model_id"], "gnnm-01-tiny")

            # Pre-load validation passes on matching files, fails when tampered
            self.assertTrue(DistributedModelRegistry.validate_artifact_before_load(ckpt_dir, desc)["valid"])
            with open(pt_path, "wb") as f:
                f.write(b"tampered-weights")
            tamper_check = DistributedModelRegistry.validate_artifact_before_load(ckpt_dir, desc)
            self.assertFalse(tamper_check["valid"])
            self.assertEqual(tamper_check["reason"], "MODEL_WEIGHT_HASH_MISMATCH")

            # Centralized commercial AI providers & forged peer signatures rejected
            centralized = DistributedModelDescriptor(
                model_id="gpt-4-proxy",
                model_name="OpenAI Proxy",
                version="1.0",
                architecture="external-api",
                parameter_count=1000,
                tokenizer_hash="0" * 32,
                model_weight_hash="1" * 32,
                supported_languages=["en"],
                supported_capabilities=["text_generation"],
                context_length=2048,
                inference_endpoint="https://api.openai.com/v1",
                hardware_requirements={"device": "cloud"},
                node_identity=node_b.node_id,
                readiness_status="EXPERIMENTAL_TINY",
            )
            with self.assertRaises(ValueError):
                reg.advertise_model(centralized)

            forged = desc.to_dict()
            forged["signature"] = "A" * 86
            ingest_res = reg.ingest_peer_advertisements([forged], verifier_identity=node_b, require_signature=True)
            self.assertEqual(ingest_res["accepted"], 0)
            self.assertEqual(ingest_res["rejected_count"], 1)

    def test_vercel_control_plane_api_compatibility_and_routes(self) -> None:
        old_vercel = os.environ.get("VERCEL")
        os.environ["VERCEL"] = "1"
        try:
            from gajahmada_ai.api.server import app, ensure_initialized, get_runtime_context

            ensure_initialized()
            admin_key = get_runtime_context()["auth"].admin_api_key
            client = TestClient(app)

            r_status = client.get("/api/v2/platform/status")
            self.assertEqual(r_status.status_code, 200)
            self.assertTrue(r_status.json()["is_vercel"])

            r_dist = client.get("/api/v2/platform/models/distributed")
            self.assertEqual(r_dist.status_code, 200)
            self.assertEqual(r_dist.json()["sovereign_policy"], "NO_CENTRALIZED_PROVIDERS")

            r_gkds = client.get("/api/v2/platform/gkds")
            self.assertEqual(r_gkds.status_code, 200)
            self.assertEqual(r_gkds.json()["standard"], "GKDS v2.8")

            # Unauthenticated advertisement blocked
            r_unauth = client.post("/api/v2/platform/models/distributed/advertise", json={"model_id": "x"})
            self.assertEqual(r_unauth.status_code, 401)

            # Authenticated remote sovereign node advertisement succeeds under VERCEL=1
            r_auth = client.post(
                "/api/v2/platform/models/distributed/advertise",
                headers={"X-API-Key": admin_key},
                json={
                    "model_id": "gnnm-node-remote",
                    "model_name": "GNNM-01-Tiny",
                    "version": "2.8.0",
                    "architecture": "GNNMTransformer",
                    "parameter_count": 984192,
                    "tokenizer_hash": "a" * 32,
                    "model_weight_hash": "b" * 32,
                    "supported_languages": ["id", "en"],
                    "supported_capabilities": ["rag_grounded_generation"],
                    "context_length": 256,
                    "inference_endpoint": "https://8.8.8.8:8090",
                    "hardware_requirements": {"device": "cpu"},
                    "readiness_status": "TRAINED_WITH_PROVENANCE",
                },
            )
            self.assertEqual(r_auth.status_code, 200)
        finally:
            if old_vercel is None:
                os.environ.pop("VERCEL", None)
            else:
                os.environ["VERCEL"] = old_vercel
