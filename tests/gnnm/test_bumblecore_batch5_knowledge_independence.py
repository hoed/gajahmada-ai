"""
Batch 5 Acceptance Tests — GNNM Knowledge Integration, Model Independence Modes,
and Privacy-Safe Inference Audit Logging (`test_bumblecore_batch5_knowledge_independence.py`).

Verifies:
1. `NATIVE_ONLY` mode:
   - When native BumbleCore is unavailable, returns explicit `NATIVE_MODEL_UNAVAILABLE`
     with ZERO hidden fallback to external LLMs, GGUF (`llama.cpp`), or rule-based synthesizers.
   - When native BumbleCore is loaded, generates exclusively from BumbleCore without knowledge overrides.
2. `EXTERNAL_PROVIDER_DISABLED` mode:
   - Blocks `llama.cpp` GGUF backends even if configured.
3. `NATIVE_WITH_KNOWLEDGE` mode:
   - Executes modular flow: Context Builder -> HybridKnowledgeController (SQLite WAL / FAISS / KG / Memory)
     -> BumbleCore Generation -> Response Validation -> Memory Update (authenticated operator).
4. Audit logging records `model_id`, `checkpoint_sha256`, `inference_node`, `mode`, and `latency_ms`
   without leaking raw prompts.
5. `AutonomousTaskScheduler` agent execution inherits the BumbleCore + Knowledge + Memory pipeline.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

try:
    import pytest
except ImportError:
    pytest = None  # type: ignore

from fastapi.testclient import TestClient

from gajahmada_ai.agents.scheduler import AutonomousTaskScheduler
from gajahmada_ai.api import server
from gajahmada_ai.cognition.reasoning import CognitiveReasoningPipeline
from gajahmada_ai.gnnm.bumblecore.architecture import build_bumblecore_smoke_config
from gajahmada_ai.gnnm.model import GNNMTransformer, HAS_TORCH, torch
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.knowledge.controller import HybridKnowledgeController
from gajahmada_ai.knowledge.ingestion import KnowledgeIngestionPipeline
from gajahmada_ai.knowledge.interfaces import KnowledgeAccessContext
from gajahmada_ai.knowledge.retriever import HybridKnowledgeRetriever
from gajahmada_ai.knowledge.source_registry import SourceRegistry
from gajahmada_ai.memory.manager import MemoryManager
from gajahmada_ai.neural.independence import InferenceMode, resolve_inference_mode
from gajahmada_ai.neural.router import ModelRouter
from gajahmada_ai.security.audit import SecurityAuditLogger
from gajahmada_ai.security.policies import GovernancePolicy


def test_independence_modes_fail_closed_and_block_external_without_torch(monkeypatch, tmp_path: Path) -> None:
    # 1. Mode resolution
    monkeypatch.setenv("GAJAHMADA_INFERENCE_MODE", "NATIVE_ONLY")
    assert resolve_inference_mode() == InferenceMode.NATIVE_ONLY

    monkeypatch.setenv("GAJAHMADA_INFERENCE_MODE", "EXTERNAL_PROVIDER_DISABLED")
    assert resolve_inference_mode() == InferenceMode.EXTERNAL_PROVIDER_DISABLED
    router = ModelRouter()
    assert router._allow_external_or_gguf() is False

    # 2. NATIVE_ONLY without loaded weights MUST return NATIVE_MODEL_UNAVAILABLE (no fallback_synthesizer!)
    audit = SecurityAuditLogger(storage_path=str(tmp_path / "audit.json"))
    pipe = CognitiveReasoningPipeline(
        model_router=router,
        fallback_synthesizer=lambda q, context="": "SHOULD_NEVER_BE_CALLED_FALLBACK",
        audit_logger=audit,
        node_id="test-node-01",
    )
    res = pipe.execute("Apa itu Sumpah Palapa?", inference_mode="NATIVE_ONLY")
    assert "NATIVE_MODEL_UNAVAILABLE" in res.conclusion
    assert "SHOULD_NEVER_BE_CALLED_FALLBACK" not in res.conclusion
    assert res.capabilities_used["neural_used_in_this_call"] is False
    assert res.capabilities_used["native_status"] == "NATIVE_MODEL_UNAVAILABLE"

    # Audit log recorded the NATIVE_MODEL_UNAVAILABLE event with mode & node, without prompt text
    recent = audit.get_recent(limit=5)
    assert any(e["event_type"] == "BUMBLECORE_INFERENCE" and e["outcome"] == "NATIVE_MODEL_UNAVAILABLE" for e in recent)
    assert "Sumpah Palapa" not in json.dumps(recent)


def _run_pytorch_knowledge_and_native_modes_suite() -> None:
    assert HAS_TORCH and torch is not None
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ckpt = root / "bumblecore_ckpt"
        ckpt.mkdir()
        tok = GNNMBPETokenizer()
        tok.train(
            [
                "Majapahit adalah kerajaan maritim besar di Nusantara yang berpusat di Jawa Timur.",
                "Mahapatih Gajah Mada mengucapkan Sumpah Palapa pada tahun 1336 Masehi.",
            ]
            * 6,
            target_vocab_size=320,
        )
        cfg = build_bumblecore_smoke_config(vocab_size=tok.vocab_size)
        model = GNNMTransformer(cfg)
        cfg.save(str(ckpt / "config.json"))
        tok.save(str(ckpt / "tokenizer.json"))
        torch.save(model.state_dict(), str(ckpt / "model.pt"))

        router = ModelRouter(native_model_path=str(ckpt))
        loaded = router.load_available_models()
        assert loaded["gajahmada-native"] is True

        mem = MemoryManager(sqlite_path=str(root / "mem.db"), backup_dir=str(root / "obj"))
        retriever = HybridKnowledgeRetriever(memory_manager=mem, storage_path=str(root / "ext.db"))
        src_reg = SourceRegistry(storage_path=str(root / "src_reg.json"))
        ing = KnowledgeIngestionPipeline(retriever=retriever, source_registry=src_reg)
        ing.ingest_text(
            content="Sumpah Palapa diikrarkan oleh Mahapatih Gajah Mada di Majapahit pada tahun 1336 M.",
            title="Sumpah Palapa",
            visibility_policy="COLLECTIVE",
            verification_status="VERIFIED",
        )
        hk_ctrl = HybridKnowledgeController(retriever=retriever)
        audit = SecurityAuditLogger(storage_path=str(root / "audit.json"))

        pipe = CognitiveReasoningPipeline(
            model_router=router,
            knowledge_controller=hk_ctrl,
            audit_logger=audit,
            node_id="local-gpu-node",
        )
        ctx = KnowledgeAccessContext(actor_id="op", actor_role="operator", node_id="local-gpu-node")

        # 1. NATIVE_WITH_KNOWLEDGE: retrieves knowledge + runs BumbleCore + audits provenance
        res_kw = pipe.execute(
            "Kapan Sumpah Palapa diikrarkan di Majapahit?",
            actor_context=ctx,
            inference_mode="NATIVE_WITH_KNOWLEDGE",
            max_tokens=16,
            temperature=0.0,
        )
        assert res_kw.capabilities_used["neural_used_in_this_call"] is True
        assert res_kw.capabilities_used["active_neural_backend"] == "gajahmada-native"
        assert res_kw.capabilities_used["evidence_count_in_this_call"] >= 1
        assert res_kw.capabilities_used["inference_mode"] == "NATIVE_WITH_KNOWLEDGE"

        # 2. NATIVE_ONLY: skips knowledge retrieval and uses BumbleCore exclusively
        res_native = pipe.execute(
            "Kapan Sumpah Palapa diikrarkan di Majapahit?",
            actor_context=ctx,
            inference_mode="NATIVE_ONLY",
            max_tokens=16,
            temperature=0.0,
        )
        assert res_native.capabilities_used["neural_used_in_this_call"] is True
        assert res_native.capabilities_used["evidence_count_in_this_call"] == 0
        assert res_native.capabilities_used["inference_mode"] == "NATIVE_ONLY"

        # Verify audit records contain checkpoint_sha256, model_id, mode, and latency_ms
        audit_ev = [e for e in audit.get_recent(limit=10) if e["event_type"] == "BUMBLECORE_INFERENCE"]
        assert len(audit_ev) >= 2
        latest_det = audit_ev[-1]["details"]
        assert latest_det["model_id"] == cfg.name
        assert len(latest_det["checkpoint_sha256"]) == 64
        assert latest_det["inference_node"] == "local-gpu-node"
        assert latest_det["mode"] == "NATIVE_ONLY"
        assert latest_det["latency_ms"] >= 0.0

        # 3. Agent Orchestrator executes through the same CognitiveReasoningPipeline + BumbleCore
        scheduler = AutonomousTaskScheduler(
            memory_manager=mem,
            cognitive_pipeline=pipe,
            policy=GovernancePolicy(),
            audit_logger=audit,
        )
        task = scheduler.submit_objective("Ringkas peran Majapahit di Nusantara", max_iterations=4)
        assert task.state.value == "COMPLETED"
        assert task.to_dict()["task_id"]

        # 4. API /ai/chat in NATIVE_ONLY when no weights are active -> explicit NATIVE_MODEL_UNAVAILABLE
        server.ensure_initialized()
        old_mode = server.os.environ.get("GAJAHMADA_INFERENCE_MODE")
        try:
            server.os.environ["GAJAHMADA_INFERENCE_MODE"] = "NATIVE_ONLY"
            client = TestClient(server.app)
            if not server.engine.is_neural_active():
                r_api = client.post("/ai/chat", json={"prompt": "Halo BumbleCore"})
                assert r_api.status_code == 200
                assert "NATIVE_MODEL_UNAVAILABLE" in r_api.json()["response"]
                assert r_api.json()["capabilities_used"]["neural_used_in_this_call"] is False
        finally:
            if old_mode is None:
                server.os.environ.pop("GAJAHMADA_INFERENCE_MODE", None)
            else:
                server.os.environ["GAJAHMADA_INFERENCE_MODE"] = old_mode

    print("ALL_PYTORCH_BATCH5_KNOWLEDGE_AND_INDEPENDENCE_TESTS_PASSED")


if pytest is not None:
    @pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for Batch 5 knowledge & independence suite")
    def test_pytorch_knowledge_and_independence_modes() -> None:
        _run_pytorch_knowledge_and_native_modes_suite()


if __name__ == "__main__":
    _run_pytorch_knowledge_and_native_modes_suite()
