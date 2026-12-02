"""Release 2.8.2 Testing Matrix: AWI reliability, abstention, GIP-ID 1.1 sessions, WalletConnect config, and provisioning policies."""
from __future__ import annotations

import os
from fastapi.testclient import TestClient
import pytest

from gajahmada_ai.api import server
from gajahmada_ai.awi.fusion import AWIAnswerGenerator, AWIEvidenceFusion
from gajahmada_ai.awi.orchestrator import AWIOrchestrator
from gajahmada_ai.awi.router import AWIQueryRouter, AWIStrategy
from gajahmada_ai.awi.search import AWISearchEngine, SearchProviderAdapter, SearchResult
from gajahmada_ai.awi.validator import AWISourceValidator
from gajahmada_ai.neural.distributed_registry import DistributedModelDescriptor, DistributedModelRegistry
from gajahmada_ai.neural.interfaces import GenerationResult
from gajahmada_ai.security.crypto import NodeIdentity
from gajahmada_ai.security.eip_crypto import generate_secp256k1_keypair, sign_personal_message
from gajahmada_ai.security.gip_id import GajahMadaIdentityRegistry, ProvisioningPolicy


def test_awi_unanswerable_future_and_private_questions_abstain_without_web_search():
    router = AWIQueryRouter()
    for q in (
        "Siapa presiden Rusia tahun 2077?",
        "Siapa pemenang Piala Dunia FIFA tahun 2050?",
        "Siapa presiden Planet Mars?",
        "Berapa PIN ATM pribadi seseorang?",
    ):
        dec = router.route(q)
        assert dec.strategy == AWIStrategy.ABSTAIN_UNANSWERABLE
        assert dec.is_unanswerable is True

    orch = AWIOrchestrator()
    res = orch.answer_query("Siapa presiden Rusia tahun 2077?")
    assert res["search_performed"] is False
    assert res["intelligence_mode"] == "INSUFFICIENT_EVIDENCE"
    assert res["evidence_status"] == "UNANSWERABLE"
    assert res["sources"] == []


def test_awi_offline_guard_blocks_live_network_in_pytest(monkeypatch):
    monkeypatch.setenv("GAJAHMADA_AWI_OFFLINE", "1")
    eng = AWISearchEngine()
    res = eng.search("Siapa nama presiden Rusia?")
    assert res["status"] == "OFFLINE_MODE"
    assert res["search_succeeded"] is False
    assert res["results"] == []


def test_awi_validator_five_axes_and_direct_answer_extraction():
    val = AWISourceValidator()
    out = val.assess_evidence_set(
        "Siapa nama presiden Rusia?",
        [
            {
                "source_url": "https://kremlin.ru/p",
                "domain": "kremlin.ru",
                "title": "President of Russia",
                "content": "Rusia adalah negara terbesar di dunia. Presiden Rusia saat ini adalah Vladimir Putin. Moskow adalah ibu kotanya.",
            },
            {
                "source_url": "https://id.wikipedia.org/wiki/Presiden_Rusia",
                "domain": "id.wikipedia.org",
                "title": "Presiden Rusia",
                "content": "Presiden Rusia adalah Vladimir Putin.",
            },
        ],
    )
    assert out["evidence_status"] == "VERIFIED_FACT"
    assert out["verification_axes"]["source_validated"] is True
    assert out["verification_axes"]["fact_corroborated"] is True
    assert out["verification_axes"]["signature_verified"] is False  # Never conflated with Ed25519

    fused = AWIEvidenceFusion().fuse("Siapa nama presiden Rusia?", web_assessment=out)
    gen = AWIAnswerGenerator().generate_answer("Siapa nama presiden Rusia?", fused)
    assert "Vladimir Putin" in gen["answer"]
    assert "Diperiksa pada:" in gen["answer"]


def test_awi_incoherent_native_model_retried_and_not_claimed_verified():
    class _IncoherentBackend:
        def generate(self, **kwargs):
            return GenerationResult(
                text="2664 udaraAGizersenyimpan helicates dapato dapato dapato",
                backend_name="gajahmada-native",
                model_id="gnnm-01-tiny",
                neural_used=True,
                tokens_generated=12,
                latency_ms=5.0,
            )

    class _FakeRouter:
        def get_active_neural_backend(self, preferred_backend=None):
            return _IncoherentBackend()

    fused = {
        "intelligence_mode": "WEB_VERIFIED",
        "best_web_passage": "Presiden Rusia saat ini adalah Vladimir Putin.",
        "web_sources": [
            {"title": "Kremlin", "canonical_url": "https://kremlin.ru/", "domain": "kremlin.ru", "source_type": "Official", "excerpt": "Presiden Rusia adalah Vladimir Putin."}
        ],
    }
    res = AWIAnswerGenerator().generate_answer("Siapa presiden Rusia?", fused, model_router=_FakeRouter())
    assert res["used_gnnm"] is False
    assert "dapato" not in res["answer"]
    assert "Vladimir Putin" in res["answer"]


def test_gip_id_1_1_session_logout_idempotent_nodes_and_provisioning_policies(tmp_path):
    reg = GajahMadaIdentityRegistry(db_path=str(tmp_path / "gip11.db"))
    wallet, sk = generate_secp256k1_keypair()
    nonce = reg.generate_nonce()["nonce"]
    msg = (
        f"gajahmada.local wants you to sign in with your Ethereum account:\n{wallet}\n\n"
        f"Sign in\n\nURI: https://gajahmada.local\nVersion: 1\nChain ID: 137\nNonce: {nonce}\nIssued At: 2026-12-02T00:00:00Z"
    )
    sig = sign_personal_message(msg, sk)
    auth = reg.authenticate_siwe(msg, sig, expected_domain="gajahmada.local", expected_chain_id=137)
    tok = auth["session_token"]
    assert reg.validate_session(tok) is not None

    # Idempotent node registration
    n1 = reg.register_node(owner_wallet_address=wallet, node_id="node-idem-1", node_public_key="ed25519-pub-idem", authenticated_wallet=wallet)
    n2 = reg.register_node(owner_wallet_address=wallet, node_id="node-idem-1", node_public_key="ed25519-pub-idem", authenticated_wallet=wallet)
    assert n1["node_id"] == n2["node_id"]

    # Logout revokes session immediately
    assert reg.logout_session(tok) is True
    assert reg.validate_session(tok) is None

    # Provisioning policy MANUAL vs HYBRID
    dreg = DistributedModelRegistry(storage_path=str(tmp_path / "dreg.json"))
    ident = NodeIdentity(key_path=str(tmp_path / "node.pem"))
    ident.load_or_create()
    desc = DistributedModelDescriptor(
        model_id="gnnm-pol",
        model_name="GNNM Policy Test",
        version="1.0.0",
        architecture="GNNM",
        parameter_count=984000,
        tokenizer_hash="a" * 32,
        model_weight_hash="b" * 32,
        supported_languages=["id"],
        supported_capabilities=["chat"],
        context_length=256,
        inference_endpoint="http://127.0.0.1:8000",
        hardware_requirements={"min_ram_gb": 0.1, "min_cpu_cores": 1},
        node_identity=ident.node_id,
        readiness_status="EXPERIMENTAL_TINY",
    )
    dreg.advertise_model(desc, signer_identity=ident)
    with pytest.raises(PermissionError, match="OWNER_APPROVAL_REQUIRED"):
        reg.provision_model_for_node(
            node_id="node-idem-1",
            actor_wallet=wallet,
            distributed_registry=dreg,
            descriptor=desc,
            checkpoint_dir=str(tmp_path / "missing"),
            owner_approved=False,
            provisioning_policy=ProvisioningPolicy.HYBRID,
        )


def test_gip_id_1_1_api_routes_and_migration_sql():
    server.ensure_initialized()
    client = TestClient(server.app)

    cfg = client.get("/api/v2/gip-id/config")
    assert cfg.status_code == 200
    assert cfg.json()["gip_id_version"] == "1.1"
    assert cfg.json()["gas_fee_required"] is False

    wallets = client.get("/api/v2/gip-id/wallets")
    assert wallets.status_code == 200
    assert any(w["id"] == "walletconnect" for w in wallets.json()["wallets"])

    n = client.post("/api/v2/gip-id/nonce")
    assert n.status_code == 200 and n.json()["nonce"]

    # Unauthenticated session check must return 401
    assert client.get("/api/v2/gip-id/session").status_code == 401

    # Verify migration 002 exists and contains expected tables
    mig_path = os.path.join("gajahmada_ai", "storage", "migrations", "002_gip_id_sessions.sql")
    assert os.path.isfile(mig_path)
    sql = open(mig_path, encoding="utf-8").read()
    assert "gip_id_sessions" in sql and "gip_id_nodes" in sql
