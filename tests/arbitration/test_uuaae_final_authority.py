"""
Mandatory 12-Scenario Final Response Authority Integration & Regression Suite
(`tests/arbitration/test_uuaae_final_authority.py`).

Proves through ACTUAL FastAPI endpoint calls (`TestClient(server.app)`) that:
  NO ARBITRATION — NO ANSWER.
  NO VERIFIED DECISION — NO UNVERIFIED RESPONSE.
  ONE FINAL AUTHORITY: U-UAAE.
"""
from __future__ import annotations

import json
import time
import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.arbitration.final_authority import (
    FinalizationIntegrityError,
    enforce_final_answer,
    verify_response_consistency,
)
from gajahmada_ai.arbitration.retrieval_controller import AdaptiveRetrievalController
from gajahmada_ai.arbitration.schemas import (
    ArbitrationOutcome,
    ConfidenceDimensions,
    FinalArbitratedResponse,
)
from gajahmada_ai.arbitration.universal_engine import UniversalArbitrationEngine


def _client() -> TestClient:
    server.ensure_initialized()
    return TestClient(server.app)


# Test 1 — ACCEPT: Legacy answer A vs U-UAAE selected answer B -> API returns B, NEVER A
def test_01_accept_api_returns_uuaae_answer_never_legacy(monkeypatch):
    client = _client()
    orig_eng = server.arbitration_engine

    class _OverrideAcceptEngine:
        feedback_store = None

        def arbitrate(self, query, candidates, evidence, model_context=None, retrieval_context=None):
            req_id = (model_context or {}).get("request_id", "uaae-test-1")
            return FinalArbitratedResponse(
                request_id=req_id,
                query=query,
                outcome=ArbitrationOutcome.ACCEPT,
                final_answer="JAWABAN_RESMI_U_UAAE_B",
                selected_candidate_id=None,
                selected_model_id="gnnm-01-12m",
                contributing_models=["gnnm-01-12m"],
                confidence=ConfidenceDimensions(0.95, 0.95, 0.9, 0.9, 0.9, 0.9),
                verification_status="VERIFIED",
                abstained=False,
                provenance={"request_id": req_id, "decision_reasons": ["TEST_ACCEPT_B"]},
            )

    monkeypatch.setattr(server, "arbitration_engine", _OverrideAcceptEngine())
    try:
        r = client.post("/ai/chat", json={"prompt": "Apa ibu kota Indonesia?"})
        assert r.status_code == 200
        d = r.json()
        assert d["response"] == "JAWABAN_RESMI_U_UAAE_B"
        assert d["arbitration"]["decision"] == "ACCEPT"
        assert d["arbitration"]["authorized"] is True
    finally:
        monkeypatch.setattr(server, "arbitration_engine", orig_eng)


# Test 2 — REVISE: Original candidate has unsupported claims -> API returns revised answer only
def test_02_revise_api_strips_unsupported_claims():
    client = _client()
    r = client.post(
        "/api/v2/arbitration/arbitrate",
        json={
            "query": "Apa ibu kota Indonesia?",
            "candidates": [
                {
                    "model_id": "bumblecore-300m",
                    "answer_text": "Ibu kota Indonesia adalah Jakarta. Planet Pluto berada di Jawa Barat.",
                }
            ],
            "evidence": [
                {
                    "content": "Ibu kota Indonesia adalah Jakarta.",
                    "source_name": "indonesia.go.id",
                    "source_type": "official",
                }
            ],
            "allow_adaptive_retrieval": False,
        },
    )
    assert r.status_code == 200
    d = r.json()
    assert d["decision"] == "REVISE"
    assert d["authorized"] is True
    assert "Jakarta" in d["final_answer"]
    assert "Pluto" not in d["final_answer"]


# Test 3 — RETRIEVE_MORE: Withholds initial answer, runs retrieval, re-arbitrates
def test_03_retrieve_more_withholds_unverified_and_retrieves(tmp_path):
    ret_calls = []

    def _web_fetcher(q, k):
        ret_calls.append(q)
        return [
            {
                "content": "Ibu kota provinsi Bali adalah Denpasar.",
                "source_name": "kemendagri.go.id",
                "source_type": "official",
                "verification_status": "VERIFIED",
            }
        ]

    eng = UniversalArbitrationEngine(
        models_dir=str(tmp_path / "none"),
        retrieval_controller=AdaptiveRetrievalController(web_retriever_fn=_web_fetcher, max_attempts=2),
    )
    fin = enforce_final_answer(
        query="Apa ibu kota provinsi Bali?",
        candidates=[{"model_id": "gnnm-01-12m", "answer_text": "Ibu kota provinsi Bali adalah Denpasar."}],
        evidence=[],  # No initial evidence -> triggers RETRIEVE_MORE!
        engine=eng,
        endpoint="/ai/chat",
        retrieval_context={"allow_adaptive_retrieval": True, "max_attempts": 2},
    )
    assert len(ret_calls) >= 1
    assert fin.retrieval_attempts >= 1
    assert fin.decision == "ACCEPT"
    assert fin.authorized is True
    assert "Denpasar" in fin.final_answer


# Test 4 — ABSTAIN: No sufficient evidence -> API returns abstention, NEVER original candidate
def test_04_abstain_never_leaks_original_candidate():
    client = _client()
    r = client.post(
        "/api/v2/arbitration/arbitrate",
        json={
            "query": "Apa kode rahasia brankas Z999?",
            "candidates": [
                {"model_id": "bumblecore-300m", "answer_text": "Kode rahasia brankas Z999 adalah 123456-RAHASIA."}
            ],
            "evidence": [],
            "allow_adaptive_retrieval": False,
        },
    )
    assert r.status_code == 200
    d = r.json()
    assert d["decision"] == "ABSTAIN"
    assert d["abstained"] is True
    assert "123456-RAHASIA" not in d["final_answer"]


# Test 5 — Arbitration timeout -> controlled verification failure, NO legacy answer leakage
def test_05_arbitration_timeout_fails_safely(tmp_path):
    class _SlowEngine:
        def arbitrate(self, *args, **kwargs):
            time.sleep(1.0)
            raise AssertionError("Should have timed out")

    fin = enforce_final_answer(
        query="Apa ibu kota Indonesia?",
        candidates=[{"model_id": "gnnm-01-tiny", "answer_text": "LEGACY_UNVERIFIED_SECRET_ANSWER"}],
        evidence=[],
        engine=_SlowEngine(),
        endpoint="/ai/chat",
        timeout_seconds=0.1,
    )
    assert fin.decision == "VERIFICATION_TIMEOUT"
    assert fin.authorized is False
    assert fin.error_code == "ARBITRATION_TIMEOUT"
    assert "LEGACY_UNVERIFIED_SECRET_ANSWER" not in fin.final_answer


# Test 6 — Arbitration exception -> safe fallback, NO unverified answer leakage
def test_06_arbitration_exception_fails_safely(monkeypatch):
    client = _client()
    orig_eng = server.arbitration_engine

    class _BrokenEngine:
        feedback_store = None

        def arbitrate(self, *args, **kwargs):
            raise RuntimeError("simulated arbitration crash")

    monkeypatch.setattr(server, "arbitration_engine", _BrokenEngine())
    try:
        r = client.post("/ai/chat", json={"prompt": "Apa ibu kota Indonesia?"})
        assert r.status_code == 200
        d = r.json()
        assert d["arbitration"]["decision"] == "VERIFICATION_ERROR"
        assert d["arbitration"]["authorized"] is False
        assert "ARBITRATION_EXCEPTION:RuntimeError" in (d["arbitration"]["error_code"] or "")
        assert "Jakarta" not in d["response"]  # Legacy unverified answer MUST NOT leak!
    finally:
        monkeypatch.setattr(server, "arbitration_engine", orig_eng)


# Test 7 — Legacy style -> presentation preserved, arbitration STILL mandatory (no bypass!)
def test_07_legacy_style_cannot_bypass_arbitration():
    client = _client()
    r = client.post(
        "/ai/chat",
        json={"prompt": "Siapa pemenang Piala Dunia 2046?", "response_style": "legacy"},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["arbitration"] is not None
    assert d["arbitration"]["authorized_by"] == "U-UAAE/1.0"
    assert d["arbitration"]["decision"] == "ABSTAIN"
    assert d["arbitration"]["abstained"] is True


# Test 8 — Dialogue and greeting -> validated via deterministic dialogue policy, no bypass
def test_08_dialogue_and_greeting_validated_through_uuaae():
    client = _client()
    r = client.post("/ai/chat", json={"prompt": "Halo"})
    assert r.status_code == 200
    d = r.json()
    assert d["arbitration"] is not None
    assert d["arbitration"]["authorized"] is True
    assert d["arbitration"]["decision"] == "ACCEPT"
    assert d["response"]


# Test 9 — Symbolic mathematics -> validated via deterministic symbolic policy
def test_09_symbolic_math_validated_through_uuaae():
    client = _client()
    r = client.post("/ai/chat", json={"prompt": "Berapa 25 * 4?"})
    assert r.status_code == 200
    d = r.json()
    assert "100" in d["response"]
    assert d["arbitration"] is not None
    assert d["arbitration"]["authorized"] is True
    assert d["arbitration"]["decision"] == "ACCEPT"


# Test 10 — Every user-facing API endpoint passes through U-UAAE finalization
def test_10_every_user_facing_endpoint_enforces_uuaae():
    client = _client()
    for path in ("/api/v2/intelligence/ask", "/api/v2/reasoning"):
        r = client.post(path, json={"objective": "Siapa pemenang Piala Dunia 2046?"})
        assert r.status_code == 200
        d = r.json()
        assert "arbitration" in d
        assert d["arbitration"]["authorized_by"] == "U-UAAE/1.0"
        assert d["arbitration"]["decision"] == "ABSTAIN"
        assert "abstain" in d["conclusion"].lower()


# Test 11 — Streaming: buffered until arbitration completes, zero unverified candidate tokens leaked
def test_11_streaming_buffers_and_emits_only_authorized_answer():
    client = _client()
    r = client.post(
        "/api/v2/arbitration/stream",
        json={
            "query": "Apa kode rahasia brankas Z999?",
            "candidates": [{"model_id": "bumblecore-300m", "answer_text": "UNVERIFIED_LEAK_TOKEN_999"}],
            "evidence": [],
            "allow_adaptive_retrieval": False,
        },
    )
    assert r.status_code == 200
    body = r.text
    assert "event: decision" in body
    assert "event: token" in body
    assert "event: done" in body
    # Decision event MUST appear BEFORE first token event
    assert body.index("event: decision") < body.index("event: token")
    # Unverified candidate text MUST NEVER appear in streamed tokens
    assert "UNVERIFIED_LEAK_TOKEN_999" not in body


# Test 12 — Response integrity check rejects mismatched request_id, candidate_id, or tampered answer
def test_12_response_consistency_gate_rejects_mismatches(tmp_path):
    eng = UniversalArbitrationEngine(models_dir=str(tmp_path / "none"))
    fin = enforce_final_answer(
        query="Apa rumus kimia air?",
        candidates=[{"candidate_id": "c-real", "model_id": "gnnm-01-tiny", "answer_text": "Rumus kimia air adalah H2O."}],
        evidence=[{"content": "Rumus kimia air adalah H2O.", "source_name": "brin.go.id", "source_type": "official"}],
        engine=eng,
        endpoint="/ai/chat",
        model_context={"request_id": "req-123"},
        retrieval_context={"allow_adaptive_retrieval": False},
    )
    # 1. Wrong request_id
    with pytest.raises(FinalizationIntegrityError, match="REQUEST_ID_MISMATCH"):
        verify_response_consistency(fin, delivered_text=fin.final_answer, expected_request_id="req-OTHER")
    # 2. Substituted delivered text (legacy leak)
    with pytest.raises(FinalizationIntegrityError, match="DELIVERED_ANSWER_MISMATCH"):
        verify_response_consistency(fin, delivered_text="Legacy substituted text", expected_request_id="req-123")
    # 3. Foreign candidate ID
    fin.selected_candidate_id = "c-foreign-999"
    with pytest.raises(FinalizationIntegrityError, match="CANDIDATE_ID_NOT_IN_REQUEST"):
        verify_response_consistency(fin, delivered_text=fin.final_answer, expected_request_id="req-123")
    # 4. Shadow mode marks authorized=False explicitly
    shadow_fin = enforce_final_answer(
        query="Apa rumus kimia air?",
        candidates=[{"model_id": "gnnm-01-tiny", "answer_text": "Rumus kimia air adalah H2O."}],
        evidence=[{"content": "Rumus kimia air adalah H2O.", "source_name": "brin.go.id", "source_type": "official"}],
        engine=eng,
        endpoint="/ai/chat",
        rollout_mode="shadow",
        retrieval_context={"allow_adaptive_retrieval": False},
    )
    assert shadow_fin.shadow_mode is True
    assert shadow_fin.authorized is False
