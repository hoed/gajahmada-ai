"""
Tests for the Quarantine-Gated User-Interaction Learning Pipeline
(`gajahmada_ai/learning/user_interaction_pipeline.py` + `/api/v2/learning/interactions/*`).
"""
import json
import os

from fastapi.testclient import TestClient

from gajahmada_ai.arbitration.feedback import ArbitrationFeedbackStore
from gajahmada_ai.arbitration.schemas import (
    ArbitrationOutcome,
    CandidateEvaluation,
    ClaimAssessment,
    ClaimVerificationState,
    ConfidenceDimensions,
    FinalArbitratedResponse,
)
from gajahmada_ai.learning.user_interaction_pipeline import (
    UserInteractionLearningPipeline,
    scrub_pii,
)


def _sample_arbitration(
    *,
    query: str,
    final_answer: str,
    verification_status: str = "VERIFIED",
    abstained: bool = False,
    unsupported_claim: str = "",
) -> FinalArbitratedResponse:
    evals = []
    if unsupported_claim:
        evals.append(
            CandidateEvaluation(
                candidate_id="cand-bad",
                model_id="gnnm-bumblecore-300m",
                relevance_score=0.2,
                claim_assessments=[
                    ClaimAssessment(
                        claim_id="cl-1",
                        claim_text=unsupported_claim,
                        candidate_id="cand-bad",
                        model_id="gnnm-bumblecore-300m",
                        state=ClaimVerificationState.UNSUPPORTED,
                        support_score=0.0,
                        reason="unsupported_in_evidence",
                    )
                ],
                confidence=ConfidenceDimensions(0.2, 0.1, 0.2, 0.2, 0.2, 0.2),
                supported_claims=0,
                partially_supported_claims=0,
                contradicted_claims=0,
                unsupported_claims=1,
                unverifiable_claims=0,
                calibrated_score=0.15,
            )
        )
    return FinalArbitratedResponse(
        request_id="req-learn-1",
        query=query,
        outcome=ArbitrationOutcome.ABSTAIN if abstained else ArbitrationOutcome.ACCEPT,
        final_answer=final_answer,
        selected_candidate_id=None if abstained else "cand-1",
        selected_model_id=None if abstained else "gajahmada-hybrid",
        contributing_models=["gnnm-bumblecore-300m"],
        confidence=ConfidenceDimensions(0.9, 0.9, 0.9, 0.9, 0.9, 0.9),
        verification_status=verification_status,
        abstained=abstained,
        candidate_evaluations=evals,
    )


def test_pii_scrubbing_redacts_sensitive_patterns():
    raw = "Hubungi hoedhud@gmail.com atau 081234567890 NIK 3273012345678901 key gm_live_abcdef1234567890"
    cleaned = scrub_pii(raw)
    assert "hoedhud@gmail.com" not in cleaned
    assert "081234567890" not in cleaned
    assert "3273012345678901" not in cleaned
    assert "gm_live_abcdef1234567890" not in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert "[REDACTED_ID]" in cleaned
    assert "[REDACTED_SECRET]" in cleaned


def test_quarantine_approval_sft_dpo_and_knowledge_gaps(tmp_path):
    store = ArbitrationFeedbackStore(db_path=str(tmp_path / "fb.db"))
    pipe = UserInteractionLearningPipeline(store)

    # 1. Unverified user statement stays QUARANTINED and CANNOT be approved
    s1 = pipe.submit_user_statement(
        "Ibu kota Mars adalah Olympus, hubungi test@example.com",
        topic="Ibu kota Mars",
        verification_status="UNVERIFIED",
    )
    assert s1["review_status"] == "QUARANTINED"
    assert s1["training_eligible"] is False
    bad_approve = pipe.approve_interaction(s1["feedback_id"], reviewer_id="admin-hoed")
    assert bad_approve["approved"] is False

    # 2. Verified arbitration starts QUARANTINED -> not exported until approved
    fid_ok = store.record_arbitration(
        _sample_arbitration(
            query="Apa ibu kota Jepang?",
            final_answer="Ibu kota Jepang adalah Tokyo.",
            verification_status="VERIFIED",
            unsupported_claim="Ibu kota Jepang adalah Osaka.",
        )
    )
    pre_export = pipe.export_sft_dataset()
    assert pre_export["manifest"]["item_count"] == 0

    # 3. Approve verified interaction -> exported to SFT & DPO JSONL with SHA-256 manifest
    ok_approve = pipe.approve_interaction(fid_ok, reviewer_id="admin-hoed", dataset_version="bumblecore-sft-v1")
    assert ok_approve["approved"] is True

    sft_dir = str(tmp_path / "sft")
    sft = pipe.export_sft_dataset(output_dir=sft_dir, include_polite_format=True)
    assert sft["manifest"]["item_count"] == 1
    assert os.path.isfile(sft["manifest"]["jsonl_path"])
    assert os.path.isfile(sft["manifest"]["manifest_path"])
    assert "Tokyo" in sft["items"][0]["response"]
    assert "ibu kota jepang" in sft["items"][0]["response"].lower()

    dpo_dir = str(tmp_path / "dpo")
    dpo = pipe.export_dpo_dataset(output_dir=dpo_dir)
    assert dpo["manifest"]["item_count"] == 1
    assert dpo["items"][0]["chosen"] == "Ibu kota Jepang adalah Tokyo."
    assert "Osaka" in dpo["items"][0]["rejected"]

    # 4. Rejecting a quarantined item marks it REJECTED
    rej = pipe.reject_interaction(s1["feedback_id"], reviewer_id="admin-hoed", reason="unverified_fictional")
    assert rej["rejected"] is True
    assert pipe.list_interactions(review_status="REJECTED")["summary"]["by_review_status"]["REJECTED"] == 1

    # 5. Knowledge gaps aggregate repeated ABSTAIN queries
    for _ in range(2):
        store.record_arbitration(
            _sample_arbitration(
                query="Apa isi UU ITE terbaru 2026?",
                final_answer="Saya belum menemukan bukti terverifikasi.",
                verification_status="UNSUPPORTED",
                abstained=True,
            )
        )
    gaps = pipe.knowledge_gap_report()
    assert gaps["knowledge_gaps"][0]["occurrences"] == 2
    assert "UU ITE" in gaps["knowledge_gaps"][0]["query"]


def test_learning_interaction_endpoints_require_auth_and_work_for_admin():
    from gajahmada_ai.api import server

    server.ensure_initialized()
    client = TestClient(server.app)
    admin_key = server.get_runtime_context()["auth"].admin_api_key

    # Unauthenticated access must be rejected
    r_unauth = client.get("/api/v2/learning/interactions")
    assert r_unauth.status_code in (401, 403)

    headers = {"X-API-Key": admin_key}
    r_sub = client.post(
        "/api/v2/learning/interactions/statement",
        json={
            "statement": "Bhinneka Tunggal Ika berasal dari Kakawin Sutasoma karya Mpu Tantular.",
            "topic": "Asal semboyan Bhinneka Tunggal Ika",
            "verification_status": "VERIFIED",
        },
        headers=headers,
    )
    assert r_sub.status_code == 200
    fid = r_sub.json()["feedback_id"]

    r_app = client.post(
        f"/api/v2/learning/interactions/{fid}/approve",
        json={"dataset_version": "bumblecore-sft-v1"},
        headers=headers,
    )
    assert r_app.status_code == 200
    assert r_app.json()["approved"] is True

    r_exp = client.post(
        "/api/v2/learning/interactions/export",
        json={"mode": "sft", "include_polite_format": True, "write_to_disk": False},
        headers=headers,
    )
    assert r_exp.status_code == 200
    data = r_exp.json()
    assert data["manifest"]["item_count"] >= 1
    assert any(it["feedback_id"] == fid for it in data["items"])
    # Verify valid JSON serialization
    assert json.dumps(data)

    r_gaps = client.get("/api/v2/learning/interactions/knowledge-gaps", headers=headers)
    assert r_gaps.status_code == 200
    assert "knowledge_gaps" in r_gaps.json()
