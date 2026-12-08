"""
Regression tests for:
1. Generation quality gate rejecting ungrounded / prompt-leaking early-stage outputs.
2. Source-rank preservation in select_best_passage (e.g. Lionel Messi over stub Messi articles).
3. Clean internal-only AWI answers without raw 'Konteks internal:' prefix leak.
4. Polite question-echoing response wrapper (Indonesian & English) preserving U-UAAE canonical answer.
"""
from fastapi.testclient import TestClient

from gajahmada_ai.awi.fusion import AWIAnswerGenerator
from gajahmada_ai.cognition.answer_relevance import select_best_passage
from gajahmada_ai.conversation.composer import (
    extract_question_echo_phrase,
    format_polite_response,
)
from gajahmada_ai.conversation.quality import assess_generation_quality


def test_quality_gate_rejects_ungrounded_and_prompt_leakage():
    gibberish = (
        "KY adalah yang dituturkan di Indonesia. "
        "Pertanyaan: Jelaskan informasi utama mengenai Bangsawan dari kota-kitab dalam sebuah perjalananan."
    )
    rep = assess_generation_quality(gibberish, question="sebutkan pancasila")
    assert rep.usable is False
    assert "ungrounded_vs_question_or_evidence" in rep.reasons
    assert "prompt_leakage" in rep.reasons


def test_select_best_passage_preserves_source_rank_for_messi():
    lionel = (
        "Lionel Messi (Wikipedia ID): Lionel Andrés \"Leo\" Messi adalah pemain sepak bola profesional "
        "Argentina yang bermain sebagai penyerang untuk klub Major League Soccer Inter Miami dan merupakan "
        "kapten tim nasional Argentina. Ia secara luas dianggap sebagai salah satu pemain terhebat sepanjang masa."
    )
    georges = (
        "Georges Parfait Mbida Messi (Wikipedia ID): Georges Parfait Mbida Messi adalah seorang mantan "
        "pemain sepak bola profesional asal Kamerun yang bermain sebagai gelandang."
    )
    best = select_best_passage("siapa messi", [lionel, georges], min_score=0.45)
    assert best is not None
    assert "Lionel" in best[0]
    assert "Georges" not in best[0]


def test_awi_internal_only_answer_has_no_raw_konteks_internal_prefix():
    gen = AWIAnswerGenerator()
    out = gen.generate_answer(
        "apa ibu kota jepang",
        {
            "intelligence_mode": "INTERNAL_KNOWLEDGE",
            "best_internal_passage": "Ibu kota Jepang adalah Tokyo.",
            "best_web_passage": None,
            "web_sources": [],
            "evidence_status": "INTERNAL_ONLY",
        },
        use_neural=False,
    )
    assert "Konteks internal:" not in out["answer"]
    assert "Tokyo" in out["answer"]


def test_polite_response_echoes_question_and_preserves_canonical_answer():
    assert extract_question_echo_phrase("siapa messi?", language="id") == "Messi"
    assert extract_question_echo_phrase("siapa jenderal sudirman", language="id") == "Jenderal Sudirman"
    assert extract_question_echo_phrase("apa ibu kota jepang?", language="id") == "ibu kota jepang"
    assert extract_question_echo_phrase("Who is Lionel Messi?", language="en") == "Lionel Messi"

    canonical_id = "Ibu kota Jepang adalah Tokyo."
    wrapped_id = format_polite_response("apa ibu kota jepang", canonical_id, language="id")
    assert canonical_id in wrapped_id
    assert "ibu kota jepang" in wrapped_id.lower()
    assert wrapped_id.startswith(("Baik,", "Dengan senang hati,", "Terima kasih atas pertanyaannya"))
    # Idempotent: never double-wrap
    assert format_polite_response("apa ibu kota jepang", wrapped_id, language="id") == wrapped_id

    abstain_id = "Saya belum menemukan informasi yang cukup."
    wrapped_abstain = format_polite_response("siapa pemenang piala dunia 2050?", abstain_id, language="id", abstained=True)
    assert wrapped_abstain.startswith("Mohon maaf, terkait pertanyaan Anda mengenai")
    assert abstain_id in wrapped_abstain

    canonical_en = "Photosynthesis is the process by which plants convert sunlight into chemical energy."
    wrapped_en = format_polite_response("What is photosynthesis?", canonical_en, language="en")
    assert canonical_en in wrapped_en
    assert "photosynthesis" in wrapped_en.lower()
    assert wrapped_en.startswith(("Gladly,", "Regarding your question"))


def test_chat_endpoint_accurate_and_polite_responses(monkeypatch):
    monkeypatch.setenv("GAJAHMADA_AWI_OFFLINE", "1")
    from gajahmada_ai.api.server import app

    client = TestClient(app)

    r1 = client.post("/ai/chat", json={"prompt": "sebutkan pancasila"})
    assert r1.status_code == 200
    resp1 = r1.json()["response"]
    assert "Ketuhanan Yang Maha Esa" in resp1
    assert "pancasila" in resp1.lower()
    assert resp1.startswith(("Baik,", "Dengan senang hati,", "Terima kasih atas pertanyaannya"))

    r2 = client.post("/ai/chat", json={"prompt": "siapa jenderal sudirman"})
    assert r2.status_code == 200
    resp2 = r2.json()["response"]
    assert "Panglima Besar" in resp2 or "Soedirman" in resp2
    assert "jenderal sudirman" in resp2.lower()
    assert resp2.startswith(("Baik,", "Dengan senang hati,", "Terima kasih atas pertanyaannya"))

    r3 = client.post("/ai/chat", json={"prompt": "apa ibu kota jepang"})
    assert r3.status_code == 200
    resp3 = r3.json()["response"]
    assert "Tokyo" in resp3
    assert "Konteks internal:" not in resp3
    assert "ibu kota jepang" in resp3.lower()
    assert resp3.startswith(("Baik,", "Dengan senang hati,", "Terima kasih atas pertanyaannya"))

    # Casual greeting must stay natural and not awkwardly echo "halo"
    r4 = client.post("/ai/chat", json={"prompt": "halo"})
    assert r4.status_code == 200
    resp4 = r4.json()["response"]
    assert "mengenai halo" not in resp4.lower()
