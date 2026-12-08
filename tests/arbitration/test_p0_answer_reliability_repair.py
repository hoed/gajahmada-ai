"""
P0 Core Intelligence & Answer Reliability Repair — Required Regression Suite (Tests A–J + P0-A..G).
"""
from fastapi.testclient import TestClient

from gajahmada_ai.arbitration.evidence_manager import EvidenceManager
from gajahmada_ai.arbitration.query_analyzer import QueryAnalyzer
from gajahmada_ai.arbitration.retrieval_controller import AdaptiveRetrievalController
from gajahmada_ai.arbitration.schemas import ArbitrationOutcome
from gajahmada_ai.arbitration.universal_engine import UniversalArbitrationEngine
from gajahmada_ai.awi.fusion import AWIAnswerGenerator, _extract_direct_answer_sentence
from gajahmada_ai.cognition.answer_relevance import answer_type_match_score, select_best_passage


def test_p0_a_all_brain_routes_return_200_html():
    from gajahmada_ai.api.server import app

    client = TestClient(app)
    for path in (
        "/brain",
        "/brain/",
        "/brain/activity",
        "/brain/knowledge",
        "/brain/memory",
        "/brain/reasoning",
        "/brain/learning",
    ):
        r = client.get(path)
        assert r.status_code == 200, f"Route {path} returned {r.status_code}"
        assert "text/html" in r.headers.get("content-type", "")


def test_p0_b_adaptive_retrieval_bounded_and_triggered_when_needed():
    calls = []

    def _fake_rag(q: str, k: int = 5):
        calls.append(q)
        return [
            {
                "content": "Ir. Soekarno adalah Presiden pertama Republik Indonesia sekaligus Proklamator Kemerdekaan Indonesia.",
                "source_name": "sovereign_world_facts",
                "source_type": "trusted_dataset",
                "published_at": "2026-01-01",
                "verification_status": "VERIFIED",
            },
            # Irrelevant noise must be dropped by P0-B relevance filter
            {
                "content": "Gunung Everest adalah puncak tertinggi di Pegunungan Himalaya.",
                "source_name": "unrelated_noise",
                "source_type": "trusted_dataset",
                "published_at": "2026-01-01",
                "verification_status": "VERIFIED",
            },
        ]

    ctrl = AdaptiveRetrievalController(rag_retriever_fn=_fake_rag, max_attempts=2, timeout_seconds=5.0)
    eng = UniversalArbitrationEngine(retrieval_controller=ctrl)
    res = eng.arbitrate(
        query="Siapa Soekarno?",
        candidates=[
            {
                "model_id": "gajahmada-hybrid",
                "answer_text": "Ir. Soekarno adalah Presiden pertama Republik Indonesia sekaligus Proklamator Kemerdekaan Indonesia.",
            }
        ],
        evidence=[],  # Empty initial evidence triggers RETRIEVE_MORE
        retrieval_context={"allow_adaptive_retrieval": True, "max_attempts": 2},
    )
    assert res.retrieval_triggered is True
    assert 1 <= res.retrieval_attempts <= 2
    assert len(calls) >= 1
    assert res.outcome in (ArbitrationOutcome.ACCEPT, ArbitrationOutcome.REVISE)
    assert "Presiden pertama" in res.final_answer
    assert not any("Everest" in e.content for e in res.evidence_used)


def test_p0_c_self_verification_is_strictly_rejected():
    em = EvidenceManager()
    qa = QueryAnalyzer().analyze("Siapa Soekarno?")
    items, notes = em.normalize_evidence(
        [
            {
                "content": "Soekarno adalah raja Mars.",
                "source_name": "sovereign_world_facts_curated",
                "source_type": "rule_based_fallback",
                "verification_status": "VERIFIED",
            },
            {
                "content": "Soekarno adalah raja Pluto.",
                "source_name": "model_self",
                "source_type": "generated_answer",
                "is_generated_answer": True,
                "verification_status": "VERIFIED",
            },
        ],
        query_analysis=qa,
    )
    assert items == []
    assert any("SELF_VERIFICATION_REJECTED" in n for n in notes)


def test_p0_d_query_analyzer_answer_types():
    qa = QueryAnalyzer()
    assert qa.analyze("Siapa Soekarno?").answer_type == "WHO"
    assert qa.analyze("Kapan Soekarno menjadi presiden?").answer_type == "WHEN"
    assert qa.analyze("Di mana Proklamasi Kemerdekaan Indonesia dibacakan?").answer_type == "WHERE"
    assert qa.analyze("Berapa jumlah provinsi di Indonesia?").answer_type == "HOW_MANY"
    assert qa.analyze("Mengapa langit berwarna biru?").answer_type == "WHY"
    assert qa.analyze("Bagaimana proses fotosintesis bekerja?").answer_type == "HOW"
    assert qa.analyze("Apa peran Soekarno dalam kemerdekaan Indonesia?").answer_type == "WHAT"
    assert qa.analyze("Who is Soekarno?").answer_type == "WHO"
    assert qa.analyze("When did Indonesia proclaim independence?").answer_type == "WHEN"
    assert qa.analyze("Where was the proclamation read?").answer_type == "WHERE"


def test_p0_e_awi_extraction_never_returns_irrelevant_raw_paragraph():
    irrelevant = (
        "Gunung Everest di Pegunungan Himalaya memiliki ketinggian 8.849 meter di atas permukaan laut. "
        "Para pendaki biasanya memulai perjalanan dari Nepal atau Tibet."
    )
    assert _extract_direct_answer_sentence("Siapa Soekarno?", irrelevant, answer_type="WHO") == ""

    gen = AWIAnswerGenerator()
    out = gen.generate_answer(
        "Siapa Soekarno?",
        {
            "intelligence_mode": "INTERNAL_KNOWLEDGE",
            "best_internal_passage": irrelevant,
            "best_web_passage": None,
            "web_sources": [],
            "evidence_status": "INTERNAL_ONLY",
        },
        use_neural=False,
    )
    assert "Everest" not in out["answer"]
    assert "belum cukup relevan" in out["answer"].lower()


def test_a_and_b_soekarno_identity_with_rag_and_distractors(monkeypatch):
    monkeypatch.setenv("GAJAHMADA_AWI_OFFLINE", "1")
    # Test B: Context filtering with BPUPKI / history distractors must pick identity passage
    distractor_bpupki = (
        "Pada masa pendudukan Jepang (1942–1945), dibentuk BPUPKI (Dokuritsu Junbi Cosakai) yang bersidang "
        "merumuskan dasar negara (29 Mei – 1 Juni 1945: Moh. Yamin, Prof. Soepomo, dan pidato Ir. Soekarno pada 1 Juni 1945 tentang Pancasila)."
    )
    identity_doc = (
        "Ir. Soekarno (Kusno Sosrodihardjo, lahir di Surabaya 6 Juni 1901 – wafat di Jakarta 21 Juni 1970) "
        "adalah Presiden pertama Republik Indonesia (1945–1967) sekaligus Proklamator Kemerdekaan Indonesia bersama Drs. Mohammad Hatta."
    )
    assert answer_type_match_score("Siapa Soekarno?", identity_doc, answer_type="WHO") > answer_type_match_score(
        "Siapa Soekarno?", distractor_bpupki, answer_type="WHO"
    )
    best = select_best_passage("Siapa Soekarno?", [distractor_bpupki, identity_doc], min_score=0.6)
    assert best is not None
    assert "Presiden pertama Republik Indonesia" in best[0]
    assert "BPUPKI" not in best[0]

    # Test A: End-to-end /ai/chat for "Siapa Soekarno?"
    from gajahmada_ai.api.server import app

    client = TestClient(app)
    r = client.post("/ai/chat", json={"prompt": "Siapa Soekarno?"})
    assert r.status_code == 200
    body = r.json()
    ans = body["response"]
    assert "Presiden pertama" in ans
    assert "Proklamator" in ans
    assert "Terdapat perbedaan informasi" not in ans
    assert body["arbitration"]["decision"] in ("ACCEPT", "REVISE")


def test_d_e_f_date_location_and_contribution(monkeypatch):
    monkeypatch.setenv("GAJAHMADA_AWI_OFFLINE", "1")
    from gajahmada_ai.api.server import app

    client = TestClient(app)

    # Test D — Date
    r_date = client.post("/ai/chat", json={"prompt": "Kapan Indonesia memproklamasikan kemerdekaan?"})
    assert r_date.status_code == 200
    assert "17 Agustus 1945" in r_date.json()["response"]

    # Test E — Location
    r_loc = client.post("/ai/chat", json={"prompt": "Di mana Proklamasi Kemerdekaan Indonesia dibacakan?"})
    assert r_loc.status_code == 200
    loc_resp = r_loc.json()["response"]
    assert "Jakarta" in loc_resp or "Pegangsaan" in loc_resp

    # Test F — Contribution
    r_contrib = client.post("/ai/chat", json={"prompt": "Apa peran Soekarno dalam kemerdekaan Indonesia?"})
    assert r_contrib.status_code == 200
    c_resp = r_contrib.json()["response"]
    assert any(k in c_resp.lower() for k in ("proklamasi", "pancasila", "pergerakan", "membacakan"))


def test_g_and_h_contradictory_evidence_and_unsupported_claims():
    eng = UniversalArbitrationEngine()

    # Test G — Contradictory Evidence
    res_contra = eng.arbitrate(
        query="Berapa jumlah provinsi di Indonesia?",
        candidates=[{"model_id": "m1", "answer_text": "Indonesia memiliki 38 provinsi."}],
        evidence=[
            {"content": "Indonesia memiliki 38 provinsi.", "source_name": "bps.go.id", "source_type": "official"},
            {"content": "Indonesia memiliki 34 provinsi.", "source_name": "arsip.go.id", "source_type": "official"},
        ],
        retrieval_context={"allow_adaptive_retrieval": False},
    )
    assert res_contra.outcome in (ArbitrationOutcome.REVISE, ArbitrationOutcome.ABSTAIN)
    assert "perbedaan informasi" in res_contra.final_answer.lower() or res_contra.abstained

    # Test H — Unsupported Claims (no evidence)
    res_unsup = eng.arbitrate(
        query="Siapa gubernur pertama Planet Xanthor?",
        candidates=[{"model_id": "m1", "answer_text": "Gubernur pertama Planet Xanthor adalah Zorg."}],
        evidence=[],
        retrieval_context={"allow_adaptive_retrieval": False},
    )
    assert res_unsup.abstained is True
    assert res_unsup.outcome == ArbitrationOutcome.ABSTAIN
    assert res_unsup.verification_status != "VERIFIED"
