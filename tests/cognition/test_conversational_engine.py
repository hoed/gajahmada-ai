"""Regression tests for the Conversational Intelligence layer (Release 2.6, additive)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from gajahmada_ai.api import server
from gajahmada_ai.conversation import (
    ConversationIntent as CI,
    ConversationIntentClassifier,
    ConversationMemoryStore,
    ResponseComposer,
    assess_generation_quality,
    naturalize,
    split_sources,
)
from gajahmada_ai.conversation import prompts_chat as pc
from gajahmada_ai.conversation.composer import extractive_summary, split_sentences, unknowable_reason
from gajahmada_ai.conversation.evaluation import CASES, aggregate, naturalness_score, score_case
from gajahmada_ai.neural.interfaces import GenerationResult

ROOT = Path(__file__).resolve().parents[2]
GIBBERISH = (
    "untuk dan di bawah yang dapato oleh yang lebih dari negara di atas yang dapat dan juga dalam bahasa "
    "sebagai dalam bahasa dan satu dan juga ada di wilayah di mana"
)


# ── intents ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "text, has_history, expected",
    [
        ("Halo!", False, CI.CASUAL_CONVERSATION),
        ("Terima kasih ya", False, CI.CASUAL_CONVERSATION),
        ("Apa ibu kota Jepang?", False, CI.FACTUAL_QA),
        ("Siapa pencipta lagu Indonesia Raya?", False, CI.FACTUAL_QA),  # "lagu" must not look creative
        ("Jelaskan cara kerja fotosintesis", False, CI.EXPLANATION),
        ("Why is the sky blue?", False, CI.EXPLANATION),
        ("Kapan dia mengucapkannya?", True, CI.FOLLOW_UP),
        ("Mengapa demikian?", True, CI.FOLLOW_UP),
        ("Berapa 12 * 7?", False, CI.REASONING),
        ("Buatkan pantun tentang belajar", False, CI.CREATIVE_WRITING),
        ("Write a poem about rain", False, CI.CREATIVE_WRITING),
        ("Ringkas: teks panjang di sini", False, CI.SUMMARIZATION),
        ("Terjemahkan ke bahasa Inggris: selamat pagi", False, CI.TRANSLATION),
        ("Bagaimana cara membalik list di Python?", False, CI.TECHNICAL_ASSISTANCE),
        ("Carikan informasi tentang Candi Prambanan", False, CI.KNOWLEDGE_SEARCH),
    ],
)
def test_intent_classification(text, has_history, expected):
    assert ConversationIntentClassifier().classify(text, has_history).intent == expected


def test_followup_requires_history():
    c = ConversationIntentClassifier()
    assert c.classify("Kapan dia mengucapkannya?", has_history=False).intent != CI.FOLLOW_UP


def test_every_intent_has_a_strategy_and_creative_skips_retrieval():
    from gajahmada_ai.conversation.intents import STRATEGIES

    assert set(STRATEGIES) == set(CI)
    assert not STRATEGIES[CI.CREATIVE_WRITING].use_knowledge
    assert not STRATEGIES[CI.CASUAL_CONVERSATION].use_knowledge
    assert STRATEGIES[CI.FACTUAL_QA].use_knowledge and STRATEGIES[CI.EXPLANATION].use_knowledge


# ── quality gate ─────────────────────────────────────────────────────────────
def test_quality_gate_rejects_incoherent_native_output_and_accepts_coherent():
    bad = assess_generation_quality(GIBBERISH, "Siapa perdana menteri Jepang?", "Perdana Menteri Jepang adalah kepala pemerintahan.")
    assert not bad.usable and bad.reasons
    good = assess_generation_quality(
        "Ibu kota Jepang adalah Tokyo, kota terbesar di negara tersebut.", "Apa ibu kota Jepang?", "Ibu kota Jepang adalah Tokyo."
    )
    assert good.usable
    assert not assess_generation_quality("ya ya ya ya ya ya ya ya ya ya ya ya", "").usable
    assert not assess_generation_quality("ok", "").usable


# ── memory ───────────────────────────────────────────────────────────────────
def _say(store, session, clf, q, a):
    intent = clf.classify(q, session.has_history)
    resolved = store.resolve(session, q, intent.intent)
    store.record_turn(session, q, a, intent.intent, resolved_text=resolved.standalone)
    return resolved


def test_followup_resolution_pronoun_clitic_and_smalltalk_does_not_overwrite_antecedent():
    store, clf = ConversationMemoryStore(), ConversationIntentClassifier()
    s = store.get_or_create(store.make_key("anon", "session-abcdef"))
    _say(store, s, clf, "Apa ibu kota Amerika Serikat?", "Washington, D.C.")
    r = _say(store, s, clf, "Apa mata uangnya?", "Dolar AS")
    assert r.used_history and "Amerika Serikat" in r.standalone and "mata uang" in r.standalone
    _say(store, s, clf, "Terima kasih", "Sama-sama")
    r = _say(store, s, clf, "Apa ibu kotanya?", "...")
    assert "Amerika Serikat" in r.standalone  # small talk in between did not hijack the antecedent
    r = _say(store, s, clf, "Dan ibu kota Jepang?", "Tokyo")
    assert r.standalone == "Dan ibu kota Jepang?" and not r.used_history  # self-contained, not rewritten


def test_answer_entity_is_antecedent_for_who_questions():
    store, clf = ConversationMemoryStore(), ConversationIntentClassifier()
    s = store.get_or_create(store.make_key("anon", "session-who1234"))
    _say(store, s, clf, "Siapa manusia pertama di luar angkasa?", "Yuri Gagarin dari Uni Soviet.")
    r = _say(store, s, clf, "Kapan dia terbang?", "...")
    assert "Yuri Gagarin" in r.standalone


def test_sessions_are_isolated_by_actor_and_id_and_validated():
    store = ConversationMemoryStore()
    assert store.make_key("a", "session-12345") != store.make_key("b", "session-12345")
    assert store.make_key("a", "x") is None and store.make_key("a", "bad id with spaces!!") is None
    assert store.make_key("a", None) is None


def test_long_conversations_are_summarized_and_context_is_bounded():
    store, clf = ConversationMemoryStore(), ConversationIntentClassifier()
    s = store.get_or_create(store.make_key("anon", "session-long123"))
    for i in range(20):
        _say(store, s, clf, f"Apa ibu kota Negara{i}?", f"Kota{i}")
    assert s.summary and len(s.turns) <= 24
    assert len(store.build_context(s, "ibu kota Negara3", budget_chars=500)) <= 700


def test_history_seeds_stateless_clients_and_sessions_lru_bounded():
    store = ConversationMemoryStore(max_sessions=3)
    s = store.get_or_create("k0")
    store.seed_from_history(s, [{"role": "user", "content": "Apa ibu kota Jepang?"}, {"role": "assistant", "content": "Tokyo"}])
    assert s.has_history and s.last_topic()
    for i in range(1, 6):
        store.get_or_create(f"k{i}")
    assert store.stats()["sessions"] <= 3


# ── composer / presentation ─────────────────────────────────────────────────
LEGACY = (
    "**Mahapatih Gajah Mada, Sumpah Palapa:**\n• **Sumpah Palapa (1336 M):** Diucapkan Gajah Mada saat dilantik.\n"
    "• **Warisan:** Kitab Nagarakretagama mencatat 98 wilayah."
    "\n\n---\n📚 **Sumber:**\n1. **Wikipedia: Gajah Mada** — https://id.wikipedia.org/wiki/Gajah_Mada"
)


def test_split_sources_extracts_real_urls_and_strips_footer():
    body, srcs = split_sources(LEGACY)
    assert "📚" not in body and srcs == [{"title": "Wikipedia: Gajah Mada", "url": "https://id.wikipedia.org/wiki/Gajah_Mada", "kind": "web"}]


def test_naturalize_flattens_encyclopedia_scaffold():
    intent = ConversationIntentClassifier().classify("Kapan Sumpah Palapa diucapkan?")
    body, _ = split_sources(LEGACY)
    out = naturalize(body, "Kapan Sumpah Palapa diucapkan?", intent)
    assert "•" not in out and "**" not in out and "Mahapatih Gajah Mada, Sumpah Palapa:" not in out
    assert out.startswith("Sumpah Palapa (1336 M)")  # most responsive sentence first
    assert naturalness_score(out, "x y z q")["score"] == 1.0


def test_naturalize_keeps_structure_when_asked_and_does_not_split_initials():
    sents = split_sentences("Urutan: (1) Ir. Soekarno, (2) B.J. Habibie. Berikutnya Gus Dur.")
    assert sents[0].startswith("Urutan: (1) Ir. Soekarno, (2) B.J. Habibie.")
    intent = ConversationIntentClassifier().classify("Buat daftar poin tentang Majapahit")
    assert intent.wants_structure
    assert "- a" in naturalize("- a\n- b", "daftar", intent, keep_structure=True)


def test_composer_never_labels_fallback_as_native_and_never_invents_sources():
    comp = ResponseComposer()
    intent = ConversationIntentClassifier().classify("Apa ibu kota Jepang?")
    caps = {"answer_origin": "rule_based_fallback", "neural_used_in_this_call": True, "native_output_accepted": False}
    out = comp.compose(intent, "Apa ibu kota Jepang?", "Ibu kota Jepang adalah Tokyo.", caps, [], 0.6, "VERIFIED")
    assert out.origin == "rule_based_fallback" and not out.native_bumblecore_generated
    assert out.native_inference_ran and out.native_output_accepted is False
    assert out.sources == []  # no URL in pipeline output -> no citation fabricated


def test_generative_only_intents_decline_honestly_without_native_and_never_retrieve():
    comp = ResponseComposer()
    for q in ("Buatkan puisi tentang laut", "Terjemahkan ke bahasa Inggris: halo", "Write a python function to sort a list"):
        intent = ConversationIntentClassifier().classify(q)
        out = comp.compose(intent, q, "Gajah Mada adalah Mahapatih ...", {"answer_origin": "rule_based_fallback"}, [], 0.2, "UNVERIFIED")
        assert out.origin == "unavailable" and "Gajah Mada" not in out.text and out.sources == []


def test_unknowable_and_extractive_summary():
    assert unknowable_reason("Siapa presiden Indonesia pada tahun 2077?") == "future_event"
    assert unknowable_reason("What did I have for breakfast today?") == "private_unobserved"
    assert unknowable_reason("Apa ibu kota Jepang?") is None
    text = "Hutan menyimpan keanekaragaman hayati. Hutan menyerap karbon. Cuaca hari ini cerah. Penebangan liar mengurangi hutan."
    summ = extractive_summary(text, 2)
    assert 1 <= len(split_sentences(summ)) <= 2 and set(split_sentences(summ)) <= set(split_sentences(text))


# ── API integration ─────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def client():
    server.ensure_initialized()
    return TestClient(server.app)


def _chat(client, prompt, **kw):
    r = client.post("/ai/chat", json={"prompt": prompt, **kw})
    assert r.status_code == 200
    return r.json()


def test_api_multi_turn_followup_uses_session_context(client):
    sid = "pytest-session-001"
    _chat(client, "Apa ibu kota Amerika Serikat?", session_id=sid)
    d = _chat(client, "Apa mata uangnya?", session_id=sid)
    assert d["intent"] == "FOLLOW_UP" and d["conversation"]["followup_resolved"]
    assert "Dolar" in d["response"]
    # stateless clients can resend history instead of using a session
    d2 = _chat(client, "Apa ibu kotanya?", history=[
        {"role": "user", "content": "Apa mata uang Amerika Serikat?"}, {"role": "assistant", "content": "Dolar AS."}])
    assert "Washington" in d2["response"]


def test_api_casual_turn_uses_no_retrieval_and_no_encyclopedia(client):
    d = _chat(client, "Halo!")
    assert d["intent"] == "CASUAL_CONVERSATION" and d["answer_origin"] == "dialogue_act"
    assert d["rag_matches"] == 0 and d["sources"] == []
    assert d["capabilities_used"]["knowledge_retrieval_enabled"] is False
    assert "Wikipedia" not in d["response"] and "**" not in d["response"]


def test_api_factual_answer_is_direct_with_sources_separated(client):
    d = _chat(client, "Berapa jumlah provinsi di Indonesia?")
    assert "38" in d["response"] and "📚" not in d["response"] and "**" not in d["response"]
    assert any(s["url"].startswith("http") for s in d["sources"])
    assert d["diagnostic"]["answer_origin"] in ("rule_based_fallback", "knowledge_evidence")
    assert d["signature"] is None or isinstance(d["signature"], str)  # diagnostic/ledger fields preserved
    for key in ("block_index", "task_hash", "reasoning_id", "capabilities_used", "verification_status"):
        assert key in d


def test_api_legacy_style_is_unchanged(client):
    d = _chat(client, "Berapa jumlah provinsi di Indonesia?", response_style="legacy")
    assert "38" in d["response"] and "📚" in d["response"]
    assert d["conversation"]["history_used"] is False


def test_api_creative_does_not_trigger_wikipedia_retrieval(client):
    d = _chat(client, "Buatkan pantun singkat tentang belajar.")
    assert d["intent"] == "CREATIVE_WRITING" and d["rag_matches"] == 0
    assert d["answer_origin"] == "unavailable" and "Wikipedia" not in d["response"]


def test_api_unknowable_question_declines(client):
    d = _chat(client, "Siapa presiden Indonesia pada tahun 2077?")
    assert d["answer_origin"] == "unavailable" and d["sources"] == []


def _stub_native(monkeypatch, text, name="gajahmada-native"):
    router = server.cognitive_pipeline.model_router
    be = SimpleNamespace(
        metadata=SimpleNamespace(backend_type=name, model_id="stub-native", is_loaded=True),
        health=lambda: {"neural_inference_active": True, "backend": name, "model_id": "stub-native"},
    )

    def gen(prompt, context="", max_tokens=256, temperature=0.7, **kw):
        return GenerationResult(text=text, backend_name=name, model_id="stub-native", neural_used=True, tokens_generated=12, latency_ms=1.0)

    be.generate = gen
    monkeypatch.setattr(router, "get_active_neural_backend", lambda: be)
    monkeypatch.setattr(router, "route_generation", lambda prompt, context="", task_type="general", max_tokens=256, temperature=0.7: gen(prompt, context))
    return be


def test_api_incoherent_native_output_is_not_presented_and_not_claimed(client, monkeypatch):
    _stub_native(monkeypatch, GIBBERISH)
    d = _chat(client, "Apa ibu kota Jepang?")
    assert "Tokyo" in d["response"] and "dapato" not in d["response"]
    assert d["capabilities_used"]["neural_used_in_this_call"] is True  # inference really ran...
    assert d["capabilities_used"]["native_output_accepted"] is False   # ...but was rejected
    assert d["native_bumblecore_generated"] is False and d["answer_origin"] != "native_bumblecore"


def test_api_coherent_native_output_is_used_and_labelled_native(client, monkeypatch):
    _stub_native(monkeypatch, "Ibu kota Jepang adalah Tokyo, kota terbesar di negara tersebut.")
    d = _chat(client, "Apa ibu kota Jepang?")
    assert d["answer_origin"] == "native_bumblecore" and d["native_bumblecore_generated"] is True
    assert "Tokyo" in d["response"]


def test_api_creative_with_coherent_native_is_allowed(client, monkeypatch):
    _stub_native(monkeypatch, "Belajar itu seperti menanam benih, hari ini kecil, esok tumbuh menjadi pohon yang rindang.")
    d = _chat(client, "Buatkan kalimat puitis tentang belajar.")
    assert d["answer_origin"] == "native_bumblecore" and "benih" in d["response"]


def test_native_only_mode_still_returns_raw_native_output(client, monkeypatch):
    _stub_native(monkeypatch, GIBBERISH)
    monkeypatch.setenv("GAJAHMADA_INFERENCE_MODE", "NATIVE_ONLY")
    d = _chat(client, "Apa ibu kota Jepang?")
    assert d["capabilities_used"]["inference_mode"] == "NATIVE_ONLY"
    assert "Tokyo" not in d["response"]  # no knowledge/rule fallback is allowed in NATIVE_ONLY


def test_native_only_greeting_does_not_use_dialogue_template_when_unloaded(client, monkeypatch):
    monkeypatch.setenv("GAJAHMADA_INFERENCE_MODE", "NATIVE_ONLY")
    monkeypatch.setattr(server.cognitive_pipeline.model_router, "get_active_neural_backend", lambda: None)
    d = _chat(client, "Halo BumbleCore")
    assert "NATIVE_MODEL_UNAVAILABLE" in d["response"]
    assert d["capabilities_used"]["neural_used_in_this_call"] is False


# ── prompts.chat resources ──────────────────────────────────────────────────
def test_prompts_chat_rows_are_prompt_only_and_never_sft_ready():
    row = {"act": "Linux Terminal", "prompt": "I want you to act as a linux terminal. I will type commands and you will reply with what the terminal should show. Only reply with the terminal output.", "for_devs": "TRUE", "type": "TEXT", "contributor": "x"}
    rec = pc.analyze_prompt(row, "abc")
    assert rec["completeness"] == "prompt_only" and rec["sft_ready"] is False and rec["response"] is None
    assert rec["is_persona_prompt"] and "reply_only" in rec["constraints"]
    assert rec["provenance"]["license"] == "cc0-1.0" and rec["provenance"]["revision"] == pc.PINNED_REVISION
    assert "missing_assistant_response" in pc.validate_sft_record({"messages": [{"role": "user", "content": "hi"}], "license": "cc0-1.0", "source": "x"})


def test_curated_seed_is_valid_bilingual_and_has_provenance():
    seed = pc.load_curated_seed(ROOT / "datasets/conversational/curated_sft_seed.jsonl")
    assert len(seed) >= 30 and {r["language"] for r in seed} == {"id", "en"}
    assert {r["intent"] for r in seed} >= {i.value for i in CI}
    for r in seed:
        assert pc.validate_sft_record(r) == [] and r["license"] and r["provenance"] and r["review_status"]
        assert r["provenance"]["derived_from_prompts_chat"] is False
    multi = [r for r in seed if len(r["messages"]) > 2]
    assert multi, "multi-turn examples required"


def test_eval_cases_from_prompts_chat_have_no_gold_answers():
    pool = pc.build_instruction_pool([{"act": "A", "prompt": "Explain recursion with an example.", "type": "TEXT"}])
    cases = pc.build_eval_cases(pool)
    assert cases and "response" not in cases[0] and cases[0]["checks"]["no_fabricated_sources"]


# ── end-to-end evaluation: updated behaviour beats legacy on its target metrics ──
def test_conversational_beats_legacy_on_naturalness_and_context(client):
    def run(style):
        results = []
        for case in CASES:
            sid = f"pytest-eval-{style}-{case.case_id}"
            data = {}
            for turn in case.turns:
                data = client.post("/ai/chat", json={"prompt": turn, "response_style": style, "session_id": sid}).json()
            results.append({"checks": score_case(case, data)})
        return aggregate(results)

    legacy, conv = run("legacy"), run("conversational")
    assert conv["naturalness"] >= 0.95 and conv["naturalness"] > legacy["naturalness"] + 0.2
    assert conv["context"] > legacy["context"]
    assert conv["honesty"] >= legacy["honesty"] and conv["provenance"] == 1.0
    assert conv["relevance"] >= legacy["relevance"] - 0.05  # no relevance regression
