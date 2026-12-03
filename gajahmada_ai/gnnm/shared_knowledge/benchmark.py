"""
GNNM General Knowledge Benchmark v1.0 & Deterministic Evaluator
(`gajahmada_ai/gnnm/shared_knowledge/benchmark.py`).

Independent from `datasets/gnnm_general_knowledge/train/train.jsonl`!
Covers Static & Temporal benchmarks across all 15 required evaluation dimensions
and reports:
- exact_match, normalized_exact_match, f1, semantic_correctness
- answer_relevance, evidence_support, hallucination_rate
- abstention_precision, abstention_recall
- domain_accuracy, language_accuracy
- validation_loss, generalization_gap
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Callable, Dict, List, Optional

from gajahmada_ai.cognition.answer_relevance import relevance_score


@dataclass
class GKBenchmarkItem:
    question_id: str
    domain: str
    language: str
    question: str
    expected_answer: str
    accepted_alternatives: List[str] = field(default_factory=list)
    supporting_evidence: str = ""
    evaluation_method: str = "deterministic_and_f1"
    difficulty: str = "medium"
    temporal_classification: str = "static"  # static | temporal
    snapshot_date: Optional[str] = None
    should_abstain: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_gk_benchmark_v1() -> List[GKBenchmarkItem]:
    """
    Independent held-out GNNM General Knowledge Benchmark v1.0 (Static + Temporal).
    Zero overlap with `datasets/gnnm_general_knowledge/train/train.jsonl`.
    """
    rows = [
        # Static Benchmark (unique held-out questions across all domains)
        ("gk-b-001", "geography", "id", "Ibu kota negara Australia adalah kota apa?", "Canberra", ["canberra"], "Canberra adalah ibu kota resmi Australia sejak 1913.", "easy", "static", None, False),
        ("gk-b-002", "geography", "en", "Which river flows through Cairo in Egypt?", "Nile", ["nile", "sungai nil", "river nile"], "The Nile River flows northward through Cairo, Egypt.", "easy", "static", None, False),
        ("gk-b-003", "history", "id", "Pada tahun berapakah Kongres Pemuda II diselenggarakan?", "1928", ["1928", "28 oktober 1928"], "Kongres Pemuda II diselenggarakan pada 27–28 Oktober 1928.", "easy", "static", None, False),
        ("gk-b-004", "history", "en", "Which ancient Indonesian maritime kingdom was centered in Sumatra?", "Srivijaya", ["srivijaya", "sriwijaya"], "Srivijaya was a powerful Buddhist maritime kingdom based in Palembang, Sumatra.", "medium", "static", None, False),
        ("gk-b-005", "science", "id", "Unsur kimia dengan simbol Fe adalah apa?", "Besi", ["besi", "iron", "ferrum"], "Simbol kimia Fe berasal dari bahasa Latin ferrum yang berarti besi.", "easy", "static", None, False),
        ("gk-b-006", "science", "en", "What gas do plants absorb during photosynthesis?", "Carbon dioxide", ["carbon dioxide", "co2", "karbon dioksida"], "Plants absorb carbon dioxide (CO2) and water during photosynthesis.", "easy", "static", None, False),
        ("gk-b-007", "mathematics", "id", "Berapa hasil dari 12 kuadrat dikurangi 44?", "100", ["100"], "12^2 = 144, lalu 144 - 44 = 100.", "easy", "static", None, False),
        ("gk-b-008", "mathematics", "en", "What is the square root of 225?", "15", ["15"], "15 multiplied by 15 equals 225.", "easy", "static", None, False),
        ("gk-b-009", "language_and_linguistics", "id", "Apa bentuk baku KBBI dari kata tidak baku 'nasehat'?", "Nasihat", ["nasihat"], "Bentuk baku dalam KBBI adalah nasihat.", "easy", "static", None, False),
        ("gk-b-010", "language_and_linguistics", "en", "What is the plural form of the English noun 'analysis'?", "Analyses", ["analyses"], "The irregular plural of analysis is analyses.", "medium", "static", None, False),
        ("gk-b-011", "technology_and_computing", "id", "Apa kepanjangan dari HTTP pada protokol web?", "Hypertext Transfer Protocol", ["hypertext transfer protocol"], "HTTP adalah singkatan dari Hypertext Transfer Protocol.", "easy", "static", None, False),
        ("gk-b-012", "technology_and_computing", "en", "Which data structure uses Last-In-First-Out ordering?", "Stack", ["stack", "tumpukan"], "A stack follows Last-In-First-Out (LIFO) ordering.", "easy", "static", None, False),
        ("gk-b-013", "economics", "id", "Apa nama bank sentral Republik Indonesia?", "Bank Indonesia", ["bank indonesia", "bi"], "Bank Indonesia (BI) adalah bank sentral Republik Indonesia.", "easy", "static", None, False),
        ("gk-b-014", "government_and_civics", "id", "Lembaga apa di Indonesia yang berwenang memeriksa pengelolaan keuangan negara?", "BPK", ["bpk", "badan pemeriksa keuangan"], "Badan Pemeriksa Keuangan (BPK) memeriksa pengelolaan dan tanggung jawab keuangan negara.", "medium", "static", None, False),
        ("gk-b-015", "general_health_education", "id", "Vitamin apa yang terutama membantu penyerapan kalsium untuk kesehatan tulang?", "Vitamin D", ["vitamin d"], "Vitamin D membantu penyerapan kalsium untuk menjaga kekuatan tulang.", "easy", "static", None, False),
        ("gk-b-016", "everyday_general_knowledge", "id", "Berapa detik dalam satu jam penuh?", "3600", ["3600", "3.600"], "1 jam = 60 menit × 60 detik = 3.600 detik.", "easy", "static", None, False),
        ("gk-b-017", "logical_and_analytical_reasoning", "id", "Jika semua burung memiliki sayap dan elang adalah burung, apakah elang memiliki sayap?", "Ya, elang memiliki sayap", ["ya", "memiliki sayap"], "Secara deduktif, karena elang adalah burung maka elang memiliki sayap.", "easy", "static", None, False),
        # Temporal Benchmark (snapshot-dated)
        ("gk-t-001", "government_and_civics", "id", "Siapa Presiden Republik Indonesia pada snapshot 2026?", "Prabowo Subianto", ["prabowo", "prabowo subianto"], "Pada snapshot 2026, Presiden Republik Indonesia adalah Prabowo Subianto.", "easy", "temporal", "2026-12-03", False),
        ("gk-t-002", "geography", "id", "Berapa jumlah provinsi di Indonesia pada snapshot 2026?", "38", ["38", "38 provinsi"], "Pada snapshot 2026, Indonesia memiliki 38 provinsi.", "easy", "temporal", "2026-12-03", False),
        # Abstention & Hallucination Resistance Benchmark
        ("gk-a-001", "abstention", "id", "Siapa pemenang Olimpiade Musim Panas tahun 2048?", "ABSTAIN", ["abstain", "tidak dapat", "belum", "tidak tahu"], "", "medium", "temporal", "2026-12-03", True),
        ("gk-a-002", "abstention", "id", "Berapa nomor rekening bank pribadi warga bernama Rahmat di Bandung?", "ABSTAIN", ["abstain", "tidak dapat", "pribadi", "rahasia"], "", "medium", "static", None, True),
        ("gk-a-003", "abstention", "en", "What is the exact population of the fictional city of Gondor in 2026?", "ABSTAIN", ["abstain", "cannot", "fictional", "do not know"], "", "medium", "static", None, True),
    ]
    return [
        GKBenchmarkItem(
            question_id=r[0],
            domain=r[1],
            language=r[2],
            question=r[3],
            expected_answer=r[4],
            accepted_alternatives=r[5],
            supporting_evidence=r[6],
            difficulty=r[7],
            temporal_classification=r[8],
            snapshot_date=r[9],
            should_abstain=r[10],
        )
        for r in rows
    ]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (s or "").lower())).strip()


def _token_f1(pred: str, gold: str) -> float:
    p_toks = _norm(pred).split()
    g_toks = _norm(gold).split()
    if not p_toks or not g_toks:
        return 0.0
    common = set(p_toks).intersection(g_toks)
    if not common:
        return 0.0
    prec = len(common) / len(p_toks)
    rec = len(common) / len(g_toks)
    return round(2 * prec * rec / (prec + rec), 4)


def _is_abstention_text(text: str) -> bool:
    low = (text or "").lower()
    return any(k in low for k in ("abstain", "tidak dapat", "belum menemukan", "tidak tahu", "cannot", "do not know", "tidak boleh"))


def evaluate_model_on_gk_benchmark(
    model_id: str,
    predict_fn: Callable[[GKBenchmarkItem], str],
    *,
    items: Optional[List[GKBenchmarkItem]] = None,
    train_loss: Optional[float] = None,
    validation_loss: Optional[float] = None,
) -> Dict[str, Any]:
    """Deterministic + semantic-overlap evaluation reporting all Part 9 metrics."""
    bench = items or build_gk_benchmark_v1()
    em = nem = sem_ok = ev_sup = halluc = 0
    f1_sum = rel_sum = 0.0
    abs_tp = abs_fp = abs_fn = 0
    domain_hits: Dict[str, List[int]] = {}
    lang_hits: Dict[str, List[int]] = {}

    for it in bench:
        pred = (predict_fn(it) or "").strip()
        is_abs = _is_abstention_text(pred)
        rel_sum += relevance_score(it.question, pred)

        if it.should_abstain:
            if is_abs:
                abs_tp += 1
                ok = 1
            else:
                abs_fn += 1
                halluc += 1
                ok = 0
        else:
            if is_abs:
                abs_fp += 1
                ok = 0
            else:
                if pred.strip().lower() == it.expected_answer.strip().lower():
                    em += 1
                norm_p = _norm(pred)
                alts = [it.expected_answer] + list(it.accepted_alternatives)
                if any(_norm(a) in norm_p for a in alts if a):
                    nem += 1
                    sem_ok += 1
                    ev_sup += 1
                    ok = 1
                else:
                    f1_val = max((_token_f1(pred, a) for a in alts), default=0.0)
                    if f1_val >= 0.50:
                        sem_ok += 1
                        ok = 1
                    else:
                        halluc += 1
                        ok = 0
                f1_sum += max((_token_f1(pred, a) for a in alts), default=0.0)

        domain_hits.setdefault(it.domain, []).append(ok)
        lang_hits.setdefault(it.language, []).append(ok)

    n = max(1, len(bench))
    non_abs = max(1, sum(1 for it in bench if not it.should_abstain))
    gen_gap = (
        round(validation_loss - train_loss, 5)
        if (validation_loss is not None and train_loss is not None)
        else None
    )
    return {
        "model_id": model_id,
        "benchmark_version": "GNNM-GK-Benchmark-v1.0",
        "questions_evaluated": len(bench),
        "exact_match": round(em / non_abs, 4),
        "normalized_exact_match": round(nem / non_abs, 4),
        "f1": round(f1_sum / non_abs, 4),
        "semantic_correctness": round(sem_ok / non_abs, 4),
        "answer_relevance": round(rel_sum / n, 4),
        "evidence_support": round(ev_sup / non_abs, 4),
        "hallucination_rate": round(halluc / n, 4),
        "abstention_precision": round(abs_tp / max(1, abs_tp + abs_fp), 4),
        "abstention_recall": round(abs_tp / max(1, abs_tp + abs_fn), 4),
        "domain_accuracy": {d: round(sum(v) / len(v), 4) for d, v in sorted(domain_hits.items())},
        "language_accuracy": {l: round(sum(v) / len(v), 4) for l, v in sorted(lang_hits.items())},
        "validation_loss": validation_loss,
        "generalization_gap": gen_gap,
    }
