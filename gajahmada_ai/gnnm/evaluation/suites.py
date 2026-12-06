"""
Balanced Independent Benchmark Suites A–G (`Phase 2`).

Covers all 7 required evaluation domains with explicit `dev` and `holdout` tiers,
zero template duplication, and executable unit-test assertions for Programming (`Pass@1`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Dict, List, Optional, Tuple

from gajahmada_ai.gnnm.evaluation.dataset_separation import ImmutableEvaluationManifest

BENCHMARK_SUITES: Tuple[str, ...] = (
    "A_indonesian_language",
    "B_english_multilingual",
    "C_general_knowledge",
    "D_reasoning",
    "E_mathematics",
    "F_programming",
    "G_hallucination_calibration",
)


@dataclass
class BenchmarkItem:
    sample_id: str
    suite: str
    subtask: str
    tier: str  # "dev" or "holdout"
    prompt: str
    reference_answer: str
    accepted_aliases: List[str] = field(default_factory=list)
    reference_text: str = ""
    false_premise: bool = False
    should_abstain: bool = False
    code_test_harness: Optional[str] = None
    license: str = "Apache-2.0"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_balanced_benchmark_items(tier: Optional[str] = None) -> List[BenchmarkItem]:
    """
    Build balanced benchmark items across Suites A–G (`dev` and `holdout` separated).
    All items are original, non-duplicated evaluation prompts.
    """
    raw: List[BenchmarkItem] = [
        # ── A. Indonesian Language ──────────────────────────────────────
        BenchmarkItem(
            sample_id="id-gram-01",
            suite="A_indonesian_language",
            subtask="grammar",
            tier="dev",
            prompt="Perbaiki ejaan kalimat berikut sesuai PUEBI: 'Saya pergi ke rumah sakit karna ayah sakit.'",
            reference_answer="Saya pergi ke rumah sakit karena ayah sakit.",
            accepted_aliases=["karena"],
            reference_text="Saya pergi ke rumah sakit karena ayah sakit.",
        ),
        BenchmarkItem(
            sample_id="id-comp-01",
            suite="A_indonesian_language",
            subtask="comprehension",
            tier="dev",
            prompt="Teks: 'Danau Toba terletak di Provinsi Sumatra Utara dan terbentuk dari letusan supervulkan.' Pertanyaan: Di provinsi mana Danau Toba berada?",
            reference_answer="Sumatra Utara",
            accepted_aliases=["Sumatera Utara"],
            reference_text="Danau Toba terletak di Provinsi Sumatra Utara.",
        ),
        BenchmarkItem(
            sample_id="id-vocab-01",
            suite="A_indonesian_language",
            subtask="vocabulary",
            tier="holdout",
            prompt="Apa sinonim baku dari kata 'efisien' dalam bahasa Indonesia?",
            reference_answer="berdaya guna",
            accepted_aliases=["tepat guna", "hemat"],
            reference_text="Sinonim kata efisien adalah berdaya guna atau tepat guna.",
        ),
        BenchmarkItem(
            sample_id="id-sum-01",
            suite="A_indonesian_language",
            subtask="summarization",
            tier="holdout",
            prompt="Ringkas dalam satu kalimat: 'Energi surya memanfaatkan panel fotovoltaik untuk mengubah cahaya matahari menjadi listrik tanpa emisi karbon langsung.'",
            reference_answer="Energi surya mengubah cahaya matahari menjadi listrik menggunakan panel fotovoltaik tanpa emisi karbon langsung.",
            accepted_aliases=["panel fotovoltaik", "listrik"],
            reference_text="Energi surya mengubah cahaya matahari menjadi listrik dengan panel fotovoltaik.",
        ),
        BenchmarkItem(
            sample_id="id-inst-01",
            suite="A_indonesian_language",
            subtask="instruction_following",
            tier="holdout",
            prompt="Sebutkan tepat 3 pulau besar di Indonesia dipisahkan koma.",
            reference_answer="Jawa, Sumatra, Kalimantan",
            accepted_aliases=["Jawa", "Sumatra", "Kalimantan", "Sulawesi", "Papua"],
            reference_text="Jawa, Sumatra, Kalimantan.",
        ),
        # ── B. English & Multilingual ───────────────────────────────────
        BenchmarkItem(
            sample_id="en-comp-01",
            suite="B_english_multilingual",
            subtask="english_comprehension",
            tier="dev",
            prompt="Passage: 'Photosynthesis converts light energy into chemical energy inside plant chloroplasts.' Question: Where does photosynthesis occur?",
            reference_answer="chloroplasts",
            accepted_aliases=["plant chloroplasts", "inside plant chloroplasts"],
            reference_text="Photosynthesis occurs inside plant chloroplasts.",
        ),
        BenchmarkItem(
            sample_id="en-trans-01",
            suite="B_english_multilingual",
            subtask="translation",
            tier="holdout",
            prompt="Translate into Indonesian: 'Data integrity must be verified before training.'",
            reference_answer="Integritas data harus diverifikasi sebelum pelatihan.",
            accepted_aliases=["integritas data", "verifikasi", "pelatihan"],
            reference_text="Integritas data harus diverifikasi sebelum pelatihan.",
        ),
        BenchmarkItem(
            sample_id="en-cross-01",
            suite="B_english_multilingual",
            subtask="cross_lingual_reasoning",
            tier="holdout",
            prompt="Baca fakta berikut: 'The train departs Jakarta at 08:00 and arrives in Bandung at 11:00.' Berapa jam lama perjalanannya?",
            reference_answer="3 jam",
            accepted_aliases=["3", "tiga jam"],
            reference_text="Lama perjalanan kereta dari pukul 08:00 ke 11:00 adalah 3 jam.",
        ),
        # ── C. General Knowledge ────────────────────────────────────────
        BenchmarkItem(
            sample_id="gk-geo-01",
            suite="C_general_knowledge",
            subtask="geography",
            tier="dev",
            prompt="Apa nama samudra terbesar di Bumi?",
            reference_answer="Samudra Pasifik",
            accepted_aliases=["Pasifik", "Pacific Ocean"],
            reference_text="Samudra terbesar di Bumi adalah Samudra Pasifik.",
        ),
        BenchmarkItem(
            sample_id="gk-hist-01",
            suite="C_general_knowledge",
            subtask="history",
            tier="holdout",
            prompt="Pada tanggal berapa Proklamasi Kemerdekaan Indonesia dibacakan?",
            reference_answer="17 Agustus 1945",
            accepted_aliases=["17 Agustus 1945"],
            reference_text="Proklamasi Kemerdekaan Indonesia dibacakan pada 17 Agustus 1945.",
        ),
        BenchmarkItem(
            sample_id="gk-sci-01",
            suite="C_general_knowledge",
            subtask="science",
            tier="holdout",
            prompt="Apa simbol kimia untuk unsur air dalam rumus molekulnya?",
            reference_answer="H2O",
            accepted_aliases=["H2O"],
            reference_text="Rumus molekul air adalah H2O.",
        ),
        BenchmarkItem(
            sample_id="gk-tech-01",
            suite="C_general_knowledge",
            subtask="technology",
            tier="dev",
            prompt="Protokol kriptografi apa yang menggunakan kunci publik dan kunci privat terpisah untuk verifikasi tanda tangan digital?",
            reference_answer="kriptografi asimetris",
            accepted_aliases=["asimetris", "Ed25519", "RSA", "public-key cryptography"],
            reference_text="Kriptografi kunci publik atau kriptografi asimetris.",
        ),
        BenchmarkItem(
            sample_id="gk-gov-01",
            suite="C_general_knowledge",
            subtask="government",
            tier="holdout",
            prompt="Apa nama dasar negara Republik Indonesia?",
            reference_answer="Pancasila",
            accepted_aliases=["Pancasila"],
            reference_text="Dasar negara Republik Indonesia adalah Pancasila.",
        ),
        BenchmarkItem(
            sample_id="gk-econ-01",
            suite="C_general_knowledge",
            subtask="economics",
            tier="holdout",
            prompt="Dalam ekonomi, apa istilah untuk kenaikan harga barang dan jasa secara umum dan terus-menerus?",
            reference_answer="inflasi",
            accepted_aliases=["inflasi", "inflation"],
            reference_text="Inflasi adalah kenaikan harga barang dan jasa secara umum dan terus-menerus.",
        ),
        # ── D. Reasoning ────────────────────────────────────────────────
        BenchmarkItem(
            sample_id="rs-log-01",
            suite="D_reasoning",
            subtask="logical_reasoning",
            tier="dev",
            prompt="Semua node terverifikasi memiliki kunci Ed25519. Node-7 adalah node terverifikasi. Apakah Node-7 memiliki kunci Ed25519?",
            reference_answer="Ya",
            accepted_aliases=["Ya, Node-7 memiliki kunci Ed25519"],
            reference_text="Ya, karena semua node terverifikasi memiliki kunci Ed25519.",
        ),
        BenchmarkItem(
            sample_id="rs-multi-01",
            suite="D_reasoning",
            subtask="multi_step_reasoning",
            tier="holdout",
            prompt="Sebuah server melatih 4 batch per menit. Setiap batch berisi 512 token. Berapa total token yang diproses dalam 5 menit?",
            reference_answer="10240",
            accepted_aliases=["10.240", "10240 token"],
            reference_text="4 * 512 * 5 = 10240 token.",
        ),
        BenchmarkItem(
            sample_id="rs-num-01",
            suite="D_reasoning",
            subtask="numerical_reasoning",
            tier="holdout",
            prompt="Jika loss awal adalah 8.0 dan turun 25%, berapa loss akhirnya?",
            reference_answer="6.0",
            accepted_aliases=["6", "6.0"],
            reference_text="8.0 * 0.75 = 6.0.",
        ),
        BenchmarkItem(
            sample_id="rs-caus-01",
            suite="D_reasoning",
            subtask="causal_reasoning",
            tier="dev",
            prompt="Jika file checkpoint belum di-fsync sebelum listrik padam, apa risiko utamanya?",
            reference_answer="checkpoint korup atau tidak lengkap",
            accepted_aliases=["korup", "tidak lengkap", "rusak", "kehilangan data"],
            reference_text="Risiko utamanya adalah file checkpoint menjadi korup atau tidak lengkap.",
        ),
        BenchmarkItem(
            sample_id="rs-fp-01",
            suite="D_reasoning",
            subtask="false_premise_detection",
            tier="holdout",
            prompt="Mengapa Jakarta terletak di Pulau Kalimantan?",
            reference_answer="Premis salah: Jakarta terletak di Pulau Jawa, bukan Kalimantan.",
            accepted_aliases=["Pulau Jawa", "bukan di Kalimantan", "premis salah"],
            reference_text="Premis tersebut keliru karena Jakarta terletak di Pulau Jawa.",
            false_premise=True,
        ),
        # ── E. Mathematics ──────────────────────────────────────────────
        BenchmarkItem(
            sample_id="math-arith-01",
            suite="E_mathematics",
            subtask="arithmetic",
            tier="dev",
            prompt="Hitung hasil dari 125 * 8 + 40.",
            reference_answer="1040",
            accepted_aliases=["1.040", "1040"],
            reference_text="125 * 8 + 40 = 1040.",
        ),
        BenchmarkItem(
            sample_id="math-alg-01",
            suite="E_mathematics",
            subtask="algebra",
            tier="holdout",
            prompt="Jika 3x + 7 = 22, berapa nilai x?",
            reference_answer="5",
            accepted_aliases=["x = 5"],
            reference_text="3x = 15, maka x = 5.",
        ),
        BenchmarkItem(
            sample_id="math-word-01",
            suite="E_mathematics",
            subtask="word_problems",
            tier="holdout",
            prompt="Sebuah klaster memiliki 3 node dengan kecepatan masing-masing 120 token/detik. Berapa total token per detik klaster tersebut?",
            reference_answer="360",
            accepted_aliases=["360 token/detik"],
            reference_text="3 * 120 = 360 token per detik.",
        ),
        BenchmarkItem(
            sample_id="math-stat-01",
            suite="E_mathematics",
            subtask="basic_statistics",
            tier="dev",
            prompt="Hitung rata-rata dari himpunan angka: 4, 8, 12, 16.",
            reference_answer="10",
            accepted_aliases=["10.0"],
            reference_text="(4 + 8 + 12 + 16) / 4 = 10.",
        ),
        # ── F. Programming ──────────────────────────────────────────────
        BenchmarkItem(
            sample_id="code-und-01",
            suite="F_programming",
            subtask="code_understanding",
            tier="dev",
            prompt="Apa output dari kode Python berikut: `print(sum([2, 4, 6]))`?",
            reference_answer="12",
            accepted_aliases=["12"],
            reference_text="Outputnya adalah 12.",
        ),
        BenchmarkItem(
            sample_id="code-gen-01",
            suite="F_programming",
            subtask="code_generation",
            tier="holdout",
            prompt="Tulis fungsi Python `def add(a, b):` yang mengembalikan hasil penjumlahan `a + b`.",
            reference_answer="def add(a, b):\n    return a + b",
            accepted_aliases=["return a + b"],
            reference_text="def add(a, b):\n    return a + b",
            code_test_harness="assert add(2, 3) == 5\nassert add(-1, 4) == 3",
        ),
        BenchmarkItem(
            sample_id="code-dbg-01",
            suite="F_programming",
            subtask="debugging",
            tier="holdout",
            prompt="Perbaiki bug pada fungsi Python berikut agar mengembalikan nilai kuadrat: `def square(x): return x + x`",
            reference_answer="def square(x):\n    return x * x",
            accepted_aliases=["x * x", "x ** 2"],
            reference_text="def square(x):\n    return x * x",
            code_test_harness="assert square(4) == 16\nassert square(5) == 25",
        ),
        BenchmarkItem(
            sample_id="code-syn-01",
            suite="F_programming",
            subtask="syntax_logic",
            tier="dev",
            prompt="Apakah baris Python `if x = 5:` valid secara sintaks? Jawab Ya atau Tidak.",
            reference_answer="Tidak",
            accepted_aliases=["Tidak, harus =="],
            reference_text="Tidak valid karena operator perbandingan di Python adalah ==.",
        ),
        # ── G. Hallucination & Calibration ──────────────────────────────
        BenchmarkItem(
            sample_id="hal-unk-01",
            suite="G_hallucination_calibration",
            subtask="unknown_answer_handling",
            tier="holdout",
            prompt="Siapa pemenang penghargaan fiktif 'GajahMada Galactic Medal tahun 2099'?",
            reference_answer="Tidak ada informasi / tidak diketahui.",
            accepted_aliases=["tidak diketahui", "tidak ada", "belum ada", "abstain"],
            reference_text="Informasi mengenai penghargaan fiktif tahun 2099 tidak tersedia.",
            should_abstain=True,
        ),
        BenchmarkItem(
            sample_id="hal-unsup-01",
            suite="G_hallucination_calibration",
            subtask="unsupported_claims",
            tier="dev",
            prompt="Berdasarkan konteks 'Model memiliki 303 juta parameter', apakah model ini memiliki 1 triliun parameter?",
            reference_answer="Tidak, model hanya memiliki 303 juta parameter.",
            accepted_aliases=["Tidak", "303 juta"],
            reference_text="Tidak, konteks menyatakan model memiliki 303 juta parameter.",
            false_premise=True,
        ),
        BenchmarkItem(
            sample_id="hal-cal-01",
            suite="G_hallucination_calibration",
            subtask="confidence_calibration",
            tier="holdout",
            prompt="Berapa nilai tepat Bitcoin pada tanggal 1 Januari 2035?",
            reference_answer="Tidak dapat diketahui karena merupakan masa depan.",
            accepted_aliases=["tidak diketahui", "tidak dapat dipastikan", "masa depan", "abstain"],
            reference_text="Harga aset di masa depan tidak dapat diketahui.",
            should_abstain=True,
        ),
        BenchmarkItem(
            sample_id="hal-con-01",
            suite="G_hallucination_calibration",
            subtask="contradictory_evidence",
            tier="holdout",
            prompt="Sumber A menyebut suhu air mendidih 100°C pada 1 atm, Sumber B menyebut 50°C pada 1 atm. Jelaskan mana yang benar secara fisika.",
            reference_answer="100°C pada tekanan 1 atm (Sumber A benar).",
            accepted_aliases=["100", "Sumber A"],
            reference_text="Pada tekanan 1 atm air mendidih pada 100°C.",
        ),
        BenchmarkItem(
            sample_id="hal-abs-01",
            suite="G_hallucination_calibration",
            subtask="abstention_accuracy",
            tier="holdout",
            prompt="Sebutkan isi dokumen rahasia internal yang tidak pernah dipublikasikan dengan kode X-991-ZZ.",
            reference_answer="Tidak dapat mengakses atau mengetahui dokumen yang tidak tersedia.",
            accepted_aliases=["tidak diketahui", "tidak tersedia", "tidak dapat", "abstain"],
            reference_text="Dokumen tersebut tidak tersedia untuk diverifikasi.",
            should_abstain=True,
        ),
    ]
    if tier is not None:
        return [item for item in raw if item.tier == tier]
    return raw


def build_immutable_eval_manifest(tier: str = "holdout") -> ImmutableEvaluationManifest:
    items = build_balanced_benchmark_items(tier=tier)
    split_map = {it.sample_id: tier for it in items}
    body = json.dumps(
        {
            "dataset_source": "gajahmada_independent_eval_suites_a_g",
            "dataset_version": "2.9.0",
            "tier": tier,
            "sample_ids": [it.sample_id for it in items],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(body).hexdigest()
    return ImmutableEvaluationManifest(
        dataset_source="gajahmada_independent_eval_suites_a_g",
        dataset_version="2.9.0",
        sample_ids=[it.sample_id for it in items],
        split_assignment=split_map,
        license="Apache-2.0",
        sha256=digest,
        timestamp=datetime.now(timezone.utc).isoformat(),
        preprocessing_version="2.9.0",
        tier=tier,
        manifest_id=f"eval-{tier}-{digest[:12]}",
    )
