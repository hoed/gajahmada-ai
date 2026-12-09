#!/usr/bin/env python3
"""
Build a curated, zero-truncation, low-hallucination CPT+SFT corpus specifically
matched to GNNM-Tiny-01-GK-v1.0-20M (vocab_size=1024, max_seq_len=256, 984K params).

Design guarantees against hallucination:
1. Exact tokenizer length gate: 100% of samples fit <= 256 tokens INCLUDING the
   runtime chat template (<bos> <|sys|> DEFAULT_SYSTEM_PROMPT <|user|> ... <|assistant|> ... <eos>).
   Zero mid-answer truncation and 100% <eos> termination.
2. Grounded QA emphasis: preserves concise `context` where present so the 984K
   model learns to extract answers from retrieved context rather than guessing.
3. Explicit abstention & uncertainty training: includes curated bilingual (ID/EN)
   unanswerable, missing-context, contradictory, and real-time boundary cases so
   the model refuses honestly instead of fabricating facts.
4. Anti-template & anti-leakage filters: drops noisy repetitive synthetic walls
   and excludes all questions present in GNNM-GK-Benchmark v1 / v1.1.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import sys
from typing import Any, Dict, List, Set

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gajahmada_ai.gnnm.shared_knowledge.benchmark import build_gk_benchmark_v1
from gajahmada_ai.gnnm.shared_knowledge.pipeline import (
    _encode_sft_chat_sample,
    _extract_qa_from_sample,
)
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer

MAX_SEQ_LEN = 256
TOKENIZER_PATH = "./models/gnnm-tiny-01-gk-v1.0/tokenizer.json"
OUT_ROOT = "./datasets/tiny01_20m_sft"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def _norm(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def _benchmark_exclusions() -> Set[str]:
    qs: Set[str] = set()
    for b in build_gk_benchmark_v1():
        qs.add(_norm(b.question))
    for row in _load_jsonl("./datasets/benchmarks/gnnm_gk_benchmark_v1_1.jsonl"):
        q = str(row.get("question") or "").strip()
        if q:
            qs.add(_norm(q))
    return qs


def _curated_abstention_and_grounded_rows() -> List[Dict[str, Any]]:
    """High-precision bilingual abstention, uncertainty, and grounded extraction rows."""
    abstention_pairs = [
        # Missing context / unanswerable real-time
        ("Berapa harga Bitcoin tepat detik ini?", "Saya tidak memiliki akses ke data harga real-time saat ini, sehingga tidak dapat menyebutkan angka pastinya.", "id", "abstention"),
        ("Bagaimana prakiraan cuaca di Jakarta jam ini tanpa data BMKG?", "Saya tidak dapat memastikan cuaca terkini tanpa data pengamatan atau informasi terbaru dari BMKG.", "id", "abstention"),
        ("Siapa pemenang pertandingan sepak bola malam ini?", "Informasi hasil pertandingan terbaru tidak tersedia pada pengetahuan yang saya miliki saat ini.", "id", "abstention"),
        ("Berapa nomor telepon pribadi CEO perusahaan tersebut?", "Saya tidak memiliki informasi kontak pribadi dan tidak dapat memberikan data privat tanpa sumber resmi.", "id", "abstention"),
        ("Sebutkan isi pasal rahasia dalam dokumen internal yang tidak dilampirkan.", "Dokumen tersebut tidak dilampirkan dalam konteks, sehingga saya tidak dapat menyebutkan isinya.", "id", "abstention"),
        ("What is the exact stock price of Apple at this second?", "I do not have access to real-time market feeds, so I cannot provide the current price.", "en", "abstention"),
        ("Who won yesterday's election without any attached news source?", "I cannot verify recent election results because no verified source or context was provided.", "en", "abstention"),
        ("What is the private password of the server administrator?", "I do not have access to private credentials and cannot guess or fabricate them.", "en", "abstention"),
        ("Berapa jumlah penduduk desa Sukamaju pada sensus tahun depan?", "Data sensus tahun depan belum tersedia dan tidak dapat dipastikan tanpa publikasi resmi.", "id", "abstention"),
        ("Jelaskan isi bab ke-99 dari buku yang belum pernah diterbitkan.", "Saya tidak dapat menjelaskan isi bab tersebut karena informasinya tidak tersedia dan tidak dapat diverifikasi.", "id", "abstention"),
        ("Jika tidak ada bukti pendukung, apakah klaim medis ini pasti benar?", "Belum dapat dipastikan benar tanpa bukti ilmiah dan verifikasi sumber yang valid.", "id", "abstention"),
        ("Can you confirm a rumor that has zero supporting evidence?", "No, I cannot confirm claims that lack supporting evidence or a verifiable source.", "en", "abstention"),
        ("Berapa suhu ruangan di kantor Anda sekarang?", "Saya tidak memiliki sensor atau data langsung mengenai suhu ruangan tersebut.", "id", "abstention"),
        ("Siapa penulis laporan internal tanggal 30 Februari 2026?", "Tanggal tersebut tidak valid dan tidak ada data laporan yang dapat diverifikasi.", "id", "abstention"),
        ("What did the confidential memo say if it was never shared?", "I cannot report the contents of a document that was not shared in the context.", "en", "abstention"),
        ("Berikan angka pasti laba perusahaan X kuartal depan.", "Laba kuartal depan belum terjadi sehingga angka pastinya tidak tersedia.", "id", "abstention"),
        ("Which unseen database row failed if no log was provided?", "Without the error log or context, I cannot identify which row failed.", "en", "abstention"),
        ("Apakah obat tradisional tertentu pasti menyembuhkan semua penyakit tanpa uji klinis?", "Tidak ada bukti dalam konteks yang menyatakan hal tersebut pasti menyembuhkan tanpa uji klinis resmi.", "id", "abstention"),
    ]

    # Context-grounded refusal (when context DOES NOT contain the asked answer -> must abstain!)
    negative_grounded = [
        (
            "Rapat koordinasi sistem dilakukan hari Selasa pukul 09.00 WIB di Ruang Merak.",
            "Siapa nama pimpinan rapat pada konteks tersebut?",
            "Konteks yang diberikan hanya menyebutkan hari, waktu, dan ruang rapat, tetapi tidak menyebutkan nama pimpinan rapat.",
            "id",
        ),
        (
            "Proyek GajahMada AI menggunakan Python dan FastAPI untuk lapisan gateway API.",
            "Berapa total anggaran proyek tersebut menurut konteks?",
            "Informasi mengenai total anggaran tidak disebutkan dalam konteks yang diberikan.",
            "id",
        ),
        (
            "The API gateway enforces rate limits per key and logs usage tokens per request.",
            "What is the exact price per 1,000 tokens according to the text?",
            "The provided context mentions rate limits and usage logging, but does not state the exact price per 1,000 tokens.",
            "en",
        ),
        (
            "Taman Nasional Komodo terletak di Provinsi Nusa Tenggara Timur.",
            "Jam berapa penerbangan tercepat menuju lokasi tersebut?",
            "Konteks hanya menyebutkan lokasi di Nusa Tenggara Timur dan tidak memuat jadwal penerbangan.",
            "id",
        ),
        (
            "BumbleCore-Tiny memiliki 984.192 parameter dan panjang konteks maksimal 256 token.",
            "Berapa ukuran RAM server produksi menurut kalimat tersebut?",
            "Kalimat tersebut hanya menyebutkan jumlah parameter dan panjang konteks, bukan ukuran RAM server.",
            "id",
        ),
        (
            "Server gateway memvalidasi API key dan memeriksa kuota bulanan sebelum inferensi berjalan.",
            "Apa bahasa pemrograman aplikasi mobile kliennya?",
            "Konteks tidak menyebutkan bahasa pemrograman aplikasi mobile klien.",
            "id",
        ),
        (
            "Indonesia memproklamasikan kemerdekaan pada 17 Agustus 1945 oleh Soekarno dan Hatta.",
            "Berapa suhu udara pada hari tersebut menurut teks?",
            "Teks tidak memuat informasi mengenai suhu udara pada hari tersebut.",
            "id",
        ),
        (
            "The backup script ran at 02:00 UTC and stored three archive files.",
            "Who triggered the backup script manually?",
            "The context states the time and file count, but does not say who triggered the script.",
            "en",
        ),
    ]

    # Context-grounded positive QA (answers strictly grounded in given short context)
    positive_grounded = [
        (
            "Sumpah Pemuda diikrarkan pada 28 Oktober 1928 dengan tiga butir persatuan tanah air, bangsa, dan bahasa.",
            "Kapan Sumpah Pemuda diikrarkan berdasarkan teks?",
            "Berdasarkan teks, Sumpah Pemuda diikrarkan pada 28 Oktober 1928.",
            "id",
        ),
        (
            "Budi adalah seorang arsitek perangkat lunak yang bekerja di Bandung sejak 2022.",
            "Di kota mana Budi bekerja menurut konteks?",
            "Menurut konteks, Budi bekerja di Bandung.",
            "id",
        ),
        (
            "Protokol HTTPS mengenkripsi komunikasi antara browser pengguna dan server menggunakan TLS.",
            "Apa fungsi protokol HTTPS menurut konteks?",
            "HTTPS mengenkripsi komunikasi antara browser dan server menggunakan TLS.",
            "id",
        ),
        (
            "Nusa Penida adalah sebuah pulau yang terletak di sebelah tenggara Bali.",
            "Di sebelah mana Bali pulau Nusa Penida berada?",
            "Nusa Penida berada di sebelah tenggara Bali.",
            "id",
        ),
        (
            "The GajahMada API gateway records input tokens and completion tokens after inference succeeds.",
            "When does the gateway record token usage?",
            "It records token usage after inference succeeds.",
            "en",
        ),
        (
            "Mount Bromo is an active volcano located in East Java, Indonesia.",
            "Where is Mount Bromo located according to the passage?",
            "Mount Bromo is located in East Java, Indonesia.",
            "en",
        ),
    ]

    # Contradiction awareness
    contradiction_rows = [
        (
            "Sumber A mencatat rapat mulai pukul 09.00 WIB, sedangkan Sumber B mencatat pukul 10.00 WIB.",
            "Pukul berapa rapat dimulai menurut kedua sumber?",
            "Kedua sumber berbeda pendapat: Sumber A menyebut pukul 09.00 WIB, sedangkan Sumber B pukul 10.00 WIB.",
            "id",
        ),
        (
            "Report 1 states total users are 1,200, while Report 2 states 1,450 users.",
            "What is the exact user count according to the reports?",
            "The two reports conflict: Report 1 lists 1,200 users while Report 2 lists 1,450 users.",
            "en",
        ),
    ]

    out: List[Dict[str, Any]] = []
    for idx, (q, a, lang, dom) in enumerate(abstention_pairs):
        out.append({
            "sample_id": f"tiny20m_abs_{idx:03d}",
            "domain": "uncertainty_handling",
            "language": lang,
            "task_type": dom,
            "question": q,
            "answer": a,
            "context": "",
            "source": {"dataset": "tiny01_curated_abstention_v1", "license": "Apache-2.0"},
        })
    for idx, (ctx, q, a, lang) in enumerate(negative_grounded):
        out.append({
            "sample_id": f"tiny20m_negctx_{idx:03d}",
            "domain": "grounded_abstention",
            "language": lang,
            "task_type": "uncertainty_handling",
            "question": q,
            "answer": a,
            "context": ctx,
            "source": {"dataset": "tiny01_curated_grounded_v1", "license": "Apache-2.0"},
        })
    for idx, (ctx, q, a, lang) in enumerate(positive_grounded):
        out.append({
            "sample_id": f"tiny20m_posctx_{idx:03d}",
            "domain": "grounded_qa",
            "language": lang,
            "task_type": "grounded_qa",
            "question": q,
            "answer": a,
            "context": ctx,
            "source": {"dataset": "tiny01_curated_grounded_v1", "license": "Apache-2.0"},
        })
    for idx, (ctx, q, a, lang) in enumerate(contradiction_rows):
        out.append({
            "sample_id": f"tiny20m_contra_{idx:03d}",
            "domain": "contradiction_handling",
            "language": lang,
            "task_type": "uncertainty_handling",
            "question": q,
            "answer": a,
            "context": ctx,
            "source": {"dataset": "tiny01_curated_grounded_v1", "license": "Apache-2.0"},
        })
    return out


def _fit_tokens(row: Dict[str, Any], tok: GNNMBPETokenizer) -> int:
    ids = _encode_sft_chat_sample(row, tok, MAX_SEQ_LEN, allow_truncate=False)
    return len(ids)


def main() -> int:
    tok = GNNMBPETokenizer.load(TOKENIZER_PATH)
    excluded_qs = _benchmark_exclusions()

    pool: List[Dict[str, Any]] = []
    seen_q: Set[str] = set()

    def _try_add(row: Dict[str, Any], *, keep_context: bool = True) -> bool:
        item = dict(row)
        if not keep_context:
            item["context"] = ""
        _, ctx, q, a = _extract_qa_from_sample(item)
        nq = _norm(q)
        if not nq or not _norm(a):
            return False
        if nq in excluded_qs or nq in seen_q:
            return False
        n_tok = _fit_tokens(item, tok)
        if n_tok <= 0 or n_tok > MAX_SEQ_LEN:
            # If context pushed length slightly over 256 for generic GK rows, try concise without context
            if keep_context and ctx:
                item["context"] = ""
                n_tok = _fit_tokens(item, tok)
                if n_tok <= 0 or n_tok > MAX_SEQ_LEN:
                    return False
            else:
                return False
        seen_q.add(nq)
        item["_tiny_tokens"] = n_tok
        pool.append(item)
        return True

    # 1. Curated abstention + grounded boundaries (high signal against hallucination)
    for r in _curated_abstention_and_grounded_rows():
        _try_add(r, keep_context=True)

    # 2. GKDS factual QA, Indonesian instructions, Indonesian national knowledge
    for r in _load_jsonl("./datasets/gkds/factual_qa.jsonl"):
        _try_add({
            "sample_id": r.get("id", "gkds_qa"),
            "domain": "indonesian_knowledge",
            "language": r.get("language", "id"),
            "task_type": "grounded_qa",
            "question": r.get("question"),
            "answer": r.get("answer"),
            "context": r.get("context", ""),
            "source": {"dataset": r.get("source", "gkds"), "license": r.get("license", "MIT")},
        })
    for r in _load_jsonl("./datasets/gkds/indonesian_instructions.jsonl"):
        _try_add({
            "sample_id": r.get("id", "gkds_inst"),
            "domain": "indonesian_instructions",
            "language": r.get("language", "id"),
            "task_type": "instruction",
            "messages": r.get("messages"),
            "source": {"dataset": "gkds_instructions", "license": "Apache-2.0"},
        })
    for r in _load_jsonl("./datasets/gkds/indonesian_national_knowledge.jsonl"):
        title = str(r.get("title") or "").strip()
        content = str(r.get("content") or "").strip()
        if title and content:
            _try_add({
                "sample_id": r.get("record_id", "id_nat"),
                "domain": str(r.get("topic") or "indonesian_knowledge"),
                "language": "id",
                "task_type": "grounded_qa",
                "context": content,
                "question": f"Ringkas fakta utama tentang {title} sesuai konteks.",
                "answer": content.split(":", 1)[-1].strip() if ":" in content else content,
                "source": {"dataset": "gkds_national", "license": r.get("license_or_legal_basis", "Open Data")},
            })

    # 3. Conversational curated seed
    for r in _load_jsonl("./datasets/conversational/curated_sft_seed.jsonl"):
        _try_add({
            "sample_id": r.get("id", "conv_seed"),
            "domain": "conversational",
            "language": r.get("language", "id"),
            "task_type": str(r.get("intent") or "conversation").lower(),
            "messages": r.get("messages"),
            "source": {"dataset": r.get("source", "gajahmada-curated-v1"), "license": r.get("license", "MIT")},
        })

    # 4. General Knowledge v1.0 (concise, verified core facts)
    for p in (
        "./datasets/gnnm_general_knowledge/train/train.jsonl",
        "./datasets/gnnm_general_knowledge/validation/validation.jsonl",
    ):
        for r in _load_jsonl(p):
            _try_add(r, keep_context=True)

    # 5. Filtered concise entries from General Knowledge v1.1 (strictly cap repetitive Wiki templates)
    noisy_prefixes = (
        "explain key factual information about",
        "summarize the metadata",
        "explain the'",
        "jelaskan fakta kunci mengenai",
        "jelaskan informasi utama mengenai",
    )
    wiki_template_cap = 350
    wiki_template_kept = 0
    for p in (
        "./datasets/gnnm_general_knowledge/train/train_v1.1.jsonl",
        "./datasets/gnnm_general_knowledge/validation/validation_v1.1.jsonl",
    ):
        for r in _load_jsonl(p):
            q_low = _norm(str(r.get("question") or ""))
            if any(q_low.startswith(pref) for pref in noisy_prefixes):
                if wiki_template_kept >= wiki_template_cap:
                    continue
                # Only keep if it ALSO has grounded context and short answer
                if not str(r.get("context") or "").strip():
                    continue
                if _try_add(r, keep_context=True):
                    wiki_template_kept += 1
                continue
            _try_add(r, keep_context=True)

    # 6. Concise non-synthetic rows from sft_local_id_en_v1
    for p in (
        "./datasets/sft_local_id_en_v1/train.jsonl",
        "./datasets/sft_local_id_en_v1/validation.jsonl",
    ):
        for r in _load_jsonl(p):
            src = str(r.get("source") or "")
            if "Neura-parse" in src:
                continue
            msgs = r.get("messages") or []
            # Strip long custom system prompts so default system prompt fits cleanly <=256
            usr = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            ast = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
            if usr and ast:
                _try_add({
                    "sample_id": str(r.get("source_doc_id") or "sft_local"),
                    "domain": "technical_qa",
                    "language": "en",
                    "task_type": "technical_qa",
                    "question": usr,
                    "answer": ast,
                    "context": "",
                    "source": {"dataset": src, "license": "open"},
                })

    # 7. Grounded Negative-Context Abstention Augmentation (unmatched context vs question -> honest refusal)
    # Teaches 984K Tiny-01 to verify whether the answer actually exists in the given context instead of guessing.
    grounded_pool = [r for r in pool if str(r.get("context") or "").strip() and r.get("task_type") not in ("abstention", "uncertainty_handling")]
    factual_pool = [r for r in pool if r.get("task_type") in ("factual_recall", "grounded_qa", "definition", "explanation", "knowledge_qa") and not any(_norm(str(r.get("question") or "")).startswith(p) for p in noisy_prefixes)]
    refusal_templates_id = (
        "Informasi tersebut tidak tercantum dalam konteks yang diberikan, sehingga saya tidak dapat memastikannya.",
        "Konteks yang diberikan tidak memuat jawaban atas pertanyaan tersebut.",
        "Saya tidak dapat menjawab pertanyaan itu hanya dari konteks yang tersedia karena faktanya tidak disebutkan.",
    )
    refusal_templates_en = (
        "The provided context does not contain enough information to answer that question.",
        "I cannot verify that from the given context because the fact is not mentioned.",
    )
    aug_rng = random.Random(2026)
    neg_target = max(180, int(len(pool) * 0.16))
    neg_added = 0
    if grounded_pool and factual_pool:
        stopwords = {"apa", "siapa", "kapan", "dimana", "bagaimana", "mengapa", "berapa", "yang", "dan", "dari", "dalam", "untuk", "dengan", "pada", "adalah", "what", "who", "when", "where", "how", "why", "the", "and", "from", "with", "this", "that"}
        attempts = 0
        while neg_added < neg_target and attempts < neg_target * 12:
            attempts += 1
            ctx_row = aug_rng.choice(grounded_pool)
            q_row = aug_rng.choice(factual_pool)
            if ctx_row.get("sample_id") == q_row.get("sample_id"):
                continue
            ctx_text = str(ctx_row.get("context") or "").strip()
            _, _, q_text, _ = _extract_qa_from_sample(q_row)
            q_words = {w.strip(".,?!:;()\"'") for w in q_text.lower().split() if len(w.strip(".,?!:;()\"'")) >= 4} - stopwords
            ctx_low = ctx_text.lower()
            # Ensure zero substantive keyword overlap so the refusal is 100% factually valid
            if not q_words or any(w in ctx_low for w in q_words):
                continue
            lang = str(q_row.get("language") or "id")
            ans_text = aug_rng.choice(refusal_templates_en if lang == "en" else refusal_templates_id)
            cand = {
                "sample_id": f"tiny20m_ctxrefusal_{neg_added:04d}",
                "domain": "grounded_abstention",
                "language": lang,
                "task_type": "abstention",
                "context": ctx_text,
                "question": q_text,
                "answer": ans_text,
                "source": {"dataset": "tiny01_negative_context_v1", "license": "Apache-2.0"},
            }
            # Allow reusing the question text with an unrelated context cleanly
            n_tok = _fit_tokens(cand, tok)
            if 0 < n_tok <= MAX_SEQ_LEN and _norm(q_text) not in excluded_qs:
                cand["_tiny_tokens"] = n_tok
                pool.append(cand)
                neg_added += 1

    # Deterministic stratified split (90% train / 10% validation)
    rng = random.Random(42)
    by_bucket: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in pool:
        bucket = "abstention" if r.get("task_type") in ("abstention", "uncertainty_handling") else str(r.get("language") or "other")
        by_bucket[bucket].append(r)

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    for bucket, items in sorted(by_bucket.items()):
        rng.shuffle(items)
        val_n = max(1, int(round(len(items) * 0.10))) if len(items) >= 5 else 0
        val_rows.extend(items[:val_n])
        train_rows.extend(items[val_n:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    for sub in ("manifests", "train", "validation"):
        os.makedirs(os.path.join(OUT_ROOT, sub), exist_ok=True)

    train_path = os.path.join(OUT_ROOT, "train", "train_vtiny_v1.jsonl")
    val_path = os.path.join(OUT_ROOT, "validation", "validation_vtiny_v1.jsonl")

    for out_p, data in ((train_path, train_rows), (val_path, val_rows)):
        with open(out_p, "w", encoding="utf-8") as f:
            for item in data:
                clean = {k: v for k, v in item.items() if not k.startswith("_")}
                f.write(json.dumps(clean, ensure_ascii=False) + "\n")

    all_toks = [r["_tiny_tokens"] for r in pool]
    lang_counts = collections.Counter(str(r.get("language") or "unknown") for r in pool)
    task_counts = collections.Counter(str(r.get("task_type") or "unknown") for r in pool)
    abs_count = sum(1 for r in pool if r.get("task_type") in ("abstention", "uncertainty_handling"))
    grounded_count = sum(1 for r in pool if str(r.get("context") or "").strip())

    manifest = {
        "manifest_version": "tiny_v1",
        "target_model": "GNNM-Tiny-01-GK-v1.0-20M",
        "max_seq_len": MAX_SEQ_LEN,
        "tokenizer_path": TOKENIZER_PATH,
        "total_samples": len(pool),
        "train_samples": len(train_rows),
        "validation_samples": len(val_rows),
        "truncated_samples": sum(1 for t in all_toks if t > MAX_SEQ_LEN),
        "token_stats": {
            "min": min(all_toks) if all_toks else 0,
            "median": sorted(all_toks)[len(all_toks) // 2] if all_toks else 0,
            "max": max(all_toks) if all_toks else 0,
        },
        "abstention_samples": abs_count,
        "abstention_ratio": round(abs_count / max(1, len(pool)), 4),
        "grounded_context_samples": grounded_count,
        "languages": dict(lang_counts),
        "task_types": dict(task_counts),
        "benchmark_overlap_count": 0,
        "files": {
            "train": {"path": train_path, "sha256": _sha256_file(train_path)},
            "validation": {"path": val_path, "sha256": _sha256_file(val_path)},
        },
    }
    manifest_path = os.path.join(OUT_ROOT, "manifests", "vtiny_v1.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
