#!/usr/bin/env python3
"""
GajahMada GNNM-BumbleCore-300M — Local Multi-Category Streaming Continuation Trainer.

Covers all 5 categories defined in `configs/bumblecore_dataset_mix.yaml` plus specialized domains:
  1. indonesian_language (34%): fineweb-2 (ind_Latn) 15%, mc4/id 9%, id_newspapers_2018 7%, cc100/id 3%
  2. multilingual        (16%): fineweb-edu 7%, opus-100 (en-id) 3%, wiki/jv 3%, wiki/su 3%
  3. reasoning           (13%): finemath-3plus 7%, gsm8k 3%, pentesting-explanations 3%
  4. knowledge           (27%): wiki/id 5%, wiki/en 2%, tydiqa 2%, bitcoin_news 2%, blockchain_qa 2%,
                                pq_crypto 2%, quantum_crypto 2%, quantum_tech 2%, quantum_ftqc 1%,
                                quantum_web 2%, osint_qa 2%, osint_tools 1%, offsec_cve 1%, cve_records 1%
  5. programming         (10%): codeparrot-clean (permissive) 6%, python_code_instructions 4%

Tuned for local GPUs (including 8 GB VRAM GTX 1070 on Windows) with:
  - Automatic `HF_HUB_DISABLE_XET=1` to avoid Windows Xet download stalls
  - Local resume support (`--resume-dir` or `--resume-local`)
  - Minimal checkpoint download (config/tokenizer/manifest + model.safetensors or model.pt)
  - Safe local export by default (use `--push` explicitly to upload to HF Hub)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import json
import lzma
import math
import os
import random
import re
import sys
import time
import unicodedata
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from gajahmada_ai.gnnm.data.huggingface.normalizer import TextNormalizer
from gajahmada_ai.gnnm.curated_sources import CURATED_TOPIC_SOURCES, license_slug
def clean_text(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").strip()


def stream_cc100_id() -> Iterator[str]:
    """Stream CC100 Indonesian (https://data.statmt.org/cc-100/id.txt.xz) as documents.

    Self-contained here (moved from the retired hf_job_train_bumblecore_id5.py)
    so the local trainer has no dependency on job scripts.
    """
    import httpx

    url = "https://data.statmt.org/cc-100/id.txt.xz"
    decompressor = lzma.LZMADecompressor()
    buf = ""
    doc_lines: List[str] = []
    with httpx.stream("GET", url, timeout=httpx.Timeout(30.0, read=120.0), follow_redirects=True) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_bytes(chunk_size=65536):
            if not chunk:
                continue
            try:
                raw = decompressor.decompress(chunk)
            except lzma.LZMAError:
                break
            if not raw:
                continue
            buf += raw.decode("utf-8", errors="ignore")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                stripped = line.strip()
                if not stripped:
                    if doc_lines:
                        doc = clean_text("\n".join(doc_lines))
                        doc_lines.clear()
                        if len(doc) >= 80:
                            yield doc
                else:
                    doc_lines.append(stripped)
                    if sum(len(x) for x in doc_lines) >= 2400:
                        doc = clean_text("\n".join(doc_lines))
                        doc_lines.clear()
                        if len(doc) >= 80:
                            yield doc


_TEXT_NORM = TextNormalizer(strip_html=True, enable_pii_redaction=True, preserve_newlines=True)
_CODE_NORM = TextNormalizer(strip_html=False, enable_pii_redaction=True, preserve_newlines=True)
_PERMISSIVE_CODE_LICENSES = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "0bsd"}
_GSM8K_CALC_RE = re.compile(r"<<[^<>]*>>")


def _clean_doc(text: str, is_code: bool = False, min_chars: int = 80) -> Optional[str]:
    norm = _CODE_NORM if is_code else _TEXT_NORM
    cleaned, diag = norm.normalize(text or "", is_code=is_code)
    if diag.get("broken_encoding") or len(cleaned) < min_chars:
        return None
    return cleaned


def _import_hf_load_dataset():
    mod = importlib.import_module("datasets")
    fn = getattr(mod, "load_dataset", None)
    if callable(fn):
        return fn
    raise ImportError(
        "Hugging Face 'datasets' package is not installed in this Python environment "
        "(resolved local './datasets/' directory instead). Install with: pip install 'datasets>=3.0.0'"
    )


def _stream_hf_text(
    repo: str,
    config_name: Optional[str],
    split: str,
    extractor: Callable[[Dict[str, Any]], Optional[str]],
) -> Iterator[str]:
    load_dataset = _import_hf_load_dataset()
    ds = (
        load_dataset(repo, config_name, split=split, streaming=True)
        if config_name
        else load_dataset(repo, split=split, streaming=True)
    )
    for row in ds:
        txt = extractor(row)
        if txt:
            yield txt


def _extract_text_field(field: str, min_chars: int = 100) -> Callable[[Dict[str, Any]], Optional[str]]:
    def _fn(row: Dict[str, Any]) -> Optional[str]:
        return _clean_doc(str(row.get(field) or ""), min_chars=min_chars)

    return _fn


def _extract_wiki(row: Dict[str, Any]) -> Optional[str]:
    title = str(row.get("title") or "").strip()
    body = str(row.get("text") or "").strip()
    raw = f"{title}\n\n{body}".strip() if title else body
    return _clean_doc(raw, min_chars=100)


def _extract_newspapers(row: Dict[str, Any]) -> Optional[str]:
    return _clean_doc(str(row.get("content") or row.get("text") or ""), min_chars=80)


def stream_opus_id() -> Iterator[str]:
    load_dataset = _import_hf_load_dataset()
    ds = load_dataset("Helsinki-NLP/opus-100", "en-id", split="train", streaming=True)
    block: List[str] = []
    flip = False
    for row in ds:
        tr = row.get("translation") or {}
        en = _clean_doc(str(tr.get("en") or ""), min_chars=12)
        id_txt = _clean_doc(str(tr.get("id") or ""), min_chars=12)
        if not en or not id_txt:
            continue
        flip = not flip
        if flip:
            block.append(f"Terjemahan Inggris ke Indonesia:\nEN: {en}\nID: {id_txt}")
        else:
            block.append(f"Terjemahan Indonesia ke Inggris:\nID: {id_txt}\nEN: {en}")
        if len(block) >= 6:
            yield "\n\n".join(block)
            block.clear()


def _extract_gsm8k(row: Dict[str, Any]) -> Optional[str]:
    q = str(row.get("question") or "").strip()
    a = _GSM8K_CALC_RE.sub("", str(row.get("answer") or "")).replace("####", "\nFinal Answer:").strip()
    if not q or not a:
        return None
    return _clean_doc(f"Math Problem:\n{q}\n\nStep-by-step Solution:\n{a}", min_chars=60)


def _extract_tydiqa(row: Dict[str, Any]) -> Optional[str]:
    row_id = str(row.get("id") or "").lower()
    if not (row_id.startswith("indonesian-") or row_id.startswith("english-")):
        return None
    title = str(row.get("title") or "").strip()
    ctx = str(row.get("context") or "").strip()
    q = str(row.get("question") or "").strip()
    ans_list = (row.get("answers") or {}).get("text") or []
    ans = str(ans_list[0]).strip() if ans_list else ""
    if not ctx or not q or not ans:
        return None
    if row_id.startswith("indonesian-"):
        doc = f"Judul: {title}\nKonteks: {ctx}\nPertanyaan: {q}\nJawaban Berbasis Konteks: {ans}"
    else:
        doc = f"Title: {title}\nContext: {ctx}\nQuestion: {q}\nGrounded Answer: {ans}"
    return _clean_doc(doc, min_chars=80)


def _extract_codeparrot(row: Dict[str, Any]) -> Optional[str]:
    lic = str(row.get("license") or "").strip().lower()
    if lic and lic not in _PERMISSIVE_CODE_LICENSES:
        return None
    path = str(row.get("path") or "module.py").strip()
    content = str(row.get("content") or "")
    if len(content) > 12000:
        content = content[:12000]
    return _clean_doc(f"# File: {path}\n{content}", is_code=True, min_chars=80)


def _extract_code_instruct(row: Dict[str, Any]) -> Optional[str]:
    inst = str(row.get("instruction") or "").strip()
    inp = str(row.get("input") or "").strip()
    out = str(row.get("output") or "").strip()
    if not inst or not out:
        return None
    parts = [f"### Instruction:\n{inst}"]
    if inp:
        parts.append(f"### Input:\n{inp}")
    parts.append(f"### Solution:\n```python\n{out}\n```")
    return _clean_doc("\n\n".join(parts), is_code=True, min_chars=60)


def _non_empty(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    return "" if s.lower() == "none" else s


def _extract_qa_pair(q_key: str, a_key: str, prefix: str = "", extra_key: str = "") -> Callable[[Dict[str, Any]], Optional[str]]:
    def _fn(row: Dict[str, Any]) -> Optional[str]:
        q = _non_empty(row.get(q_key))
        a = _non_empty(row.get(a_key))
        if not q or not a:
            return None
        parts: List[str] = []
        if prefix:
            parts.append(prefix)
        if extra_key:
            ex = _non_empty(row.get(extra_key))
            if ex:
                parts.append(f"Topic: {ex}")
        parts.append(f"Question:\n{q}\n\nAnswer:\n{a}")
        return _clean_doc("\n\n".join(parts), min_chars=60)

    return _fn


def _extract_bitcoin_news(row: Dict[str, Any]) -> Optional[str]:
    title = _non_empty(row.get("title"))
    summary = _non_empty(row.get("summary"))
    excerpt = _non_empty(row.get("excerpt"))
    body = summary if len(summary) >= len(excerpt) else excerpt
    raw = f"{title}\n\n{body}".strip() if title else body
    return _clean_doc(raw, min_chars=80)


def _extract_neura_parse(row: Dict[str, Any]) -> Optional[str]:
    parts: List[str] = []
    domain = _non_empty(row.get("domain"))
    cat = _non_empty(row.get("category"))
    if domain or cat:
        parts.append(f"Domain: {domain} | Category: {cat}".strip(" |"))
    term = _non_empty(row.get("term"))
    defn = _non_empty(row.get("definition"))
    expl = _non_empty(row.get("explanation"))
    if term and defn:
        parts.append(f"Concept: {term}\nDefinition: {defn}")
    if expl:
        parts.append(f"Explanation: {expl}")
    q = _non_empty(row.get("question"))
    a = _non_empty(row.get("answer"))
    rat = _non_empty(row.get("rationale"))
    if q and a:
        parts.append(f"Question: {q}\nAnswer: {a}")
    if rat:
        parts.append(f"Rationale: {rat}")
    inst = _non_empty(row.get("instruction"))
    out = _non_empty(row.get("output"))
    if inst and out:
        parts.append(f"Instruction: {inst}\nOutput: {out}")
    txt = _non_empty(row.get("text"))
    if txt:
        parts.append(txt)
    if not parts:
        return None
    return _clean_doc("\n\n".join(parts), min_chars=60)


def _extract_pentest_qa(row: Dict[str, Any]) -> Optional[str]:
    q = _non_empty(row.get("question"))
    ans = _non_empty(row.get("correct_choice"))
    expl = _non_empty(row.get("explanation"))
    if not q or not (ans or expl):
        return None
    doc = f"Penetration Testing Question:\n{q}\n\nAnswer: {ans}\n\nExplanation:\n{expl}".strip()
    return _clean_doc(doc, min_chars=80)


def _extract_messages_doc(row: Dict[str, Any]) -> Optional[str]:
    msgs = row.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return None
    lines: List[str] = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = _non_empty(m.get("role")).upper()
        content = _non_empty(m.get("content"))
        if role and content:
            lines.append(f"{role}: {content}")
    if len(lines) < 2:
        return None
    return _clean_doc("\n\n".join(lines), min_chars=80)


def _extract_seahelm_kalahi(row: Dict[str, Any]) -> Optional[str]:
    prompt = _non_empty(row.get("prompt"))
    best = _non_empty(row.get("best_answer"))
    cat = _non_empty(row.get("category"))
    topic = _non_empty(row.get("topic"))
    if not prompt or not best:
        return None
    header = " | ".join(p for p in (f"Category: {cat}" if cat else "", f"Topic: {topic}" if topic else "") if p)
    parts = [header] if header else []
    parts.append(f"Question:\n{prompt}")
    parts.append(f"Best Answer:\n{best}")
    return _clean_doc("\n\n".join(parts), min_chars=80)


def _extract_indommlu(row: Dict[str, Any]) -> Optional[str]:
    soal = _non_empty(row.get("soal"))
    jawaban = _non_empty(row.get("jawaban"))
    kunci = _non_empty(row.get("kunci"))
    subject = _non_empty(row.get("subject"))
    level = _non_empty(row.get("level"))
    if not soal or not kunci:
        return None
    header = " | ".join(p for p in (f"Mata Pelajaran: {subject}" if subject else "", f"Jenjang: {level}" if level else "") if p)
    parts = [header] if header else []
    parts.append(f"Pertanyaan:\n{soal}")
    if jawaban:
        parts.append(f"Pilihan Jawaban:\n{jawaban}")
    parts.append(f"Jawaban Benar: {kunci}")
    return _clean_doc("\n\n".join(parts), min_chars=80)


def _extract_osint_qa(row: Dict[str, Any]) -> Optional[str]:
    q = _non_empty(row.get("Question") or row.get("question"))
    think = _non_empty(row.get("Thinking") or row.get("thinking"))
    sol = _non_empty(row.get("Solution") or row.get("solution") or row.get("answer"))
    if not q or not sol:
        return None
    parts = [f"OSINT Question:\n{q}"]
    if think:
        parts.append(f"Analysis:\n{think}")
    parts.append(f"Answer:\n{sol}")
    return _clean_doc("\n\n".join(parts), min_chars=80)


def _extract_osint_tool(row: Dict[str, Any]) -> Optional[str]:
    name = _non_empty(row.get("name"))
    cat = _non_empty(row.get("category"))
    what = _non_empty(row.get("what"))
    limit = _non_empty(row.get("limit"))
    if not name or not what:
        return None
    parts = [f"OSINT Tool: {name}"]
    if cat:
        parts.append(f"Category: {cat}")
    parts.append(f"Capabilities: {what}")
    if limit:
        parts.append(f"Limitations: {limit}")
    return _clean_doc("\n".join(parts), min_chars=60)


def _extract_cve_record(row: Dict[str, Any]) -> Optional[str]:
    meta = row.get("cveMetadata") or {}
    cont = row.get("containers") or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    if isinstance(cont, str):
        try:
            cont = json.loads(cont)
        except Exception:
            cont = {}
    cna = cont.get("cna") if isinstance(cont, dict) else {}
    if not isinstance(cna, dict):
        return None
    cve_id = _non_empty(meta.get("cveId") if isinstance(meta, dict) else "")
    descs = cna.get("descriptions") or []
    desc_text = ""
    for d in descs:
        if isinstance(d, dict) and _non_empty(d.get("value")):
            desc_text = _non_empty(d.get("value"))
            break
    if not desc_text:
        return None
    affected_list = cna.get("affected") or []
    products = [
        f"{_non_empty(a.get('vendor'))} {_non_empty(a.get('product'))}".strip()
        for a in affected_list[:3]
        if isinstance(a, dict)
    ]
    prod_str = ", ".join(p for p in products if p)
    parts = [f"Vulnerability Advisory {cve_id}".strip()]
    if prod_str:
        parts.append(f"Affected Products: {prod_str}")
    parts.append(f"Description: {desc_text}")
    return _clean_doc("\n".join(parts), min_chars=60)


def _extract_bitcoin_yahoo_news(row: Dict[str, Any]) -> Optional[str]:
    title = _non_empty(row.get("title"))
    body = _non_empty(row.get("article_text"))
    if not body:
        return None
    raw = f"{title}\n\n{body}".strip() if title else body
    return _clean_doc(raw, min_chars=120)


def _extract_tourism_destination(row: Dict[str, Any]) -> Optional[str]:
    dest = _non_empty(row.get("destination"))
    desc = _non_empty(row.get("description"))
    if not dest or not desc:
        return None
    province = _non_empty(row.get("province"))
    dtype = _non_empty(row.get("type"))
    best_time = _non_empty(row.get("best_time"))
    ticket = _non_empty(row.get("ticket_range"))
    parts = [f"Destinasi wisata {dest}"]
    loc_bits = ", ".join(b for b in (province, f"tipe {dtype}" if dtype else "") if b)
    if loc_bits:
        parts.append(f"Lokasi: {loc_bits}")
    parts.append(desc)
    if best_time:
        parts.append(f"Waktu terbaik berkunjung: {best_time}")
    if ticket:
        parts.append(f"Informasi tiket: {ticket}")
    return _clean_doc("\n".join(parts), min_chars=60)


DATASET_STREAMS: Dict[str, Dict[str, Any]] = {
    # 1. Indonesian Language (0.34)
    "fineweb2_id": {
        "category": "indonesian_language",
        "weight": 0.15,
        "dataset_id": "HuggingFaceFW/fineweb-2",
        "config": "ind_Latn",
        "factory": lambda: _stream_hf_text("HuggingFaceFW/fineweb-2", "ind_Latn", "train", _extract_text_field("text", 100)),
    },
    "cc100_id": {
        "category": "indonesian_language",
        "weight": 0.03,
        "dataset_id": "https://data.statmt.org/cc-100/id.txt.xz",
        "factory": stream_cc100_id,
    },
    "mc4_id": {
        "category": "indonesian_language",
        "weight": 0.09,
        "dataset_id": "allenai/c4",
        "config": "id",
        "factory": lambda: _stream_hf_text("allenai/c4", "id", "train", _extract_text_field("text", 80)),
    },
    "id_newspapers": {
        "category": "indonesian_language",
        "weight": 0.07,
        "dataset_id": "community-datasets/id_newspapers_2018",
        "factory": lambda: _stream_hf_text("community-datasets/id_newspapers_2018", None, "train", _extract_newspapers),
    },
    # 2. Multilingual EN & Nusantara (0.16)
    "fineweb_edu": {
        "category": "multilingual",
        "weight": 0.07,
        "dataset_id": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "factory": lambda: _stream_hf_text("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", _extract_text_field("text", 120)),
    },
    "opus_id": {
        "category": "multilingual",
        "weight": 0.03,
        "dataset_id": "Helsinki-NLP/opus-100",
        "config": "en-id",
        "factory": stream_opus_id,
    },
    "wiki_jv": {
        "category": "multilingual",
        "weight": 0.03,
        "dataset_id": "wikimedia/wikipedia",
        "config": "20231101.jv",
        "factory": lambda: _stream_hf_text("wikimedia/wikipedia", "20231101.jv", "train", _extract_wiki),
    },
    "wiki_su": {
        "category": "multilingual",
        "weight": 0.03,
        "dataset_id": "wikimedia/wikipedia",
        "config": "20231101.su",
        "factory": lambda: _stream_hf_text("wikimedia/wikipedia", "20231101.su", "train", _extract_wiki),
    },
    "sea_pile": {
        "category": "multilingual",
        "weight": 0.05,
        "dataset_id": "aisingapore/SEA-PILE-v1",
        "factory": lambda: _stream_hf_text("aisingapore/SEA-PILE-v1", None, "train", _extract_text_field("text", 120)),
    },
    "seahelm_kalahi": {
        "category": "multilingual",
        "weight": 0.02,
        "dataset_id": "aisingapore/kalahi",
        "factory": lambda: _stream_hf_text("aisingapore/kalahi", None, "train", _extract_seahelm_kalahi),
    },
    # 3. Reasoning, Math & Security Analysis (0.13)
    "finemath": {
        "category": "reasoning",
        "weight": 0.07,
        "dataset_id": "HuggingFaceTB/finemath",
        "config": "finemath-3plus",
        "factory": lambda: _stream_hf_text("HuggingFaceTB/finemath", "finemath-3plus", "train", _extract_text_field("text", 120)),
    },
    "gsm8k": {
        "category": "reasoning",
        "weight": 0.03,
        "dataset_id": "openai/gsm8k",
        "config": "main",
        "factory": lambda: _stream_hf_text("openai/gsm8k", "main", "train", _extract_gsm8k),
    },
    "pentest_qa": {
        "category": "reasoning",
        "weight": 0.03,
        "dataset_id": "theelderemo/pentesting-explanations",
        "factory": lambda: _stream_hf_text("theelderemo/pentesting-explanations", None, "train", _extract_pentest_qa),
    },
    "indommlu": {
        "category": "reasoning",
        "weight": 0.04,
        "dataset_id": "ahmedselhady/IndoMMLU",
        "factory": lambda: _stream_hf_text("ahmedselhady/IndoMMLU", None, "train", _extract_indommlu),
    },
    # 4. Knowledge, Bitcoin, Blockchain, Cryptography, OSINT, CVE & Quantum (0.27)
    "wiki_id": {
        "category": "knowledge",
        "weight": 0.05,
        "dataset_id": "wikimedia/wikipedia",
        "config": "20231101.id",
        "factory": lambda: _stream_hf_text("wikimedia/wikipedia", "20231101.id", "train", _extract_wiki),
    },
    "wiki_en": {
        "category": "knowledge",
        "weight": 0.02,
        "dataset_id": "wikimedia/wikipedia",
        "config": "20231101.en",
        "factory": lambda: _stream_hf_text("wikimedia/wikipedia", "20231101.en", "train", _extract_wiki),
    },
    "tydiqa": {
        "category": "knowledge",
        "weight": 0.02,
        "dataset_id": "google-research-datasets/tydiqa",
        "config": "secondary_task",
        "factory": lambda: _stream_hf_text("google-research-datasets/tydiqa", "secondary_task", "train", _extract_tydiqa),
    },
    "bitcoin_news": {
        "category": "knowledge",
        "weight": 0.02,
        "dataset_id": "khaihernlow/bitcoin-news-articles-text-corpora",
        "factory": lambda: _stream_hf_text("khaihernlow/bitcoin-news-articles-text-corpora", None, "train", _extract_bitcoin_news),
    },
    "blockchain_qa": {
        "category": "knowledge",
        "weight": 0.02,
        "dataset_id": "jinhyeook/Crypto_Blockchain_QA_SFT",
        "factory": lambda: _stream_hf_text("jinhyeook/Crypto_Blockchain_QA_SFT", None, "train", _extract_qa_pair("input", "output", "Domain: Crypto & Blockchain")),
    },
    "pq_crypto": {
        "category": "knowledge",
        "weight": 0.02,
        "dataset_id": "AYI-NEDJIMI/post-quantum-crypto-en",
        "factory": lambda: _stream_hf_text("AYI-NEDJIMI/post-quantum-crypto-en", None, "train", _extract_qa_pair("question", "answer", "Domain: Post-Quantum Cryptography", "category")),
    },
    "quantum_crypto": {
        "category": "knowledge",
        "weight": 0.02,
        "dataset_id": "Neura-parse/quantum-cryptography-and-post-quantum-security",
        "factory": lambda: _stream_hf_text("Neura-parse/quantum-cryptography-and-post-quantum-security", None, "train", _extract_neura_parse),
    },
    "quantum_tech": {
        "category": "knowledge",
        "weight": 0.02,
        "dataset_id": "Neura-parse/quantum-computing",
        "factory": lambda: _stream_hf_text("Neura-parse/quantum-computing", None, "train", _extract_neura_parse),
    },
    "quantum_ftqc": {
        "category": "knowledge",
        "weight": 0.01,
        "dataset_id": "Neura-parse/fault-tolerant-quantum-computing",
        "factory": lambda: _stream_hf_text("Neura-parse/fault-tolerant-quantum-computing", None, "train", _extract_neura_parse),
    },
    "quantum_web": {
        "category": "knowledge",
        "weight": 0.02,
        "dataset_id": "Lambent/quantum-computing-2048-fineweb-sample",
        "factory": lambda: _stream_hf_text("Lambent/quantum-computing-2048-fineweb-sample", None, "train", _extract_text_field("text", 120)),
    },
    "osint_qa": {
        "category": "knowledge",
        "weight": 0.02,
        "dataset_id": "aab20abdullah/OSINT",
        "factory": lambda: _stream_hf_text("aab20abdullah/OSINT", None, "train", _extract_osint_qa),
    },
    "osint_tools": {
        "category": "knowledge",
        "weight": 0.01,
        "dataset_id": "Ghongha007/ai-for-osint",
        "factory": lambda: _stream_hf_text("Ghongha007/ai-for-osint", None, "train", _extract_osint_tool),
    },
    "offsec_cve": {
        "category": "knowledge",
        "weight": 0.01,
        "dataset_id": "PentesterFlow/OffsecCyber",
        "factory": lambda: _stream_hf_text("PentesterFlow/OffsecCyber", None, "train", _extract_messages_doc),
    },
    "cve_records": {
        "category": "knowledge",
        "weight": 0.01,
        "dataset_id": "sarag9618/CVE_26052024",
        "factory": lambda: _stream_hf_text("sarag9618/CVE_26052024", None, "train", _extract_cve_record),
    },
    # 5. Programming & Code (0.10)
    "codeparrot": {
        "category": "programming",
        "weight": 0.06,
        "dataset_id": "codeparrot/codeparrot-clean",
        "factory": lambda: _stream_hf_text("codeparrot/codeparrot-clean", None, "train", _extract_codeparrot),
    },
    "code_instruct": {
        "category": "programming",
        "weight": 0.04,
        "dataset_id": "iamtarun/python_code_instructions_18k_alpaca",
        "factory": lambda: _stream_hf_text("iamtarun/python_code_instructions_18k_alpaca", None, "train", _extract_code_instruct),
    },
    # --- Supplemental topic sources share a 30% raw-weight budget. ---
    "bitcoin_news_yahoo": {
        "category": "knowledge",
        "weight": 0.05,
        "dataset_id": "edaschau/bitcoin_news",
        "factory": lambda: _stream_hf_text("edaschau/bitcoin_news", None, "train", _extract_bitcoin_yahoo_news),
    },
    "tourism_id": {
        "category": "tourism",
        "weight": 0.05,
        "dataset_id": "LorthGyu/indonesian-tourism",
        "factory": lambda: _stream_hf_text("LorthGyu/indonesian-tourism", None, "train", _extract_tourism_destination),
    },
    "cyber_controls": {
        "category": "knowledge",
        "weight": 0.05,
        "dataset_id": "nuhmanpk/cybersecurity-controls-instructions",
        "factory": lambda: _stream_hf_text("nuhmanpk/cybersecurity-controls-instructions", None, "train", _extract_messages_doc),
    },
}

def _stream_hf_jsonl_license(
    repo_id: str,
    revision: str,
    file_path: str,
    license_filter: str,
) -> Iterator[str]:
    import httpx

    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{file_path}"
    with httpx.stream(
        "GET",
        url,
        timeout=httpx.Timeout(30.0, read=120.0),
        follow_redirects=True,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            row = json.loads(line)
            if str(row.get("license") or "").strip() != license_filter:
                continue
            cleaned = _clean_doc(str(row.get("text") or ""), min_chars=80)
            if cleaned:
                yield cleaned


for _source in CURATED_TOPIC_SOURCES:
    _license_total = sum(group[1] for group in _source["license_groups"])
    _assigned_weight = 0.0
    for _index, (_license_filter, _row_count, _expected_license) in enumerate(_source["license_groups"]):
        _repo_id = _source["repo_id"]
        _revision = _source["revision"]
        _file_path = "data/chunks_train.jsonl"
        _source_url = f"https://huggingface.co/datasets/{_repo_id}/blob/{_revision}/{_file_path}"
        _stream_key = f"{license_slug(_repo_id.split('/', 1)[1])}_{license_slug(_license_filter)}"
        _weight = (
            _source["slot_weight"] - _assigned_weight
            if _index == len(_source["license_groups"]) - 1
            else _source["slot_weight"] * _row_count / _license_total
        )
        _assigned_weight += _weight
        _dataset_id = f"{_repo_id}#license={license_slug(_license_filter)}"
        DATASET_STREAMS[_stream_key] = {
            "category": _source["category"],
            "weight": _weight,
            "dataset_id": _dataset_id,
            "hf_repo_id": _repo_id,
            "revision": _revision,
            "file_path": _file_path,
            "source_url": _source_url,
            "license_filter": _license_filter,
            "expected_license_identifier": _expected_license,
            "source_record_count": _row_count,
            "config": f"license={_license_filter}",
            "factory": lambda repo_id=_repo_id, revision=_revision, file_path=_file_path, license_filter=_license_filter: (
                _stream_hf_jsonl_license(repo_id, revision, file_path, license_filter)
            ),
        }


def get_approved_training_datasets(
    stream_keys: List[str],
    registry: Any,
    source_tokens: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    from gajahmada_ai.gnnm.governance import DatasetGovernanceError, filter_approved_stream_keys

    stream_dataset_ids = {
        key: str(metadata.get("dataset_id") or "")
        for key, metadata in DATASET_STREAMS.items()
    }
    approved_sources = filter_approved_stream_keys(stream_keys, registry, stream_dataset_ids)
    if approved_sources != stream_keys:
        rejected = [key for key in stream_keys if key not in set(approved_sources)]
        raise DatasetGovernanceError(
            "TRAINING_MANIFEST_SOURCE_NOT_ELIGIBLE",
            f"Cannot manifest streams that are not currently eligible: {rejected}",
        )

    total_weight = sum(float(DATASET_STREAMS[key]["weight"]) for key in stream_keys)
    datasets = []
    for stream_key in stream_keys:
        stream = DATASET_STREAMS[stream_key]
        dataset_id = stream_dataset_ids[stream_key]
        source = registry.get_source(dataset_id)
        if source is None:
            raise DatasetGovernanceError(
                "TRAINING_MANIFEST_SOURCE_MISSING",
                f"Registry source '{dataset_id}' disappeared while building the training manifest.",
            )
        if stream.get("revision") and (
            source["version"] != stream["revision"]
            or int(source["record_count"]) != int(stream["source_record_count"])
            or source["source_url"] != stream["source_url"]
            or (
                stream.get("expected_license_identifier")
                and source["license_identifier"] != stream["expected_license_identifier"]
            )
        ):
            raise DatasetGovernanceError(
                "TRAINING_MANIFEST_SOURCE_SNAPSHOT_MISMATCH",
                f"Registry record '{dataset_id}' does not match the pinned dataset revision/filter.",
            )
        datasets.append({
            "stream": stream_key,
            "dataset_id": dataset_id,
            "hf_repo_id": stream.get("hf_repo_id") or dataset_id,
            "dataset_name": source["dataset_name"],
            "source_url": source["source_url"],
            "version": source["version"],
            "manifest_version": int(source["manifest_version"]),
            "file_path": stream.get("file_path"),
            "license_filter": stream.get("license_filter"),
            "source_record_count": int(source["record_count"]),
            "dataset_hash": source["dataset_hash"],
            "license_identifier": source["license_identifier"],
            "approval_status": source["approval_status"],
            "technical_status": source["technical_status"],
            "approved_by": source["reviewer"],
            "reviewed_at": source["review_timestamp"],
            "config": stream.get("config"),
            "split": "train",
            "category": stream["category"],
            "sampling_weight": float(stream["weight"]),
            "effective_sampling_weight": float(stream["weight"]) / total_weight,
            "tokens_processed": int(source_tokens.get(stream_key, 0)) if source_tokens is not None else None,
        })
    return datasets


def training_manifest_sha256(training_datasets: List[Dict[str, Any]]) -> str:
    manifest_sources = [
        {key: value for key, value in dataset.items() if key != "tokens_processed"}
        for dataset in training_datasets
    ]
    canonical = json.dumps(manifest_sources, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def summarize_training_mix(stream_keys: List[str]) -> Dict[str, Any]:
    raw_weight_total = sum(float(DATASET_STREAMS[key]["weight"]) for key in stream_keys)
    category_weights: Dict[str, float] = {}
    for key in stream_keys:
        stream = DATASET_STREAMS[key]
        category = str(stream["category"])
        category_weights[category] = category_weights.get(category, 0.0) + float(stream["weight"])
    return {
        "raw_weight_total": raw_weight_total,
        "category_shares": {
            category: weight / raw_weight_total
            for category, weight in sorted(category_weights.items())
        } if raw_weight_total else {},
    }


class MultiCategoryStreamingMixer:
    """Weighted, fault-tolerant streaming mixer covering all 5 BumbleCore categories."""

    def __init__(
        self,
        seed: int = 42,
        only_sources: Optional[List[str]] = None,
        forbidden_doc_hashes: Optional[set[str]] = None,
    ):
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        selected = only_sources or list(DATASET_STREAMS.keys())
        self.streams = {k: DATASET_STREAMS[k] for k in selected}
        self.iters: Dict[str, Optional[Iterator[str]]] = {k: None for k in self.streams}
        self.doc_counts: Dict[str, int] = {k: 0 for k in self.streams}
        self._pending_skip_docs: Dict[str, int] = {k: 0 for k in self.streams}
        self.error_counts: Dict[str, int] = {k: 0 for k in self.streams}
        self.seen_hashes: set[str] = set()
        # Contamination firewall: hashes of held-out validation/test documents never enter training
        self.forbidden_doc_hashes: set[str] = set(forbidden_doc_hashes or set())

    def _next_from(self, name: str) -> Optional[str]:
        for _ in range(3):
            try:
                if self.iters[name] is None:
                    print(f"[DATA] Opening stream: {name} ({self.streams[name]['category']})", flush=True)
                    it = iter(self.streams[name]["factory"]())
                    skip_n = int(self._pending_skip_docs.get(name, 0))
                    if skip_n > 0:
                        for _s in range(skip_n):
                            try:
                                next(it)
                            except StopIteration:
                                it = iter(self.streams[name]["factory"]())
                        self._pending_skip_docs[name] = 0
                    self.iters[name] = it
                return next(self.iters[name])  # type: ignore[arg-type]
            except StopIteration:
                print(f"[DATA] Stream exhausted, restarting: {name}", flush=True)
                self.iters[name] = None
            except Exception as exc:
                self.error_counts[name] += 1
                print(f"[DATA][WARN] Stream {name} error #{self.error_counts[name]}: {exc}", flush=True)
                self.iters[name] = None
                if self.error_counts[name] >= 5:
                    return None
        return None

    def next_document(self) -> Tuple[str, str]:
        names = list(self.streams.keys())
        while True:
            active = [n for n in names if self.error_counts[n] < 5]
            if not active:
                raise RuntimeError("All dataset streams failed.")
            weights = [self.streams[n]["weight"] for n in active]
            chosen = self.rng.choices(active, weights=weights, k=1)[0]
            txt = self._next_from(chosen)
            if not txt:
                continue
            full_sha = hashlib.sha256(txt.strip().encode("utf-8", errors="ignore")).hexdigest()
            if full_sha in self.forbidden_doc_hashes:
                continue
            h = hashlib.sha256(txt[:1024].encode("utf-8", errors="ignore")).hexdigest()[:16]
            if h in self.seen_hashes or h in self.forbidden_doc_hashes:
                continue
            if len(self.seen_hashes) > 400_000:
                self.seen_hashes.clear()
            self.seen_hashes.add(h)
            self.doc_counts[chosen] += 1
            return chosen, txt


class CategoryTokenPacker:
    """Packs variable-length documents into exact (seq_len + 1) token sequences with state recovery."""

    def __init__(self, mixer: MultiCategoryStreamingMixer, tokenizer: Any, seq_len: int):
        self.mixer = mixer
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.eos_id = int(tokenizer.eos_id)
        self.buf: List[int] = []
        self.sequences_emitted: int = 0
        self.source_tokens: Dict[str, int] = {k: 0 for k in mixer.streams}
        self.category_tokens: Dict[str, int] = {
            "indonesian_language": 0,
            "multilingual": 0,
            "reasoning": 0,
            "knowledge": 0,
            "programming": 0,
        }

    def get_recovery_state(self) -> Dict[str, Any]:
        from gajahmada_ai.gnnm.recovery import serialize_python_rng

        return {
            "loader_type": "CategoryTokenPacker",
            "dataset_stream_offsets": {
                "per_stream_doc_counts": dict(self.mixer.doc_counts),
                "residual_token_buffer": [int(t) for t in self.buf],
                "sequences_emitted": int(self.sequences_emitted),
                "source_tokens": dict(self.source_tokens),
                "category_tokens": dict(self.category_tokens),
                "seen_hashes_sample": sorted(list(self.mixer.seen_hashes))[:16384],
            },
            "sampler_state": {
                "seed": int(self.mixer.seed),
                "mixer_rng_state": serialize_python_rng(self.mixer.rng.getstate()),
                "seq_len": int(self.seq_len),
            },
            "dataloader_state": {
                "restorable": True,
                "mode": "multi_stream_doc_offset_and_packer_buffer",
            },
        }

    def load_recovery_state(self, state: Dict[str, Any]) -> None:
        from gajahmada_ai.gnnm.recovery import deserialize_python_rng

        off = state.get("dataset_stream_offsets") or {}
        smp = state.get("sampler_state") or {}
        for k, cnt in (off.get("per_stream_doc_counts") or {}).items():
            if k in self.mixer.doc_counts:
                self.mixer.doc_counts[k] = int(cnt)
                self.mixer._pending_skip_docs[k] = int(cnt)
        self.buf = [int(t) for t in (off.get("residual_token_buffer") or [])]
        self.sequences_emitted = int(off.get("sequences_emitted") or 0)
        for k, v in (off.get("source_tokens") or {}).items():
            if k in self.source_tokens:
                self.source_tokens[k] = int(v)
        for k, v in (off.get("category_tokens") or {}).items():
            self.category_tokens[k] = int(v)
        self.mixer.seen_hashes = set(off.get("seen_hashes_sample") or [])
        if smp.get("mixer_rng_state"):
            self.mixer.rng.setstate(deserialize_python_rng(smp["mixer_rng_state"]))

    def next_sequence(self) -> List[int]:
        need = self.seq_len + 1
        while len(self.buf) < need:
            src, doc = self.mixer.next_document()
            ids = self.tokenizer.encode(doc, add_bos=False, add_eos=False)
            if not ids:
                continue
            ids.append(self.eos_id)
            self.buf.extend(ids)
            self.source_tokens[src] += len(ids)
            cat = self.mixer.streams[src]["category"]
            self.category_tokens[cat] = self.category_tokens.get(cat, 0) + len(ids)
        seq = self.buf[:need]
        self.buf = self.buf[need:]
        self.sequences_emitted += 1
        return seq


def build_disjoint_validation_sequences(
    tokenizer: Any,
    seq_len: int,
    val_seqs_count: int,
    val_jsonl_path: Optional[str] = None,
) -> Tuple[List[List[int]], set[str], str]:
    """
    Build deterministic held-out validation sequences from a strictly separate validation
    corpus (NEVER from the training `CategoryTokenPacker` / `MultiCategoryStreamingMixer`).
    Returns `(val_seqs, forbidden_hashes_for_training_mixer, val_manifest_sha256)`.
    """
    candidates = [p for p in [
        val_jsonl_path,
        os.path.join(REPO_ROOT, "datasets", "gkds", "gkds_curated_corpus.jsonl"),
        os.path.join(REPO_ROOT, "datasets", "benchmarks", "gkds_heldout_benchmark_560.jsonl"),
    ] if p and os.path.isfile(p)]

    docs: List[str] = []
    forbidden_hashes: set[str] = set()
    hasher = hashlib.sha256()
    for cpath in candidates:
        with open(cpath, "r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                txt = str(obj.get("text") or obj.get("prompt") or obj.get("question") or "").strip()
                ans = str(obj.get("reference_answer") or obj.get("expected_answer") or "").strip()
                combined = f"{txt}\n{ans}".strip() if ans else txt
                if len(combined) < 24:
                    continue
                docs.append(combined)
                full_h = hashlib.sha256(combined.encode("utf-8", errors="ignore")).hexdigest()
                prefix_h = hashlib.sha256(combined[:1024].encode("utf-8", errors="ignore")).hexdigest()[:16]
                forbidden_hashes.add(full_h)
                forbidden_hashes.add(prefix_h)
                hasher.update(full_h.encode("ascii"))

    if not docs:
        raise RuntimeError("Cannot build independent validation split: no held-out validation corpus found.")

    need = seq_len + 1
    eos_id = int(tokenizer.eos_id)
    token_buf: List[int] = []
    val_seqs: List[List[int]] = []
    idx = 0
    while len(val_seqs) < val_seqs_count:
        doc = docs[idx % len(docs)]
        idx += 1
        ids = tokenizer.encode(doc, add_bos=True, add_eos=True)
        if not ids:
            continue
        token_buf.extend(ids)
        if token_buf[-1] != eos_id:
            token_buf.append(eos_id)
        while len(token_buf) >= need and len(val_seqs) < val_seqs_count:
            val_seqs.append(token_buf[:need])
            token_buf = token_buf[need:]
    return val_seqs, forbidden_hashes, hasher.hexdigest()


def evaluate_val_loss(
    model: Any,
    val_seqs: List[List[int]],
    device: Any,
    micro_batch: int = 1,
    amp_dtype: Any = None,
) -> float:
    torch = importlib.import_module("torch")
    if amp_dtype is None:
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    model.eval()
    total_loss = 0.0
    total_batches = 0
    with torch.no_grad():
        for i in range(0, len(val_seqs), micro_batch):
            batch = val_seqs[i : i + micro_batch]
            if not batch:
                continue
            t = torch.tensor(batch, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, loss = model(t[:, :-1], targets=t[:, 1:])
            total_loss += float(loss.item())
            total_batches += 1
    model.train()
    return round(total_loss / max(total_batches, 1), 5)


def _checkpoint_progress(src_dir: str) -> Tuple[int, int]:
    prev_global_step = 0
    prev_tokens = 0
    manifest_path = os.path.join(src_dir, "artifact_manifest.json")
    checkpoint_manifest_path = os.path.join(src_dir, "checkpoint_manifest.json")
    metrics_path = os.path.join(src_dir, "metrics.json")
    run_meta_path = os.path.join(src_dir, "run_metadata.json")
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as mf:
            prov = (json.load(mf).get("training_provenance") or {})
        prev_global_step = int(prov.get("global_step") or 0)
        prev_tokens = int(prov.get("actual_tokens_processed") or 0)
    elif os.path.isfile(checkpoint_manifest_path):
        with open(checkpoint_manifest_path, "r", encoding="utf-8") as mf:
            checkpoint_manifest = json.load(mf)
        prev_global_step = int(checkpoint_manifest.get("global_step") or 0)
        if os.path.isfile(metrics_path):
            with open(metrics_path, "r", encoding="utf-8") as mf:
                metrics = json.load(mf)
            prev_tokens = int(metrics.get("actual_tokens_processed") or 0)
    elif os.path.isfile(run_meta_path):
        with open(run_meta_path, "r", encoding="utf-8") as rf:
            run_meta = json.load(rf)
        prev_global_step = int(run_meta.get("global_step") or 0)
        prev_tokens = int(run_meta.get("actual_tokens_processed") or 0)
    return prev_global_step, prev_tokens


def _resolve_hf_write_token() -> Optional[str]:
    """Return HF_TOKEN env var or cached huggingface_hub login token."""
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    try:
        get_token = getattr(importlib.import_module("huggingface_hub"), "get_token", None)
        cached = (get_token() or "").strip() if callable(get_token) else ""
        return cached or None
    except Exception:
        return None


def _use_hf_recovery_repo() -> bool:
    """Private `<repo-id>-recovery` dataset repo is OFF by default so zero extra HF dataset repos are created."""
    flag = os.environ.get("BUMBLECORE_USE_HF_RECOVERY_REPO", "").strip().lower()
    if flag in ("1", "true", "yes"):
        return True
    if flag in ("0", "false", "no"):
        return False
    return bool(os.environ.get("BUMBLECORE_RECOVERY_REPO_ID", "").strip())


def _resolve_local_candidate_dir(cand: str) -> Optional[Tuple[str, int, bool]]:
    """Resolve a flat or snapshot-only local checkpoint directory into `(resolved_dir, global_step, exact_resumable)`."""
    if not cand or not os.path.isdir(cand):
        return None
    if (
        os.path.isfile(os.path.join(cand, "latest_checkpoint.json"))
        or os.path.isfile(os.path.join(cand, "checkpoint_manifest.json"))
        or os.path.isdir(os.path.join(cand, "_snapshots"))
    ):
        try:
            from gajahmada_ai.gnnm.recovery import AtomicCheckpointManager

            resolved = AtomicCheckpointManager(cand).resolve_recoverable_checkpoint(allow_fallback=True)
            r_dir = str(resolved["resolved_dir"])
            manifest = resolved.get("manifest") or {}
            step, _ = _checkpoint_progress(r_dir)
            step = max(step, int(manifest.get("global_step") or 0))
            exact = bool(
                manifest.get("exact_resumable")
                and os.path.isfile(os.path.join(r_dir, "trainer_state.pt"))
                and os.path.isfile(os.path.join(r_dir, "stream_state.json"))
            )
            return r_dir, step, exact
        except Exception:
            pass
    has_weights = os.path.isfile(os.path.join(cand, "model.safetensors")) or os.path.isfile(os.path.join(cand, "model.pt"))
    if os.path.isfile(os.path.join(cand, "config.json")) and has_weights:
        step, _ = _checkpoint_progress(cand)
        exact = os.path.isfile(os.path.join(cand, "trainer_state.pt")) and os.path.isfile(os.path.join(cand, "stream_state.json"))
        return cand, step, exact
    return None


def resolve_checkpoint_source(args: argparse.Namespace) -> str:
    """Resolve local resume directory or download latest recovery/base checkpoint from Hugging Face Hub."""
    if args.resume_dir:
        explicit = _resolve_local_candidate_dir(args.resume_dir)
        if explicit is not None:
            print(f"[INIT] Resuming from explicit checkpoint directory: {explicit[0]} (step={explicit[1]:,})", flush=True)
            return explicit[0]

    local_best: Optional[Tuple[str, int, bool]] = None
    if args.resume_local:
        for cand in (
            os.path.join(args.work_dir, "checkpoint_latest"),
            os.path.join(args.work_dir, "export_latest"),
            os.path.join("runs", "bumblecore_id5", "export_latest"),
        ):
            resolved_cand = _resolve_local_candidate_dir(cand)
            if resolved_cand is not None:
                if local_best is None or (resolved_cand[2], resolved_cand[1]) > (local_best[2], local_best[1]):
                    local_best = resolved_cand

        token = _resolve_hf_write_token() if getattr(args, "push", True) else None
        if token and _use_hf_recovery_repo():
            _hub_mod = importlib.import_module("huggingface_hub")
            HfApi = _hub_mod.HfApi
            hf_hub_download = getattr(_hub_mod, "hf_hub_download", None)
            snapshot_download = _hub_mod.snapshot_download
            RepositoryNotFoundError = importlib.import_module("huggingface_hub.errors").RepositoryNotFoundError
            from gajahmada_ai.gnnm.recovery import AtomicCheckpointManager

            recovery_repo_id = os.environ.get("BUMBLECORE_RECOVERY_REPO_ID", "").strip() or f"{args.repo_id}-recovery"
            api = HfApi(token=token)
            try:
                files = api.list_repo_files(repo_id=recovery_repo_id, repo_type="dataset")
            except RepositoryNotFoundError:
                api.create_repo(
                    repo_id=recovery_repo_id,
                    repo_type="dataset",
                    private=True,
                    exist_ok=True,
                )
                info = api.repo_info(repo_id=recovery_repo_id, repo_type="dataset")
                if not bool(getattr(info, "private", False)):
                    raise RuntimeError(
                        f"Recovery repository {recovery_repo_id} must be private."
                    )
                print(
                    "[RECOVERY] No recovery repository existed; created a private repository for this run.",
                    flush=True,
                )
                files = []
            else:
                info = api.repo_info(repo_id=recovery_repo_id, repo_type="dataset")
                if not bool(getattr(info, "private", False)):
                    raise RuntimeError(
                        f"Recovery repository {recovery_repo_id} must be private."
                    )
            has_recovery = any(
                name in {"latest_checkpoint.json", "checkpoint_manifest.json"}
                or name.startswith("_snapshots/step_")
                for name in files
            )
            if has_recovery:
                recovery_dir = os.path.join(args.work_dir, "hf_recovery")
                remote_ptr: Dict[str, Any] = {}
                if callable(hf_hub_download) and "latest_checkpoint.json" in files:
                    try:
                        ptr_path = hf_hub_download(
                            repo_id=recovery_repo_id,
                            filename="latest_checkpoint.json",
                            repo_type="dataset",
                            local_dir=recovery_dir,
                            token=token,
                        )
                        with open(ptr_path, "r", encoding="utf-8") as pf:
                            remote_ptr = json.load(pf) or {}
                    except Exception:
                        remote_ptr = {}

                remote_step = int(remote_ptr.get("global_step") or 0)
                inference_step = 0
                if callable(hf_hub_download) and remote_step > 0:
                    try:
                        inf_man_path = hf_hub_download(
                            repo_id=args.repo_id,
                            filename="artifact_manifest.json",
                            repo_type="model",
                            local_dir=os.path.join(args.work_dir, "hf_inf_probe"),
                            token=token,
                        )
                        with open(inf_man_path, "r", encoding="utf-8") as imf:
                            inf_prov = (json.load(imf) or {}).get("training_provenance") or {}
                        inference_step = int(inf_prov.get("global_step") or 0)
                    except Exception:
                        inference_step = 0

                if (
                    local_best is not None
                    and local_best[2]
                    and remote_step > 0
                    and local_best[1] >= max(remote_step, inference_step)
                ):
                    print(
                        f"[INIT] Local exact checkpoint (step={local_best[1]:,}) >= HF recovery "
                        f"(step={remote_step:,}); resuming from {local_best[0]}",
                        flush=True,
                    )
                    return local_best[0]

                if inference_step > remote_step and (local_best is None or inference_step > local_best[1]):
                    print(
                        f"[RECOVERY][WARN] Public inference repo {args.repo_id} (step={inference_step:,}) is ahead "
                        f"of {recovery_repo_id} (step={remote_step:,}); using newer inference weights to avoid rollback.",
                        flush=True,
                    )
                    local_best = None
                else:
                    if local_best is not None and remote_step > local_best[1]:
                        print(
                            f"[RECOVERY] HF recovery (step={remote_step:,}) is newer than local checkpoint "
                            f"(step={local_best[1]:,}); syncing latest progress from {recovery_repo_id} ...",
                            flush=True,
                        )
                    else:
                        print(f"[RECOVERY] Downloading full checkpoint from {recovery_repo_id} ...", flush=True)

                    snap_rel = str(remote_ptr.get("snapshot_relpath") or "").replace("\\", "/").strip("/")
                    dl_kwargs: Dict[str, Any] = {
                        "repo_id": recovery_repo_id,
                        "repo_type": "dataset",
                        "local_dir": recovery_dir,
                        "token": token,
                    }
                    if snap_rel and any(f.startswith(f"{snap_rel}/") for f in files):
                        dl_kwargs["allow_patterns"] = [
                            "latest_checkpoint.json",
                            "run_metadata.json",
                            "checkpoint_manifest.json",
                            f"{snap_rel}/*",
                        ]
                    snapshot_download(**dl_kwargs)
                    resolved = AtomicCheckpointManager(recovery_dir).resolve_recoverable_checkpoint(
                        allow_fallback=True
                    )
                    manifest = resolved.get("manifest") or {}
                    if not manifest.get("exact_resumable"):
                        raise RuntimeError(
                            f"HF recovery checkpoint at {recovery_repo_id} is not exact-resumable; "
                            "refusing to restart from inference-only weights."
                        )
                    print(
                        f"[RECOVERY] Verified full checkpoint at global_step={manifest.get('global_step')}.",
                        flush=True,
                    )
                    return str(resolved["resolved_dir"])

        if local_best is not None and token and not _use_hf_recovery_repo():
            try:
                _hub_mod = importlib.import_module("huggingface_hub")
                hf_hub_download = getattr(_hub_mod, "hf_hub_download", None)
                if callable(hf_hub_download):
                    inf_man_path = hf_hub_download(
                        repo_id=args.repo_id,
                        filename="artifact_manifest.json",
                        repo_type="model",
                        local_dir=os.path.join(args.work_dir, "hf_inf_probe"),
                        token=token,
                    )
                    with open(inf_man_path, "r", encoding="utf-8") as imf:
                        inf_prov = (json.load(imf) or {}).get("training_provenance") or {}
                    inference_step = int(inf_prov.get("global_step") or 0)
                    if inference_step > local_best[1]:
                        print(
                            f"[INIT] Public model repo {args.repo_id} (step={inference_step:,}) is newer than "
                            f"local checkpoint (step={local_best[1]:,}); syncing latest weights from Hub ...",
                            flush=True,
                        )
                        local_best = None
            except Exception:
                pass

        if local_best is not None:
            print(f"[INIT] Resuming from local checkpoint directory: {local_best[0]} (step={local_best[1]:,})", flush=True)
            return local_best[0]

    snapshot_download = importlib.import_module("huggingface_hub").snapshot_download
    src_dir = os.path.join(args.work_dir, "hf_source")
    hf_tok = _resolve_hf_write_token()
    print(f"[INIT] Downloading base checkpoint from {args.repo_id} ...", flush=True)
    snapshot_download(
        repo_id=args.repo_id,
        local_dir=src_dir,
        token=hf_tok,
        allow_patterns=["config.json", "tokenizer.json", "artifact_manifest.json", "model.safetensors"],
    )
    if not os.path.isfile(os.path.join(src_dir, "model.safetensors")):
        snapshot_download(
            repo_id=args.repo_id,
            local_dir=src_dir,
            token=hf_tok,
            allow_patterns=["model.pt"],
        )
    return src_dir


def export_checkpoint(
    *,
    model: Any,
    cfg: Any,
    tokenizer: Any,
    repo_id: str,
    work_dir: str,
    global_step: int,
    session_steps: int,
    total_tokens_processed: int,
    val_loss: float,
    source_tokens: Dict[str, int],
    category_tokens: Dict[str, int],
    doc_counts: Dict[str, int],
    selected_stream_keys: List[str],
    dataset_registry: Any,
    optimizer: Optional[Any] = None,
    scaler: Optional[Any] = None,
    scheduler_state: Optional[Dict[str, Any]] = None,
    packer: Optional[CategoryTokenPacker] = None,
    val_manifest_sha256: str = "",
    base_checkpoint_sha256: str = "FROM_SCRATCH",
    push: bool = False,
    export_inference: bool = True,
) -> Dict[str, Any]:
    training_datasets = get_approved_training_datasets(
        selected_stream_keys,
        dataset_registry,
        source_tokens,
    )
    training_manifest_hash = training_manifest_sha256(training_datasets)

    torch = importlib.import_module("torch")
    from gajahmada_ai.gnnm.bumblecore.export import (
        export_inference_artifact,
        verify_export_import_parity,
        verify_export_tensor_parity_lowmem,
    )
    from gajahmada_ai.gnnm.recovery import (
        CHECKPOINT_SCHEMA_VERSION,
        AtomicCheckpointManager,
        atomic_write_json,
        capture_all_rng_states,
        compute_architecture_fingerprint,
    )

    ckpt_dir = os.path.join(work_dir, "checkpoint_latest")
    # Optional override so the (re-creatable) inference export can live on fast local disk
    # (e.g. /content on Colab) instead of consuming Google Drive quota.
    export_dir = os.environ.get("BUMBLECORE_EXPORT_DIR", "").strip() or os.path.join(work_dir, "export_latest")
    keep_last_n = max(1, int(os.environ.get("BUMBLECORE_KEEP_LAST_N", "3") or 3))
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(export_dir, exist_ok=True)

    cpu_sd = {k: v.detach().to("cpu") for k, v in model.state_dict().items()}
    arch_fp = compute_architecture_fingerprint(cfg, cpu_sd)
    stream_state = packer.get_recovery_state() if packer is not None else None
    scaler_enabled = bool(scaler is not None and scaler.is_enabled())

    trainer_state: Optional[Dict[str, Any]] = None
    if optimizer is not None:
        trainer_state = {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state": dict(scheduler_state or {}),
            "grad_scaler": {"enabled": scaler_enabled, "state_dict": scaler.state_dict() if scaler_enabled else {}},
            "scaler_state_dict": scaler.state_dict() if scaler_enabled else None,
            "global_step": int(global_step),
            "tokens_consumed": int(total_tokens_processed),
            "rng_states": capture_all_rng_states(),
            "architecture_fingerprint": arch_fp,
            "resolved_provenance": {
                "dataset_manifest_sha256": training_manifest_hash,
                "base_checkpoint_sha256": base_checkpoint_sha256,
            },
        }

    run_meta = {
        "stage": "pretraining",
        "smoke_mode": False,
        "global_step": int(global_step),
        "actual_steps": int(session_steps),
        "actual_tokens_processed": int(total_tokens_processed),
        "val_loss": float(val_loss),
        "validation_metrics": {
            "val_loss": float(val_loss),
            "validation_split_sha256": val_manifest_sha256,
            "disjoint_from_training_mixer": True,
        },
        "dataset_mix_local_5cat": {
            "category_tokens": category_tokens,
            "source_tokens": source_tokens,
            "source_documents": doc_counts,
            "effective_mix": summarize_training_mix(selected_stream_keys),
        },
        "training_datasets": training_datasets,
        "training_manifest_sha256": training_manifest_hash,
        "dataset_manifest_sha256": training_manifest_hash,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    has_full_state = trainer_state is not None and stream_state is not None
    item_flags = {
        "model_state_dict": True,
        "model_config": True,
        "tokenizer_files_and_config": True,
        "vocabulary_metadata": True,
        "optimizer_state": has_full_state,
        "scheduler_state": has_full_state,
        "grad_scaler_state": has_full_state,
        "global_step": True,
        "epoch_or_stream_position": has_full_state,
        "tokens_processed": True,
        "gradient_accumulation_state": has_full_state,
        "rng_states": has_full_state,
        "dataset_stream_offsets": has_full_state,
        "sampler_state": has_full_state,
        "dataloader_state": has_full_state,
        "training_config": has_full_state,
        "dataset_manifest_hash": True,
        "base_checkpoint_hash": True,
        "architecture_fingerprint": True,
        "checkpoint_version_and_timestamp": True,
    }

    sync_root = os.environ.get("BUMBLECORE_SYNC_ROOT", "1").strip() != "0"
    mgr = AtomicCheckpointManager(ckpt_dir, keep_last_n=keep_last_n)
    print(
        f"[CKPT] Saving atomic recovery snapshot for global_step={global_step:,} "
        "(model, optimizer, RNG, and stream state) ...",
        flush=True,
    )
    ckpt_manifest = mgr.save_atomic_checkpoint(
        global_step=global_step,
        model_state_dict=cpu_sd,
        cfg=cfg,
        tokenizer=tokenizer,
        trainer_state=trainer_state,
        stream_state=stream_state,
        metrics=run_meta,
        item_completeness=item_flags,
        provenance={
            "dataset_manifest_sha256": training_manifest_hash,
            "base_checkpoint_sha256": base_checkpoint_sha256,
        },
        architecture_fingerprint=arch_fp,
        export_safetensors=False,
        sync_root=sync_root,
    )
    print(f"[CKPT] Atomic recovery snapshot committed at global_step={global_step:,}.", flush=True)
    del cpu_sd
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    atomic_write_json(os.path.join(ckpt_dir, "run_metadata.json"), run_meta)

    api = None
    if push:
        HfApi = importlib.import_module("huggingface_hub").HfApi
        api = HfApi(token=_resolve_hf_write_token())
    if push and _use_hf_recovery_repo():
        recovery_repo_id = (
            os.environ.get("BUMBLECORE_RECOVERY_REPO_ID", "").strip()
            or f"{repo_id}-recovery"
        )
        print(
            f"[RECOVERY][HUB] Uploading committed full checkpoint to {recovery_repo_id} "
            f"before inference export (step {global_step:,}) ...",
            flush=True,
        )
        try:
            api.create_repo(
                repo_id=recovery_repo_id,
                repo_type="dataset",
                exist_ok=True,
                private=True,
            )
            snaps_root = os.path.join(ckpt_dir, "_snapshots")
            retained_snaps = (
                {name for name in os.listdir(snaps_root) if name.startswith("step_")}
                if os.path.isdir(snaps_root)
                else set()
            )
            stale_patterns: List[str] = []
            if hasattr(api, "list_repo_files") and retained_snaps:
                try:
                    remote_files = api.list_repo_files(repo_id=recovery_repo_id, repo_type="dataset")
                    stale_snaps = {
                        parts[1]
                        for rf in remote_files
                        if rf.startswith("_snapshots/step_")
                        and len((parts := rf.split("/"))) >= 3
                        and parts[1] not in retained_snaps
                    }
                    stale_patterns = [f"_snapshots/{snap}/*" for snap in sorted(stale_snaps)]
                except Exception:
                    stale_patterns = []

            upload_kwargs: Dict[str, Any] = {
                "repo_id": recovery_repo_id,
                "repo_type": "dataset",
                "folder_path": ckpt_dir,
                "commit_message": f"Full recovery checkpoint (step {global_step:,})",
            }
            if stale_patterns:
                upload_kwargs["delete_patterns"] = stale_patterns

            for attempt in range(1, 4):
                try:
                    api.upload_folder(**upload_kwargs)
                    print(f"[RECOVERY][HUB] Full checkpoint uploaded to {recovery_repo_id}.", flush=True)
                    if (
                        os.environ.get("BUMBLECORE_AUTO_SQUASH_HISTORY", "1").strip() != "0"
                        and hasattr(api, "super_squash_history")
                    ):
                        try:
                            api.super_squash_history(
                                repo_id=recovery_repo_id,
                                repo_type="dataset",
                                commit_message=f"Squash recovery history (step {global_step:,})",
                            )
                        except Exception as sq_exc:
                            print(f"[RECOVERY][HUB][WARN] History squash skipped: {sq_exc}", flush=True)
                    break
                except Exception as exc:
                    print(
                        f"[RECOVERY][HUB][WARN] Upload attempt {attempt}/3 failed: "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    if attempt < 3:
                        time.sleep(15 * attempt)
            else:
                print(
                    "[RECOVERY][HUB][ERROR] Full checkpoint was not persisted remotely; "
                    "keep this runtime and local work directory until a successful sync.",
                    flush=True,
                )
        except Exception as exc:
            print(
                f"[RECOVERY][HUB][ERROR] Could not prepare recovery repo {recovery_repo_id}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

    if not export_inference:
        return ckpt_manifest

    export_source_dir = ckpt_dir
    if not sync_root:
        resolved_ckpt = mgr.resolve_recoverable_checkpoint(allow_fallback=True)
        export_source_dir = resolved_ckpt["resolved_dir"]

    print("[CKPT] Building inference artifact from the committed snapshot ...", flush=True)
    manifest = export_inference_artifact(
        source_checkpoint_dir=export_source_dir,
        export_dir=export_dir,
        repo_id=repo_id,
        training_metadata=run_meta,
        require_trained=True,
    )
    print("[CKPT] Verifying inference artifact tensor parity ...", flush=True)
    if os.environ.get("BUMBLECORE_FULL_PARITY", "0").strip() == "1":
        parity = verify_export_import_parity(export_source_dir, export_dir)
    else:
        parity = verify_export_tensor_parity_lowmem(export_source_dir, export_dir)
    gc.collect()
    if not parity.get("parity_verified"):
        raise RuntimeError(f"Export parity verification failed: {parity}")

    if push:
        msg = (
            f"Continue pretraining BumbleCore-300M 5-category mix "
            f"(step {global_step:,}, {total_tokens_processed:,} tokens, val_loss={val_loss:.5f})"
        )
        print(f"[HUB] Uploading verified bundle to {repo_id}: {msg}", flush=True)
        # Upload failures must never kill training: the full recovery checkpoint is already saved.
        for attempt in range(1, 4):
            try:
                api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=export_dir, commit_message=msg)
                print(f"[HUB] Upload OK (attempt {attempt}).", flush=True)
                if (
                    os.environ.get("BUMBLECORE_AUTO_SQUASH_HISTORY", "1").strip() != "0"
                    and hasattr(api, "super_squash_history")
                ):
                    try:
                        api.super_squash_history(
                            repo_id=repo_id,
                            repo_type="model",
                            commit_message=msg,
                        )
                    except Exception as sq_exc:
                        print(f"[HUB][WARN] History squash skipped: {sq_exc}", flush=True)
                break
            except Exception as exc:  # network / rate-limit / Hub errors
                print(f"[HUB][WARN] Upload attempt {attempt}/3 failed: {type(exc).__name__}: {exc}", flush=True)
                if attempt < 3:
                    time.sleep(15 * attempt)
        else:
            print("[HUB][WARN] Upload skipped for this checkpoint; training continues.", flush=True)
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BumbleCore-300M Local 5-Category Streaming Trainer")
    p.add_argument("--repo-id", default="Hoedhud/GNNM_bumblecore_300m")
    p.add_argument("--resume-dir", default=None, help="Explicit local checkpoint/export directory to resume from.")
    p.add_argument("--resume-local", action="store_true", help="Auto-resume from local work-dir or runs/bumblecore_id5/export_latest.")
    p.add_argument("--val-jsonl", default=None, help="Optional held-out validation JSONL path (strictly disjoint from training mixer).")
    p.add_argument("--target-tokens", type=int, default=2_000_000)
    p.add_argument(
        "--until-total-tokens",
        type=int,
        default=None,
        help="Optional cumulative token target (e.g. 163840000 for 5%% of 3.28B); overrides --target-tokens.",
    )
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr", type=float, default=3.0e-5)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--val-seqs", type=int, default=16)
    p.add_argument("--save-every-steps", type=int, default=25, help="(superseded by --push-every-steps; kept for compatibility)")
    p.add_argument("--log-every-steps", type=int, default=1)
    p.add_argument("--work-dir", default=os.path.join("runs", "bumblecore_local"))
    p.add_argument(
        "--push",
        dest="push",
        action="store_true",
        default=True,
        help="Push checkpoints to --repo-id every --push-every-steps steps and at each 10%%-of-target milestone (default ON per 2026-12-11 policy; requires HF_TOKEN).",
    )
    p.add_argument("--no-push", dest="push", action="store_false", help="Disable HF uploads (offline runs only).")
    p.add_argument("--push-every-steps", type=int, default=25, help="Upload interval in steps (policy: 25).")
    p.add_argument("--dry-run-check", action="store_true", help="Verify imports & stream definitions only.")
    p.add_argument("--probe-streams", action="store_true", help="Fetch 1 document from each configured stream and exit.")
    return p.parse_args()


def assert_windows_host() -> None:
    """Training policy (owner, 2026-12-11): LOCAL BumbleCore training runs ONLY on Windows.

    All other training (Linux servers, HF Jobs, macOS, containers) is forbidden.
    Non-Windows training must go through the Google Colab script instead
    (scripts/colab_train_bumblecore_300m.py / notebooks/colab_train_bumblecore_300m.ipynb).
    """
    import platform

    if platform.system() != "Windows":
        raise RuntimeError(
            "TRAINING_HOST_FORBIDDEN: local BumbleCore training is restricted to Windows hosts "
            f"(detected {platform.system()}). Use "
            "scripts/colab_train_bumblecore_300m.py on Google Colab for GPU training instead."
        )


def main() -> int:
    assert_windows_host()
    args = parse_args()
    if args.probe_streams:
        failures = []
        for name, meta in DATASET_STREAMS.items():
            try:
                doc = next(iter(meta["factory"]()))
            except StopIteration:
                failures.append(name)
                print(f"[PROBE][EMPTY] {name:<20} yielded no usable documents.", flush=True)
                continue
            except Exception as exc:
                failures.append(name)
                print(f"[PROBE][FAIL] {name:<20} {type(exc).__name__}: {exc}", flush=True)
                continue
            print(f"[PROBE][OK] {name:<20} ({meta['category']:<19}) len={len(doc):>5}", flush=True)
        if failures:
            print(f"[PROBE] {len(failures)} stream(s) failed: {', '.join(failures)}", flush=True)
            return 2
        return 0

    from gajahmada_ai.gnnm.governance import DatasetGovernanceRegistry, filter_approved_stream_keys

    dataset_registry = DatasetGovernanceRegistry(require_postgres=True)
    stream_dataset_ids = {
        key: str(metadata.get("dataset_id") or "")
        for key, metadata in DATASET_STREAMS.items()
    }
    selected_sources = filter_approved_stream_keys(
        list(DATASET_STREAMS),
        dataset_registry,
        stream_dataset_ids,
    )
    mix_summary = summarize_training_mix(selected_sources)
    if args.dry_run_check:
        print(
            f"[DRY-RUN] PostgreSQL registry approved {len(selected_sources)}/{len(DATASET_STREAMS)} streams.",
            flush=True,
        )
        print(f"[DRY-RUN] Training ready: {'YES' if selected_sources else 'NO'}", flush=True)
        if selected_sources:
            print(
                f"[DRY-RUN] Effective category shares: "
                f"{ {key: round(value, 4) for key, value in mix_summary['category_shares'].items()} }",
                flush=True,
            )
        else:
            print(
                "[DRY-RUN][NOT READY] No stream has completed registry validation and human approval. "
                "This check did not start training; approve at least one eligible stream before running the training cell.",
                flush=True,
            )
        return 0
    if not selected_sources:
        raise RuntimeError(
            "TRAINING_BLOCKED: the Supabase governance registry has no eligible streams. "
            "Register sources, complete technical validation, and record human approval before training."
        )

    training_lease = None
    if args.push:
        token = _resolve_hf_write_token()
        if not token:
            raise RuntimeError(
                "HF_TOKEN or a cached Hugging Face write token is required. "
                "Training is stopped before starting so checkpoints cannot be lost."
            )
        if os.environ.get("BUMBLECORE_USE_HF_TRAINING_LOCK", "0").strip().lower() in ("1", "true", "yes"):
            import atexit
            from scripts.hf_training_lease import HuggingFaceTrainingLease

            training_lease = HuggingFaceTrainingLease.acquire(args.repo_id, token)
            atexit.register(training_lease.release)
            print(
                f"[TRAINING-LEASE] Exclusive checkpoint writer lease acquired for {args.repo_id}.",
                flush=True,
            )

    torch = importlib.import_module("torch")
    from gajahmada_ai.gnnm.config import GNNMConfig
    from gajahmada_ai.gnnm.model import GNNMTransformer
    from gajahmada_ai.gnnm.recovery import AtomicCheckpointManager, restore_all_rng_states, sha256_file
    from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for BumbleCore-300M training (policy 2026-12-11: "
            "local training = Windows + NVIDIA GPU only; if this machine has no GPU, "
            "use Google Colab instead: notebooks/colab_train_bumblecore_300m.ipynb)."
        )

    device = torch.device("cuda")
    # T4 / V100 (compute capability < 8.0) only emulate bf16 and run it very slowly
    # (observed ~580 tok/s on Colab T4); use fp16 + GradScaler there.
    cc_major = torch.cuda.get_device_capability(0)[0]
    use_bf16 = bool(cc_major >= 8 and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    print(
        f"[GPU] {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB | "
        f"PyTorch: {torch.__version__} | Precision: {'bf16' if use_bf16 else 'fp16+GradScaler'}",
        flush=True,
    )

    os.makedirs(args.work_dir, exist_ok=True)
    src_dir = resolve_checkpoint_source(args)
    if os.path.isfile(os.path.join(src_dir, "checkpoint_manifest.json")) or os.path.isdir(os.path.join(src_dir, "_snapshots")):
        resolved_ckpt = AtomicCheckpointManager(src_dir).resolve_recoverable_checkpoint(allow_fallback=True)
        src_dir = resolved_ckpt["resolved_dir"]

    cfg = GNNMConfig.load(os.path.join(src_dir, "config.json"))
    cfg.gradient_checkpointing = True
    if args.seq_len > int(cfg.max_seq_len):
        raise ValueError(f"--seq-len ({args.seq_len}) exceeds model max_seq_len ({cfg.max_seq_len})")
    tokenizer = GNNMBPETokenizer.load(os.path.join(src_dir, "tokenizer.json"))

    prev_global_step, prev_tokens = _checkpoint_progress(src_dir)

    print(
        f"[INIT] Loaded {cfg.name} ({cfg.estimate_parameters():,} params) | "
        f"Resuming from global_step={prev_global_step:,}, tokens={prev_tokens:,}",
        flush=True,
    )

    session_target_tokens = int(args.target_tokens)
    if args.until_total_tokens is not None:
        session_target_tokens = max(0, int(args.until_total_tokens) - prev_tokens)
        print(
            f"[PLAN] Cumulative target={int(args.until_total_tokens):,} tok "
            f"({100.0 * int(args.until_total_tokens) / 3_276_800_000:.2f}% of 3.28B) | "
            f"Remaining={session_target_tokens:,} tok",
            flush=True,
        )
        if session_target_tokens <= 0:
            print("[DONE] Cumulative token target already reached. Nothing to train.", flush=True)
            return 0

    model = GNNMTransformer(cfg)
    st_path = os.path.join(src_dir, "model.safetensors")
    pt_path = os.path.join(src_dir, "model.pt")
    if os.path.isfile(st_path):
        load_file = importlib.import_module("safetensors.torch").load_file
        sd = load_file(st_path)
        base_ckpt_sha = sha256_file(st_path)
    else:
        sd = torch.load(pt_path, map_location="cpu", weights_only=True)
        base_ckpt_sha = sha256_file(pt_path)
    model.load_state_dict(sd, strict=True)
    del sd
    gc.collect()
    model.to(device)
    model.train()

    tokens_per_step = args.micro_batch_size * args.grad_accum * args.seq_len
    total_steps = max(1, math.ceil(session_target_tokens / tokens_per_step))
    total_horizon_steps = prev_global_step + total_steps
    print(
        f"[PLAN] Target={session_target_tokens:,} tok | Tokens/step={tokens_per_step:,} | "
        f"Steps={total_steps:,} (global {prev_global_step} -> {total_horizon_steps})",
        flush=True,
    )

    print(f"[DATA] Building strictly disjoint held-out validation set ({args.val_seqs} sequences) ...", flush=True)
    val_seqs, forbidden_val_hashes, val_manifest_sha256 = build_disjoint_validation_sequences(
        tokenizer, seq_len=args.seq_len, val_seqs_count=args.val_seqs, val_jsonl_path=args.val_jsonl
    )

    mixer = MultiCategoryStreamingMixer(
        seed=42,
        only_sources=selected_sources,
        forbidden_doc_hashes=forbidden_val_hashes,
    )
    packer = CategoryTokenPacker(mixer, tokenizer, seq_len=args.seq_len)

    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    except Exception:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    ts_path = os.path.join(src_dir, "trainer_state.pt")
    ss_path = os.path.join(src_dir, "stream_state.json")
    if os.path.isfile(ts_path):
        t_state = torch.load(ts_path, map_location=device, weights_only=True)
        if t_state.get("optimizer_state_dict"):
            optimizer.load_state_dict(t_state["optimizer_state_dict"])
        if t_state.get("scaler_state_dict") and scaler.is_enabled():
            scaler.load_state_dict(t_state["scaler_state_dict"])
        if isinstance(t_state.get("rng_states"), dict):
            restore_all_rng_states(t_state["rng_states"])
        prev_global_step = int(t_state.get("global_step", prev_global_step))
        prev_tokens = int(t_state.get("tokens_consumed", prev_tokens))
        print(f"[RECOVERY] Restored optimizer, scaler, and RNG states at global_step={prev_global_step}", flush=True)
    if os.path.isfile(ss_path):
        with open(ss_path, "r", encoding="utf-8") as sf:
            packer.load_recovery_state(json.load(sf))
        print(f"[RECOVERY] Restored stream offsets & packer buffer ({len(packer.buf)} residual tokens)", flush=True)

    init_val_loss = evaluate_val_loss(model, val_seqs, device, micro_batch=args.micro_batch_size, amp_dtype=amp_dtype)
    print(f"[EVAL] Baseline disjoint validation loss (step {prev_global_step}): {init_val_loss:.5f}", flush=True)

    def lr_for_global_step(g_step: int) -> float:
        if g_step < args.warmup_steps:
            return args.lr * float(g_step + 1) / float(max(1, args.warmup_steps))
        progress = float(g_step - args.warmup_steps) / float(max(1, total_horizon_steps - args.warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))

    t0 = time.time()
    session_tokens = 0
    completed_steps = 0
    last_saved_step = 0
    interrupted = False
    # Owner policy (2026-12-11): mandatory HF upload every --push-every-steps steps
    # AND every time training passes each 10% milestone of the session token target.
    milestone_size = max(1, int(session_target_tokens * 0.10))
    next_milestone_tokens = milestone_size

    try:
        for step in range(1, total_steps + 1):
            if training_lease is not None:
                training_lease.assert_owned()
            cur_global_idx = prev_global_step + step - 1
            lr = lr_for_global_step(cur_global_idx)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(args.grad_accum):
                seqs = [packer.next_sequence() for _ in range(args.micro_batch_size)]
                batch_t = torch.tensor(seqs, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    _, loss = model(batch_t[:, :-1], targets=batch_t[:, 1:])
                    scaled_loss = loss / args.grad_accum
                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                accum_loss += float(loss.item()) / args.grad_accum

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            completed_steps = step
            session_tokens += tokens_per_step
            global_step = prev_global_step + step
            cum_tokens = prev_tokens + session_tokens

            do_push_now = False
            push_reason = ""
            if session_tokens >= next_milestone_tokens:
                pct = int(round(next_milestone_tokens / max(1, milestone_size))) * 10
                pct = min(pct, 100)
                do_push_now = True
                push_reason = f"milestone {pct}% of {session_target_tokens:,} target tokens"
                while session_tokens >= next_milestone_tokens:
                    next_milestone_tokens += milestone_size
            elif args.push and args.push_every_steps > 0 and step % args.push_every_steps == 0:
                do_push_now = True
                push_reason = f"every {args.push_every_steps} steps"

            if step == 1 or step % args.log_every_steps == 0 or step == total_steps:
                elapsed = max(time.time() - t0, 1e-6)
                tps = session_tokens / elapsed
                eta_min = (total_steps - step) * (elapsed / step) / 60.0
                print(
                    f"[STEP {step:>4}/{total_steps} | global={global_step}] "
                    f"loss={accum_loss:.4f} | lr={lr:.2e} | tok/s={tps:,.0f} | "
                    f"eta={eta_min:.1f}m | cats={packer.category_tokens}",
                    flush=True,
                )

            if do_push_now and step < total_steps:
                val_loss = evaluate_val_loss(model, val_seqs, device, micro_batch=args.micro_batch_size, amp_dtype=amp_dtype)
                print(f"[EVAL] Checkpoint val_loss (step {global_step}): {val_loss:.5f}", flush=True)
                print(f"[POLICY] Export + upload triggered: {push_reason} (step {step}/{total_steps}, session {session_tokens:,} tok)", flush=True)
                export_checkpoint(
                    model=model,
                    cfg=cfg,
                    tokenizer=tokenizer,
                    repo_id=args.repo_id,
                    work_dir=args.work_dir,
                    global_step=global_step,
                    session_steps=step,
                    total_tokens_processed=cum_tokens,
                    val_loss=val_loss,
                    source_tokens=dict(packer.source_tokens),
                    category_tokens=dict(packer.category_tokens),
                    doc_counts=dict(mixer.doc_counts),
                    selected_stream_keys=selected_sources,
                    dataset_registry=dataset_registry,
                    optimizer=optimizer,
                    scaler=scaler,
                    scheduler_state={
                        "base_lr": args.lr,
                        "min_lr": args.min_lr,
                        "warmup_steps": args.warmup_steps,
                        "total_steps": total_horizon_steps,
                        "last_lr": lr,
                    },
                    packer=packer,
                    val_manifest_sha256=val_manifest_sha256,
                    base_checkpoint_sha256=base_ckpt_sha,
                    push=args.push,
                )
                last_saved_step = step
    except KeyboardInterrupt:
        interrupted = True
        print(f"\n[STOP] Interrupted by user at completed_steps={completed_steps}. Saving latest checkpoint...", flush=True)

    if completed_steps == 0:
        print("[STOP] Stopped before completing step 1; nothing new to save.", flush=True)
        return 0

    final_global_step = prev_global_step + completed_steps
    final_cum_tokens = prev_tokens + session_tokens
    if completed_steps > last_saved_step:
        latest_val_loss = evaluate_val_loss(model, val_seqs, device, micro_batch=args.micro_batch_size, amp_dtype=amp_dtype)
        status_tag = "INTERRUPTED_SAVED" if interrupted else "DONE"
        print(
            f"[{status_tag}] global_step={final_global_step:,} | session_tokens={session_tokens:,} | "
            f"cumulative_tokens={final_cum_tokens:,} | val_loss: {init_val_loss:.5f} -> {latest_val_loss:.5f}",
            flush=True,
        )
        print(f"[DATA] Category tokens: {packer.category_tokens}", flush=True)
        print(f"[DATA] Source tokens: {packer.source_tokens}", flush=True)

        export_checkpoint(
            model=model,
            cfg=cfg,
            tokenizer=tokenizer,
            repo_id=args.repo_id,
            work_dir=args.work_dir,
            global_step=final_global_step,
            session_steps=completed_steps,
            total_tokens_processed=final_cum_tokens,
            val_loss=latest_val_loss,
            source_tokens=dict(packer.source_tokens),
            category_tokens=dict(packer.category_tokens),
            doc_counts=dict(mixer.doc_counts),
            selected_stream_keys=selected_sources,
            dataset_registry=dataset_registry,
            optimizer=optimizer,
            scaler=scaler,
            scheduler_state={
                "base_lr": args.lr,
                "min_lr": args.min_lr,
                "warmup_steps": args.warmup_steps,
                "total_steps": total_horizon_steps,
                "last_lr": lr_for_global_step(final_global_step - 1),
            },
            packer=packer,
            val_manifest_sha256=val_manifest_sha256,
            base_checkpoint_sha256=base_ckpt_sha,
            push=args.push,
        )
    else:
        print(f"[DONE] Already saved at step {final_global_step:,} ({final_cum_tokens:,} tokens).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
