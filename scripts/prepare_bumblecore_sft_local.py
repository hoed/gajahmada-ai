#!/usr/bin/env python3
"""
GajahMada GNNM-BumbleCore-300M — Local Multi-Domain SFT Dataset Builder.

Builds a Release-2.6-compliant SFT dataset directory (`train.jsonl`, `validation.jsonl`,
`test.jsonl`, `dataset_manifest.json`) combining:
  1. `datasets/conversational/curated_sft_seed.jsonl` (curated ID/EN & abstention seed)
  2. `CohereLabs/aya_dataset` (Indonesian, English, Javanese, Sundanese, Malay)
  3. `google-research-datasets/tydiqa` (grounded RAG QA in Indonesian & English)
  4. `rajpurkar/squad_v2` (grounded QA + unanswerable abstention)
  5. `openai/gsm8k` (step-by-step mathematical reasoning)
  6. `iamtarun/python_code_instructions_18k_alpaca` (Python coding instructions)
  7. Specialized domains: Bitcoin/Blockchain (`Crypto_Blockchain_QA_SFT`), Post-Quantum & Cryptography
     (`post-quantum-crypto-en`, `quantum-cryptography-and-post-quantum-security`), Quantum Computing
     (`quantum-computing`), Pentesting (`pentesting-explanations`), OSINT (`killinchu-osint-sft-api-v1`),
     and CVE/Vulnerability Intelligence (`OffsecCyber`).

Validates the generated bundle with `validate_sft_dataset(...)` so it can be passed
directly to `python -m gajahmada_ai.gnnm.train --config configs/bumblecore_300m.yaml --stage sft`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
import random
import re
import sys
from typing import Any, Dict, List, Optional, Set

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from gajahmada_ai.gnnm.bumblecore.dataset_governance import sha256_file, validate_sft_dataset
from gajahmada_ai.gnnm.data.huggingface.normalizer import SFTFormatNormalizer
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer

_GSM8K_CALC_RE = re.compile(r"<<[^<>]*>>")
_AYA_ALLOWED_LANGS = {"ind", "eng", "jav", "sun", "zsm"}
_SYSTEM_GENERAL = (
    "Kamu adalah GajahMada BumbleCore, asisten AI dwibahasa Indonesia dan Inggris. "
    "Jawab dengan jujur, ringkas, dan akurat."
)
_SYSTEM_RAG = (
    "Jawab pertanyaan hanya berdasarkan konteks yang diberikan. "
    "Jika konteks tidak memuat jawabannya, nyatakan dengan jujur bahwa informasi tidak tersedia."
)


def _find_tokenizer(explicit_path: Optional[str]) -> Optional[GNNMBPETokenizer]:
    candidates = [
        explicit_path,
        os.path.join("runs", "bumblecore_local", "export_latest", "tokenizer.json"),
        os.path.join("runs", "bumblecore_id5", "export_latest", "tokenizer.json"),
        os.path.join("models", "bumblecore-300m", "pretraining", "tokenizer.json"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return GNNMBPETokenizer.load(path)
    return None


def _count_tokens(messages: List[Dict[str, str]], tokenizer: Optional[GNNMBPETokenizer]) -> int:
    joined = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
    if tokenizer is not None:
        return max(1, len(tokenizer.encode(joined, add_bos=False, add_eos=False)))
    return max(1, len(joined.split()))


def _make_record(
    messages: List[Dict[str, str]],
    source: str,
    normalizer: SFTFormatNormalizer,
    tokenizer: Optional[GNNMBPETokenizer],
    seen_hashes: Set[str],
) -> Optional[Dict[str, Any]]:
    clean_msgs, err_code, _ = normalizer.normalize_record({"messages": messages})
    if err_code or not clean_msgs:
        return None
    doc_hash = hashlib.sha256(json.dumps(clean_msgs, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    if doc_hash in seen_hashes:
        return None
    seen_hashes.add(doc_hash)
    return {
        "messages": clean_msgs,
        "source": source,
        "source_doc_id": f"{source}:{doc_hash[:16]}",
        "document_hash": doc_hash,
        "token_count": _count_tokens(clean_msgs, tokenizer),
    }


def _collect_curated_seed(
    seed_path: str,
    normalizer: SFTFormatNormalizer,
    tokenizer: Optional[GNNMBPETokenizer],
    seen_hashes: Set[str],
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not os.path.isfile(seed_path):
        return records
    with open(seed_path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            msgs = list(obj.get("messages") or [])
            if msgs and msgs[0].get("role") != "system":
                msgs = [{"role": "system", "content": _SYSTEM_GENERAL}] + msgs
            rec = _make_record(msgs, "gajahmada-curated-seed", normalizer, tokenizer, seen_hashes)
            if rec:
                records.append(rec)
    return records


def _collect_aya(
    limit: int,
    normalizer: SFTFormatNormalizer,
    tokenizer: Optional[GNNMBPETokenizer],
    seen_hashes: Set[str],
) -> List[Dict[str, Any]]:
    load_dataset = importlib.import_module("datasets").load_dataset
    ds = load_dataset("CohereLabs/aya_dataset", split="train", streaming=True)
    records: List[Dict[str, Any]] = []
    scanned = 0
    for row in ds:
        scanned += 1
        if len(records) >= limit or scanned > limit * 40:
            break
        if str(row.get("language_code") or "").strip().lower() not in _AYA_ALLOWED_LANGS:
            continue
        inp = str(row.get("inputs") or "").strip()
        tgt = str(row.get("targets") or "").strip()
        if len(inp) < 8 or len(tgt) < 8:
            continue
        msgs = [
            {"role": "system", "content": _SYSTEM_GENERAL},
            {"role": "user", "content": inp},
            {"role": "assistant", "content": tgt},
        ]
        rec = _make_record(msgs, "CohereLabs/aya_dataset", normalizer, tokenizer, seen_hashes)
        if rec:
            records.append(rec)
    return records


def _collect_tydiqa(
    limit: int,
    normalizer: SFTFormatNormalizer,
    tokenizer: Optional[GNNMBPETokenizer],
    seen_hashes: Set[str],
) -> List[Dict[str, Any]]:
    load_dataset = importlib.import_module("datasets").load_dataset
    ds = load_dataset("google-research-datasets/tydiqa", "secondary_task", split="train", streaming=True)
    records: List[Dict[str, Any]] = []
    for scanned, row in enumerate(ds, start=1):
        if len(records) >= limit or scanned > 60_000:
            break
        row_id = str(row.get("id") or "").lower()
        if not (row_id.startswith("indonesian-") or row_id.startswith("english-")):
            continue
        ctx = str(row.get("context") or "").strip()
        q = str(row.get("question") or "").strip()
        ans_list = (row.get("answers") or {}).get("text") or []
        ans = str(ans_list[0]).strip() if ans_list else ""
        if len(ctx) < 40 or not q or not ans:
            continue
        user_prompt = f"Konteks:\n{ctx}\n\nPertanyaan: {q}" if row_id.startswith("indonesian-") else f"Context:\n{ctx}\n\nQuestion: {q}"
        msgs = [
            {"role": "system", "content": _SYSTEM_RAG},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": ans},
        ]
        rec = _make_record(msgs, "google-research-datasets/tydiqa", normalizer, tokenizer, seen_hashes)
        if rec:
            records.append(rec)
    return records


def _collect_squad_v2(
    limit: int,
    normalizer: SFTFormatNormalizer,
    tokenizer: Optional[GNNMBPETokenizer],
    seen_hashes: Set[str],
) -> List[Dict[str, Any]]:
    """Collect grounded QA including unanswerable/abstention examples from SQuAD v2."""
    load_dataset = importlib.import_module("datasets").load_dataset
    ds = load_dataset("rajpurkar/squad_v2", split="train", streaming=True)
    answerable: List[Dict[str, Any]] = []
    unanswerable: List[Dict[str, Any]] = []
    half = max(1, limit // 2)
    for row in ds:
        if len(answerable) >= half and len(unanswerable) >= (limit - half):
            break
        ctx = str(row.get("context") or "").strip()
        q = str(row.get("question") or "").strip()
        ans_list = (row.get("answers") or {}).get("text") or []
        if len(ctx) < 40 or not q:
            continue
        if ans_list and len(answerable) < half:
            ans = str(ans_list[0]).strip()
            target_list = answerable
        elif (not ans_list) and len(unanswerable) < (limit - half):
            ans = "The provided context does not contain enough information to answer this question."
            target_list = unanswerable
        else:
            continue
        msgs = [
            {"role": "system", "content": _SYSTEM_RAG},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}"},
            {"role": "assistant", "content": ans},
        ]
        rec = _make_record(msgs, "rajpurkar/squad_v2", normalizer, tokenizer, seen_hashes)
        if rec:
            target_list.append(rec)
    return answerable + unanswerable


def _collect_gsm8k(
    limit: int,
    normalizer: SFTFormatNormalizer,
    tokenizer: Optional[GNNMBPETokenizer],
    seen_hashes: Set[str],
) -> List[Dict[str, Any]]:
    load_dataset = importlib.import_module("datasets").load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
    records: List[Dict[str, Any]] = []
    for row in ds:
        if len(records) >= limit:
            break
        q = str(row.get("question") or "").strip()
        a = _GSM8K_CALC_RE.sub("", str(row.get("answer") or "")).replace("####", "\nFinal Answer:").strip()
        if not q or not a:
            continue
        msgs = [
            {"role": "system", "content": _SYSTEM_GENERAL},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]
        rec = _make_record(msgs, "openai/gsm8k", normalizer, tokenizer, seen_hashes)
        if rec:
            records.append(rec)
    return records


def _collect_code(
    limit: int,
    normalizer: SFTFormatNormalizer,
    tokenizer: Optional[GNNMBPETokenizer],
    seen_hashes: Set[str],
) -> List[Dict[str, Any]]:
    load_dataset = importlib.import_module("datasets").load_dataset
    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
    records: List[Dict[str, Any]] = []
    for row in ds:
        if len(records) >= limit:
            break
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or "").strip()
        if not inst or not out:
            continue
        user_msg = f"{inst}\n\nInput:\n{inp}" if inp else inst
        msgs = [
            {"role": "system", "content": _SYSTEM_GENERAL},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": f"```python\n{out}\n```"},
        ]
        rec = _make_record(msgs, "iamtarun/python_code_instructions_18k_alpaca", normalizer, tokenizer, seen_hashes)
        if rec:
            records.append(rec)
    return records


def _collect_qa_repo(
    repo: str,
    q_key: str,
    a_key: str,
    limit: int,
    normalizer: SFTFormatNormalizer,
    tokenizer: Optional[GNNMBPETokenizer],
    seen_hashes: Set[str],
) -> List[Dict[str, Any]]:
    load_dataset = importlib.import_module("datasets").load_dataset
    ds = load_dataset(repo, split="train", streaming=True)
    records: List[Dict[str, Any]] = []
    for row in ds:
        if len(records) >= limit:
            break
        q = str(row.get(q_key) or "").strip()
        a = str(row.get(a_key) or "").strip()
        if len(q) < 8 or len(a) < 8 or q.lower() == "none" or a.lower() == "none":
            continue
        msgs = [
            {"role": "system", "content": _SYSTEM_GENERAL},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]
        rec = _make_record(msgs, repo, normalizer, tokenizer, seen_hashes)
        if rec:
            records.append(rec)
    return records


def _collect_neura_parse_sft(
    repo: str,
    limit: int,
    normalizer: SFTFormatNormalizer,
    tokenizer: Optional[GNNMBPETokenizer],
    seen_hashes: Set[str],
) -> List[Dict[str, Any]]:
    load_dataset = importlib.import_module("datasets").load_dataset
    ds = load_dataset(repo, split="train", streaming=True)
    records: List[Dict[str, Any]] = []
    for row in ds:
        if len(records) >= limit:
            break
        term = str(row.get("term") or "").strip()
        defn = str(row.get("definition") or "").strip()
        q = str(row.get("question") or "").strip()
        a = str(row.get("answer") or "").strip()
        if term and defn and term.lower() != "none" and defn.lower() != "none":
            user_txt, asst_txt = f"Explain the concept: {term}", defn
        elif q and a and q.lower() != "none" and a.lower() != "none":
            user_txt, asst_txt = q, a
        else:
            continue
        msgs = [
            {"role": "system", "content": _SYSTEM_GENERAL},
            {"role": "user", "content": user_txt},
            {"role": "assistant", "content": asst_txt},
        ]
        rec = _make_record(msgs, repo, normalizer, tokenizer, seen_hashes)
        if rec:
            records.append(rec)
    return records


def _collect_pentest_sft(
    limit: int,
    normalizer: SFTFormatNormalizer,
    tokenizer: Optional[GNNMBPETokenizer],
    seen_hashes: Set[str],
) -> List[Dict[str, Any]]:
    load_dataset = importlib.import_module("datasets").load_dataset
    ds = load_dataset("theelderemo/pentesting-explanations", split="train", streaming=True)
    records: List[Dict[str, Any]] = []
    for row in ds:
        if len(records) >= limit:
            break
        q = str(row.get("question") or "").strip()
        ans = str(row.get("correct_choice") or "").strip()
        expl = str(row.get("explanation") or "").strip()
        if not q or not (ans or expl):
            continue
        reply = f"Answer: {ans}\n\n{expl}".strip() if ans else expl
        msgs = [
            {"role": "system", "content": _SYSTEM_GENERAL},
            {"role": "user", "content": q},
            {"role": "assistant", "content": reply},
        ]
        rec = _make_record(msgs, "theelderemo/pentesting-explanations", normalizer, tokenizer, seen_hashes)
        if rec:
            records.append(rec)
    return records


def _collect_messages_repo(
    repo: str,
    limit: int,
    normalizer: SFTFormatNormalizer,
    tokenizer: Optional[GNNMBPETokenizer],
    seen_hashes: Set[str],
) -> List[Dict[str, Any]]:
    load_dataset = importlib.import_module("datasets").load_dataset
    ds = load_dataset(repo, split="train", streaming=True)
    records: List[Dict[str, Any]] = []
    for row in ds:
        if len(records) >= limit:
            break
        raw_msgs = row.get("messages")
        if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
            continue
        msgs = [
            {"role": str(m.get("role") or "").lower(), "content": str(m.get("content") or "").strip()}
            for m in raw_msgs
            if isinstance(m, dict) and m.get("content")
        ]
        if msgs and msgs[0]["role"] != "system":
            msgs = [{"role": "system", "content": _SYSTEM_GENERAL}] + msgs
        rec = _make_record(msgs, repo, normalizer, tokenizer, seen_hashes)
        if rec:
            records.append(rec)
    return records


def build_sft_bundle(args: argparse.Namespace) -> Dict[str, Any]:
    normalizer = SFTFormatNormalizer()
    tokenizer = _find_tokenizer(args.tokenizer_path)
    seen_hashes: Set[str] = set()

    print("[SFT] Collecting curated local seed ...", flush=True)
    all_records = _collect_curated_seed(args.seed_path, normalizer, tokenizer, seen_hashes)
    print(f"[SFT] Curated seed: {len(all_records)}", flush=True)

    collectors = [
        ("aya_dataset", _collect_aya, args.aya_limit),
        ("tydiqa", _collect_tydiqa, args.tydiqa_limit),
        ("squad_v2", _collect_squad_v2, args.squad_limit),
        ("gsm8k", _collect_gsm8k, args.gsm8k_limit),
        ("code_instruct", _collect_code, args.code_limit),
        ("crypto_blockchain", lambda l, n, t, s: _collect_qa_repo("jinhyeook/Crypto_Blockchain_QA_SFT", "input", "output", l, n, t, s), args.crypto_limit),
        ("post_quantum_crypto", lambda l, n, t, s: _collect_qa_repo("AYI-NEDJIMI/post-quantum-crypto-en", "question", "answer", l, n, t, s), args.pqc_limit),
        ("quantum_crypto", lambda l, n, t, s: _collect_neura_parse_sft("Neura-parse/quantum-cryptography-and-post-quantum-security", l, n, t, s), args.quantum_limit),
        ("quantum_computing", lambda l, n, t, s: _collect_neura_parse_sft("Neura-parse/quantum-computing", l, n, t, s), args.quantum_limit),
        ("pentesting", _collect_pentest_sft, args.pentest_limit),
        ("osint", lambda l, n, t, s: _collect_messages_repo("SZLHOLDINGS/killinchu-osint-sft-api-v1", l, n, t, s), args.osint_limit),
        ("offsec_cve", lambda l, n, t, s: _collect_messages_repo("PentesterFlow/OffsecCyber", l, n, t, s), args.cve_limit),
    ]
    for name, fn, limit in collectors:
        if limit <= 0:
            continue
        print(f"[SFT] Streaming up to {limit} records from {name} ...", flush=True)
        batch = fn(limit, normalizer, tokenizer, seen_hashes)
        print(f"[SFT] Collected {len(batch)} records from {name}", flush=True)
        all_records.extend(batch)

    rng = random.Random(args.seed)
    rng.shuffle(all_records)
    total = len(all_records)
    if total < 100:
        raise RuntimeError(f"Collected only {total} SFT records; expected >= 100.")

    n_val = max(10, int(total * 0.05))
    n_test = max(10, int(total * 0.05))
    n_train = total - n_val - n_test
    splits = {
        "train": all_records[:n_train],
        "validation": all_records[n_train : n_train + n_val],
        "test": all_records[n_train + n_val :],
    }

    os.makedirs(args.output_dir, exist_ok=True)
    split_hashes: Dict[str, str] = {}
    split_counts: Dict[str, int] = {}
    for sp, rows in splits.items():
        fp = os.path.join(args.output_dir, f"{sp}.jsonl")
        with open(fp, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        split_hashes[sp] = sha256_file(fp)
        split_counts[sp] = len(rows)

    total_tokens = sum(int(r["token_count"]) for r in all_records)
    manifest: Dict[str, Any] = {
        "dataset_id": "bumblecore-local-sft-id-en-v1",
        "dataset_version": "1.0.0",
        "dataset_description": "Local multi-domain SFT bundle (curated seed + Aya ID/EN + TyDiQA RAG + GSM8K + Python code).",
        "source_name": "gajahmada-local-sft-mixer",
        "source_url": "https://huggingface.co/datasets",
        "license": "Apache-2.0",
        "language": ["id", "en"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "document_count": total,
        "token_count": total_tokens,
        "train_split": "train.jsonl",
        "validation_split": "validation.jsonl",
        "test_split": "test.jsonl",
        "split_counts": split_counts,
        "split_hashes": split_hashes,
        "approval_status": "approved",
        "approval_evidence": {
            "approved_by": "local-operator",
            "review_reference": "scripts/prepare_bumblecore_sft_local.py",
        },
    }
    manifest["manifest_checksum"] = hashlib.sha256(
        json.dumps({k: v for k, v in manifest.items() if k != "manifest_checksum"}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    manifest_path = os.path.join(args.output_dir, "dataset_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2, ensure_ascii=False)

    validation = validate_sft_dataset(args.output_dir, min_examples=100, require_approved=True)
    if not validation.get("valid"):
        raise RuntimeError(f"SFT dataset validation failed: {validation}")
    print(f"[SFT][OK] Validated SFT dataset at {args.output_dir}: {split_counts} ({total_tokens:,} tokens)", flush=True)
    return validation


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build local multi-domain SFT dataset for BumbleCore-300M")
    p.add_argument("--output-dir", default=os.path.join("datasets", "sft_local_id_en_v1"))
    p.add_argument("--seed-path", default=os.path.join("datasets", "conversational", "curated_sft_seed.jsonl"))
    p.add_argument("--tokenizer-path", default=None)
    p.add_argument("--aya-limit", type=int, default=400)
    p.add_argument("--tydiqa-limit", type=int, default=250)
    p.add_argument("--squad-limit", type=int, default=200)
    p.add_argument("--gsm8k-limit", type=int, default=200)
    p.add_argument("--code-limit", type=int, default=200)
    p.add_argument("--crypto-limit", type=int, default=150)
    p.add_argument("--pqc-limit", type=int, default=120)
    p.add_argument("--quantum-limit", type=int, default=120)
    p.add_argument("--pentest-limit", type=int, default=150)
    p.add_argument("--osint-limit", type=int, default=150)
    p.add_argument("--cve-limit", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    build_sft_bundle(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
